/**
 * LLM 显存窗口（产品层）：引擎作业跑之前把本机 LLM 占的显存腾出来，跑完必恢复。
 * `engine/scripts/harness/gpu_window.py` + `llm_providers.py` 适配器契约在 studio/host 的
 * 对应物 —— R8：provider 名只住 harness（脚本层）与本层（产品层），引擎核心不见 provider 名。
 *
 * 三条口径（与 harness 同）：
 * 1. **能力探测是承重设计**：`capabilities()["reserve"]` 逐 provider 探测、绝不硬编码。
 *    Strata 弹性是 **opt-in 启动参数**（`--vram-elastic` / 配置 `vram_elastic: true`），不是引擎极限：
 *    未带弹性启动的引擎对 `POST /v1/vram` 回 400（"VRAM needs an engine started with --vram-elastic"）
 *    → reserve=unsupported → 显式回落全卸载（落码进窗口记录，不静默不硬失败）；
 *    带弹性启动的同一引擎回 200 ok → 探测自动标 supported，同一套代码走弹性全程，零改码。
 *    实测 2026-12-16（engine 0.1.79）：缩 2.08s（cache 12420→1536 MiB、slots 6235→772、
 *    NVML 整卡 used −10.7 GiB 且窗口期稳定）、收回 2.57s；全卸载/载回对照 32.4s（约 7×快）。
 * 2. **显式回落，不 die 不静默**：`reserve_unsupported_fell_back` / `reserve_insufficient_fell_back`
 *    落进窗口记录（`manager.state` / restore 报告），不吞。
 * 3. **在飞计数**：并发引擎作业共用一个窗口；计数归零才恢复（restore）。
 *
 * WDDM 记账（实测，Strata engine/src/core/expert_cache.cpp:43-49）：WDDM 下 `cudaMemGetInfo`
 * 只回答调用进程 —— 跨进程 torch 读数会低报弹性释放（+1.5 GiB vs NVML 整卡 −10.7 GiB）；
 * Strata 因此提供 `STRATA_VRAM_FREE=device` 改读 NVML。判断「provider 还了多少显存」以 NVML
 * 整卡为准；仓库门禁口径（torch `cudaMemGetInfo`、nvidia-smi 只作附注）仍适用于引擎测自己的分配。
 *
 * 与 harness 的差异（记账）：
 * - 无 hold-down / 脏窗监视 / `--perf`：那是 harness 任务腿的机械；产品层只做开窗 / 恢复。
 * - 无 torch 门禁：显存测量归引擎（probe_vram）；产品层不量显存。
 * - 异步作业语义：`open()` 在作业终态之前就返回；终态由 `noteSnapshots()` 驱动
 *   （jobs 轮询 / jobs/{id} / SSE final 三路都过这里，谁先看到终态谁触发恢复，只触发一次）。
 *   没人轮询时窗口保持打开（同 harness `--keep-down` 语义），下一发观察补恢复。
 * - 生成路由全吃窗口：engine_proxy 的 image/video generate 两发 + providers 的三条腿
 *   （inhouse / tela / comfyui）都在提交前开窗、终态收账；机器级共用 `sharedManager`
 *   （一张卡一个 LLM，在飞计数全局一本账）。外部作业的终态词表由调用方映射
 *   （completed → succeeded）再进账 —— 管理器只认引擎词表（succeeded / failed / cancelled）。
 * - agent 工具缝（agent_tools 的 gen/job）本轮不接线。
 */
import fs from 'node:fs'
import path from 'node:path'
import { execFile } from 'node:child_process'
import { promisify } from 'node:util'
import * as sysinfo from './sysinfo.ts'
import { sleep, TERMINAL } from './engine_forward.ts'
import { logLine } from './diag_log.ts'

const execFileAsync = promisify(execFile)

/** 诊断日志的来源标识：LLM 窗口（监控页「日志」面板与 studio.log 同一份）。 */
const LOG_SOURCE = 'llm_window'

export const PROVIDERS = ['strata', 'lmstudio', 'ollama'] as const
export type ProviderName = (typeof PROVIDERS)[number]
export const PROVIDER_REQUESTS = ['auto', ...PROVIDERS, 'none'] as const
export type ProviderRequest = (typeof PROVIDER_REQUESTS)[number]
export const MODES = ['auto', 'elastic', 'unload', 'off'] as const
export type WindowMode = (typeof MODES)[number]

export const DEFAULT_STRATA = 'http://127.0.0.1:8080'
export const DEFAULT_LMSTUDIO = 'http://127.0.0.1:1234'
export const DEFAULT_OLLAMA = 'http://127.0.0.1:11434'
/** 与 harness `gpu_window.py --reserve-mib` 缺省同值。 */
export const DEFAULT_RESERVE_MIB = 20000
export const PROBE_TIMEOUT_MS = 5000
export const POLL_MS = 2000

const PROBE_PATHS: Record<ProviderName, string> = {
  strata: '/metrics', lmstudio: '/v1/models', ollama: '/api/tags',
}
const DEFAULT_BASES: Record<ProviderName, string> = {
  strata: DEFAULT_STRATA, lmstudio: DEFAULT_LMSTUDIO, ollama: DEFAULT_OLLAMA,
}

export const CODE_PROVIDER_UNAVAILABLE = 'provider_unavailable'
export const CODE_PROVIDER_AMBIGUOUS = 'provider_ambiguous'
export const CODE_RESERVE_UNSUPPORTED_FELL_BACK = 'reserve_unsupported_fell_back'
export const CODE_RESERVE_INSUFFICIENT_FELL_BACK = 'reserve_insufficient_fell_back'
export const CODE_BAD_PROVIDER = 'llm_window_bad_provider'
export const CODE_AUTH_FAILED = 'llm_window_auth_failed'
export const CODE_BUSY = 'llm_window_busy'

/** 显式失败：code 原样上屏（路由层折 409/503 信封），不静默降级。 */
export class LlmWindowError extends Error {
  readonly code: string
  constructor(code: string, message: string) {
    super(message)
    this.code = code
    this.name = 'LlmWindowError'
  }
}

// ---------------- 结果形状（与 harness 的 plain-dict 契约逐条对应） ----------------

export interface ProbeResult {
  up: boolean
  code: number
  authFailed: boolean
  error: string
  state: Record<string, unknown> | null
}
export interface CallResult { ok: boolean; status: string; code: number; body: Record<string, unknown> }
export interface LoadResult extends CallResult { note: string }
export interface ReserveResult extends CallResult { insufficient: boolean }
export interface Capabilities {
  unload: boolean
  loadProactive: boolean
  reserve: 'supported' | 'unsupported' | 'unknown'
  watch: boolean
  note: string
}
export interface WatchResult {
  state: string | null
  vramFreeMib: number | null
  onCard: boolean
  busy: boolean
}

export interface LlmAdapter {
  readonly name: ProviderName
  /** True = 恢复要主动载回；False = provider 自己在下次请求装载（autoLoadNote 说明）。 */
  readonly loadProactive: boolean
  readonly autoLoadNote: string
  probe(): Promise<ProbeResult>
  unload(): Promise<CallResult>
  load(): Promise<LoadResult>
  reserve(reserveMib: number): Promise<ReserveResult>
  reserveRelease(): Promise<CallResult>
  capabilities(): Promise<Capabilities>
  watch(): Promise<WatchResult>
}

/** Strata 独有：密钥是哪一层给的（cli/env/launch-json/none），落窗口记录。 */
export interface KeyedAdapter extends LlmAdapter {
  keySource(): string
}

/** 控制口 JSON 读写：body=null → GET，dict → POST。返回 [status, body]；status 0 = 传输失败（不抛）。
 *  刻意不带 Origin 头（Node fetch 默认不发 —— Strata `_own_page` 把无 Origin 视作非浏览器才放行）。 */
export async function httpJson(
  base: string, pathSuffix: string, key: string,
  body: Record<string, unknown> | null, timeoutMs = 30_000,
): Promise<[number, Record<string, unknown>]> {
  const headers: Record<string, string> = {}
  if (key) headers.authorization = `Bearer ${key}`
  const init: RequestInit = { method: body === null ? 'GET' : 'POST', headers, signal: AbortSignal.timeout(timeoutMs) }
  if (body !== null) {
    headers['content-type'] = 'application/json'
    init.body = JSON.stringify(body)
  }
  try {
    const res = await fetch(base + pathSuffix, init)
    const raw = await res.text()
    if (!raw.trim()) return [res.status, {}]
    try {
      const parsed: unknown = JSON.parse(raw)
      if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) return [res.status, { raw: raw.slice(0, 300) }]
      return [res.status, parsed as Record<string, unknown>]
    } catch {
      return [res.status, { raw: raw.slice(0, 300) }]
    }
  } catch (exc) {
    const err = exc as Error
    return [0, { error: { message: `${err?.name ?? 'Error'}: ${String(err?.message ?? exc)}` } }]
  }
}

/** 错误体里那一句人话：压成一行、截到 200 字 —— 上屏与落记录都不摊 JSON 全文。 */
function briefError(body: Record<string, unknown>): string {
  const value = body && typeof body.error === 'object' && body.error !== null
    ? String((body.error as Record<string, unknown>).message ?? body.error)
    : String(body.error ?? (Object.keys(body).length ? JSON.stringify(body) : ''))
  return value.slice(0, 200)
}

function portOf(base: string): string {
  try {
    const url = new URL(base)
    return url.port || (url.protocol === 'https:' ? '443' : '80')
  } catch {
    return ''
  }
}

/** Strata 密钥优先级（与 harness find_api_key 同序）：cli > env STRATA_API_KEY >
 *  %LOCALAPPDATA%\Strata\launch\*.json 里 port 匹配且 api_key 以 sk- 开头的那一枚。 */
export function findApiKey(cliKey: string, base: string): { key: string; source: string } {
  if (cliKey) return { key: cliKey, source: 'cli' }
  const env = process.env.STRATA_API_KEY ?? ''
  if (env) return { key: env, source: 'env' }
  const launchDir = path.join(process.env.LOCALAPPDATA ?? '', 'Strata', 'launch')
  let names: string[]
  try {
    names = fs.readdirSync(launchDir).filter((n) => n.endsWith('.json')).sort()
  } catch {
    return { key: '', source: 'none' }
  }
  const port = portOf(base)
  const hits: string[] = []
  for (const name of names) {
    let cfg: unknown
    try {
      cfg = JSON.parse(fs.readFileSync(path.join(launchDir, name), 'utf8').replace(/^\uFEFF/, ''))
    } catch {
      continue
    }
    if (cfg === null || typeof cfg !== 'object' || Array.isArray(cfg)) continue
    const row = cfg as Record<string, unknown>
    if (String(row.port ?? '') !== port) continue
    const value = row.api_key
    if (typeof value === 'string' && value.startsWith('sk-')) hits.push(value)
  }
  return hits.length ? { key: hits[0] as string, source: 'launch-json' } : { key: '', source: 'none' }
}

// ---------------- CLI 腿（lms / ollama）：runner 可注入，测试不起真进程 ----------------

export interface CliOutcome { returncode: number; stdout: string; stderr: string }
export type CliRunner = (argv: string[], timeoutMs: number) => Promise<CliOutcome>

/** 缺省 runner：execFile（windowsHide + 16 MiB 缓冲）。非零退出折成 outcome（不抛）；
 *  超时折成 returncode 124；spawn 不起来才抛（LlmWindowError）。 */
export const defaultRunner: CliRunner = async (argv, timeoutMs) => {
  try {
    const done = await execFileAsync(argv[0] as string, argv.slice(1), {
      timeout: timeoutMs, windowsHide: true, maxBuffer: 16 * 1024 * 1024, encoding: 'utf8' as const,
    })
    return { returncode: 0, stdout: String(done.stdout ?? ''), stderr: String(done.stderr ?? '') }
  } catch (exc) {
    const err = exc as { code?: unknown; killed?: boolean; stdout?: string; stderr?: string; message?: string }
    if (typeof err.code === 'number') {
      return { returncode: err.code, stdout: String(err.stdout ?? ''), stderr: String(err.stderr ?? '') }
    }
    if (err.killed) {
      return { returncode: 124, stdout: String(err.stdout ?? ''), stderr: `cli timeout after ${timeoutMs}ms` }
    }
    throw new LlmWindowError('llm_window_cli_spawn_failed',
      `${String((exc as Error)?.name ?? 'Error')}: ${String(err.message ?? exc)}`)
  }
}

/** CLI 发现（与 harness _find_cli 同口径）：PATH 先（sysinfo.findExecutable，Windows 认 PATHEXT），
 *  再落 per-user 兜底位（USERPROFILE / LOCALAPPDATA 下的相对路径）。 */
function findCli(name: string, relFallback: string): string | null {
  const onPath = sysinfo.findExecutable(name)
  if (onPath) return onPath
  const root = process.env.USERPROFILE || process.env.LOCALAPPDATA || ''
  if (!root) return null
  const cand = path.join(root, relFallback)
  try {
    return fs.statSync(cand).isFile() ? cand : null
  } catch {
    return null
  }
}

// ---------------- Strata：REST :8080 控制口（/metrics /unload /load /v1/vram，Bearer key） ----------------

const STRATA_BUSY_STATES = new Set(['reading', 'generating', 'queued', 'loading', 'starting'])

export class StrataAdapter implements KeyedAdapter {
  readonly name = 'strata' as const
  readonly loadProactive = false
  readonly autoLoadNote = 'Strata auto-loads on session'
  private readonly apiKeyCli: string
  private apiKey = ''
  private source = ''
  private caps: Capabilities | null = null

  constructor(readonly base = DEFAULT_STRATA, apiKey = '') {
    this.apiKeyCli = apiKey
  }

  keySource(): string {
    if (!this.source) {
      const found = findApiKey(this.apiKeyCli, this.base)
      this.apiKey = found.key
      this.source = found.source
    }
    return this.source
  }

  private key(): string {
    this.keySource()
    return this.apiKey
  }

  async probe(): Promise<ProbeResult> {
    const [code, body] = await httpJson(this.base, '/metrics', this.key(), null, 30_000)
    if (code === 200) {
      const eng = (body.engine ?? {}) as Record<string, unknown>
      const live = (body.live ?? {}) as Record<string, unknown>
      return {
        up: true, code, authFailed: false, error: '',
        state: {
          state: live.state ?? null,
          vramFreeMib: eng.vram_free_mib ?? null,
          expertCacheMib: eng.expert_cache_mib ?? null,
          vramElastic: eng.vram_elastic ?? null,
        },
      }
    }
    if (code === 401) return { up: true, code, authFailed: true, error: 'auth', state: null }
    return { up: code !== 0, code, authFailed: false, error: briefError(body), state: null }
  }

  async unload(): Promise<CallResult> {
    const [code, body] = await httpJson(this.base, '/unload?wait=30', this.key(), {}, 120_000)
    const status = String(body.status ?? '')
    const ok = code === 200 && ['unloaded', 'not loaded', 'unsupported'].includes(status)
    return { ok, status: status || (code === 409 ? 'busy' : ''), code, body }
  }

  async load(): Promise<LoadResult> {
    const [code, body] = await httpJson(this.base, '/load', this.key(), {}, 330_000)
    return { ok: code === 200, status: String(body.status ?? ''), code, body, note: '' }
  }

  async reserve(reserveMib: number): Promise<ReserveResult> {
    const want = Math.trunc(reserveMib)
    const [code, body] = await httpJson(this.base, '/v1/vram', this.key(),
      { reserve_mib: want, device: null }, 330_000)
    const status = String(body.status ?? '')
    const free = typeof body.vram_free_mib === 'number' ? body.vram_free_mib : null
    if (code === 200 && status === 'ok') {
      const insufficient = free !== null && free < want
      return { ok: !insufficient, status: insufficient ? 'insufficient' : 'ok', code, body, insufficient }
    }
    if (code === 200 && status === 'not loaded') {
      // deferred：预留记下了，装载时生效
      return { ok: true, status: 'deferred', code, body, insufficient: false }
    }
    // 引擎的 VRAM 命令拒绝（实测 400 = 未带 --vram-elastic 启动；opt-in，不是极限）或坏请求
    if (code === 400) return { ok: false, status: 'unsupported', code, body, insufficient: false }
    if (code === 409 || status === 'model_busy') return { ok: false, status: 'busy', code, body, insufficient: false }
    return { ok: false, status: 'error', code, body, insufficient: false }
  }

  async reserveRelease(): Promise<CallResult> {
    const [code, body] = await httpJson(this.base, '/v1/vram', this.key(), { reserve_mib: null }, 330_000)
    const status = String(body.status ?? '')
    if (code === 200 && (status === 'ok' || status === 'not loaded')) return { ok: true, status, code, body }
    if (code === 400) return { ok: false, status: 'unsupported', code, body }
    if (code === 409 || status === 'model_busy') return { ok: false, status: 'busy', code, body }
    return { ok: false, status: 'error', code, body }
  }

  async capabilities(): Promise<Capabilities> {
    if (this.caps === null) {
      // 探测不假设：以 POST /v1/vram 的真实返回为准（400 = 未带弹性启动；200 = 弹性在跑）
      const [code, body] = await httpJson(this.base, '/v1/vram', this.key(), { reserve_mib: null }, 330_000)
      const status = String(body.status ?? '')
      let reserve: Capabilities['reserve'] = 'unknown'
      let note: string
      if (code === 200 && status === 'ok') {
        reserve = 'supported'
        note = 'engine accepts runtime VRAM resize'
      } else if (code === 200 && status === 'not loaded') {
        reserve = 'unknown'
        note = 'model not loaded: reserve deferred, resize not verifiable now'
      } else if (code === 400) {
        reserve = 'unsupported'
        note = `engine's VRAM command refused: ${briefError(body)}`
      } else {
        note = `reserve probe failed: ${code} ${briefError(body)}`
      }
      this.caps = { unload: true, loadProactive: false, reserve, watch: true, note }
    }
    return this.caps
  }

  async watch(): Promise<WatchResult> {
    const [, body] = await httpJson(this.base, '/metrics', this.key(), null, 15_000)
    const eng = (body.engine ?? {}) as Record<string, unknown>
    const live = (body.live ?? {}) as Record<string, unknown>
    const state = live.state === null || live.state === undefined ? null : String(live.state)
    return {
      state,
      vramFreeMib: typeof eng.vram_free_mib === 'number' ? eng.vram_free_mib : null,
      onCard: false,
      busy: state !== null && STRATA_BUSY_STATES.has(state),
    }
  }
}

// ---------------- LM Studio：REST :1234 只推理，控制面 = lms CLI（load/unload/ps） ----------------

export class LmStudioAdapter implements LlmAdapter {
  readonly name = 'lmstudio' as const
  readonly loadProactive = true
  readonly autoLoadNote = ''
  private loaded: string[] = []
  private caps: Capabilities | null = null

  constructor(
    readonly base = DEFAULT_LMSTUDIO,
    private readonly runner: CliRunner = defaultRunner,
  ) {}

  private cli(): string | null {
    return findCli('lms', '.lmstudio\\bin\\lms.exe')
  }

  /** `lms ps --json` 的已载模型清单：返回 [names, error]。 */
  private async ps(): Promise<[string[], string]> {
    const lms = this.cli()
    if (!lms) return [[], 'lms CLI not found']
    let out: CliOutcome
    try {
      out = await this.runner([lms, 'ps', '--json'], 30_000)
    } catch (exc) {
      return [[], String((exc as Error)?.message ?? exc)]
    }
    if (out.returncode !== 0) return [[], out.stderr.trim().slice(0, 200) || `rc=${out.returncode}`]
    let data: unknown
    try {
      data = JSON.parse(out.stdout || '[]')
    } catch {
      return [[], 'unparsable lms ps output']
    }
    const models: string[] = []
    for (const row of Array.isArray(data) ? data : []) {
      if (row !== null && typeof row === 'object') {
        const item = row as Record<string, unknown>
        const ident = item.identifier ?? item.id ?? item.name ?? item.model
        if (ident) models.push(String(ident))
      } else if (typeof row === 'string' && row) {
        models.push(row)
      }
    }
    return [models, '']
  }

  async probe(): Promise<ProbeResult> {
    const [code] = await httpJson(this.base, '/v1/models', '', null, 15_000)
    const [models, err] = await this.ps()
    this.loaded = models
    if (code === 200) {
      return { up: true, code: 200, authFailed: false, error: '',
        state: { serverUp: true, lmsAvailable: err === '', loaded: models } }
    }
    if (!err) {
      // 推理口没起（:1234 down）但 app 在跑、lms CLI 可用：点名档仍能经 lms 协调。
      // auto 探测只打 :1234（detectProviders），app-only 的 LM Studio 不进 auto 候选 —— 避免与 Strata 歧义。
      return { up: true, code: 200, authFailed: false, error: '',
        state: { serverUp: false, lmsAvailable: true, loaded: models } }
    }
    return { up: false, code, authFailed: false, error: err || `/v1/models -> ${code}`,
      state: { serverUp: false, lmsAvailable: false, loaded: models } }
  }

  async unload(): Promise<CallResult> {
    const lms = this.cli()
    if (!lms) return { ok: false, status: 'cli_missing', code: 0, body: {} }
    const models = [...this.loaded]
    if (models.length) {
      const failures: Array<Record<string, unknown>> = []
      for (const model of models) {
        try {
          const out = await this.runner([lms, 'unload', model], 120_000)
          if (out.returncode !== 0) {
            failures.push({ model, rc: out.returncode, stderr: out.stderr.trim().slice(0, 200) })
          }
        } catch (exc) {
          failures.push({ model, rc: 1, error: String((exc as Error)?.message ?? exc) })
        }
      }
      if (!failures.length) return { ok: true, status: 'unloaded', code: 0, body: { models } }
      return { ok: false, status: 'partial', code: 1, body: { models, failures } }
    }
    // 没记录：批量卸载（非交互）
    try {
      const out = await this.runner([lms, 'unload', '--all'], 120_000)
      return { ok: out.returncode === 0, status: out.returncode === 0 ? 'unloaded' : 'error',
        code: out.returncode, body: { stderr: out.stderr.trim().slice(0, 200) } }
    } catch (exc) {
      return { ok: false, status: 'error', code: 0, body: { error: String((exc as Error)?.message ?? exc) } }
    }
  }

  async load(): Promise<LoadResult> {
    const lms = this.cli()
    if (!lms) return { ok: false, status: 'cli_missing', code: 0, body: {}, note: '' }
    const models = [...this.loaded]
    if (!models.length) {
      return { ok: true, status: 'nothing_recorded', code: 0, body: {},
        note: 'no models were recorded as loaded before the window' }
    }
    const failures: Array<Record<string, unknown>> = []
    for (const model of models) {
      try {
        const out = await this.runner([lms, 'load', model], 600_000)
        if (out.returncode !== 0) {
          failures.push({ model, rc: out.returncode, stderr: out.stderr.trim().slice(0, 200) })
        }
      } catch (exc) {
        failures.push({ model, rc: 1, error: String((exc as Error)?.message ?? exc) })
      }
    }
    if (!failures.length) return { ok: true, status: 'loaded', code: 0, body: { models }, note: '' }
    return { ok: false, status: 'partial', code: 1, body: { models, failures }, note: '' }
  }

  async reserve(): Promise<ReserveResult> {
    return { ok: false, status: 'unsupported', code: 0, body: {}, insufficient: false }
  }

  async reserveRelease(): Promise<CallResult> {
    return { ok: false, status: 'unsupported', code: 0, body: {} }
  }

  async capabilities(): Promise<Capabilities> {
    if (this.caps === null) {
      const lms = this.cli()
      this.caps = {
        unload: Boolean(lms), loadProactive: Boolean(lms),
        reserve: 'unsupported', watch: Boolean(lms),
        note: lms
          ? 'control plane = lms CLI (load/unload/ps); REST :1234 is inference-only; no runtime VRAM resize API'
          : 'lms CLI not found (PATH or %USERPROFILE%\\.lmstudio\\bin)',
      }
    }
    return this.caps
  }

  async watch(): Promise<WatchResult> {
    const [models] = await this.ps()
    return { state: models.length ? 'loaded' : 'idle', vramFreeMib: null, onCard: models.length > 0, busy: false }
  }
}

// ---------------- Ollama：REST :11434（/api/tags /api/ps）+ `ollama stop` CLI ----------------

export class OllamaAdapter implements LlmAdapter {
  readonly name = 'ollama' as const
  readonly loadProactive = false
  readonly autoLoadNote = 'Ollama auto-loads on request'
  private caps: Capabilities | null = null

  constructor(
    readonly base = DEFAULT_OLLAMA,
    private readonly runner: CliRunner = defaultRunner,
  ) {}

  private cli(): string | null {
    return findCli('ollama', 'Programs\\Ollama\\ollama.exe')
  }

  async probe(): Promise<ProbeResult> {
    const [code] = await httpJson(this.base, '/api/tags', '', null, 15_000)
    return { up: code === 200, code, authFailed: false, error: '', state: { serverUp: code === 200 } }
  }

  private async loaded(): Promise<[string[], number]> {
    const [code, body] = await httpJson(this.base, '/api/ps', '', null, 15_000)
    if (code !== 200) return [[], code]
    const rows = Array.isArray(body.models) ? body.models : []
    const names: string[] = []
    for (const row of rows) {
      if (row !== null && typeof row === 'object') {
        const name = (row as Record<string, unknown>).name
        if (name) names.push(String(name))
      }
    }
    return [names, code]
  }

  async unload(): Promise<CallResult> {
    const cli = this.cli()
    if (!cli) return { ok: false, status: 'cli_missing', code: 0, body: {} }
    const [names] = await this.loaded()
    if (!names.length) return { ok: true, status: 'not loaded', code: 0, body: {} }
    const failures: Array<Record<string, unknown>> = []
    for (const name of names) {
      try {
        const out = await this.runner([cli, 'stop', name], 120_000)
        if (out.returncode !== 0) {
          failures.push({ model: name, rc: out.returncode, stderr: out.stderr.trim().slice(0, 200) })
        }
      } catch (exc) {
        failures.push({ model: name, rc: 1, error: String((exc as Error)?.message ?? exc) })
      }
    }
    if (!failures.length) return { ok: true, status: 'unloaded', code: 0, body: { models: names } }
    return { ok: false, status: 'partial', code: 1, body: { models: names, failures } }
  }

  async load(): Promise<LoadResult> {
    return { ok: true, status: 'auto_on_request', code: 0, body: {},
      note: 'Ollama loads on request (keep_alive); no proactive load' }
  }

  async reserve(): Promise<ReserveResult> {
    return { ok: false, status: 'unsupported', code: 0, body: {}, insufficient: false }
  }

  async reserveRelease(): Promise<CallResult> {
    return { ok: false, status: 'unsupported', code: 0, body: {} }
  }

  async capabilities(): Promise<Capabilities> {
    if (this.caps === null) {
      const cli = this.cli()
      this.caps = {
        unload: Boolean(cli), loadProactive: false,
        reserve: 'unsupported', watch: true,
        note: cli
          ? 'control plane = REST :11434 (probe/ps) + `ollama stop` CLI (unload); no runtime VRAM resize'
          : 'ollama CLI not found (PATH or %LOCALAPPDATA%\\Programs\\Ollama)',
      }
    }
    return this.caps
  }

  async watch(): Promise<WatchResult> {
    const [names] = await this.loaded()
    return { state: names.length ? 'loaded' : 'idle', vramFreeMib: null, onCard: names.length > 0, busy: false }
  }
}

// ---------------- 探测与解析（auto 歧义 / 不可用都是显式码） ----------------

/** 一家算在跑的判据：strata 答 /metrics（200 或 401 = 要密钥，仍是 Strata）；
 *  lmstudio / ollama 探测口回 200；传输失败（0）恒不算。 */
function responds(name: ProviderName, code: number): boolean {
  if (code === 0) return false
  if (name === 'strata') return code === 200 || code === 401
  return code === 200
}

export async function detectProviders(
  bases?: Partial<Record<ProviderName, string>>,
): Promise<Array<[ProviderName, string]>> {
  const resolved: Record<ProviderName, string> = { ...DEFAULT_BASES, ...(bases ?? {}) }
  const found: Array<[ProviderName, string]> = []
  for (const name of PROVIDERS) {
    const base = resolved[name]
    if (!base) continue
    const [code] = await httpJson(base, PROBE_PATHS[name], '', null, PROBE_TIMEOUT_MS)
    if (responds(name, code)) found.push([name, base])
  }
  return found
}

export interface ResolveOptions {
  bases?: Partial<Record<ProviderName, string>>
  apiKey?: string
  runner?: CliRunner
}

/** 按名建适配器："none" → null（没有 LLM 要协调）；"auto" 探已知口取响应的一个 ——
 *  多个同响 = 显式 provider_ambiguous（要点名，不静默选）；全不应 = provider_unavailable。 */
export async function resolveProvider(request: string, opts: ResolveOptions = {}): Promise<LlmAdapter | null> {
  const name = String(request ?? '')
  if (name !== 'auto' && name !== 'none' && !(PROVIDERS as readonly string[]).includes(name)) {
    throw new LlmWindowError(CODE_BAD_PROVIDER,
      `provider 只认 ${PROVIDER_REQUESTS.join(' / ')}：${name || '(空)'}`)
  }
  const bases: Record<ProviderName, string> = { ...DEFAULT_BASES, ...(opts.bases ?? {}) }
  if (name === 'none') return null
  let chosen: ProviderName
  if (name === 'auto') {
    const found = await detectProviders(bases)
    if (!found.length) {
      throw new LlmWindowError(CODE_PROVIDER_UNAVAILABLE,
        '本机没有 LLM provider 在跑（strata:8080 / lmstudio:1234 / ollama:11434 都不应）；'
        + '没有 LLM 要协调时把设置 llm_window 调回 off')
    }
    if (found.length > 1) {
      throw new LlmWindowError(CODE_PROVIDER_AMBIGUOUS,
        `多家 LLM 同时在跑：${found.map(([n, b]) => `${n} (${b})`).join('、')} —— 要点名一家（不静默选）`)
    }
    chosen = found[0]![0]
  } else {
    chosen = name as ProviderName
  }
  const base = bases[chosen] || DEFAULT_BASES[chosen]
  if (chosen === 'strata') return new StrataAdapter(base, opts.apiKey ?? '')
  if (chosen === 'lmstudio') return new LmStudioAdapter(base, opts.runner)
  return new OllamaAdapter(base, opts.runner)
}

// ---------------- 窗口管理器：在飞计数 + 终态驱动恢复 ----------------

export interface WindowOptions extends ResolveOptions {
  /** 'auto'|'elastic'|'unload'|'off'，缺省 'auto'（= 全卸载，harness 同口径）。 */
  mode?: string
  /** 协调哪一家：'auto'|'strata'|'lmstudio'|'ollama'|'none'，缺省 'auto'（探已知口）。 */
  provider?: string
  /** elastic 档要的 reserve（MiB）；缺省 DEFAULT_RESERVE_MIB（harness 同值）。 */
  reserveMib?: number
  /** 异步作业追踪：终态（noteSnapshots 看到 succeeded/failed/cancelled）触发恢复。 */
  jobId?: string
  /** 调用方已解析好的适配器（测试缝 / 持有者复用）；给了就跳过 resolve。 */
  adapter?: LlmAdapter | null
  /** 卸载 busy 重试的截止（毫秒）；缺省 180s（harness --window-timeout-s 同值）。 */
  windowTimeoutMs?: number
}

export interface WindowRecord {
  provider: string
  requestedMode: string
  modeUsed: string
  modeNote?: string
  capabilities: Capabilities | null
  stateBefore: Record<string, unknown>
  keySource?: string
  unloadCall?: { status: number; body: Record<string, unknown> }
  reserveCall?: { status: number; body: Record<string, unknown>; result: string }
  reserveFellBack?: string
  wantCacheMib?: number
  openedAt: number
  jobs: string[]
}

export interface RestoreReport {
  mode: string
  ok: boolean
  seconds: number
  detail: Record<string, unknown>
}

export class LlmWindowManager {
  private inFlight = 0
  private current: WindowRecord | null = null
  private currentAdapter: LlmAdapter | null = null
  private readonly jobIndex = new Map<string, WindowRecord>()
  /** 最近一次恢复的明账（观测位；恢复失败也落这里，ok=false）。 */
  lastRestore: RestoreReport | null = null

  get state(): { inFlight: number; open: boolean; provider: string | null; modeUsed: string | null; jobs: string[] } {
    return {
      inFlight: this.inFlight,
      open: this.current !== null,
      provider: this.current?.provider ?? null,
      modeUsed: this.current?.modeUsed ?? null,
      jobs: this.current ? [...this.current.jobs] : [],
    }
  }

  /** 开窗：解析 provider → probe → capabilities → 按档缩/卸。窗口已开时并发作业加入同一窗
   *  （不再探不再卸）。显式失败一律抛 LlmWindowError（code 上屏），不静默。 */
  async open(opts: WindowOptions = {}): Promise<WindowRecord> {
    const mode = String(opts.mode ?? 'auto')
    if (!(MODES as readonly string[]).includes(mode)) {
      throw new LlmWindowError('llm_window_mode_invalid', `mode 只认 ${MODES.join(' / ')}：${mode}`)
    }
    if (this.current !== null && this.inFlight > 0) {
      this.inFlight += 1
      if (opts.jobId) this.bind(this.current, opts.jobId)
      return this.current
    }
    const rec: WindowRecord = {
      provider: '', requestedMode: mode, modeUsed: mode,
      capabilities: null, stateBefore: {}, openedAt: Date.now(), jobs: [],
    }
    if (mode === 'off') {
      rec.modeUsed = 'off'
      rec.modeNote = 'off: no LLM coordination'
      this.current = rec
      this.currentAdapter = opts.adapter ?? null
      this.inFlight += 1
      if (opts.jobId) this.bind(rec, opts.jobId)
      return rec
    }
    const resolved = opts.adapter ?? await resolveProvider(String(opts.provider ?? 'auto'), opts)
    if (resolved === null) {
      // provider=none：不协调任何 LLM —— 与 off 档同形（落 mode_note，不静默）。
      rec.modeUsed = 'off'
      rec.modeNote = 'provider=none: no LLM to coordinate'
      this.current = rec
      this.currentAdapter = null
      this.inFlight += 1
      if (opts.jobId) this.bind(rec, opts.jobId)
      return rec
    }
    const adapter = resolved
    rec.provider = adapter.name
    const probe = await adapter.probe()
    // 鉴权失败先判（Strata 401 = up 但 key 不对：显式拒，不拿坏 key 继续走）。
    if (probe.authFailed) {
      throw new LlmWindowError(CODE_AUTH_FAILED,
        `${adapter.name} 鉴权失败：填 api key（设置 → 模型（LLM））或 env STRATA_API_KEY`)
    }
    if (!probe.up) {
      throw new LlmWindowError(CODE_PROVIDER_UNAVAILABLE,
        `${adapter.name} 探测失败：${probe.error || `code ${probe.code}`}`)
    }
    rec.stateBefore = probe.state ?? {}
    if (typeof (adapter as Partial<KeyedAdapter>).keySource === 'function') {
      rec.keySource = (adapter as KeyedAdapter).keySource()
    }
    rec.capabilities = await adapter.capabilities()

    if (mode === 'auto') {
      rec.modeUsed = 'unload'
      rec.modeNote = 'auto 缺省全卸载（LLM 卸载，干净卡）'
    } else if (mode === 'elastic') {
      const reserveMib = opts.reserveMib ?? DEFAULT_RESERVE_MIB
      const res = await adapter.reserve(reserveMib)
      rec.reserveCall = { status: res.code, body: res.body, result: res.status }
      if (res.ok) {
        rec.modeUsed = 'elastic'
        const full = typeof res.body.expert_cache_full_mib === 'number' ? res.body.expert_cache_full_mib : 0
        rec.wantCacheMib = full || (typeof rec.stateBefore.expertCacheMib === 'number' ? rec.stateBefore.expertCacheMib : 0) || undefined
      } else if (res.status === 'unsupported') {
        // 显式回落（不 die 不静默）：引擎的 VRAM 命令拒绝（实测 400 = 未带 --vram-elastic 启动）。
        rec.reserveFellBack = CODE_RESERVE_UNSUPPORTED_FELL_BACK
        rec.modeUsed = 'unload'
        rec.modeNote = `${CODE_RESERVE_UNSUPPORTED_FELL_BACK}: engine's VRAM command refused (${res.code} ${briefError(res.body)}); falling back to full unload`
      } else if (res.status === 'insufficient') {
        rec.reserveFellBack = CODE_RESERVE_INSUFFICIENT_FELL_BACK
        rec.modeUsed = 'unload'
        rec.modeNote = `${CODE_RESERVE_INSUFFICIENT_FELL_BACK}: engine floor left ${String(res.body.vram_free_mib ?? '?')}MiB < ${reserveMib}MiB; falling back to full unload`
      } else {
        throw new LlmWindowError(
          res.status === 'busy' ? CODE_BUSY : 'llm_window_reserve_failed',
          `reserve -> ${res.status} ${res.code} ${briefError(res.body)}`)
      }
    }
    // mode === 'unload'：requestedMode 即 modeUsed，不动
    if (rec.modeUsed === 'unload') {
      const res = await this.unloadWithRetry(adapter, rec, opts.windowTimeoutMs ?? 180_000)
      rec.unloadCall = { status: res.code, body: res.body }
    }
    this.current = rec
    this.currentAdapter = adapter
    this.inFlight += 1
    if (opts.jobId) this.bind(rec, opts.jobId)
    // 开窗落账：哪档、哪家、回落没有 —— 事后能追「这一发为什么走了全卸载」。
    logLine(rec.reserveFellBack ? 'warn' : 'info', LOG_SOURCE,
      `窗口已开 provider=${rec.provider} mode=${rec.modeUsed} requested=${rec.requestedMode}`
      + (rec.reserveFellBack ? ` fell_back=${rec.reserveFellBack} note=${rec.modeNote ?? ''}` : '')
      + (rec.reserveCall ? ` reserve=${rec.reserveCall.status} ${rec.reserveCall.result}` : ''))
    return rec
  }

  /** 把作业绑到当前窗口（open 之后拿到 id 才绑：引擎的 submit 是异步的）。 */
  track(jobId: string): boolean {
    const id = String(jobId ?? '')
    if (!id || this.current === null || this.inFlight === 0) return false
    this.bind(this.current, id)
    return true
  }

  private bind(rec: WindowRecord, jobId: string): void {
    if (!rec.jobs.includes(jobId)) rec.jobs.push(jobId)
    this.jobIndex.set(jobId, rec)
  }

  private async unloadWithRetry(adapter: LlmAdapter, rec: WindowRecord, timeoutMs: number): Promise<CallResult> {
    const deadline = Date.now() + timeoutMs
    for (;;) {
      const res = await adapter.unload()
      if (res.ok) return res
      if (res.code === 409 || res.status === 'busy') {
        if (Date.now() > deadline) {
          throw new LlmWindowError(CODE_BUSY,
            `${adapter.name} 持续忙（409 busy），开不了窗：${briefError(res.body)}`)
        }
        await sleep(POLL_MS)
        continue
      }
      throw new LlmWindowError('llm_window_unload_failed',
        `卸载失败 -> ${res.code} ${res.status} ${briefError(res.body)}`)
    }
  }

  /** 快照进账（jobs 轮询 / jobs/{id} / SSE final 三路共用）：追踪中的作业到终态 → 计数减一；
   *  归零才恢复。返回最近触发的恢复报告（没触发 = null）。 */
  async noteSnapshots(body: unknown): Promise<RestoreReport | null> {
    if (body === null || typeof body !== 'object') return null
    const rows: Array<Record<string, unknown>> = []
    const record = body as Record<string, unknown>
    if (Array.isArray(record.jobs)) {
      for (const item of record.jobs) {
        if (item !== null && typeof item === 'object' && !Array.isArray(item)) rows.push(item as Record<string, unknown>)
      }
    } else {
      rows.push(record)
    }
    let report: RestoreReport | null = null
    for (const snap of rows) {
      const id = String(snap.id ?? '')
      if (!id || !this.jobIndex.has(id)) continue
      if (!TERMINAL.has(String(snap.status ?? ''))) continue
      const closed = await this.closeJob(id)
      if (closed) report = closed
    }
    return report
  }

  private async closeJob(jobId: string): Promise<RestoreReport | null> {
    this.jobIndex.delete(jobId)
    const rec = this.current
    if (rec) rec.jobs = rec.jobs.filter((j) => j !== jobId)
    this.inFlight = Math.max(0, this.inFlight - 1)
    if (this.inFlight > 0 || this.current === null) return null
    return this.restore()
  }

  /** 手动收账（开窗后转发失败、拿不到作业 id 的那一发）：计数减一，归零恢复。 */
  async release(): Promise<RestoreReport | null> {
    this.inFlight = Math.max(0, this.inFlight - 1)
    if (this.inFlight > 0 || this.current === null) return null
    return this.restore()
  }

  private async restore(): Promise<RestoreReport> {
    const rec = this.current as WindowRecord
    const adapter = this.currentAdapter
    const t0 = Date.now()
    const seconds = (): number => Math.round((Date.now() - t0) / 100) / 10
    let report: RestoreReport
    try {
      if (adapter === null || rec.modeUsed === 'off') {
        report = { mode: rec.modeUsed, ok: true, seconds: 0, detail: { skipped: 'no restore step for this mode' } }
      } else if (rec.modeUsed === 'elastic') {
        report = await this.restoreElastic(adapter, rec, seconds)
      } else if (adapter.loadProactive) {
        const res = await adapter.load()
        report = { mode: 'unload', ok: res.ok, seconds: seconds(),
          detail: { load: { status: res.code, ok: res.ok, body: res.body, note: res.note } } }
      } else {
        report = { mode: 'unload', ok: true, seconds: 0,
          detail: { skipped: `no proactive load: ${adapter.autoLoadNote}` } }
      }
    } catch (exc) {
      // 恢复失败也要落明账（不静默）：LLM 可能还躺着，上屏给去处。
      report = { mode: rec.modeUsed, ok: false, seconds: seconds(),
        detail: { error: String((exc as Error)?.message ?? exc),
          note: '恢复失败：LLM 可能还不在卡上，去监控页手动 Load' } }
    }
    this.current = null
    this.currentAdapter = null
    this.lastRestore = report
    // 恢复落账：档 / 成没成 / 花了几秒 —— 弹性与全卸载的耗时差是调门槛与选档的依据。
    logLine(report.ok ? 'info' : 'warn', LOG_SOURCE,
      `窗口已收 provider=${rec.provider} mode=${report.mode} ok=${report.ok} ${report.seconds}s`
      + (report.ok ? '' : ` error=${String(report.detail.error ?? '')}`)
      + (typeof report.detail.cacheGate === 'string' ? ` cache_gate=${String(report.detail.cacheGate)}` : ''))
    return report
  }

  /** 弹性恢复门（harness P1.4 同口径）：reserveRelease 200（ok 或 not loaded）**且**
   *  expert cache 填回窗口前基线的 ≥60%；没填回判失败（热身期抢显存的教训）。
   *  基线缺失 = cache_gate=unavailable（不当缓存在的证据，也不因此硬失败）。 */
  private async restoreElastic(adapter: LlmAdapter, rec: WindowRecord, seconds: () => number): Promise<RestoreReport> {
    const res = await adapter.reserveRelease()
    const cache = typeof res.body.expert_cache_mib === 'number' ? res.body.expert_cache_mib : null
    const applied = rec.reserveCall?.result === 'ok'
    const want = applied
      ? (rec.wantCacheMib || (typeof rec.stateBefore.expertCacheMib === 'number' ? rec.stateBefore.expertCacheMib : 0) || 0)
      : (rec.wantCacheMib || 0)
    let filled: boolean | null = null
    let cacheGate: string
    if (want) {
      filled = (cache ?? 0) >= 0.6 * want
      cacheGate = filled ? 'ok' : 'below-60%'
    } else {
      cacheGate = 'unavailable'
    }
    // "not loaded" 也算恢复成功：预留已交还（装载时生效），模型下次会话自动载回
    const ok = (res.status === 'ok' || res.status === 'not loaded') && (!want || filled === true)
    return {
      mode: 'elastic', ok, seconds: seconds(),
      detail: {
        status: res.code, body: res.body,
        expertCacheMibAfter: cache,
        vramFreeMibAfter: typeof res.body.vram_free_mib === 'number' ? res.body.vram_free_mib : null,
        cacheRefilled: filled, cacheGate,
      },
    }
  }
}

/**
 * 机器级共享管理器：一张卡一个 LLM —— engine_proxy 的生成两发与 providers 的三条腿
 * （inhouse / tela / comfyui）共用同一枚，在飞计数必须全局一本账。两份实例 = 两本账：
 * A 的作业还在跑、B 收账把 LLM 载回来，B 的恢复就踩了 A 的窗口期。
 * 测试各自 new 实例，不碰这枚（vitest 每文件独立模块注册，跨文件不串）。
 */
export const sharedManager = new LlmWindowManager()

/**
 * 生成路由共用：提交前开窗。mode=off 或闸门拦着（503 那一发本来就进不了队，不抢窗）
 * → 不开（返回 false）。显式失败抛 LlmWindowError（code 上屏），调用方折信封。
 */
export async function openWindowForSubmit(
  mgr: LlmWindowManager, mode: string, gateOpen: boolean,
): Promise<boolean> {
  if (mode === 'off' || !gateOpen) return false
  await mgr.open({ mode })
  return true
}

/**
 * 生成路由共用：submit 回执收账。作业 id 是 submit 之后才有的（异步语义）——
 * 有 id 就绑窗；没有（错误形状）手动收账（release），不留窗悬空。
 */
export function settleSubmitOutcome(mgr: LlmWindowManager, opened: boolean, body: unknown): void {
  if (!opened) return
  const id = body !== null && typeof body === 'object' && !Array.isArray(body)
    ? String((body as Record<string, unknown>).id ?? '')
    : ''
  if (id) {
    mgr.track(id)
  } else {
    void mgr.release().catch(() => undefined)
  }
}