/**
 * provider / 引擎健康漂移账（借鉴 Agent-Reach 的「上次还好现在坏了」）：
 *
 * - 状态真源 `<数据根>/cache/provider_health.json`：每腿一行 `{state, code, message, ts}`；
 *   state ∈ ok / missing / broken / not_started / unknown。
 * - 变化账 `<数据根>/logs/provider-changes.jsonl`：只在 state **变化**时追加
 *   `{ts, leg, from, to, code, message}`；读侧照 readAudit 口径（新在前 + limit/offset +
 *   坏行跳过计 skipped）。写失败只 warn 不带崩（task_center 同口径）。
 * - 巡检范围 = 配置过的家（「配置过 = 被选」）：neolab 恒在（缺省家）∪
 *   tela（tela_exe 非空或 tela_mode=serve）∪ comfyui（comfyui_base_url 或 comfyui_exe 非空）。
 *   没配置的家永不探、永不入账、永不出日志。配置热生效：每轮巡检现读设置。
 * - 腿离开集合（用户清掉配置）= 静默摘账：删状态条目、不记变化、不出日志
 *   （用户自己的动作不是漂移）；腿新进入集合 = 按冷启动建基线（首发不报漂移）。
 * - unknown（读不出 / 装配中）不入变化账、也不覆盖上一已知态（防抖动刷屏）。
 *
 * `probeLeg` 是单腿探测的唯一实现（GET /studio/providers 行生成、P2 能力面、巡检三处共用，
 * 不抄第二份）；`probeAllLegs` = 全家封装只给按需面。映射表吃现成探测结果
 * （引擎句柄三态 / 适配器 probe / 管理腿 proc 状态），不新造判据。
 */
import fs from 'node:fs'
import path from 'node:path'
import * as paths from '../paths.ts'
import { asciiOnly, logLine } from '../diag_log.ts'
import {
  PROVIDERS, PROVIDER_NEOLAB, PROVIDER_TELA, PROVIDER_COMFYUI,
  providerTaggedText, type ProviderDetail, type ProviderId,
} from './types.ts'
import { providerConfig, type ProviderConfig } from './config.ts'
import { cachedAdapter } from './registry.ts'
import { comfyuiProcStatus } from './comfyui_serve.ts'
import { telaServeStatus } from './tela_serve.ts'
import type { StudioService } from '../../kernel/studio.ts'

export const HEALTH_STATES = ['ok', 'missing', 'broken', 'not_started', 'unknown'] as const
export type HealthState = (typeof HEALTH_STATES)[number]

/** 状态真源的一行（每腿一枚）。 */
export interface HealthEntry {
  state: HealthState
  code: string
  message: string
  ts: string
}

/** 单腿探测结果：现有行形状（providers 路由消费位不动）+ 漂移账判据。 */
export interface LegProbe {
  row: Record<string, unknown>
  state: HealthState
  code: string
  message: string
}

/** 变化账的一行。 */
export interface ChangeRow {
  ts: string
  leg: string
  from: string
  to: string
  code: string
  message: string
}

export function healthPath(): string {
  return path.join(paths.cacheDir(), 'provider_health.json')
}

export function changesPath(): string {
  return path.join(paths.logsDir(), 'provider-changes.jsonl')
}

/**
 * 巡检范围 = 配置过的家（「配置过 = 被选」）：没配置的家永不探、永不入账、永不出日志
 * （无关日志的根）。配置热生效：每轮巡检现读设置，改动下一轮就换集。
 */
export function activeLegs(cfg: Record<string, unknown>): string[] {
  const legs = [PROVIDER_NEOLAB]
  if (String(cfg.tela_exe ?? '').trim() !== '' || String(cfg.tela_mode ?? '').trim() === 'serve') {
    legs.push(PROVIDER_TELA)
  }
  if (String(cfg.comfyui_base_url ?? '').trim() !== '' || String(cfg.comfyui_exe ?? '').trim() !== '') {
    legs.push(PROVIDER_COMFYUI)
  }
  return legs
}

/** 引擎句柄三态读（null = 句柄未建立）。 */
export interface EngineRead {
  ready: boolean
  unavailable: { code?: string; message?: string } | null
}

/** 管理腿 proc 状态读（归一形状；ok=false = 读不出）。 */
export interface ProcStatusRead {
  ok: boolean
  running: boolean
  ready: boolean | null
  port: number
  started_at: number
}

/** neolab 腿映射：ready → ok / unavailable 带码 → broken / starting → unknown（不记抖动）。 */
export function mapNeolab(read: EngineRead | null): { state: HealthState; code: string; message: string } {
  if (read === null) return { state: 'unknown', code: 'engine_unavailable', message: 'engine handle not established' }
  if (read.ready) return { state: 'ok', code: '', message: '' }
  if (read.unavailable) {
    return { state: 'broken', code: String(read.unavailable.code ?? ''), message: String(read.unavailable.message ?? '') }
  }
  return { state: 'unknown', code: 'engine_starting', message: 'engine assembling' }
}

/** tela cli 腿映射：exe 缺 → missing；在 → ok（吃现成适配器 probe 结果）。 */
export function mapTelaCli(unavail: ProviderDetail | null): { state: HealthState; code: string; message: string } {
  if (unavail === null) return { state: 'ok', code: '', message: '' }
  return { state: 'missing', code: unavail.code, message: unavail.message }
}

/** tela serve 腿映射：proc 未跑 → not_started；跑了但探针失败 → broken；就绪 → ok。 */
export function mapTelaServe(
  unavail: ProviderDetail | null,
  proc: ProcStatusRead | null,
): { state: HealthState; code: string; message: string } {
  if (proc === null || !proc.ok) return { state: 'unknown', code: 'proc_status_failed', message: 'tela serve proc status unreadable' }
  if (!proc.running) return { state: 'not_started', code: 'proc_not_started', message: 'tela serve proc not running' }
  if (unavail === null) return { state: 'ok', code: '', message: '' }
  return { state: 'broken', code: unavail.code, message: unavail.message }
}

/** comfyui 腿映射：exe 未设且探不通 → missing；管理腿 proc 未跑 → not_started；应答报错 → broken；200 → ok。 */
export function mapComfyui(
  exeSet: boolean,
  unavail: ProviderDetail | null,
  proc: ProcStatusRead | null,
): { state: HealthState; code: string; message: string } {
  if (unavail === null) return { state: 'ok', code: '', message: '' }
  if (!exeSet) return { state: 'missing', code: unavail.code, message: unavail.message }
  if (proc === null || !proc.ok) return { state: 'unknown', code: 'proc_status_failed', message: 'comfyui proc status unreadable' }
  if (!proc.running) return { state: 'not_started', code: 'proc_not_started', message: 'comfyui proc not running' }
  return { state: 'broken', code: unavail.code, message: unavail.message }
}

// ---------------- 注入缝（测试直打；缺省 = 生产链路） ----------------

export interface HealthDeps {
  /** 引擎句柄三态读（null = 句柄未建立）。 */
  engine: () => EngineRead | null
  /** 单腿适配器 probe（null = 可用；detail = 显式失败）。 */
  probe: (id: ProviderId) => Promise<ProviderDetail | null>
  /** tela serve 管理腿 proc 状态（null = 读不出）。 */
  telaServe: () => Promise<ProcStatusRead | null>
  /** comfyui 管理腿 proc 状态（null = 读不出）。 */
  comfyProc: () => Promise<ProcStatusRead | null>
  /** 当前设置（热生效：每轮现读）。 */
  config: () => Record<string, unknown>
}

let overrideDeps: Partial<HealthDeps> | null = null

/** 测试缝：整组替换注入函数；传 null 回生产链路。 */
export function __setHealthDeps(deps: Partial<HealthDeps> | null): void {
  overrideDeps = deps
}

function normalizeProc(
  st: { ok: boolean; running?: boolean; ready?: boolean | null; port?: number; started_at?: number },
): ProcStatusRead {
  return {
    ok: st.ok,
    running: st.ok ? Boolean(st.running) : false,
    ready: st.ok ? (st.ready ?? null) : null,
    port: st.ok ? Number(st.port) || 0 : 0,
    started_at: st.ok ? Number(st.started_at) || 0 : 0,
  }
}

function defaultDeps(svc: StudioService): HealthDeps {
  const config = (): Record<string, unknown> => {
    try {
      return (svc.config.current() ?? {}) as Record<string, unknown>
    } catch {
      return {}
    }
  }
  return {
    engine: () => {
      const handle = svc.engineHandle
      if (!handle) return null
      return { ready: handle.ready, unavailable: handle.unavailable }
    },
    probe: async (id) => {
      const cfg = providerConfig(config())
      return cachedAdapter(id, cfg, paths.modelRoot(), paths.outRoot()).probe()
    },
    telaServe: async () => {
      const st = await telaServeStatus(providerConfig(config()))
      return normalizeProc(st)
    },
    comfyProc: async () => {
      const st = await comfyuiProcStatus(providerConfig(config()))
      return normalizeProc(st)
    },
    config,
  }
}

function depsOf(svc: StudioService): HealthDeps {
  return { ...defaultDeps(svc), ...(overrideDeps ?? {}) }
}

// ---------------- 单腿探测（唯一实现） ----------------

/**
 * 单腿探测一份共用：返回现有行形状（providers 路由消费位不动）+ 漂移账判据。
 * 探测炸了 = unknown（不入变化账），行形状照旧显式不可用（不静默）。
 */
export async function probeLeg(svc: StudioService, leg: string): Promise<LegProbe> {
  const deps = depsOf(svc)
  try {
    if (leg === PROVIDER_NEOLAB) {
      const read = deps.engine()
      const mapped = mapNeolab(read)
      return {
        row: {
          id: leg,
          available: read !== null && read.ready,
          detail: read?.unavailable ?? null,
          degraded: [],
          mode: 'neolab',
        },
        ...mapped,
      }
    }
    const cfg = providerConfig(deps.config())
    if (leg === PROVIDER_TELA) {
      const unavail = await deps.probe(PROVIDER_TELA)
      const row: Record<string, unknown> = {
        id: leg,
        available: unavail === null,
        detail: unavail,
        degraded: ['metrics', 'provenance', 'determinism', 'session_ledger'],
        mode: cfg.telaMode,
      }
      // tela 只有 serve 形态有常驻进程：未启动可以主动起（与 comfyui 同一管理腿口径）。
      let mapped = mapTelaCli(unavail)
      if (cfg.telaMode === 'serve') {
        const proc = await deps.telaServe()
        if (proc !== null && proc.ok) {
          row.proc = {
            running: proc.running, ready: proc.ready, port: proc.port,
            started_at: proc.started_at, exe_set: fs.existsSync(cfg.telaExe),
          }
        }
        mapped = mapTelaServe(unavail, proc)
      }
      return { row, ...mapped }
    }
    // comfyui：常驻管理腿的状态照旧摆（界面把「未启动」与「不可用」分开说）。
    const unavail = await deps.probe(PROVIDER_COMFYUI)
    const row: Record<string, unknown> = {
      id: leg,
      available: unavail === null,
      detail: unavail,
      degraded: ['metrics', 'provenance', 'determinism', 'session_ledger'],
      mode: 'client',
    }
    const proc = await deps.comfyProc()
    if (proc !== null && proc.ok) {
      row.proc = {
        running: proc.running, ready: proc.ready, port: proc.port,
        started_at: proc.started_at, exe_set: Boolean(cfg.comfyuiExe),
      }
    }
    return { row, ...mapComfyui(Boolean(cfg.comfyuiExe), unavail, proc) }
  } catch (exc) {
    const text = providerTaggedText(leg, String(exc))
    logLine('error', leg, `probe failed: ${text}`)
    return {
      row: {
        id: leg,
        available: false,
        detail: { code: 'provider_unavailable', message: text },
        degraded: [],
        mode: '',
      },
      state: 'unknown',
      code: 'probe_failed',
      message: String(exc),
    }
  }
}

/** 全家探测（按需面：providers 路由与 P2 能力面用，选择器要摆全量行）。 */
export async function probeAllLegs(svc: StudioService): Promise<Array<LegProbe>> {
  const out: Array<LegProbe> = []
  for (const id of PROVIDERS) out.push(await probeLeg(svc, id as ProviderId))
  return out
}

// ---------------- 状态真源与变化账 ----------------

/** 读状态真源：`bad: true` = 文件在但读不出（回落重建 + warn 一次，不静默）；`bad: false` = 冷启动。 */
function readHealthFile(): { entries: Record<string, HealthEntry>; bad: boolean } {
  let text: string
  try {
    text = fs.readFileSync(healthPath(), 'utf8')
  } catch {
    return { entries: {}, bad: false }
  }
  let parsed: unknown
  try {
    parsed = JSON.parse(text)
  } catch {
    return { entries: {}, bad: true }
  }
  if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) {
    return { entries: {}, bad: true }
  }
  const entries: Record<string, HealthEntry> = {}
  for (const [leg, raw] of Object.entries(parsed as Record<string, unknown>)) {
    if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) continue
    const row = raw as Record<string, unknown>
    const state = HEALTH_STATES.includes(String(row.state) as HealthState)
      ? (String(row.state) as HealthState) : 'unknown'
    entries[leg] = {
      state,
      code: String(row.code ?? ''),
      message: String(row.message ?? ''),
      ts: String(row.ts ?? ''),
    }
  }
  return { entries, bad: false }
}

/** 写状态真源：内容与盘上相同就不写（30s 一拍的巡检不刷盘）。失败只 warn。 */
function writeHealthFile(entries: Record<string, HealthEntry>): void {
  const serialized = JSON.stringify(entries, null, 2)
  try {
    if (fs.readFileSync(healthPath(), 'utf8') === serialized) return
  } catch { /* 文件还没落过：写 */ }
  try {
    fs.mkdirSync(paths.cacheDir(), { recursive: true })
    fs.writeFileSync(healthPath(), serialized, 'utf8')
  } catch (exc) {
    console.warn(`[health] state file write failed (non-fatal): ${String(exc)}`)
  }
}

/** 变化账追加：失败只 warn（账不是巡检的成功判据）。 */
export function appendChange(row: ChangeRow): void {
  try {
    fs.mkdirSync(paths.logsDir(), { recursive: true })
    fs.appendFileSync(changesPath(), `${JSON.stringify(row)}\n`, 'utf8')
  } catch (exc) {
    console.warn(`[health] change ledger append failed (non-fatal): ${String(exc)}`)
  }
}

/**
 * 变化账读侧（照 readAudit 口径）：新在前 + limit / offset 分页；
 * 文件不在 = 零条（还没漂移过，不是错）；读不出的行跳过并计 skipped（明账，不静默）。
 */
export function readChanges(limit: number, offset = 0): {
  entries: ChangeRow[]
  total: number
  skipped: number
  limit: number
  offset: number
  path: string
} {
  let text = ''
  try {
    text = fs.readFileSync(changesPath(), 'utf8')
  } catch { /* 文件还没落过：零变化是常态 */ }
  const rows: ChangeRow[] = []
  let skipped = 0
  for (const line of text.split('\n')) {
    const trimmed = line.trim()
    if (!trimmed) continue
    try {
      const parsed: unknown = JSON.parse(trimmed)
      if (parsed !== null && typeof parsed === 'object' && !Array.isArray(parsed)) {
        const row = parsed as Record<string, unknown>
        rows.push({
          ts: String(row.ts ?? ''),
          leg: String(row.leg ?? ''),
          from: String(row.from ?? ''),
          to: String(row.to ?? ''),
          code: String(row.code ?? ''),
          message: String(row.message ?? ''),
        })
      } else {
        skipped += 1
      }
    } catch {
      skipped += 1
    }
  }
  return {
    entries: rows.slice().reverse().slice(offset, offset + limit),
    total: rows.length,
    skipped,
    limit,
    offset,
    path: changesPath(),
  }
}

let warnedBadFile = false

/** 测试钩子：清「坏文件已 warn」旗标（用例之间各自 warn 一次）。 */
export function resetHealthWarned(): void {
  warnedBadFile = false
}

function nowIso(): string {
  return new Date().toISOString()
}

/**
 * 一轮巡检：只探 activeLegs，与状态真源比对；变化 → logLine（英文 ASCII）+ 追加变化账；
 * 恢复（broken→ok）也记。unknown 不入账也不覆盖上一已知态（防抖动刷屏）；
 * 腿离开集合 = 静默摘账；腿新进入集合 = 冷启动基线（首发不报漂移）；
 * 坏状态文件 = 回落重建 + warn 一次（不静默）。返回本轮入账的变化清单。
 */
export async function sweepHealth(svc: StudioService): Promise<ChangeRow[]> {
  const deps = depsOf(svc)
  const legs = activeLegs(deps.config())
  const stored = readHealthFile()
  if (stored.bad && !warnedBadFile) {
    warnedBadFile = true
    logLine('warn', 'health', 'provider_health.json unreadable, rebuilding baseline (no drift reported this round)')
  }
  const entries = stored.entries
  // 腿离开集合（用户清掉配置）：静默摘账 —— 删状态条目、不记变化、不出日志。
  for (const leg of Object.keys(entries)) {
    if (!legs.includes(leg)) delete entries[leg]
  }
  const changes: ChangeRow[] = []
  const next: Record<string, HealthEntry> = {}
  for (const leg of legs) {
    const probe = await probeLeg(svc, leg)
    const prev = entries[leg]
    if (prev === undefined) {
      // 冷启动基线（腿新进入集合或首次探测）：落条目，不报漂移。
      next[leg] = { state: probe.state, code: probe.code, message: probe.message, ts: nowIso() }
      continue
    }
    if (probe.state === 'unknown') {
      // 无信息：不覆盖上一已知态、不入账（防抖动刷屏）。
      next[leg] = prev
      continue
    }
    if (prev.state === probe.state) {
      next[leg] = prev
      continue
    }
    const row: ChangeRow = {
      ts: nowIso(), leg, from: prev.state, to: probe.state,
      code: probe.code, message: probe.message,
    }
    changes.push(row)
    next[leg] = { state: probe.state, code: probe.code, message: probe.message, ts: row.ts }
  }
  writeHealthFile(next)
  for (const row of changes) {
    logLine('info', row.leg,
      `health changed: ${row.from} -> ${row.to}${row.code ? ` (${row.code})` : ''}`
      + `${row.message ? `: ${asciiOnly(row.message)}` : ''}`)
    appendChange(row)
  }
  return changes
}