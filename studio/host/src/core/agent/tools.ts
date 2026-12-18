/**
 * Agent 工具注册表（阶段 3.1 只读批；设计稿 studio/docs/phase3-agent-design.md）。
 *
 * 两条纪律：
 * - **工具 = 与 HTTP 路由同一份 core 服务的薄壳**：handler 只调 core 模块与引擎缝，
 *   不造第二份能力实现；失败抛 `AgentToolError`，code 与路由逐字同源（agent 侧可程序化分支）。
 *   路由载荷里的 `success` 位不进工具输出（MCP 的结果语义自带成败），其余键逐字镜像。
 * - **token 只进不出**：路由行上的 url/src 带 neo_token（前端拼直链用），工具输出一律剥掉
 *   —— agent 上下文不是凭据存放处；回环直链不带 token 也通。
 *
 * 每次调用追加审计 `<数据根>/logs/agent-audit.jsonl`（ts / tool / ok / code / ms / 参数 sha256 摘要）；
 * 审计写失败只 warn，不把工具带崩（task_center 同口径）。
 */
import crypto from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'
import { APP_NAME, APP_VERSION } from '../version.ts'
import { buildCaps } from '../caps.ts'
import * as canvas from '../canvas.ts'
import { cloudStatusPayload } from '../cloud.ts'
import * as cloud from '../cloud.ts'
import { forwardEngine, fetchJobSnapshot, pollJobEvents, gateBlocked, type ForwardOutcome, type JobFirst } from '../engine_forward.ts'
import * as llmWindow from '../llm_window.ts'
import * as files from '../files.ts'
import { strictInt } from '../fsutil.ts'
import * as fsutil from '../fsutil.ts'
import { isReady as llmReady } from '../llm.ts'
import { nextUploadSeq } from '../library.ts'
import * as media from '../media.ts'
import * as modelFamilies from '../model_families.ts'
import { scan as scanGaps } from '../model_catalog.ts'
import * as modelHub from '../model_hub.ts'
import * as provenance from '../provenance.ts'
import { logFilePath, logLine, logTail } from '../diag_log.ts'
import { memoryPayload, telemetryPayload } from '../sysinfo.ts'
import {
  TURBO_TABLE, expandTurbo, turboById, turboOptionOf, type TurboRow,
} from '../turbo.ts'
import {
  asciiOnly, runShellCommand, shellBgLogs, shellBgStatus, startShellBg, stopShellBg,
  SHELL_BG_LOGS_DEFAULT_BYTES, SHELL_TIMEOUT_DEFAULT_MS, SHELL_TIMEOUT_MAX_MS,
} from './shell.ts'
import * as paths from '../paths.ts'
import * as prompts from '../prompts.ts'
import * as recipes from '../recipes.ts'
import * as skills from '../skills.ts'
import { LIST_LIMIT, MAX_TASKS, listTasks, recordSnapshot } from '../task_center.ts'
import { statusPayload } from '../startup.ts'
import { ALLOWED_EXT, MAX_BYTES as UPLOAD_MAX_BYTES, UploadError, saveUpload } from '../uploads.ts'
import { engineVersion } from '../engine_version.ts'
import type { StudioService } from '../../kernel/studio.ts'
/** 工具失败：code 与对应路由的错误码逐字同源。 */
export class AgentToolError extends Error {
  readonly code: string

  constructor(code: string, message: string) {
    super(message)
    this.code = code
    this.name = 'AgentToolError'
  }
}

/**
 * 在飞的 agent 运行 id（agent_loop 起 / 收时设与清）：生成工具提交作业落任务中心时
 * 把运行 id 挂进行 request（``agent_run``），任务中心里引擎作业行与 agent 运行行
 * 因此能成对读出 —— 一次生成两本账是刻意的，关联位让这对行读成一件事。
 */
let activeRunId = ''

export function setActiveRun(id: string): void {
  activeRunId = String(id ?? '')
}

/** 作业快照落库：有在飞 agent 运行时 request 挂 ``agent_run``；没有照旧落。 */
function recordJobSnapshot(body: Record<string, unknown>): void {
  const snap = body as Parameters<typeof recordSnapshot>[0]
  if (activeRunId === '') {
    recordSnapshot(snap)
    return
  }
  const request = snap.request !== null && typeof snap.request === 'object' && !Array.isArray(snap.request)
    ? snap.request as Record<string, unknown> : {}
  recordSnapshot({ ...snap, request: { ...request, agent_run: activeRunId } })
}

/**
 * LLM 窗口（agent 工具缝与生成路由同口径）：生成提交前开窗口（mode=off 或闸门拦着
 * 不抢窗）；回执收账（有作业 id 绑窗，错误形状手动 release 不悬空）；
 * 终态由循环在生成腿收口处 noteSnapshots 进账（机器级 sharedManager 一本账）。
 */
async function openWindowForGen(
  svc: StudioService, family: string, quant?: string, ditFile?: string, lora?: string[],
): Promise<boolean> {
  let mode = 'auto'
  try {
    mode = String(svc.config.current().llm_window ?? 'auto')
  } catch {
    mode = 'auto'
  }
  if (mode === 'off' || gateBlocked(svc.engineHandle) !== null) return false
  await llmWindow.sharedManager.open({ mode, family, familyApi: svc.engine, quant, ditFile, lora })
  return true
}

/** Generation-leg submission: open window (family threshold) → forward → settle account; on explicit failure, release first to avoid dangling the window. */
async function submitGen(
  svc: StudioService, suffix: 'image/generate' | 'video/generate', payload: Record<string, unknown>,
): Promise<Record<string, unknown>> {
  const forwarded = withLoraField(withModelField(payload))
  const models = forwarded.models
  const ditFile = models !== null && typeof models === 'object' && !Array.isArray(models)
    ? String((models as Record<string, unknown>).dit ?? '')
    : ''
  const lora = Array.isArray(forwarded.lora) ? llmWindow.loraPathsOf(forwarded.lora) : []
  const opened = await openWindowForGen(
    svc, String(forwarded.family ?? ''), String(forwarded.quant ?? ''), ditFile, lora)
  let outcome: ForwardOutcome
  try {
    outcome = await forwardEngine(svc, 'POST', suffix, { bodyText: JSON.stringify(forwarded) })
  } catch (exc) {
    if (opened) void llmWindow.sharedManager.release().catch(() => undefined)
    throw exc
  }
  const err = engineErrorOf(outcome)
  if (err !== null) {
    if (opened) void llmWindow.sharedManager.release().catch(() => undefined)
    throw err
  }
  llmWindow.settleSubmitOutcome(llmWindow.sharedManager, opened, outcome.body)
  const body = (outcome.body ?? {}) as Record<string, unknown>
  recordJobSnapshot(body)
  return body
}

export interface AgentTool {
  name: string
  description: string
  /** JSON Schema（MCP 工具入参）。 */
  inputSchema: Record<string, unknown>
  run(svc: StudioService, args: Record<string, unknown>): Promise<Record<string, unknown>>
  /** 写工具的事后审计补遗（删除前后快照等）；只读工具不给。 */
  auditDetail?(result: Record<string, unknown>, args: Record<string, unknown>): Record<string, unknown>
}

/** 深度剥 neo_token 查询参数：agent 输出里不留凭据（路由直链回环不带 token 也通）。 */
export function stripToken(value: unknown): unknown {
  if (typeof value === 'string') {
    if (!value.includes('neo_token=')) return value
    const q = value.indexOf('?')
    if (q < 0) return value
    const params = new URLSearchParams(value.slice(q + 1))
    if (!params.has('neo_token')) return value
    params.delete('neo_token')
    const rest = params.toString()
    return rest ? `${value.slice(0, q + 1)}${rest}` : value.slice(0, q)
  }
  if (Array.isArray(value)) return value.map((item) => stripToken(item))
  if (value !== null && typeof value === 'object') {
    const out: Record<string, unknown> = {}
    for (const [key, item] of Object.entries(value as Record<string, unknown>)) {
      out[key] = stripToken(item)
    }
    return out
  }
  return value
}

function argsDigest(args: unknown): string {
  return crypto.createHash('sha256').update(JSON.stringify(args ?? {}), 'utf8').digest('hex').slice(0, 16)
}

/** 审计落盘：失败只 warn（审计不是工具的成功判据）。 */
export function auditToolCall(
  tool: string,
  ok: boolean,
  code: string,
  ms: number,
  args: unknown,
  detail?: Record<string, unknown>,
): void {
  const row: Record<string, unknown> = { ts: new Date().toISOString(), tool, ok, code, ms, args: argsDigest(args) }
  if (detail !== undefined) row.detail = detail
  const line = `${JSON.stringify(row)}\n`
  try {
    fs.mkdirSync(paths.logsDir(), { recursive: true })
    fs.appendFileSync(path.join(paths.logsDir(), 'agent-audit.jsonl'), line, 'utf8')
  } catch {
    console.warn('[agent] 审计追加失败（不把工具带崩）')
  }
}

async function capsOf(svc: StudioService): Promise<Record<string, unknown>> {
  return buildCaps(svc.engine ? await svc.engine.manifest() : null, llmReady()) as unknown as Record<string, unknown>
}

/** 素材 id → (rootId, rel)；形状闸与路由同码。 */
function mediaId(args: Record<string, unknown>): [string, string] {
  const parsed = media.parseId(String(args.id ?? 'gallery'))
  if (parsed === null) {
    throw new AgentToolError('media_id_invalid', 'id 形状不认识：要 gallery/… | output/… | input/… | d-…/… 打头')
  }
  return parsed
}

function paging(args: Record<string, unknown>): [number, number] {
  const limitRaw = strictInt(args.limit ?? 60)
  const offsetRaw = strictInt(args.offset ?? 0)
  if (limitRaw === null || offsetRaw === null) {
    throw new AgentToolError('media_paging_invalid', 'limit / offset 必须是整数')
  }
  return [limitRaw, offsetRaw]
}

/** 引擎转发结果 → 显式工具失败：4xx/5xx 的 `{error:{code,message}}` 原样上抛（与路由同码）。 */
function engineErrorOf(outcome: ForwardOutcome): AgentToolError | null {
  if (outcome.status < 400) return null
  const body = outcome.body as { error?: { code?: unknown; message?: unknown } } | null
  return new AgentToolError(
    String(body?.error?.code ?? 'engine_error'),
    String(body?.error?.message ?? `引擎返回 HTTP ${outcome.status}`),
  )
}

/** 事件环第一发的非快照结局 → 显式工具失败（形状与 SSE 路由同源）。 */
function jobFirstError(first: JobFirst): AgentToolError {
  if (first.kind === 'http_error') {
    const body = first.body as { error?: { code?: unknown; message?: unknown } } | null
    return new AgentToolError(
      String(body?.error?.code ?? 'internal'),
      String(body?.error?.message ?? `引擎返回 HTTP ${first.status}`),
    )
  }
  if (first.kind === 'transport_error') {
    return new AgentToolError('engine_unavailable', `引擎转发失败：${first.message}`)
  }
  return new AgentToolError('internal', '引擎返回的不是作业快照')
}

/** 3.3 写闸：agent_writes 不为 true 时写工具一律显式拒（不静默放行；只读工具不受此闸）。 */
function requireWrites(svc: StudioService): void {
  if (svc.config.current().agent_writes !== true) {
    throw new AgentToolError(
      'agent_writes_disabled',
      'Agent 写闸未开：设置页把 agent_writes 打开（用户动作）后才收写工具；只读工具不受此闸',
    )
  }
}

/** studio_shell / studio_shell_bg 共用闸：写闸 + agent_shell 子闸（任一关 = 显式拒）。 */
function requireShellGate(svc: StudioService): void {
  requireWrites(svc)
  if (svc.config.current().agent_shell !== true) {
    throw new AgentToolError(
      'agent_shell_disabled',
      'Agent 终端开关未开：设置页把 agent_shell 打开（用户动作）后才收 shell 命令',
    )
  }
}

/** args 形状闸（两枚共用）：字符串数组，每项一个参数（不过 shell 分词）。 */
function shellArgs(args: Record<string, unknown>): string[] {
  const raw = args.args
  if (raw !== undefined && raw !== null && !Array.isArray(raw)) {
    throw new AgentToolError('shell_args_invalid', 'args 形状须为字符串数组')
  }
  return (Array.isArray(raw) ? raw : []).map((v) => String(v))
}

/** cwd 形状闸（两枚共用）：相对按项目根解析，逃根显式拒；须是存在的目录。 */
function shellCwd(args: Record<string, unknown>): string {
  const root = paths.installRoot()
  const cwd = path.resolve(root, String(args.cwd ?? '').trim() || '.')
  if (cwd !== root && !cwd.startsWith(root + path.sep)) {
    throw new AgentToolError('shell_cwd_outside_root', `cwd 逃出项目根：${cwd}`)
  }
  if (!fs.existsSync(cwd) || !fs.statSync(cwd).isDirectory()) {
    throw new AgentToolError('shell_cwd_missing', `cwd 不存在或不是目录：${cwd}`)
  }
  return cwd
}

/** shell 旗标闸（两枚共用）：只认 true / false / 缺省；其余显式拒，不静默当关。 */
function shellFlag(args: Record<string, unknown>): boolean {
  if (args.shell === undefined || args.shell === false) return false
  if (args.shell === true) return true
  throw new AgentToolError('shell_flag_invalid', `shell 只认 true / false：${String(args.shell)}`)
}

/** shell 开时 args 不收：命令串即整段脚本（管道 / 链 / 重定向进串）；传 args 显式拒，不静默丢。 */
function requireNoArgsWithShell(shell: boolean, cmdArgs: string[]): void {
  if (shell && cmdArgs.length > 0) {
    throw new AgentToolError(
      'shell_args_with_shell',
      'shell 开时不收 args：命令串写整段脚本（管道 / 链 / 重定向进串）',
    )
  }
}

/**
 * `size`（"WxH"）是 CLI 装配层口径的便利位（``neolab image --size 1024x1024``）——
 * 引擎请求契约只认 `width` / `height`（int）。生成两枚工具发出前显式换算：
 * 显式 width/height 优先于 size；形状不合法显式拒（``size_invalid``），不静默丢。
 */
export function withSizeFields(args: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = { ...args }
  const size = out.size
  delete out.size
  if (typeof size === 'string' && size.trim()) {
    const matched = /^(\d+)\s*[x×]\s*(\d+)$/.exec(size.trim())
    if (matched === null) {
      throw new AgentToolError('size_invalid', `size 形状须为 WxH：${size}`)
    }
    if (out.width === undefined) out.width = Number(matched[1])
    if (out.height === undefined) out.height = Number(matched[2])
  }
  return out
}

/** `model`（string，DiT 文件名）便利位 → models.dit（引擎契约同形：引擎只认 `models` dict，
 *  顶层 `model` 是未知字段 = request_field_unknown）。衍生模型多、点名文件比按码制猜准；
 *  已给 models.dit 时不覆盖。返回可直接转发的请求体（`model` 位已摘）。 */
export function withModelField(payload: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = { ...payload }
  const modelsIn = out.models
  const models = modelsIn !== null && typeof modelsIn === 'object' && !Array.isArray(modelsIn)
    ? { ...(modelsIn as Record<string, unknown>) }
    : {}
  const model = typeof out.model === 'string' ? out.model.trim() : ''
  if (model !== '' && models.dit === undefined) models.dit = model
  delete out.model
  if (Object.keys(models).length > 0) out.models = models
  return out
}

/** `lora` 表归一（引擎契约 `[{path, strength}]`）：也收 `["path", …]`（strength 缺省 1.0）。
 *  只归形状 —— strength 越界 / 路径不存在等由引擎显式拒（lora_strength_invalid / lora_not_found）。 */
export function withLoraField(payload: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = { ...payload }
  if (out.lora === undefined || out.lora === null) return out
  if (!Array.isArray(out.lora)) {
    throw new AgentToolError('lora_invalid', 'lora 形状：[{path, strength}] 或 ["path", …]')
  }
  out.lora = (out.lora as unknown[]).map((entry) => {
    if (typeof entry === 'string') return { path: entry.trim(), strength: 1.0 }
    if (entry !== null && typeof entry === 'object' && !Array.isArray(entry)) {
      const row = entry as Record<string, unknown>
      return {
        path: String(row.path ?? '').trim(),
        strength: row.strength === undefined ? 1.0 : Number(row.strength),
      }
    }
    throw new AgentToolError('lora_entry_invalid', `lora 条目形状不认识：${JSON.stringify(entry)}`)
  })
  return out
}

/**
 * 视频模式位（UI 模式 chip 同口径）：t2va / fl2va / ref2va。引擎请求契约**没有 mode 字段**
 * （模式由引擎按素材面推导）—— 本位做校验与意图声明，发出前摘除（未知字段 = request_field_unknown）：
 * - fl2va 要首帧或尾帧、ref2va 要至少一发参考（UI buildNeolabPayload 同两条）；
 * - 纯音频参考必须伴随图 / 视频（内核拒）；
 * - t2va 不吃素材：带素材显式拒（不静默让引擎按素材推成别的模式 —— 声明与实发一致）。
 */
export function withVideoModeFields(payload: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = { ...payload }
  const mode = String(out.mode ?? '').trim().toLowerCase()
  delete out.mode
  if (mode === '') return out
  if (mode !== 't2va' && mode !== 'fl2va' && mode !== 'ref2va') {
    throw new AgentToolError('mode_invalid', `mode 只认 t2va / fl2va / ref2va：${mode}`)
  }
  const first = String(out.first_frame ?? '').trim()
  const last = String(out.last_frame ?? '').trim()
  const imgs = Array.isArray(out.ref_images) ? out.ref_images.length : 0
  const vids = Array.isArray(out.ref_videos) ? out.ref_videos.length : 0
  const auds = Array.isArray(out.ref_audios) ? out.ref_audios.length : 0
  if (mode === 'fl2va' && !first && !last) {
    throw new AgentToolError('mode_material_missing', '首尾帧模式至少要填首帧或尾帧')
  }
  if (mode === 'ref2va' && !imgs && !vids && !auds) {
    throw new AgentToolError('mode_material_missing', '全参考模式至少要有一发图 / 视频 / 音频参考')
  }
  if (auds > 0 && !imgs && !vids) {
    throw new AgentToolError('ref_audio_lone', '参考音频必须与图 / 视频同发（内核拒纯音频参考）')
  }
  if (mode === 't2va' && (first !== '' || last !== '' || imgs > 0 || vids > 0 || auds > 0)) {
    throw new AgentToolError('mode_material_conflict',
      '文生视频模式不吃素材：去掉素材，或换首尾帧（fl2va）/ 全参考（ref2va）模式')
  }
  return out
}

/** 加速档可用性要吃的上下文：家族声明（manifest）× 本机候选（清单；扫描中 = loaded false）。 */
async function turboContext(svc: StudioService, family: string): Promise<{
  fam: Record<string, unknown> | null
  rows: TurboRow[]
  loaded: boolean
}> {
  const manifest = svc.engine === null
    ? null
    : (await svc.engine.manifest()) as { families?: Record<string, unknown> } | null
  const listing = svc.engine === null
    ? null
    : (await modelFamilies.listingCached(svc.engine, true)) as { models?: TurboRow[] } | null
  const fams = (manifest?.families ?? {}) as Record<string, unknown>
  const hit = fams[family] as Record<string, unknown> | undefined
  return {
    fam: family !== '' && manifest !== null ? hit ?? null : null,
    rows: (listing?.models ?? []) as TurboRow[],
    loaded: listing !== null,
  }
}

/** `turbo` 便利位：加速档展开成引擎契约字段（角色权重 / 采样档 / 步数 / LoRA）再走原转发路径；
 *  认不出的 id 与摆不出的档显式拒（code 进工具面，路由无对应码）。 */
async function applyTurboArg(
  svc: StudioService, args: Record<string, unknown>, kind: 'image' | 'video',
): Promise<Record<string, unknown>> {
  const id = String(args.turbo ?? '').trim()
  if (id === '') return args
  const def = turboById(id)
  if (def === null) throw new AgentToolError('turbo_unknown', `turbo 认不出：${id}（清单见 studio_turbo）`)
  if (def.videoOnly && kind !== 'video') {
    throw new AgentToolError('turbo_kind_mismatch', `${def.label} 只吃得下出片（donor 投影住出片模型侧）`)
  }
  const family = String(args.family ?? '').trim()
  const { fam, rows, loaded } = await turboContext(svc, family)
  const option = turboOptionOf(def, fam, rows, loaded, family)
  if (option.disabled) throw new AgentToolError('turbo_unavailable', `${def.label}：${option.reason}`)
  const patch = expandTurbo(def, fam, rows, family)
  const out: Record<string, unknown> = { ...args }
  delete out.turbo
  const existing = out.models !== null && typeof out.models === 'object' && !Array.isArray(out.models)
    ? { ...(out.models as Record<string, unknown>) }
    : {}
  for (const [role, name] of Object.entries(patch.models)) {
    if (name === '') delete existing[role]
    else existing[role] = name
  }
  if (Object.keys(existing).length > 0) out.models = existing
  if (patch.lora !== null) out.lora = patch.lora
  for (const key of ['sampler', 'scheduler', 'steps', 'shift', 'step_cache', 'plato_key'] as const) {
    if (patch[key] !== undefined) out[key] = patch[key]
  }
  return out
}

/** 出片素材面在不在场（t2va 系预设带素材显式拒；页面侧是清素材切模式）。 */
function hasVideoMaterial(payload: Record<string, unknown>): boolean {
  return String(payload.first_frame ?? '').trim() !== ''
    || String(payload.last_frame ?? '').trim() !== ''
    || (Array.isArray(payload.ref_images) && payload.ref_images.length > 0)
    || (Array.isArray(payload.ref_videos) && payload.ref_videos.length > 0)
    || (Array.isArray(payload.ref_audios) && payload.ref_audios.length > 0)
}

export const AGENT_TOOLS: AgentTool[] = [
  {
    name: 'studio_info',
    description: '宿主状态全景：版本 / 各根落点 / 引擎就绪三位 / 能力闸门（与 GET /studio/info 同构，剥 token）。',
    inputSchema: { type: 'object', properties: {} },
    run: async (svc) => {
      const progress = statusPayload(svc.engineHandle, `http://${svc.host}:${svc.port}/`)
      return {
        app: APP_NAME,
        version: APP_VERSION,
        engine_repo: paths.engineLabRoot(),
        engine_version: await engineVersion(),
        model_root: paths.modelRoot(),
        install_root: paths.installRoot(),
        data_dir: paths.dataDir(),
        input_root: paths.inputRoot(),
        out_root: paths.outRoot(),
        uploads_root: paths.uploadsRoot(),
        logs_dir: paths.logsDir(),
        configs_dir: paths.configsDir(),
        gallery_dir: paths.galleryDir(),
        prompts_dir: paths.promptsDir(),
        skills_dir: paths.skillsDir(),
        recipes_dir: paths.recipesDir(),
        canvas_dir: paths.canvasDir(),
        cloud_dir: paths.cloudDir(),
        cloud: cloudStatusPayload(),
        anchor_dir: paths.anchorDir(),
        note: paths.dataDirNote(),
        data_dir_note: paths.dataDirNote(),
        engine_ready: progress.engine_ready,
        engine_unavailable: progress.engine_unavailable,
        engine_state: progress.state,
        engine_stage: progress.stage,
        caps: await capsOf(svc),
      } as Record<string, unknown>
    },
  },
  {
    name: 'studio_caps',
    description: '能力闸门表（家族 / 能力位 / LoRA 探针 / 帧网格）：agent 出图出片前的自检入口（与 GET /studio/caps 同构）。',
    inputSchema: { type: 'object', properties: {} },
    run: async (svc) => capsOf(svc),
  },
  {
    name: 'studio_media_list',
    description: '素材库列目录 / 列文件：id = 根或根内目录（gallery/… output/… input/… d-…/… cloud/…），limit / offset 分页（与 GET /studio/media/list 同构，剥 token、不带 success 位）。',
    inputSchema: {
      type: 'object',
      properties: {
        id: { type: 'string', description: '根或根内目录 id，缺省 gallery' },
        limit: { type: 'integer', description: '分页条数，缺省 60' },
        offset: { type: 'integer', description: '分页偏移，缺省 0' },
        kind: { type: 'string', description: 'kind 视图过滤（image/video/audio/text），缺省空' },
      },
    },
    run: async (svc, args) => {
      const [rootId, rel] = mediaId(args)
      const [limit, offset] = paging(args)
      const kind = String(args.kind ?? '')
      if (rootId === 'cloud') {
        const payload = !rel
          ? cloud.rootDirsPayload(await cloud.mainIndex(), '')
          : cloud.listCloud(rel, await cloud.dirIndex(rel), limit, offset, kind)
        // 直链补全与路由同一步（withUrls 空 token = 不带 neo_token 的 url/src/cover_url）。
        return stripToken(media.withUrls(payload, '')) as Record<string, unknown>
      }
      let root: string
      try {
        root = media.rootDirStrict(rootId)
      } catch (exc) {
        if (exc instanceof files.FileError) throw new AgentToolError(exc.code, exc.message)
        throw exc
      }
      let payload: Record<string, unknown>
      try {
        payload = await media.listDir(root, rootId, rel, limit, offset, kind)
      } catch (exc) {
        if (exc instanceof files.FileError) throw new AgentToolError(exc.code, exc.message)
        throw exc
      }
      const cards = await media.materialRootCards(rootId, rel, '')
      if (cards.length) {
        // 合并根层（M9f）与路由同序：卡进 dirs 不进 items（total 是文件数）。
        payload.dirs = [...cards, ...(payload.dirs as unknown[])]
        payload.virtual = cards.length
      }
      return stripToken(media.withUrls(payload, '')) as Record<string, unknown>
    },
  },
  {
    name: 'studio_media_text',
    description: '取文本素材正文（.txt/.md/.json，256KB 上限）：与 /studio/media/asset?mode=text 同码同限。',
    inputSchema: { type: 'object', properties: { id: { type: 'string', description: '素材 id（根内相对）' } }, required: ['id'] },
    run: async (_svc, args) => {
      const resolved = media.resolveId(args.id)
      if (!resolved.ok) throw new AgentToolError(resolved.code, resolved.message)
      const ext = path.extname(resolved.target).toLowerCase()
      if (!fsutil.TEXT_EXT.has(ext)) throw new AgentToolError('media_text_type_unsupported', '这一类素材不是文本')
      if (fs.statSync(resolved.target).size > media.TEXT_BYTES_MAX) {
        throw new AgentToolError('media_text_too_large', `文本超过 ${media.TEXT_BYTES_MAX / 1024}KB 上限`)
      }
      return { id: `${resolved.rootId}/${resolved.rel}`, text: fs.readFileSync(resolved.target, 'utf8') }
    },
  },
  {
    name: 'studio_prompts_list',
    description: '提示词池清单（custom + presets 两池、计数、落点）：先跑两步迁移再列（与 POST /studio/prompts/list 同构，剥 token）。',
    inputSchema: { type: 'object', properties: {} },
    run: async () => {
      prompts.migratePrompts()
      const rows = prompts.listPromptEntries('')
      return {
        prompts: stripToken(rows),
        counts: prompts.poolCounts(rows),
        prompts_dir: prompts.promptsRoot(),
        presets_dir: prompts.poolDir('presets'),
        custom_dir: prompts.poolDir('custom'),
      }
    },
  },
  {
    name: 'studio_prompts_load',
    description: '取单条提示词正文（name = 池内相对名）：与 POST /studio/prompts/load 同码。',
    inputSchema: { type: 'object', properties: { name: { type: 'string', description: '池内相对名' } }, required: ['name'] },
    run: async (_svc, args) => {
      const name = String(args.name ?? '').trim()
      if (!name) throw new AgentToolError('prompts_name_missing', 'name 不能为空')
      const target = prompts.resolvePromptFile(name)
      if (target === null) throw new AgentToolError('prompts_not_found', `提示词不存在：${name}`)
      return {
        name,
        text: prompts.readPromptText(name),
        source: prompts.poolOfPrompt(target),
        path: target,
      }
    },
  },
  {
    name: 'studio_recipes_list',
    description: '配方清单（custom + presets）：与 POST /studio/recipes/list 同构。',
    inputSchema: { type: 'object', properties: {} },
    run: async () => ({ recipes: recipes.listRecipes(), recipes_dir: paths.recipesDir() }),
  },
  {
    name: 'studio_canvas_list',
    description: '画布工程清单（id / 标题 / 更新时间）：与 GET /studio/canvas/list 同构。',
    inputSchema: { type: 'object', properties: {} },
    run: async () => ({ projects: canvas.canvasList() }),
  },
  {
    name: 'studio_canvas_get',
    description: '取单份画布工程全形状：与 GET /studio/canvas/project 同码。',
    inputSchema: { type: 'object', properties: { id: { type: 'string', description: '工程 id' } }, required: ['id'] },
    run: async (_svc, args) => {
      try {
        return { project: canvas.canvasProject(args.id) }
      } catch (exc) {
        if (exc instanceof canvas.CanvasError) throw new AgentToolError(exc.code, exc.message)
        throw exc
      }
    },
  },
  {
    name: 'studio_tasks_list',
    description: '任务队列 + 历史（limit 钳 1...200，坏值回落默认不炸）：与 GET /studio/tasks 同构。',
    inputSchema: { type: 'object', properties: { limit: { type: 'integer', description: '条数，缺省 48' } } },
    run: async (_svc, args) => {
      // 参照实现吃 int()：坏值回落默认，不炸这一发（与路由逐字同口径，不是 strictInt）。
      const text = String(args.limit ?? String(LIST_LIMIT)).trim()
      const parsed = /^[+-]?\d+$/.test(text) ? parseInt(text, 10) : LIST_LIMIT
      const limit = Math.max(1, Math.min(parsed, MAX_TASKS))
      return { rows: listTasks(limit), limit }
    },
  },
  {
    name: 'studio_models_list',
    description: '模型库清单（含签名缓存与引擎就绪位；lite=1 紧凑形状）：与 GET /studio/models 同构。',
    inputSchema: { type: 'object', properties: { lite: { type: 'boolean', description: '紧凑形状，缺省 false' } } },
    run: async (svc, args) => {
      const lite = args.lite === true || ['1', 'true', 'yes'].includes(String(args.lite ?? '').toLowerCase())
      return (await modelFamilies.listingCached(svc.engine, lite)) as Record<string, unknown>
    },
  },
  {
    name: 'studio_models_gaps',
    description: '模型缺口清单（引擎侧 catalog × 本机清单；引擎没就绪也回）：逐家族缺几发 / 必需缺几发 / 约多少 GB + 逐条双源来源。挑中后 studio_model_fetch 取件。',
    inputSchema: { type: 'object', properties: {} },
    run: async (svc) => {
      const listing = await modelFamilies.listingCached(svc.engine, false)
      const manifest = svc.engine === null
        ? null
        : await svc.engine.manifest().catch(() => null) as { families?: Record<string, unknown> } | null
      return scanGaps(listing, undefined, manifest?.families ?? null) as unknown as Record<string, unknown>
    },
  },
  {
    name: 'studio_model_hub_state',
    description: '取件 hub 状态（在跑一条 + 队列 + 已补历史 + 设置 + 模型根）：轮询读侧；取件不吃引擎，引擎没就绪照样回。',
    inputSchema: { type: 'object', properties: {} },
    run: async () => ({
      model_root: paths.modelRoot(),
      settings: modelHub.publicSettings(modelHub.loadSettings()),
      ...modelHub.snapshot(),
    }),
  },
  {
    name: 'studio_model_fetch',
    description: '取件（写闸；入队：一次一条接力下、有断点续；批量任一条被拒整批不动）。'
      + '`family` = 按家族一键补缺（缺口扫描里该家族缺的、有精确源的条目自动入队）；`item_ids` 点名批量。'
      + '回 hub 状态（在跑 + 队列）；进度轮 studio_model_hub_state。生成失败 model_required / model_not_found 后走这条重试。',
    inputSchema: {
      type: 'object',
      properties: {
        item_ids: { type: 'array', items: { type: 'string' }, description: '点名批量取件（缺口清单 item id；单发也走这里）' },
        family: { type: 'string', description: '按家族一键补缺（缺的且有精确源的条目入队；整仓浏览条目进不了批量）' },
      },
    },
    run: async (svc, args) => {
      requireWrites(svc)
      const settings = modelHub.loadSettings()
      let ids = Array.isArray(args.item_ids) ? args.item_ids.map(String) : []
      const family = String(args.family ?? '').trim().toLowerCase()
      if (ids.length === 0 && family !== '') {
        // 按家族补缺：缺口扫描里这一家缺的、且有精确源（非整仓浏览）的条目全入队。
        const listing = await modelFamilies.listingCached(svc.engine, false)
        const manifest = svc.engine === null
          ? null
          : await svc.engine.manifest().catch(() => null) as { families?: Record<string, unknown> } | null
        const gaps = scanGaps(listing, undefined, manifest?.families ?? null)
        ids = gaps.items
          .filter((item) => item.family === family && !item.present
            && (item.sources ?? []).some((src) => String(src.path ?? '').trim()))
          .map((item) => item.id)
      }
      if (ids.length === 0) {
        return { success: true, fetched: [], note: '没有可入队的缺件（未给 item_ids / family，或该家族缺的条目都无精确源）' }
      }
      const state = await modelHub.startBatch({ item_ids: ids }, settings)
      return { success: true, fetched: ids, ...state }
    },
  },
  {
    name: 'studio_models_scan',
    description: '重扫模型根（写闸）：清家族缓存（all = 全清含已认出的）并重读清单——手动放过权重后走这枚。',
    inputSchema: {
      type: 'object',
      properties: { all: { type: 'boolean', description: '全清（缺省只清未认出的）' } },
    },
    run: async (svc, args) => {
      requireWrites(svc)
      const all = args.all === true
      const cleared = modelFamilies.clearFamilyCache(null, all)
      if (cleared.code !== null && cleared.code !== undefined && cleared.code !== '') {
        throw new AgentToolError(cleared.code, cleared.message ?? '')
      }
      modelFamilies.invalidateListing()
      const listing = await modelFamilies.listingCached(svc.engine, false)
      return { success: true, cleared: cleared.cleared, kept: cleared.kept, all, listing } as Record<string, unknown>
    },
  },
  {
    name: 'studio_engine_restart',
    description: '重启引擎（写闸；监控页按钮同入口）：杀旧子进程、重挑端口、重拉一程；立刻回，就绪走启动面。',
    inputSchema: { type: 'object', properties: {} },
    run: async (svc) => {
      requireWrites(svc)
      const link = svc.engineLink
      if (link === null) {
        throw new AgentToolError('engine_unavailable', '引擎链接未建立：重启入口在服务拉起引擎前不可用')
      }
      await link.restart()
      return { restarted: true }
    },
  },
  {
    name: 'studio_turbo',
    description: '加速档清单（与页面一键 chip 同一张表：蒸馏权重 / 采样核 / 调度器 / 步数窗口 / 步间缓存 / 出厂 LoRA 配对）：定义 + 按家族的可用性（manifest 声明 × 本机候选，摆不出的说破原因）。挑中后用生成工具的 `turbo` 位展开。',
    inputSchema: {
      type: 'object',
      properties: { family: { type: 'string', description: '判这一家的可用性（缺省只回定义表）' } },
    },
    run: async (svc, args) => {
      const family = String(args.family ?? '').trim()
      const { fam, rows, loaded } = await turboContext(svc, family)
      const defs = TURBO_TABLE.map((def) => ({
        id: def.id,
        label: def.label,
        title: def.title,
        roles: def.roles,
        clears: def.clears,
        ...(def.sampler !== undefined ? { sampler: def.sampler } : {}),
        ...(def.scheduler !== undefined ? { scheduler: def.scheduler } : {}),
        ...(def.stepCache !== undefined ? { step_cache: def.stepCache } : {}),
      }))
      return family === ''
        ? { turbos: defs }
        : { turbos: defs, family, options: TURBO_TABLE.map((def) => turboOptionOf(def, fam, rows, loaded, family)) }
    },
  },
  {
    name: 'studio_continuation_record',
    description: '成片 → 续接记录 id（与结果卡「续接此段」同一本账：盘上记录 store，引擎重启后照查；'
      + 'null = 没记录 / 已逐出，续不了这段）。拿到后进 studio_gen_video 的 continue_from。',
    inputSchema: {
      type: 'object',
      properties: {
        name: { type: 'string', description: '成片名（产物根内相对名；链上才有记录，外部视频续不了）' },
      },
      required: ['name'],
    },
    run: async (svc, args) => {
      const name = String(args.name ?? '').trim()
      if (name === '') throw new AgentToolError('name_required', 'name 必填（成片名）')
      const outcome = await forwardEngine(svc, 'GET', `continuation/record?name=${encodeURIComponent(name)}`)
      const err = engineErrorOf(outcome)
      if (err !== null) throw err
      const body = outcome.body as { record_id?: string | null } | null
      return { name, record_id: body?.record_id ?? null }
    },
  },
  {
    name: 'studio_artifact_request',
    description: '读产物内嵌的 request（结果卡「复用参数 / 查看 request」同一读侧）：媒体 id 或产物名 → '
      + '内嵌 request 原样（产物就是契约）。拿到后挑字段重跑 studio_gen_image / studio_gen_video，或整份照发。',
    inputSchema: {
      type: 'object',
      properties: {
        id: { type: 'string', description: '媒体 id（output/… / gallery/… 等根内坐标）' },
        name: { type: 'string', description: '产物名（产物根内相对名；等价 id=output/<name>）' },
      },
    },
    run: async (_svc, args) => {
      const name = String(args.name ?? '').trim()
      const id = name !== '' ? `output/${name}` : String(args.id ?? '').trim()
      if (id === '') throw new AgentToolError('id_required', 'id 或 name 给一个（媒体 id / 产物名）')
      const resolved = media.resolveId(id)
      if (!resolved.ok) throw new AgentToolError(resolved.code, resolved.message)
      const ext = path.extname(resolved.target).toLowerCase()
      if (!provenance.SUPPORTED_EXTS.has(ext)) {
        throw new AgentToolError('media_provenance_type_unsupported',
          `出处只认内嵌过元数据的产物（.png / .mp4 / .mov / .m4v）：${ext || '(无扩展名)'}`)
      }
      const env = await provenance.readProvenance(resolved.target)
      if (env === null) {
        throw new AgentToolError('provenance_unavailable', `产物没有可读出的出处（未内嵌或载体读不回）：${resolved.rel}`)
      }
      return { id: `${resolved.rootId}/${resolved.rel}`, request: env.request }
    },
  },
  {
    name: 'studio_settings_get',
    description: '设置只读子集（白名单键，不含任何密钥位）：与 GET /studio/settings 同构；写设置不在 agent 面（用户决定）。',
    inputSchema: { type: 'object', properties: {} },
    run: async (svc) => svc.config.current() as Record<string, unknown>,
  },
  {
    name: 'studio_logs',
    description: '诊断日志环（监控页「日志」面板同源）：最近 N 条（旧的在前）+ 落盘路径；作业表里的错误码在这份账里翻得到出处。',
    inputSchema: {
      type: 'object',
      properties: { tail: { type: 'integer', description: '条数（1-500，缺省 80）' } },
    },
    run: async (_svc, args) => {
      const raw = Number(args.tail ?? 80)
      const tail = Number.isFinite(raw) ? Math.max(1, Math.min(500, Math.trunc(raw))) : 80
      return { lines: logTail(tail), path: logFilePath() } as Record<string, unknown>
    },
  },
  {
    name: 'studio_telemetry',
    description: '逐卡遥测（NVML 优先、nvidia-smi 兜底，都没有 source=unavailable）：显存/温度/功耗/时钟/利用率——监控页读数读侧。',
    inputSchema: { type: 'object', properties: {} },
    run: async () => (await telemetryPayload()) as unknown as Record<string, unknown>,
  },
  {
    name: 'studio_memory',
    description: '服务进程内存读数（驱动级显存/内存；读不出给 null，不编数）：队列面板读数条读侧。',
    inputSchema: { type: 'object', properties: {} },
    run: async () => (await memoryPayload()) as unknown as Record<string, unknown>,
  },
  {
    name: 'studio_skills_list',
    description: '技能池清单（custom + presets 两池、不含正文；行带 id / 标题 / 分类 / 标签 / 默认参数）：与 GET /studio/skills 同构。先列再挑，挑中用 studio_skills_load 取正文。',
    inputSchema: { type: 'object', properties: {} },
    run: async () => ({
      skills: skills.scanSkills(),
      max: skills.MAX_SKILLS,
      categories: [...skills.CATEGORIES],
      gen_categories: [...skills.GEN_CATEGORIES],
      skills_dir: skills.skillsRoot(),
      presets_dir: skills.poolDir('presets'),
      custom_dir: skills.poolDir('custom'),
    }),
  },
  {
    name: 'studio_skills_load',
    description: '取单条技能全行（正文 body + 默认参数 defaults）：与 POST /studio/skills/load 同码。拿到后组提示词照正文的构图 / 词表 / 校验 / 输出格式做；defaults 并入生成工具入参，目标里显式给的参数优先。',
    inputSchema: {
      type: 'object',
      properties: { id: { type: 'string', description: '技能 id（池内目录名）' } },
      required: ['id'],
    },
    run: async (_svc, args) => {
      try {
        return { skill: skills.loadSkill(args.id) }
      } catch (exc) {
        if (exc instanceof skills.SkillError) throw new AgentToolError(exc.code, exc.message)
        throw exc
      }
    },
  },

  // ---------------- 3.2 生成与作业（与 /engine/* 路由共用一份转发代码） ----------------
  {
    name: 'studio_gen_image',
    description: '提交一发图像生成作业（detach 语义：立即回作业快照）：与 POST /engine/image/generate 同一条转发路径，入队即落一条历史；参数以引擎 manifest 为唯一权威（越表字段引擎显式拒）。尺寸走 width/height；`size`（"WxH"）是 CLI 同口径便利位，发出前换算。',
    inputSchema: {
      type: 'object',
      properties: {
        prompt: { type: 'string', description: '正向提示词' },
        negative: { type: 'string', description: '负向提示词' },
        family: { type: 'string', description: '家族 id（缺省 auto = 引擎按权重 header 反解）' },
        quant: { type: 'string', description: 'DiT 码制（int8 / fp8 / nvfp4 / bf16；缺省家族出厂码制）' },
        model: { type: 'string', description: 'DiT 模型文件名（点名衍生模型；发出前换算 models.dit；码制须与 quant 吻合）' },
        lora: {
          type: 'array',
          description: 'LoRA 注入 DiT：[{path, strength}] 或 ["path"]（strength 缺省 1.0；越界引擎显式拒）',
        },
        width: { type: 'integer', description: '宽（缺省 1024；需家族 latent 对齐）' },
        height: { type: 'integer', description: '高（缺省 576；需家族 latent 对齐）' },
        size: { type: 'string', description: 'WxH 便利位（CLI 同口径：发出前换算 width/height；显式 width/height 优先）' },
        steps: { type: 'integer', description: '步数（缺省 = 家族出厂档）' },
        seed: { type: 'integer', description: '种子（缺省随机）' },
        cfg: { type: 'number', description: 'CFG（家族窗口内；出图族窗口宽，越窗引擎显式拒）' },
        sampler: { type: 'string', description: '采样核（manifest families[].sampling.kernels 词表；空 = 家族出厂）' },
        scheduler: { type: 'string', description: '调度器（sampling.schedulers 词表；加速角色配对的档，错配引擎显式拒）' },
        shift: { type: 'number', description: 'shift（空 = 家族出厂 shift）' },
        attn: { type: 'string', description: '注意力档（家族 attn_modes 词表；空 = 家族首档）' },
        step_cache: { type: 'string', description: '步间缓存档（家族 step_cache_modes 词表 off/tea；阈值落家族默认档）' },
        refs: { type: 'array', items: { type: 'string' }, description: '参考图路径（多参考口径；需家族 references 能力位）' },
        ref_method: { type: 'string', description: '参考注入法（空 = index_timestep_zero）' },
        ref_resolution: { type: 'integer', description: '参考分辨率（空 = 1024）' },
        models: { type: 'object', description: '角色 → 文件名（dit / adapter / vdn_stage 等；`model` 便利位只写 dit）' },
        turbo: { type: 'string', description: '加速档 id（vdn / pi / pika / tea，清单见 studio_turbo）：展开成角色权重 + 采样档再发；互斥格与 LoRA 先清' },
      },
      required: ['prompt'],
    },
    run: async (svc, args) => submitGen(svc, 'image/generate', withSizeFields(await applyTurboArg(svc, args, 'image'))),
  },
  {
    name: 'studio_gen_video',
    description: '提交一发视频生成作业（detach 语义；帧网格 17n+5 由引擎校验）：与 POST /engine/video/generate 同一条转发路径。尺寸走 width/height；`size`（"WxH"）是 CLI 同口径便利位，发出前换算。模式位做校验（引擎按素材面推导模式，契约无 mode 字段）；素材位 = 首尾帧锚点与图 / 视频 / 音频参考。',
    inputSchema: {
      type: 'object',
      properties: {
        prompt: { type: 'string', description: '正向提示词' },
        mode: {
          type: 'string',
          description: '视频模式：t2va 文生视频 / fl2va 首尾帧 / ref2va 全参考。引擎契约无 mode 位（引擎按素材面推导）；本位做校验：fl2va 要首/尾帧、ref2va 要至少一发参考、纯音频参考须伴随图/视频、t2va 不吃素材；发出前摘除。',
        },
        first_frame: { type: 'string', description: '首帧锚点（图路径；需家族 keyframe_anchors）' },
        last_frame: { type: 'string', description: '尾帧锚点（图路径；同上）' },
        ref_images: { type: 'array', items: { type: 'string' }, description: '参考图路径（≤9；需家族 references + ref_images）' },
        ref_videos: { type: 'array', items: { type: 'string' }, description: '参考视频路径（≤3，第一个即源视频；需 references + ref_videos）' },
        ref_audios: { type: 'array', items: { type: 'string' }, description: '参考音频路径（≤3；必须伴随图 / 视频）' },
        keyframe_noise: { type: 'number', description: '锚点噪声档（缺省 0.999）' },
        continue_from: { type: 'string', description: '续接源：上一段记录 id 或成片 mp4 路径（需家族 capabilities.continuation）；记录 id 用 studio_continuation_record 按成片名查' },
        lora: {
          type: 'array',
          description: 'LoRA 注入 DiT：[{path, strength}] 或 ["path"]（strength 缺省 1.0；越界引擎显式拒）',
        },
        negative: { type: 'string', description: '负向提示词' },
        width: { type: 'integer', description: '宽（缺省 480）' },
        height: { type: 'integer', description: '高（缺省 256）' },
        size: { type: 'string', description: 'WxH 便利位（发出前换算 width/height；显式 width/height 优先）' },
        frames: { type: 'integer', description: '帧数（17n+5 网格）' },
        fps: { type: 'integer', description: '帧率（只写容器不改采样，1..240）' },
        family: { type: 'string', description: '家族 id' },
        quant: { type: 'string', description: 'DiT 码制（int8 / fp8 / nvfp4 / bf16；缺省家族出厂码制）' },
        model: { type: 'string', description: 'DiT 模型文件名（点名衍生模型；发出前换算 models.dit；码制须与 quant 吻合）' },
        steps: { type: 'integer', description: '步数（缺省 = 家族出厂档）' },
        cfg: { type: 'number', description: 'CFG（家族窗口内；H3 = 1.0）' },
        audio: { type: 'boolean', description: '音轨（双流家族恒出音轨；缺省 true）' },
        seed: { type: 'integer', description: '种子' },
        sampler: { type: 'string', description: '采样核（manifest families[].sampling.kernels 词表；空 = 家族出厂）' },
        scheduler: { type: 'string', description: '调度器（sampling.schedulers 词表；加速角色配对的档，错配引擎显式拒）' },
        shift: { type: 'number', description: 'shift（空 = 家族 video_sampling.shift_video）' },
        attn: { type: 'string', description: '注意力档（家族 attn_modes 词表；空 = 家族首档）' },
        step_cache: { type: 'string', description: '步间缓存档（家族 step_cache_modes 词表 off/tea；阈值落家族默认档）' },
        plato_key: { type: 'string', description: 'Plato Keys donor TE 投影 key 路径（需家族 capabilities.plato_keys；空 = 生产目标塔）' },
        models: { type: 'object', description: '角色 → 文件名（dit / adapter / vdn_stage 等；`model` 便利位只写 dit）' },
        turbo: { type: 'string', description: '加速档 id（vdn / pi / pika / tea，清单见 studio_turbo）：展开成角色权重 + 采样档再发；互斥格与 LoRA 先清；vdn 仅文生视频（带素材显式拒）' },
      },
      required: ['prompt'],
    },
    run: async (svc, args) => {
      const expanded = await applyTurboArg(svc, args, 'video')
      const def = turboById(String(args.turbo ?? '').trim())
      if (def !== null && def.t2vaOnly && hasVideoMaterial(expanded)) {
        throw new AgentToolError('mode_material_conflict', `${def.label} 只吃文生视频：去掉素材，或不挂加速档`)
      }
      return submitGen(svc, 'video/generate', withVideoModeFields(withSizeFields(expanded)))
    },
  },
  {
    name: 'studio_job_get',
    description: '取单发作业快照（状态 / 逐段 / 产物名）：与 GET /engine/jobs/{id} 同构，读侧落库同序。',
    inputSchema: { type: 'object', properties: { job_id: { type: 'string' } }, required: ['job_id'] },
    run: async (svc, args) => {
      const outcome = await forwardEngine(svc, 'GET', `jobs/${encodeURIComponent(String(args.job_id ?? ''))}`)
      const err = engineErrorOf(outcome)
      if (err) throw err
      recordSnapshot((outcome.body ?? {}) as Parameters<typeof recordSnapshot>[0])
      return (outcome.body ?? {}) as Record<string, unknown>
    },
  },
  {
    name: 'studio_job_events',
    description: '收作业事件流（与 SSE 路由同一个轮询环）：max_ms 缺省 0 = 只回当前快照一发；>0 = 轮到终态或到点；返回 events 数组（progress / final / timeout）。',
    inputSchema: {
      type: 'object',
      properties: {
        job_id: { type: 'string' },
        max_ms: { type: 'integer', description: '收集上限毫秒，缺省 0（一次性快照）' },
      },
      required: ['job_id'],
    },
    run: async (svc, args) => {
      const jobId = String(args.job_id ?? '')
      const first = await fetchJobSnapshot(svc, jobId)
      if (first.kind !== 'snapshot') throw jobFirstError(first)
      const events: Array<Record<string, unknown>> = []
      const maxMs = strictInt(args.max_ms ?? 0) ?? 0
      await pollJobEvents(svc, jobId, first.snap, (event, payload) => {
        events.push({ event, payload })
        return true
      }, () => true, maxMs)
      return { job_id: jobId, events, timed_out: !events.some((row) => row.event === 'final') }
    },
  },
  {
    name: 'studio_job_cancel',
    description: '取消一发作业（步间生效）：与 POST /engine/jobs/{id}/cancel 同构。',
    inputSchema: { type: 'object', properties: { job_id: { type: 'string' } }, required: ['job_id'] },
    run: async (svc, args) => {
      const outcome = await forwardEngine(svc, 'POST', `jobs/${encodeURIComponent(String(args.job_id ?? ''))}/cancel`)
      const err = engineErrorOf(outcome)
      if (err) throw err
      return (outcome.body ?? {}) as Record<string, unknown>
    },
  },
  {
    name: 'studio_session_unload',
    description: '卸载引擎常驻会话（腾出权重占着的显存与宿主内存；host_ram_insufficient 时先卸再试）：与 POST /engine/session/unload 同一条腿。',
    inputSchema: { type: 'object', properties: {} },
    run: async (svc) => {
      const outcome = await forwardEngine(svc, 'POST', 'session/unload')
      const err = engineErrorOf(outcome)
      if (err) throw err
      return (outcome.body ?? {}) as Record<string, unknown>
    },
  },

  // ---------------- 3.3 写操作（agent_writes 总闸；关 = 显式拒，不静默） ----------------
  {
    name: 'studio_prompts_save',
    description: '存一条自定义提示词（写闸）：与 POST /studio/prompts/save 同构（201 行原样回）。',
    inputSchema: {
      type: 'object',
      properties: {
        name: { type: 'string', description: '池内相对名' },
        text: { type: 'string', description: '正文' },
        source: { type: 'string', description: 'custom 或 video，缺省 custom' },
      },
      required: ['name', 'text'],
    },
    run: async (svc, args) => {
      requireWrites(svc)
      return prompts.savePrompt(args.name, args.text ?? args.prompt ?? '', String(args.source ?? 'custom').trim().toLowerCase()) as Record<string, unknown>
    },
    auditDetail: (result) => ({ name: result.name ?? '', saved: true }),
  },
  {
    name: 'studio_prompts_delete',
    description: '删一条自定义提示词（写闸；正文 / 封面 / 指针一起收）：与 POST /studio/prompts/delete 同构。',
    inputSchema: { type: 'object', properties: { name: { type: 'string' } }, required: ['name'] },
    run: async (svc, args) => {
      requireWrites(svc)
      const name = String(args.name ?? '').trim()
      if (!name) throw new AgentToolError('prompts_name_missing', 'name 不能为空')
      return prompts.deletePrompt(name) as Record<string, unknown>
    },
    auditDetail: (result, args) => ({ name: args.name, removed: result.removed ?? result }),
  },
  {
    name: 'studio_recipes_save',
    description: '存一份配方（写闸；入参即配方体）：与 POST /studio/recipes/save 同构。',
    inputSchema: { type: 'object', properties: { name: { type: 'string', description: '配方名' } }, required: ['name'] },
    run: async (svc, args) => {
      requireWrites(svc)
      return recipes.saveRecipe(args) as Record<string, unknown>
    },
    auditDetail: (result) => ({ name: result.name ?? '', saved: true }),
  },
  {
    name: 'studio_recipes_delete',
    description: '删一份自定义配方（写闸）：与 POST /studio/recipes/delete 同构。',
    inputSchema: { type: 'object', properties: { name: { type: 'string' } }, required: ['name'] },
    run: async (svc, args) => {
      requireWrites(svc)
      const removed = recipes.deleteRecipe(String(args.name ?? ''))
      return { name: args.name ?? '', removed }
    },
    auditDetail: (result) => ({ name: result.name, removed: result.removed }),
  },
  {
    name: 'studio_canvas_save',
    description: '整份存画布工程（写闸；入参即工程形状，节点 / 连线越限引擎侧显式拒）：与 POST /studio/canvas/save 同构。',
    inputSchema: { type: 'object', properties: { id: { type: 'string', description: '工程 id（新建可缺省）' } } },
    run: async (svc, args) => {
      requireWrites(svc)
      return canvas.canvasSave(args) as Record<string, unknown>
    },
    auditDetail: (result) => ({ id: result.id ?? '', nodes: Array.isArray(result.nodes) ? result.nodes.length : -1 }),
  },
  {
    name: 'studio_canvas_delete',
    description: '删一份画布工程（写闸）：与 POST /studio/canvas/delete 同构。',
    inputSchema: { type: 'object', properties: { id: { type: 'string' } }, required: ['id'] },
    run: async (svc, args) => {
      requireWrites(svc)
      const id = String(args.id ?? '')
      const existedBefore = canvas.canvasList().some((project) => project.id === id)
      const result = canvas.canvasDelete(args) as Record<string, unknown>
      return { ...result, existed_before: existedBefore }
    },
    auditDetail: (result, args) => ({ id: args.id, existed_before: result.existed_before }),
  },
  {
    name: 'studio_media_take',
    description: '取用为引擎素材（写闸；复制进输入根交回 path 与全套直链）：与 POST /studio/media/take 同构；云端取件腿是 reply 耦合的，agent 面只收本地根（显式拒，不静默）。',
    inputSchema: { type: 'object', properties: { id: { type: 'string' } }, required: ['id'] },
    run: async (svc, args) => {
      requireWrites(svc)
      const parsed = media.parseId(String(args.id ?? ''))
      if (parsed === null) throw new AgentToolError('media_id_invalid', 'id 形状不认识')
      if (parsed[0] === 'cloud') {
        throw new AgentToolError('media_cloud_take_unsupported', '云端取件走 UI（取件腿是 reply 耦合的）；agent 面只取本地根')
      }
      const resolved = media.resolveId(args.id)
      if (!resolved.ok) throw new AgentToolError(resolved.code, resolved.message)
      const ext = path.extname(resolved.target).toLowerCase()
      if (!ALLOWED_EXT.has(ext)) {
        throw new AgentToolError('media_copy_type_unsupported', `引擎不收这一类素材：${ext || '(无扩展名)'}`)
      }
      const [stem, safeExt] = fsutil.dropName(path.basename(resolved.target))
      const dest = fsutil.uniquePath(paths.inputRoot(), stem, safeExt)
      fs.copyFileSync(resolved.target, dest)
      return (await media.assetRow('input', dest, '')) as unknown as Record<string, unknown>
    },
    auditDetail: (result) => ({ id: result.id, dest: result.path ?? '' }),
  },
  {
    name: 'studio_media_delete',
    description: '删一条素材（写闸；云端只读根显式拒）：与 POST /studio/media/delete 同构；审计带删除前后在场性。',
    inputSchema: { type: 'object', properties: { id: { type: 'string' } }, required: ['id'] },
    run: async (svc, args) => {
      requireWrites(svc)
      const parsed = media.parseId(String(args.id ?? ''))
      if (parsed !== null && parsed[0] === 'cloud') {
        throw new AgentToolError('media_root_readonly', '云端素材是只读根：本机缓存的那份不删（要腾空间就清缓存目录）')
      }
      const resolved = media.resolveId(args.id)
      if (!resolved.ok) throw new AgentToolError(resolved.code, resolved.message)
      const existedBefore = fs.existsSync(resolved.target)
      try {
        fs.unlinkSync(resolved.target)
      } catch (exc) {
        throw new AgentToolError('media_delete_failed', `删除失败：${String(exc)}`)
      }
      return {
        id: `${resolved.rootId}/${resolved.rel}`,
        path: resolved.target,
        existed_before: existedBefore,
        exists_after: fs.existsSync(resolved.target),
      }
    },
    auditDetail: (result) => ({
      id: result.id, path: result.path,
      existed_before: result.existed_before, exists_after: result.exists_after,
    }),
  },
  {
    name: 'studio_media_upload',
    description: '传素材进输入根（写闸；base64 字节，64MiB 上限与路由同闸）：与 POST /engine/uploads 同落点同序列号。',
    inputSchema: {
      type: 'object',
      properties: {
        filename: { type: 'string', description: '文件名（带扩展名；扩展名白名单同引擎素材表）' },
        data_base64: { type: 'string', description: '文件字节 base64' },
      },
      required: ['filename', 'data_base64'],
    },
    run: async (svc, args) => {
      requireWrites(svc)
      const filename = String(args.filename ?? '')
      const data = Buffer.from(String(args.data_base64 ?? ''), 'base64')
      if (!filename) throw new AgentToolError('upload_file_missing', 'filename 不能为空')
      if (data.length > UPLOAD_MAX_BYTES) {
        throw new AgentToolError('upload_too_large', `上传超过 ${UPLOAD_MAX_BYTES / (1024 * 1024)} MiB 上限`)
      }
      try {
        const saved = saveUpload(paths.inputRoot(), filename, data, nextUploadSeq())
        return (await media.assetRow('input', saved.path as string, '')) as unknown as Record<string, unknown>
      } catch (exc) {
        if (exc instanceof UploadError) throw new AgentToolError(exc.code, exc.message)
        throw exc
      }
    },
    auditDetail: (result, args) => ({
      id: result.id,
      filename: String(args.filename ?? ''),
      base64_chars: String(args.data_base64 ?? '').length,
    }),
  },
  {
    name: 'studio_shell',
    description: '跑一条本机命令（写闸 + agent_shell 子闸都开才收；关 = 显式拒）：缺省直 spawn 不过 shell（argv 字面、无管道 / glob / 重定向）；shell=true 过 shell（win32 pwsh / powershell -Command，POSIX /bin/sh），命令串即整段脚本、args 不收（win32 带空格路径要 & call operator）。cwd 限项目根内，超时杀整棵进程树回 timed_out。装包 / 跑脚本都给可执行文件全路径（win32 直 spawn 裸名按 .cmd shim 重试一次）。',
    inputSchema: {
      type: 'object',
      properties: {
        command: { type: 'string', description: '可执行文件（建议绝对路径）；shell=true 时是整段命令串' },
        args: { type: 'array', items: { type: 'string' }, description: '参数数组（每项一个参数，不经 shell 分词）；shell=true 时不收' },
        shell: { type: 'boolean', description: '过 shell（缺省 false = 直 spawn）；开时命令串写整段脚本' },
        cwd: { type: 'string', description: '工作目录：相对路径按项目根解析，逃出根显式拒' },
        timeout_ms: { type: 'number', description: `超时毫秒（缺省 ${SHELL_TIMEOUT_DEFAULT_MS}，上限 ${SHELL_TIMEOUT_MAX_MS}）` },
      },
      required: ['command'],
    },
    run: async (svc, args) => {
      requireShellGate(svc)
      const shell = shellFlag(args)
      const command = String(args.command ?? '').trim()
      if (!command) throw new AgentToolError('shell_command_missing', 'command 不能为空')
      const cmdArgs = shellArgs(args)
      requireNoArgsWithShell(shell, cmdArgs)
      const cwd = shellCwd(args)
      let timeoutMs = SHELL_TIMEOUT_DEFAULT_MS
      if (args.timeout_ms !== undefined && args.timeout_ms !== null) {
        const n = Number(args.timeout_ms)
        if (!Number.isFinite(n) || n < 1 || n > SHELL_TIMEOUT_MAX_MS) {
          throw new AgentToolError('shell_timeout_invalid', `timeout_ms 须为 1..${SHELL_TIMEOUT_MAX_MS} 的数：${String(args.timeout_ms)}`)
        }
        timeoutMs = Math.trunc(n)
      }
      const started = Date.now()
      const outcome = await runShellCommand(command, cmdArgs, cwd, timeoutMs, shell)
      if (outcome.spawn_error !== null) throw new AgentToolError('shell_spawn_failed', `命令启动失败：${outcome.spawn_error}`)
      const durationMs = Date.now() - started
      logLine(outcome.exit_code === 0 ? 'info' : 'warn', 'agent.shell',
        asciiOnly(`shell=${shell} ${command} ${cmdArgs.join(' ')} cwd=${cwd} exit=${outcome.exit_code} timed_out=${outcome.timed_out} ${durationMs}ms`))
      return {
        ok: outcome.exit_code === 0,
        exit_code: outcome.exit_code,
        signal: outcome.signal,
        timed_out: outcome.timed_out,
        duration_ms: durationMs,
        command, args: cmdArgs, cwd,
        stdout: outcome.stdout, stderr: outcome.stderr, truncated: outcome.truncated,
      }
    },
    auditDetail: (result) => ({
      command: result.command, args: result.args, cwd: result.cwd,
      exit_code: result.exit_code, timed_out: result.timed_out,
    }),
  },
  {
    name: 'studio_shell_bg',
    description: '后台进程腿（与 studio_shell 同闸同 shell 旗标）：action = start / stop / logs / status。start 即回不占循环腿（ready_pattern 给了就等它进输出，缺省等 15s）；logs / status 读在飞进程的截顶缓冲；stop 杀整棵进程树。长驻服务 / watcher 走这条，一发即回的脚本走 studio_shell。',
    inputSchema: {
      type: 'object',
      properties: {
        action: { type: 'string', description: 'start / stop / logs / status（缺省 start）' },
        id: { type: 'string', description: 'start 回的 id（stop / logs / status 必填）' },
        command: { type: 'string', description: '可执行文件（建议绝对路径）；shell=true 时是整段命令串' },
        args: { type: 'array', items: { type: 'string' }, description: '参数数组（每项一个参数）；shell=true 时不收' },
        shell: { type: 'boolean', description: '过 shell（缺省 false = 直 spawn）；开时命令串写整段脚本' },
        cwd: { type: 'string', description: '工作目录：相对按项目根解析，逃根显式拒' },
        ready_pattern: { type: 'string', description: '就绪标记：等它进输出（stdout+stderr）；不给 = spawn 成就算 ready' },
        ready_timeout_ms: { type: 'number', description: `就绪等待毫秒（缺省 15000，上限 ${SHELL_TIMEOUT_MAX_MS}）` },
        tail_bytes: { type: 'number', description: `logs 尾部字节（缺省 ${SHELL_BG_LOGS_DEFAULT_BYTES}）` },
      },
    },
    run: async (svc, args) => {
      requireShellGate(svc)
      const action = String(args.action ?? 'start').trim() || 'start'
      if (action === 'start') {
        const shell = shellFlag(args)
        const command = String(args.command ?? '').trim()
        if (!command) throw new AgentToolError('shell_command_missing', 'command 不能为空')
        const cmdArgs = shellArgs(args)
        requireNoArgsWithShell(shell, cmdArgs)
        const cwd = shellCwd(args)
        let readyTimeoutMs = 15_000
        if (args.ready_timeout_ms !== undefined && args.ready_timeout_ms !== null) {
          const n = Number(args.ready_timeout_ms)
          if (!Number.isFinite(n) || n < 1 || n > SHELL_TIMEOUT_MAX_MS) {
            throw new AgentToolError('shell_timeout_invalid', `ready_timeout_ms 须为 1..${SHELL_TIMEOUT_MAX_MS} 的数：${String(args.ready_timeout_ms)}`)
          }
          readyTimeoutMs = Math.trunc(n)
        }
        const pattern = String(args.ready_pattern ?? '')
        const result = await startShellBg(command, cmdArgs, cwd, pattern, readyTimeoutMs, shell)
        if (!result.ok) throw new AgentToolError(result.code, result.message)
        logLine('info', 'agent.shell',
          asciiOnly(`bg start ${result.id} shell=${shell} ${command} ${cmdArgs.join(' ')} cwd=${cwd} ready=${result.ready} pid=${result.pid ?? ''}`))
        return result
      }
      const id = String(args.id ?? '').trim()
      if (!id) throw new AgentToolError('shell_bg_id_missing', 'id 不能为空')
      if (action === 'stop') {
        const result = stopShellBg(id)
        if (!result.ok) throw new AgentToolError(result.code, result.message)
        logLine('info', 'agent.shell', asciiOnly(`bg stop ${id} already_exited=${result.already_exited}`))
        return result
      }
      if (action === 'logs') {
        let tailBytes = SHELL_BG_LOGS_DEFAULT_BYTES
        if (args.tail_bytes !== undefined && args.tail_bytes !== null) {
          const n = Number(args.tail_bytes)
          if (!Number.isFinite(n) || n < 1) {
            throw new AgentToolError('shell_bg_tail_invalid', `tail_bytes 须为正数：${String(args.tail_bytes)}`)
          }
          tailBytes = Math.trunc(n)
        }
        const result = shellBgLogs(id, tailBytes)
        if (!result.ok) throw new AgentToolError(result.code, result.message)
        return result
      }
      if (action === 'status') {
        const result = shellBgStatus(id)
        if (!result.ok) throw new AgentToolError(result.code, result.message)
        return result
      }
      throw new AgentToolError('shell_bg_action_invalid', `action 只认 start / stop / logs / status：${action}`)
    },
    auditDetail: (result, args) => ({
      action: String(args.action ?? 'start'),
      id: String(args.id ?? (result.id ?? '')),
      ok: result.ok !== false,
    }),
  },
]