/**
 * 生成与作业域工具定义块（studio_gen_image / studio_gen_video / 两枚批量位 / studio_job_* /
 * studio_session_load / studio_session_unload）：
 * 转发缝（engine_forward / llm_window）与便利位换算（size / model / lora / mode / turbo）住这里，
 * 闸与错误形状住 ../toolkit.ts —— 注册表（../tools.ts）只挂 GEN_TOOLS 并转出口便利位。
 */
import { strictInt } from '../../fsutil.ts'
import { logLine } from '../../diag_log.ts'
import { forwardEngine, fetchJobSnapshot, pollJobEvents, gateBlocked, type ForwardOutcome } from '../../engine_forward.ts'
import { listPresets, type GenPresetRow } from '../../gen_presets.ts'
import * as llmWindow from '../../llm_window.ts'
import * as modelFamilies from '../../model_families.ts'
import { recordSnapshot } from '../../task_center.ts'
import { resolveId } from '../../media.ts'
import { expandTurbo, turboById, turboOptionOf, type TurboRow } from '../../turbo.ts'
import {
  AgentToolError, type AgentTool, engineErrorOf, injectRoute, jobFirstError,
} from '../toolkit.ts'
import type { StudioService } from '../../../kernel/studio.ts'
import * as fs from 'node:fs'
import * as nodePath from 'node:path'
import * as paths from '../../paths.ts'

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

/** 外部 provider 腿（只视频）：显式选家走 /studio/providers/video/generate，信封与错误码与真客户端逐字同源。 */
async function submitExternalGen(
  svc: StudioService, provider: string, body: Record<string, unknown>,
): Promise<Record<string, unknown>> {
  const out = await injectRoute(svc, 'POST', '/studio/providers/video/generate', { ...body, provider })
  if (out.status >= 400) {
    const err = out.body.error as { code?: unknown; message?: unknown } | undefined
    throw new AgentToolError(
      String(err?.code ?? 'provider_error'),
      String(err?.message ?? `provider 路由返回 HTTP ${out.status}`),
    )
  }
  return out.body
}

/** 种子滚算（2026-12-23）：seed 缺 / ≤0 = 「不固定」（与前端 rollSeed 同口径）——引擎缺省 0，
 *  0 直发会同 seed 同几何互相覆盖（实测五发视频落进同一个文件）。发出前掷一颗真种子；
 *  人钉过的种子（>0）原样透传（复现那条路不能被壳动掉）。文件名级防撞在引擎侧（outnames：
 *  时间戳 + 撞名递增），两层各管一段：这里管「内容不同」，那里管「名字不撞」。 */
export function applySeedRoll(payload: Record<string, unknown>): Record<string, unknown> {
  const n = Number(payload.seed)
  if (Number.isFinite(n) && n > 0) return payload
  return { ...payload, seed: 1 + Math.floor(Math.random() * 2_147_483_646) }
}

/** 素材面只吃磁盘路径（engine_gaps.md:17）：画布节点 / 行契约 / agent 目标里流的是媒体坐标
 *  （``input/…`` 等），单发与批量都见过坐标直进引擎换 internal FileNotFoundError（2026-12-25
 *  真机账）。这里统一换回磁盘路径（与媒体路由同源 resolveId，带存在闸）；绝对路径透传；
 *  裸名按画布约定落输入根。认不出 / 不在盘上 = 显式拒，不把半截坐标扔进引擎。 */
const MATERIAL_PATH_KEYS = ['refs', 'ref_images', 'ref_videos', 'ref_audios',
  'first_frame', 'last_frame', 'first_frames', 'last_frames'] as const

function materialPath(raw: string): string {
  const item = String(raw ?? '').trim()
  if (item === '') return item
  if (nodePath.isAbsolute(item)) return item
  const resolved = resolveId(item)
  if (resolved.ok) return resolved.target
  const candidate = nodePath.join(paths.inputRoot(), item)
  if (fs.existsSync(candidate)) return candidate
  throw new AgentToolError(resolved.code, `素材面只吃磁盘路径：${resolved.message}`)
}

export function withMaterialPaths(payload: Record<string, unknown>): Record<string, unknown> {
  const out = { ...payload }
  for (const key of MATERIAL_PATH_KEYS) {
    const value = out[key]
    if (Array.isArray(value)) {
      // 逐发嵌套（list[list]，批量逐段参考面）：逐组各自解析；共享 / 逐发锚点数组照旧逐条解析
      if (value.length > 0 && Array.isArray(value[0])) {
        out[key] = value.map((group) => (group as unknown[]).map((item) => materialPath(String(item ?? ''))))
      } else {
        out[key] = value.map((item) => materialPath(String(item ?? '')))
      }
    } else if (typeof value === 'string' && value.trim() !== '') {
      out[key] = materialPath(value.trim())
    }
  }
  return out
}

/** 开窗参数：从转发后形态取（family / quant / models.dit / lora 路径——与单发同口径）。 */
function windowArgsOf(forwarded: Record<string, unknown>):
  [family: string, quant: string, ditFile: string, lora: string[]] {
  const models = forwarded.models
  const ditFile = models !== null && typeof models === 'object' && !Array.isArray(models)
    ? String((models as Record<string, unknown>).dit ?? '')
    : ''
  const lora = Array.isArray(forwarded.lora) ? llmWindow.loraPathsOf(forwarded.lora) : []
  return [String(forwarded.family ?? ''), String(forwarded.quant ?? ''), ditFile, lora]
}

/** 单发提交：开窗口（家族门槛）→ 转发收账；显式失败先 release 不悬空窗。 */
async function submitGen(
  svc: StudioService, suffix: 'image/generate' | 'video/generate', payload: Record<string, unknown>,
): Promise<Record<string, unknown>> {
  assertLoraPathsExist(withLoraField(withModelField(payload)))
  const [family, quant, ditFile, lora] = windowArgsOf(withLoraField(withModelField(payload)))
  const opened = await openWindowForGen(svc, family, quant, ditFile, lora)
  return forwardGenPayload(svc, suffix, payload, opened)
}

/** 转发 + 回执收账（单发与批量共用；批量 N 发只开一次窗）。`opened` = 这批有没有窗。 */
async function forwardGenPayload(
  svc: StudioService, suffix: 'image/generate' | 'video/generate',
  payload: Record<string, unknown>, opened: boolean,
): Promise<Record<string, unknown>> {
  const forwarded = applySeedRoll(withLoraField(withModelField(withMaterialPaths(payload))))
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

/** 批量上限：一发 ~2 分钟起，8 发已 ~16 分钟——再多拆批，不囤队列。 */
const BATCH_SHOTS_MAX = 8

/** 批量公共腿（视频 / 图像同一条）：provider 闸 → 共享展开（kind 专属尾）→
 *  prompts 裁决（显式 prompts[] 优先；缺省/全空回落 显式 prompt → 预设 prompt 成唯一一发）→
 *  一条批作业（video/batch 或 image/batch）→ 回 job_ids[]。 */
async function runBatchGen(
  svc: StudioService, args: Record<string, unknown>, kind: 'image' | 'video',
): Promise<Record<string, unknown>> {
  const provider = String(args.provider ?? '').trim()
  if (provider !== '' && provider !== 'neolab') {
    throw new AgentToolError('batch_provider_unsupported',
      kind === 'image'
        ? `图像批量只吃 neolab 引擎串行队列（图像没有外部 provider 腿）：provider=${provider}`
        : `批量只吃 neolab 引擎串行队列（外部 provider 腿没搬）：provider=${provider}`)
  }
  // 共享参数展开链与对应单发工具逐字一致（preset → turbo → size →〔video：mode〕→ model → lora）；
  // 批量载荷只用 prompts[]：预设的 prompt 不进载荷（与 prompts 同发会被引擎互斥拒），
  // 只在 prompts 缺省/全空时兜底成唯一一发（显式 prompts[] 一律优先）。
  const shared = { ...args }
  delete shared.prompts
  delete shared.prompt
  delete shared.provider
  const presetExpanded = withGenPreset(shared, kind, listPresets())
  const presetPrompt = String(presetExpanded.prompt ?? '').trim()
  delete presetExpanded.prompt
  const prompts = resolveBatchPrompts(args, String(args.prompt ?? '').trim(), presetPrompt)
  const expanded = await withFactoryVideoLora(svc, await applyTurboArg(svc, presetExpanded, kind), kind)
  if (kind === 'video') {
    const def = turboById(String(presetExpanded.turbo ?? '').trim())
    if (def !== null && def.t2vaOnly && hasVideoMaterial(expanded)) {
      throw new AgentToolError('mode_material_conflict', `${def.label} 只吃文生视频：去掉素材，或不挂加速档`)
    }
  }
  let base = withSizeFields(expanded)
  if (kind === 'video') {
    base = withVideoModeFields(base)
    base = (await withMaterialVaeFields(base, svc)).payload
  }
  // 窗口开一次：N 发共用（引擎串行队列、会话保温——发与发之间没有卸载来回）。
  assertLoraPathsExist(withLoraField(withModelField(base)))
  const [family, quant, ditFile, lora] = windowArgsOf(withLoraField(withModelField(base)))
  const opened = await openWindowForGen(svc, family, quant, ditFile, lora)
  if (kind === 'video') {
    // 批量视频：一条 batch_video 作业（引擎 BatchRunner——TE 一次编码全部、DiT 全程驻留、
    // 解码前只散一次、settle 一次）。逐发种子与 N 发口径一致：seed 未钉则逐发滚一颗
    // （故事板要 variety）；钉了全批共享。会话缓存键全批一致（共享参数），发间不重读磁盘。
    const withFields = withLoraField(withModelField(withMaterialPaths(base)))
    const pinnedSeed = Number(withFields.seed)
    const forwarded: Record<string, unknown> = { ...withFields, prompts }
    if (!(Number.isFinite(pinnedSeed) && pinnedSeed > 0)) {
      forwarded.seeds = prompts.map(() => 1 + Math.floor(Math.random() * 2_147_483_646))
    }
    let outcome: ForwardOutcome
    try {
      outcome = await forwardEngine(svc, 'POST', 'video/batch', { bodyText: JSON.stringify(forwarded) })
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
    const id = String(body.id ?? '')
    if (id === '') {
      throw new AgentToolError('batch_submit_no_id', '批量提交没回作业 id：这一批无法追踪')
    }
    recordJobSnapshot(body)
    return { batch: true, count: prompts.length, job_ids: [id], status: 'queued' }
  }
  // 批量图像：一条 batch_image 作业（引擎 BatchRunner——条件/采样/解码各一次装载、settle 一次）。
  // 逐发种子与视频批同口径：seed 未钉则逐发滚一颗；钉了全批共享。
  const withFields = withLoraField(withModelField(base))
  const pinnedSeed = Number(withFields.seed)
  const forwarded: Record<string, unknown> = { ...withFields, prompts }
  if (!(Number.isFinite(pinnedSeed) && pinnedSeed > 0)) {
    forwarded.seeds = prompts.map(() => 1 + Math.floor(Math.random() * 2_147_483_646))
  }
  let outcome: ForwardOutcome
  try {
    outcome = await forwardEngine(svc, 'POST', 'image/batch', { bodyText: JSON.stringify(forwarded) })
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
  const id = String(body.id ?? '')
  if (id === '') {
    throw new AgentToolError('batch_submit_no_id', '批量提交没回作业 id：这一批无法追踪')
  }
  recordJobSnapshot(body)
  return { batch: true, count: prompts.length, job_ids: [id], status: 'queued' }
}

/** 批量提示词裁决：显式 prompts[] 一律优先；缺省/全空时回落 显式 prompt → 预设 prompt
 *  （成唯一一发，与单发工具的预设回落同语义）；都没有 → 显式拒（同既往码与文案）。 */
export function resolveBatchPrompts(
  args: Record<string, unknown>, explicitPrompt: string, presetPrompt: string,
): string[] {
  const raw = args.prompts
  if (Array.isArray(raw)) {
    const prompts = raw.map((p) => String(p ?? '').trim()).filter((p) => p !== '')
    if (prompts.length > 0) {
      if (prompts.length > BATCH_SHOTS_MAX) {
        throw new AgentToolError('batch_prompts_overflow',
          `批量至多 ${BATCH_SHOTS_MAX} 发（收到 ${prompts.length} 发）：拆批发，不囤队列`)
      }
      return prompts
    }
    if (explicitPrompt !== '') return [explicitPrompt]
    if (presetPrompt !== '') return [presetPrompt]
    throw new AgentToolError('batch_prompts_missing', 'prompts 全空：至少给一条非空提示词')
  }
  if (explicitPrompt !== '') return [explicitPrompt]
  if (presetPrompt !== '') return [presetPrompt]
  throw new AgentToolError('batch_prompts_missing', 'prompts 必填：非空字符串数组（1..8 发）')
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

/* 锚点 / 参考素材面的 VAE 件自动补（2026-12-25）：引擎 resolve_models 会按家族默认回落，
 *  但请求不明说 video_vae / audio_vae 时锚点作业的账本不自描述 —— agent 腿与任何消费方都看不出
 *  这一发出片用了哪些 VAE 件。发前按素材面所需角色补家族 manifest 默认（显式件优先、不覆盖）。
 *  引擎侧 resolve_models 落的是同一份默认，故本补纯为契约澄清：请求自描述、会话复用账
 *  （cache_key 吃已解析路径）不变。真正的锚点显式拒修复在引擎 ensure 缝（被逐出的 VAE 重读）。 */

/** 家族 manifest 角色默认（role -> 默认文件名）。家族认不出 / manifest 不可用 / family=auto = 空表。 */
async function familyRoleDefaults(svc: StudioService, family: string): Promise<Record<string, string>> {
  const id = String(family ?? '').trim()
  if (id === '' || id === 'auto' || svc.engine === null) return {}
  try {
    const manifest = (await svc.engine.manifest()) as { families?: Record<string, unknown> } | null
    const hit = manifest?.families?.[id] as { roles?: unknown } | undefined
    const roles = Array.isArray(hit?.roles) ? hit!.roles : []
    const out: Record<string, string> = {}
    for (const row of roles) {
      if (row !== null && typeof row === 'object') {
        const role = String((row as Record<string, unknown>).role ?? '')
        const def = String((row as Record<string, unknown>).default ?? '')
        if (role !== '' && def !== '') out[role] = def
      }
    }
    return out
  } catch {
    return {}
  }
}

/** 视频素材面（锚点 / 参考）-> 必备 VAE 角色表：首尾帧锚点与图 / 视频参考要 video_vae；
 *  音轨参考要 audio_vae。空表 = 无素材面（纯文生视频，引擎按默认全resolve）。 */
export function materialVaeRoles(payload: Record<string, unknown>): string[] {
  const roles = new Set<string>()
  const present = (key: string): boolean => {
    const value = payload[key]
    if (Array.isArray(value)) return value.length > 0
    return String(value ?? '').trim() !== ''
  }
  if (present('first_frame') || present('last_frame') || present('first_frames')
      || present('last_frames') || present('ref_images') || present('ref_videos')) {
    roles.add('video_vae')
  }
  if (present('ref_audios')) roles.add('audio_vae')
  return [...roles]
}

/** 纯补件：按给定家族默认填缺的 VAE 件（显式件优先、不覆盖）。返回补后请求体 + 补件账。 */
export function fillMaterialVae(payload: Record<string, unknown>, defaults: Record<string, string>): {
  payload: Record<string, unknown>
  filled: Record<string, string>
} {
  const roles = materialVaeRoles(payload)
  const filled: Record<string, string> = {}
  if (roles.length === 0) return { payload, filled }
  const modelsIn = payload.models
  const models = modelsIn !== null && typeof modelsIn === 'object' && !Array.isArray(modelsIn)
    ? { ...(modelsIn as Record<string, unknown>) }
    : {}
  for (const role of roles) {
    if (String(models[role] ?? '').trim() !== '') continue
    const def = defaults[role]
    if (def !== undefined) {
      models[role] = def
      filled[role] = def
    }
  }
  if (Object.keys(filled).length === 0) return { payload, filled }
  return { payload: { ...payload, models }, filled }
}

/** 异步包装：取家族 manifest 默认后补件。无素材面 / 全显式 = 原样返回、空账。 */
export async function withMaterialVaeFields(
  payload: Record<string, unknown>,
  svc: StudioService,
): Promise<{ payload: Record<string, unknown>; filled: Record<string, string> }> {
  if (materialVaeRoles(payload).length === 0) return { payload, filled: {} }
  const defaults = await familyRoleDefaults(svc, String(payload.family ?? ''))
  return fillMaterialVae(payload, defaults)
}

/* LoRA 路径存在性闸（发与 preview 之前先判，省得烧显存才显式拒）：
 *  模型根里找不到就显式拒 lora_not_found，并附相似候选（同目录或名字包含）——
 *  与引擎同码同口径，只是早一发且带候选，调用方一轮就能改对。 */
const LORA_WEIGHT_EXTS = new Set(['.safetensors', '.ckpt', '.pt', '.pth', '.bin', '.gguf'])
const LORA_SCAN_CAP = 20000
const LORA_CANDIDATE_CAP = 5

/** 模型根里的权重文件（相对路径、斜杠归一；深度与条数封顶，大根不扫穿）。 */
function scanWeightRel(root: string): string[] {
  const out: string[] = []
  const walk = (dir: string, depth: number): void => {
    if (out.length >= LORA_SCAN_CAP || depth > 4) return
    let entries: fs.Dirent[]
    try {
      entries = fs.readdirSync(dir, { withFileTypes: true })
    } catch {
      return
    }
    for (const entry of entries) {
      if (out.length >= LORA_SCAN_CAP) return
      const abs = nodePath.join(dir, entry.name)
      if (entry.isDirectory()) {
        walk(abs, depth + 1)
      } else if (entry.isFile() && LORA_WEIGHT_EXTS.has(nodePath.extname(entry.name).toLowerCase())) {
        out.push(nodePath.relative(root, abs).split(nodePath.sep).join('/'))
      }
    }
  }
  walk(root, 0)
  return out
}

/** 未命中时的相似候选：同目录或去扩展名后的名字互相包含；空候选时指搜索入口。 */
function loraMissMessage(rel: string, root: string): string {
  const norm = rel.split('\\').join('/')
  const base = nodePath.basename(norm).toLowerCase()
  const stem = base.replace(/\.(safetensors|ckpt|pt|pth|bin|gguf)$/, '')
  const dir = nodePath.dirname(norm).toLowerCase()
  const candidates: string[] = []
  for (const row of scanWeightRel(root)) {
    const lower = row.toLowerCase()
    const rowBase = nodePath.basename(lower)
    const rowStem = rowBase.replace(/\.(safetensors|ckpt|pt|pth|bin|gguf)$/, '')
    const rowDir = nodePath.dirname(lower)
    const sameDir = dir !== '' && rowDir === dir
    const similar = stem.length >= 2 && (rowStem.includes(stem) || stem.includes(rowStem))
    if (sameDir || similar) {
      candidates.push(row)
      if (candidates.length >= LORA_CANDIDATE_CAP) break
    }
  }
  if (candidates.length > 0) {
    return `LoRA 文件不存在：${rel}。相似候选：${candidates.join('、')}`
  }
  return `LoRA 文件不存在：${rel}。库内无相似权重名，搜 lora 走 studio_models_list（role=lora / query=…）`
}

/** lora 表逐条存在性闸（归形状之后调）。候选口径与引擎 `_resolve_lora_path` 同一条：
 *  绝对原样 / CWD 相对 / 模型根相对，第一个在盘上的算数；都不在才显式拒并附候选。 */
export function assertLoraPathsExist(payload: Record<string, unknown>): Record<string, unknown> {
  const lora = payload.lora
  if (!Array.isArray(lora)) return payload
  const root = paths.modelRoot()
  for (const entry of lora as Array<Record<string, unknown>>) {
    const rel = String(entry.path ?? '').trim()
    if (rel === '') continue
    const candidates = nodePath.isAbsolute(rel)
      ? [rel]
      : [nodePath.resolve(process.cwd(), rel), nodePath.resolve(root, rel)]
    if (candidates.some((cand) => fs.existsSync(cand))) continue
    throw new AgentToolError('lora_not_found', loraMissMessage(rel, root))
  }
  return payload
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
  const firsts = Array.isArray(out.first_frames) ? out.first_frames : []
  const lasts = Array.isArray(out.last_frames) ? out.last_frames : []
  const hasFirst = first !== '' || firsts.some((f) => String(f ?? '').trim() !== '')
  const hasLast = last !== '' || lasts.some((l) => String(l ?? '').trim() !== '')
  const imgs = Array.isArray(out.ref_images) ? out.ref_images.length : 0
  const vids = Array.isArray(out.ref_videos) ? out.ref_videos.length : 0
  const auds = Array.isArray(out.ref_audios) ? out.ref_audios.length : 0
  if (mode === 'fl2va' && !hasFirst && !hasLast) {
    throw new AgentToolError('mode_material_missing', '首尾帧模式至少要填首帧或尾帧')
  }
  if (mode === 'ref2va' && !imgs && !vids && !auds) {
    throw new AgentToolError('mode_material_missing', '全参考模式至少要有一发图 / 视频 / 音频参考')
  }
  if (auds > 0 && !imgs && !vids) {
    throw new AgentToolError('ref_audio_lone', '参考音频必须与图 / 视频同发（内核拒纯音频参考）')
  }
  if (mode === 't2va' && (hasFirst || hasLast || imgs > 0 || vids > 0 || auds > 0)) {
    throw new AgentToolError('mode_material_conflict',
      '文生视频模式不吃素材：去掉素材，或换首尾帧（fl2va）/ 全参考（ref2va）模式')
  }
  return out
}

/** 生成预设库共享直通键（两页通用；仅调用方没给该键时落，显式入参一律优先）。 */
const PRESET_SHARED_KEYS = [
  'family', 'quant', 'width', 'height', 'steps', 'cfg', 'shift',
  'sampler', 'scheduler', 'attn', 'negative', 'step_cache', 'step_cache_threshold', 'provider',
] as const

/** 出片追加键（出图不收：页外键不进请求，只不收键、不静默换值）。 */
const PRESET_VIDEO_KEYS = [
  'fps', 'frames', 'audio', 'keyframe_noise', 'tae', 'upscale', 'plato_key', 'two_pass',
] as const

/**
 * `preset` 便利位（生成预设库条目，id 优先、精确名字兜底）：命中后把预设 seed 展开进这一发请求。
 * 纯缝（与 withSizeFields 同款）：rows 由调用方交 listPresets()，测试直打不过 MCP / 循环层。
 * `preset` 键自身摘除（不进引擎请求体，同 turbo / size 被消费的口径）。
 */
export function withGenPreset(
  args: Record<string, unknown>, kind: 'image' | 'video', rows: GenPresetRow[],
): Record<string, unknown> {
  const out: Record<string, unknown> = { ...args }
  const wanted = String(out.preset ?? '').trim()
  delete out.preset
  if (wanted === '') return out
  const byId = rows.filter((row) => row.id === wanted)
  let row: GenPresetRow
  if (byId.length > 0) {
    row = byId[0] as GenPresetRow
  } else {
    const byName = rows.filter((item) => item.name === wanted)
    if (byName.length === 0) {
      throw new AgentToolError('preset_not_found',
        `生成预设认不出：${wanted}（清单见 studio_gen_presets_list；加速档走 turbo 位，不是这里）`)
    }
    if (byName.length > 1) {
      throw new AgentToolError('preset_name_ambiguous',
        `生成预设重名：${wanted}（${byName.length} 条同名；用 id 点名：${byName.map((item) => item.id).join(' / ')}）`)
    }
    row = byName[0] as GenPresetRow
  }
  if (row.page !== kind) {
    throw new AgentToolError('preset_page_mismatch',
      `生成预设「${row.name}」落在 ${row.page} 页：这枚工具只吃 ${kind} 预设`)
  }
  const seed = row.seed
  for (const key of PRESET_SHARED_KEYS) {
    if (out[key] === undefined && seed[key] !== undefined) out[key] = seed[key]
  }
  if (kind === 'video') {
    for (const key of PRESET_VIDEO_KEYS) {
      if (out[key] === undefined && seed[key] !== undefined) out[key] = seed[key]
    }
    // 出片钉 frames：duration 只是展示键、不进请求；只带 duration 的出片预设显式拒
    // （不静默换算、不在宿主复制前端帧网格逻辑）。
    if (seed.duration !== undefined && seed.frames === undefined && out.frames === undefined) {
      throw new AgentToolError('preset_frames_missing',
        `生成预设「${row.name}」只有 duration 没有 frames：存出片预设请钉 frames（duration 只是展示键，进请求的是帧数）`)
    }
  }
  // models 按角色逐格合并（显式同名角色优先）；调用方显式 `model` 串优先于 seed 的
  // models.dit —— 与 withModelField「已给 dit 不覆盖」同口径。
  const seedModels = seed.models !== null && typeof seed.models === 'object' && !Array.isArray(seed.models)
    ? seed.models as Record<string, unknown> : null
  if (seedModels !== null) {
    const explicitModel = typeof out.model === 'string' && out.model.trim() !== ''
    const merged = out.models !== null && typeof out.models === 'object' && !Array.isArray(out.models)
      ? { ...(out.models as Record<string, unknown>) } : {}
    for (const [role, name] of Object.entries(seedModels)) {
      if (role === 'dit' && explicitModel) continue
      if (merged[role] === undefined) merged[role] = name
    }
    if (Object.keys(merged).length > 0) out.models = merged
  }
  // loras → lora：调用方显式 `lora` 整表替换（不与 seed 合）；没给则 seed 整表进。
  if ((out.lora === undefined || out.lora === null) && Array.isArray(seed.loras)) {
    out.lora = seed.loras
  }
  // seed 的 `preset`（turbo id）→ out.turbo（仅当调用方没显式给 turbo），
  // 随后照旧走 applyTurboArg 展开 —— 与页面「加速预设最后钉」同序。
  if (String(out.turbo ?? '').trim() === '' && typeof seed.preset === 'string' && seed.preset.trim() !== '') {
    out.turbo = seed.preset
  }
  // 种子 > 0 才落（≤0 = 「不固定」：宿主发出前滚真种子——applySeedRoll，与前端 rollSeed
  // 一致；引擎缺省 0，0 直发会同 seed 同几何覆盖彼此）。
  if (out.seed === undefined && typeof seed.seed === 'number' && seed.seed > 0) {
    out.seed = seed.seed
  }
  // 提示词回落：args.prompt 空/缺且 row.prompt 非空 → 用预设的（页面钉回同语义）；
  // 两处都空 → 照发，引擎 request_invalid 显式拒（不在工具面另造码）。
  if (String(out.prompt ?? '').trim() === '' && row.prompt !== '') {
    out.prompt = row.prompt
  }
  return out
}

/** 加速档可用性要吃的上下文：家族声明（manifest）× 本机候选（清单；扫描中 = loaded false）。 */
export async function turboContext(svc: StudioService, family: string): Promise<{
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
  const patch = expandTurbo(def, fam, rows, family,
    String((args.models !== null && typeof args.models === 'object'
      ? (args.models as Record<string, unknown>).dit : '') ?? ''))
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
  for (const key of ['sampler', 'scheduler', 'steps', 'shift', 'step_cache', 'plato_key', 'two_pass'] as const) {
    if (patch[key] !== undefined) out[key] = patch[key]
  }
  return out
}

/** 出厂配对默认（2026-12-25 用户指正）：家族声明了 `sampling.default_lora` 且调用方
 *  没显式给加速档 / LoRA / 步数时，补出厂配对 —— H3 的 pika：默认 LoRA + 出厂步数 + euler
 *  （与 turbo `pika` 同一张表、同一展开序）。真机账：不挂配对跑 20 步，几秒成片十分钟起步
 *  （partial 流式档 ~150 s/步）；挂上配对步数落出厂 8。显式位一律优先于默认 —— 默认是
 *  「补空位」不是「盖显式」；配对落了明账进日志（不静默）。 */
export async function withFactoryVideoLora(
  svc: StudioService, args: Record<string, unknown>, kind: 'image' | 'video',
): Promise<Record<string, unknown>> {
  if (kind !== 'video') return args
  if (String(args.turbo ?? '').trim() !== '') return args
  if (args.lora !== undefined && args.lora !== null) return args
  const family = String(args.family ?? '').trim()
  if (family === '') return args
  const { fam, rows, loaded } = await turboContext(svc, family)
  if (!loaded || fam === null) return args
  const sampling = (fam.sampling ?? {}) as Record<string, unknown>
  if (String(sampling.default_lora ?? '').trim() === '') return args
  const def = turboById('pika')
  if (def === null) return args
  const patch = expandTurbo(def, fam, rows, family,
    String((args.models !== null && typeof args.models === 'object'
      ? (args.models as Record<string, unknown>).dit : '') ?? ''))
  const out: Record<string, unknown> = { ...args }
  const existing = out.models !== null && typeof out.models === 'object' && !Array.isArray(out.models)
    ? { ...(out.models as Record<string, unknown>) }
    : {}
  for (const [role, name] of Object.entries(patch.models)) {
    if (name === '') delete existing[role]
    else existing[role] = name
  }
  if (Object.keys(existing).length > 0) out.models = existing
  if (Array.isArray(patch.lora) && out.lora === undefined) out.lora = patch.lora
  for (const key of ['sampler', 'steps', 'shift'] as const) {
    if (patch[key] !== undefined && out[key] === undefined) out[key] = patch[key]
  }
  logLine('info', 'gen', `factory pairing default family=${family} `
    + `lora=${Array.isArray(patch.lora) ? String((patch.lora[0] as Record<string, unknown>)?.path ?? '') : ''} `
    + `steps=${String(patch.steps ?? '')}`)
  return out
}

/** 出片素材面在不在场（t2va 系预设带素材显式拒；页面侧是清素材切模式）。 */
function hasVideoMaterial(payload: Record<string, unknown>): boolean {
  const nonEmptyList = (v: unknown): boolean =>
    Array.isArray(v) && v.some((x) => String(x ?? '').trim() !== '')
  return String(payload.first_frame ?? '').trim() !== ''
    || String(payload.last_frame ?? '').trim() !== ''
    || nonEmptyList(payload.first_frames)
    || nonEmptyList(payload.last_frames)
    || (Array.isArray(payload.ref_images) && payload.ref_images.length > 0)
    || (Array.isArray(payload.ref_videos) && payload.ref_videos.length > 0)
    || (Array.isArray(payload.ref_audios) && payload.ref_audios.length > 0)
}

/**
 * 预览载荷构造：展开链与生成工具逐字一致（**预览即所发**）——preset → turbo →（video：t2vaOnly
 * 素材校验）→ size →（video：mode）→ model → lora。预览专属位（kind / provider，及已退役的
 * predict）发出前摘除：引擎请求契约不认这些键（_from_dict 显式拒 request_field_unknown）。
 * 不开窗、不入队——载荷交给 /engine/dry-run 解析。
 */
async function buildPreviewPayload(
  svc: StudioService, args: Record<string, unknown>, kind: 'image' | 'video',
): Promise<{ payload: Record<string, unknown>; material?: Record<string, unknown> }> {
  const presetExpanded = withGenPreset(args, kind, listPresets())
  const expanded = await withFactoryVideoLora(svc, await applyTurboArg(svc, presetExpanded, kind), kind)
  if (kind === 'video') {
    const def = turboById(String(presetExpanded.turbo ?? '').trim())
    if (def !== null && def.t2vaOnly && hasVideoMaterial(expanded)) {
      throw new AgentToolError('mode_material_conflict',
        `${def.label} 只吃文生视频：去掉素材，或不挂加速档`)
    }
  }
  let payload = withSizeFields(expanded)
  let material: Record<string, unknown> | undefined
  if (kind === 'video') {
    payload = withVideoModeFields(payload)
    // 素材面明账（dry-run 检测）：锚点 / 参考作业要哪些 VAE 件、各件怎么落（显式 / 家族默认 / 落空）。
    // 补件与生成工具同一腿（withMaterialVaeFields）；明账只多一步 coverage，让 agent 腿烧显存前
    // 就看清「这一发是锚点作业、VAE 件齐不齐」，而不是发出去才显式拒。
    const roles = materialVaeRoles(payload)
    if (roles.length) {
      const modelsIn = payload.models
      const original = modelsIn !== null && typeof modelsIn === 'object' && !Array.isArray(modelsIn)
        ? (modelsIn as Record<string, unknown>) : {}
      const filled = await withMaterialVaeFields(payload, svc)
      payload = filled.payload
      const coverage: Record<string, string> = {}
      for (const role of roles) {
        coverage[role] = String(original[role] ?? '').trim() !== '' ? 'explicit'
          : filled.filled[role] !== undefined ? 'family_default'
          : 'unresolved'
      }
      material = { required: roles, coverage }
    }
  }
  payload = withLoraField(withModelField(payload))
  assertLoraPathsExist(payload)
  delete payload.kind
  delete payload.predict
  delete payload.provider
  return { payload, material }
}

export const GEN_TOOLS: AgentTool[] = [
  {
    name: 'studio_gen_image',
    description: '提交一发图像生成作业（detach 语义：立即回作业快照）：与 POST /engine/image/generate 同一条转发路径，入队即落一条历史；参数以引擎 manifest 为唯一权威（越表字段引擎显式拒）。尺寸走 width/height；`size`（"WxH"）是 CLI 同口径便利位，发出前换算。同家族同参数多发请走 studio_gen_image_batch（一窗串行队列、免卸载来回）。',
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
        out_name: { type: 'string', description: '显式产物文件名（缺省 = 引擎默认名 {prefix}_{family}_{几何}_{seed}_{时间戳}；只收纯文件名，被占自动递增 _2/_3——永不覆盖）' },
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
        turbo: { type: 'string', description: '加速档 id（vdn / pi / pika / tea，清单见 studio_turbo）：展开成角色权重 + 采样档再发；互斥格与 LoRA 先清；与生成预设库 `preset` 位不是一回事（预设清单见 studio_gen_presets_list）' },
        preset: { type: 'string', description: '生成预设库条目（「我的预设」，清单见 studio_gen_presets_list；id 优先、精确名字兜底）：命中后把预设 seed 展开进这一发，显式入参一律优先于预设；页不符 / 零命中 / 重名显式拒。**与加速档 turbo 不是一回事**（加速档清单见 studio_turbo），误塞 turbo id 显式拒 preset_not_found' },
        provider: { type: 'string', description: '显式选家（缺省 neolab）；外部 provider 只视频：图像位给了外部家显式拒' },
      },
      required: ['prompt'],
    },
    run: async (svc, args) => {
      const presetExpanded = withGenPreset(args, 'image', listPresets())
      const provider = String(presetExpanded.provider ?? '').trim()
      if (provider !== '' && provider !== 'neolab') {
        throw new AgentToolError(
          'provider_image_unsupported',
          `外部 provider 腿只视频（图像没搬）：图像生成走 neolab 引擎（provider: ${provider}）`,
        )
      }
      return submitGen(svc, 'image/generate', withSizeFields(await applyTurboArg(svc, presetExpanded, 'image')))
    },
  },
  {
    name: 'studio_gen_video',
    description: '提交一发视频生成作业（detach 语义；帧网格 17n+5 由引擎校验）：与 POST /engine/video/generate 同一条转发路径。尺寸走 width/height；`size`（"WxH"）是 CLI 同口径便利位，发出前换算。模式位做校验（引擎按素材面推导模式，契约无 mode 字段）；素材位 = 首尾帧锚点与图 / 视频 / 音频参考。锚点 / 参考素材面的 video_vae / audio_vae 缺件发出前按家族默认自动补（显式件优先）——请求自描述，免 agent 腿绕「显式拒 → 补件重发」。同家族同参数多发请走 studio_gen_video_batch（一窗串行队列、免卸载来回、免每发冷装权重）。',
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
        seed: { type: 'integer', description: '种子（缺省滚一颗真种子；钉 >0 原样透传）' },
        out_name: { type: 'string', description: '显式产物文件名（缺省 = 引擎默认名 {prefix}_{family}_{几何}_{seed}_{时间戳}；只收纯文件名，被占自动递增 _2/_3——永不覆盖）' },
        sampler: { type: 'string', description: '采样核（manifest families[].sampling.kernels 词表；空 = 家族出厂）' },
        scheduler: { type: 'string', description: '调度器（sampling.schedulers 词表；加速角色配对的档，错配引擎显式拒）' },
        shift: { type: 'number', description: 'shift（空 = 家族 video_sampling.shift_video）' },
        attn: { type: 'string', description: '注意力档（家族 attn_modes 词表；空 = 家族首档）' },
        step_cache: { type: 'string', description: '步间缓存档（家族 step_cache_modes 词表 off/tea；阈值落家族默认档）' },
        plato_key: { type: 'string', description: 'Plato Keys donor TE 投影 key 路径（需家族 capabilities.plato_keys；空 = 生产目标塔）' },
        models: { type: 'object', description: '角色 → 文件名（dit / adapter / vdn_stage 等；`model` 便利位只写 dit）' },
        turbo: { type: 'string', description: '加速档 id（vdn / pi / pika / tea，清单见 studio_turbo）：展开成角色权重 + 采样档再发；互斥格与 LoRA 先清；vdn 仅文生视频（带素材显式拒）；与生成预设库 `preset` 位不是一回事（预设清单见 studio_gen_presets_list）' },
        preset: { type: 'string', description: '生成预设库条目（「我的预设」，清单见 studio_gen_presets_list；id 优先、精确名字兜底）：命中后把预设 seed 展开进这一发，显式入参一律优先于预设；页不符 / 零命中 / 重名显式拒。出片预设要钉 frames（只带 duration 显式拒 preset_frames_missing）。**与加速档 turbo 不是一回事**（加速档清单见 studio_turbo），误塞 turbo id 显式拒 preset_not_found' },
        provider: { type: 'string', description: '显式选家（缺省 neolab = 引擎代理腿）：tela / comfyui 走 /studio/providers/video/generate（只视频），不可用显式拒，永不自动路由' },
      },
      required: ['prompt'],
    },
    run: async (svc, args) => {
      const presetExpanded = withGenPreset(args, 'video', listPresets())
      const expanded = await withFactoryVideoLora(svc, await applyTurboArg(svc, presetExpanded, 'video'), 'video')
      const def = turboById(String(presetExpanded.turbo ?? '').trim())
      if (def !== null && def.t2vaOnly && hasVideoMaterial(expanded)) {
        throw new AgentToolError('mode_material_conflict', `${def.label} 只吃文生视频：去掉素材，或不挂加速档`)
      }
      const provider = String(expanded.provider ?? '').trim()
      if (provider !== '' && provider !== 'neolab') {
        const sized = withMaterialPaths(withSizeFields(expanded))
        return submitExternalGen(svc, provider, {
          prompt: sized.prompt,
          width: sized.width, height: sized.height,
          frames: sized.frames, steps: sized.steps, seed: sized.seed, cfg: sized.cfg,
          mode: String(sized.mode ?? '').trim() || 't2va',
          first_frame: String(sized.first_frame ?? '').trim(),
          last_frame: String(sized.last_frame ?? '').trim(),
          ref_images: Array.isArray(sized.ref_images) ? sized.ref_images : [],
          ref_videos: Array.isArray(sized.ref_videos) ? sized.ref_videos : [],
          ref_audios: Array.isArray(sized.ref_audios) ? sized.ref_audios : [],
        })
      }
      const sized = withVideoModeFields(withSizeFields(withMaterialPaths(expanded)))
      const filled = await withMaterialVaeFields(sized, svc)
      return submitGen(svc, 'video/generate', filled.payload)
    },
  },
  {
    name: 'studio_gen_video_batch',
    description: '同家族多发视频批量（2026-12-23 用户口径）：prompts[] 共享同一套参数，全部入引擎串行队列——'
      + '窗口只开一次、发与发之间没有卸载来回、会话全程保温（不反复重装载权重），串行执行、总时长 ≈ 各发之和。'
      + 'detach 语义：回 job_ids[]，循环逐发到终态再回喂。参数面 = studio_gen_video 除 prompt 外的共享位'
      + '（每发的提示词就是 prompts[] 条目）；外部 provider 腿没搬（批量只吃 neolab 引擎队列）。'
      + '逐段素材：首尾帧走 first_frames[]/last_frames[]（长度 = prompts 数，逐发取用），参考面走嵌套 ref_images/ref_videos/ref_audios'
      + '（数组的数组，逐段各自参考）；缺省全批共享 first_frame/last_frame/ref_*。素材是媒体路径、不进会话缓存键（逐段换素材不逐出）。'
      + '提交前先用 studio_media_list / 本次运行产物账查已有产物——已经成功的发次不要重烧。',
    inputSchema: {
      type: 'object',
      properties: {
        prompts: {
          type: 'array',
          items: { type: 'string' },
          description: '提示词清单（1..8 发；空串条目剔除；缺省/全空回落 显式 prompt 或预设 prompt 成唯一一发；全空且无回落显式拒 batch_prompts_missing；超上限显式拒 batch_prompts_overflow）',
        },
        mode: { type: 'string', description: '视频模式（校验口径与 studio_gen_video 逐字一致；发出前摘除）' },
        first_frame: { type: 'string', description: '首帧锚点（图路径；全批共享；需家族 keyframe_anchors）' },
        last_frame: { type: 'string', description: '尾帧锚点（图路径；全批共享；同上）' },
        first_frames: {
          type: 'array', items: { type: 'string' },
          description: '逐段首帧锚点（图路径数组，长度 = prompts 数；空串 = 该发无首帧）。给了逐发取用，缺省全批用 first_frame。故事板逐段关键帧走这里',
        },
        last_frames: {
          type: 'array', items: { type: 'string' },
          description: '逐段尾帧锚点（图路径数组，长度 = prompts 数；空串 = 该发无尾帧）。给了逐发取用，缺省全批用 last_frame',
        },
        ref_images: {
          type: 'array',
          items: { anyOf: [{ type: 'string' }, { type: 'array', items: { type: 'string' } }] },
          description: '参考图路径（≤9/发）。扁平 = 全批共享；嵌套（数组的数组，长度 = prompts 数）= 逐段各自参考图',
        },
        ref_videos: {
          type: 'array',
          items: { anyOf: [{ type: 'string' }, { type: 'array', items: { type: 'string' } }] },
          description: '参考视频路径（≤3/发）。扁平 = 全批共享；嵌套（长度 = prompts 数）= 逐段各自参考视频',
        },
        ref_audios: {
          type: 'array',
          items: { anyOf: [{ type: 'string' }, { type: 'array', items: { type: 'string' } }] },
          description: '参考音频路径（≤3/发；必须伴随图 / 视频）。扁平 = 全批共享；嵌套（长度 = prompts 数）= 逐段各自参考音频',
        },
        keyframe_noise: { type: 'number', description: '锚点噪声档（缺省 0.999）' },
        continue_from: { type: 'string', description: '续接源：记录 id 或成片 mp4 路径（需 capabilities.continuation）' },
        lora: { type: 'array', description: 'LoRA 注入 DiT：[{path, strength}] 或 ["path"]' },
        negative: { type: 'string', description: '负向提示词' },
        width: { type: 'integer', description: '宽（缺省 480）' },
        height: { type: 'integer', description: '高（缺省 256）' },
        size: { type: 'string', description: 'WxH 便利位（发出前换算 width/height）' },
        frames: { type: 'integer', description: '帧数（17n+5 网格）' },
        fps: { type: 'integer', description: '帧率（1..240）' },
        family: { type: 'string', description: '家族 id' },
        quant: { type: 'string', description: 'DiT 码制（缺省家族出厂码制）' },
        model: { type: 'string', description: 'DiT 模型文件名（发出前换算 models.dit）' },
        steps: { type: 'integer', description: '步数（缺省 = 家族出厂档）' },
        cfg: { type: 'number', description: 'CFG（家族窗口内）' },
        audio: { type: 'boolean', description: '音轨（缺省 true）' },
        seed: { type: 'integer', description: '种子（缺省每发滚一颗真种子；钉 >0 原样透传——批量各发同种子会同图）' },
        out_name: { type: 'string', description: '显式产物文件名（缺省 = 引擎默认名 {prefix}_{family}_{几何}_{seed}_{时间戳}；只收纯文件名。批量各发共用此名、按发递增 _2/_3 区分；永不覆盖）' },
        sampler: { type: 'string', description: '采样核（manifest 词表）' },
        scheduler: { type: 'string', description: '调度器（manifest 词表）' },
        shift: { type: 'number', description: 'shift（空 = 家族 video_sampling.shift_video）' },
        attn: { type: 'string', description: '注意力档（家族 attn_modes 词表）' },
        step_cache: { type: 'string', description: '步间缓存档（off/tea）' },
        plato_key: { type: 'string', description: 'Plato Keys donor key（需 capabilities.plato_keys）' },
        models: { type: 'object', description: '角色 → 文件名（dit / adapter / vdn_stage 等）' },
        turbo: { type: 'string', description: '加速档 id（清单见 studio_turbo；与生成预设库 preset 位不是一回事）' },
        preset: { type: 'string', description: '生成预设库条目（清单见 studio_gen_presets_list）：命中后共享位展开进每一发；prompts[] 一律显式优先；prompts 缺省/全空时预设的 prompt 兜底成唯一一发' },
      },
      required: ['prompts'],
    },
    run: async (svc, args) => runBatchGen(svc, args, 'video'),
  },
  {
    name: 'studio_gen_image_batch',
    description: '同家族多发图像批量：prompts[] 共享同一套参数，提交为一条 batch_image 作业——'
      + '窗口只开一次、引擎条件/采样/解码各一次装载、settle 一次，发间不重读权重。'
      + 'detach 语义：回 job_ids[]（单作业），循环轮到终态后按 metrics.shots[] 逐发回喂。'
      + '参数面 = studio_gen_image 除 prompt 外的共享位（每发的提示词就是 prompts[] 条目）；图像只有 neolab 引擎腿。'
      + '提交前先用 studio_media_list / 本次运行产物账查已有产物——已经成功的发次不要重烧。',
    inputSchema: {
      type: 'object',
      properties: {
        prompts: {
          type: 'array',
          items: { type: 'string' },
          description: '提示词清单（1..8 发；空串条目剔除；缺省/全空回落 显式 prompt 或预设 prompt 成唯一一发；全空且无回落显式拒 batch_prompts_missing；超上限显式拒 batch_prompts_overflow）',
        },
        negative: { type: 'string', description: '负向提示词' },
        family: { type: 'string', description: '家族 id（缺省 auto = 引擎按权重 header 反解）' },
        quant: { type: 'string', description: 'DiT 码制（缺省家族出厂码制）' },
        model: { type: 'string', description: 'DiT 模型文件名（发出前换算 models.dit）' },
        lora: { type: 'array', description: 'LoRA 注入 DiT：[{path, strength}] 或 ["path"]' },
        width: { type: 'integer', description: '宽（缺省 1024）' },
        height: { type: 'integer', description: '高（缺省 576）' },
        size: { type: 'string', description: 'WxH 便利位（发出前换算 width/height）' },
        steps: { type: 'integer', description: '步数（缺省 = 家族出厂档）' },
        seed: { type: 'integer', description: '种子（缺省每发滚一颗真种子；钉 >0 原样透传——批量各发同种子会同图）' },
        out_name: { type: 'string', description: '显式产物文件名（缺省 = 引擎默认名 {prefix}_{family}_{几何}_{seed}_{时间戳}；只收纯文件名。批量各发共用此名、按发递增 _2/_3 区分；永不覆盖）' },
        cfg: { type: 'number', description: 'CFG（家族窗口内）' },
        sampler: { type: 'string', description: '采样核（manifest 词表）' },
        scheduler: { type: 'string', description: '调度器（manifest 词表）' },
        shift: { type: 'number', description: 'shift（空 = 家族出厂）' },
        attn: { type: 'string', description: '注意力档（家族 attn_modes 词表）' },
        step_cache: { type: 'string', description: '步间缓存档（off/tea）' },
        refs: { type: 'array', items: { type: 'string' }, description: '参考图路径（多参考口径）' },
        ref_method: { type: 'string', description: '参考注入法（空 = index_timestep_zero）' },
        ref_resolution: { type: 'integer', description: '参考分辨率（空 = 1024）' },
        models: { type: 'object', description: '角色 → 文件名（dit / adapter / vdn_stage 等）' },
        turbo: { type: 'string', description: '加速档 id（清单见 studio_turbo；与生成预设库 preset 位不是一回事）' },
        preset: { type: 'string', description: '生成预设库条目（清单见 studio_gen_presets_list）：命中后共享位展开进每一发；prompts[] 一律显式优先；prompts 缺省/全空时预设的 prompt 兜底成唯一一发' },
      },
      required: ['prompts'],
    },
    run: async (svc, args) => runBatchGen(svc, args, 'image'),
  },
  {
    name: 'studio_gen_preview',
    description: '生成前预检（**不入队、不生成、不读卡、不占显存、不开窗**）：与 submit 共用同一条解析链，拒绝码逐字一致——烧显存前先判「家族 / 能力位 / 码制 / 采样配对 / 素材面 / 帧网格过不过」。'
      + '只校验请求面，回解析账（family / models / grid / tokens / params）。入参展开（preset / turbo / size / model / lora / mode）与对应生成工具逐字一致：**预览即所发**。'
      + 'kind 选 image / video；外部 provider 没有这一面（预览只校验 neolab 引擎请求面）。拿不准参数先 preview 再发，省得烧显存才显式拒。'
      + '视频锚点 / 参考素材面另回 `material` 明账：`required`（该素材面必备的 VAE 角色）与 `coverage`（各件 explicit / family_default / unresolved）——烧显存前就看清锚点作业的 VAE 件齐不齐。',
    inputSchema: {
      type: 'object',
      properties: {
        kind: { type: 'string', description: 'image / video（缺省 image）' },
        prompt: { type: 'string', description: '正向提示词' },
        negative: { type: 'string', description: '负向提示词（需家族 negative_cfg）' },
        family: { type: 'string', description: '家族 id（缺省 auto = 引擎按权重 header 反解）' },
        quant: { type: 'string', description: 'DiT 码制（int8 / fp8 / nvfp4 / bf16；缺省家族出厂码制）' },
        model: { type: 'string', description: 'DiT 模型文件名（发出前换算 models.dit）' },
        lora: { type: 'array', description: 'LoRA 注入：[{path, strength}] 或 ["path"]' },
        width: { type: 'integer', description: '宽' },
        height: { type: 'integer', description: '高' },
        size: { type: 'string', description: 'WxH 便利位（发出前换算 width/height）' },
        steps: { type: 'integer', description: '步数（缺省 = 家族出厂档）' },
        seed: { type: 'integer', description: '种子' },
        cfg: { type: 'number', description: 'CFG（家族窗口内）' },
        sampler: { type: 'string', description: '采样核' },
        scheduler: { type: 'string', description: '调度器（加速角色配对的档，错配显式拒）' },
        shift: { type: 'number', description: 'shift' },
        attn: { type: 'string', description: '注意力档（家族 attn_modes 词表）' },
        step_cache: { type: 'string', description: '步间缓存档 off/tea' },
        refs: { type: 'array', items: { type: 'string' }, description: '参考图路径（图像面）' },
        ref_method: { type: 'string', description: '参考注入法（图像面）' },
        ref_resolution: { type: 'integer', description: '参考分辨率（图像面）' },
        mode: { type: 'string', description: '视频模式 t2va / fl2va / ref2va（校验后发出前摘除）' },
        first_frame: { type: 'string', description: '首帧锚点（视频面）' },
        last_frame: { type: 'string', description: '尾帧锚点（视频面）' },
        ref_images: { type: 'array', items: { type: 'string' }, description: '参考图路径（视频面）' },
        ref_videos: { type: 'array', items: { type: 'string' }, description: '参考视频路径（视频面）' },
        ref_audios: { type: 'array', items: { type: 'string' }, description: '参考音频路径（视频面，须伴随图/视频）' },
        keyframe_noise: { type: 'number', description: '锚点噪声档（视频面）' },
        frames: { type: 'integer', description: '帧数（视频面，17n+5 网格）' },
        fps: { type: 'integer', description: '帧率（视频面）' },
        audio: { type: 'boolean', description: '音轨（视频面）' },
        tae: { type: 'boolean', description: 'TAE 预览（视频面）' },
        upscale: { type: 'number', description: '放大（视频面）' },
        two_pass: { type: 'boolean', description: '两遍精修（视频面）' },
        plato_key: { type: 'string', description: 'Plato Keys donor key（视频面）' },
        continue_from: { type: 'string', description: '续接源（视频面，需 capabilities.continuation）' },
        models: { type: 'object', description: '角色 → 文件名（dit / adapter / vdn_stage 等）' },
        turbo: { type: 'string', description: '加速档 id（预览前照生成同款展开）' },
        preset: { type: 'string', description: '生成预设库条目（预览前照生成同款展开）' },
      },
      required: ['prompt'],
    },
    run: async (svc, args) => {
      const kindRaw = String(args.kind ?? 'image').trim().toLowerCase()
      if (kindRaw !== 'image' && kindRaw !== 'video') {
        throw new AgentToolError('preview_kind_invalid', `kind 只认 image / video：${String(args.kind ?? '')}`)
      }
      const kind = kindRaw as 'image' | 'video'
      const built = await buildPreviewPayload(svc, args, kind)
      // dry_run：只解析 + 校验，不读卡、不占显存、不开窗。
      const outcome = await forwardEngine(svc, 'POST', 'dry-run', {
        query: `?kind=${kind}`, bodyText: JSON.stringify(built.payload),
      })
      const err = engineErrorOf(outcome)
      if (err) throw err
      const body = { ...(outcome.body ?? {}) } as Record<string, unknown>
      if (built.material) body.material = built.material
      return body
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
    name: 'studio_session_load',
    description: '预装载（预热）家族权重进引擎常驻会话：首发生成不必再等冷装载。与 POST /engine/session/load 同构——'
      + '入参即请求体（越表字段引擎显式拒 request_field_unknown），入队即回作业快照（kind="preload"，'
      + '与生成同一条串行队列：显存不打架、可取消、监控页可见）。family 必填（auto = 由 models.dit 权重路径反解，'
      + '与生成请求同一条路）；models / quant / attn 与生成请求同词表，缺省落家族出厂档。'
      + '**永不取件**：缺件显式拒 model_required / model_not_found（取件走 studio_model_fetch，本工具只装载）。'
      + '会话复用对齐：缓存键含 quant / attn——预热的档与生成请求的档一致才命中复用。'
      + '成功快照 metrics 带 loaded_seconds（冷 / 热一目了然）。'
      + '程序内循环同吃生成腿轮询（轮到终态再回喂）；MCP 侧自行用 studio_job_get / studio_job_events 追踪。'
      + '卸载走 studio_session_unload。',
    inputSchema: {
      type: 'object',
      properties: {
        family: { type: 'string', description: '家族 id（必填；auto = 由 models.dit 权重路径反解，与生成请求同一条路）' },
        models: { type: 'object', description: '角色 → 文件名（dit / 条件件等，与生成请求同词表；缺省落家族出厂权重）' },
        quant: { type: 'string', description: 'DiT 码制（int8 / fp8 / nvfp4 / bf16；空 = 家族出厂码制）' },
        attn: { type: 'string', description: '注意力档（家族 attn_modes 词表；空 = 家族首个合法档）' },
      },
      required: ['family'],
    },
    run: async (svc, args) => {
      // 直通即契约：形状与词表由引擎执法（与路由同一条转发路径），不另造第二份形状门。
      const outcome = await forwardEngine(svc, 'POST', 'session/load', { bodyText: JSON.stringify(args) })
      const err = engineErrorOf(outcome)
      const family = String(args.family ?? '').trim()
      const quant = String(args.quant ?? '').trim()
      const dit = args.models !== null && typeof args.models === 'object' && !Array.isArray(args.models)
        ? String((args.models as Record<string, unknown>).dit ?? '') : ''
      if (err !== null) {
        logLine('warn', 'preload',
          `preload rejected: family=${family || 'n/a'} quant=${quant || 'n/a'} dit=${dit || 'n/a'} code=${err.code}`)
        throw err
      }
      const body = (outcome.body ?? {}) as Record<string, unknown>
      logLine('info', 'preload',
        `preload submitted: family=${family || 'n/a'} quant=${quant || 'n/a'} dit=${dit || 'n/a'} job=${String(body.id ?? 'n/a')} status=${String(body.status ?? '')}`)
      recordJobSnapshot(body)
      return body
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
]