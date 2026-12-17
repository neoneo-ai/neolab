/**
 * 程序内 agent 循环（计划 §2.1 / §2.2）：自主任务状态机 + 统一 JSON 动作协议。
 *
 * 每一步 = 一发 LLM 决策 + 至多一次动作执行：
 * 1. 组装 messages：系统位（循环模板 + 工具清单快照 + 技能目录快照；运行绑定技能再挂技能段）
 *    + 会话既有对话（带上限截断）+ 本次目标；
 * 2. 调 `llm.chat()`（非流式）；
 * 3. 解析动作 JSON（剥围栏、取第一个完整 `{…}`）。解析失败 → 纠错消息重试，同一 step 内
 *    最多 `PARSE_RETRIES` 次；再失败显式 `agent_action_parse_failed`，不静默换形；
 * 4. 动作 = tool：查注册表执行。未知工具名显式 `agent_tool_unknown`（回喂对话，不炸运行）；
 *    生成类工具回 job id 后循环内部轮询到终态，产物引用回喂对话；
 * 5. 动作 = finish：运行落 `succeeded`，摘要进记录；
 * 6. 步数触顶：显式 `agent_budget_exceeded`，不静默截断。
 *
 * 单运行闸（全局）：模块级活跃运行引用，跨全部会话只允许一个活跃运行；
 * 第二个发起显式 409 `agent_run_busy`。取消 = 每运行一枚状态位 + 步间生效；
 * 在飞引擎作业经 `studio_job_cancel` 同一条腿取消。
 *
 * LLM 显存：生成腿走 engine_forward → llm_window 既有账，循环不新增窗口逻辑。
 *
 * 测试缝（计划 §三 第 3 步）：LLM 调用 / 工具执行 / 生成轮询 / 视觉探测全部以注入函数
 * 形式给出（`__setLoopDeps`），缺省实现即生产链路（llm.chat / agent_tools / engine_forward）。
 */
import fs from 'node:fs'
import path from 'node:path'
import * as llm from '../llm.ts'
import { AGENT_TOOLS, AgentToolError, auditToolCall, setActiveRun } from './tools.ts'
import * as llmWindow from '../llm_window.ts'
import {
  fetchJobSnapshot, pollJobEvents,
} from '../engine_forward.ts'
import { mediaArtifacts, recordSnapshot } from '../task_center.ts'
import * as fsutil from '../fsutil.ts'
import * as paths from '../paths.ts'
import * as skills from '../skills.ts'
import * as agentMentions from './mentions.ts'
import * as sessions from './sessions.ts'
import * as agentRuns from './runs.ts'
import type { Message } from '../llm.ts'
import type { StudioService } from '../../kernel/studio.ts'

// ---------------- 预算与重试（计划 §五：步数上限默认 40，入参 5...200 夹取） ----------------

/** 步数上限缺省 0 = 不限（用户口径 2026-12-16：暂时不限制；显式入参仍夹 5..200 执法）。 */
export const MAX_STEPS_DEFAULT = 0
export const MAX_STEPS_MIN = 5
export const MAX_STEPS_MAX = 200
export const PARSE_RETRIES = 2
export const SUMMARY_CHARS = 2000
/** 技能目录进系统位的字符预算：超限从尾部截，明账注明（不静默）。 */
export const SKILL_CATALOG_MAX = 6000

/** 生成类工具：detach 回 job id，循环内部轮询到终态。 */
const GEN_TOOLS = new Set(['studio_gen_image', 'studio_gen_video'])
const JOB_TERMINAL = new Set(['succeeded', 'failed', 'cancelled'])

/** 循环侧显式失败：code 原样上屏，status 由路由照抄。 */
export class AgentLoopError extends Error {
  readonly code: string
  readonly status: number
  constructor(code: string, message: string, status = 400) {
    super(message)
    this.code = code
    this.status = status
    this.name = 'AgentLoopError'
  }
}

// ---------------- 注入缝（测试直打；缺省 = 生产链路） ----------------

export interface LoopDeps {
  /**
   * 一发 LLM 决策（流式）：逐段经 `onChunk(chunk, kind)` 交回（kind = content / thinking），
   * 收尾交回累积的正文文本（thinking 不进正文 —— 正文才是能解析动作的那一段）。
   * `cfg` 是运行级的覆盖档（模型 / 推理强度）：缺省跟当前配置走。
   */
  chat(messages: Message[], onChunk: (chunk: string, kind: string) => void, cfg?: llm.LlmConfig): Promise<string>
  /** 查注册表执行一枚工具（审计同 MCP 口径）；失败抛 AgentToolError。 */
  runTool(svc: StudioService, name: string, args: Record<string, unknown>): Promise<Record<string, unknown>>
  /** 生成作业轮询到终态：交回终态快照（取消时交回最后快照）。 */
  pollGen(svc: StudioService, jobId: string, isCancelled: () => boolean): Promise<Record<string, unknown>>
  /** 当前 LLM 档有没有视觉：端点声明口径；未知 / 探不动给 null（不猜模型名）。 */
  probeVision(cfg: llm.LlmConfig): Promise<boolean | null>
  /** 产物 → data URL（长边 768 JPEG，llm.imageDataUrl 同口径）。 */
  imageDataUrl(target: string): Promise<string>
  /** 取消在飞作业：studio_job_cancel 同一条腿。 */
  cancelJob(svc: StudioService, jobId: string): Promise<void>
}

function defaultDeps(): LoopDeps {
  return {
    async chat(messages, onChunk, cfg) {
      const useCfg = cfg ?? llm.loadConfig()
      let text = ''
      for await (const row of llm.streamChat(useCfg, messages)) {
        if (row.kind === 'meta') continue
        const chunk = String(row.text ?? '')
        // 正文累积进决策文本；thinking 只上屏不进解析（与源端口径：正文才是动作那一段）。
        if (row.kind === 'content') text += chunk
        if (chunk) onChunk(chunk, String(row.kind ?? 'content'))
      }
      return text
    },
    async runTool(svc, name, args) {
      const tool = AGENT_TOOLS.find((candidate) => candidate.name === name)
      if (!tool) throw new AgentToolError('agent_tool_unknown', `没有这个工具：${name}`)
      const started = Date.now()
      try {
        const payload = await tool.run(svc, args)
        auditToolCall(tool.name, true, 'ok', Date.now() - started, args, tool.auditDetail?.(payload, args))
        return payload
      } catch (exc) {
        if (exc instanceof AgentToolError) {
          auditToolCall(tool.name, false, exc.code, Date.now() - started, args)
        }
        throw exc
      }
    },
    async pollGen(svc, jobId, isCancelled) {
      const first = await fetchJobSnapshot(svc, jobId)
      if (first.kind === 'http_error') {
        const body = first.body as { error?: { code?: unknown; message?: unknown } } | null
        throw new AgentToolError(
          String(body?.error?.code ?? 'internal'),
          String(body?.error?.message ?? `引擎返回 HTTP ${first.status}`),
        )
      }
      if (first.kind === 'transport_error') {
        throw new AgentToolError('engine_unavailable', `引擎转发失败：${first.message}`)
      }
      let last: Record<string, unknown> = first.snap
      let final: Record<string, unknown> | null = null
      await pollJobEvents(svc, jobId, first.snap, (event, payload) => {
        if (event === 'progress') {
          last = payload as Record<string, unknown>
          return true
        }
        final = payload as Record<string, unknown>
        return true
      }, () => !isCancelled())
      return final ?? last
    },
    async probeVision(cfg) {
      try {
        const out = await llm.listModels(cfg)
        const models = Array.isArray(out.models) ? out.models as Array<Record<string, unknown>> : []
        const target = String(cfg.model ?? '')
        const hit = models.find((row) => String(row.id ?? '') === target)
        if (!hit) return null
        return typeof hit.vision === 'boolean' ? Boolean(hit.vision) : null
      } catch {
        return null
      }
    },
    async imageDataUrl(target) {
      return llm.imageDataUrl(target)
    },
    async cancelJob(svc, jobId) {
      await runToolDefault(svc, 'studio_job_cancel', { job_id: jobId })
    },
  }
}

/** 缺省工具执行（cancelJob 也走它 —— 取消在飞作业与工具同一条腿）。 */
function runToolDefault(svc: StudioService, name: string, args: Record<string, unknown>): Promise<Record<string, unknown>> {
  return defaultDeps().runTool(svc, name, args)
}

let overrideDeps: Partial<LoopDeps> | null = null

/** 测试缝：整组替换注入函数；传 null 回生产链路。 */
export function __setLoopDeps(deps: Partial<LoopDeps> | null): void {
  overrideDeps = deps
}

function depsOf(): LoopDeps {
  return { ...defaultDeps(), ...(overrideDeps ?? {}) }
}

// ---------------- 动作协议（计划 §2.2）：统一 JSON，不用 response_format ----------------

type ParsedAction =
  | { kind: 'tool'; tool: string; args: Record<string, unknown> }
  | { kind: 'finish'; summary: string }

/** 剥 markdown 围栏、取第一个完整 `{…}`；解析不出给 null（调用方走纠错重试）。 */
export function parseAction(text: string): ParsedAction | null {
  const cleaned = String(text ?? '').replace(/```[a-zA-Z0-9_-]*\r?\n?/g, '\n')
  let start = -1
  let depth = 0
  let candidate = ''
  for (let i = 0; i < cleaned.length; i += 1) {
    const ch = cleaned[i]
    if (ch === '{') {
      if (depth === 0) start = i
      depth += 1
    } else if (ch === '}') {
      depth -= 1
      if (depth === 0 && start >= 0) {
        candidate = cleaned.slice(start, i + 1)
        break
      }
      if (depth < 0) { start = -1; depth = 0 }
    }
  }
  if (!candidate) return null
  let parsed: unknown
  try {
    parsed = JSON.parse(candidate)
  } catch {
    return null
  }
  if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) return null
  const row = parsed as Record<string, unknown>
  const action = String(row.action ?? '')
  if (action === 'tool') {
    const tool = String(row.tool ?? '').trim()
    if (!tool) return null
    const args = row.args !== null && typeof row.args === 'object' && !Array.isArray(row.args)
      ? row.args as Record<string, unknown> : {}
    return { kind: 'tool', tool, args }
  }
  if (action === 'finish') {
    return { kind: 'finish', summary: String(row.summary ?? '') }
  }
  return null
}

const PARSE_CORRECTION = '上一条回复没有给出可解析的动作 JSON。只输出一个 JSON 对象，'
  + '形如 {"action":"tool","tool":"<工具名>","args":{…}} 或 {"action":"finish","summary":"…"}。'
  + '不要输出任何其他文字、不要用围栏。'

/** 运行级绑定技能（用户在发起时选定）：正文进系统位，defaults 供生成腿取用。 */
export interface PinnedSkill {
  id: string
  title: string
  body: string
  defaults: Record<string, unknown>
}

/**
 * 技能目录快照（Kilo 式渐进披露）：紧凑条目（id / 标题 / 分类 / 标签）进系统位，
 * 正文经 `studio_skills_load` 按需取 —— 目录常驻、正文懒加载。
 * 超 `SKILL_CATALOG_MAX` 预算从尾部截，明账注明（不静默）。
 */
function skillSnapshot(): string {
  const rows = skills.scanSkills()
  if (rows.length === 0) return '（技能池为空）'
  const lines: string[] = []
  let used = 0
  for (const row of rows) {
    const tags = row.tags.length ? `; 标签: ${row.tags.join('/')}` : ''
    const desc = row.desc ? ` ${fsutil.text(row.desc, 60)}` : ''
    const line = `- ${row.id}: ${row.title} [${row.category}${tags}]${desc}`
    if (used + line.length + 1 > SKILL_CATALOG_MAX) break
    lines.push(line)
    used += line.length + 1
  }
  if (lines.length < rows.length) {
    lines.push(`（目录超 ${SKILL_CATALOG_MAX} 字符预算，已截断 ${rows.length - lines.length} 条；要全量用 studio_skills_list）`)
  }
  return lines.join('\n')
}

/** 系统位：循环契约 + 运行启动时从注册表快照的工具清单（提示词与工具面不漂移）
 *  + 技能目录快照；绑定了技能再挂技能段（正文 + 默认参数）。 */
export function buildSystemPrompt(
  toolList: string,
  pinned: PinnedSkill | null = null,
  mentions: agentMentions.MentionRow[] = [],
): string {
  const parts = [
    '你是 Neo Studio 内嵌的自主 agent。用户给了一个目标，你自己规划、调工具、看结果、迭代，直到完成或触顶。',
    '',
    '每一步只输出一个 JSON 对象，二选一：',
    '  {"action":"tool","tool":"<注册表工具名>","args":{…}}   执行一枚工具',
    '  {"action":"finish","summary":"…"}                      目标已完成，收尾',
    '',
    '规则：',
    '1. 只输出这一个 JSON 对象，不要前后缀文字，不要用 markdown 围栏。',
    '2. 工具结果会以「tool result [名字]: {…}」回喂给你；失败的结果带 code 与 error 原文。',
    '3. 生成类工具（studio_gen_image / studio_gen_video）是 detach 语义：回 job id 后你会收到轮询到',
    '   终态的结果（含产物与状态）；成功出图且模型有视觉能力时，产物图会附在对话里供你评估。',
    '4. 不认识的工具有显式 agent_tool_unknown 回喂，换一枚再试，不要卡死。',
    '5. 目标达成就 finish，摘要写清做了什么、产物在哪；不要无谓空转。',
    '6. 撞 host_ram_insufficient：先 studio_session_unload 腾常驻权重再试一次；',
    '   仍失败就 finish 带读数（宿主空闲 MiB / 需要 MiB），不空转重试。',
    '7. 目标涉及风格 / 美学 / 提示词写法时：从技能目录挑匹配的一条，用 studio_skills_load 取正文，',
    '   组提示词照正文的构图 / 词表 / 校验 / 输出格式做；技能 defaults（family / width / height /',
    '   steps / cfg 等）并入生成工具入参，目标里显式给的参数优先于 defaults。',
  ]
  if (pinned !== null) {
    parts.push(
      `8. 本轮绑定技能「${pinned.title}」（${pinned.id}）：组提示词与生成参数照此技能做；`,
      '   目标里显式给的参数优先于技能约定。',
    )
  }
  if (mentions.length > 0) {
    const no = pinned !== null ? '9' : '8'
    parts.push(
      `${no}. 目标里有 @ 提及的本机素材（账目见下，类型 · 路径看得见）：生视频腿把提及图的路径`,
      '   进 studio_gen_video 素材位（参考 / 首尾帧锚点照目标意图）；',
      '   生图腿把提及素材内容写进提示词；文本正文用 studio_media_text(id) 读。',
    )
  }
  parts.push(
    '',
    '可用工具（运行启动时从注册表快照）：',
    toolList,
    '',
    '可用技能（运行启动时快照；正文用 studio_skills_load 按需取）：',
    skillSnapshot(),
  )
  if (mentions.length > 0) {
    parts.push('', '附带素材（目标里 @ 提及、已解析成真文件）：')
    parts.push(...agentMentions.mentionLedgerLines(mentions))
  }
  if (pinned !== null) {
    parts.push(
      '',
      `绑定技能：${pinned.title}（${pinned.id}）`,
      `默认参数：${JSON.stringify(pinned.defaults)}`,
      '',
      pinned.body,
    )
  }
  return parts.join('\n')
}

/** 工具清单快照：name + description + inputSchema（同源纪律：注册表是唯一真源）。 */
function toolSnapshot(): string {
  return AGENT_TOOLS.map((tool) => {
    return `- ${tool.name}: ${tool.description}\n  args: ${JSON.stringify(tool.inputSchema)}`
  }).join('\n')
}

// ---------------- 单运行闸（全局） ----------------

interface ActiveRun {
  runId: string
  cancelled: boolean
  /** 在飞引擎作业 id（取消时经同一条腿取消）。 */
  inFlightJob: string
}

let active: ActiveRun | null = null

export function activeRunBusy(): boolean {
  return active !== null
}

export function activeRunId(): string | null {
  return active?.runId ?? null
}

export interface StartRunOptions {
  goal: string
  session_id?: string
  max_steps?: unknown
  /** Bound skill id (user-selected; empty / omitted = not bound). */
  skill?: unknown
  /** Per-run model override (empty / omitted = follow config). */
  model?: unknown
  /** Per-run reasoning strength (omitted = follow config; empty string = don't send this field). */
  reasoning_effort?: unknown
  /** @-mentioned asset ids (media coordinates): resolved one by one into real files and put into the system ledger. */
  mentions?: unknown
}

export interface StartRunResult {
  session_id: string
  run_id: string
}

/** 发起一发运行：校验全显式（goal / 会话 / LLM 就绪 / 单运行闸），登记后异步执行。 */
export function startAgentRun(svc: StudioService, opts: StartRunOptions): StartRunResult {
  const goal = String(opts.goal ?? '').trim()
  if (!goal) {
    throw new AgentLoopError('agent_goal_missing', 'goal 不能为空：给一个自然语言目标')
  }
  let session: sessions.SessionRecord
  if (String(opts.session_id ?? '').trim()) {
    const found = sessions.getSession(String(opts.session_id).trim())
    if (found === null) {
      throw new AgentLoopError('agent_session_not_found', `会话不存在：${String(opts.session_id).trim()}`, 404)
    }
    session = found
  } else {
    session = sessions.newSession()
  }
  // 绑定技能：点名不存在显式拒（码与 /studio/skills/load 同源），不静默丢。
  const skillId = String(opts.skill ?? '').trim()
  let pinned: PinnedSkill | null = null
  if (skillId) {
    try {
      const row = skills.loadSkill(skillId)
      pinned = {
        id: String(row.id ?? ''),
        title: String(row.title ?? ''),
        body: String(row.body ?? '').trim().slice(0, skills.BODY_MAX),
        defaults: (row.defaults !== null && typeof row.defaults === 'object' && !Array.isArray(row.defaults)
          ? row.defaults : {}) as Record<string, unknown>,
      }
    } catch (exc) {
      if (exc instanceof skills.SkillError) {
        throw new AgentLoopError(exc.code, exc.message, exc.status)
      }
      throw exc
    }
  }
  const cfg = llm.loadConfig()
  if (!llm.isReady(cfg)) {
    throw new llm.LlmError('llm_key_missing',
      'LLM not ready: fill in the endpoint address and key in Settings → Models (LLM) before starting an agent run', 409)
  }
  // Per-run model and reasoning strength override (kilo-style composer selection): empty = follow config;
  // unknown strength is an explicit reject (same source as the config-write side).
  const model = String(opts.model ?? '').trim()
  const reasoningRaw = opts.reasoning_effort
  const reasoning = reasoningRaw === undefined ? cfg.reasoning_effort : String(reasoningRaw ?? '')
  if (reasoning && !(llm.REASONING_EFFORTS as readonly string[]).includes(reasoning)) {
    throw new AgentLoopError('llm_config_reasoning_invalid',
      `Reasoning strength only accepts ${llm.REASONING_EFFORTS.slice(1).join(' / ')} (empty = don't send)`)
  }
  const runCfg: llm.LlmConfig = { ...cfg, model: model || cfg.model, reasoning_effort: reasoning }
  // @ 提及素材：独立模块逐枚解析（id → 真文件；认不出 / 不存在显式拒，与素材路由同码）。
  const resolvedMentions = agentMentions.resolveMentions(opts.mentions)
  if (resolvedMentions.failure !== null) {
    throw new AgentLoopError(resolvedMentions.failure.code, resolvedMentions.failure.message, resolvedMentions.failure.status)
  }
  const mentionIds = resolvedMentions.rows.map((row) => row.id)
  const mentionRows: agentMentions.MentionRow[] = resolvedMentions.rows
  if (active !== null) {
    throw new AgentLoopError('agent_run_busy',
      `已有一发 agent 运行在飞（${active.runId}）：全局单活跃运行，等它收掉再发`, 409)
  }
  const maxSteps = clampMaxSteps(opts.max_steps)
  const run: agentRuns.RunRecord = {
    run_id: agentRuns.newRunId(),
    session_id: session.id,
    goal: fsutil.text(goal, 4000),
    skill: skillId,
    mentions: mentionIds.slice(),
    status: 'running',
    steps: 0,
    max_steps: maxSteps,
    context_truncated: false,
    artifacts: [],
    jobs: [],
    summary: '',
    code: '',
    message: '',
    config: {
      provider: runCfg.provider,
      base_url: runCfg.base_url,
      model: runCfg.model,
      reasoning_effort: runCfg.reasoning_effort,
    },
    created: new Date().toISOString(),
    updated: new Date().toISOString(),
    started: new Date().toISOString(),
    finished: null,
  }
  agentRuns.saveRun(run)
  sessions.touchSession(session.id, run.goal, true)
  sessions.appendLog(session.id, run.run_id, 'user', 'goal', run.goal)
  setActiveRun(run.run_id)
  active = { runId: run.run_id, cancelled: false, inFlightJob: '' }
  const current = active
  void executeRun(svc, run, depsOf(), current, pinned, runCfg, mentionRows).finally(() => {
    if (active === current) {
      active = null
      setActiveRun('')
    }
  })
  return { session_id: session.id, run_id: run.run_id }
}

/** 取消：步间生效停循环；在飞引擎作业经 studio_job_cancel 同一条腿取消。 */
export function cancelAgentRun(svc: StudioService, runId: string): agentRuns.RunRecord | null {
  const record = agentRuns.getRun(runId)
  if (record === null) {
    throw new AgentLoopError('agent_run_not_found', `运行不存在：${runId}`, 404)
  }
  if (active !== null && active.runId === runId) {
    active.cancelled = true
    if (active.inFlightJob) {
      const jobId = active.inFlightJob
      void depsOf().cancelJob(svc, jobId).catch((exc: unknown) => {
        console.warn(`[agent] 取消在飞作业失败：${String(exc)}`)
      })
    }
  }
  return agentRuns.getRun(runId)
}

function clampMaxSteps(raw: unknown): number {
  const parsed = fsutil.strictInt(raw)
  if (parsed === null) return MAX_STEPS_DEFAULT
  return Math.max(MAX_STEPS_MIN, Math.min(MAX_STEPS_MAX, parsed))
}



// ---------------- 状态机本体 ----------------

function nowIso(): string {
  return new Date().toISOString()
}

function epochOf(iso: string | null): number {
  if (!iso) return 0
  const stamp = Date.parse(iso)
  return Number.isFinite(stamp) ? stamp / 1000 : 0
}

/** 产物名 → 本机文件（绝对路径直收；只给名字落产物根找）。 */
function resolveArtifactFile(name: unknown): string | null {
  const text = String(name ?? '')
  if (!text) return null
  const candidate = path.isAbsolute(text)
    ? text
    : path.join(paths.outRoot(), text.replace(/\\/g, '/').split('/').pop() || text)
  try {
    return fs.statSync(candidate).isFile() ? candidate : null
  } catch {
    return null
  }
}

/** 生成腿终态快照 → 回喂对话的紧凑形状（产物引用 + 状态 + 错误原文）。 */
function compactGenResult(jobId: string, final: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = { job_id: jobId, status: String(final.status ?? '') }
  const artifacts = Array.isArray(final.artifacts) ? final.artifacts as unknown[] : []
  if (artifacts.length) out.artifacts = artifacts
  if (final.code) out.code = String(final.code)
  if (final.error) out.error = String(final.error)
  return out
}

async function executeRun(
  svc: StudioService,
  run: agentRuns.RunRecord,
  deps: LoopDeps,
  current: ActiveRun,
  pinned: PinnedSkill | null,
  cfg: llm.LlmConfig,
  mentions: agentMentions.MentionRow[],
): Promise<void> {
  const isCancelled = (): boolean => current.cancelled
  let status: agentRuns.RunStatus = 'running'
  let code = ''
  let message = ''
  try {
    // 上下文携带：会话既有对话按上限截断带进（明账，不静默）。
    const window = sessions.takeContext(run.session_id)
    if (window.truncated) {
      run.context_truncated = true
      agentRuns.saveRun(run)
      agentRuns.appendStep(run.run_id, {
        ts: nowIso(), step: 0, kind: 'note',
        text: `上下文携带自会话历史，超上限已从最旧消息截断（${sessions.CONTEXT_MESSAGES_MAX} 条 / `
          + `${sessions.CONTEXT_CHARS_MAX} 字符）`,
      })
    }
    const dialog: Message[] = [{ role: 'system', content: buildSystemPrompt(toolSnapshot(), pinned, mentions) }]
    for (const item of window.messages) dialog.push({ role: item.role, content: item.content })
    dialog.push({ role: 'user', content: run.goal })

    let visionProbed = false
    let visionKnown: boolean | null = null

    while (!isCancelled()) {
      if (run.max_steps > 0 && run.steps >= run.max_steps) {
        status = 'budget_exceeded'
        code = 'agent_budget_exceeded'
        message = `步数触顶（${run.max_steps}）：显式停，不静默截断`
        break
      }
      run.steps += 1
      const step = run.steps

      // 一发决策（流式：逐段 live 帧上屏，收尾整段落账）+ 解析容错重试
      // （同一 step 内最多 PARSE_RETRIES 次纠错）。
      let action: ParsedAction | null = null
      for (let attempt = 0; attempt <= PARSE_RETRIES; attempt += 1) {
        const text = await deps.chat(dialog, (chunk, kind) => {
          agentRuns.emitFrame(run.run_id, {
            ts: nowIso(), step, kind: 'llm_live', text: chunk,
            data: kind === 'thinking' ? { thinking: true } : undefined,
          })
        }, cfg)
        agentRuns.appendStep(run.run_id, { ts: nowIso(), step, kind: 'llm', text })
        sessions.appendLog(run.session_id, run.run_id, 'assistant', 'action', text)
        action = parseAction(text)
        if (action) break
        if (isCancelled()) break
        dialog.push({ role: 'user', content: PARSE_CORRECTION })
        agentRuns.appendStep(run.run_id, {
          ts: nowIso(), step, kind: 'note',
          text: `动作解析失败，纠错重试 ${attempt + 1}/${PARSE_RETRIES}`,
        })
      }
      if (isCancelled()) { status = 'cancelled'; code = 'agent_cancelled'; message = '运行已取消（步间生效）'; break }
      if (action === null) {
        status = 'failed'
        code = 'agent_action_parse_failed'
        message = `动作 JSON 解析失败（同 step 纠错重试 ×${PARSE_RETRIES} 用尽）`
        break
      }

      if (action.kind === 'finish') {
        status = 'succeeded'
        run.summary = fsutil.text(action.summary, SUMMARY_CHARS)
        break
      }

      // 动作 = tool：查注册表执行；未知工具显式回喂，不炸运行。
      const name = action.tool
      agentRuns.appendStep(run.run_id, {
        ts: nowIso(), step, kind: 'tool_call',
        text: `${name} ${JSON.stringify(action.args)}`,
        data: { tool: name, args: action.args },
      })
      let result: Record<string, unknown>
      const tool = AGENT_TOOLS.find((candidate) => candidate.name === name)
      if (tool === undefined) {
        result = { code: 'agent_tool_unknown', error: `没有这个工具：${name}` }
      } else {
        try {
          result = await deps.runTool(svc, name, action.args)
        } catch (exc) {
          const err = exc instanceof AgentToolError ? exc
            : exc instanceof llm.LlmError ? exc : null
          result = { code: err?.code ?? 'internal', error: String(err?.message ?? exc) }
        }
        // 生成腿：detach 回 job id → 循环内部轮询到终态，产物引用回喂。
        if (GEN_TOOLS.has(name) && typeof result.id === 'string' && result.id
          && !JOB_TERMINAL.has(String(result.status ?? ''))) {
          const jobId = String(result.id)
          if (!run.jobs.includes(jobId)) run.jobs.push(jobId)
          current.inFlightJob = jobId
          let finalStatus = ''
          try {
            const final = await deps.pollGen(svc, jobId, isCancelled)
            finalStatus = String(final.status ?? '')
            result = compactGenResult(jobId, final)
          } catch (exc) {
            const err = exc instanceof AgentToolError ? exc : null
            result = { job_id: jobId, code: err?.code ?? 'internal', error: String(err?.message ?? exc) }
          } finally {
            current.inFlightJob = ''
            // LLM 窗口收账：生成腿终态进账（谁先看到终态谁触发恢复，机器级一本账）。
            void llmWindow.sharedManager
              .noteSnapshots({ id: jobId, status: finalStatus || (isCancelled() ? 'cancelled' : 'failed') })
              .catch(() => undefined)
          }
          if (isCancelled() && !JOB_TERMINAL.has(String(result.status ?? ''))) {
            result = { ...result, status: 'cancelled' }
          }
          // 产物引用进运行记录；出图成功时按端点声明口径做视觉评估（明账，不假装看过）。
          const leaves = mediaArtifacts(result.artifacts)
          for (const leaf of leaves) {
            if (!run.artifacts.includes(leaf)) run.artifacts.push(leaf)
          }
          if (String(result.status ?? '') === 'succeeded' && leaves.length) {
            if (!visionProbed) {
              visionProbed = true
              visionKnown = await deps.probeVision(llm.loadConfig())
            }
            if (visionKnown === true) {
              const file = resolveArtifactFile(leaves[0])
              if (file !== null) {
                try {
                  const url = await deps.imageDataUrl(file)
                  dialog.push({
                    role: 'user',
                    content: [
                      { type: 'text', text: `生成产物已到终态（成功），附图供你评估：${leaves[0]}` },
                      { type: 'image_url', image_url: { url } },
                    ],
                  })
                  agentRuns.appendStep(run.run_id, {
                    ts: nowIso(), step, kind: 'note', text: `视觉评估：产物 ${leaves[0]} 已挂进对话`,
                  })
                } catch (exc) {
                  agentRuns.appendStep(run.run_id, {
                    ts: nowIso(), step, kind: 'note',
                    text: `视觉评估未成（产物图读不动）：${String(exc)}`,
                  })
                }
              }
            } else {
              agentRuns.appendStep(run.run_id, {
                ts: nowIso(), step, kind: 'note',
                text: '本轮无视觉评估（端点未声明视觉能力，不假装看过）',
              })
            }
          }
        }
      }

      const feedText = `tool result [${name}]: ${JSON.stringify(result)}`
      dialog.push({ role: 'user', content: feedText })
      sessions.appendLog(run.session_id, run.run_id, 'user', 'tool_result', feedText)
      agentRuns.appendStep(run.run_id, {
        ts: nowIso(), step, kind: 'tool_result', text: feedText, data: { tool: name },
      })
      agentRuns.saveRun(run)
    }

    if (isCancelled() && status === 'running') {
      status = 'cancelled'
      code = 'agent_cancelled'
      message = '运行已取消（步间生效）'
    }
  } catch (exc) {
    status = 'failed'
    code = String((exc as { code?: unknown }).code ?? 'internal')
    message = String((exc as Error)?.message ?? exc)
  }

  // finalize：终态落记录 + 推 SSE + 任务中心一条（provider = neolab-agent 明账）。
  run.status = status
  run.code = code
  run.message = message
  run.updated = nowIso()
  run.finished = nowIso()
  agentRuns.saveRun(run)
  agentRuns.emitFinal(run.run_id, run)
  try {
    recordSnapshot({
      id: `agent-${run.run_id}`,
      kind: 'agent',
      provider: 'neolab-agent',
      status: status === 'succeeded' ? 'succeeded' : status === 'cancelled' ? 'cancelled' : 'failed',
      stage: status,
      // 任务行的 label 由 task_center 从 request.prompt 生成（taskLabel 同口径）。
      request: { prompt: run.goal, goal: run.goal, session_id: run.session_id, max_steps: run.max_steps, jobs: run.jobs },
      artifacts: run.artifacts,
      created: epochOf(run.created),
      finished: epochOf(run.finished),
      code: run.code,
      error: run.message,
    })
  } catch {
    /* 任务中心写库失败只 warn（recordSnapshot 内部已兜） */
  }
}