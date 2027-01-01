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
 *
 * 可靠性三件（2026-12-17 借鉴 Kilo Code）：
 * - 瞬态重试两缝：循环侧 `chatWithRetry`（解析纠错循环嵌其内）+ `llm.request()` 腿；
 * - 工具结果截顶 `TOOL_RESULT_MAX`：dialog / log / step 共用同一份截顶文本；
 * - 上下文压缩：丢条经 `summarize` 压成摘要写回 `context_summary` marker（单调不重算），
 *   摘要失败显式回落从头截断路径（不静默降级）。
 */
import fs from 'node:fs'
import path from 'node:path'
import * as llm from '../llm.ts'
import { AgentToolError, argsDigest, auditToolCall, listAgentTools, setActiveRun } from './tools.ts'
import { TOOL_FAMILIES, type ToolFamily } from './toolkit.ts'
import * as llmWindow from '../llm_window.ts'
import {
  fetchJobSnapshot, pollJobEvents,
} from '../engine_forward.ts'
import { mediaArtifacts, recordSnapshot } from '../task_center.ts'
import * as fsutil from '../fsutil.ts'
import * as paths from '../paths.ts'
import * as skills from '../skills.ts'
import * as modelFamilies from '../model_families.ts'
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
/** 工具结果回喂截顶（可靠性借鉴 2026-12-17）：dialog / log / step 共用同一份截顶文本。 */
export const TOOL_RESULT_MAX = 4000
/** 上下文溢出的压缩重试上限：端点回上下文 / token 上限错误时压缩对话重试，超过显式失败。 */
export const CONTEXT_OVERFLOW_RETRIES = 2
/** 上下文主动压缩的预留 token（Kilo `DEFAULT_BUFFER` 同口径）：与上限比较时预留 max(output, 此值)。 */
export const CONTEXT_BUFFER_TOKENS = 20000
/** 计划模式步骤上限（plan 动作 steps 数组长度）。 */
export const PLAN_STEPS_MAX = 12
/** doom loop 检测阈值：连续 N 次相同 (tool, argsDigest) = 疑似死循环，回喂提示不炸运行。 */
export const DOOM_LOOP_THRESHOLD = 3
/** 运行中插话队列上限（P4）：每运行一枚，满了显式拒（不静默丢）。 */
export const STEER_QUEUE_MAX = 5

/** 生成 / 预热类工具：detach 回 job id（批量回 job_ids[]），循环内部轮询到终态。 */
const GEN_TOOLS = new Set([
  'studio_gen_image', 'studio_gen_video', 'studio_gen_image_batch', 'studio_gen_video_batch',
  'studio_session_load',
])
const JOB_TERMINAL = new Set(['succeeded', 'failed', 'cancelled'])

/** 规划相禁止工具：生成 + 写工具（计划模式规划相只放行只读工具）。 */
const PLAN_PHASE_FORBIDDEN = new Set([
  'studio_gen_image', 'studio_gen_video', 'studio_gen_image_batch', 'studio_gen_video_batch',
  'studio_session_load',
  'studio_prompts_save', 'studio_prompts_delete',
  'studio_recipes_save', 'studio_recipes_delete',
  'studio_canvas_save', 'studio_canvas_delete',
  'studio_gen_presets_save', 'studio_gen_presets_delete',
  'studio_media_take', 'studio_media_delete', 'studio_media_upload',
  'studio_shell', 'studio_shell_bg',
])

/** 外部 provider 作业轮询到终态：GET /studio/providers/jobs/{id} 同一条路由；
 *  终态词表 completed / failed / cancelled（completed 映回 succeeded 再交回，循环只认引擎词表）。 */
async function pollExternalGen(
  svc: StudioService, jobId: string, isCancelled: () => boolean,
  onProgress?: (snap: Record<string, unknown>) => void,
): Promise<Record<string, unknown>> {
  let last: Record<string, unknown> = {}
  for (;;) {
    if (isCancelled()) return last
    const res = await svc.http.app.inject({ method: 'GET', url: `/studio/providers/jobs/${encodeURIComponent(jobId)}` })
    const body = res.body ? (JSON.parse(res.body) as Record<string, unknown>) : {}
    if (res.statusCode >= 400) {
      const err = body.error as { code?: unknown; message?: unknown } | undefined
      throw new AgentToolError(
        String(err?.code ?? 'provider_error'),
        String(err?.message ?? `provider 路由返回 HTTP ${res.statusCode}`),
      )
    }
    last = body
    onProgress?.(body)
    const status = String(body.status ?? '')
    if (status === 'completed') return { ...body, status: 'succeeded' }
    if (status === 'failed' || status === 'cancelled') return { ...body, status }
    await new Promise((resolve) => setTimeout(resolve, 2000))
  }
}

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
   * `signal` 是取消腿：取消即断在飞流式请求（不再烧完整发推理）。
   */
  chat(messages: Message[], onChunk: (chunk: string, kind: string) => void, cfg?: llm.LlmConfig, signal?: AbortSignal): Promise<string>
  /** 查注册表执行一枚工具（审计同 MCP 口径）；失败抛 AgentToolError。 */
  runTool(svc: StudioService, name: string, args: Record<string, unknown>): Promise<Record<string, unknown>>
  /** 生成作业轮询到终态：交回终态快照（取消时交回最后快照）。
   *  `onProgress` 逐发进度快照交回（视图侧铺在飞明账；缺省实现也调它）。 */
  pollGen(svc: StudioService, jobId: string, isCancelled: () => boolean, onProgress?: (snap: Record<string, unknown>) => void): Promise<Record<string, unknown>>
  /** 当前 LLM 档有没有视觉：端点声明口径；未知 / 探不动给 null（不猜模型名）。 */
  probeVision(cfg: llm.LlmConfig): Promise<boolean | null>
  /** 产物 → data URL（长边 768 JPEG，llm.imageDataUrl 同口径）。 */
  imageDataUrl(target: string): Promise<string>
  /** 取消在飞作业：studio_job_cancel 同一条腿。 */
  cancelJob(svc: StudioService, jobId: string): Promise<void>
  /** 上下文压缩（可靠性借鉴 2026-12-17）：把旧摘要 + 被丢段压成一段中文白描。
   *  缺省实现走 llm.chat（非流式、运行级 cfg）；失败显式回落从头截断路径。 */
  summarize(prior: string, segment: string, cfg?: llm.LlmConfig): Promise<string>
}

/** 摘要提示词：只输出正文一段，保留目标演变 / 产物名与路径 / 选定参数 / 错误码 / 用户定夺。 */
const SUMMARY_SYSTEM = '你是对话压缩器：把此前的对话摘要与被丢弃的对话段压缩成一段中文白描，'
  + '供后续运行延续上下文。要求：只输出正文一段，不用标题、编号、markdown；'
  + '保留：目标演变、产物名与路径、选定的生成参数（家族 / 量化 / 分辨率等）、撞过的错误码、'
  + '用户的约束与定夺；丢掉寒暄、重复与冗长的工具输出原文。'

function summaryMessages(prior: string, segment: string): llm.Message[] {
  return [
    { role: 'system', content: SUMMARY_SYSTEM },
    {
      role: 'user',
      content: `旧摘要：\n${prior.trim() || '（无）'}\n\n被丢弃的对话段：\n${segment}`,
    },
  ]
}

function defaultDeps(): LoopDeps {
  return {
    async chat(messages, onChunk, cfg, signal) {
      const useCfg = cfg ?? llm.loadConfig()
      let text = ''
      for await (const row of llm.streamChat(useCfg, messages, '', null, null, signal)) {
        if (row.kind === 'meta') continue
        const chunk = String(row.text ?? '')
        // 正文累积进决策文本；thinking 只上屏不进解析（与源端口径：正文才是动作那一段）。
        if (row.kind === 'content') text += chunk
        if (chunk) onChunk(chunk, String(row.kind ?? 'content'))
      }
      return text
    },
    async runTool(svc, name, args) {
      const tool = listAgentTools().find((candidate) => candidate.name === name)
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
    async pollGen(svc, jobId, isCancelled, onProgress) {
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
          onProgress?.(last)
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
    async summarize(prior, segment, cfg) {
      const out = await llm.chat(cfg ?? llm.loadConfig(), summaryMessages(prior, segment))
      return out.text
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
  | { kind: 'plan'; steps: agentRuns.PlanStep[] }
  | { kind: 'ask'; question: string; options: string[] }

/** 剥 markdown 围栏、取第一个完整 `{…}`；JSON 解不出再试 XML tool_call 壳
 *  （parseToolCallXml）；都解析不出给 null（调用方走纠错重试）。 */
export function parseAction(text: string): ParsedAction | null {
  return parseActionJson(text) ?? parseToolCallXml(text)
}

/** Qwen 系 XML tool_call 壳（2026-12-23 实测：模型常漂成这个形——解析失败白烧纠错步，
 *  还可能丢原意图：artifact_request 两发解不出漂去重投生成发，多烧一发两分钟的作业）。
 *  形如 <tool_call><function=NAME><parameter=K> V </parameter>…</function></tool_call>
 *  （`<tool_call>` 包裹可有可无）；<function=X> 内容是 JSON 对象时直接作 args；
 *  参数值先试 JSON（数 / 布尔 / 数组 / 对象），解不动留字符串。 */
function parseToolCallXml(text: string): ParsedAction | null {
  const src = String(text ?? '')
  const fn = /<function[=\s]+([A-Za-z0-9_][\w.-]*)\s*>([\s\S]*?)<\/function>/i.exec(src)
  if (fn === null) return null
  const tool = fn[1].trim()
  if (tool === '') return null
  const inner = fn[2].trim()
  if (inner.startsWith('{')) {
    try {
      const parsed: unknown = JSON.parse(inner)
      if (parsed !== null && typeof parsed === 'object' && !Array.isArray(parsed)) {
        return { kind: 'tool', tool, args: parsed as Record<string, unknown> }
      }
    } catch { /* 不是 JSON：落参数壳 */ }
  }
  const args: Record<string, unknown> = {}
  const param = /<parameter[=\s]+([\w.-]+)\s*>([\s\S]*?)<\/parameter>/gi
  let row: RegExpExecArray | null
  while ((row = param.exec(inner)) !== null) {
    args[row[1]] = coerceXmlParam(row[2])
  }
  return { kind: 'tool', tool, args }
}

function coerceXmlParam(raw: string): unknown {
  const text = String(raw ?? '').trim()
  if (text === '') return ''
  try {
    return JSON.parse(text) as unknown
  } catch {
    return text
  }
}

/** 取第一个顶层 {…}：字符串内的括号不计；括号按栈配对，闭括号与栈顶不符
 *  （如数组元素后多写一个 }）时跳过继续找，直到栈空为止。整段没配平就取到结尾
 *  （截断情形交由 repairJson 补全）。找不到起点给 null。 */
function extractFirstJsonObject(text: string): string | null {
  let start = -1
  const stack: string[] = []
  let inStr = false
  let esc = false
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i]
    if (inStr) {
      if (esc) esc = false
      else if (ch === '\\') esc = true
      else if (ch === '"') inStr = false
      continue
    }
    if (ch === '"') { inStr = true; continue }
    if (start < 0) {
      if (ch === '{') { start = i; stack.push('}') }
      continue
    }
    if (ch === '{' || ch === '[') { stack.push(ch === '{' ? '}' : ']'); continue }
    if (ch === '}' || ch === ']') {
      if (stack.length > 0 && stack[stack.length - 1] === ch) {
        stack.pop()
        if (stack.length === 0) return text.slice(start, i + 1)
      }
    }
  }
  return start >= 0 ? text.slice(start) : null
}

/** 括号配平修复：丢弃与栈顶不符的闭括号（多写的 }）、补全未闭合的开括号（截断）。
 *  字符串内原样不动。修完仍是字符串，由调用方再 parse。 */
function repairJson(text: string): string {
  const stack: string[] = []
  let out = ''
  let inStr = false
  let esc = false
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i]
    if (inStr) {
      out += ch
      if (esc) esc = false
      else if (ch === '\\') esc = true
      else if (ch === '"') inStr = false
      continue
    }
    if (ch === '"') { inStr = true; out += ch; continue }
    if (ch === '{' || ch === '[') { stack.push(ch === '{' ? '}' : ']'); out += ch; continue }
    if (ch === '}' || ch === ']') {
      if (stack.length > 0 && stack[stack.length - 1] === ch) { stack.pop(); out += ch }
      continue
    }
    out += ch
  }
  while (stack.length > 0) out += stack.pop()
  return out
}

function tryJsonParse(text: string): unknown | undefined {
  try { return JSON.parse(text) } catch { return undefined }
}

function parseActionJson(text: string): ParsedAction | null {
  const cleaned = String(text ?? '').replace(/```[a-zA-Z0-9_-]*\r?\n?/g, '\n')
  const candidate = extractFirstJsonObject(cleaned)
  if (candidate === null) return null
  // 先直解；解不出（结构多写 / 截断）再配平修复重试一次。
  let parsed = tryJsonParse(candidate)
  if (parsed === undefined) {
    parsed = tryJsonParse(repairJson(candidate))
  }
  if (parsed === undefined) return null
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
  if (action === 'plan') {
    const stepsRaw = row.steps
    if (!Array.isArray(stepsRaw)) return null
    const steps: agentRuns.PlanStep[] = []
    for (const item of stepsRaw) {
      if (item === null || typeof item !== 'object' || Array.isArray(item)) return null
      const step = item as Record<string, unknown>
      const id = String(step.id ?? '').trim()
      const title = fsutil.text(step.title, 120)
      const detail = fsutil.text(step.detail, 400)
      if (!id || !title) return null
      steps.push({ id, title, detail })
    }
    if (steps.length < 1 || steps.length > PLAN_STEPS_MAX) return null
    return { kind: 'plan', steps }
  }
  if (action === 'ask') {
    const question = String(row.question ?? '').trim()
    if (!question) return null
    const optionsRaw = row.options
    const options: string[] = Array.isArray(optionsRaw)
      ? optionsRaw.map((item) => String(item ?? '').trim()).filter((item) => item !== '')
      : []
    return { kind: 'ask', question, options }
  }
  return null
}

const PARSE_CORRECTION = '上一条回复没有给出可解析的动作 JSON。只输出一个 JSON 对象，'
  + '形如 {"action":"tool","tool":"<工具名>","args":{…}} / {"action":"finish","summary":"…"} / {"action":"ask","question":"…","options":[…]}。'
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
 *  + 技能目录快照；绑定了技能再挂技能段（正文 + 默认参数）。
 *  计划模式：规划相挂规划规则（只读工具面 + plan 动作）；执行相挂已批准计划段。
 *  运行级工具范围（P3）：非空时挂家族白名单规则（同规划相规则 8 的形式）。 */
export function buildSystemPrompt(
  toolList: string,
  pinned: PinnedSkill | null = null,
  mentions: agentMentions.MentionRow[] = [],
  phase: 'planning' | 'execution' = 'planning',
  approvedPlan: agentRuns.PlanStep[] = [],
  readonlyMode = false,
  toolScope: string[] = [],
): string {
  const parts = [
    '你是 Neo Studio 内嵌的自主 agent。用户给了一个目标，你自己规划、调工具、看结果、迭代，直到完成或触顶。',
    '',
    '每一步只输出一个 JSON 对象，',
    phase === 'planning'
      ? '  {"action":"plan","steps":[{"id":"s1","title":"…","detail":"…"}]}  产出结构化步骤清单（1..12 步，title ≤120 / detail ≤400 字符）'
      : '  {"action":"tool","tool":"<注册表工具名>","args":{…}}   执行一枚工具',
    '  {"action":"finish","summary":"…"}                      目标已完成，收尾',
    '  {"action":"ask","question":"…","options":["A","B"]}     有歧义就问用户（运行暂停等回答）',
    '',
    '规则：',
    '1. 只输出这一个 JSON 对象，不要前后缀文字，不要用 markdown 围栏。',
    '2. 工具结果会以「tool result [名字]: {…}」回喂给你；失败的结果带 code 与 error 原文。',
    '3. 生成类工具（studio_gen_image / studio_gen_video）是 detach 语义：回 job id 后你会收到轮询到',
    '   终态的结果（含产物与状态）；成功出图且模型有视觉能力时，产物图会附在对话里供你评估。',
    '   ⚠ 同家族同参数多发（只换提示词）必须走批量位：视频 studio_gen_video_batch / 图像 studio_gen_image_batch——',
    '   prompts[] 一批、引擎串行队列、窗口只开一次、会话全程保温；逐发手投 = 每发一遍窗口卸载来回',
    '   + 引擎冷装权重，每发白烧 30 秒～1 分钟（2026-12-23 实测账）。串行执行，总时长 ≈ 各发之和。',
    '   批量或重投前先用 studio_media_list / 本次运行的产物账查已有产物——已经成功的发次不要重烧。',
    '   参数拿不准先 studio_gen_preview 预检（判过再发，省得烧显存才显式拒）：只校验请求面',
    '   （家族 / 能力位 / 码制 / 采样配对 / 素材面 / 帧网格），零显存、不开窗、无副作用。',
    '   生成撞 model_not_found / model_required = 缺件：先 studio_models_gaps 看缺什么 →',
    '   studio_model_fetch(family=…) 把缺件入队（或 item_ids 点名）→ 轮 studio_model_hub_state',
    '   到落位 → 重试生成。studio_model_fetch 回 agent_writes_disabled = 写闸没开：finish 带读数',
    '   （用户在设置打开 Agent 写闸后才收写工具），不空转重试。',
    '4. 混合流先编排后生成：目标涉及取件 / 预检 / 参数决策 + 生成时，先把编排全部做完',
    '   （缺件取件 → 预检判过 → 参数定稿），再统一生成（批量位优先）；不要边编排边生成来回烧——',
    '   每多一次 LLM 决策 ↔ 生成往返，就多一次引擎冷装 / 窗口开关的白烧。编排做完 = 生成只跑一轮。',
    '5. 不认识的工具有显式 agent_tool_unknown 回喂，换一枚再试，不要卡死。',
    '6. 目标达成就 finish，摘要写清做了什么、产物在哪；不要无谓空转。',
    '7. 撞 host_ram_insufficient：先 studio_session_unload 腾常驻权重再试一次；',
    '   仍失败就 finish 带读数（宿主空闲 MiB / 需要 MiB），不空转重试。',
    '8. 目标涉及风格 / 美学 / 提示词写法时：从技能目录挑匹配的一条，用 studio_skills_load 取正文，',
    '   组提示词照正文的构图 / 词表 / 校验 / 输出格式做；技能 defaults（family / width / height /',
    '   steps / cfg 等）并入生成工具入参，目标里显式给的参数优先于 defaults。',
  ]
  if (phase === 'planning') {
    parts.push(
      '9. 本轮是规划相：只读工具面（生成 / 写工具显式回喂 agent_plan_phase_forbidden，不炸运行）；',
      '   产出 plan 动作后运行暂停 awaiting_approval，等用户批准进执行相。',
    )
  } else {
    parts.push(
      '9. 本轮是执行相：照已批准计划执行；计划步骤如下：',
      ...approvedPlan.map((step, i) => `   ${i + 1}. [${step.id}] ${step.title}${step.detail ? ` — ${step.detail}` : ''}`),
    )
  }
  if (readonlyMode) {
    parts.push(
      '10. 本轮是只读模式：生成 / 写工具全程禁止（等价永久规划相），只读工具可用；',
      '   有歧义用 ask 动作问用户，不要猜。',
    )
  }
  if (toolScope.length > 0) {
    parts.push(
      `11. 本轮工具范围限于工具家族：${toolScope.join(' / ')} —— 范围外的工具显式回喂`,
      '   agent_tool_out_of_scope（不炸运行：换一枚范围内的工具，或请用户放宽范围）。',
    )
  }
  if (pinned !== null) {
    parts.push(
      `9. 本轮绑定技能「${pinned.title}」（${pinned.id}）：组提示词与生成参数照此技能做；`,
      '   目标里显式给的参数优先于技能约定。',
    )
  }
  if (mentions.length > 0) {
    const no = pinned !== null ? '10' : '9'
    parts.push(
      `${no}. 目标里有 @ 提及（账目见下，类型看得见）：素材提及生视频腿把路径进`,
      '   studio_gen_video 素材位、生图腿把内容写进提示词；prompt 提及的正文就在账里、',
      '   照它生成别重写；model 提及是具体权重坐标，role / 家族已补进账：',
      '   role=lora 进生成工具 lora 位，其余认 role 进 models 位；目标显式另指除外。',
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
    parts.push('', '附带提及（目标里 @ 提及：素材已解析成真文件；提示词带正文；模型钉生成模型位）：')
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
  return listAgentTools().map((tool) => {
    return `- ${tool.name}: ${tool.description}\n  args: ${JSON.stringify(tool.inputSchema)}`
  }).join('\n')
}

// ---------------- 单运行闸（全局） ----------------

interface ActiveRun {
  runId: string
  cancelled: boolean
  /** 在飞引擎作业 id（取消时经同一条腿取消）。 */
  inFlightJob: string
  /** 取消腿：abort 断在飞 LLM 流式请求（取消即断流，不等步间）。 */
  abort: AbortController
}

let active: ActiveRun | null = null

export function activeRunBusy(): boolean {
  return active !== null
}

export function activeRunId(): string | null {
  return active?.runId ?? null
}

// ---------------- 运行中插话（P4，Kilo 式） ----------------
// 模块级队列：runId → 排队中的插话文本。注入点 = 每步 LLM 决策之前
// （当前步做完才收到，不抢占）；生成腿在飞只排不抢（要中断用取消）；
// 运行终态随 active 清（不留孤儿）。

const steerQueues = new Map<string, string[]>()

/** 排一条插话：运行不存在 / 不在飞 / 队列满 = 显式拒（码见 agent_loop.ts 路由）；
 *  成功回 {queued}（排入后的队列深度）。文本逐枚排，不合并（FIFO 逐枚注入）。 */
export function enqueueSteer(runId: string, text: unknown): { queued: number } {
  const id = String(runId ?? '').trim()
  const record = agentRuns.getRun(id)
  if (record === null) {
    throw new AgentLoopError('agent_run_not_found', `运行不存在：${id}`, 404)
  }
  const body = String(text ?? '').trim()
  if (!body) {
    throw new AgentLoopError('agent_steer_empty', '插话内容不能为空', 400)
  }
  if (active === null || active.runId !== id) {
    const hint = record.status === 'awaiting_user'
      ? '运行在等回答：走 /answer'
      : record.status === 'awaiting_approval'
        ? '运行在等批准：走 /approve'
        : '运行不在飞（终态或等待态）：插话只收在飞运行'
    throw new AgentLoopError('agent_run_not_running', `${hint}（${id} · ${record.status}）`, 409)
  }
  const queue = steerQueues.get(id) ?? []
  if (queue.length >= STEER_QUEUE_MAX) {
    throw new AgentLoopError('agent_steer_queue_full',
      `插话队列已满（${STEER_QUEUE_MAX} 条）：等注入后再发`, 409)
  }
  queue.push(fsutil.text(body, 4000))
  steerQueues.set(id, queue)
  return { queued: queue.length }
}

/** 排入 / 取空一枚运行的插话队列（executeRun 步界用；终态清账用）。 */
function drainSteer(runId: string): string[] {
  const queue = steerQueues.get(runId) ?? []
  steerQueues.delete(runId)
  return queue
}

/** 一枚运行的插话队列深度（测试与读侧用；终态清账后归零）。 */
export function steerQueueDepth(runId: string): number {
  return steerQueues.get(runId)?.length ?? 0
}

/** 运行终态 / 取消：清队列（不留孤儿）。 */
function clearSteer(runId: string): void {
  steerQueues.delete(runId)
}

/**
 * 运行级工具范围校验（P3）：缺省 = 全放行（空表）；非字符串数组或空数组 →
 * agent_scope_invalid；含认不出的家族名 → agent_scope_unknown（文案带有效家族清单）。
 */
export function validateToolScope(raw: unknown): string[] {
  if (raw === undefined || raw === null) return []
  if (!Array.isArray(raw) || raw.some((item) => typeof item !== 'string')) {
    throw new AgentLoopError('agent_scope_invalid',
      'tool_scope 须为字符串数组（缺省 = 全放行；每枚一个工具家族名）')
  }
  const scope = [...new Set(raw.map((item) => item.trim()).filter((item) => item !== ''))]
  if (scope.length === 0) {
    throw new AgentLoopError('agent_scope_invalid',
      'tool_scope 须为非空字符串数组（缺省 = 全放行；给空数组 = 显式拒）')
  }
  const unknown = scope.filter((item) => !(TOOL_FAMILIES as readonly string[]).includes(item))
  if (unknown.length > 0) {
    throw new AgentLoopError('agent_scope_unknown',
      `认不出的工具家族：${unknown.join('、')}（有效家族：${TOOL_FAMILIES.join(' / ')}）`)
  }
  return scope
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
  /** Plan mode: run enters planning phase first, produces a plan, then awaits user approval. */
  plan_mode?: unknown
  /** Readonly mode: PLAN_PHASE_FORBIDDEN applies for entire run (no writes, no generation). */
  readonly_mode?: unknown
  /** Per-run tool scope (P3): family whitelist; omitted = all pass. Only narrows (readonly_mode ∩ {read}). */
  tool_scope?: unknown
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
  const planMode = opts.plan_mode === true
  const readonlyMode = opts.readonly_mode === true
  // 运行级工具范围（P3）：校验显式（坏码不静默）；缺省空表 = 全放行。
  const toolScope = validateToolScope(opts.tool_scope)
  const run: agentRuns.RunRecord = {
    run_id: agentRuns.newRunId(),
    session_id: session.id,
    goal: fsutil.text(goal, 4000),
    skill: skillId,
    mentions: mentionIds.slice(),
    status: 'running',
    steps: 0,
    max_steps: maxSteps,
    tool_scope: toolScope,
    context_truncated: false,
    context_compacted: false,
    plan_mode: planMode,
    plan: [],
    plan_replans: 0,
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
  // 目标位日志由 executeRun 在压缩编排后落（marker 先于目标，见该处注记）。
  setActiveRun(run.run_id)
  active = { runId: run.run_id, cancelled: false, inFlightJob: '', abort: new AbortController() }
  const current = active
  // 计划模式运行进规划相；普通运行进执行相。只读模式强制规划相（永久禁写/生成）。
  const initialPhase = (planMode || readonlyMode) ? 'planning' : 'execution'
  void executeRun(svc, run, depsOf(), current, pinned, runCfg, mentionRows, initialPhase, [], '', readonlyMode).finally(() => {
    if (active === current) {
      active = null
      setActiveRun('')
    }
    // 运行终态：插话队列随 active 清（不留孤儿）。awaiting 态不清
    // （批准 / 回答后续跑，排队消息在首个步界注入）。
    const settled = agentRuns.getRun(run.run_id)
    if (settled !== null && agentRuns.TERMINAL_STATUSES.has(settled.status)) clearSteer(run.run_id)
  })
  return { session_id: session.id, run_id: run.run_id }
}

/** 取消：步间生效停循环 + abort 断在飞 LLM 流式请求；在飞引擎作业经 studio_job_cancel 同一条腿取消。
 *  awaiting_approval 态运行也允许取消（用户决定悬着时可以撤）。 */
export function cancelAgentRun(svc: StudioService, runId: string): agentRuns.RunRecord | null {
  const record = agentRuns.getRun(runId)
  if (record === null) {
    throw new AgentLoopError('agent_run_not_found', `运行不存在：${runId}`, 404)
  }
  if (active !== null && active.runId === runId) {
    active.cancelled = true
    // 断在飞 LLM 流式请求：取消即断流，不等当前决策发完。
    active.abort.abort()
    // 取消即终态：插话队列随运行清（不留孤儿）。
    clearSteer(runId)
    if (active.inFlightJob) {
      const jobId = active.inFlightJob
      void depsOf().cancelJob(svc, jobId).catch((exc: unknown) => {
        console.warn(`[agent] 取消在飞作业失败：${String(exc)}`)
      })
    }
  } else if (record.status === 'awaiting_approval') {
    // awaiting 态：闸已释放，直接落 cancelled。
    record.status = 'cancelled'
    record.code = 'agent_cancelled'
    record.message = '运行已取消（审批悬着时撤销）'
    record.updated = nowIso()
    record.finished = nowIso()
    agentRuns.saveRun(record)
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

/** 消息正文 → 纯文本（上下文压缩的进料）：字符串原样；数组取文本段、图片段记 [图片]。 */
function messageContentText(content: unknown): string {
  if (typeof content === 'string') return content
  if (Array.isArray(content)) {
    return content
      .map((part) => {
        if (typeof part === 'string') return part
        if (part !== null && typeof part === 'object') {
          const text = (part as { text?: unknown }).text
          if (typeof text === 'string') return text
          if ((part as { type?: unknown }).type === 'image_url') return '[图片]'
        }
        return ''
      })
      .filter(Boolean)
      .join(' ')
  }
  return String(content ?? '')
}

async function executeRun(
  svc: StudioService,
  run: agentRuns.RunRecord,
  deps: LoopDeps,
  current: ActiveRun,
  pinned: PinnedSkill | null,
  cfg: llm.LlmConfig,
  mentions: agentMentions.MentionRow[],
  phase: 'planning' | 'execution' = 'planning',
  approvedPlan: agentRuns.PlanStep[] = [],
  rejectFeedback = '',
  readonlyMode = false,
): Promise<void> {
  const isCancelled = (): boolean => current.cancelled
  // model 提及自动认模型还是 lora：角色 / 家族从宿主清单补（清单侧签名认出来的），
  // 账里认 role 进槽位；清单读不到 role 留空（账里摆 ?，不编）。
  if (mentions.some((row) => row.kind === 'model')) {
    try {
      const listing = await modelFamilies.listingCached(svc.engine, true)
      const listed = (listing.models ?? []) as Array<Record<string, unknown>>
      for (const row of mentions) {
        if (row.kind !== 'model') continue
        const hit = listed.find((m) => String(m.rel ?? '') === row.name)
        if (hit !== undefined) {
          row.role = String(hit.role ?? '')
          row.family = String(hit.family ?? '')
        }
      }
    } catch { /* 清单读不到 role 留空 */ }
  }
  let status: agentRuns.RunStatus = 'running'
  let code = ''
  let message = ''
  // doom loop tracking: recent (tool, argsDigest) pairs for consecutive duplicate detection.
  const toolHistory: Array<{ tool: string; digest: string }> = []
  try {
    // Token-level hybrid: fetch context limit for token-based truncation in takeContext.
    // null = endpoint didn't declare limit; fall back to char-based (with step note).
    let contextTokenLimit: number | null = null
    try {
      contextTokenLimit = await llm.contextLimitOf(cfg)
    } catch { /* limit fetch failure doesn't block; use char fallback */ }

    // 上下文携带：marker 感知窗口；本轮丢条则压成摘要写回 marker（明账，不静默）。
    let window = sessions.takeContext(run.session_id, contextTokenLimit)
    if (window.pending !== null) {
      let summaryText = ''
      try {
        const raw = await deps.summarize(window.pending.prior, window.pending.segment, cfg)
        summaryText = fsutil.cpSlice(String(raw ?? '').trim(), sessions.CONTEXT_SUMMARY_MAX)
        if (!summaryText) {
          throw new AgentLoopError('agent_summary_empty', '上下文压缩产出为空：显式回落从头截断路径')
        }
        sessions.appendSummaryMarker(run.session_id, run.run_id, summaryText)
      } catch (exc) {
        agentRuns.appendStep(run.run_id, {
          ts: nowIso(), step: 0, kind: 'note',
          text: `上下文压缩失败（${String((exc as { code?: unknown }).code ?? 'internal')}: `
            + `${String((exc as Error)?.message ?? exc)}），回落从头截断携带`,
        })
        summaryText = ''
      }
      if (summaryText) {
        run.context_compacted = true
        agentRuns.saveRun(run)
        agentRuns.appendStep(run.run_id, {
          ts: nowIso(), step: 0, kind: 'note',
          text: `上下文压缩：超限丢条已压成摘要携带（${[...summaryText].length} 字符，`
            + `marker 已落会话日志；上限 ${sessions.CONTEXT_SUMMARY_MAX} 字符）`,
        })
        // 携带 = 摘要前缀 + 本轮尾段（丢条已被摘要覆盖，不再另计截断）。
        // marker 落在 log 尾部（append-only），未来运行经 takeContext 的 marker
        // 前缀路径携带摘要 + 其后新条目；本发对话保留尾段原文，不重算不丢尾。
        window = {
          messages: [
            sessions.summaryMarkerMessage(summaryText),
            ...window.messages,
          ],
          truncated: false,
          pending: null,
        }
      }
    }
    // 目标位落会话日志在压缩编排之后：marker 落在目标之前，后续运行以
    // marker+1 为携带基线时目标随尾段一起被带（不会冻结在携带窗口外）。
    // 规划相落目标位（带标签）；执行相只在非计划模式下落（计划模式执行相不重复落，避免双目标卡）。
    if (phase === 'planning' || !run.plan_mode) {
      const goalLabel = phase === 'planning' ? '[规划] ' : ''
      sessions.appendLog(run.session_id, run.run_id, 'user', 'goal', goalLabel + run.goal)
    }
    if (window.truncated) {
      run.context_truncated = true
      agentRuns.saveRun(run)
      const modeNote = contextTokenLimit !== null
        ? `token limit ${contextTokenLimit}`
        : `${sessions.CONTEXT_MESSAGES_MAX} messages / ${sessions.CONTEXT_CHARS_MAX} chars (endpoint didn't declare token limit, using char fallback)`
      agentRuns.appendStep(run.run_id, {
        ts: nowIso(), step: 0, kind: 'note',
        text: `上下文携带自会话历史，超上限已从最旧消息截断（${modeNote}）`,
      })
    }
    // 运行级工具范围（P3）：空表 = 全放行；readonly_mode 把范围再收窄到 read
    // （只收窄不放大总闸——规划相 / 只读相的禁集照旧）。旧记录缺位回落全放行。
    const scopeRaw = Array.isArray(run.tool_scope) ? run.tool_scope : []
    const scope = scopeRaw.length > 0 ? scopeRaw : TOOL_FAMILIES.slice()
    const effectiveScope: string[] = readonlyMode
      ? scope.filter((family) => family === 'read')
      : scope

    const dialog: Message[] = [{ role: 'system', content: buildSystemPrompt(toolSnapshot(), pinned, mentions, phase, approvedPlan, readonlyMode, effectiveScope) }]
    for (const item of window.messages) dialog.push({ role: item.role, content: item.content })
    dialog.push({ role: 'user', content: run.goal })
    if (rejectFeedback) {
      dialog.push({ role: 'user', content: rejectFeedback })
    }

    let visionProbed = false
    let visionKnown: boolean | null = null

    // 上下文溢出压缩：把较旧的对话段摘要成一条摘要位（保系统位与最近尾段），再重试。
    // 摘要走 deps.summarize（进料是被丢段文本、非整份对话，自身不会溢出）。压不动给 false。
    const compressDialog = async (messages: Message[]): Promise<boolean> => {
      if (messages.length <= 3) return false
      const keepTail = 6
      const splitAt = Math.max(1, messages.length - keepTail)
      const head = messages[0]
      const middle = messages.slice(1, splitAt)
      const tail = messages.slice(splitAt)
      if (middle.length === 0) return false
      const segment = middle.map((m) => `${m.role}: ${messageContentText(m.content)}`).join('\n')
      let summary = ''
      try {
        summary = String(await deps.summarize('', segment, cfg)).trim()
      } catch {
        summary = ''
      }
      if (!summary) return false
      messages.length = 0
      messages.push(head, { role: 'user', content: `${sessions.SUMMARY_PREFIX}${summary}` }, ...tail)
      return true
    }

    // 主动溢出判定（Kilo `compactIfNeeded` 口径）：估算整份对话 token，超过「上下文上限
    // - max(output, 预留)」就主动压缩，避免发出后被端点弹回。上限取不到（null）即跳过 ——
    // 被动判定（isContextOverflowLlmError）兜底。判定失败不阻主流程。
    const proactiveCompact = async (messages: Message[], step: number): Promise<void> => {
      try {
        const contextLimit = await llm.contextLimitOf(cfg)
        if (contextLimit === null) return
        const dialogTokens = messages.reduce(
          (sum, m) => sum + llm.estimateTokens(messageContentText(m.content)), 0)
        const reserve = Math.max(cfg.max_tokens ?? 0, CONTEXT_BUFFER_TOKENS)
        if (dialogTokens <= contextLimit - reserve) return
        const compressed = await compressDialog(messages)
        agentRuns.appendStep(run.run_id, {
          ts: nowIso(), step, kind: 'note',
          text: `主动压缩：估算 ${dialogTokens} token 超上限 ${contextLimit}（预留 ${reserve}），`
            + `${compressed ? '旧对话段已摘要' : '压缩无果（对话已最小）'}`,
        })
      } catch {
        /* 主动判定失败不阻主流程；被动判定兜底 */
      }
    }

    // 循环侧瞬态重试：捕 deps.chat 抛错，isTransientLlmError 命中则退避重试
    // （每次重调拿全新累加正文；live 帧即看即弃，重复仅上屏一次窗口）。
    // 上下文 / 最大 token 溢出（isContextOverflowLlmError）：压缩对话后有界重试，压不动才上抛。
    // 每次重试前查取消位：取消后不再烧整发 LLM 调用与退避 sleeps。
    // 用就位原样上抛走今日失败路径（码不翻译）。
    const chatWithRetry = async (messages: Message[], step: number): Promise<string> => {
      await proactiveCompact(messages, step)
      let attempt = 0
      let overflow = 0
      for (;;) {
        // 每次发起前查取消位：退避期间取消的运行不再烧后续整发 LLM 调用。
        if (isCancelled()) {
          throw new AgentLoopError('agent_cancelled', '运行已取消（重试间生效）')
        }
        try {
          return await deps.chat(messages, (chunk, kind) => {
            agentRuns.emitFrame(run.run_id, {
              ts: nowIso(), step, kind: 'llm_live', text: chunk,
              data: kind === 'thinking' ? { thinking: true } : undefined,
            })
          }, cfg, current.abort.signal)
        } catch (exc) {
          // 取消断流抛的错不重试：取消位已立，直接走取消路径。
          if (isCancelled()) throw new AgentLoopError('agent_cancelled', '运行已取消（步间生效）')
          // 上下文 / 最大 token 溢出：压缩对话再重试（有界）。
          if (llm.isContextOverflowLlmError(exc) && overflow < CONTEXT_OVERFLOW_RETRIES) {
            overflow += 1
            const compressed = await compressDialog(messages)
            agentRuns.appendStep(run.run_id, {
              ts: nowIso(), step, kind: 'note',
              text: compressed
                ? `上下文溢出，已压缩对话重试 ${overflow}/${CONTEXT_OVERFLOW_RETRIES}`
                : `上下文溢出，压缩无果（对话已最小）：${exc instanceof llm.LlmError ? exc.code : 'internal'}`,
            })
            if (compressed) continue
          }
          if (!llm.isTransientLlmError(exc) || attempt >= llm.LLM_RETRY_MAX) throw exc
          attempt += 1
          agentRuns.appendStep(run.run_id, {
            ts: nowIso(), step, kind: 'note',
            text: `LLM 瞬态错误（${exc instanceof llm.LlmError ? exc.code : 'internal'}），`
              + `重试 ${attempt}/${llm.LLM_RETRY_MAX}`,
          })
          await new Promise((resolve) => setTimeout(resolve, llm.transientRetryDelayMs(attempt)))
        }
      }
    }

    while (!isCancelled()) {
      if (run.max_steps > 0 && run.steps >= run.max_steps) {
        status = 'budget_exceeded'
        code = 'agent_budget_exceeded'
        message = `步数触顶（${run.max_steps}）：显式停，不静默截断`
        break
      }
      run.steps += 1
      const step = run.steps

      // 运行中插话（P4，Kilo 式）：每步 LLM 决策之前排空队列 —— 当前步做完才收到，
      // 不抢占；生成腿在飞只排不抢（要中断用取消）。FIFO 逐枚注入不合并：
      // 会话日志（kind steer，takeContext 通用携带自动生效、goalHistory 不受染）
      // + 对话 user 消息（前「[用户插话]」）+ 步骤 note（SSE 立即可见）。
      for (const text of drainSteer(run.run_id)) {
        sessions.appendLog(run.session_id, run.run_id, 'user', 'steer', text)
        dialog.push({ role: 'user', content: `[用户插话] ${text}` })
        agentRuns.appendStep(run.run_id, {
          ts: nowIso(), step, kind: 'note',
          text: `用户插话：${text}`,
          // data 位是读侧的认形位（web 按 data.steer 减排队计数，不认中文前缀 —— i18n 档不炸）。
          data: { steer: true },
        })
      }

      // 一发决策（流式：逐段 live 帧上屏，收尾整段落账）+ 解析容错重试
      // （同一 step 内最多 PARSE_RETRIES 次纠错；瞬态重试嵌在其内）。
      let action: ParsedAction | null = null
      for (let attempt = 0; attempt <= PARSE_RETRIES; attempt += 1) {
        const text = await chatWithRetry(dialog, step)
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

      if (action.kind === 'plan') {
        // 规划相产出 plan：落计划、状态落 awaiting_approval、释放闸、退出循环。
        run.plan = action.steps
        run.status = 'awaiting_approval'
        run.code = ''
        run.message = ''
        run.updated = nowIso()
        // finished 不落（awaiting 不是终态；批准后进执行相再落）。
        agentRuns.saveRun(run)
        agentRuns.appendStep(run.run_id, {
          ts: nowIso(), step, kind: 'note',
          text: `计划产出：${action.steps.length} 步，运行暂停 awaiting_approval，等用户批准`,
        })
        agentRuns.emitFinal(run.run_id, run)
        // 释放单运行闸（awaiting 态不算在飞）。
        if (active === current) {
          active = null
          setActiveRun('')
        }
        return
      }

      if (action.kind === 'ask') {
        // Ask user: log question, set awaiting_user, release gate, exit loop.
        sessions.appendLog(run.session_id, run.run_id, 'assistant', 'note', action.question)
        run.status = 'awaiting_user'
        run.code = ''
        run.message = ''
        run.updated = nowIso()
        agentRuns.saveRun(run)
        agentRuns.appendStep(run.run_id, {
          ts: nowIso(), step, kind: 'note',
          text: `ask: ${action.question}${action.options.length ? ` (options: ${action.options.join(', ')})` : ''}`,
        })
        agentRuns.emitFinal(run.run_id, run)
        if (active === current) {
          active = null
          setActiveRun('')
        }
        return
      }

      // 动作 = tool：查注册表执行；未知工具显式回喂，不炸运行。
      const name = action.tool
      agentRuns.appendStep(run.run_id, {
        ts: nowIso(), step, kind: 'tool_call',
        text: `${name} ${JSON.stringify(action.args)}`,
        data: { tool: name, args: action.args },
      })
      let result: Record<string, unknown>
      // 执行点闸序（P3 钉死，紧挨规划相闸）：
      // ① 规划相 / 只读禁集 → agent_plan_phase_forbidden；
      // ② scope 闸：家族不在范围 → agent_tool_out_of_scope 显式回喂（不炸运行，
      //    同 agent_plan_phase_forbidden / agent_tool_unknown 纪律，文案带允许家族清单）；
      // ③ 查工具 → agent_tool_unknown；
      // ④ 工具自身闸（writes / shell）照旧。
      // 编排腿豁免：cancelJob 等经 runToolDefault 直打注册表，不经此 dispatch（只读范围下取消照常）。
      if ((phase === 'planning' || readonlyMode) && PLAN_PHASE_FORBIDDEN.has(name)) {
        result = { code: 'agent_plan_phase_forbidden', error: `规划相禁止调用 ${name}：只读工具面（生成 / 写工具等批准后进执行相）` }
      } else {
      const tool = listAgentTools().find((candidate) => candidate.name === name)
      if (tool === undefined) {
        result = { code: 'agent_tool_unknown', error: `没有这个工具：${name}` }
      } else if (!effectiveScope.includes(tool.family ?? 'read')) {
        result = {
          code: 'agent_tool_out_of_scope',
          error: `工具 ${name}（家族 ${tool.family ?? 'read'}）不在本轮工具范围：${effectiveScope.join(' / ')}（允许家族：${effectiveScope.join(' / ')}）`,
        }
      } else {
        try {
          result = await deps.runTool(svc, name, action.args)
        } catch (exc) {
          const err = exc instanceof AgentToolError ? exc
            : exc instanceof llm.LlmError ? exc : null
          result = { code: err?.code ?? 'internal', error: String(err?.message ?? exc) }
        }
        // 生成腿：detach 回 job id（单发）/ job_ids[]（批量）→ 循环逐发到终态，产物引用回喂。
        // 批量共用一窗（引擎串行队列、会话保温）：轮询也串行，收账逐发走（谁先见终态谁触发恢复）。
        const batchIds: string[] = Array.isArray(result.job_ids)
          ? (result.job_ids as unknown[]).map((x) => String(x ?? '')).filter((x) => x !== '')
          : []
        const singleId = typeof result.id === 'string' && result.id !== ''
          && !JOB_TERMINAL.has(String(result.status ?? '')) ? String(result.id) : ''
        if (GEN_TOOLS.has(name) && (batchIds.length > 0 || singleId !== '')) {
          const providerLeg = String(result.provider ?? '')
          const ids = batchIds.length > 0 ? batchIds : [singleId]
          const shots: Array<Record<string, unknown>> = []
          for (const jobId of ids) {
            if (!run.jobs.includes(jobId)) run.jobs.push(jobId)
            current.inFlightJob = jobId
            let finalStatus = ''
            try {
              // 外部 provider 作业走 providers 轮询路由（引擎 jobs 路由不认它的 id）。
              const poll = providerLeg !== '' && providerLeg !== 'neolab' ? pollExternalGen : deps.pollGen
              const final = await poll(svc, jobId, isCancelled, (snap) => {
                agentRuns.emitFrame(run.run_id, {
                  ts: nowIso(),
                  step,
                  kind: 'job_progress',
                  text: `job ${jobId} · stage ${String(snap.stage ?? '')} · step ${String(snap.step ?? '')}/${String(snap.steps ?? '')}`,
                  data: { job_id: jobId, stage: snap.stage, step: snap.step, steps: snap.steps },
                })
              })
              finalStatus = String(final.status ?? '')
              const metrics = (final.metrics ?? null) as Record<string, unknown> | null
              if (metrics !== null && metrics.batch === true && Array.isArray(metrics.shots)) {
                // batch 作业（视频 / 图像）：一条作业承载 N 发——展开成逐发 shot（每发一条产物引用），
                // 与 N 发口径回喂形状一致。逐发判据独立（引擎解码段一败记 error 不砸整批）。
                for (const shot of metrics.shots as Array<Record<string, unknown>>) {
                  const shotErr = (shot.error ?? null) as Record<string, unknown> | null
                  const artifacts: string[] = []
                  if (typeof shot.mp4 === 'string' && shot.mp4 !== '') artifacts.push(shot.mp4)
                  if (typeof shot.png === 'string' && shot.png !== '') artifacts.push(shot.png)
                  const rec = (shot.continuation_record ?? null) as Record<string, unknown> | null
                  const chain = (rec?.chain_full ?? null) as Record<string, unknown> | null
                  const chainMp4 = chain?.mp4
                  if (typeof chainMp4 === 'string' && chainMp4 !== '') artifacts.push(chainMp4)
                  const row: Record<string, unknown> = {
                    job_id: jobId, index: shot.index, prompt: shot.prompt,
                    status: shotErr !== null ? 'failed' : 'succeeded',
                    artifacts,
                  }
                  if (shotErr !== null) {
                    row.code = String(shotErr.code ?? '')
                    row.error = String(shotErr.message ?? '')
                  }
                  shots.push(row)
                }
              } else {
                shots.push(compactGenResult(jobId, final))
              }
            } catch (exc) {
              const err = exc instanceof AgentToolError ? exc : null
              shots.push({ job_id: jobId, code: err?.code ?? 'internal', error: String(err?.message ?? exc) })
            } finally {
              current.inFlightJob = ''
              // LLM 窗口收账：生成腿终态进账（谁先看到终态谁触发恢复，机器级一本账）。
              void llmWindow.sharedManager
                .noteSnapshots({ id: jobId, status: finalStatus || (isCancelled() ? 'cancelled' : 'failed') })
                .catch(() => undefined)
            }
          }
          if (isCancelled()) {
            for (const shot of shots) {
              if (!JOB_TERMINAL.has(String(shot.status ?? ''))) {
                // cancelAgentRun 只取消在飞那一发；批量排队中的余发这里一并尽力取消
                // （不留半批在引擎队列里烧——取消尽力而为，终态由观察路收账）。
                const jobId = String(shot.job_id ?? '')
                if (jobId !== '') void deps.cancelJob(svc, jobId).catch(() => undefined)
                shot.status = 'cancelled'
              }
            }
          }
          result = batchIds.length > 0
            ? { batch: true, count: shots.length, shots }
            : (shots[0] ?? result)
          // 产物引用进运行记录；出片成功时按端点声明口径做视觉评估（明账，不假装看过）。
          const leaves = mediaArtifacts(shots.flatMap(
            (shot) => (Array.isArray(shot.artifacts) ? shot.artifacts as unknown[] : [])))
          for (const leaf of leaves) {
            if (!run.artifacts.includes(leaf)) run.artifacts.push(leaf)
          }
          if (shots.some((shot) => String(shot.status ?? '') === 'succeeded') && leaves.length) {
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
      }

      // doom loop detection: track (tool, argsDigest) and warn on consecutive duplicates.
      const digest = argsDigest(action.args)
      toolHistory.push({ tool: name, digest })
      if (toolHistory.length >= DOOM_LOOP_THRESHOLD) {
        const recent = toolHistory.slice(-DOOM_LOOP_THRESHOLD)
        const allSame = recent.every((entry) => entry.tool === name && entry.digest === digest)
        if (allSame) {
          agentRuns.appendStep(run.run_id, {
            ts: nowIso(), step, kind: 'note',
            text: `doom loop detected: ${DOOM_LOOP_THRESHOLD} consecutive identical calls to ${name} (argsDigest=${digest})`,
          })
          dialog.push({
            role: 'user',
            content: `[doom loop hint] You have called ${name} with the same arguments ${DOOM_LOOP_THRESHOLD} times in a row. Try a different approach or finish.`,
          })
        }
      }

      // 回喂截顶（单缝）：dialog / log / step 共用同一份截顶文本，尾注明账原长度。
      // Per-tool resultMaxChars overrides global TOOL_RESULT_MAX (tools declare their own limit).
      const toolDef = listAgentTools().find((candidate) => candidate.name === name)
      const maxChars = toolDef?.resultMaxChars ?? TOOL_RESULT_MAX
      const rawFeed = `tool result [${name}]: ${JSON.stringify(result)}`
      let feedText = rawFeed
      if (rawFeed.length > maxChars) {
        const rawLen = [...rawFeed].length
        if (rawLen > maxChars) {
          feedText = `${fsutil.cpSlice(rawFeed, maxChars)}…[结果截顶，原 ${rawLen} 字符]`
        }
      }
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
    // 取消位在飞时生效：抛错也落 cancelled（不把已取消的运行记成 LLM 失败）。
    if (isCancelled()) {
      status = 'cancelled'
      code = 'agent_cancelled'
      message = '运行已取消（步间生效）'
    } else {
      status = 'failed'
      code = String((exc as { code?: unknown }).code ?? 'internal')
      message = String((exc as Error)?.message ?? exc)
    }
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

/** 审批路由（计划模式）：approve → 重抢闸进执行相；reject → 回规划相带反馈。
 *  未知运行 404；非 awaiting 态 409；approve 闸占用 409。 */
export function approveRun(
  svc: StudioService,
  runId: string,
  decision: 'approve' | 'reject',
  feedback = '',
): agentRuns.RunRecord {
  const record = agentRuns.getRun(runId)
  if (record === null) {
    throw new AgentLoopError('agent_run_not_found', `运行不存在：${runId}`, 404)
  }
  if (record.status !== 'awaiting_approval') {
    throw new AgentLoopError('agent_run_not_awaiting',
      `运行不在 awaiting_approval 态：${record.status}（只有 awaiting 态可审批）`, 409)
  }
  if (decision === 'approve') {
    // 重抢单运行闸：占用 409 agent_run_busy（不排队不偷抢）。
    if (active !== null) {
      throw new AgentLoopError('agent_run_busy',
        `已有一发 agent 运行在飞（${active.runId}）：全局单活跃运行，等它收掉再批`, 409)
    }
    record.status = 'running'
    record.updated = nowIso()
    agentRuns.saveRun(record)
    agentRuns.appendStep(runId, {
      ts: nowIso(), step: record.steps, kind: 'note',
      text: '计划已批准，运行进执行相',
    })
    // 进执行相：重抢闸、起新 executeRun（execution 相位，带已批准计划）。
    const cfg = llm.loadConfig()
    const runCfg: llm.LlmConfig = {
      ...cfg,
      model: String(record.config.model ?? cfg.model),
      reasoning_effort: String(record.config.reasoning_effort ?? cfg.reasoning_effort),
    }
    setActiveRun(runId)
    active = { runId, cancelled: false, inFlightJob: '', abort: new AbortController() }
    const current = active
    void executeRun(svc, record, depsOf(), current, null, runCfg, [], 'execution', record.plan).finally(() => {
      if (active === current) {
        active = null
        setActiveRun('')
      }
    })
    return agentRuns.getRun(runId)!
  }
  // reject：feedback 回喂对话 + 回规划相（plan_replans +1）。
  if (feedback.trim()) {
    sessions.appendLog(record.session_id, runId, 'user', 'note', feedback.trim())
  }
  record.status = 'running'
  record.plan_replans += 1
  record.updated = nowIso()
  agentRuns.saveRun(record)
  agentRuns.appendStep(runId, {
    ts: nowIso(), step: record.steps, kind: 'note',
    text: `计划被拒绝（第 ${record.plan_replans} 次重规划）${feedback.trim() ? `，反馈：${feedback.trim()}` : ''}`,
  })
  // 回规划相：重抢闸、起新 executeRun（planning 相位，带反馈）。
  const cfg = llm.loadConfig()
  const runCfg: llm.LlmConfig = {
    ...cfg,
    model: String(record.config.model ?? cfg.model),
    reasoning_effort: String(record.config.reasoning_effort ?? cfg.reasoning_effort),
  }
  setActiveRun(runId)
  active = { runId, cancelled: false, inFlightJob: '', abort: new AbortController() }
  const current = active
  void executeRun(svc, record, depsOf(), current, null, runCfg, [], 'planning', [], feedback.trim()).finally(() => {
    if (active === current) {
      active = null
      setActiveRun('')
    }
  })
  return agentRuns.getRun(runId)!
}

/** Answer route (ask action): user answers a question, run resumes with the answer as feedback.
 *  Unknown run → 404; not awaiting_user → 409; gate busy → 409. */
export function answerRun(
  svc: StudioService,
  runId: string,
  answer: string,
): agentRuns.RunRecord {
  const record = agentRuns.getRun(runId)
  if (record === null) {
    throw new AgentLoopError('agent_run_not_found', `运行不存在：${runId}`, 404)
  }
  if (record.status !== 'awaiting_user') {
    throw new AgentLoopError('agent_run_not_awaiting',
      `运行不在 awaiting_user 态：${record.status}（只有 awaiting_user 态可回答）`, 409)
  }
  if (active !== null) {
    throw new AgentLoopError('agent_run_busy',
      `已有一发 agent 运行在飞（${active.runId}）：全局单活跃运行，等它收掉再答`, 409)
  }
  const trimmed = answer.trim()
  if (trimmed) {
    sessions.appendLog(record.session_id, runId, 'user', 'note', trimmed)
  }
  record.status = 'running'
  record.updated = nowIso()
  agentRuns.saveRun(record)
  agentRuns.appendStep(runId, {
    ts: nowIso(), step: record.steps, kind: 'note',
    text: `用户回答：${trimmed || '(empty)'}`,
  })
  const cfg = llm.loadConfig()
  const runCfg: llm.LlmConfig = {
    ...cfg,
    model: String(record.config.model ?? cfg.model),
    reasoning_effort: String(record.config.reasoning_effort ?? cfg.reasoning_effort),
  }
  setActiveRun(runId)
  active = { runId, cancelled: false, inFlightJob: '', abort: new AbortController() }
  const current = active
  // Resume with the answer as rejectFeedback (same channel as plan rejection feedback).
  void executeRun(svc, record, depsOf(), current, null, runCfg, [], 'execution', record.plan, trimmed).finally(() => {
    if (active === current) {
      active = null
      setActiveRun('')
    }
  })
  return agentRuns.getRun(runId)!
}