/**
 * Agent 运行持久化（程序内 agent 循环 · 实施第 2 步）：
 * run 记录与步骤日志落盘 + 进程内 SSE 订阅 + 启动清扫。
 *
 * 落盘口径（计划 §2.4）：
 * - `runs/<rid>.json`       运行记录：session_id、goal、状态、步数、配置快照（不含密钥）、
 *                           产物引用、终态摘要、耗时、context_truncated 位；
 * - `runs/<rid>.steps.jsonl` 步骤日志逐步追加（ts / step / kind / 内容或摘要）。
 *
 * 状态机（计划 §2.1）：`running → succeeded | failed | cancelled | budget_exceeded | interrupted`。
 * `interrupted` 只在启动清扫落（宿主重启时在飞运行随旧进程没了，明账不装死）。
 *
 * 写失败只 warn 不带崩运行（审计 / task_center 同口径）。
 */
import fs from 'node:fs'
import path from 'node:path'
import { randomUUID } from 'node:crypto'
import * as fsutil from '../fsutil.ts'
import { runsDir } from './sessions.ts'

export const RUN_STATUSES = [
  'running', 'succeeded', 'failed', 'cancelled', 'budget_exceeded', 'interrupted', 'awaiting_approval', 'awaiting_user',
] as const
export type RunStatus = (typeof RUN_STATUSES)[number]
export const TERMINAL_STATUSES = new Set<string>(['succeeded', 'failed', 'cancelled', 'budget_exceeded', 'interrupted'])

/** 计划模式步骤（计划模式协议：plan 动作的 steps 数组条目）。 */
export interface PlanStep {
  id: string
  title: string
  detail: string
}

export interface RunRecord {
  run_id: string
  session_id: string
  goal: string
  /** 绑定技能 id（用户选定；空串 = 未绑定）。 */
  skill: string
  /** @ 提及素材 id 表（素材坐标；空表 = 无）。 */
  mentions: string[]
  status: RunStatus
  steps: number
  max_steps: number
  /** 运行级工具范围（P3）：工具家族白名单；空表 = 全放行（缺省）。旧记录缺位回落全放行。 */
  tool_scope: string[]
  /** 上下文携带有没有从头截断过（明账位，不静默）。 */
  context_truncated: boolean
  /** 上下文有没有压缩过（可靠性借鉴 2026-12-17）：丢条压成摘要写回 marker（明账位）。 */
  context_compacted: boolean
  /** 计划模式开关（用户发起时选定；false = 普通运行）。 */
  plan_mode: boolean
  /** 已批准的计划步骤（规划相产出 → 批准后进执行相；空表 = 未批准 / 非计划模式）。 */
  plan: PlanStep[]
  /** 重规划次数（reject → 回规划相重出计划；每次 +1）。 */
  plan_replans: number
  /** 产物引用（id / 路径）：生成腿终态后收集。 */
  artifacts: string[]
  /** 这一发运行提交过的引擎作业 id（任务中心两本账的关联位）。 */
  jobs: string[]
  /** 终态摘要（finish 的 summary）与人读错误（失败 / 触顶的说明）。 */
  summary: string
  code: string
  message: string
  /** 配置快照（provider / base_url / model —— 不含密钥）。 */
  config: Record<string, unknown>
  created: string
  updated: string
  started: string
  finished: string | null
}

export interface StepEntry {
  ts: string
  step: number
  kind: string
  text: string
  data?: Record<string, unknown>
}

function runFile(rid: string): string {
  return path.join(runsDir(), `${rid}.json`)
}

function stepsFile(rid: string): string {
  return path.join(runsDir(), `${rid}.steps.jsonl`)
}

function nowIso(): string {
  return new Date().toISOString()
}

export function newRunId(): string {
  return randomUUID()
}

/** 落一份运行记录（原子写；失败只 warn）。 */
export function saveRun(record: RunRecord): void {
  try {
    fsutil.writeJsonAtomic(runFile(record.run_id), record as unknown as Record<string, unknown>)
  } catch (exc) {
    console.warn(`[agent] 运行记录写失败（不影响运行）：${String(exc)}`)
  }
}

/** 读一份运行记录：不存在 / 读不动给 null（调用方 404 `agent_run_not_found`）。 */
export function getRun(rid: string): RunRecord | null {
  const raw = fsutil.readJson(runFile(rid), 'agent run')
  if (raw === null) return null
  const status = RUN_STATUSES.includes(String(raw.status) as RunStatus)
    ? (String(raw.status) as RunStatus) : 'interrupted'
  return {
    run_id: String(raw.run_id ?? rid),
    session_id: String(raw.session_id ?? ''),
    goal: String(raw.goal ?? ''),
    skill: String(raw.skill ?? ''),
    mentions: Array.isArray(raw.mentions) ? raw.mentions.map((item) => String(item ?? '')) : [],
    status,
    steps: Math.trunc(fsutil.num(raw.steps, 0)),
    max_steps: Math.trunc(fsutil.num(raw.max_steps, 0)),
    // 运行级工具范围（P3）：旧记录缺位回落空表（= 全放行，不炸）。
    tool_scope: Array.isArray(raw.tool_scope) ? raw.tool_scope.map((item) => String(item ?? '')) : [],
    context_truncated: Boolean(raw.context_truncated),
    context_compacted: Boolean(raw.context_compacted),
    plan_mode: Boolean(raw.plan_mode),
    plan: Array.isArray(raw.plan) ? (raw.plan as unknown[]).map((item) => {
      const row = (item !== null && typeof item === 'object' && !Array.isArray(item)) ? item as Record<string, unknown> : {}
      return { id: String(row.id ?? ''), title: String(row.title ?? ''), detail: String(row.detail ?? '') }
    }) : [],
    plan_replans: Math.trunc(fsutil.num(raw.plan_replans, 0)),
    artifacts: Array.isArray(raw.artifacts) ? (raw.artifacts as unknown[]).map(String) : [],
    jobs: Array.isArray(raw.jobs) ? (raw.jobs as unknown[]).map(String) : [],
    summary: String(raw.summary ?? ''),
    code: String(raw.code ?? ''),
    message: String(raw.message ?? ''),
    config: raw.config !== null && typeof raw.config === 'object' && !Array.isArray(raw.config)
      ? raw.config as Record<string, unknown> : {},
    created: String(raw.created ?? ''),
    updated: String(raw.updated ?? ''),
    started: String(raw.started ?? ''),
    finished: raw.finished === null || raw.finished === undefined ? null : String(raw.finished),
  }
}

function readRunIds(): string[] {
  try {
    return fsutil.sortPaths(fs.readdirSync(runsDir()))
      .filter((name) => name.endsWith('.json'))
      .map((name) => name.slice(0, -'.json'.length))
  } catch {
    return []
  }
}

/** 运行清单：created 新在前；`session_id` 给了就只列该会话（读侧不炸）。 */
export function listRuns(sessionId: string | null, limit: unknown = 50, offset: unknown = 0): RunRecord[] {
  const rows: RunRecord[] = []
  for (const rid of readRunIds()) {
    const record = getRun(rid)
    if (record === null) continue
    if (sessionId !== null && record.session_id !== sessionId) continue
    rows.push(record)
  }
  rows.sort((a, b) => (a.created < b.created ? 1 : a.created > b.created ? -1 : 0))
  const start = Math.max(0, Math.trunc(fsutil.num(offset, 0)))
  const count = Math.max(1, Math.trunc(fsutil.num(limit, 50)))
  return rows.slice(start, start + count)
}

// ---------- 步骤日志：落盘 + 进程内订阅（SSE live tail 的进料） ----------

type StepListener = (event: 'step' | 'final', payload: Record<string, unknown>) => void
const listeners = new Map<string, Set<StepListener>>()

export function subscribeRun(rid: string, listener: StepListener): () => void {
  let set = listeners.get(rid)
  if (!set) {
    set = new Set()
    listeners.set(rid, set)
  }
  set.add(listener)
  return () => {
    const hit = listeners.get(rid)
    if (!hit) return
    hit.delete(listener)
    if (!hit.size) listeners.delete(rid)
  }
}

function emit(rid: string, event: 'step' | 'final', payload: Record<string, unknown>): void {
  const set = listeners.get(rid)
  if (!set) return
  for (const listener of [...set]) {
    try {
      listener(event, payload)
    } catch {
      /* 一个订阅者写崩不收掉整份订阅 */
    }
  }
}

/** 追加一步：落盘 + 推给订阅者（写失败只 warn）。 */
export function appendStep(rid: string, entry: StepEntry): void {
  try {
    fs.mkdirSync(runsDir(), { recursive: true })
    fs.appendFileSync(stepsFile(rid), `${JSON.stringify(entry)}\n`, 'utf8')
  } catch (exc) {
    console.warn(`[agent] 步骤日志追加失败（不影响运行）：${String(exc)}`)
  }
  emit(rid, 'step', entry as unknown as Record<string, unknown>)
}

/**
 * 只推不落盘的一帧（流式决策的逐段上屏）：落盘账里只有收尾那条全量 `llm` 记录，
 * 逐帧是即看即弃的 live 帧 —— 历史补发不重播碎片。
 */
export function emitFrame(rid: string, entry: StepEntry): void {
  emit(rid, 'step', entry as unknown as Record<string, unknown>)
}

/** 读全部步骤（SSE 补发历史用）：坏行跳过。 */
export function readSteps(rid: string): StepEntry[] {
  let raw: string
  try {
    raw = fs.readFileSync(stepsFile(rid), 'utf8')
  } catch {
    return []
  }
  const out: StepEntry[] = []
  for (const line of raw.split('\n')) {
    const trimmed = line.trim()
    if (!trimmed) continue
    try {
      const parsed: unknown = JSON.parse(trimmed)
      if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) continue
      const row = parsed as Record<string, unknown>
      out.push({
        ts: String(row.ts ?? ''),
        step: Math.trunc(fsutil.num(row.step, 0)),
        kind: String(row.kind ?? ''),
        text: String(row.text ?? ''),
        data: row.data !== null && typeof row.data === 'object' && !Array.isArray(row.data)
          ? row.data as Record<string, unknown> : undefined,
      })
    } catch {
      continue
    }
  }
  return out
}

/** 终态推送（SSE 收流的那一发）：由循环在 finalize 时调。 */
export function emitFinal(rid: string, record: RunRecord): void {
  emit(rid, 'final', record as unknown as Record<string, unknown>)
}

// ---------- 启动清扫（计划 §2.4）：宿主启动时在飞运行一律改标 interrupted ----------

export function cleanupInterrupted(): number {
  let changed = 0
  for (const rid of readRunIds()) {
    const record = getRun(rid)
    if (record === null || record.status !== 'running') continue
    record.status = 'interrupted'
    record.code = record.code || 'interrupted'
    record.message = record.message || '服务重启，运行已中断（会话历史保留，可续发新运行）'
    record.updated = nowIso()
    record.finished = nowIso()
    saveRun(record)
    changed += 1
  }
  if (changed) console.info(`[agent] ${changed} 条在飞运行已标记 interrupted`)
  return changed
}