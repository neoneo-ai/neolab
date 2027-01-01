/**
 * Agent 会话持久化（程序内 agent 循环 · 实施第 1 步）：
 * 会话 = 持久对话容器（一个会话可含多次运行，会话 ⊇ run）。
 *
 * 落盘口径（计划 §2.4）：
 * - `sessions/<sid>.json`      会话记录：标题（取首个 goal 截断生成）、created/updated、run 数；
 * - `sessions/<sid>.log.jsonl` 对话历史 append-only：用户目标位 / LLM 动作位 / 工具结果位，
 *   各条带 run_id 归属。写失败只 warn 不带崩运行（审计同口径）。
 *
 * 上下文携带（计划 §2.1 第 1 步的进料）：发起 run 时读会话 log，取最近
 * `CONTEXT_MESSAGES_MAX` 条且总字符不超 `CONTEXT_CHARS_MAX`；超限**从头截断**
 * （截断与否由调用方在运行记录与步骤流里明账，这里只如实报 `truncated` 位）。
 * 丢条同时进 `pending`（可靠性借鉴 2026-12-17）：调用方压成摘要写回
 * `context_summary` marker，下一发起以 marker 为携带基线（单调不重算）。
 * 工具结果位按文本携带，不重放执行。
 */
import fs from 'node:fs'
import path from 'node:path'
import { randomUUID } from 'node:crypto'
import * as fsutil from '../fsutil.ts'
import * as paths from '../paths.ts'
import { estimateTokens } from '../llm.ts'

export const AGENT_DIRNAME = 'agent'
export const SESSIONS_DIRNAME = 'sessions'
export const RUNS_DIRNAME = 'runs'

/** 携带上限：两条各自封顶，任一条超限即从头截断（代码常量，不进设置页 —— 计划 §六）。 */
export const CONTEXT_MESSAGES_MAX = 40
export const CONTEXT_CHARS_MAX = 60000
/** 压缩摘要上限（可靠性借鉴 2026-12-17）：marker 正文超限截断并明账（代码常量）。 */
export const CONTEXT_SUMMARY_MAX = 8000

/** 会话标题 = 首个 goal 截断生成（不做改名，计划 §六）。 */
export const TITLE_CHARS = 40

export interface SessionRecord {
  id: string
  title: string
  created: string
  updated: string
  run_count: number
}

export type LogKind = 'goal' | 'action' | 'tool_result' | 'note' | 'context_summary' | 'steer'

export interface LogEntry {
  ts: string
  run_id: string
  role: 'user' | 'assistant'
  kind: LogKind
  text: string
}

export function agentRoot(): string {
  return path.join(paths.dataDir(), AGENT_DIRNAME)
}

export function sessionsDir(): string {
  return path.join(agentRoot(), SESSIONS_DIRNAME)
}

export function runsDir(): string {
  return path.join(agentRoot(), RUNS_DIRNAME)
}

function sessionFile(sid: string): string {
  return path.join(sessionsDir(), `${sid}.json`)
}

function sessionLogFile(sid: string): string {
  return path.join(sessionsDir(), `${sid}.log.jsonl`)
}

function nowIso(): string {
  return new Date().toISOString()
}

/** 新建会话：空标题，首个 goal 到达时由 `touchTitle` 落名。 */
export function newSession(): SessionRecord {
  const record: SessionRecord = {
    id: randomUUID(),
    title: '',
    created: nowIso(),
    updated: nowIso(),
    run_count: 0,
  }
  saveSession(record)
  return record
}

/** 落会话记录：原子写；失败只 warn（历史是落盘账，不把运行带崩）。 */
export function saveSession(record: SessionRecord): void {
  try {
    fsutil.writeJsonAtomic(sessionFile(record.id), record as unknown as Record<string, unknown>)
  } catch (exc) {
    console.warn(`[agent] 会话记录写失败（不影响运行）：${String(exc)}`)
  }
}

/** 读会话记录：不存在 / 读不动给 null（调用方 404 `agent_session_not_found`）。 */
export function getSession(sid: string): SessionRecord | null {
  const raw = fsutil.readJson(sessionFile(sid), 'agent session')
  if (raw === null) return null
  const id = fsutil.safeId(raw.id ?? sid)
  return {
    id: id || sid,
    title: String(raw.title ?? ''),
    created: String(raw.created ?? ''),
    updated: String(raw.updated ?? ''),
    run_count: fsutil.num(raw.run_count, 0),
  }
}

/** 全局目标历史（新在前）：扫全部会话日志取 user+goal 条目，按 ts 倒序，
 *  相邻重复折叠（同一条目标连发两遍不占两格）。坏行照 readLog 跳过。 */
export function goalHistory(limit: unknown = 50): string[] {
  const max = Math.trunc(fsutil.clamp(fsutil.num(limit, 50), 1, 200))
  const entries: Array<{ ts: string; text: string }> = []
  for (const session of listSessions(500)) {
    for (const entry of readLog(session.id)) {
      const text = String(entry.text ?? '').trim()
      if (entry.role === 'user' && entry.kind === 'goal' && text) {
        entries.push({ ts: String(entry.ts ?? ''), text })
      }
    }
  }
  entries.sort((a, b) => (b.ts < a.ts ? -1 : b.ts > a.ts ? 1 : 0))
  const out: string[] = []
  for (const entry of entries) {
    if (out.length > 0 && out[out.length - 1] === entry.text) continue
    out.push(entry.text)
    if (out.length >= max) break
  }
  return out
}

/** 会话清单：updated 新在前；坏行跳过（读侧不炸）。 */
export function listSessions(limit: unknown = 50, offset = 0): SessionRecord[] {
  const rows: SessionRecord[] = []
  let names: string[] = []
  try {
    names = fsutil.sortPaths(fs.readdirSync(sessionsDir()))
  } catch {
    return []
  }
  for (const name of names) {
    if (!name.endsWith('.json')) continue
    const sid = name.slice(0, -'.json'.length)
    const record = getSession(sid)
    if (record) rows.push(record)
  }
  rows.sort((a, b) => (a.updated < b.updated ? 1 : a.updated > b.updated ? -1 : 0))
  const start = Math.max(0, Math.trunc(fsutil.num(offset, 0)))
  const count = Math.max(1, Math.trunc(fsutil.num(limit, 50)))
  return rows.slice(start, start + count)
}

/** 首个 goal 落名 + run 计数 + updated 刷新（发起运行时调一次）。 */
export function touchSession(sid: string, goal: string, bumpRun: boolean): SessionRecord | null {
  const record = getSession(sid)
  if (record === null) return null
  if (!record.title && goal) record.title = fsutil.cpSlice(String(goal).trim(), TITLE_CHARS)
  if (bumpRun) record.run_count += 1
  record.updated = nowIso()
  saveSession(record)
  return record
}

/** 追加一条对话日志（append-only；失败只 warn）。 */
export function appendLog(sid: string, runId: string, role: 'user' | 'assistant', kind: LogKind, text: string): void {
  const entry: LogEntry = { ts: nowIso(), run_id: runId, role, kind, text }
  try {
    fs.mkdirSync(sessionsDir(), { recursive: true })
    fs.appendFileSync(sessionLogFile(sid), `${JSON.stringify(entry)}\n`, 'utf8')
  } catch (exc) {
    console.warn(`[agent] 会话日志追加失败（不影响运行）：${String(exc)}`)
  }
}

/** 读对话日志全量：坏行跳过（一条坏行不该吞掉整份历史）。 */
export function readLog(sid: string): LogEntry[] {
  let raw: string
  try {
    raw = fs.readFileSync(sessionLogFile(sid), 'utf8')
  } catch {
    return []
  }
  const out: LogEntry[] = []
  for (const line of raw.split('\n')) {
    const trimmed = line.trim()
    if (!trimmed) continue
    try {
      const parsed: unknown = JSON.parse(trimmed)
      if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) continue
      const row = parsed as Record<string, unknown>
      out.push({
        ts: String(row.ts ?? ''),
        run_id: String(row.run_id ?? ''),
        role: row.role === 'assistant' ? 'assistant' : 'user',
        kind: ['goal', 'action', 'tool_result', 'note', 'context_summary', 'steer'].includes(String(row.kind))
          ? (row.kind as LogKind) : 'note',
        text: String(row.text ?? ''),
      })
    } catch {
      continue
    }
  }
  return out
}

export interface ContextWindow {
  /** 装配对话用的消息位（role 已按日志位归一；工具结果按文本携带，不重放）。 */
  messages: Array<{ role: 'user' | 'assistant'; content: string }>
  /** 有没有从头截掉过（调用方据此在运行记录与步骤流里明账）。 */
  truncated: boolean
  /** 本轮被尾段封顶丢掉的条目（压缩摘要的进料）：`prior` = 旧 marker 正文
   *  （无 marker 为空串），`segment` = 被丢条目拼成的文本。无丢条时为 null。 */
  pending: { prior: string; segment: string } | null
}

/** 携带前缀的固定头行：marker 正文以 user 角色进对话（计划定夺：摘要消息以 user 角色进 dialog）。 */
export const SUMMARY_PREFIX = '此前对话摘要（已压缩）：'

/** marker 携带消息的唯一构建处（takeContext 与循环侧压缩编排共用 —— 两处格式必须一致）。 */
export function summaryMarkerMessage(text: string): { role: 'user'; content: string } {
  return { role: 'user', content: `${SUMMARY_PREFIX}\n${text}` }
}

/** 被丢条目的压缩进料文本：每条一行 `role(kind): text`，交给摘要腿压成白描。
 *  超 `CONTEXT_CHARS_MAX` 从头丢行（与携带上限同口径），头注明细 —— 进料有界。 */
function segmentTextOf(entries: LogEntry[]): string {
  const lines = entries.map((entry) => `${entry.role}(${entry.kind}): ${entry.text}`)
  const joined = lines.join('\n')
  if ([...joined].length <= CONTEXT_CHARS_MAX) return joined
  const kept: string[] = []
  let used = 0
  for (let i = lines.length - 1; i >= 0; i -= 1) {
    used += [...lines[i]].length + 1
    if (used > CONTEXT_CHARS_MAX) break
    kept.unshift(lines[i])
  }
  return `…[进料截顶，仅保留最近 ${kept.length} 条]\n${kept.join('\n')}`
}

/**
 * 上下文携带（marker 感知）：找最后一条 `context_summary` 条目（下标 m），
 * 携带基线 = m+1；marker 正文作携带前缀（首条 user 消息，带头行）；
 * 尾段按既有 40 条 / 60000 字符自尾封顶。超限丢条进 `pending`
 * （调用方压成摘要写回 marker，单调不重算）。无 marker 且丢条时 `truncated` 照旧。
 *
 * Token-level hybrid (kilo borrow): when `tokenLimit` is provided, use token estimation
 * instead of pure character count for truncation decisions. Protected tools' results
 * get lowest compression priority (handled by caller via protectedTools set).
 */
export function takeContext(sid: string, tokenLimit?: number | null): ContextWindow {
  const entries = readLog(sid)
  let markerIndex = -1
  for (let i = entries.length - 1; i >= 0; i -= 1) {
    if (entries[i].kind === 'context_summary') {
      markerIndex = i
      break
    }
  }
  const prior = markerIndex >= 0 ? entries[markerIndex].text : ''
  const base = entries.slice(markerIndex + 1)
  const kept = base.slice(-CONTEXT_MESSAGES_MAX)
  let truncated = kept.length < base.length
  // Token-level hybrid: when tokenLimit is provided, use token estimation for truncation.
  // Otherwise fall back to character-based truncation (existing behavior).
  if (tokenLimit !== undefined && tokenLimit !== null) {
    let totalTokens = 0
    let dropFrom = 0
    for (let i = kept.length - 1; i >= 0; i -= 1) {
      totalTokens += estimateTokens(kept[i].text)
      if (totalTokens > tokenLimit) {
        dropFrom = i + 1
        truncated = true
        break
      }
    }
    const messages: Array<{ role: 'user' | 'assistant'; content: string }> = []
    if (markerIndex >= 0) messages.push(summaryMarkerMessage(prior))
    for (const entry of kept.slice(dropFrom)) {
      messages.push({ role: entry.role, content: entry.text })
    }
    let pending: { prior: string; segment: string } | null = null
    if (truncated) {
      const dropped = [...base.slice(0, base.length - kept.length), ...kept.slice(0, dropFrom)]
      if (dropped.length) pending = { prior, segment: segmentTextOf(dropped) }
    }
    return { messages, truncated, pending }
  }
  // Character-based fallback (existing behavior).
  let total = 0
  let dropFrom = 0
  for (let i = kept.length - 1; i >= 0; i -= 1) {
    total += [...kept[i].text].length
    if (total > CONTEXT_CHARS_MAX) {
      dropFrom = i + 1
      truncated = true
      break
    }
  }
  const messages: Array<{ role: 'user' | 'assistant'; content: string }> = []
  if (markerIndex >= 0) messages.push(summaryMarkerMessage(prior))
  for (const entry of kept.slice(dropFrom)) {
    messages.push({ role: entry.role, content: entry.text })
  }
  let pending: { prior: string; segment: string } | null = null
  if (truncated) {
    const dropped = [...base.slice(0, base.length - kept.length), ...kept.slice(0, dropFrom)]
    if (dropped.length) pending = { prior, segment: segmentTextOf(dropped) }
  }
  return { messages, truncated, pending }
}

/** 追加一条压缩摘要 marker（append-only 兼容）：下一发 takeContext 以此为携带基线。 */
export function appendSummaryMarker(sid: string, runId: string, text: string): void {
  appendLog(sid, runId, 'assistant', 'context_summary', text)
}

export interface DeleteOutcome {
  id: string
  removed_runs: number
}

/** 级联删除：会话记录 + 对话日志 + 其下全部 run 记录与步骤日志（任务中心快照不删，自成记录）。 */
export function deleteSession(sid: string): DeleteOutcome {
  const record = getSession(sid)
  if (record === null) {
    throw Object.assign(new Error(`会话不存在：${sid}`), { code: 'agent_session_not_found' })
  }
  let removedRuns = 0
  try {
    for (const name of fsutil.sortPaths(fs.readdirSync(runsDir()))) {
      if (!name.endsWith('.json')) continue
      const raw = fsutil.readJson(path.join(runsDir(), name), 'agent run')
      if (raw === null) continue
      if (String(raw.session_id ?? '') !== sid) continue
      const rid = String(raw.run_id ?? name.slice(0, -'.json'.length))
      fs.rmSync(path.join(runsDir(), `${rid}.json`), { force: true })
      fs.rmSync(path.join(runsDir(), `${rid}.steps.jsonl`), { force: true })
      removedRuns += 1
    }
  } catch {
    /* runs 目录不存在 = 没有 run，no-op */
  }
  fs.rmSync(sessionLogFile(sid), { force: true })
  fs.rmSync(sessionFile(sid), { force: true })
  return { id: sid, removed_runs: removedRuns }
}