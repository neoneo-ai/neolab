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
 * 工具结果位按文本携带，不重放执行。
 */
import fs from 'node:fs'
import path from 'node:path'
import { randomUUID } from 'node:crypto'
import * as fsutil from '../fsutil.ts'
import * as paths from '../paths.ts'

export const AGENT_DIRNAME = 'agent'
export const SESSIONS_DIRNAME = 'sessions'
export const RUNS_DIRNAME = 'runs'

/** 携带上限：两条各自封顶，任一条超限即从头截断（代码常量，不进设置页 —— 计划 §六）。 */
export const CONTEXT_MESSAGES_MAX = 40
export const CONTEXT_CHARS_MAX = 60000

/** 会话标题 = 首个 goal 截断生成（不做改名，计划 §六）。 */
export const TITLE_CHARS = 40

export interface SessionRecord {
  id: string
  title: string
  created: string
  updated: string
  run_count: number
}

export type LogKind = 'goal' | 'action' | 'tool_result' | 'note'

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
        kind: ['goal', 'action', 'tool_result', 'note'].includes(String(row.kind))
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
}

/**
 * 上下文携带：取最近 `CONTEXT_MESSAGES_MAX` 条、总字符不超 `CONTEXT_CHARS_MAX`，
 * 超限从头截断。工具结果位（tool_result）以「tool <name> result: …」文本进对话。
 */
export function takeContext(sid: string): ContextWindow {
  const entries = readLog(sid)
  const kept = entries.slice(-CONTEXT_MESSAGES_MAX)
  let truncated = kept.length < entries.length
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
  const messages = kept.slice(dropFrom).map((entry) => ({
    role: entry.role,
    content: entry.kind === 'tool_result' ? entry.text : entry.text,
  }))
  return { messages, truncated }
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