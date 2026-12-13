/**
 * 引擎转发缝（阶段 3.2 抽出）：闸门三态 + HTTP 转发 + 作业事件轮询环，
 * **路由层与 agent 工具共用一份代码**（engine_proxy 的 forward 与 SSE 流、agent_tools 的
 * gen/job 工具都走这一发，不造第二份实现）。
 *
 * 语义与参照实现逐条对齐（口径见 plugins/engine_proxy.ts 头注）：
 * - 闸门三态：就绪 = 放行；装配中 = 503 `engine_starting` + 当前段；失败 = 503 + 明细码。
 * - 转发失败（闸门与转发之间引擎没了）= 503 `engine_unavailable` + 原因。
 * - 事件环：快照增量推 `progress`、终态落库 + `final`、超时 `timeout`、收流即停。
 */
import * as taskCenter from './task_center.ts'
import type { EngineHandle } from './engine_link.ts'

/** 只吃引擎句柄的结构类型：路由缝与工具缝都满足，不绑 StudioService 全形状。 */
export interface EngineSvc {
  engineHandle: EngineHandle | null
}

/** SSE 作业事件流：轮询间隔与上限（stream.py 同值）。 */
export const EVENT_POLL_MS = 250
export const EVENT_MAX_MS = 1800_000
export const TERMINAL = new Set(['succeeded', 'failed', 'cancelled'])
/** 转发超时：submit/查询都是快调用，60s 是给「引擎卡死」兜底的。 */
export const FORWARD_TIMEOUT_MS = 60_000

export interface GateBlock {
  code: string
  message: string
}

/** 闸门三态（_engine_gate 同口径）：null = 放行。 */
export function gateBlocked(handle: EngineHandle | null): GateBlock | null {
  if (handle !== null && handle.ready) return null
  if (handle !== null && handle.starting) {
    return { code: 'engine_starting', message: `引擎启动中 · ${String(handle.progress().stage)}` }
  }
  const info = handle?.unavailable ?? { code: 'engine_unavailable', message: '引擎未初始化' }
  return { code: info.code, message: info.message }
}

export interface ForwardOutcome {
  status: number
  contentType: string
  raw: Buffer
  /** 响应体 JSON 解析结果；非 JSON 或解析不动 = null（透传照旧吃 raw）。 */
  body: unknown
}

/**
 * 转发一发到引擎子进程：方法 / 查询 / 请求体原样过去，状态与响应体原样回来。
 * 闸门拦截与转发失败都折成 503 结果（调用方自行映射错误码），不抛。
 */
export async function forwardEngine(
  svc: EngineSvc,
  method: 'GET' | 'POST',
  suffix: string,
  opts: { query?: string; bodyText?: string; contentType?: string } = {},
): Promise<ForwardOutcome> {
  const blocked = gateBlocked(svc.engineHandle)
  if (blocked !== null) {
    const payload = { error: { code: blocked.code, message: blocked.message } }
    return {
      status: 503,
      contentType: 'application/json',
      raw: Buffer.from(JSON.stringify(payload), 'utf8'),
      body: payload,
    }
  }
  const base = svc.engineHandle?.base ?? ''
  const query = opts.query ?? ''
  const init: Record<string, unknown> = { method, signal: AbortSignal.timeout(FORWARD_TIMEOUT_MS) }
  if (method === 'POST') {
    init.body = opts.bodyText ?? ''
    init.headers = { 'content-type': opts.contentType ?? 'application/json' }
  }
  let res: Response
  try {
    res = await fetch(`${base}/engine/${suffix}${query}`, init as RequestInit)
  } catch (exc) {
    // 闸门与转发之间引擎没了：显式 503 + 原因（进程内参照实现没有这一层）
    const payload = { error: { code: 'engine_unavailable', message: `引擎转发失败：${String(exc)}` } }
    return {
      status: 503,
      contentType: 'application/json',
      raw: Buffer.from(JSON.stringify(payload), 'utf8'),
      body: payload,
    }
  }
  const raw = Buffer.from(await res.arrayBuffer())
  const ctype = res.headers.get('content-type') ?? ''
  let body: unknown = null
  if (ctype.includes('json')) {
    try {
      body = JSON.parse(raw.toString('utf8'))
    } catch {
      body = null
    }
  }
  return { status: res.status, contentType: ctype || 'application/octet-stream', raw, body }
}

/** 作业快照 → progress 事件的字段集（stream.py `_snapshot_fields` 同口径）。 */
export function snapshotFields(snap: Record<string, unknown>): Record<string, unknown> {
  const fields: Record<string, unknown> = {
    id: snap.id,
    status: snap.status,
    stage: snap.stage,
    step: snap.step,
    steps: snap.steps,
    kind: snap.kind,
    family: snap.family,
    metrics: snap.metrics ?? null,
  }
  const artifacts = snap.artifacts
  if (Array.isArray(artifacts) && artifacts.length) {
    fields.artifacts = [...artifacts]
  }
  return fields
}

/** 深相等（快照增量判据；键序无关，与 Python dict == 同口径）。 */
export function deepEqual(a: unknown, b: unknown): boolean {
  if (a === b) return true
  if (a === null || b === null || typeof a !== 'object' || typeof b !== 'object') return false
  if (Array.isArray(a) !== Array.isArray(b)) return false
  const ka = Object.keys(a as Record<string, unknown>)
  const kb = Object.keys(b as Record<string, unknown>)
  if (ka.length !== kb.length) return false
  return ka.every((key) => deepEqual((a as Record<string, unknown>)[key], (b as Record<string, unknown>)[key]))
}

export function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms))
}

/** 作业快照第一发的三种结局（SSE 流与工具共用）：快照 / 引擎 HTTP 错误 / 传输失败。 */
export type JobFirst =
  | { kind: 'snapshot'; snap: Record<string, unknown> }
  | { kind: 'http_error'; status: number; body: unknown }
  | { kind: 'transport_error'; message: string }

/** 事件环第一发：作业不存在给的是 HTTP 错误形状，不是「一条空流」。 */
export async function fetchJobSnapshot(svc: EngineSvc, jobId: string): Promise<JobFirst> {
  const base = svc.engineHandle?.base ?? ''
  try {
    const res = await fetch(`${base}/engine/jobs/${encodeURIComponent(jobId)}`, {
      signal: AbortSignal.timeout(10_000),
    })
    const body: unknown = await res.json().catch(() => null)
    if (!res.ok) return { kind: 'http_error', status: res.status, body }
    if (body === null || typeof body !== 'object' || Array.isArray(body)) {
      return { kind: 'http_error', status: 502, body: { error: { code: 'internal', message: '引擎返回的不是作业快照' } } }
    }
    return { kind: 'snapshot', snap: body as Record<string, unknown> }
  } catch (exc) {
    return { kind: 'transport_error', message: String(exc) }
  }
}

/**
 * 作业事件轮询环（SSE 流与 agent 工具共用一份）：首发快照推 `progress`，之后增量推；
 * 终态**必落库**再推 `final`；超时推 `timeout`；`isAlive()` 返假即停（收流即停）。
 * `maxMs` 给 0 = 只发首发快照就停（工具的一次性语义）。
 */
export async function pollJobEvents(
  svc: EngineSvc,
  jobId: string,
  first: Record<string, unknown>,
  emit: (event: string, payload: unknown) => boolean | void,
  isAlive: () => boolean,
  maxMs: number = EVENT_MAX_MS,
): Promise<void> {
  const base = svc.engineHandle?.base ?? ''
  const fetchJob = async (): Promise<Response> =>
    fetch(`${base}/engine/jobs/${encodeURIComponent(jobId)}`, { signal: AbortSignal.timeout(10_000) })

  if (!emit('progress', snapshotFields(first))) return
  let last = snapshotFields(first)
  const started = Date.now()
  for (;;) {
    if (Date.now() - started > maxMs && maxMs > 0) break
    await sleep(EVENT_POLL_MS)
    if (!isAlive()) break
    let snap: Record<string, unknown> | null = null
    try {
      const res = await fetchJob()
      const body: unknown = await res.json().catch(() => null)
      if (!res.ok || body === null || typeof body !== 'object' || Array.isArray(body)) {
        const code = body !== null && typeof body === 'object'
          ? String(((body as { error?: { code?: unknown } }).error?.code) ?? 'internal')
          : 'internal'
        emit('final', { id: jobId, status: 'failed', code })
        break
      }
      snap = body as Record<string, unknown>
    } catch {
      emit('final', { id: jobId, status: 'failed', code: 'internal' })
      break
    }
    const fields = snapshotFields(snap)
    if (!deepEqual(fields, last)) {
      if (!emit('progress', fields)) break
      last = fields
    }
    if (TERMINAL.has(String(snap.status))) {
      // 终态必落库：面板没开时，这一发是历史里唯一的终态来源。
      taskCenter.recordSnapshot(snap)
      emit('final', snap)
      break
    }
    if (Date.now() - started > EVENT_MAX_MS) {
      emit('timeout', { id: jobId })
      break
    }
  }
}