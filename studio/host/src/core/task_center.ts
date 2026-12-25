/**
 * 任务中心的持久历史：Python 参照实现 `task_center.py` 的逐条移植。
 *
 * 引擎队列是进程内存的，重启即空 —— 历史落这一份 SQLite（`node:sqlite` 内置腿，
 * schema 与参照实现逐字一致，老 tasks.db 文件直接可读）。
 *
 * 口径：
 * 1. 引擎侧不带回调 —— 落库点全在 Studio 这一层：提交时落一条、读侧逐条落、
 *    SSE 收尾落终态。**读侧落库 = 引擎契约与引擎仓库都不动。**
 * 2. 只留 `MAX_TASKS` 条：终态过 `TTL_SECONDS` 裁掉，进行中（queued/running）一律不砍。
 * 3. 服务重启把上次没收尾的 queued/running 收成 failed —— 面板里不挂永远跑不完的进度。
 * 4. 写库失败只 warn：历史是锦上添花，绝不把生成请求带崩。
 *
 * 与参照实现的差异（记账）：Python 每发开一条连接（timeout=5）；node:sqlite 是
 * 同步单连接随开随关，忙等超时没有对应物 —— 单线程宿主里撞不上写锁。
 */
import fs from 'node:fs'
import path from 'node:path'
import { DatabaseSync } from 'node:sqlite'
import { cpSlice } from './fsutil.ts'
import * as paths from './paths.ts'
import { metricsFor } from './timing_ledger.ts'

export const MAX_TASKS = 200 // 历史上限：超了从最旧的终态砍
export const LIST_LIMIT = 48 // 面板一次拉走的条数
export const TTL_SECONDS = 7 * 24 * 60 * 60 // 终态保留 7 天
export const STALE_MESSAGE = '服务重启，任务状态已中断'
export const ACTIVE_STATUSES = ['queued', 'running'] as const
const LABEL_CHARS = 40
// 页 id 兜底表（与前端路由同名）：前端提交带的 page 优先，这里只认家族。
export const TASK_PAGES: Record<string, string> = { image: 'image', video: 'video' }
// 媒体扩展名白名单：与前端 lib/media-kind.ts 同一套。sidecar `.json` 不算产物。
const MEDIA_EXTS = new Set([
  'png', 'jpg', 'jpeg', 'gif', 'webp', 'avif', 'bmp', 'svg',
  'mp4', 'webm', 'mov', 'm4v', 'mkv', 'avi',
  'mp3', 'wav', 'ogg', 'm4a', 'aac', 'flac',
])
// 内存里留多久写放大缓存 / 页落点：只保最近这些条（面板轮询是 2s 一发）。
const CACHE_KEEP = 500

const SCHEMA = `
CREATE TABLE IF NOT EXISTS studio_tasks (
    job_id         TEXT PRIMARY KEY,
    kind           TEXT NOT NULL DEFAULT '',
    family         TEXT NOT NULL DEFAULT '',
    provider       TEXT NOT NULL DEFAULT '',
    status         TEXT NOT NULL DEFAULT '',
    stage          TEXT NOT NULL DEFAULT '',
    step           INTEGER NOT NULL DEFAULT 0,
    steps          INTEGER NOT NULL DEFAULT 0,
    label          TEXT NOT NULL DEFAULT '',
    page           TEXT NOT NULL DEFAULT '',
    request_json   TEXT NOT NULL DEFAULT '',
    artifacts_json TEXT NOT NULL DEFAULT '[]',
    count          INTEGER NOT NULL DEFAULT 0,
    code           TEXT NOT NULL DEFAULT '',
    error          TEXT NOT NULL DEFAULT '',
    created        REAL NOT NULL DEFAULT 0,
    updated        REAL NOT NULL DEFAULT 0,
    started        REAL,
    finished       REAL
);
CREATE INDEX IF NOT EXISTS idx_studio_tasks_created ON studio_tasks(created DESC);
CREATE INDEX IF NOT EXISTS idx_studio_tasks_status ON studio_tasks(status);
`

/** 旧库补列：CREATE IF NOT EXISTS 不动已存在的表，provider 列靠这一枚 ALTER（老行 = 空 = neolab）。 */
const MIGRATE_PROVIDER = `ALTER TABLE studio_tasks ADD COLUMN provider TEXT NOT NULL DEFAULT ''`

/** 词表迁移：外部 provider 曾把 completed 写进任务行（适配器的引擎侧词），页面口径与
 *  结果区恢复只认 succeeded —— 老行一次性翻译（2026-12-14 实测：completed 行进不了
 *  结果区、成功 chip 也不数它）。没老行时 0 行 no-op。 */
const MIGRATE_STATUS_TEXT = `UPDATE studio_tasks SET status = 'succeeded' WHERE status = 'completed'`

const UPSERT = `
INSERT INTO studio_tasks (
    job_id, kind, family, provider, status, stage, step, steps, label, page,
    request_json, artifacts_json, count, code, error, created, updated, started, finished
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(job_id) DO UPDATE SET
    kind=excluded.kind, family=excluded.family, provider=excluded.provider, status=excluded.status,
    stage=excluded.stage, step=excluded.step, steps=excluded.steps,
    label=excluded.label, page=excluded.page,
    request_json=excluded.request_json, artifacts_json=excluded.artifacts_json,
    count=excluded.count, code=excluded.code, error=excluded.error,
    updated=excluded.updated, started=excluded.started, finished=excluded.finished
`

// 写放大控制：面板展开时每 2s 轮一次，状态没变就不写库。
const SIGNATURES = new Map<string, string>()
// 提交时前端带的页 id 只在内存里活着（引擎契约不吃额外字段），读侧落库时按 job_id 认回来。
const PAGES = new Map<string, string>()

export interface TaskSnapshot {
  id?: unknown
  kind?: unknown
  family?: unknown
  provider?: unknown
  status?: unknown
  stage?: unknown
  step?: unknown
  steps?: unknown
  artifacts?: unknown
  code?: unknown
  error?: unknown
  created?: unknown
  started?: unknown
  finished?: unknown
  request?: unknown
}

/**
 * 只留媒体产物，并归一到产物根内的相对名：引擎的 artifacts 是 `[png, sidecar.json]`
 * 这样一对，而且名字是**绝对路径** —— 落库这一发就只留末段文件名，产物固定平铺落产物根。
 */
export function mediaArtifacts(names: unknown): string[] {
  const out: string[] = []
  for (const name of Array.isArray(names) ? names : []) {
    const text = String(name ?? '')
    const dot = text.lastIndexOf('.')
    const ext = dot >= 0 ? text.slice(dot + 1).toLowerCase() : ''
    if (MEDIA_EXTS.has(ext)) {
      const leaf = text.replace(/\\/g, '/').split('/').pop() || text
      out.push(leaf || text)
    }
  }
  return out
}

/** 行注：提示词前 40 字（码点口径）。 */
export function taskLabel(prompt: unknown): string {
  return cpSlice(String(prompt ?? '').trim(), LABEL_CHARS)
}

/** 一条快照里「值得落库的那部分」：状态/阶段/步/产物数/错误，动一个才写。 */
function signature(snap: TaskSnapshot): string {
  // Python `str(x or "")` 口径：falsy 一律收空串
  const orEmpty = (v: unknown): string => (v ? String(v) : '')
  return [
    orEmpty(snap.status),
    orEmpty(snap.stage),
    String(snap.step ?? 'None'),
    String(snap.steps ?? 'None'),
    String(mediaArtifacts(snap.artifacts).length),
    orEmpty(snap.code),
    orEmpty(snap.error),
  ].join('|')
}

function cacheBump(cache: Map<string, string>, key: string, value: string): void {
  cache.set(key, value)
  while (cache.size > CACHE_KEEP) {
    const oldest = cache.keys().next()
    if (oldest.done) break
    cache.delete(oldest.value)
  }
}

/** 引擎的 started / finished 是 epoch 秒：没开始 / 没收尾就是 null，不拿 0 装。 */
function epoch(value: unknown): number | null {
  const stamp = strictFloat(value)
  if (stamp === null) return null
  return stamp > 0 ? stamp : null
}

/** Python float() 的忠实口径：数字直收、布尔 1/0、字符串只认能解析的数。 */
function strictFloat(value: unknown): number | null {
  if (typeof value === 'number') return value
  if (typeof value === 'boolean') return value ? 1 : 0
  if (typeof value === 'string') {
    const t = value.trim()
    if (!t) return null
    const n = Number(t)
    return Number.isNaN(n) ? null : n
  }
  return null
}

/** Python int() 的忠实口径：数字截断、布尔 1/0、字符串只认纯十进制。 */
function strictInt(value: unknown): number | null {
  if (typeof value === 'number') return Number.isFinite(value) ? Math.trunc(value) : null
  if (typeof value === 'boolean') return value ? 1 : 0
  if (typeof value === 'string') {
    const t = value.trim()
    return /^[+-]?\d+$/.test(t) ? parseInt(t, 10) : null
  }
  return null
}

/** Python `int(x or 0)` 的忠实口径：falsy 短路成 0；垃圾值**抛**（调用方 catch 后整发跳过，不静默填 0）。 */
function intOrZero(value: unknown): number {
  const v = value || 0
  if (typeof v === 'number') {
    if (!Number.isFinite(v)) throw new Error(`int() argument must be finite, not ${v}`)
    return Math.trunc(v)
  }
  if (typeof v === 'boolean') return v ? 1 : 0
  if (typeof v === 'string') {
    const t = v.trim()
    if (!/^[+-]?\d+$/.test(t)) throw new Error(`invalid literal for int(): ${v}`)
    return parseInt(t, 10)
  }
  throw new Error(`int() argument must be a string or a number, not ${typeof v}`)
}

/** Python `float(x or 0.0)` 的忠实口径：同 intOrZero，垃圾值抛。 */
function floatOrZero(value: unknown): number {
  const v = value || 0
  if (typeof v === 'number') {
    if (Number.isNaN(v)) return v // Python float(nan) 不抛
    return v
  }
  if (typeof v === 'boolean') return v ? 1 : 0
  if (typeof v === 'string') {
    const t = v.trim()
    if (!t) return 0 // `'' or 0.0` 短路
    const n = Number(t)
    if (Number.isNaN(n)) throw new Error(`could not convert string to float: ${v}`)
    return n
  }
  throw new Error(`float() argument must be a string or a real number, not ${typeof v}`)
}

function connect(): DatabaseSync {
  const file = paths.tasksDb()
  fs.mkdirSync(path.dirname(file), { recursive: true })
  const db = new DatabaseSync(file)
  db.exec('PRAGMA journal_mode=WAL')
  db.exec(SCHEMA)
  try {
    db.exec(MIGRATE_PROVIDER)
  } catch {
    /* 已有 provider 列（新库或补过列的旧库）：no-op */
  }
  db.exec(MIGRATE_STATUS_TEXT)
  return db
}

/** 裁剪：终态过 TTL 的删掉；还超上限就从最旧的终态砍（进行中的不砍）。 */
function prune(db: DatabaseSync, now: number): void {
  const placeholders = ACTIVE_STATUSES.map(() => '?').join(',')
  db.prepare(
    `DELETE FROM studio_tasks WHERE status NOT IN (${placeholders}) AND updated < ?`,
  ).run(...ACTIVE_STATUSES, now - TTL_SECONDS)
  const total = (db.prepare('SELECT COUNT(*) AS c FROM studio_tasks').get() as { c: number }).c
  const overflow = total - MAX_TASKS
  if (overflow <= 0) return
  const rows = db.prepare(
    `SELECT job_id FROM studio_tasks WHERE status NOT IN (${placeholders}) ORDER BY created ASC LIMIT ?`,
  ).all(...ACTIVE_STATUSES, overflow) as Array<{ job_id: string }>
  for (const row of rows) {
    db.prepare('DELETE FROM studio_tasks WHERE job_id = ?').run(row.job_id)
  }
}

/**
 * 落一条作业快照（upsert + 裁剪）；写库失败只 warn，绝不把生成请求带崩。
 *
 * `page` 是提交时前端带的页落点（`?page=image`）：记下来给这条作业，之后读侧轮询
 * 也按同一页落 —— 前端切去别的页了，面板上「到该页」仍然回它自己的页。
 */
export function recordSnapshot(snap: TaskSnapshot, page = ''): void {
  const snapshot = snap ?? {}
  const jobId = String(snapshot.id ?? '').trim()
  if (!jobId) return
  const sig = signature(snapshot)
  if (SIGNATURES.get(jobId) === sig) return // 面板每 2s 轮一发，状态没动就不写库
  const kind = orEmptyText(snapshot.kind)
  const request = snapshot.request !== null && typeof snapshot.request === 'object'
    && !Array.isArray(snapshot.request)
    ? snapshot.request as Record<string, unknown>
    : {}
  const artifacts = mediaArtifacts(snapshot.artifacts)
  const given = String(page ?? '').trim()
  if (given) cacheBump(PAGES, jobId, given)
  const resolvedPage = PAGES.get(jobId) || TASK_PAGES[kind] || ''
  try {
    const db = connect()
    try {
      db.prepare(UPSERT).run(
        jobId, kind, orEmptyText(snapshot.family), orEmptyText(snapshot.provider),
        orEmptyText(snapshot.status), orEmptyText(snapshot.stage),
        intOrZero(snapshot.step), intOrZero(snapshot.steps),
        taskLabel(request.prompt), resolvedPage,
        JSON.stringify(request),
        JSON.stringify(artifacts), artifacts.length,
        orEmptyText(snapshot.code), orEmptyText(snapshot.error),
        floatOrZero(snapshot.created), Date.now() / 1000,
        epoch(snapshot.started), epoch(snapshot.finished),
      )
      prune(db, Date.now() / 1000)
    } finally {
      db.close()
    }
    cacheBump(SIGNATURES, jobId, sig)
  } catch (exc) {
    console.warn(`[task-center] 任务历史写库失败（不影响生成）：${String(exc)}`)
  }
}

/** Python `str(x or "")` 口径：falsy 一律收空串。 */
function orEmptyText(v: unknown): string {
  return v ? String(v) : ''
}

/**
 * 库里的行 → 前端要的形状：两份 JSON 拆回对象。
 * 键序照参照实现：列序原样，`request` / `artifacts` 两枚是**追加在尾部**的（pop 后重插）。
 */
function rowDict(row: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = {}
  for (const [key, value] of Object.entries(row)) {
    if (key === 'request_json' || key === 'artifacts_json') continue
    out[key] = value
  }
  const rawRequest = String(row.request_json ?? '')
  let request: unknown = {}
  if (rawRequest) {
    try {
      request = JSON.parse(rawRequest)
    } catch {
      request = {}
    }
  }
  const rawArtifacts = String(row.artifacts_json ?? '')
  let artifacts: unknown = []
  if (rawArtifacts) {
    try {
      artifacts = JSON.parse(rawArtifacts)
    } catch {
      artifacts = []
    }
  }
  out.request = request
  out.artifacts = artifacts
  return out
}

/** 这一发的成片还在不在磁盘上：历史行只记名字，文件被删了行还在。 */
function artifactExists(name: unknown): boolean {
  try {
    const leaf = String(name ?? '').replace(/\\/g, '/').split('/').pop() || ''
    if (!leaf) return false
    return fs.statSync(path.join(paths.outRoot(), leaf)).isFile()
  } catch {
    return false
  }
}

/**
 * 给每条历史行补一枚 `missing`：产物非空且一条都不在产物根里 = 成片已不在。
 * 面板据此收起缩略图与「看图」，改口说「产物已不在」。
 */
function annotateMissing(rows: Array<Record<string, unknown>>): Array<Record<string, unknown>> {
  for (const row of rows) {
    const arts = (row.artifacts as string[] | null) ?? []
    row.missing = arts.length > 0 && !arts.some((name) => artifactExists(name))
  }
  return rows
}

/** 历史清单：进行中的排前面，其余按提交时间新在前。
 *  `page` 按落点页过滤（image / video；空 = 全部）——生成页恢复自己那类时，
 *  窗口不再被别类的行（图像批量 / preload / agent 行）挤出自己的最近 N 发。 */
export function listTasks(limit: unknown = LIST_LIMIT, page = ''): Array<Record<string, unknown>> {
  let parsed = strictInt(limit)
  if (parsed === null) parsed = LIST_LIMIT
  parsed = Math.max(1, Math.min(parsed, MAX_TASKS))
  const pageFilter = String(page ?? '').trim()
  let rows: Array<Record<string, unknown>>
  try {
    const db = connect()
    try {
      const placeholders = ACTIVE_STATUSES.map(() => '?').join(',')
      const where = pageFilter === '' ? '' : ' WHERE page = ?'
      rows = db.prepare(
        `SELECT * FROM studio_tasks${where} ORDER BY CASE WHEN status IN (${placeholders}) THEN 0 ELSE 1 END, created DESC LIMIT ?`,
      ).all(...(pageFilter === '' ? [] : [pageFilter]), ...ACTIVE_STATUSES, parsed) as Array<Record<string, unknown>>
    } finally {
      db.close()
    }
  } catch (exc) {
    console.warn(`[task-center] 任务历史读库失败：${String(exc)}`)
    return []
  }
  const dictRows = annotateMissing(rows.map(rowDict))
  // 计时摘要从引擎那本追加账回填：没有这一发就整块不给 —— 表格里那几格保持空，不编数。
  for (const row of dictRows) {
    const metrics = metricsFor(row.job_id)
    if (metrics !== null) row.metrics = metrics
  }
  return dictRows
}

/** 服务刚起来：上次留下的 queued/running 全收进 failed —— 它们早随旧进程没了。
 *  `finished` 与 `updated` 同刻落账：耗时按收标时刻冻结，不随 now 一直涨。 */
export function markStaleActive(message = STALE_MESSAGE): number {
  try {
    const db = connect()
    let changed = 0
    try {
      const placeholders = ACTIVE_STATUSES.map(() => '?').join(',')
      const now = Date.now() / 1000
      const result = db.prepare(
        `UPDATE studio_tasks SET status = 'failed', code = 'stale_task', error = ?, finished = ?, updated = ? WHERE status IN (${placeholders})`,
      ).run(message, now, now, ...ACTIVE_STATUSES)
      changed = Number(result.changes ?? 0)
    } finally {
      db.close()
    }
    if (changed) console.info(`[task-center] ${changed} 条陈旧作业已标记失败`)
    return changed
  } catch (exc) {
    console.warn(`[task-center] 任务历史收陈旧态失败：${String(exc)}`)
    return 0
  }
}

/** 清内存里的写放大缓存与页落点：测试换数据根后用这一条。 */
export function resetWriteCache(): void {
  SIGNATURES.clear()
  PAGES.clear()
}