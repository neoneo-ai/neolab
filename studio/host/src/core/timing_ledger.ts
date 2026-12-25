/**
 * 引擎计时账本（`<out_root>/timings.jsonl`）的读侧：Python 参照实现
 * `timing_ledger.py` 的逐条移植 —— 给历史作业行回填按段耗时。
 *
 * 口径：
 * 1. 账本是引擎追加写的、一行一作业，这里**只读**；
 * 2. 按 `(mtime, size)` 缓存整份索引（读一次很便宜；写侧一追加就失效）；
 * 3. 账本不在 / 行坏 / 老行没有该字段：一律不填 —— 历史行宁可空着，不编数；
 * 4. 「装载」= spans 里 `load.*`（除 `load.decode_load`）的和；没有 spans 的老行
 *    退回 `stage_seconds` 里 LOAD_STAGES 三段之和。
 */
import fs from 'node:fs'
import path from 'node:path'
import * as paths from './paths.ts'
import { pyRound } from './sysinfo.ts'

// 四段的阶段名（引擎出图/出片同一套）：解码件的装载算「解码」那一段。
// 旧账本兼容：denoiser_load（改名前的阶段名）也计进「装载」段，老行不空。
export const LOAD_STAGES = ['dit_load', 'denoiser_load', 'condition_load']
export const DECODE_STAGES = ['decode_load', 'decode']

interface CacheState {
  key: string | null
  rows: Record<string, Record<string, unknown>>
}
const CACHE: CacheState = { key: null, rows: {} }

/** 账本落点：`NEO_TIMING_LOG` 显式给就吃它，否则 `<数据根>/output/timings.jsonl`。 */
export function ledgerPath(): string {
  const override = process.env.NEO_TIMING_LOG
  if (override) return override
  return path.join(paths.outRoot(), 'timings.jsonl')
}

function number(value: unknown): number | null {
  if (value === null || value === undefined) return null
  let n: number
  if (typeof value === 'number') {
    n = value
  } else if (typeof value === 'boolean') {
    n = value ? 1 : 0
  } else {
    const t = String(value).trim()
    if (t === '') return null
    n = Number(t)
    if (Number.isNaN(n)) return null
  }
  return Number.isFinite(n) && n >= 0 ? n : null
}

type Predicate = (name: string) => boolean

function spanTotal(spans: unknown, predicate: Predicate): number | null {
  let total = 0
  let seen = false
  const list = Array.isArray(spans) ? spans : []
  for (const item of list) {
    if (item !== null && typeof item === 'object' && !Array.isArray(item)
      && predicate(String((item as Record<string, unknown>).name ?? ''))) {
      const value = number((item as Record<string, unknown>).seconds)
      if (value !== null) {
        total += value
        seen = true
      }
    }
  }
  return seen ? pyRound(total, 3) : null
}

function stageTotal(stages: Record<string, unknown>, predicate: Predicate): number | null {
  let total = 0
  let seen = false
  for (const [key, value] of Object.entries(stages)) {
    if (predicate(key) && value !== null && value !== undefined) {
      total += value as number
      seen = true
    }
  }
  return seen ? pyRound(total, 3) : null
}

/** 「装载」= spans 的 `load.*`（除 `load.decode_load`）；老行退回 LOAD_STAGES 三段。 */
function loadSeconds(stages: Record<string, unknown>, spans: unknown): number | null {
  const total = spanTotal(spans, (name) => name.startsWith('load.') && name !== 'load.decode_load')
  if (total !== null) return total
  return stageTotal(stages, (key) => LOAD_STAGES.includes(key))
}

/**
 * 四段墙钟：装载 / 条件编码 / 采样 / 解码。
 * `spans` 优先（阶段机在边界上打的）；老行退回 `stage_seconds`：
 * 采样 = `sampling` + 逐 `stepN` 刻度之和；解码 = `decode_load` + `decode`。
 */
export function phases(stages: Record<string, unknown>, spans: unknown): Record<string, number | null> {
  let condition = spanTotal(spans, (name) => name === 'condition')
  if (condition === null) condition = stageTotal(stages, (key) => key === 'condition')
  let sampling = spanTotal(spans, (name) => name === 'sampling')
  if (sampling === null) {
    sampling = stageTotal(stages, (key) => key === 'sampling' || key.startsWith('step'))
  }
  let decode = spanTotal(spans, (name) => name === 'decode' || name === 'load.decode_load')
  if (decode === null) decode = stageTotal(stages, (key) => DECODE_STAGES.includes(key))
  return {
    load: loadSeconds(stages, spans),
    condition,
    sampling,
    decode,
  }
}

/** 整份账本 → `{job_id: record}`；文件不在 / 读不出来给空表。 */
function load(ledger: string): Record<string, Record<string, unknown>> {
  let stat: fs.Stats
  try {
    stat = fs.statSync(ledger)
  } catch {
    return {}
  }
  const key = `${ledger}:${stat.mtimeMs}:${stat.size}`
  if (CACHE.key === key) return CACHE.rows
  const rows: Record<string, Record<string, unknown>> = {}
  try {
    for (const line of fs.readFileSync(ledger, 'utf8').split(/\r?\n/)) {
      const trimmed = line.trim()
      if (!trimmed) continue
      let record: unknown
      try {
        record = JSON.parse(trimmed)
      } catch {
        continue // 行坏：跳过，不炸整本
      }
      const job = record !== null && typeof record === 'object'
        ? String((record as Record<string, unknown>).job ?? '')
        : ''
      if (job) rows[job] = record as Record<string, unknown>
    }
  } catch {
    return {}
  }
  CACHE.key = key
  CACHE.rows = rows
  return rows
}

export interface TimingMetrics {
  mean_step_seconds: number | null
  peak_bytes: number | null
  load_seconds: number | null
  phases: Record<string, number | null>
  wall_seconds: number | null
  stage_seconds: Record<string, number>
  /** 驻留账回填（引擎 session.info 的投影）：老账本行可能缺 —— 缺哪块空哪块，不编。 */
  resident_bytes: Record<string, number>
  load_counts: Record<string, number>
  promote_counts: Record<string, number>
  released: string[]
  /** 驻留位置投影（引擎 `_residency_projection`）：落档 / 每角色流式档 / partial 的 K/N。
   *  老账本行没有就空表 —— 监控页缺落档的角色按 released / 随会话常驻兜底。 */
  residency: Record<string, string>
  load_modes: Record<string, string>
  blocks: Record<string, [number, number]>
  /** 磁盘装载字节投影（file_bytes）：角色装载时从盘上读了多少；老账本行可能缺。 */
  file_bytes: Record<string, number>
  /** 驻留流水账（会话级累积、跨发投影）：load/promote/keep/release/stream/rebalance/yield
   *  时间线，行原样 {t, event, ...}（web 层归一化）。老账本行没有就空表。 */
  residency_log: unknown[]
}

function isObj(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

function intMap(value: unknown): Record<string, number> {
  const out: Record<string, number> = {}
  if (!isObj(value)) return out
  for (const [key, raw] of Object.entries(value)) {
    const n = number(raw)
    if (n !== null) out[key] = n
  }
  return out
}

function strMap(value: unknown): Record<string, string> {
  const out: Record<string, string> = {}
  if (!isObj(value)) return out
  for (const [key, raw] of Object.entries(value)) {
    if (typeof raw === "string" && raw !== "") out[key] = raw
  }
  return out
}

/** partial 的 K/N：`[k, n]` 两枚非负整数才收（缺一枚整条不收，不编）。 */
function blockMap(value: unknown): Record<string, [number, number]> {
  const out: Record<string, [number, number]> = {}
  if (!isObj(value)) return out
  for (const [key, raw] of Object.entries(value)) {
    if (!Array.isArray(raw) || raw.length !== 2) continue
    const k = number(raw[0])
    const n = number(raw[1])
    if (k !== null && n !== null) out[key] = [k, n]
  }
  return out
}

/** 这一发的计时摘要（历史行用）；账本里没这一发给 null。 */
export function metricsFor(jobId: unknown): TimingMetrics | null {
  const record = load(ledgerPath())[String(jobId ?? '')]
  if (record === undefined || record === null || typeof record !== 'object') return null
  const rawStages = record.stage_seconds
  const stages = rawStages !== null && typeof rawStages === 'object' && !Array.isArray(rawStages)
    ? rawStages as Record<string, unknown>
    : {}
  const clean: Record<string, number> = {}
  for (const [key, value] of Object.entries(stages)) {
    const n = number(value)
    if (n !== null) clean[key] = n
  }
  const spans = record.spans
  return {
    mean_step_seconds: number(record.mean_step_seconds),
    peak_bytes: number(record.peak_bytes),
    load_seconds: loadSeconds(clean, spans),
    phases: phases(clean, spans),
    wall_seconds: number(record.wall_seconds),
    stage_seconds: clean,
    resident_bytes: intMap(record.resident_bytes),
    load_counts: intMap(record.load_counts),
    promote_counts: intMap(record.promote_counts),
    released: Array.isArray(record.released) ? record.released.map(String) : [],
    residency: strMap(record.residency),
    load_modes: strMap(record.load_modes),
    blocks: blockMap(record.blocks),
    file_bytes: intMap(record.file_bytes),
    // 流水账收对象行（账本机器写、坏行罕见但账本要能整份贴）：整形在 web 层，这里只滤非对象。
    residency_log: Array.isArray(record.residency_log)
      ? record.residency_log.filter((row) => row !== null && typeof row === 'object')
      : [],
  }
}

/** 清索引缓存（判据用：改完账本文件不必等进程重启）。 */
export function resetCache(): void {
  CACHE.key = null
  CACHE.rows = {}
}