/**
 * 模型库家族：Python 参照实现 `model_families.py` 的逐条移植。
 *
 * 家族 = 引擎的 header 签名，认不出就是认不出：展示层不替引擎猜家族 ——
 * 认得出的按签名分组，认不出的整堆落「未分类」并把失败码摆出来（fail_codes）。
 * 主模型口径就是引擎的角色口径（role == "dit"），没有第二套开关。
 *
 * 与参照实现的显式差异（记账，不静默）：
 * - 引擎数据走 `EngineProvider` 缝（批次 7 的 engine_link 填真数据源）；
 *   批次 2 阶段宿主上 provider 恒 null → 空清单 + engine_ready=false，如实报。
 * - `clearFamilyCache` 参照实现要 import 引擎 registry 拿落点常量、import 不成显式
 *   报 engine_import_failed；Node 侧落点候选全部自行解析（registry 派生的那两条是
 *   Python 进程 CWD/导入路径的产物，不存在于 Node 宿主），「引擎没就绪报码」那道门
 *   批次 7 接 engine_link 时再对上。
 */
import fs from 'node:fs'
import path from 'node:path'
import * as fsutil from './fsutil.ts'
import * as paths from './paths.ts'
import { pyRound } from './sysinfo.ts'
import type { EngineModelEntry, EngineProvider } from './engine_provider.ts'

export const UNCLASSIFIED = '未分类'
export const MAIN_ROLE = 'dit'
// `family_source` 只剩两个值：签名认出来的（engine）与认不出（none）。
export const SOURCE_ENGINE = 'engine'
export const SOURCE_NONE = 'none'
export const FAMILY_LIMIT = 48
// `lite=1` 的字段集（参数面板挑候选要用的那些）
export const LITE_KEYS = ['name', 'path', 'rel', 'dir', 'role', 'quant', 'quant_form', 'vae_kind',
  'adapter_variant', 'size_gb', 'mtime_ms', 'engine_family', 'family', 'family_source', 'main', 'supported']

/** 文件 mtime（毫秒）：清单层「按时间排」吃这一枚；读不动 = 0（排末尾，不编时间） */
function mtimeOf(filePath: string): number {
  try {
    return fs.statSync(filePath).mtimeMs
  } catch {
    return 0
  }
}

/** 相对路径归一：反斜杠换正斜杠、去首尾斜杠、去 `./`。空 = 空串。 */
export function rel(value: unknown): string {
  const text = String(value ?? '').trim().replace(/\\/g, '/')
  return text.replace(/\.\//g, '').replace(/^\/+|\/+$/g, '')
}

// 引擎的 `engine_family` 里有占位值：`n/a` = 这一发压根没有家族（LoRA / TE / 图片索引等），
// `unsupported(...)` = 认不出。这些不是家族名 —— 直接落「未分类」，
// 不能让 724 行挂在一张叫 `n/a` 的家族卡上。
export const META_PLACEHOLDERS = new Set(['', 'n/a', 'na', 'none', 'null', 'unknown', '-'])

/** header 反解出来的家族名；占位值与带括号的显式失败串一律收掉。 */
export function metaFamily(engineFamily: unknown): string {
  const value = String(engineFamily ?? '').trim().toLowerCase()
  if (!value || META_PLACEHOLDERS.has(value) || value.includes('(')) return ''
  return value.slice(0, FAMILY_LIMIT)
}

/**
 * `unsupported(code)` 里的那个 code；认得出家族给空串。
 * 失败码是「未分类」那一堵墙唯一能说清自己的东西。
 */
export function failCode(engineFamily: unknown): string {
  const value = String(engineFamily ?? '').trim().toLowerCase()
  if (!value.startsWith('unsupported')) return ''
  return value.replace('unsupported(', '').replace(')', '').trim() || 'unsupported'
}

/** 绝对路径 → 模型根下的相对路径；不在根内就退回「类别目录/文件名」两级，不抛。 */
export function relUnder(root: string, target: string): string {
  const base = path.resolve(root)
  const resolved = path.resolve(target)
  const inside = resolved === base
    || resolved.toLowerCase().startsWith(base.toLowerCase() + path.sep)
  if (!inside) {
    // Path.parts[-2:] 口径：类别目录/文件名两级
    return rel(path.join(path.basename(path.dirname(target)), path.basename(target)))
  }
  return rel(path.relative(base, resolved))
}

async function engineFamilySet(api: EngineProvider | null): Promise<Set<string>> {
  if (api === null) return new Set()
  try {
    const manifest = await api.manifest()
    const families = manifest?.families
    return new Set(families !== null && typeof families === 'object' && !Array.isArray(families)
      ? Object.keys(families as Record<string, unknown>)
      : [])
  } catch {
    return new Set()
  }
}

function count(rows: Array<Record<string, unknown>>, key: string): Record<string, number> {
  const out: Record<string, number> = {}
  for (const row of rows) {
    const raw = row[key]
    const values = Array.isArray(raw) ? raw : [raw]
    for (const value of values) {
      const item = String(value ?? '')
      if (!item) continue
      out[item] = (out[item] ?? 0) + 1
    }
  }
  return out
}

/** 这一条是引擎签名认进这一家的（family == engine_family 且在 manifest 家族表里）。 */
function engineMember(row: Record<string, unknown>): boolean {
  const family = String(row.family ?? '').trim().toLowerCase()
  const engine = String(row.engine_family ?? '').trim().toLowerCase()
  return Boolean(family) && family === engine && Boolean(row.supported)
}

export interface FamilySlot {
  family: string
  display: string
  count: number
  main_count: number
  size_gb: number
  supported: boolean
  verified_count: number
  sources: Record<string, number>
  fail_codes: Record<string, number>
}

/**
 * 家族卡汇总。`verified_count` 只数引擎签名认出来的条：「未分类」那一堆永远是 0 ——
 * 卡上的「已验收 3/116」照真话写。
 */
export function familySummary(rows: Array<Record<string, unknown>>): FamilySlot[] {
  const agg = new Map<string, FamilySlot>()
  for (const row of rows) {
    const family = String(row.family)
    let slot = agg.get(family)
    if (!slot) {
      slot = {
        family,
        display: String(row.display ?? ''),
        count: 0,
        main_count: 0,
        size_gb: 0,
        supported: false,
        verified_count: 0,
        sources: {},
        fail_codes: {},
      }
      agg.set(family, slot)
    }
    slot.count += 1
    slot.main_count += row.main ? 1 : 0
    // 参照实现逐条累加逐条 round（两位）：这里同口径，不拿全量和一次 round 糊弄
    slot.size_gb = pyRound(slot.size_gb + Number(row.size_gb ?? 0), 2)
    if (engineMember(row)) {
      slot.supported = true
      slot.verified_count += 1
    }
    const source = String(row.family_source)
    slot.sources[source] = (slot.sources[source] ?? 0) + 1
    const code = String(row.fail_code ?? '')
    if (code) slot.fail_codes[code] = (slot.fail_codes[code] ?? 0) + 1
  }
  const out = [...agg.values()].sort((a, b) => {
    if (a.main_count !== b.main_count) return b.main_count - a.main_count
    if (a.count !== b.count) return b.count - a.count
    return a.family < b.family ? -1 : a.family > b.family ? 1 : 0
  })
  for (const slot of out) {
    if (!slot.display) slot.display = slot.family
  }
  return out
}

export interface ModelRow {
  name: string
  path: string
  rel: string
  dir: string
  role: string
  quant: string
  quant_form: string
  vae_kind: string
  adapter_variant: string
  size_gb: number
  /** 文件 mtime（毫秒）：清单层「按时间排」吃这一枚；读不动 = 0（排末尾，不编时间） */
  mtime_ms: number
  engine_family: string
  family: string
  display: string
  family_source: string
  fail_code: string
  tags: unknown[]
  main: boolean
  supported: boolean
}

/**
 * 模型库清单：引擎行 + 签名家族 + 汇总。引擎没就绪时出空清单，不假装有模型。
 * `lite=true` = 参数面板与首页卡片弹窗那一份：只出挑候选要用的字段。
 */
export async function listing(api: EngineProvider | null, lite = false): Promise<Record<string, unknown>> {
  const root = paths.modelRoot()
  const engineFamilies = await engineFamilySet(api)
  const rows: ModelRow[] = []
  if (api !== null) {
    const entries = await api.models()
    for (const entry of entries) {
      const filePath = String(entry.path ?? '')
      const rowRel = relUnder(root, filePath)
      const engineFamilyRaw = String(entry.engine_family ?? '')
      const family = metaFamily(engineFamilyRaw)
      const role = String(entry.role ?? '')
      const sizeGb = Number(entry.size_gb ?? 0)
      rows.push({
        name: String(entry.name || path.basename(filePath)),
        path: filePath,
        rel: rowRel,
        dir: rel(rowRel.split('/').slice(0, -1).join('/')),
        role,
        quant: entry.quant ? String(entry.quant) : 'plain',
        // header 里判出来的码制形态：文件名那串是 hint，这一串才是事实。
        quant_form: String(entry.quant_form ?? ''),
        // VAE 的形状 kind：image / video / audio；认不出 / 非 VAE 角色 = 空串。
        vae_kind: String(entry.vae_kind ?? ''),
        // 蒸馏 adapter 的形态档：phase1 / dwd 一类；非 adapter 角色 / 认不出 = 空串。
        adapter_variant: String(entry.adapter_variant ?? ''),
        size_gb: Number.isFinite(sizeGb) ? sizeGb : 0,
        mtime_ms: mtimeOf(filePath),
        engine_family: engineFamilyRaw,
        // 家族这一格只有签名一个来源：认得出落家族名，认不出（含 `n/a`）落「未分类」。
        family: family || UNCLASSIFIED,
        display: family || UNCLASSIFIED,
        family_source: family ? SOURCE_ENGINE : SOURCE_NONE,
        fail_code: failCode(engineFamilyRaw),
        tags: [],
        main: role === MAIN_ROLE,
        supported: engineFamilies.has(engineFamilyRaw),
      })
    }
  }
  // 参照实现元组排序：家族升、角色升、体积降、名称升（stable，同键保持枚举序）
  rows.sort((a, b) => {
    if (a.family !== b.family) return a.family < b.family ? -1 : 1
    if (a.role !== b.role) return a.role < b.role ? -1 : 1
    if (a.size_gb !== b.size_gb) return b.size_gb - a.size_gb
    return a.name < b.name ? -1 : 1
  })
  const identified = rows.filter((row) => row.family_source === SOURCE_ENGINE).length
  if (lite) {
    return {
      success: true,
      model_root: root,
      engine_ready: api !== null,
      models: rows.map((row) => Object.fromEntries(LITE_KEYS.map((key) => [key, row[key as keyof ModelRow]]))),
      engine_families: [...engineFamilies].sort(),
      main_count: rows.filter((row) => row.main).length,
      total: rows.length,
    }
  }
  const asRecords = rows as unknown as Array<Record<string, unknown>>
  return {
    success: true,
    model_root: root,
    engine_ready: api !== null,
    models: rows,
    families: familySummary(asRecords),
    roles: count(asRecords, 'role'),
    quants: count(asRecords, 'quant'),
    quant_forms: count(asRecords, 'quant_form'),
    sources: count(asRecords, 'family_source'),
    // 认不出的那一堆按码制分：前端「未分类」家族卡与「家族识别」窗都吃这一份。
    fail_codes: count(asRecords, 'fail_code'),
    identified,
    unrecognized: rows.length - identified,
    engine_families: [...engineFamilies].sort(),
    main_count: rows.filter((row) => row.main).length,
    total: rows.length,
  }
}

// ---------------- 清单结果的进程内缓存 ----------------

const LISTING_TTL_MS = 30_000
const LISTING_MEMO = new Map<string, { expires: number; payload: Record<string, unknown> }>()

/**
 * 签名缓存的**所有**落点：候选按绝对路径去重，清的时候只动真实存在的那些。
 * 第一项是桌面端那条链的权威落点（NEO_ENGINE_CACHE 指到 `<数据根>/cache/` 后引擎真写在这一发）；
 * 其余是历史遗留（旧版进程与独立引擎写的相对路径），照清。
 */
export function cacheCandidates(): string[] {
  const cands = [
    paths.familyCachePath(),
    path.join(process.cwd(), 'reports', 'engine_model_families.json'),
    path.join(paths.installRoot(), 'reports', 'engine_model_families.json'),
    path.join(paths.engineLabRoot(), 'reports', 'engine_model_families.json'),
  ]
  const out: string[] = []
  const seen = new Set<string>()
  for (const cand of cands) {
    let resolved: string
    try {
      resolved = path.resolve(cand)
    } catch {
      continue
    }
    const key = process.platform === 'win32' ? resolved.toLowerCase() : resolved
    if (seen.has(key)) continue
    seen.add(key)
    out.push(resolved)
  }
  return out
}

function listingKey(api: EngineProvider | null, lite: boolean): string {
  const cacheStamp: Array<[string, number, number]> = []
  for (const candidate of cacheCandidates()) {
    try {
      const stat = fs.statSync(candidate)
      cacheStamp.push([candidate, stat.mtimeMs, stat.size])
    } catch {
      /* 不在就不在 */
    }
  }
  return JSON.stringify([paths.modelRoot(), Boolean(lite), cacheStamp, api !== null])
}

/**
 * `listing` 的带缓存版（路由只吃这一发）。返回的是**共享引用**：调用侧不许就地改。
 * 键吃的是「会变的东西」：模型根、签名缓存文件指纹、引擎是否就绪、lite 位 ——
 * 清签名 / 重扫 / 引擎就绪都立刻过期；写侧另显式 `invalidateListing`。
 */
export async function listingCached(api: EngineProvider | null, lite = false): Promise<Record<string, unknown>> {
  const key = listingKey(api, lite)
  const now = performance.now()
  const hit = LISTING_MEMO.get(key)
  if (hit !== undefined && hit.expires > now) return hit.payload
  const payload = await listing(api, lite)
  if (LISTING_MEMO.size > 4) LISTING_MEMO.clear()
  LISTING_MEMO.set(key, { expires: performance.now() + LISTING_TTL_MS, payload })
  return payload
}

/** 写侧落盘后点名作废（清签名重扫 / 取件补齐完成）。 */
export function invalidateListing(): void {
  LISTING_MEMO.clear()
}

export interface ClearDetails {
  path: string
  cleared: number
  kept: number
}

export interface ClearResult {
  cleared: number
  kept: number
  path: string
  files: string[]
  details: ClearDetails[]
  code: string
  message?: string
}

/**
 * 清掉引擎家族签名缓存里属于这个模型根的键：重扫时让 header 反解重新跑一遍。
 *
 * **默认只清认不出的那些**（值以 `unsupported` 打头的）：已认出的签名是全量扫过 header
 * 才落下的，重扫不一定认得回来 —— 要全清得显式 `allEntries=true`。
 * **命名空间条目不动**（`te:` / `vae:` / `vae_kind:` / `qform:`）：清理按模型根前缀筛，
 * 前缀外的一律留下（`allEntries=true` 也一样）。
 */
export function clearFamilyCache(root?: string | null, allEntries = false): ClearResult {
  const target = root ? path.resolve(root) : paths.modelRoot()
  const prefix = target.replace(/\\/g, '/').toLowerCase().replace(/\/+$/, '') + '/'
  let cleared = 0
  let kept = 0
  const per: ClearDetails[] = []
  for (const candidate of cacheCandidates()) {
    try {
      if (!fs.statSync(candidate).isFile()) continue
    } catch {
      continue
    }
    let stored: Record<string, unknown> = {}
    try {
      const parsed: unknown = JSON.parse(fs.readFileSync(candidate, 'utf8'))
      if (parsed !== null && typeof parsed === 'object' && !Array.isArray(parsed)) {
        stored = parsed as Record<string, unknown>
      }
    } catch {
      stored = {}
    }
    const keptMap: Record<string, unknown> = {}
    for (const [key, value] of Object.entries(stored)) {
      const under = String(key).replace(/\\/g, '/').toLowerCase().startsWith(prefix)
      const retry = under && (allEntries || String(value).startsWith('unsupported'))
      if (retry) continue
      keptMap[key] = value
    }
    fsutil.writeJsonAtomic(candidate, keptMap)
    cleared += Object.keys(stored).length - Object.keys(keptMap).length
    kept += Object.keys(keptMap).length
    per.push({
      path: candidate,
      cleared: Object.keys(stored).length - Object.keys(keptMap).length,
      kept: Object.keys(keptMap).length,
    })
  }
  const files = per.map((item) => item.path)
  return {
    cleared,
    kept,
    path: files.length ? files[0] : path.join(paths.installRoot(), 'reports', 'engine_model_families.json'),
    files,
    details: per,
    code: '',
  }
}