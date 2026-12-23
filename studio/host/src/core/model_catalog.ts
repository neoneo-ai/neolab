/**
 * 缺口清单：Python 参照实现 `model_catalog.py` 的逐条移植。
 *
 * 数据真源在引擎侧（monorepo `engine/src/neolab/core/catalog/models.json`，v2）：
 * 清单路径经 `paths.engineSrcRoot()` 解析（环境变量 > 设置键 > 随包探测 > 本机默认）。
 * 引擎仓库不在位时 `loadCatalog` 显式报 `catalog_missing`，缺口面板说「清单不可用」，
 * 不拿旧数据糊弄。
 *
 * 口径要点：
 * - 家族 id 吃内核（`krea2` / `qwen21` / `z_image` / `moss` / `minimax_h3`）；
 * - 目录是模型根下的相对目录；双源照参考端：同一 repo/path 在 ModelScope 与
 *   HuggingFace 各解析一次，`path` 为空 = 整仓浏览，不编造具体文件 URL；
 * - 命中判据吃文件名 + 目录两条，家族闸门吃 `family` 或 `engine_family` 任一对上；
 * - 清洗与引擎 `neolab.core.catalog` 同源：sha256（64 位小写十六进制，形状不对置空）
 *   与 size_bytes 照引擎口径透传；source 兼容字符串与列表（合源展开成逐源条目）。
 */
import fs from 'node:fs'
import path from 'node:path'
import * as paths from './paths.ts'
import { pyRound } from './sysinfo.ts'

export const CATALOG_FILENAME = 'models.json'
export const REQUIRED_KEYS = ['id', 'family', 'role', 'kind', 'category', 'files', 'sources']
export const GROUPS = ['core', 'extra']
export const SOURCES = ['modelscope', 'huggingface']
const SHA256_RE = /^[0-9a-f]{64}$/

/** 只读缺口清单 = 引擎侧随包件（真源）：`<引擎仓库>/src/neolab/core/catalog/models.json`。 */
export function catalogPath(): string {
  return path.join(paths.engineSrcRoot(), 'neolab', 'core', 'catalog', CATALOG_FILENAME)
}

function norm(value: unknown): string {
  return String(value ?? '').replace(/\\/g, '/').trim().replace(/^\/+|\/+$/g, '').toLowerCase()
}

function text(value: unknown, limit = 200): string {
  return String(value ?? '').trim().slice(0, limit)
}

function names(raw: unknown): string[] {
  const out: string[] = []
  for (const value of Array.isArray(raw) ? raw : []) {
    const name = text(value, 200)
    if (name && !out.includes(name)) out.push(name)
  }
  return out
}

/** `source` 兼容两形：字符串 = 单源；列表 = 同内容镜像合源（照引擎 catalog 同口径）。 */
function sourceNames(raw: unknown): string[] {
  const list = typeof raw === 'string' ? [raw] : (Array.isArray(raw) ? raw : [])
  const out: string[] = []
  for (const value of list) {
    const name = text(value, 24).toLowerCase()
    if (SOURCES.includes(name) && !out.includes(name)) out.push(name)
  }
  return out
}

export interface CatalogSource {
  source: string
  repo: string
  path: string
  sha256: string
  size_bytes: number
  dest_name: string
  url_path?: string
}

function sources(raw: unknown): CatalogSource[] {
  const out: CatalogSource[] = []
  for (const entry of Array.isArray(raw) ? raw : []) {
    if (entry === null || typeof entry !== 'object' || Array.isArray(entry)) continue
    const item = entry as Record<string, unknown>
    const list = sourceNames(item.source)
    const repo = norm(item.repo)
    if (!list.length || !repo) continue
    // 校验字段照引擎 catalog 同口径透传：sha256 形状不对置空，size_bytes 钳到非负
    const digest = text(item.sha256, 64).toLowerCase()
    let sizeBytes = 0
    const rawSize = item.size_bytes
    const parsed = typeof rawSize === 'number' ? rawSize
      : typeof rawSize === 'string' && /^[+-]?\d+$/.test(rawSize.trim()) ? parseInt(rawSize.trim(), 10)
        : NaN
    if (Number.isFinite(parsed)) sizeBytes = Math.trunc(parsed)
    const rawPath = text(item.path, 200).replace(/\\/g, '/').replace(/^\/+|\/+$/g, '')
    const normalizedPath = norm(item.path)
    for (const source of list) {
      const row: CatalogSource = {
        source,
        repo,
        path: normalizedPath,
        sha256: SHA256_RE.test(digest) ? digest : '',
        size_bytes: Math.max(0, sizeBytes),
        dest_name: text(item.dest_name, 200),
      }
      if (rawPath !== normalizedPath) row.url_path = rawPath
      out.push(row)
    }
  }
  return out
}

export interface CatalogItem {
  id: string
  family: string
  role: string
  kind: string
  group: string
  required: boolean
  category: string
  files: string[]
  alt_files: string[]
  size_gb: number
  vram_gb: number
  note: string
  /** 推荐标识（清单可选字段，缺省 false）：UI 明账「这一族缺省档优先看它」；只是标识。 */
  recommended: boolean
  sources: CatalogSource[]
  /** 本地/标定产物（扫描合成条目，非下载源）：清单报在缺，取件面不碰它。 */
  local_only?: boolean
}

function cleanItem(raw: unknown, index: number, warnings: string[]): CatalogItem | null {
  if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) {
    warnings.push(`第 ${index} 条不是对象`)
    return null
  }
  const entry = raw as Record<string, unknown>
  const ident = text(entry.id, 96) || `#${index}`
  const missing = REQUIRED_KEYS.filter((key) => !entry[key])
  if (missing.length) {
    warnings.push(`${ident} 缺字段 ${missing.join(',')}`)
    return null
  }
  const files = names(entry.files)
  if (!files.length) {
    warnings.push(`${ident} 没有文件名`)
    return null
  }
  const group = text(entry.group, 12).toLowerCase()
  const sizeGb = Number(entry.size_gb ?? 0)
  const vramGb = Number(entry.vram_gb ?? 0)
  return {
    id: text(entry.id, 96),
    family: norm(entry.family),
    role: norm(entry.role),
    kind: text(entry.kind, 16).toLowerCase() || 'aux',
    group: GROUPS.includes(group) ? group : 'core',
    required: Boolean(entry.required ?? true),
    category: norm(entry.category),
    files,
    alt_files: names(entry.alt_files),
    size_gb: Number.isFinite(sizeGb) ? sizeGb : 0,
    vram_gb: Number.isFinite(vramGb) ? vramGb : 0,
    note: text(entry.note, 300),
    recommended: Boolean(entry.recommended ?? false),
    sources: sources(entry.sources),
  }
}

export interface CatalogPayload {
  success: boolean
  code: string
  path: string
  version: number
  items: CatalogItem[]
  families: string[]
  warnings: string[]
}

/**
 * 读引擎侧清单：坏条目跳过并登记 warnings；整份读不到显式报码 ——
 * 缺口面板要说「清单不可用」，不能装没缺口。
 */
export function loadCatalog(file?: string): CatalogPayload {
  const target = file ? path.resolve(file) : catalogPath()
  let raw: string
  try {
    raw = fs.readFileSync(target, 'utf8')
  } catch {
    return {
      success: false, code: 'catalog_missing', path: target, version: 0,
      items: [], families: [], warnings: [],
    }
  }
  let doc: unknown
  try {
    doc = JSON.parse(raw.charCodeAt(0) === 0xfeff ? raw.slice(1) : raw)
  } catch (exc) {
    return {
      success: false, code: 'catalog_unreadable', path: target, version: 0,
      items: [], families: [], warnings: [`SyntaxError: ${String(exc)}`],
    }
  }
  if (doc === null || typeof doc !== 'object' || Array.isArray(doc)) {
    return {
      success: false, code: 'catalog_unreadable', path: target, version: 0,
      items: [], families: [], warnings: ['TypeError: 顶层不是对象'],
    }
  }
  const body = doc as Record<string, unknown>
  const warnings: string[] = []
  const items: CatalogItem[] = []
  const seen = new Set<string>()
  const rawItems = Array.isArray(body.items) ? body.items : []
  rawItems.forEach((entry, index) => {
    const item = cleanItem(entry, index + 1, warnings)
    if (item === null) return
    if (seen.has(item.id)) {
      warnings.push(`${item.id} 重复`)
      return
    }
    seen.add(item.id)
    items.push(item)
  })
  const versionRaw = body.version
  const version = typeof versionRaw === 'number' && Number.isFinite(versionRaw)
    ? Math.trunc(versionRaw)
    : parseInt(String(versionRaw ?? '0'), 10) || 0
  return {
    success: true, code: '', path: target, version, items,
    families: [...new Set(items.map((item) => item.family))].sort(),
    warnings,
  }
}

/** 引擎签名那一枚家族名：`n/a` / `unsupported(...)` / `unknown (...)` 一律空串。 */
function rowEngineFamily(row: Record<string, unknown>): string {
  const value = norm(row.engine_family)
  if (!value || value.startsWith('unsupported') || value === 'n/a' || value === 'na' || value === 'unknown') {
    return ''
  }
  return value.split('(', 1)[0].trim()
}

export interface MatchedRow {
  rel: string
  path: string
  name: string
  size_gb: number
  matched: 'exact' | 'alt'
  quant_form: string
  family_source: string
}

/**
 * 这一条在本机清单里的那一发：文件名对（正选或备选）+ 目录对 + 家族闸门对。
 * 命中多发时取**最大的一发**：缺口面板要说的是「本机在用的那一发」。
 */
export function matchItem(item: CatalogItem, rows: Array<Record<string, unknown>>): MatchedRow | null {
  const nameSet = new Set([...item.files, ...item.alt_files].map((name) => name.toLowerCase()))
  const category = norm(item.category)
  const want = norm(item.family)
  let best: MatchedRow | null = null
  for (const row of rows) {
    const name = String(row.name ?? '').toLowerCase()
    if (!nameSet.has(name)) continue
    if (category && norm(row.dir) !== category) continue
    if (want !== norm(row.family) && want !== rowEngineFamily(row)) continue
    const sizeGb = Number(row.size_gb ?? 0)
    const cand: MatchedRow = {
      rel: String(row.rel ?? '').replace(/\\/g, '/'), // 原样大小写：下载中心要按它落目标路径
      path: String(row.path ?? ''),
      name: String(row.name ?? ''),
      size_gb: Number.isFinite(sizeGb) ? sizeGb : 0,
      matched: name === item.files[0].toLowerCase() ? 'exact' : 'alt',
      quant_form: text(row.quant_form, 24),
      family_source: text(row.family_source, 24),
    }
    if (best === null || cand.size_gb > best.size_gb) best = cand
  }
  return best
}

export interface ScanEntry extends CatalogItem {
  present: boolean
  found: MatchedRow | null
  engine_family_ready: boolean
}

export interface ScanPayload {
  success: boolean
  code: string
  path: string | null
  version: number | null
  warnings: string[]
  model_root: string
  items: ScanEntry[]
  families: Array<Record<string, unknown>>
  missing_total: number
  required_missing: number
  missing_gb: number
  family_of_item: Record<string, string>
}

/** 加速依赖里的无源件（Plato donor key）：标定产物、没有公开下载源，扫描按 manifest
 *  能力位合成进清单 —— 清单报在缺，取件面不碰（local_only）。出厂默认 LoRA 有上游源
 *  （HF Pika-Labs 发布件），走目录真条目（files/alt_files 两发名），不再合成。 */
function syntheticDeps(
  families: Record<string, unknown> | null | undefined, rows: Array<Record<string, unknown>>,
): ScanEntry[] {
  if (families === null || families === undefined) return []
  const out: ScanEntry[] = []
  for (const [family, raw] of Object.entries(families)) {
    if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) continue
    const fam = raw as Record<string, unknown>
    const caps = (fam.capabilities ?? {}) as Record<string, unknown>
    if (caps.plato_keys) {
      const hits = rows.filter((r) => String(r.role ?? '') === 'plato_keys' && String(r.dir ?? '') === 'plato_keys'
        && /\.safetensors$/i.test(String(r.name ?? '')))
      out.push({
        id: `${family}/plato_key`, family, role: 'plato_keys', kind: 'key', group: 'extra',
        required: false, recommended: false, category: 'plato_keys', files: [], alt_files: [],
        size_gb: 0, vram_gb: 0,
        note: 'Plato Keys donor key（标定产物 tools/calibrate_plato_key.py、非下载源）：缺了本机没有 donor 投影',
        sources: [], local_only: true,
        present: hits.length > 0,
        found: hits.length === 0 ? null : {
          rel: String(hits[0].rel ?? ''), path: String(hits[0].path ?? ''), name: String(hits[0].name ?? ''),
          size_gb: Number(hits[0].size_gb ?? 0), matched: 'exact',
          quant_form: text(hits[0].quant_form, 24), family_source: text(hits[0].family_source, 24),
        },
        engine_family_ready: false,
      })
    }
  }
  return out
}

/**
 * 缺口扫描：逐条在本机清单里找文件，按家族汇总缺几项 / 缺多少 GB / 必需项缺不缺。
 * `engine_family_ready` 是这一家在引擎家族表里有没有 —— 清单里有文件而内核不认这一家，
 * 缺口面板要说「内核不认这一家」，不能让用户去下载跑不起来的东西。
 * `families` 是 manifest 家族表（加速依赖合成要它）；没给就不合成（目录条目照旧）。
 */
export function scan(
  listing: Record<string, unknown> | null, catalog?: CatalogPayload | null,
  familySpecs?: Record<string, unknown> | null,
): ScanPayload {
  const cat = catalog ?? loadCatalog()
  const rows = (Array.isArray((listing ?? {}).models) ? (listing as Record<string, unknown>).models : []) as Array<Record<string, unknown>>
  const engineFamilies = new Set(
    (Array.isArray((listing ?? {}).engine_families) ? (listing as Record<string, unknown>).engine_families as unknown[] : [])
      .map((f) => String(f).toLowerCase()),
  )
  const outItems: ScanEntry[] = [
    ...cat.items.map((item) => {
      const found = matchItem(item, rows)
      return {
        ...item,
        present: found !== null,
        found,
        engine_family_ready: engineFamilies.has(item.family),
      }
    }),
    ...syntheticDeps(familySpecs, rows),
  ]
  const byFamily = new Map<string, ScanEntry[]>()
  for (const entry of outItems) {
    const list = byFamily.get(entry.family) ?? []
    list.push(entry)
    byFamily.set(entry.family, list)
  }
  const families = [...byFamily.keys()].sort().map((family) => {
    const entries = byFamily.get(family) as ScanEntry[]
    const missing = entries.filter((e) => !e.present)
    const requiredMissing = missing.filter((e) => e.required)
    return {
      family,
      total: entries.length,
      missing: missing.length,
      required_missing: requiredMissing.length,
      missing_ids: missing.map((e) => e.id),
      missing_gb: pyRound(missing.reduce((sum, e) => sum + e.size_gb, 0), 2),
      max_vram_gb: Math.max(...(entries.length ? entries.map((e) => e.vram_gb) : [0])),
      blocking: requiredMissing.length > 0,
      engine_family_ready: entries.some((e) => e.engine_family_ready),
    }
  })
  const missingAll = outItems.filter((e) => !e.present)
  return {
    success: Boolean(cat.success),
    code: cat.code || '',
    path: cat.path ?? null,
    version: cat.version ?? null,
    warnings: [...(cat.warnings ?? [])],
    model_root: String((listing ?? {}).model_root ?? ''),
    items: outItems,
    families,
    missing_total: missingAll.length,
    required_missing: missingAll.filter((e) => e.required).length,
    missing_gb: pyRound(missingAll.reduce((sum, e) => sum + e.size_gb, 0), 2),
    family_of_item: Object.fromEntries(outItems.map((e) => [e.id, e.family])),
  }
}