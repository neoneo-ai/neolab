/**
 * 云端素材根：Python 参照实现 `cloud.py` 的读侧移植 + 状态面。
 *
 * 批次 3 只取 prompts/词库要吃的那一份读侧（主索引缓存、目录索引、缩略图直链、
 * 已缓存原文件）；云端同步 / 下载 / 取件那几条重 I/O 腿是批次 5 的事，
 * 在这里一律不联网 —— 读侧只认已落盘缓存。
 */
import fs from 'node:fs'
import path from 'node:path'
import * as fsutil from './fsutil.ts'
import * as paths from './paths.ts'

const INDEX_FILENAME = 'index.json'
const INDEX_CACHE_NAME = '_index.json'
const THUMB_DIRNAME = '.thumb'
export const TAG_PROMPTS = 'prompts'
export const TAG_CHARACTER_SHEET = 'character-sheet'
// 主索引里这两个名字是发布产物（缩略图 / 预览），不是一棵可导航的目录。
const ARTIFACT_DIRS = new Set(['thumbnails', 'previews'])

export const DEFAULT_CONFIG: Record<string, unknown> = {
  enabled: true,
  index_url: 'https://mediai.oss-cn-hangzhou.aliyuncs.com/neo/presets/index.json',
  base_url: 'https://mediai.oss-cn-hangzhou.aliyuncs.com/neo/presets',
  sync_interval_hours: 24,
}

export class CloudError extends Error {
  readonly code: string
  constructor(code: string, message: string) {
    super(message)
    this.code = code
    this.name = 'CloudError'
  }
}

/** 云端配置：随包默认值 + `data/configs/oss_presets.json` 逐键覆盖。 */
export function cloudConfig(): Record<string, unknown> {
  const merged: Record<string, unknown> = { ...DEFAULT_CONFIG }
  const override = fsutil.readJson(path.join(paths.configsDir(), 'oss_presets.json'), 'oss') || {}
  for (const key of Object.keys(DEFAULT_CONFIG)) {
    if (key in override) merged[key] = override[key]
  }
  return merged
}

export function cloudDir(): string {
  const directory = paths.cloudDir()
  fs.mkdirSync(directory, { recursive: true })
  return directory
}

/**
 * root 内的相对路径（**不要求已存在**）：绝对路径 / 盘符 / `..` / 空段全在这一层挡掉。
 * `files.resolveIn` 只认已存在的文件，云端坐标在落盘之前就要算出落点 ——
 * 这一条是「形状安全」，那一条是「落点真实」，两道门都要过。
 */
export function inside(root: string, rel: unknown): string {
  const clean = String(rel ?? '').replace(/\\/g, '/').replace(/^\/+|\/+$/g, '')
  const parts = clean.split('/').filter((p) => p)
  if (!parts.length || clean.includes(':') || parts.some((p) => p === '.' || p === '..')) {
    throw new CloudError('cloud_path_forbidden', `云端坐标里的路径段不安全：${String(rel ?? '')}`)
  }
  const base = path.resolve(root)
  const target = path.resolve(base, ...parts)
  const isWin = process.platform === 'win32'
  const insideRoot = target === base
    || (isWin ? target.toLowerCase() : target).startsWith((isWin ? base.toLowerCase() : base) + path.sep)
  if (!insideRoot) {
    throw new CloudError('cloud_path_forbidden', `云端坐标越出缓存根：${String(rel ?? '')}`)
  }
  return target
}

export function indexCachePath(): string {
  return path.join(cloudDir(), INDEX_CACHE_NAME)
}

export function thumbCacheDir(): string {
  const directory = path.join(cloudDir(), THUMB_DIRNAME)
  fs.mkdirSync(directory, { recursive: true })
  return directory
}

/** 一个云端目录的本地落点：索引与下载来的原文件都在这层（`cloud/<目录>/`）。 */
export function dirCacheDir(name: string): string {
  const base = inside(cloudDir(), name)
  fs.mkdirSync(base, { recursive: true })
  return base
}

export function dirIndexPath(name: string): string {
  return path.join(dirCacheDir(name), INDEX_FILENAME)
}

/** 本地那份主索引：读不到给 null（离线且从没同步过）。 */
export function mainIndexCached(): Record<string, unknown> | null {
  return fsutil.readJson(indexCachePath(), 'cloud index')
}

export function dirEntry(index: Record<string, unknown> | null, name: string): Record<string, unknown> {
  const directories = ((index ?? {}).directories ?? {}) as Record<string, unknown>
  const entry = directories[name]
  return entry !== null && typeof entry === 'object' && !Array.isArray(entry)
    ? (entry as Record<string, unknown>)
    : {}
}

/** 主索引里的可导航目录名：排除 `_root`、内嵌索引条目与发布产物目录。 */
export function dirsOf(index: Record<string, unknown> | null): string[] {
  const out: string[] = []
  const directories = ((index ?? {}).directories ?? {}) as Record<string, unknown>
  for (const name of Object.keys(directories)) {
    const item = String(name || '')
    if (!item || item === '_root' || item.endsWith('/index.json') || ARTIFACT_DIRS.has(item)) continue
    out.push(item)
  }
  return out
}

/** 目录计数：v2 主索引声明 `count`，旧版索引数 `items`。 */
export function dirCount(index: Record<string, unknown> | null, name: string): number {
  const entry = dirEntry(index, name)
  if ('count' in entry) return fsutil.num(entry.count, 0)
  const items = entry.items
  return Array.isArray(items) ? items.length : 0
}

export function dirTags(index: Record<string, unknown> | null, name: string): string[] {
  const raw = dirEntry(index, name).tags
  if (!Array.isArray(raw)) return []
  const out: string[] = []
  for (const tag of raw) {
    const low = String(tag ?? '').trim().toLowerCase()
    if (low && !out.includes(low)) out.push(low)
  }
  return out
}

export function itemsOf(dirData: Record<string, unknown> | null): Array<Record<string, unknown>> {
  const raw = (dirData ?? {}).items
  return (Array.isArray(raw) ? raw : []).filter(
    (item): item is Record<string, unknown> => item !== null && typeof item === 'object' && !Array.isArray(item),
  )
}

/** 已缓存的原文件：没缓存或坐标不安全都给 null（不触发下载，读侧自己决定）。 */
export function cachedFile(name: string, filename: string): string | null {
  let target: string
  try {
    target = inside(cloudDir(), `${name}/${filename}`)
  } catch {
    return null
  }
  try {
    return fs.statSync(target).isFile() ? target : null
  } catch {
    return null
  }
}

/** 目录索引里的那一条（要 `thumbnail` / `preview` 这些云端相对路径时用）。 */
export function findItem(name: string, filename: string): Record<string, unknown> {
  const cached = fsutil.readJson(dirIndexPath(name), 'cloud dir index') || {}
  for (const item of itemsOf(cached)) {
    if (String(item.filename ?? '') === filename) return item
  }
  throw new CloudError('cloud_item_unknown', `云端目录索引里没有这一条：${name}/${filename}`)
}

/** Python urllib.parse.quote 的忠实口径：字母数字与 `_.-~` 加 safe 不转义，其余百分号编码。 */
export function pyQuote(text: string, safe = ''): string {
  let out = ''
  for (const ch of String(text ?? '')) {
    if (/[A-Za-z0-9_.\-~]/.test(ch) || safe.includes(ch)) out += ch
    else out += encodeURIComponent(ch)
  }
  return out
}

/** 云端缩略图直链：走云端素材端点的 `mode=thumb` + `thumb=`，前端从此不碰云端地址。 */
export function thumbUrl(thumbRel: string, rev: string, token = ''): string {
  return `/studio/media/asset?mode=thumb&root=cloud&thumb=${pyQuote(String(thumbRel).replace(/\\/g, '/'), '~')}`
    + (rev ? `&rev=${pyQuote(rev)}` : '')
    + (token ? `&neo_token=${pyQuote(token)}` : '')
}

function baseUrl(cfg: Record<string, unknown>): string {
  return String(cfg.base_url || DEFAULT_CONFIG.base_url).replace(/\/+$/, '')
}

/** 云端根的状态：启没启用、缓存了没有、缓存了哪些目录与几份文件。不打云端。 */
export function cloudStatusPayload(): Record<string, unknown> {
  const cfg = cloudConfig()
  const cached = mainIndexCached()
  const dirs = dirsOf(cached)
  const cachedDirs: string[] = []
  for (const name of dirs) {
    const base = dirCacheDir(name)
    if (fs.existsSync(path.join(base, INDEX_FILENAME))
      && fs.statSync(path.join(base, INDEX_FILENAME)).isFile()) {
      cachedDirs.push(name)
    }
  }
  let filesCached = 0
  for (const name of cachedDirs) {
    const base = dirCacheDir(name)
    try {
      for (const entry of fs.readdirSync(base)) {
        if (entry !== INDEX_FILENAME && fs.statSync(path.join(base, entry)).isFile()) filesCached += 1
      }
    } catch {
      /* 读不动的目录不计数，不炸状态面 */
    }
  }
  return {
    enabled: Boolean(cfg.enabled),
    index_url: String(cfg.index_url || ''),
    base_url: baseUrl(cfg),
    index_cached: Boolean(cached),
    index_path: indexCachePath(),
    generated_at: String((cached || {}).generated_at || ''),
    dirs: dirs.length,
    dirs_cached: cachedDirs.length,
    files_cached: filesCached,
    items_total: dirs.reduce((sum, name) => sum + dirCount(cached, name), 0),
    cache_dir: paths.cloudDir(),
    sync_interval_hours: fsutil.num(cfg.sync_interval_hours, 24),
  }
}