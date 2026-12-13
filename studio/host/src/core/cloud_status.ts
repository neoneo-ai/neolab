/**
 * 云端素材根状态（`/studio/info` 的 `cloud` 一格）：Python 参照实现 `cloud.py`
 * 的 `status_payload` 最小移植 —— 只读本地缓存与配置，**不打云端**。
 * 云端取件 / 同步那几条重 I/O 腿是批次 5 的事，这里只保证状态面逐键同形。
 */
import fs from 'node:fs'
import path from 'node:path'
import * as fsutil from './fsutil.ts'
import * as paths from './paths.ts'

const INDEX_FILENAME = 'index.json'
const INDEX_CACHE_NAME = '_index.json'
// 主索引里这两个名字是发布产物（缩略图 / 预览），不是一棵可导航的目录。
const ARTIFACT_DIRS = new Set(['thumbnails', 'previews'])

export const DEFAULT_CONFIG: Record<string, unknown> = {
  enabled: true,
  index_url: 'https://mediai.oss-cn-hangzhou.aliyuncs.com/neo/presets/index.json',
  base_url: 'https://mediai.oss-cn-hangzhou.aliyuncs.com/neo/presets',
  sync_interval_hours: 24,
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

function baseUrl(cfg: Record<string, unknown>): string {
  return String(cfg.base_url || DEFAULT_CONFIG.base_url).replace(/\/+$/, '')
}

export function indexCachePath(): string {
  return path.join(paths.cloudDir(), INDEX_CACHE_NAME)
}

/** 本地那份主索引：读不到给 null（离线且从没同步过）。 */
function mainIndexCached(): Record<string, unknown> | null {
  return fsutil.readJson(indexCachePath(), 'cloud index')
}

function dirEntry(index: Record<string, unknown> | null, name: string): Record<string, unknown> {
  const directories = ((index ?? {}).directories ?? {}) as Record<string, unknown>
  const entry = directories[name]
  return entry !== null && typeof entry === 'object' && !Array.isArray(entry)
    ? (entry as Record<string, unknown>)
    : {}
}

/** 主索引里的可导航目录名：排除 `_root`、内嵌索引条目与发布产物目录。 */
function dirsOf(index: Record<string, unknown> | null): string[] {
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
function dirCount(index: Record<string, unknown> | null, name: string): number {
  const entry = dirEntry(index, name)
  if ('count' in entry) return fsutil.num(entry.count, 0)
  const items = entry.items
  return Array.isArray(items) ? items.length : 0
}

/** 一个云端目录的本地落点；索引里的名字带穿越段就跳过（参照实现显式拒，这里不炸状态面）。 */
function dirCacheDir(name: string): string | null {
  const clean = String(name ?? '').replace(/\\/g, '/').replace(/^\/+|\/+$/g, '')
  if (!clean || clean.includes('..') || path.isAbsolute(clean)) return null
  const base = path.join(paths.cloudDir(), clean)
  fs.mkdirSync(base, { recursive: true })
  return base
}

/** 云端根的状态：启没启用、缓存了没有、缓存了哪些目录与几份文件。不打云端。 */
export function cloudStatusPayload(): Record<string, unknown> {
  const cfg = cloudConfig()
  const cached = mainIndexCached()
  const dirs = dirsOf(cached)
  const cachedDirs: string[] = []
  for (const name of dirs) {
    const base = dirCacheDir(name)
    if (base !== null && fs.existsSync(path.join(base, INDEX_FILENAME))
      && fs.statSync(path.join(base, INDEX_FILENAME)).isFile()) {
      cachedDirs.push(name)
    }
  }
  let filesCached = 0
  for (const name of cachedDirs) {
    const base = dirCacheDir(name)
    if (base === null) continue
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