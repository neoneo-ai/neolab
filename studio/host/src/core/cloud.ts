/**
 * 云端素材根：Python 参照实现 `cloud.py` 的读侧移植 + 状态面。
 *
 * 批次 3 只取 prompts/词库要吃的那一份读侧（主索引缓存、目录索引、缩略图直链、
 * 已缓存原文件）；云端同步 / 下载 / 取件那几条重 I/O 腿是批次 5 的事，
 * 在这里一律不联网 —— 读侧只认已落盘缓存。
 */
import fs from 'node:fs'
import path from 'node:path'
import crypto from 'node:crypto'
import * as files from './files.ts'
import * as fsutil from './fsutil.ts'
import * as paths from './paths.ts'

const INDEX_FILENAME = 'index.json'
const INDEX_CACHE_NAME = '_index.json'
const THUMB_DIRNAME = '.thumb'
const PREVIEW_DIRNAME = '.preview'
export const TAG_PROMPTS = 'prompts'
export const TAG_CHARACTER_SHEET = 'character-sheet'
export const LIST_LIMIT_MAX = 500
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

// ---------------- 读侧辅助（批次 4：media / prompt_mirror 吃这一份，全部不联网） ----------------

export function revOf(entry: Record<string, unknown>): string {
  return String(entry.rev ?? entry.generated_at ?? '')
}

/** `rev`（ISO 串）→ epoch 秒：认不出给 0（卡片不显示时间，不编一个）。
 *  Date.parse 对 ISO 全家族（含 Z 后缀与无偏移量两种）的认法与 fromisoformat 同口径：
 *  无偏移量按本地时区、Z 按 UTC —— Python 的 naive timestamp() 也是本地时区。 */
export function revStamp(rev: unknown): number {
  const text = String(rev ?? '').trim()
  if (!text) return 0
  const parsed = Date.parse(text)
  if (!Number.isFinite(parsed)) return 0
  return Math.trunc(parsed / 1000)
}

/** 云端相对路径 → 可取地址：中文与空格按 OSS 的口径转义，目录分隔符留着。 */
export function urlFor(cfg: Record<string, unknown>, rel: unknown): string {
  const clean = String(rel ?? '').replace(/\\/g, '/').replace(/^\/+/, '')
  return `${baseUrl(cfg)}/${pyQuote(clean, '/~')}`
}

export function previewCacheDir(): string {
  const directory = path.join(cloudDir(), PREVIEW_DIRNAME)
  fs.mkdirSync(directory, { recursive: true })
  return directory
}

/** 缩略图缓存落点：键含云端缩略图路径与目录 `rev`，云端重发过的目录自然是新键。 */
export function thumbPath(thumbRel: string, rev: string): string {
  const raw = `${thumbRel}|${rev}`
  return path.join(thumbCacheDir(), `${crypto.createHash('sha1').update(raw, 'utf8').digest('hex').slice(0, 24)}.jpg`)
}

/** 预览小片的缓存落点：与 thumbPath 同一口径。 */
export function previewPath(previewRel: string, rev: string): string {
  const raw = `${previewRel}|${rev}`
  return path.join(previewCacheDir(), `${crypto.createHash('sha1').update(raw, 'utf8').digest('hex').slice(0, 24)}.mp4`)
}

/** 已缓存的云端预览小片：没缓存给 None（不触发下载，读侧自己决定要不要联网）。 */
export function cachedPreview(previewRel: string, rev = ''): string | null {
  const cache = previewPath(previewRel, rev)
  try {
    return fs.statSync(cache).isFile() ? cache : null
  } catch {
    return null
  }
}

export function thumbOkExt(ext: string): boolean {
  return fsutil.THUMB_OK_EXT.has(ext)
}

/** 云端 `type` 优先；认不出按扩展名落回本地那套归类（两边归类本就同源）。 */
export function itemKind(item: Record<string, unknown>): string {
  const declared = String(item.type ?? '').trim().toLowerCase()
  if (declared === 'image' || declared === 'video' || declared === 'audio' || declared === 'text') {
    return declared
  }
  return fsutil.kindOf(path.extname(String(item.filename ?? '')).toLowerCase())
}

/**
 * 目录索引里的一条 → 素材行（与本地根那条同形状，直链由 media 层补）。
 * `w`/`h` 给 0：云端索引没有像素，前端按默认比例铺卡，取到本地后才有真值。
 */
export function itemRow(name: string, item: Record<string, unknown>): Record<string, unknown> {
  const filename = String(item.filename ?? '')
  const ext = path.extname(filename).toLowerCase()
  return {
    id: `cloud/${name}/${filename}`,
    name: `${name}/${filename}`,
    basename: filename,
    kind: itemKind(item),
    ext,
    size: Math.trunc(fsutil.num(item.size, 0)),
    modified: Math.trunc(fsutil.num(item.mtime, 0)),
    w: 0,
    h: 0,
    thumb_ok: thumbOkExt(ext),
    has_text: Boolean(String(item.txt_content ?? '')),
    // 发布侧压好预览的才铺预览位：没压的卡片落静封面，不给它留一发注定 404 的请求
    has_preview: Boolean(String(item.preview ?? '')),
    cached: cachedFile(name, filename) !== null,
  }
}

/** 一层云端清单：云端只有一层目录；条目按 mtime 倒序，分页。 */
export function listCloud(name: string, data: Record<string, unknown> | null, limit: number, offset: number, kind = ''): Record<string, unknown> {
  let rows = itemsOf(data).map((item) => itemRow(name, item))
  rows = rows.filter((row) => row.basename)
  if (kind) rows = rows.filter((row) => row.kind === kind)
  rows.sort((a, b) => (b.modified as number) - (a.modified as number))
  const clampedLimit = Math.max(0, Math.min(limit, LIST_LIMIT_MAX))
  const clampedOffset = Math.max(0, offset)
  return {
    id: `cloud/${name}`,
    root: 'cloud',
    path: dirCacheDir(name),
    dirs: [],
    total: rows.length,
    offset: clampedOffset,
    limit: clampedLimit,
    items: rows.slice(clampedOffset, clampedOffset + clampedLimit),
    truncated: clampedOffset + clampedLimit < rows.length,
  }
}

/** 云端根那一层：目录卡（计数 / 封面 / 标签 / 本地缓存没缓存），根下没有散文件。 */
export function rootDirsPayload(index: Record<string, unknown>, token = ''): Record<string, unknown> {
  const dirs: Array<Record<string, unknown>> = []
  for (const name of dirsOf(index)) {
    const entry = dirEntry(index, name)
    const rev = revOf(entry)
    let cover = ''
    let coverUrl = ''
    const covers = Array.isArray(entry.covers) ? entry.covers : []
    for (const item of covers) {
      const filename = item !== null && typeof item === 'object'
        ? String((item as Record<string, unknown>).filename ?? '')
        : ''
      if (!filename) continue
      cover = `cloud/${name}/${filename}`
      const thumbRel = String((item as Record<string, unknown>).thumbnail ?? '')
      if (thumbRel) coverUrl = thumbUrl(thumbRel, rev, token)
      break
    }
    dirs.push({
      id: `cloud/${name}`,
      name,
      kind: 'dir',
      count: dirCount(index, name),
      modified: revStamp(rev),
      cover,
      cover_url: coverUrl,
      tags: dirTags(index, name),
      rev,
      cached: isFile(dirIndexPath(name)),
    })
  }
  return {
    id: 'cloud', root: 'cloud', path: cloudDir(),
    dirs, total: 0, offset: 0, limit: 0,
    items: [], truncated: false,
  }
}

/** 正文取自**手上那份目录索引**：调用方刚 dirIndex 完就用这一条。 */
export function itemTextIn(data: Record<string, unknown> | null, name: string, filename: string): string {
  for (const item of itemsOf(data)) {
    if (String(item.filename ?? '') === filename) return String(item.txt_content ?? '')
  }
  throw new CloudError('cloud_item_unknown', `云端目录索引里没有这一条：${name}/${filename}`)
}

function isFile(p: string): boolean {
  try {
    return fs.statSync(p).isFile()
  } catch {
    return false
  }
}

export interface ErrorShape {
  status: number
  payload: Record<string, unknown>
}

/**
 * 云端/文件层错误 → 响应形状：状态码在这里定一次，调用方不再各自映射。
 * 兜底分支的异常类名是 Node 的（Error / TypeError），不是 Python 的类名 —— 只影响文案一格。
 */
export function errorShape(exc: unknown): ErrorShape {
  const fail = (text: string, status: number, code: string): ErrorShape => ({
    status, payload: { success: false, code, error: text },
  })
  if (exc instanceof CloudError) {
    const status = {
      cloud_dir_unknown: 404, cloud_item_unknown: 404,
      cloud_offline: 503, cloud_disabled: 503,
      cloud_path_forbidden: 403,
      cloud_download_failed: 502, cloud_download_status: 502,
      cloud_download_too_large: 413,
      cloud_index_status: 502, cloud_index_invalid: 502,
    }[exc.code] ?? 400
    return fail(exc.message, status, exc.code)
  }
  if (exc instanceof files.FileError) {
    const status = { file_not_found: 404, path_forbidden: 403 }[exc.code] ?? 400
    return fail(exc.message, status, exc.code)
  }
  return fail(`云端素材读取失败：${exc instanceof Error ? exc.constructor.name : 'Error'}: ${String(exc)}`, 500, 'cloud_read_failed')
}

// ---------------- 网络腿（批次 5 接真取件） ----------------
//
// 参照实现的口径：索引按需缓存（新鲜度只记进程内）、文件按需单发下载、
// 云端挂了回落缓存、连缓存都没有才显式报错 —— 不空转，也不假装「暂无数据」。
// 下载一律 `.tmp` 落全再换名，半份文件不会留在缓存根里。

export const INDEX_TIMEOUT = 30
export const FILE_TIMEOUT = 180
export const FILE_BYTES_MAX = 200 * 1024 * 1024

/** 进程内的主索引新鲜度：缓存文件是跨重启的底座，这一层只挡「同一会话里反复打云端」。 */
const cloudState: { fetchedAt: number; index: Record<string, unknown> | null } = { fetchedAt: 0, index: null }

/** 清进程内新鲜度（测试与强制刷新用）。 */
export function resetCloudState(): void {
  cloudState.fetchedAt = 0
  cloudState.index = null
}

/** 一发 GET JSON：非 200 与坏 JSON 都显式报码（参照实现 _fetch_json 同口径）。 */
async function fetchJson(url: string, timeoutSec = INDEX_TIMEOUT): Promise<Record<string, unknown>> {
  let res: Response
  try {
    res = await fetch(url, { signal: AbortSignal.timeout(timeoutSec * 1000) })
  } catch (exc) {
    throw new CloudError('cloud_offline', `云端索引取不到：${String(exc)}`)
  }
  if (res.status !== 200) {
    throw new CloudError('cloud_index_status', `云端索引返回 HTTP ${res.status}`)
  }
  let data: unknown
  try {
    data = JSON.parse(await res.text())
  } catch (exc) {
    throw new CloudError('cloud_index_invalid', `云端索引不是 JSON：${String(exc)}`)
  }
  if (data === null || typeof data !== 'object' || Array.isArray(data)) {
    throw new CloudError('cloud_index_invalid', '云端索引顶层不是对象')
  }
  return data as Record<string, unknown>
}

/**
 * 单文件原子下载：`.tmp` 落全再换名，体积封顶 200MB（超了当场收摊）。
 * 流式落盘不整份进内存 —— 预览小片与素体都不是小文件。
 */
async function fetchFile(url: string, dest: string, timeoutSec = FILE_TIMEOUT): Promise<string> {
  fs.mkdirSync(path.dirname(dest), { recursive: true })
  const tmp = `${dest}.tmp`
  try {
    const res = await fetch(url, { signal: AbortSignal.timeout(timeoutSec * 1000) })
    if (res.status !== 200) {
      throw new CloudError('cloud_download_status', `云端文件返回 HTTP ${res.status}`)
    }
    if (!res.body) throw new CloudError('cloud_download_failed', '云端文件没有响应体')
    const { Readable } = await import('node:stream')
    const { Transform } = await import('node:stream')
    const { pipeline } = await import('node:stream/promises')
    let got = 0
    const counter = new Transform({
      transform(chunk: Buffer, _enc, cb) {
        got += chunk.length
        if (got > FILE_BYTES_MAX) {
          cb(new CloudError('cloud_download_too_large',
            `云端文件超过 ${FILE_BYTES_MAX / (1024 * 1024)}MB 上限`))
          return
        }
        cb(null, chunk)
      },
    })
    await pipeline(Readable.fromWeb(res.body as import('node:stream/web').ReadableStream), counter,
      fs.createWriteStream(tmp))
    fs.renameSync(tmp, dest)
  } catch (exc) {
    try {
      fs.unlinkSync(tmp)
    } catch {
      /* tmp 本来就不在 */
    }
    throw exc
  }
  return dest
}

/**
 * 主索引：新鲜期内存 → 打云端 → 云端挂了回落缓存 → 没缓存才显式报错。
 * 新鲜度只记进程内（sync_interval_hours）：重启后第一发请求会打云端（主索引 9KB），
 * 打不动就用缓存那份，缓存也没有就是 cloud_offline。
 */
export async function mainIndex(force = false): Promise<Record<string, unknown>> {
  const cfg = cloudConfig()
  if (!cfg.enabled || !cfg.index_url) {
    throw new CloudError('cloud_disabled', '云端素材根未启用（configs/oss_presets.json）')
  }
  const windowSec = fsutil.num(cfg.sync_interval_hours, 24) * 3600
  if (!force && cloudState.index !== null
    && (Date.now() / 1000 - cloudState.fetchedAt) < windowSec) {
    return cloudState.index
  }
  try {
    const index = await fetchJson(String(cfg.index_url))
    fsutil.writeJsonAtomic(indexCachePath(), index)
    cloudState.index = index
    cloudState.fetchedAt = Date.now() / 1000
    return index
  } catch (exc) {
    const cached = mainIndexCached()
    if (!cached) {
      throw new CloudError('cloud_offline', `云端索引取不到且本地无缓存：${String(exc)}`)
    }
    console.warn(`[cloud] index fetch failed, falling back to cache: ${String(exc)}`)
    cloudState.index = cached
    cloudState.fetchedAt = Date.now() / 1000
    return cached
  }
}

/** 目录索引：缓存里那份的 rev 与主索引一致就用缓存，不一致才重取；取不到回落缓存。 */
export async function dirIndex(name: string, force = false): Promise<Record<string, unknown>> {
  const cfg = cloudConfig()
  const index = await mainIndex()
  const entry = dirEntry(index, name)
  if (!Object.keys(entry).length) {
    throw new CloudError('cloud_dir_unknown', `云端没有这个目录：${name}`)
  }
  const cached = fsutil.readJson(dirIndexPath(name), 'cloud dir index')
  const rev = revOf(entry)
  if (cached && !force && rev && String(cached.rev ?? '') === rev) {
    return cached
  }
  const target = String(entry.index ?? `${name}/${INDEX_FILENAME}`)
  try {
    const data = await fetchJson(urlFor(cfg, target))
    data.rev = rev
    if (!('name' in data)) data.name = name
    fsutil.writeJsonAtomic(dirIndexPath(name), data)
    return data
  } catch (exc) {
    if (!cached) {
      throw new CloudError('cloud_offline', `云端目录索引取不到且本地无缓存：${name}（${String(exc)}）`)
    }
    console.warn(`[cloud] dir index fetch failed for ${name}, falling back: ${String(exc)}`)
    return cached
  }
}

/** 把一份云端原文件取到本地缓存（已缓存直接给）；落点走 inside 挡穿越。 */
export async function ensureFile(name: string, filename: string): Promise<string> {
  const cfg = cloudConfig()
  const hit = cachedFile(name, filename)
  if (hit) return hit
  const dest = inside(cloudDir(), `${name}/${filename}`)
  try {
    await fetchFile(urlFor(cfg, `${name}/${filename}`), dest)
  } catch (exc) {
    throw new CloudError('cloud_download_failed', `云端文件下载失败：${String(exc)}`)
  }
  return dest
}

/** 把一份云端缩略图取到本地缓存（已缓存直接给）。 */
export async function ensureThumb(thumbRel: string, rev = ''): Promise<string> {
  const cfg = cloudConfig()
  const cache = thumbPath(thumbRel, rev)
  if (isFile(cache)) return cache
  try {
    await fetchFile(urlFor(cfg, thumbRel), cache)
  } catch (exc) {
    throw new CloudError('cloud_download_failed', `云端缩略图下载失败：${String(exc)}`)
  }
  return cache
}

/**
 * 把一份云端预览小片取到本地缓存（已缓存直接给）。
 * 云端关了就不联网：显式说未启用（与 mainIndex 同一口径），不拿默认 base_url 去撞公网。
 */
export async function ensurePreview(previewRel: string, rev = ''): Promise<string> {
  const cache = previewPath(previewRel, rev)
  if (isFile(cache)) return cache
  const cfg = cloudConfig()
  if (!cfg.enabled) {
    throw new CloudError('cloud_disabled', '云端素材根未启用（configs/oss_presets.json）')
  }
  try {
    await fetchFile(urlFor(cfg, previewRel), cache)
  } catch (exc) {
    throw new CloudError('cloud_download_failed', `云端预览下载失败：${String(exc)}`)
  }
  return cache
}