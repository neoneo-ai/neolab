/**
 * 素材库：目录树 / 分页清单 / 单端点取文件 / 单条删除 / 取用为引擎素材。
 * Python 参照实现 `media.py` 的逐条移植。
 *
 * 浏览三棵固定根，加上用户自己挂进来的自定义根（M9g，`media_dirs`），只认一个坐标 `id`：
 *
 * | id 形状                | 落点              | 谁往里写            |
 * | ---------------------- | ----------------- | ------------------- |
 * | `gallery/<相对名>`     | `data/gallery/`   | 用户自己铺          |
 * | `output/<相对名>`      | `data/output/`    | 引擎出片            |
 * | `input/<相对名>`       | `data/input/`     | 上传与画布拖放      |
 * | `d-<10 hex>/<相对名>`  | 用户挂进来的目录   | 用户自己铺（M9g）    |
 *
 * 读侧只有一条取文件的口：`GET /studio/media/asset?id=&mode=thumb|file|text&w=`。
 * `mode` 必填，不给「默认是啥」留猜的机会。
 *
 * 四条口径：
 * 1. 根内相对名一律走 `files.resolveIn` —— 绝对路径 / 盘符 / `..` 全 403，不静默截断。
 * 2. 删除只有单条路由，且只删文件不删目录：三棵根里都是用户铺的东西。
 * 3. 隐藏目录（`.thumbs` 这类以 `.` 开头）不进树、不进清单、不当封面。
 * 4. **产物根只认媒体**（MEDIA_ONLY_ROOTS）：引擎的生成参数旁车（`.json`）、提示词旁车
 *    （`.txt`）与计时账本（`timings.jsonl`）都不算产物。
 *
 * 与参照实现的差异（记账）：
 * - 像素读法 Pillow → sharp；`Image.draft()` 那发 JPEG DCT 降采样由 libvips 管线自带；
 * - 清单 / 树 / 归类扫描是 async（sharp 读头是异步的；参照实现同步跑在事件循环里）；
 * - 云端网络腿（主索引 / 目录索引 / 下载）批次 5 才接：现在按「缓存为准」语义显式报错。
 */
import fs from 'node:fs'
import path from 'node:path'
import crypto from 'node:crypto'
import * as cloud from './cloud.ts'
import * as files from './files.ts'
import * as fsutil from './fsutil.ts'
import { imageSize as readImageSize, jpegThumbBuffer } from './imaging.ts'
import * as mediaDirs from './media_dirs.ts'
import * as paths from './paths.ts'
import * as preview from './preview.ts'
import * as uploads from './uploads.ts'

export const ROOTS: Record<string, () => string> = {
  gallery: paths.galleryDir,
  output: paths.outRoot,
  input: paths.inputRoot,
  cloud: cloud.cloudDir,
}
export const ROOT_LABELS: Record<string, string> = {
  gallery: '素材库',
  output: '产物',
  input: '输入素材',
  cloud: '云端素材',
}

export const THUMB_SIZE = 320
export const THUMB_SIZE_MAX = 1024
// 82 → 88：卡面 400 CSS px、内容宽 388，Windows 150%~175% 缩放要的是 ~580~680 设备像素。
export const THUMB_QUALITY = 88
export const LIST_LIMIT_MAX = 500
export const TREE_DEPTH_MAX = 4
export const TEXT_BYTES_MAX = 256 * 1024

export const THUMB_DIRNAME = '.thumbs'
export const MODES = ['thumb', 'file', 'text', 'preview', 'cover'] as const

// 素材 tab 的跨根虚拟目录卡（M9f 合并根）：一个 tab 看三样 —— 素材 / 输入 / 云端。
export const VIRTUAL_DIR_IDS = ['cloud', 'input'] as const

// 全库归类视图（M9f 虚拟维度）：标签只是看的一面，文件不搬、目录不建。
export const KIND_KEYS = ['image', 'video', 'audio', 'text'] as const
export const KIND_MAX_ITEMS = 400
export const KIND_WALK_DEPTH = 4
export const KIND_TAB_ROOTS: Record<string, readonly string[]> = {
  material: ['gallery', 'input', 'cloud'],
  output: ['output'],
}

// 只有媒体算素材的两棵根（整根一刀切）：cloud 的 `.txt` 是提示词旁车、`.json` 是目录索引；
// output 的 `.json` 是生成参数旁车、`timings.jsonl` 是计时账本。
export const MEDIA_ONLY_ROOTS = new Set(['cloud', 'output'])

// 旁车后缀一族：长后缀排在前面 —— `.rp.txt` 要在 `.txt` 之前被认掉。
export const SIDECAR_SUFFIXES = ['.rp.txt', '.rp-lang', '.txt', '.json']

export interface Entry {
  id: string
  name: string
  basename: string
  kind: string
  ext: string
  size: number
  modified: number
  w: number
  h: number
  thumb_ok: boolean
  url?: string
  src?: string
  preview_url?: string
  path?: string
  has_text?: boolean
  has_preview?: boolean
  cached?: boolean
}

/** 一条素材：id 是坐标，w/h/thumb_ok 是排版依据，直链由 handler 层补（要 token）。 */
export async function entry(root: string, filePath: string, rootId: string): Promise<Entry> {
  const st = fs.statSync(filePath)
  const ext = path.extname(filePath).toLowerCase()
  const rel = fsutil.relInside(root, filePath)
  const [w, h] = thumbOk(ext) ? await imageSize(filePath) : [0, 0]
  return {
    id: `${rootId}/${rel}`,
    name: rel,
    basename: path.basename(filePath),
    kind: kindOf(ext),
    ext,
    size: st.size,
    modified: fsutil.mtimeSeconds(st),
    w, h,
    thumb_ok: thumbOk(ext),
  }
}

/** 像素：只读文件头，不解码全图。键含 mtime 与体积 —— 文件换了自然是新键。 */
const SIZE_CACHE = new Map<string, [number, number]>()
const SIZE_CACHE_MAX = 512

export async function imageSize(filePath: string): Promise<[number, number]> {
  let st: fs.Stats
  try {
    st = fs.statSync(filePath)
  } catch {
    return [0, 0]
  }
  const key = `${filePath}:${st.mtimeMs}:${st.size}`
  const hit = SIZE_CACHE.get(key)
  if (hit) return hit
  const size = await readImageSize(filePath)
  if (SIZE_CACHE.size >= SIZE_CACHE_MAX) SIZE_CACHE.clear()
  SIZE_CACHE.set(key, size)
  return size
}

export function kindOf(ext: string): string {
  return fsutil.kindOf(ext)
}

/** 这一类出不出得了缩略图：只有图片出（svg/avif 不出，走原文件直链）。 */
export function thumbOk(ext: string): boolean {
  return fsutil.THUMB_OK_EXT.has(ext)
}

/** 根名 → 根目录，顺手建出来（空根是常态，不是错误）。不认识给 null。 */
export function rootDir(rootId: unknown): string | null {
  const getter = ROOTS[String(rootId ?? '')]
  if (getter === undefined) return mediaDirs.customDir(rootId)
  const directory = getter()
  fs.mkdirSync(directory, { recursive: true })
  return directory
}

/** 根名 → 根目录，没了就抛 `FileError`：调用点统一转成显式错误响应。 */
export function rootDirStrict(rootId: unknown): string {
  const directory = rootDir(rootId)
  if (directory === null) {
    throw new files.FileError('media_root_unknown',
      `这一条根不认得（摘掉了，或目录已不在盘上）：${String(rootId ?? '')}`)
  }
  return directory
}

function visibleDirs(directory: string): string[] {
  try {
    return fsutil.sortPaths(fs.readdirSync(directory, { withFileTypes: true })
      .filter((e) => e.isDirectory() && !e.name.startsWith('.'))
      .map((e) => path.join(directory, e.name)))
  } catch {
    return []
  }
}

function visibleFiles(directory: string): string[] {
  try {
    return fsutil.sortPaths(fs.readdirSync(directory, { withFileTypes: true })
      .filter((e) => e.isFile())
      .map((e) => path.join(directory, e.name)))
  } catch {
    return []
  }
}

export const MEDIA_EXT_ALL = new Set([...fsutil.IMAGE_EXT, ...fsutil.VIDEO_EXT, ...fsutil.AUDIO_EXT])

/** 旁车名去掉旁车后缀剩下的那一段：`x.rp.txt` → `x`、`x.txt` → `x`。 */
export function sidecarBase(name: string): string {
  const low = String(name ?? '').toLowerCase()
  for (const suffix of SIDECAR_SUFFIXES) {
    if (low.endsWith(suffix)) return String(name).slice(0, -suffix.length)
  }
  return String(name ?? '')
}

/**
 * 这一份是不是某张媒体带的旁车：后缀是旁车一族，且基名在同目录里有同名媒体。
 * `.rp-lang` 不在 TEXT_EXT 里（它是标记不是文本），单靠旧口径会被铺成一张素材卡。
 */
export function isSidecar(filePath: string, mediaStems: Set<string>): boolean {
  const suffix = path.extname(filePath).toLowerCase()
  const name = path.basename(filePath)
  if (!fsutil.TEXT_EXT.has(suffix) && !SIDECAR_SUFFIXES.includes(suffix)) return false
  return mediaStems.has(path.basename(name, path.extname(name)))
    || mediaStems.has(sidecarBase(name))
}

/**
 * 这一层里算「一条素材」的文件：可见（不点开头）+ 不是旁车与缓存（M9h）。
 * 清单、目录卡计数、归类 chip 计数三处共用这一条：口径只在这一处定。
 */
export function assetFiles(directory: string, rootId = ''): string[] {
  const visible = visibleFiles(directory)
  if (MEDIA_ONLY_ROOTS.has(rootId)) {
    return visible.filter((p) => MEDIA_EXT_ALL.has(path.extname(p).toLowerCase()))
  }
  const mediaStems = new Set(
    visible
      .filter((p) => MEDIA_EXT_ALL.has(path.extname(p).toLowerCase()))
      .map((p) => path.basename(p, path.extname(p))),
  )
  return visible.filter((p) => !isSidecar(p, mediaStems))
}

/** 目录树节点：`id` 就是下一层的坐标。 */
export function tree(directory: string, root: string, rootId: string, depth: number): Record<string, unknown> {
  const rel = eqDir(directory, root) ? '' : fsutil.relInside(root, directory)
  const node: Record<string, unknown> = {
    id: rel ? `${rootId}/${rel}` : rootId,
    name: rel ? path.basename(directory) : rootId,
    dirs: [],
  }
  if (depth > 0) {
    for (const sub of visibleDirs(directory)) {
      (node.dirs as unknown[]).push(tree(sub, root, rootId, depth - 1))
    }
  }
  return node
}

function eqDir(a: string, b: string): boolean {
  const ra = path.resolve(a)
  const rb = path.resolve(b)
  return process.platform === 'win32' ? ra.toLowerCase() === rb.toLowerCase() : ra === rb
}

/**
 * 目录卡片的元数据：只扫这一层，不递归。
 * 封面口径：**这一层里按修改时间倒序的第一张出得了缩略图的图片**（与清单排序同口径）。
 */
export async function dirStats(root: string, directory: string, rootId: string): Promise<Record<string, unknown>> {
  let count = 0
  let newest = 0
  let best = -1
  let cover = ''
  let coverPath: string | null = null
  for (const filePath of assetFiles(directory, rootId)) {
    count += 1
    let st: fs.Stats
    try {
      st = fs.statSync(filePath)
    } catch {
      continue
    }
    const stamp = fsutil.mtimeSeconds(st)
    newest = Math.max(newest, stamp)
    if (stamp > best && thumbOk(path.extname(filePath).toLowerCase())) {
      best = stamp
      cover = `${rootId}/${fsutil.relInside(root, filePath)}`
      coverPath = filePath
    }
  }
  const [w, h] = coverPath !== null ? await imageSize(coverPath) : [0, 0]
  return { count, modified: newest, cover, cover_w: w, cover_h: h }
}

/**
 * 一层清单：目录在前、文件按修改时间倒序，分页返回。直链由 handler 层补（要 token）。
 */
export async function listDir(root: string, rootId: string, sub: string, limit: number, offset: number, kind = ''): Promise<Record<string, unknown>> {
  const clean = String(sub ?? '').replace(/\\/g, '/').replace(/^\/+|\/+$/g, '')
  const base = path.join(root, clean)
  const resolvedBase = path.resolve(base)
  const resolvedRoot = path.resolve(root)
  const insideRoot = resolvedBase === resolvedRoot
    || (process.platform === 'win32'
      ? resolvedBase.toLowerCase().startsWith(resolvedRoot.toLowerCase() + path.sep)
      : resolvedBase.startsWith(resolvedRoot + path.sep))
  if (!insideRoot) {
    throw new files.FileError('path_forbidden', '子目录路径越出根目录')
  }
  try {
    if (!fs.statSync(base).isDirectory()) {
      throw new files.FileError('dir_not_found', `目录不存在：${sub || rootId}`)
    }
  } catch (exc) {
    if (exc instanceof files.FileError) throw exc
    throw new files.FileError('dir_not_found', `目录不存在：${sub || rootId}`)
  }
  const rel = eqDir(base, root) ? '' : fsutil.relInside(root, base)
  const dirs: Array<Record<string, unknown>> = []
  for (const subDir of visibleDirs(base)) {
    dirs.push({
      id: `${rootId}/${fsutil.relInside(root, subDir)}`,
      name: path.basename(subDir),
      kind: 'dir',
      ...(await dirStats(root, subDir, rootId)),
    })
  }
  const items: Entry[] = []
  for (const filePath of assetFiles(base, rootId)) {
    const item = await entry(root, filePath, rootId)
    if (kind && item.kind !== kind) continue
    items.push(item)
  }
  items.sort((a, b) => b.modified - a.modified) // stable：同秒保持枚举序
  const clampedLimit = Math.max(0, Math.min(limit, LIST_LIMIT_MAX))
  const clampedOffset = Math.max(0, offset)
  return {
    id: rel ? `${rootId}/${rel}` : rootId,
    root: rootId,
    path: base,
    dirs,
    total: items.length,
    offset: clampedOffset,
    limit: clampedLimit,
    items: items.slice(clampedOffset, clampedOffset + clampedLimit),
    truncated: clampedOffset + clampedLimit < items.length,
  }
}

/** 缩略图缓存根：藏在 gallery 根的 `.thumbs/` 里，浏览树与清单都不认它。 */
export function thumbDir(): string {
  const directory = path.join(paths.galleryDir(), THUMB_DIRNAME)
  fs.mkdirSync(directory, { recursive: true })
  return directory
}

/**
 * 缓存键含 mtime、体积与**尺寸**：文件换了内容缓存自然失效。
 * 尺寸必须在键里：卡面缩略图按「列宽 × 屏幕放大比」现取，键里没尺寸时先到先得。
 */
export function thumbKey(rootId: string, rel: string, st: fs.Stats, size = THUMB_SIZE): string {
  const raw = `${rootId}/${rel}/${st.mtimeMs}/${st.size}/${Math.trunc(size)}`
  const digest = crypto.createHash('sha1').update(raw, 'utf8').digest('hex').slice(0, 24)
  return path.join(thumbDir(), `${digest}.jpg`)
}

/**
 * 出缩略图并落缓存（sharp，q88；Pillow 的 `draft()` DCT 降采样由 libvips 管线自带）。
 * 源读不动就抛：调用方显式报 media_thumb_failed，不落半张图。
 */
export async function makeThumb(rootId: string, target: string, rel: string, size = THUMB_SIZE): Promise<string> {
  const st = fs.statSync(target)
  const cache = thumbKey(rootId, rel, st, size)
  if (isFile(cache)) return cache
  const buffer = await jpegThumbBuffer(target, size, THUMB_QUALITY)
  fs.mkdirSync(path.dirname(cache), { recursive: true })
  const tmp = `${cache}.tmp`
  fs.writeFileSync(tmp, buffer)
  fs.renameSync(tmp, cache)
  return cache
}

function isFile(p: string): boolean {
  try {
    return fs.statSync(p).isFile()
  } catch {
    return false
  }
}

/**
 * 视频行的两条卡面直链（M9j）：`url` 静封面、`preview_url` 480p 静音小片。
 *
 * - **云端行**：静封面是发布侧生成好的那张缩略图，预览是发布侧压好的那一片 —— 不吃本机 ffmpeg。
 * - **本机行**：两条全靠 ffmpeg 现压。探测不到就两条都空着，卡片落回静封面。
 */
export function videoUrls(row: Entry, rootId: string, rel: string, token: string, local = false): void {
  if (row.kind !== 'video') return
  if (rootId === 'cloud') {
    row.url = assetUrl('cloud', rel, 'thumb', token, 0, local)
    row.preview_url = row.has_preview ? assetUrl('cloud', rel, 'preview', token, 0, local) : ''
    return
  }
  const ready = preview.ffmpegAvailable()
  row.url = ready ? assetUrl(rootId, rel, 'cover', token) : ''
  row.preview_url = ready ? assetUrl(rootId, rel, 'preview', token) : ''
}

/**
 * 给清单补直链：`url` 卡面静图（出不了图给空串）、`src` 原文件、`cover_url` 目录封面。
 * 前端拿到什么就用什么 —— 卡片 `thumb_ok` 为假就走 `src`，不再自己判扩展名。
 */
export function withUrls(payload: Record<string, unknown>, token: string): Record<string, unknown> {
  const items = (payload.items as Entry[]) ?? []
  for (const item of items) {
    const parsed = parseId(item.id) ?? ['', '']
    item.url = item.thumb_ok ? assetUrl(parsed[0], parsed[1], 'thumb', token) : ''
    item.src = assetUrl(parsed[0], parsed[1], 'file', token)
    videoUrls(item, parsed[0], parsed[1], token)
  }
  const dirs = (payload.dirs as Array<Record<string, unknown>>) ?? []
  for (const row of dirs) {
    if (row.cover_url) {
      // 跨根虚拟卡自带封面直链：在这里重算会把现成的那条抹成空串。
      continue
    }
    const parsed = parseId(row.cover) ?? ['', '']
    row.cover_url = row.cover ? assetUrl(parsed[0], parsed[1], 'thumb', token) : ''
  }
  return payload
}

/** 拼一条素材直链（含握手 token）：token 只有服务端知道，前端从此不碰拼址。 */
export function assetUrl(rootId: string, rel: string, mode: string, token = '', w = 0, local = false): string {
  let query = `id=${cloud.pyQuote(`${rootId}/${rel}`, '~')}&mode=${mode}`
  if (w) query += `&w=${Math.trunc(w)}`
  if (local) query += '&local=1'
  if (token) query += `&neo_token=${cloud.pyQuote(token)}`
  return `/studio/media/asset?${query}`
}

/** `Path.with_suffix` 口径：前导点文件（`.txt`）没有扩展名，整名当 stem。 */
export function withSuffix(p: string, suffix: string): string {
  const dir = path.dirname(p)
  const base = path.basename(p)
  const dot = base.lastIndexOf('.')
  const stem = dot > 0 ? base.slice(0, dot) : base
  return path.join(dir, stem + suffix)
}

/** 给别的读侧模块（prompts / prompt_mirror）用的公开入口：直链一律由这一层出。 */
export function requestToken(token: string): string {
  return token
}

// ---------------- 云端根（cloud/…）：清单来自索引，文件按需下载 ----------------

/** `cloud/<目录>/<文件名>` 的相对段 → (目录, 文件名)；层数不对给空。 */
export function splitCloud(rel: string): [string, string] {
  const slash = String(rel ?? '').indexOf('/')
  if (slash < 0) return ['', '']
  const head = rel.slice(0, slash)
  const tail = rel.slice(slash + 1)
  return head && tail ? [head, tail] : ['', '']
}

/** 已落盘的目录索引里那一条（不联网）：给 (条目, rev)，没有给 (null, rev)。 */
export function cloudItemCached(name: string, filename: string): [Record<string, unknown> | null, string] {
  const index = fsutil.readJson(cloud.dirIndexPath(name), 'cloud dir index') || {}
  const rev = String(index.rev ?? '')
  for (const item of cloud.itemsOf(index)) {
    if (String(item.filename ?? '') === filename) return [item, rev]
  }
  return [null, rev]
}

export type ResolvedId =
  | { ok: true; rootId: string; rel: string; target: string }
  | { ok: false; code: string; message: string; status: number }

/**
 * id → (根名, 相对名, 真实文件)；认不出 / 越界 / 不存在都是显式错误，不静默。
 * 云端根（`cloud/…`）不走这一条：它的文件按需下载才落盘。
 */
export function resolveId(raw: unknown): ResolvedId {
  const parsed = parseId(raw)
  if (parsed === null) {
    return {
      ok: false, status: 400, code: 'media_id_invalid',
      message: `id 形状不认识：${String(raw ?? '') || '(空)'}（要 gallery/… | output/… | input/… | cloud/… | d-…/…）`,
    }
  }
  const [rootId, rel] = parsed
  if (!rel) {
    return { ok: false, status: 400, code: 'media_id_invalid', message: '这条 id 指的是目录，取文件要指到具体素材' }
  }
  let root: string
  try {
    root = rootDirStrict(rootId)
  } catch (exc) {
    if (exc instanceof files.FileError) {
      return { ok: false, status: 404, code: exc.code, message: exc.message }
    }
    throw exc
  }
  // 目录坐标当文件用：先探出来，不给「文件不存在」这种误导
  try {
    if (fs.statSync(path.join(root, rel.replace(/\\/g, '/').replace(/^\/+|\/+$/g, ''))).isDirectory()) {
      return { ok: false, status: 400, code: 'media_id_invalid', message: '这条 id 指的是目录，取文件要指到具体素材' }
    }
  } catch {
    /* 不在就不在，resolveIn 那一层报 */
  }
  try {
    return { ok: true, rootId, rel, target: files.resolveIn(root, rel, '素材') }
  } catch (exc) {
    if (exc instanceof files.FileError) {
      const status = exc.code === 'file_not_found' ? 404 : exc.code === 'path_forbidden' ? 403 : 400
      return { ok: false, status, code: exc.code, message: exc.message }
    }
    throw exc
  }
}

/**
 * 一条素材的完整行：id + 坐标 + 尺寸 + 直链 + 磁盘路径。
 * `/studio/media/take` 与 `/engine/uploads` 共用这一件。
 */
export async function assetRow(rootId: string, filePath: string, token = ''): Promise<Entry> {
  const root = rootDirStrict(rootId)
  const rel = fsutil.relInside(root, filePath)
  const row = await entry(root, filePath, rootId)
  row.path = filePath
  row.url = row.thumb_ok ? assetUrl(rootId, rel, 'thumb', token) : ''
  row.src = assetUrl(rootId, rel, 'file', token)
  videoUrls(row, rootId, rel, token)
  return row
}

// ---------------- 素材 tab（M9f）：合并根层 + 全库归类视图 ----------------

/** 深度封顶铺出一棵树里算素材的文件（`.` 开头目录整棵跳过，旁车与缓存不进）。 */
export function walkFiles(directory: string, depth: number, rootId = ''): string[] {
  const out = [...assetFiles(directory, rootId)]
  if (depth <= 0) return out
  for (const sub of visibleDirs(directory)) {
    out.push(...walkFiles(sub, depth - 1, rootId))
  }
  return out
}

/** 一个 tab 扫哪些根：素材 tab 含自定义根（M9g）。 */
export function tabRoots(tab: string): string[] {
  const base = [...(KIND_TAB_ROOTS[tab] ?? [])]
  return tab === 'material' ? [...base, ...mediaDirs.customIds()] : base
}

/** 一棵根整棵树的目录卡口径：文件数、最近改动、封面（含封面自己的像素）。 */
export async function rootStats(rootId: string): Promise<Record<string, unknown>> {
  const root = rootDir(rootId)
  if (root === null) {
    return { count: 0, modified: 0, cover: '', cover_w: 0, cover_h: 0 }
  }
  let count = 0
  let newest = 0
  let best = -1
  let cover = ''
  let coverPath: string | null = null
  for (const filePath of walkFiles(root, TREE_DEPTH_MAX, rootId)) {
    count += 1
    let st: fs.Stats
    try {
      st = fs.statSync(filePath)
    } catch {
      continue
    }
    const stamp = fsutil.mtimeSeconds(st)
    newest = Math.max(newest, stamp)
    if (stamp > best && thumbOk(path.extname(filePath).toLowerCase())) {
      best = stamp
      cover = `${rootId}/${fsutil.relInside(root, filePath)}`
      coverPath = filePath
    }
  }
  const [w, h] = coverPath !== null ? await imageSize(coverPath) : [0, 0]
  return { count, modified: newest, cover, cover_w: w, cover_h: h }
}

/** 跨根虚拟目录卡：形状与 `listDir` 的目录卡逐位一致。 */
export async function dirCard(rootId: string, label: string, tags: string[], token: string, extra: Record<string, unknown> = {}): Promise<Record<string, unknown>> {
  const stats = await rootStats(rootId)
  const cover = String(stats.cover ?? '')
  const parsed = parseId(cover) ?? ['', '']
  return {
    id: rootId,
    name: label,
    kind: 'dir',
    count: stats.count,
    modified: stats.modified,
    cover,
    cover_w: stats.cover_w,
    cover_h: stats.cover_h,
    cover_url: cover ? assetUrl(parsed[0], parsed[1], 'thumb', token) : '',
    tags,
    read_only: false,
    source: 'local',
    cached: true,
    ...extra,
  }
}

/** 云端根的第一层逐条铺成卡：只读本地缓存那份主索引（不联网）。 */
export function cloudDirCards(token = ''): Array<Record<string, unknown>> {
  const index = cloud.mainIndexCached()
  if (!index) return []
  const cards = (cloud.rootDirsPayload(index, token).dirs as Array<Record<string, unknown>>) ?? []
  for (const card of cards) {
    card.read_only = true
    card.source = 'oss'
  }
  return cards
}

/** 自定义目录卡（M9g）：目录不在盘上的不铺卡。 */
export async function customDirCards(token = ''): Promise<Array<Record<string, unknown>>> {
  const cards: Array<Record<string, unknown>> = []
  for (const row of mediaDirs.customDirs()) {
    if (!row.exists) continue
    cards.push(await dirCard(row.id, row.label, ['自定义'], token, { source: 'custom' }))
  }
  return cards
}

/**
 * 素材库根层的跨根目录卡：云端那一层的目录逐条在最前，输入素材卡紧随其后，
 * 自定义目录卡排在它们之后、本地子目录卡之前。
 */
export async function materialRootCards(rootId: string, rel: string, token = ''): Promise<Array<Record<string, unknown>>> {
  if (rootId !== 'gallery' || rel) return []
  return [
    ...cloudDirCards(token),
    await dirCard('input', ROOT_LABELS.input ?? '输入素材', ['本机', '引擎素材'], token),
    ...(await customDirCards(token)),
  ]
}

/**
 * 归类视图的一条：与清单里那一行逐位一致。
 * 本机根的 payload 是文件路径；云端根是 item_row 给的那一行。
 */
export async function kindRow(rootId: string, payload: unknown, token = ''): Promise<Record<string, unknown>> {
  if (rootId === 'cloud') {
    const row = { ...(payload as Record<string, unknown>) }
    const rel = String(row.name ?? '')
    row.url = row.thumb_ok ? assetUrl('cloud', rel, 'thumb', token) : ''
    row.src = assetUrl('cloud', rel, 'file', token)
    videoUrls(row as unknown as Entry, 'cloud', rel, token)
    return row
  }
  return (await assetRow(rootId, payload as string, token)) as unknown as Record<string, unknown>
}

const cloudKindCache = new Map<string, [string, Array<Record<string, unknown>>]>()

/**
 * 云端根进归类视图的条目：走**已落盘的目录索引**（不联网、不下载）。
 * 索引没落盘的目录不计 —— 计数与条目出自同一份数据。
 */
export function cloudKindEntries(): Array<Record<string, unknown>> {
  const index = cloud.mainIndexCached()
  const out: Array<Record<string, unknown>> = []
  for (const name of cloud.dirsOf(index)) {
    const pathStr = cloud.dirIndexPath(name)
    let st: fs.Stats
    try {
      st = fs.statSync(pathStr)
      if (!st.isFile()) continue
    } catch {
      continue
    }
    const key = `${st.mtimeMs}:${st.size}`
    let hit = cloudKindCache.get(name)
    if (!hit || hit[0] !== key) {
      const rows = cloud.itemsOf(fsutil.readJson(pathStr, 'cloud dir index'))
        .map((item) => cloud.itemRow(name, item))
        .filter((row) => ['image', 'video', 'audio'].includes(String(row.kind)))
      hit = [key, rows]
      cloudKindCache.set(name, hit)
    }
    out.push(...hit[1])
  }
  return out
}

/** 清归类缓存（判据用）。 */
export function resetMediaCaches(): void {
  SIZE_CACHE.clear()
  cloudKindCache.clear()
}

/**
 * 全库归类扫描：一次扫出「每个标签多少条」与「这一类的条目（按修改时间倒序）」。
 * 计数与条目出自同一次扫描，口径必须一致。
 */
export async function kindScan(tab: string, kind = '', token = ''): Promise<{ counts: Record<string, number>; items: Array<Record<string, unknown>>; scanned: number }> {
  const counts: Record<string, number> = {}
  for (const key of KIND_KEYS) counts[key] = 0
  const found: Array<[number, string, unknown]> = []
  for (const rootId of tabRoots(tab)) {
    if (rootId === 'cloud') {
      for (const row of cloudKindEntries()) {
        const key = String(row.kind)
        if (!(KIND_KEYS as readonly string[]).includes(key)) continue
        counts[key] = (counts[key] ?? 0) + 1
        if (kind && key !== kind) continue
        found.push([Math.trunc(Number(row.modified ?? 0) || 0), rootId, row])
      }
      continue
    }
    const root = rootDir(rootId)
    if (root === null) continue
    for (const filePath of walkFiles(root, KIND_WALK_DEPTH, rootId)) {
      const key = kindOf(path.extname(filePath).toLowerCase())
      if (!(KIND_KEYS as readonly string[]).includes(key)) continue
      let st: fs.Stats
      try {
        st = fs.statSync(filePath)
      } catch {
        continue
      }
      counts[key] = (counts[key] ?? 0) + 1
      if (kind && key !== kind) continue
      found.push([fsutil.mtimeSeconds(st), rootId, filePath])
    }
  }
  found.sort((a, b) => b[0] - a[0]) // stable：同秒保持扫描序
  const items: Array<Record<string, unknown>> = []
  for (const [, rootId, payload] of found.slice(0, KIND_MAX_ITEMS)) {
    items.push(await kindRow(rootId, payload, token))
  }
  return { counts, items, scanned: found.length }
}

// ---------------- parseId（读侧形状闸，与 media_dirs 同源） ----------------

/**
 * `"gallery/sub/a.png"` → `("gallery", "sub/a.png")`；认不出给 null。
 * 只看形状，不查注册表：形状闸与存在闸各管各的。
 */
export function parseId(raw: unknown): [string, string] | null {
  const item = String(raw ?? '').replace(/\\/g, '/').replace(/^\/+|\/+$/g, '')
  if (!item) return null
  const slash = item.indexOf('/')
  const head = slash < 0 ? item : item.slice(0, slash)
  const tail = slash < 0 ? '' : item.slice(slash + 1)
  if (!(head in ROOTS) && !mediaDirs.isCustomId(head)) return null
  if (tail.startsWith('//') || tail.split('/').includes('..')) return null
  return [head, tail]
}