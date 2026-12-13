/**
 * 3D 姿势页后端（M13）：Python 参照实现 `pose.py` 的逐条移植。
 *
 * 姿势页本体是 `3d-pose-art` 的 vite 产物（three.js SPA），Neo-Studio 不复刻那份
 * 运行时，只做三件事：
 * 1. **伺服**：`/pose-dist/*`、`/models/*` 与 `/pose-lib/*` 三级落点（挂在前端
 *    SPA 兜底之前 —— 前缀撞上兜底就是 SPA 页面）。入口页必须挂在有目录深度的
 *    前缀下：产物是 `base: './'` 的相对 import。
 * 2. **本机姿势存档**：`data/pose/scenes/<姿势名>.json`，一份是一整场。
 * 3. **导出**：画布截图与 ControlNet 图组落进素材库根的 `Pose/` 目录。
 *
 * 桥的契约（消息名 / 能力位）由 `/studio/pose/status` 下发，键位与参照实现逐字同名。
 * 不迁的两条腿（参照实现有、这一版没有）：云端姿势库、照片→3D 网格引擎 ——
 * 两条都在姿势页自己那侧没有入口，宿主这边不出空控件。
 */
import fs from 'node:fs'
import path from 'node:path'
import type { FastifyReply, FastifyRequest } from 'fastify'
import * as files from './files.ts'
import * as fsutil from './fsutil.ts'
import * as paths from './paths.ts'
import { pyRound } from './sysinfo.ts'

// 前缀：姿势包挂在 /pose-dist，产物里写死的模型绝对路径挂在上一级（与参照端同名）。
export const DIST_PREFIX = '/pose-dist'
export const MODELS_PREFIX = '/models'
export const LIB_PREFIX = '/pose-lib'
export const API = '/studio/pose'
export const EXPORT_DIRNAME = 'Pose' // 素材库根里的一级目录名（前端坐标 Pose/<文件>）

export const MAX_SCENE_BYTES = 8 * 1024 * 1024 // 一份场景 JSON 的封顶
export const MAX_IMAGE_BYTES = 8 * 1024 * 1024 // 一张导出图的封顶
export const MAX_SET_FILES = 12 // 一次图组的张数（与前端常量同值）
export const MAX_SET_BYTES = 48 * 1024 * 1024 // 一次图组的总体积
export const SCENES_LIMIT = 500 // 状态里回报的本机存档条数上限

// 姿势名直接当落盘文件名：Windows 不吃冒号与尖括号，`..` 与斜杠在入口就挡掉。
export const SCENE_NAME_RE = /^[^<>:"/\\|?*\x00-\x1f]{1,64}$/

// 桥的能力位（姿势页按这一张表决定哪套控件可用）：键位与参照实现逐字同名。
// photo3d / mesh / pano 是姿势仓库 dev/preview 才挂载的 sidecar，桌面端起不动。
export const BRIDGE_CAPS: Record<string, boolean> = {
  pose: true,
  timeline: true,
  export: true,
  scene: true,
  photo3d: false,
  mesh: false,
  pano: false,
  body_import: true,
  lib_write: false,
  hostUi: true,
}

export const BRIDGE_MESSAGES = [
  'pose:ready', 'pose:state', 'pose:theme', 'pose:call',
  'pose:export-image', 'pose:save-scene', 'pose:open-scene',
] as const

// 产物里那批扩展名：认不全就发 octet-stream 时 Chrome 拒绝执行 wasm
// （three.js 的 draco/basis 解码器就是 wasm）。
export const EXT_TYPES: Record<string, string> = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json',
  '.wasm': 'application/wasm',
  '.glb': 'model/gltf-binary',
  '.gltf': 'model/gltf+json',
  '.ktx2': 'image/ktx2',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.svg': 'image/svg+xml',
  '.bin': 'application/octet-stream',
  '.md': 'text/markdown; charset=utf-8',
  '.txt': 'text/plain; charset=utf-8',
}

// 宿主注入入口页的那一小片：页面在 iframe 里吃满整页，body 的滚动条与白底是宿主不要的。
export const HOST_PAGE_CSS = `
<style id="neo-pose-host-css">
  html, body { margin: 0; padding: 0; height: 100%; overflow: hidden; background: #10141c; }
  #app, #root, .app, .app-root { height: 100%; }
</style>
`

export class PoseError extends Error {
  readonly code: string
  readonly status: number
  constructor(message: string, status = 400, code = 'pose_bad_request') {
    super(message)
    this.code = code
    this.status = status
    this.name = 'PoseError'
  }
}

/** 当前生效的姿势包目录（两级落点里先命中的那份）。 */
export function distRoot(): string | null {
  return paths.poseDistDir()
}

/** 这一份产物来自哪一级：数据根（同步脚本灌的）/ 随包副本 / 没有。 */
export function distSource(root: string | null): string {
  if (root === null) return ''
  const same = process.platform === 'win32'
    ? path.resolve(root).toLowerCase() === path.resolve(paths.poseDir(), 'dist').toLowerCase()
    : path.resolve(root) === path.resolve(paths.poseDir(), 'dist')
  return same ? 'data' : 'package'
}

/** 姿势包在不在（能力闸门 `caps.features.pose_3d` 的唯一判据，不发网络请求）。 */
export function isInstalled(): boolean {
  return distRoot() !== null
}

/** 素体在不在：入口页在而 `models/` 空的安装，页面出画布但挂不出人。 */
export function modelsPresent(root: string | null): boolean {
  if (root === null) return false
  const models = path.join(root, 'models')
  try {
    if (!fs.statSync(models).isDirectory()) return false
    return fs.readdirSync(models).some((name) => name.toLowerCase().endsWith('.glb'))
  } catch {
    return false
  }
}

/** 随包姿势库目录：`<数据根>/pose/lib` 里有 `index.json` 才算同步过。 */
export function libRoot(): string | null {
  const root = paths.poseLibDir()
  try {
    return fs.statSync(path.join(root, 'index.json')).isFile() ? root : null
  } catch {
    return null
  }
}

/** 库里的条数：读 `index.json` 的 `count`，读不成给 0（缺库与坏索引同一档）。 */
export function libEntries(): number {
  const root = libRoot()
  if (root === null) return 0
  try {
    const data: unknown = JSON.parse(fs.readFileSync(path.join(root, 'index.json'), 'utf8'))
    if (data === null || typeof data !== 'object' || Array.isArray(data)) return 0
    const count = (data as Record<string, unknown>).count
    if (typeof count === 'number' && Number.isInteger(count) && count >= 0) return count
    const entries = (data as Record<string, unknown>).entries
    return Array.isArray(entries) ? entries.length : 0
  } catch {
    return 0
  }
}

/** 导出落点 = 素材库根里的 `Pose/` 一级：素材页直接浏览得到，坐标 `gallery/Pose/<文件>`。 */
export function exportDir(): string {
  const directory = path.join(paths.galleryDir(), EXPORT_DIRNAME)
  fs.mkdirSync(directory, { recursive: true })
  return directory
}

/**
 * 前缀内的一份文件：越界与缺件都是显式错误，绝不回一片空白页。
 * 返回 true = 这一发接走了（兜底链用）。
 */
export function serveFrom(
  root: string | null,
  raw: string,
  label: string,
  reply: FastifyReply,
): boolean {
  if (root === null) {
    throw new PoseError(
      `姿势包未安装：${paths.poseDir()} / ${paths.packagedPoseDir()} 两级的 index.html 都不在`,
      503, 'pose_dist_missing',
    )
  }
  let target: string
  try {
    target = files.resolveIn(root, raw, label)
  } catch (exc) {
    if (exc instanceof files.FileError) {
      const status = exc.code === 'path_forbidden' ? 403 : 404
      throw new PoseError(exc.message, status, exc.code)
    }
    throw exc
  }
  const ctype = EXT_TYPES[path.extname(target).toLowerCase()]
  if (ctype === undefined) {
    throw new PoseError(`姿势包不伺服这一类文件：${path.extname(target)}`, 415, 'pose_type_unsupported')
  }
  if (path.basename(target) === 'index.html') {
    // 入口页注入宿主样式：产物自带的那套布局不动，只把 body 的滚动与白底收掉。
    let page: string
    try {
      page = fs.readFileSync(target, 'utf8')
    } catch (exc) {
      throw new PoseError(`入口页读不到：${String(exc)}`, 500, 'pose_dist_unreadable')
    }
    const injected = page.includes('</head>') ? page.replace('</head>', `${HOST_PAGE_CSS}</head>`) : page
    reply.header('Cache-Control', 'no-cache')
      .type('text/html; charset=utf-8')
      .send(injected)
    return true
  }
  // 带 hash 的构建产物（assets/index-<hash>.js）永不变，长缓存；模型与入口页每次问一次。
  const cacheControl = target.split(path.sep).join('/').includes('assets/')
    ? 'public, max-age=31536000, immutable'
    : 'no-cache'
  sendPoseFile(reply, target, ctype, cacheControl)
  return true
}

function sendPoseFile(reply: FastifyReply, target: string, ctype: string, cacheControl: string): void {
  const stat = fs.statSync(target)
  reply.header('Cache-Control', cacheControl)
    .header('Accept-Ranges', 'bytes')
    .header('Last-Modified', new Date(stat.mtimeMs).toUTCString())
    .type(ctype)
    .send(fs.readFileSync(target))
}

/**
 * 三级前缀的静态伺服入口（挂在 SPA 兜底之前的兜底链上）：
 * 认得出前缀就接走这一发（含显式错误），认不出给 false 让兜底链继续。
 */
export function poseStatic(req: FastifyRequest, reply: FastifyReply): boolean {
  if (req.method !== 'GET' && req.method !== 'HEAD') return false
  let urlPath: string
  try {
    urlPath = decodeURIComponent((req.url || '/').split('?')[0] || '/')
  } catch {
    return false
  }
  const tryServe = (prefix: string, rootFor: (root: string | null) => string | null, label: string): boolean => {
    if (!urlPath.startsWith(prefix + '/') && urlPath !== prefix) return false
    const raw = urlPath.slice(prefix.length).replace(/^\/+/, '')
    try {
      serveFrom(rootFor(distRoot()), raw || (prefix === LIB_PREFIX ? 'index.json' : 'index.html'), label, reply)
    } catch (exc) {
      if (exc instanceof PoseError) {
        reply.status(exc.status).type('application/json')
          .send({ success: false, code: exc.code, error: exc.message })
      } else {
        throw exc
      }
    }
    return true
  }
  if (tryServe(DIST_PREFIX, (root) => root, '姿势包文件')) return true
  if (tryServe(MODELS_PREFIX, (root) => (root === null ? null : path.join(root, 'models')), '姿势模型')) return true
  if (tryServe(LIB_PREFIX, () => libRoot(), '姿势库文件')) return true
  return false
}

/** 本机姿势存档的名字（按名排序）：只认 `.json`，`.tmp` 那种半成品不算一条。 */
export function sceneNames(limit = SCENES_LIMIT): string[] {
  const directory = paths.poseScenesDir()
  let isDirectory = false
  try {
    isDirectory = fs.statSync(directory).isDirectory()
  } catch {
    return []
  }
  if (!isDirectory) return []
  const names = fs.readdirSync(directory)
    .filter((name) => name.toLowerCase().endsWith('.json'))
    .map((name) => path.basename(name, '.json'))
    .sort((a, b) => {
      const al = a.toLowerCase()
      const bl = b.toLowerCase()
      return al < bl ? -1 : al > bl ? 1 : 0
    })
  return names.slice(0, limit)
}

/** 姿势名 → 落盘名：Windows 禁字符、纯点号、首尾空白都在这一层挡掉（不给 500）。 */
export function cleanSceneName(raw: unknown): string {
  const item = String(raw ?? '').trim()
  if (!item || item.replace(/^\.+|\.+$/g, '') !== item) return ''
  return SCENE_NAME_RE.test(item) ? item : ''
}

/** 导出标签 → 落盘名前缀：同一道字符闸（文件名直接拼进素材库）。 */
export function cleanExportLabel(raw: unknown): string {
  const item = String(raw ?? '').trim().replace(/\\/g, '/').split('/').pop() || ''
  if (!item || item.replace(/^\.+|\.+$/g, '') !== item) return 'pose'
  return SCENE_NAME_RE.test(item) ? item : 'pose'
}

export function scenePath(name: string): string {
  return path.join(paths.poseScenesDir(), `${name}.json`)
}

/** 姿势页开局的闸门：装没装、缺什么、桥怎么接，全在这一发里说清。 */
export function statusPayload(): Record<string, unknown> {
  const root = distRoot()
  const installed = root !== null
  let hint = ''
  if (!installed) {
    hint = `未找到姿势包。随包副本应在 ${paths.packagedPoseDir()}；`
      + `要全量素体就在本机跑 tools\\sync_pose_dist.ps1 -Source <3d-pose-art 仓库根>，`
      + `产物落 ${path.join(paths.poseDir(), 'dist')}。`
  } else if (!modelsPresent(root)) {
    hint = `姿势包缺素体：${path.join(root, 'models')} 里没有 .glb。跑 tools\\sync_pose_dist.ps1 补齐。`
  }
  return {
    success: true,
    installed,
    dist_source: distSource(root),
    dist_dir: root ?? '',
    models_present: modelsPresent(root),
    caps: { ...BRIDGE_CAPS },
    bridge: { messages: [...BRIDGE_MESSAGES], caps: { ...BRIDGE_CAPS } },
    scenes: sceneNames().map((name) => ({ name })),
    // 随包姿势库（预设整场库）：未同步时 lib_entries 是 0，弹窗出同步指引而不是空浏览器。
    lib_dir: paths.poseLibDir(),
    lib_installed: libRoot() !== null,
    lib_entries: libEntries(),
    export_dir: exportDir(),
    hint,
  }
}

/** 读一份场景：名字与内容都有显式门。 */
export function loadScene(name: unknown): Record<string, unknown> {
  const clean = cleanSceneName(name)
  if (!clean) {
    throw new PoseError('姿势名不合法（不能含 < > : " / \\ | ? * 与点号收尾）')
  }
  const record = fsutil.readJson(scenePath(clean), '姿势存档')
  if (!record) {
    throw new PoseError(`没有这份姿势：${clean}`, 404, 'pose_scene_not_found')
  }
  const scene = record.scene
  if (scene === null || typeof scene !== 'object' || Array.isArray(scene)) {
    throw new PoseError(`这份姿势的内容不是一份场景对象：${clean}`, 409, 'pose_scene_invalid')
  }
  return { success: true, name: clean, scene }
}

/** 存一份姿势：原子写（`.tmp` + rename），页面是「改一下就存一次」的写法。 */
export function saveScene(body: unknown): Record<string, unknown> {
  if (body === null || typeof body !== 'object' || Array.isArray(body)) {
    throw new PoseError('请求体不是一份对象')
  }
  const item = body as Record<string, unknown>
  const name = cleanSceneName(item.name)
  if (!name) {
    throw new PoseError('姿势名不合法（不能含 < > : " / \\ | ? * 与点号收尾）')
  }
  const scene = item.scene
  if (scene === null || typeof scene !== 'object' || Array.isArray(scene)) {
    throw new PoseError('场景不是一份 JSON 对象：姿势页没交回内容', 409, 'pose_scene_invalid')
  }
  const target = scenePath(name)
  fsutil.writeJsonAtomic(target, { name, saved_at: pyRound(Date.now() / 1000, 3), scene })
  if (fs.statSync(target).size > MAX_SCENE_BYTES) {
    fs.unlinkSync(target)
    throw new PoseError(`这份姿势超过 ${MAX_SCENE_BYTES / 1024 / 1024} MB，没落盘`, 413, 'pose_scene_too_large')
  }
  return { success: true, name, path: target }
}

/** 删一份本机姿势：只吃 pose/scenes/ 里那一份 `.json`。 */
export function deleteScene(body: unknown): Record<string, unknown> {
  if (body === null || typeof body !== 'object' || Array.isArray(body)) {
    throw new PoseError('请求体不是一份对象')
  }
  const name = cleanSceneName((body as Record<string, unknown>).name)
  if (!name) {
    throw new PoseError('姿势名不合法（不能含 < > : " / \\ | ? * 与点号收尾）')
  }
  const target = scenePath(name)
  try {
    if (!fs.statSync(target).isFile()) {
      throw new PoseError(`没有这份姿势：${name}`, 404, 'pose_scene_not_found')
    }
  } catch (exc) {
    if (exc instanceof PoseError) throw exc
    throw new PoseError(`没有这份姿势：${name}`, 404, 'pose_scene_not_found')
  }
  fs.unlinkSync(target)
  return { success: true, name, deleted: true }
}

/**
 * 一张导出图：data URI 前缀吃不吃都行，认 PNG / JPEG / WEBP 的魔数，其余给 null。
 *
 * 魔数是这道闸的本体：姿势页交回的是 canvas 的 base64，别的字节流（脚本、二进制）
 * 落进素材库就是给浏览树埋一颗雷，所以在解码这一层就挡掉。
 */
export function decodeImage(raw: unknown): Buffer | null {
  let text = String(raw ?? '')
  if (text.startsWith('data:')) {
    const comma = text.indexOf(',')
    text = comma < 0 ? '' : text.slice(comma + 1)
  }
  let blob: Buffer
  try {
    blob = Buffer.from(text, 'base64')
  } catch {
    return null
  }
  if (!blob.length || blob.length > MAX_IMAGE_BYTES) return null
  const isPng = blob.length >= 8 && blob.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]))
  const isJpeg = blob.length >= 2 && blob[0] === 0xff && blob[1] === 0xd8
  const isWebp = blob.length >= 12 && blob.subarray(0, 4).toString('latin1') === 'RIFF'
    && blob.subarray(8, 12).toString('latin1') === 'WEBP'
  if (!(isPng || isJpeg || isWebp)) return null
  return blob
}

/** 画布截图 → 素材库的 Pose 目录：一张 PNG，重名只追加序号不覆盖。 */
export function exportImage(body: unknown): Record<string, unknown> {
  if (body === null || typeof body !== 'object' || Array.isArray(body)) {
    throw new PoseError('请求体不是一份对象')
  }
  const blob = decodeImage((body as Record<string, unknown>).data)
  if (blob === null) {
    throw new PoseError(
      `导出图不合法：要 PNG / JPEG / WEBP 的 base64，单张上限 ${MAX_IMAGE_BYTES / 1024 / 1024} MB`,
      413, 'pose_image_invalid',
    )
  }
  const dest = fsutil.uniquePath(exportDir(), cleanExportLabel((body as Record<string, unknown>).name), '.png')
  fs.writeFileSync(dest, blob)
  return {
    success: true,
    filename: path.basename(dest),
    subfolder: EXPORT_DIRNAME,
    id: `gallery/${EXPORT_DIRNAME}/${path.basename(dest)}`,
    path: dest,
    size: blob.length,
  }
}

/**
 * ControlNet 图组 → 素材库的 Pose 目录：整批先验完再写，半批落盘不算成功。
 * 落盘顺序就是请求里文件的顺序 —— 前端「送进编辑页」按同下标取那张控制图，
 * 这一层不排序、不去重。
 */
export function exportSet(body: unknown): Record<string, unknown> {
  if (body === null || typeof body !== 'object' || Array.isArray(body)) {
    throw new PoseError('请求体不是一份对象')
  }
  const filesIn = (body as Record<string, unknown>).files
  if (!Array.isArray(filesIn) || !filesIn.length) {
    throw new PoseError('图组是空的：姿势页没交回文件')
  }
  if (filesIn.length > MAX_SET_FILES) {
    throw new PoseError(`一次最多导出 ${MAX_SET_FILES} 张`, 413, 'pose_set_too_many')
  }
  const decoded: Array<[string, string, Buffer]> = []
  let total = 0
  for (const item of filesIn) {
    if (item === null || typeof item !== 'object' || Array.isArray(item)) {
      throw new PoseError('图组里有一项不是对象', 409, 'pose_set_invalid')
    }
    const blob = decodeImage((item as Record<string, unknown>).data)
    if (blob === null) {
      throw new PoseError('图组里有一张不是合法的 PNG / JPEG / WEBP', 413, 'pose_image_invalid')
    }
    total += blob.length
    if (total > MAX_SET_BYTES) {
      throw new PoseError(`一次最多导出 ${MAX_SET_BYTES / 1024 / 1024} MB`, 413, 'pose_set_too_large')
    }
    const ext = blob[0] === 0xff && blob[1] === 0xd8 ? '.jpg'
      : (blob.length >= 4 && blob.subarray(0, 4).toString('latin1') === 'RIFF' ? '.webp' : '.png')
    decoded.push([cleanExportLabel((item as Record<string, unknown>).name), ext, blob])
  }
  const saved: string[] = []
  for (const [stem, ext, blob] of decoded) {
    const dest = fsutil.uniquePath(exportDir(), stem, ext)
    fs.writeFileSync(dest, blob)
    saved.push(path.basename(dest))
  }
  return {
    success: true,
    count: saved.length,
    saved,
    subfolder: EXPORT_DIRNAME,
    dir: exportDir(),
  }
}