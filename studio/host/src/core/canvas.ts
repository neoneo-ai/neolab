/**
 * 画布后端：Python 参照实现 `canvas.py` 的逐条移植。
 *
 * 画布数据落 `data/canvas/`，服务只做文件读写：一张画布一个 `<id>.json`，
 * `index.json` 是**可删的缓存** —— 删掉只从文件重建。一次保存写整份画布
 * （节点 + 连线 + 视口 + 背景），读侧容忍缺字段与未知键。
 *
 * 与参照实现的差异（记账）：Python 用 threading.Lock 保护「画布文件 + 索引」同一把锁；
 * Node 单线程里同步文件操作天然串行，锁没有对应物 —— 处理器内不 await 文件操作即安全。
 */
import fs from 'node:fs'
import path from 'node:path'
import * as fsutil from './fsutil.ts'
import * as paths from './paths.ts'

// 一张画布的量级上限：画布页 MVP 没有 LOD 与虚拟化，超出去是页面自己画不动了，
// 后端在写入这一层挡掉。
export const MAX_NODES = 400
export const MAX_CONNECTIONS = 800
export const TITLE_MAX = 120
// 拖进画布的素材体积上限：与源端同一条。aiohttp 侧的请求体上限在 service.py 装配时按同值设。
export const MAX_UPLOAD_BYTES = 48 * 1024 * 1024
export const STEM_MAX = 64
const VIEWPORT_K_MIN = 0.05
const VIEWPORT_K_MAX = 5.0
const BACKGROUND_MODES = new Set(['dots', 'lines', 'blank'])
const DEFAULT_BACKGROUND = 'dots'

export class CanvasError extends Error {
  readonly code: string
  readonly status: number
  constructor(message: string, status = 400, code = 'canvas_bad_request') {
    super(message)
    this.code = code
    this.status = status
    this.name = 'CanvasError'
  }
}

function projectPath(projectId: unknown): string | null {
  const pid = fsutil.safeId(projectId)
  return pid ? path.join(paths.canvasDir(), `${pid}.json`) : null
}

function indexPath(): string {
  return path.join(paths.canvasDir(), 'index.json')
}

function isObject(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

function cleanNode(raw: unknown): Record<string, unknown> | null {
  if (!isObject(raw)) return null
  const nid = String(raw.id ?? '').trim()
  if (!nid) return null
  const position = isObject(raw.position) ? raw.position : {}
  return {
    id: nid.slice(0, 64),
    // 类型原样存：后端认不全前端那几张面，在这一层挡下来就是画布一重开、
    // 生成节点变成提示词节点；旧页面认不出的类型自己回落到正文面。
    type: String(raw.type ?? 'text').trim().slice(0, 64) || 'text',
    title: fsutil.cpSlice(String(raw.title ?? ''), TITLE_MAX),
    position: {
      x: fsutil.num(position.x, 0),
      y: fsutil.num(position.y, 0),
    },
    width: Math.max(1, fsutil.num(raw.width, 340)),
    height: Math.max(1, fsutil.num(raw.height, 240)),
    metadata: isObject(raw.metadata) ? raw.metadata : {},
  }
}

function cleanConnection(raw: unknown, nodeIds: Set<string>): Record<string, unknown> | null {
  if (!isObject(raw)) return null
  const src = String(raw.fromNodeId ?? '')
  const dst = String(raw.toNodeId ?? '')
  // 端点已经不在了的连线与自己连自己：画不出路径，留着页面每帧都要为它算一次空值。
  if (!src || !dst || src === dst || !nodeIds.has(src) || !nodeIds.has(dst)) return null
  return {
    id: String(raw.id ?? `conn-${src}-${dst}`).slice(0, 64),
    fromNodeId: src,
    toNodeId: dst,
  }
}

/** 页面交来的整份画布归一化：缺字段回默认值，未知键整份忽略。 */
export function cleanProject(payload: Record<string, unknown>): Record<string, unknown> {
  const nodes: Array<Record<string, unknown>> = []
  for (const item of (Array.isArray(payload.nodes) ? payload.nodes : []).slice(0, MAX_NODES)) {
    const node = cleanNode(item)
    if (node) nodes.push(node)
  }
  const nodeIds = new Set(nodes.map((node) => String(node.id)))
  const connections: Array<Record<string, unknown>> = []
  for (const item of (Array.isArray(payload.connections) ? payload.connections : []).slice(0, MAX_CONNECTIONS)) {
    const conn = cleanConnection(item, nodeIds)
    if (conn) connections.push(conn)
  }
  const viewport = isObject(payload.viewport) ? payload.viewport : {}
  return {
    nodes,
    connections,
    viewport: {
      x: fsutil.num(viewport.x, 0),
      y: fsutil.num(viewport.y, 0),
      k: fsutil.clamp(fsutil.num(viewport.k, 1), VIEWPORT_K_MIN, VIEWPORT_K_MAX),
    },
    background_mode: BACKGROUND_MODES.has(String(payload.background_mode))
      ? payload.background_mode
      : DEFAULT_BACKGROUND,
  }
}

/** 索引条目 + 索引没记上的画布文件：index.json 是可删的缓存，删掉只从文件重建。 */
export function indexList(): Array<{ id: string; title: string; updated: number }> {
  const entries: Array<{ id: string; title: string; updated: number }> = []
  const known = new Set<string>()
  const raw = fsutil.readJson(indexPath(), 'canvas index')
  for (const item of ((raw ?? {}).projects as unknown[]) ?? []) {
    if (!isObject(item)) continue
    const pid = fsutil.safeId(item.id)
    if (!pid || known.has(pid)) continue
    known.add(pid)
    entries.push({
      id: pid,
      title: fsutil.cpSlice(String(item.title ?? ''), TITLE_MAX),
      updated: fsutil.num(item.updated, 0),
    })
  }
  const directory = paths.canvasDir()
  let files: string[] = []
  try {
    if (fs.statSync(directory).isDirectory()) {
      files = fsutil.sortPaths(fs.readdirSync(directory).filter((name) => name.endsWith('.json')))
    }
  } catch {
    files = []
  }
  for (const name of files) {
    const full = path.join(directory, name)
    const stem = path.basename(name, '.json')
    const pid = fsutil.safeId(stem)
    if (!pid || stem === 'index' || known.has(pid)) continue
    const data = fsutil.readJson(full, 'canvas')
    if (!data) continue
    entries.push({
      id: pid,
      title: fsutil.cpSlice(String(data.title ?? pid), TITLE_MAX),
      updated: fsutil.num(data.updated, 0),
    })
  }
  entries.sort((a, b) => b.updated - a.updated)
  return entries
}

/** 索引里这一条换新：索引被删过的画布从这条回到列表上。 */
export function indexTouch(
  entries: Array<{ id: string; title: string; updated: number }>,
  projectId: string,
  title: string,
  updated: number,
): Array<{ id: string; title: string; updated: number }> {
  const out = entries.filter((e) => e.id !== projectId)
  out.push({ id: projectId, title, updated })
  out.sort((a, b) => b.updated - a.updated)
  return out
}

export interface CanvasListEntry {
  id: string
  title: string
  updated: number
}

/** 画布列表：只报文件还在的那几条，文件没了的条目不往用户面前递。 */
export function canvasList(): CanvasListEntry[] {
  return indexList().filter((entry) => {
    const p = projectPath(entry.id)
    if (!p) return false
    try {
      return fs.statSync(p).isFile()
    } catch {
      return false
    }
  })
}

/** 读一张画布：缺视口与连线时回默认值，页面拿到的一定是写得动的形状。 */
export function canvasProject(id: unknown): Record<string, unknown> {
  const p = projectPath(id)
  if (!p) throw new CanvasError('id 不合法', 400, 'canvas_id_invalid')
  const data = fsutil.readJson(p, 'canvas')
  if (!data) throw new CanvasError('画布不存在或已损坏', 404, 'canvas_not_found')
  const project = cleanProject(data)
  project.id = path.basename(p, '.json')
  project.title = String(data.title ?? project.id).slice(0, TITLE_MAX)
  project.updated = fsutil.num(data.updated, 0)
  return project
}

/** 保存一张画布：没有 id 就是新建，回来的 id 页面拿去接着改。 */
export function canvasSave(payload: Record<string, unknown>): Record<string, unknown> {
  let projectId = String(payload.id ?? '').trim()
  let title = fsutil.cpSlice(String(payload.title ?? '').trim(), TITLE_MAX)
  if (!projectId) {
    // 新建：时间戳就是 id（十六进制，与参照实现同形）
    projectId = `canvas-${Math.floor(Date.now()).toString(16)}`
  }
  const p = projectPath(projectId)
  if (!p) throw new CanvasError('id 不合法', 400, 'canvas_id_invalid')
  let exists = false
  try {
    exists = fs.statSync(p).isFile()
  } catch {
    exists = false
  }
  if (!title && exists) {
    title = String((fsutil.readJson(p, 'canvas') || {}).title ?? '').slice(0, TITLE_MAX)
  }
  title = title || '未命名画布'
  const updated = Date.now() / 1000
  fsutil.writeJsonAtomic(p, { id: projectId, title, updated, ...cleanProject(payload) })
  fsutil.writeJsonAtomic(indexPath(), {
    version: 1,
    projects: indexTouch(indexList(), projectId, title, updated),
  })
  return { success: true, id: projectId, title, updated }
}

/** 重命名：画布文件里的标题与索引里那一条一起换，列表与文件才是同一个名字。 */
export function canvasRename(payload: Record<string, unknown>): Record<string, unknown> {
  const p = projectPath(payload.id)
  const title = fsutil.cpSlice(String(payload.title ?? '').trim(), TITLE_MAX)
  if (!p) throw new CanvasError('id 不合法', 400, 'canvas_id_invalid')
  if (!title) throw new CanvasError('名字不能为空', 400, 'canvas_title_empty')
  const data = fsutil.readJson(p, 'canvas')
  if (!data) throw new CanvasError('画布不存在', 404, 'canvas_not_found')
  data.title = title
  data.updated = Date.now() / 1000
  fsutil.writeJsonAtomic(p, data)
  fsutil.writeJsonAtomic(indexPath(), {
    version: 1,
    projects: indexTouch(indexList(), path.basename(p, '.json'), title, data.updated as number),
  })
  return { success: true, id: path.basename(p, '.json'), title }
}

/** 删一张画布：UI 上一次只删当前这一张，canvas/ 下别人的画布一张都不碰。 */
export function canvasDelete(payload: Record<string, unknown>): Record<string, unknown> {
  const p = projectPath(payload.id)
  if (!p) throw new CanvasError('id 不合法', 400, 'canvas_id_invalid')
  try {
    fs.unlinkSync(p)
  } catch (exc) {
    const code = (exc as NodeJS.ErrnoException).code
    if (code !== 'ENOENT') {
      throw new CanvasError(`删除失败：${String(exc)}`, 500, 'canvas_delete_failed')
    }
  }
  fsutil.writeJsonAtomic(indexPath(), {
    version: 1,
    projects: indexList().filter((e) => e.id !== path.basename(p, '.json')),
  })
  return { success: true, id: path.basename(p, '.json') }
}

/**
 * 拖进画布的素材落进输入目录：一次请求一个文件，交回的是落盘后的文件名。
 * 请求体是**原始字节**（不是 JSON）：缝层收的就是 Buffer，这里直接用。
 */
export function canvasUpload(name: unknown, body: Buffer): Record<string, unknown> {
  const [stem, ext] = fsutil.dropName(String(name ?? ''), STEM_MAX)
  if (!ext) {
    throw new CanvasError('拖进来的文件名不合法，或画布不收这个扩展名', 400, 'canvas_drop_type_unsupported')
  }
  if (body.length > MAX_UPLOAD_BYTES) {
    // 参照实现在读体之前按 content_length 拒；缝层已把体收进 Buffer —— 同值同码，晚一步拒。
    throw new CanvasError(`文件超过 ${MAX_UPLOAD_BYTES / (1024 * 1024)}MB`, 413, 'canvas_upload_too_large')
  }
  if (!body || body.length === 0) {
    throw new CanvasError('请求体为空', 400, 'canvas_upload_empty')
  }
  const dest = fsutil.uniquePath(paths.inputRoot(), stem, ext)
  fs.writeFileSync(dest, body)
  return { success: true, filename: path.basename(dest), subfolder: '', path: dest }
}