/**
 * 文件层公共件：Python 参照实现 `fsutil.py` 的逐条移植。
 *
 * 三条口径：
 * 1. **读用 BOM 容错** —— PowerShell 重定向与手工保存写出的文件带 BOM，
 *    严格解析会把 BOM 变成 JSON 错误，用户数据就此打不开。
 * 2. **写用 tmp + rename** —— 页面是「改一下就存一次」的写法，半份 JSON 留在
 *    数据根里就再也读不回来。
 * 3. **落盘文件名由 id 守门** —— id 直接拼进文件名，路径穿越在入口就挡掉。
 */
import fs from 'node:fs'
import path from 'node:path'

// 落盘 id 形态：首字符必须安全，长度封顶。画布 id、板块 id、卡片 id 共用这一形状。
export const ID_RE = /^[A-Za-z0-9_][A-Za-z0-9_-]{0,63}$/

// 三张表各司一职，口径只在这里定一次：
//   IMAGE_EXT      浏览归类 —— 浏览器能当图显示的都算图（svg/avif 也算）
//   THUMB_OK_EXT   出得了缩略图的那批 —— 决定素材卡走缩略图还是走原文件直链
//   ENGINE_REF_EXT 引擎 refs / 画布拖放收的那批 —— 落盘白名单
export const IMAGE_EXT = new Set(['.png', '.jpg', '.jpeg', '.webp', '.bmp', '.gif', '.tif', '.tiff', '.avif', '.svg', '.ico'])
export const THUMB_OK_EXT = new Set(['.png', '.jpg', '.jpeg', '.webp', '.bmp', '.gif', '.tif', '.tiff'])
export const VIDEO_EXT = new Set(['.mp4', '.mov', '.webm'])
export const AUDIO_EXT = new Set(['.wav', '.mp3', '.m4a', '.flac'])
export const TEXT_EXT = new Set(['.txt', '.md', '.json'])
export const ENGINE_IMAGE_EXT = new Set(['.png', '.jpg', '.jpeg', '.webp', '.bmp'])
export const ENGINE_REF_EXT = new Set([...ENGINE_IMAGE_EXT, ...VIDEO_EXT, ...AUDIO_EXT])
export const ALL_MEDIA_EXTENSIONS = ENGINE_REF_EXT

/** 文件层显式错误：code 原样进响应体，不粉饰成「操作失败」。 */
export class FsError extends Error {
  readonly code: string
  constructor(code: string, message: string) {
    super(message)
    this.code = code
    this.name = 'FsError'
  }
}

/** 读一份 JSON 对象：缺文件 / 坏文件 / 顶层不是对象一律回 null，调用方按「回落默认」处理。 */
export function readJson(p: string, label = ''): Record<string, unknown> | null {
  let raw: string
  try {
    raw = fs.readFileSync(p, 'utf8')
  } catch (exc) {
    const code = (exc as NodeJS.ErrnoException).code
    if (code === 'ENOENT') return null
    console.warn(`[fs] read failed ${label ? label + ' ' : ''}${p}: ${String(exc)}`)
    return null
  }
  try {
    // BOM 容错：参照实现读 utf-8-sig，这里手工剥
    const data: unknown = JSON.parse(raw.charCodeAt(0) === 0xfeff ? raw.slice(1) : raw)
    return data !== null && typeof data === 'object' && !Array.isArray(data)
      ? (data as Record<string, unknown>)
      : null
  } catch (exc) {
    console.warn(`[fs] read failed ${label ? label + ' ' : ''}${p}: ${String(exc)}`)
    return null
  }
}

/** 原子落盘：先写同目录 `.tmp` 再 rename 换过去，读侧永远拿到完整文件。 */
export function writeJsonAtomic(p: string, payload: unknown): string {
  fs.mkdirSync(path.dirname(p), { recursive: true })
  const tmp = `${p}.tmp`
  fs.writeFileSync(tmp, JSON.stringify(payload, null, 1), 'utf8')
  fs.renameSync(tmp, p)
  return p
}

/** 落盘 id 守门：只认安全形状，认不出给空串（调用方 400，绝不拼进文件名）。 */
export function safeId(raw: unknown, limit = 64): string {
  const item = String(raw ?? '').trim()
  if (item.length > limit || !ID_RE.test(item)) return ''
  return item
}

/** 数值容错：非数给默认值，NaN / Infinity 给默认值（参照实现的 `out == out` 判据不含 inf，这里一并挡掉）。 */
export function num(value: unknown, def: number): number {
  if (value === null || value === undefined) {
    // Python: float(None) 抛 → 默认；float('') 抛 → 默认
    return def
  }
  let out: number
  if (typeof value === 'number') {
    out = value
  } else if (typeof value === 'boolean') {
    out = value ? 1 : 0
  } else {
    const text = String(value).trim()
    if (text === '') return def
    out = Number(text)
    if (Number.isNaN(out)) return def
  }
  return Number.isFinite(out) ? out : def
}

export function clamp(value: number, low: number, high: number): number {
  return Math.max(low, Math.min(high, value))
}

/** 一行文案：换行压成空格，超长截断（码点口径）。 */
export function text(value: unknown, limit: number): string {
  return cpSlice(String(value ?? '').split(/\s+/).filter(Boolean).join(' '), limit)
}

/** id 列表：只留形态合格的，去重并按上限截断。 */
export function ids(values: unknown, limit: number): string[] {
  const out: string[] = []
  const list = Array.isArray(values) ? values : []
  for (const value of list) {
    const item = safeId(value)
    if (item && !out.includes(item)) out.push(item)
    if (out.length >= limit) break
  }
  return out
}

/** 严格整数：只认裸整数形态（字符串 / 数字 / 布尔），其余一律 null —— 分页族参数同一把尺。 */
export function strictInt(value: unknown): number | null {
  if (typeof value === 'number') return Number.isFinite(value) ? Math.trunc(value) : null
  if (typeof value === 'boolean') return value ? 1 : 0
  if (typeof value === 'string') {
    const t = value.trim()
    return /^[+-]?\d+$/.test(t) ? parseInt(t, 10) : null
  }
  return null
}

export function mediaExt(p: string): string {
  return path.extname(p).toLowerCase()
}

/** Python `int(st.st_mtime)` 口径：mtime 秒（截断）。响应体里的 modified 一律走这一枚。 */
export function mtimeSeconds(stat: fs.Stats): number {
  return Math.trunc(stat.mtimeMs / 1000)
}

/**
 * 目录枚举排序：Python `sorted(Path)` 在 win32 走 normcase —— **大小写不敏感**；
 * posix 才按码点。所有「参照实现 sorted(iterdir())」的落点统一走这一枚，
 * 不然 `Krea2_subject` 与 `chinese_ancient_fantasy` 两栈排序会翻面。
 */
export function sortPaths(names: readonly string[]): string[] {
  const caseInsensitive = process.platform === 'win32'
  return [...names].sort((a, b) => {
    const al = caseInsensitive ? a.toLowerCase() : a
    const bl = caseInsensitive ? b.toLowerCase() : b
    return al < bl ? -1 : al > bl ? 1 : 0
  })
}

/**
 * Python 字符串切片/长度口径：按**码点**截（JS 的 slice 按 UTF-16 单元截，
 * 星体字符会被对半劈开、长度多算）。实测对账：某预设正文 716 码点 = 720 UTF-16 单元。
 */
export function cpSlice(text: string, limit: number): string {
  const chars = [...text]
  return chars.length <= limit ? text : chars.slice(0, limit).join('')
}

/** Python `len(str)` 口径：码点数。 */
export function cpLen(text: string): number {
  return [...text].length
}

export function isMedia(p: string): boolean {
  return ALL_MEDIA_EXTENSIONS.has(mediaExt(p))
}

/**
 * 浏览归类（media.py `kind_of` 的口径）：IMAGE_EXT 是宽表（浏览器能显示的都算图），
 * 与引擎可收（ENGINE_REF_EXT，窄）是两件事。调用方给小写扩展名。
 */
export function kindOf(ext: string): string {
  if (IMAGE_EXT.has(ext)) return 'image'
  if (VIDEO_EXT.has(ext)) return 'video'
  if (AUDIO_EXT.has(ext)) return 'audio'
  if (ext === '.txt' || ext === '.md') return 'text'
  if (ext === '.json') return 'json'
  return 'other'
}

/**
 * 浏览器交出的文件名 → [落盘名干, 扩展名]：只取最后一段，扩展名不在白名单里给空。
 * 文件名会直接拼进落盘名，Windows 不吃冒号与斜杠，路径段与穿越段一律换成下划线。
 */
export function dropName(raw: string, limit = 64): [string, string] {
  const tail = String(raw ?? '').replace(/\\/g, '/').split('/').pop() || ''
  // splitext 口径：无前导点之外的点才算扩展名（'.png' 这种点文件无扩展名）
  const dot = tail.lastIndexOf('.')
  const stem = dot > 0 ? tail.slice(0, dot) : tail
  const ext = dot > 0 ? tail.slice(dot).toLowerCase() : ''
  if (!ALL_MEDIA_EXTENSIONS.has(ext)) return ['', '']
  // Python3 的 \w 是 Unicode 词字符（中文算词）：用 \p{L}\p{N} 同口径，不拿 ASCII \w 碎掉中文名
  const cleaned = cpSlice(stem.replace(/[^\p{L}\p{N}_-]+/gu, '_').replace(/^_+|_+$/g, ''), limit)
  return [cleaned || 'drop', ext]
}

/** 同名只追加序号，不覆盖已有文件。 */
export function uniquePath(directory: string, stem: string, ext: string): string {
  fs.mkdirSync(directory, { recursive: true })
  let dest = path.join(directory, `${stem}${ext}`)
  let counter = 1
  while (fs.existsSync(dest)) {
    dest = path.join(directory, `${stem}_${counter}${ext}`)
    counter += 1
  }
  return dest
}

/** 根内相对名（posix 风格，给前端拼直链用）；越界抛显式错误。 */
export function relInside(root: string, target: string): string {
  const base = path.resolve(root)
  const resolved = path.resolve(target)
  const inside = resolved === base
    || resolved.startsWith(base + path.sep)
    || (process.platform === 'win32' && resolved.toLowerCase().startsWith(base.toLowerCase() + path.sep))
  if (!inside) {
    throw new FsError('path_forbidden', `路径越出目录：${base}`)
  }
  return path.relative(base, resolved).split(path.sep).join('/')
}