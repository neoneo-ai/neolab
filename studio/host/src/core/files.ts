/**
 * 产物与输入素材文件服务：Python 参照实现 `files.py` 的逐条移植。
 *
 * 两根都只允许各自根目录内的相对名：绝对路径、盘符、UNC、`..` 一律拒。
 * 引擎侧只把产物落盘，UI 要出图得有个能取文件的口 —— 这一层补上，不改引擎契约。
 */
import fs from 'node:fs'
import path from 'node:path'

// 素材直链的类型表：浏览侧认得到的扩展名，这里就要发得出对应的类型。
// 缺一项，直链就吃 file_type_unsupported —— 前端表现为破图/播不了。
export const MEDIA_TYPES: Record<string, string> = {
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.bmp': 'image/bmp',
  '.gif': 'image/gif',
  '.avif': 'image/avif',
  '.svg': 'image/svg+xml',
  '.tif': 'image/tiff',
  '.tiff': 'image/tiff',
  '.ico': 'image/vnd.microsoft.icon',
  '.mp4': 'video/mp4',
  '.mov': 'video/quicktime',
  '.webm': 'video/webm',
  '.mp3': 'audio/mpeg',
  '.m4a': 'audio/mp4',
  '.wav': 'audio/wav',
  '.flac': 'audio/flac',
  '.json': 'application/json',
  '.txt': 'text/plain; charset=utf-8',
  '.md': 'text/markdown; charset=utf-8',
}

export class FileError extends Error {
  readonly code: string
  constructor(code: string, message: string) {
    super(message)
    this.code = code
    this.name = 'FileError'
  }
}

export function mediaType(p: string): string {
  const ctype = MEDIA_TYPES[path.extname(p).toLowerCase()]
  if (ctype === undefined) {
    throw new FileError('file_type_unsupported', `不支持的产物类型：${path.extname(p)}`)
  }
  return ctype
}

/** 错误码 → 状态码（service.py `_file_response` 同口径；其余 400）。 */
export function fileErrorStatus(code: string): number {
  return code === 'file_not_found' ? 404 : code === 'path_forbidden' ? 403 : 400
}

/**
 * 把相对名解析成 root 内的真实文件；越界与不存在都是显式错误。
 * 产物根与输入根共用这一条：绝对路径 / 盘符 / UNC / `..` 一律 403，不静默截断。
 */
export function resolveIn(root: string, name: string, label = '产物'): string {
  if (!name) {
    throw new FileError('file_name_missing', `${label}名为空`)
  }
  const raw = name.replace(/\\/g, '/')
  // 绝对路径 / 盘符 / UNC 一律拒：文件名只允许相对名。
  if (raw.startsWith('/') || raw.startsWith('//') || (raw.length > 1 && raw[1] === ':')) {
    throw new FileError('path_forbidden', '文件名不允许是绝对路径')
  }
  if (raw.split('/').includes('..')) {
    throw new FileError('path_forbidden', '文件名不允许包含 ..')
  }
  const base = path.resolve(root)
  const target = path.resolve(base, raw)
  const inside = target === base
    || target.startsWith(base + path.sep)
    || (process.platform === 'win32' && target.toLowerCase().startsWith(base.toLowerCase() + path.sep))
  if (!inside) {
    throw new FileError('path_forbidden', `${label}路径越出目录：${base}`)
  }
  let isFile = false
  try {
    isFile = fs.statSync(target).isFile()
  } catch {
    isFile = false
  }
  if (!isFile) {
    throw new FileError('file_not_found', `${label}不存在：${name}`)
  }
  return target
}

/** 产物名 → out_root 内的真实文件（旧调用点）。 */
export function resolveArtifact(outRoot: string, name: string): string {
  return resolveIn(outRoot, name, '产物')
}