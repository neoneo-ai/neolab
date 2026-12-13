/**
 * 参考素材上传：Python 参照实现 `uploads.py` 的逐条移植。
 *
 * 引擎的 refs / first_frame / ref_images 只吃磁盘路径；用户在桌面端选的是本地文件。
 * 这一层把上传落成路径，填进引擎请求体即可（引擎契约不动）。
 *
 * M9b 口径归一：扩展名白名单不再本地定义一份，只认 fsutil.ENGINE_REF_EXT ——
 * 浏览归类（IMAGE_EXT，宽）与引擎可收（ENGINE_REF_EXT，窄）是两件事。
 */
import fs from 'node:fs'
import path from 'node:path'
import * as fsutil from './fsutil.ts'
import {
  AUDIO_EXT, ENGINE_IMAGE_EXT, ENGINE_REF_EXT, VIDEO_EXT,
} from './fsutil.ts'

export const ALLOWED_EXT = ENGINE_REF_EXT
export const MAX_BYTES = 64 * 1024 * 1024
const UNSAFE = /[^A-Za-z0-9._-]/g

export class UploadError extends Error {
  readonly code: string
  constructor(code: string, message: string) {
    super(message)
    this.code = code
    this.name = 'UploadError'
  }
}

export function kindOf(ext: string): string {
  if (ENGINE_IMAGE_EXT.has(ext)) return 'image'
  if (VIDEO_EXT.has(ext)) return 'video'
  if (AUDIO_EXT.has(ext)) return 'audio'
  return 'unknown'
}

/** 只取 basename，并把不安全字符换成下划线 —— 上传名不参与路径构造。 */
export function sanitizeName(filename: string): string {
  const base = (filename || '').replace(/\\/g, '/').split('/').pop()?.trim() || ''
  if (!base) {
    throw new UploadError('upload_name_missing', '上传文件名为空')
  }
  // rpartition('.') 口径：最后一个点分家；'.png' 这种点文件 stem 为空、ext 算数
  const dot = base.lastIndexOf('.')
  const stem0 = dot >= 0 ? base.slice(0, dot) : base
  const ext = dot >= 0 ? `.${base.slice(dot + 1).toLowerCase()}` : ''
  const stem = fsutil.cpSlice(stem0.replace(UNSAFE, '_'), 48) || 'file'
  if (!ALLOWED_EXT.has(ext)) {
    throw new UploadError('upload_type_unsupported', `不支持的素材类型：${ext || '(无扩展名)'}`)
  }
  return `${stem}${ext}`
}

export interface SavedUpload {
  path: string
  name: string
  size: number
  kind: string
}

export function saveUpload(uploadsRoot: string, filename: string, data: Buffer, seq: number): SavedUpload {
  if (!data || data.length === 0) {
    throw new UploadError('upload_empty', '上传内容为空')
  }
  if (data.length > MAX_BYTES) {
    throw new UploadError('upload_too_large', `上传超过 ${MAX_BYTES / (1024 * 1024)} MiB 上限`)
  }
  const name = sanitizeName(filename)
  fs.mkdirSync(uploadsRoot, { recursive: true })
  // 加序号前缀：同名不覆盖，产物名可预期。
  const target = path.join(uploadsRoot, `${String(seq).padStart(4, '0')}-${name}`)
  fs.writeFileSync(target, data)
  return {
    path: target,
    name: path.basename(target),
    size: data.length,
    kind: kindOf(path.extname(target).toLowerCase()),
  }
}