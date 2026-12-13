/**
 * 素材寻址子集：Python 参照实现 `media.py` 里被词库/封面链吃的那几枚的移植。
 * 批次 4 把 media.py 整份（路由 / 缩略图 / 归类视图）搬进来时在这份上续，不另起炉灶。
 */
import fs from 'node:fs'
import path from 'node:path'
import * as cloud from './cloud.ts'
import * as fsutil from './fsutil.ts'
import * as mediaDirs from './media_dirs.ts'
import * as paths from './paths.ts'

// 四棵固定根：坐标首段认这一份，外加自定义根短 id（`d-…`）。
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

/**
 * `"gallery/sub/a.png"` → `("gallery", "sub/a.png")`；认不出给 null。
 *
 * 只看形状，不查注册表：摘掉一条目录后旧坐标照样解析得出，由 `rootDir` 那一层显式说
 * 「这一条根没了」—— 形状闸与存在闸各管各的，报错才指得清是哪一发。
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

/**
 * 根名 → 根目录，顺手建出来（空根是常态，不是错误）。不认识给 null。
 * 自定义根（`d-…`）不建目录：目录被用户删掉就是「这条根没了」。
 */
export function rootDir(rootId: unknown): string | null {
  const getter = ROOTS[String(rootId ?? '')]
  if (getter === undefined) return mediaDirs.customDir(rootId)
  const directory = getter()
  fs.mkdirSync(directory, { recursive: true })
  return directory
}

/** 素材直链拼接（`assetUrl` 同口径）：token 只有服务端知道，前端不碰拼址。 */
export function assetUrl(
  rootId: string,
  rel: string,
  mode: string,
  token = '',
  w = 0,
  local = false,
): string {
  let query = `id=${cloud.pyQuote(`${rootId}/${rel}`, '~')}&mode=${mode}`
  if (w) query += `&w=${Math.trunc(w)}`
  if (local) query += '&local=1'
  if (token) query += `&neo_token=${cloud.pyQuote(token)}`
  return `/studio/media/asset?${query}`
}

/**
 * 握手 token 缝：批次 6 的 handoff 接入后填真 token；在那之前恒空串 ——
 * 回环对端不吃 token 校验（参照实现同口径），词库直链在干净数据根下也不带 token。
 */
export function requestToken(token = ''): string {
  return token
}

/** 浏览归类口径与 fsutil.kindOf 同源（cloud.item_kind 也吃这一份）。 */
export function kindOf(ext: string): string {
  return fsutil.kindOf(ext)
}

/** `Path.with_suffix` 口径：前导点文件（`.txt`）没有扩展名，整名当 stem。 */
export function withSuffix(p: string, suffix: string): string {
  const dir = path.dirname(p)
  const base = path.basename(p)
  const dot = base.lastIndexOf('.')
  const stem = dot > 0 ? base.slice(0, dot) : base
  return path.join(dir, stem + suffix)
}