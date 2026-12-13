/**
 * 自定义素材目录（M9g）：Python 参照实现 `media_dirs.py` 的逐条移植 ——
 * 用户自己挂进来的浏览根，坐标是短 id `d-<10 hex>`。
 *
 * 三条口径：
 * 1. 挂入时校验（绝对路径 / 存在 / 是目录 / 不与固定根重复），写盘只在通过之后。
 * 2. 摘掉只摘配置，**不碰磁盘** —— 里面是用户自己的文件（源端同口径）。
 * 3. 目录被用户删掉就是「这条根没了」：显式报错，不给一张静默的空页。
 *
 * 缓存以配置文件的 `(mtime, size)` 为键：素材页每张卡、每条直链都要读这份表，
 * 不能每次开文件。`paths.saveConfig` 落盘后 stamp 自然变。
 */
import crypto from 'node:crypto'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import * as paths from './paths.ts'

export const ID_PREFIX = 'd-'
export const ID_HEX_LEN = 10
export const DIRS_KEY = 'media_dirs'
export const DIRS_MAX = 24
export const ROW_FIELDS = ['id', 'path', 'label'] as const

export interface CustomDirRow {
  id: string
  path: string
  label: string
  exists: boolean
  key?: string
}

/**
 * 路径归一键：UNC 只做小写字符串，本地路径 resolve() 后小写。
 * **不能对 UNC 调 resolve()** —— 共享掉线时它会抛（源端注释写明踩过这一发）。
 */
export function dirKey(raw: unknown): string {
  const text = String(raw ?? '').trim().replace(/^"+|"+$/g, '').replace(/^'+|'+$/g, '')
  if (!text) return ''
  if (text.startsWith('\\\\')) return text.replace(/[\\/]+$/, '').toLowerCase()
  try {
    const expanded = text.startsWith('~') ? path.join(os.homedir(), text.slice(1)) : text
    return path.resolve(expanded).toLowerCase()
  } catch {
    return text.replace(/[\\/]+$/, '').toLowerCase()
  }
}

/** 四棵固定根的归一键：自定义目录挂到它们上面就是重复。 */
export function fixedDirKeys(): Set<string> {
  return new Set(
    [paths.galleryDir(), paths.outRoot(), paths.inputRoot(), paths.cloudDir()]
      .map((getter) => dirKey(getter)),
  )
}

/** 归一键 → 根名：同一条目录永远得同一个 id。 */
export function dirId(key: string): string {
  return ID_PREFIX + crypto.createHash('sha1').update(key, 'utf8').digest('hex').slice(0, ID_HEX_LEN)
}

/** 这一看就是自定义根的坐标（不查注册表，纯形状）：前端与 `parseId` 都靠它放行。 */
export function isCustomId(rootId: unknown): boolean {
  return String(rootId ?? '').startsWith(ID_PREFIX)
}

interface RawRow {
  id: string
  path: string
  key: string
  label: string
}

/** 配置里的条目（不过滤存在与否）：写侧要拿它做增删的账。 */
function rows(): RawRow[] {
  const raw = paths.loadConfig()[DIRS_KEY]
  const list = Array.isArray(raw) ? raw : []
  const out: RawRow[] = []
  const seen = new Set<string>()
  for (const row of list) {
    if (row === null || typeof row !== 'object' || Array.isArray(row)) continue
    const item = row as Record<string, unknown>
    const dirPath = String(item.path ?? '').trim()
    const key = dirKey(dirPath)
    // 没落点的、归一后重复的、形状不对的一律不认：配置被手改坏也不给静默空根。
    if (!key || seen.has(key)) continue
    seen.add(key)
    out.push({
      id: String(item.id ?? '').trim() || dirId(key),
      path: dirPath,
      key,
      label: String(item.label ?? '').trim() || path.basename(dirPath),
    })
  }
  return out
}

interface Stamp {
  mtimeMs: number
  size: number
}

function stamp(): Stamp | null {
  try {
    const st = fs.statSync(paths.configPath())
    return { mtimeMs: st.mtimeMs, size: st.size }
  } catch {
    return null
  }
}

const CACHE: { stamp?: Stamp | null; rows?: CustomDirRow[] } = {}

/**
 * 当前自定义根：`[{id, path, label, exists}]`，按标签排序（卡片顺序稳定）。
 * `exists` 照实写：网络共享掉线、目录被删都要让前端看得见「这一条现在打不开」。
 */
export function customDirs(): CustomDirRow[] {
  const st = stamp()
  if (CACHE.stamp !== undefined && CACHE.rows !== undefined
    && ((st === null && CACHE.stamp === null)
      || (st !== null && CACHE.stamp !== null && st.mtimeMs === CACHE.stamp.mtimeMs && st.size === CACHE.stamp.size))) {
    return CACHE.rows
  }
  const list: CustomDirRow[] = rows().map((row) => ({
    id: row.id,
    path: row.path,
    label: row.label,
    exists: isDir(row.path),
  }))
  list.sort((a, b) => {
    const al = a.label.toLowerCase()
    const bl = b.label.toLowerCase()
    if (al !== bl) return al < bl ? -1 : 1
    return a.id < b.id ? -1 : a.id > b.id ? 1 : 0
  })
  CACHE.stamp = st
  CACHE.rows = list
  return list
}

function isDir(p: string): boolean {
  try {
    return fs.statSync(p).isDirectory()
  } catch {
    return false
  }
}

export function customIds(): string[] {
  return customDirs().map((row) => row.id)
}

/** 自定义根 id → 目录。不认识 / 目录没了都给 null（调用方显式报错）。 */
export function customDir(rootId: unknown): string | null {
  if (!isCustomId(rootId)) return null
  for (const row of customDirs()) {
    if (row.id === String(rootId)) return row.exists ? row.path : null
  }
  return null
}

function writeRows(list: RawRow[]): void {
  paths.saveConfig({
    [DIRS_KEY]: list.map((row) => Object.fromEntries(ROW_FIELDS.map((field) => [field, row[field]]))),
  })
}

/** 挂一条目录：`(条目, 错误)`。校验全在这一层，写盘只在通过之后。 */
export function addDir(raw: unknown): [CustomDirRow | null, string] {
  const text = String(raw ?? '').trim().replace(/^"+|"+$/g, '').replace(/^'+|'+$/g, '')
  if (!text) return [null, '目录路径为空']
  const expanded = text.startsWith('~') ? path.join(os.homedir(), text.slice(1)) : text
  if (!path.isAbsolute(expanded)) return [null, `目录路径要绝对路径：${text}`]
  const target = path.resolve(expanded)
  const key = dirKey(text)
  if (fixedDirKeys().has(key)) return [null, `这一条已经是固定根，不用重复挂：${target}`]
  let exists = false
  try {
    exists = fs.existsSync(target)
  } catch {
    exists = false
  }
  if (!exists) return [null, `目录不存在：${target}`]
  if (!isDir(target)) return [null, `这一条不是目录：${target}`]
  const list = rows()
  for (const row of list) {
    if (row.key === key) {
      // 幂等：同一条目录重复挂不报错，也不写第二份账。
      return [{ id: row.id, path: row.path, label: row.label, exists: true }, '']
    }
  }
  if (list.length >= DIRS_MAX) return [null, `自定义目录最多 ${DIRS_MAX} 条（先摘掉不用的）`]
  const entry: RawRow = {
    id: dirId(key),
    path: target,
    key,
    label: path.basename(target) || target,
  }
  writeRows([...list, entry])
  return [{ id: entry.id, path: entry.path, label: entry.label, exists: true }, '']
}

/** 摘一条目录：认 id 也认路径。只摘配置，不碰磁盘。返回 `(id, 错误)`。 */
export function removeDir(raw: unknown): [string, string] {
  const needle = String(raw ?? '').trim()
  if (!needle) return ['', '要摘的目录为空']
  const list = rows()
  if (isCustomId(needle)) {
    const hit = list.find((row) => row.id === needle)
    if (!hit) return ['', `没有这条自定义目录：${needle}`]
    writeRows(list.filter((row) => row.id !== needle))
    return [hit.id, '']
  }
  const key = dirKey(needle)
  const hit = list.find((row) => row.key === key)
  if (!hit) return ['', `没有这条自定义目录：${needle}`]
  writeRows(list.filter((row) => row.key !== key))
  return [hit.id, '']
}

/** 给 `/studio/media/roots` 与目录管理弹窗的条目：带 `custom` 标记。 */
export function dirsPayload(): Array<Record<string, unknown>> {
  return customDirs().map((row) => ({
    id: row.id, label: row.label, path: row.path, exists: row.exists, custom: true,
  }))
}

/** 清缓存：测试与「换了整份配置」的场合用。 */
export function resetCustomDirsCache(): void {
  delete CACHE.stamp
  delete CACHE.rows
}