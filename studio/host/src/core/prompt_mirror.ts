/**
 * 云端提示词镜像（M9f）：Python 参照实现 `prompt_mirror.py` 的逐条移植 ——
 * 带 `prompts` 标签的云端目录 → `presets/` 池的 .txt + 封面 + 标签索引。
 *
 * 三条口径：
 * 1. **只动带 `prompts` 标签的那几处镜像目录** —— 出厂预设池、`collections/` 与用户的 `custom/` 池不碰。
 * 2. **目录索引没刷到主索引当前 `rev`（断网、拉失败）时不删**：拿旧那一叠当依据删条目，一次断网清掉整池。
 * 3. **幂等**：同一条云端条目第二次镜像不重写。配对先比标题前缀，比不拢再比正文前缀。
 *
 * 与参照实现的差异（记账）：云端网络腿（main_index / dir_index / ensure_file /
 * ensure_thumb）批次 5 才接 —— 现在按「缓存为准」语义走：有缓存与参照逐位一致，
 * 没缓存显式 cloud_offline（参照断网分支同码）。
 */
import fs from 'node:fs'
import path from 'node:path'
import * as cloud from './cloud.ts'
import * as fsutil from './fsutil.ts'
import { jpegThumbBuffer } from './imaging.ts'
import * as prompts from './prompts.ts'

export const TAG_PROMPTS = cloud.TAG_PROMPTS
// 标题落进池子当名字的长度上限：与导入脚本的截法同一口径。
export const NAME_MAX = 50
// 文件系统不能要的字符、emoji 与变体选择符：与源端发布器那份 STRIP 一字不差
// （U+FE0F 变体选择符、U+200D 零宽连接符、星体 emoji 段、杂项符号段）。
const NAME_STRIP = /[\\/:*?"<>|\u0000-\u001f\u007f\ufe0f\u200d\u{1f000}-\u{1faff}\u2600-\u27bf]/gu
// 比对键只留字母数字与汉字：标题与镜像名差在标点、空白与大小写上，这些位不参与认条。
const KEY_STRIP = /[^0-9a-z\u4e00-\u9fff]+/g
// 短过这个数的键谁都像谁（"Mine" 这种整名四个字母），不拿它认条，也不拿它删条。
export const KEY_MIN = 8
// 正文前缀比不拢才判同一条的下限。
export const BODY_MIN = 120
export const TAG_MAX = 5
export const COVER_SUFFIX = '.jpg'
export const COVER_POINTER_SUFFIX = '.cover.json'
export const COVER_MAX_SIDE = 512
export const COVER_QUALITY = 85
const TAIL_LABEL = /^(说明|标签|来源)：(.*)$/

/** Python `str.splitlines()` 的断行族（空串 → 空表，与参照一致）。 */
function pySplitLines(text: string): string[] {
  if (text === '') return []
  return text.split(/[\n\r\v\f\u0085\u2028\u2029\x1c\x1d\x1e]/)
}

/** 云端标题 → 池子里那条提示词的名字：去非法字符、压空白，按词边界截短。 */
export function mirrorName(title: unknown): string {
  const base = String(title ?? '')
    .replace(NAME_STRIP, '')
    .replace(/\s+/g, ' ')
    .replace(/^[ .]+|[ .]+$/g, '')
  if (fsutil.cpLen(base) <= NAME_MAX) return base
  const cut = fsutil.cpSlice(base, NAME_MAX)
  const space = cut.lastIndexOf(' ')
  const head = space >= 0 ? cut.slice(0, space) : cut
  return head.replace(/[ .]+$/, '')
}

/** 标题 / 池里的名字 → 比对键：小写，只留字母数字与汉字。 */
export function mirrorKey(text: unknown): string {
  return String(text ?? '').toLowerCase().replace(KEY_STRIP, '')
}

/**
 * 池里那个名字与云端这条标题是不是同一条：镜像名是标题的前截，两边比前缀。
 * 短名谁都接得上前缀 —— 整名相等没有歧义，相等就认。
 */
export function mirrorIsSame(localName: unknown, title: unknown): boolean {
  const left = mirrorKey(localName)
  const right = mirrorKey(title)
  if (!left || !right) return false
  if (left === right) return true
  const short = left.length <= right.length ? left : right
  const long = left.length <= right.length ? right : left
  return short.length >= KEY_MIN && long.startsWith(short)
}

/** 目录索引那条条目的标题：旁车预览首行是 `标题：X`，旧索引没有这一行时取文件名。 */
export function rowTitle(filename: unknown, txtContent = ''): string {
  const lines = pySplitLines(String(txtContent ?? ''))
  const first = String(lines[0] ?? '').trim()
  if (first.startsWith('标题：')) return first.slice('标题：'.length).trim()
  const name = String(filename ?? '')
  return path.basename(name, path.extname(name))
}

/**
 * 旁车全文 → (标题, 正文, 标签)：正文只取 `提示词：` 那一段。
 * 尾部 `说明：` `标签：` `来源：` 那几行是发布器记的来路，不进提示词框。
 */
export function sidecarSplit(text: unknown): [string, string, string[]] {
  const lines = pySplitLines(String(text ?? ''))
  let title = ''
  let rest = lines
  if (rest.length && rest[0].startsWith('标题：')) {
    title = rest[0].slice('标题：'.length).trim()
    rest = rest.slice(1)
  }
  const work = [...rest]
  if (work.length && work[0].startsWith('提示词：')) {
    work[0] = work[0].slice('提示词：'.length)
  }
  const tags: string[] = []
  while (work.length) {
    const hit = TAIL_LABEL.exec((work[work.length - 1] as string).trim())
    if (!hit) break
    if (hit[1] === '标签') {
      tags.splice(0, 0, ...(hit[2].split(',').map((t) => t.trim()).filter(Boolean)))
    }
    work.pop()
  }
  while (work.length && !(work[work.length - 1] as string).trim()) work.pop()
  return [title, work.join('\n').trim(), tags.slice(0, TAG_MAX)]
}

/** 目录索引那条预览的正文键：预览是旁车正文的前一段，掐掉头尾记账行后仍是同一段的前缀。 */
export function bodyKey(content: unknown): string {
  return mirrorKey(sidecarSplit(content)[1])
}

/** 池里那条 .txt 的正文键；读不出来给空，这一发只按标题认它。 */
export function localBodyKey(txtPath: string): string {
  try {
    return mirrorKey(fs.readFileSync(txtPath, 'utf8'))
  } catch {
    return ''
  }
}

/**
 * 池里一个文件与云端一个条目是不是同一条：先比标题前缀，比不拢再比正文前缀。
 * 正文短于 BODY_MIN 的条不拿前缀当依据。
 */
export function pair(localName: string, localKey: string, title: string, previewKey: string): boolean {
  if (mirrorIsSame(localName, title)) return true
  return Boolean(localKey) && previewKey.length >= BODY_MIN && localKey.startsWith(previewKey)
}

/** 一个云端提示词目录在池里的两处落点：图像条 `presets/<目录>/`，视频条 `presets/video/<目录>/`。 */
export function pools(dirName: string): [string, string] {
  const base = prompts.poolDir('presets')
  return [path.join(base, dirName), path.join(base, prompts.KIND_VIDEO, dirName)]
}

/** 池里已落的镜像条目：两处池子里的 .txt（`_` 开头的是索引与记账文件，不是提示词）。 */
export function mirrorFiles(dirName: string): string[] {
  const found: string[] = []
  for (const pool of pools(dirName)) {
    try {
      if (!fs.statSync(pool).isDirectory()) continue
      for (const name of fsutil.sortPaths(fs.readdirSync(pool))) {
        if (name.toLowerCase().endsWith('.txt') && !name.startsWith('_')) {
          found.push(path.join(pool, name))
        }
      }
    } catch {
      /* 池子不在就不在 */
    }
  }
  return found
}

/** 正文旁边那张封面 sidecar：卡片只有图位与预览的入口都在它身上。 */
export function coverPath(txtPath: string): string {
  return path.join(path.dirname(txtPath), path.basename(txtPath).slice(0, -4) + COVER_SUFFIX)
}

/**
 * 把云端那张缩略图落成正文旁边的封面：512px 长边，`.tmp` 写完再换，半途断网不留半张图。
 * 缩放失败（源读不动）：原字节落盘，卡片照样有图位。
 */
export async function writeCover(src: string, cover: string): Promise<boolean> {
  let data: Buffer
  try {
    data = fs.readFileSync(src)
  } catch {
    return false
  }
  if (!data.length) return false
  const tmp = `${cover}.tmp`
  fs.mkdirSync(path.dirname(cover), { recursive: true })
  try {
    const buffer = await jpegThumbBuffer(src, COVER_MAX_SIDE, COVER_QUALITY)
    fs.writeFileSync(tmp, buffer)
  } catch {
    // 那张图读不动：落原字节，卡片照样有图位
    fs.writeFileSync(tmp, data)
  }
  fs.renameSync(tmp, cover)
  return true
}

/**
 * 把封面的来路落在它旁边那条指针里：视频池的卡片自动播的就是这条成片。
 * `subfolder` 用的是我们自己的云端坐标（`cloud/<目录>`），前端从此不认云端地址。
 */
export function writeCoverPointer(
  cover: string,
  filename: string,
  dirName: string,
  kind: string,
  size?: [number, number] | null,
): void {
  const row: Record<string, unknown> = { filename, subfolder: `cloud/${dirName}`, kind }
  if (size && size[0] > 0 && size[1] > 0) {
    row.w = Math.trunc(size[0])
    row.h = Math.trunc(size[1])
  }
  fsutil.writeJsonAtomic(
    path.join(path.dirname(cover), path.basename(cover).slice(0, -4) + COVER_POINTER_SUFFIX),
    row,
  )
}

/**
 * 标签索引按这一发镜像换新：补进来的条带云端那几枚标签，删掉的条连键一起收。
 * 索引文件读坏了不写：这一发镜像只动它自己那批键（loadTagsIndex 坏文件给空表，
 * 参照实现那 isinstance 检查在 Node 侧恒真，不另立一道门）。
 */
export function tagsApply(updates: Record<string, string[]>, drops: string[]): void {
  if (!Object.keys(updates).length && !drops.length) return
  const file = prompts.tagsFile('presets')
  const index = prompts.loadTagsIndex(file) as unknown as Record<string, unknown>
  for (const key of drops) delete index[key]
  for (const [key, tags] of Object.entries(updates)) index[key] = tags
  fsutil.writeJsonAtomic(file, index)
}

/** 主索引里带 `prompts` 标签的目录：提示词池的镜像源。 */
export function taggedDirs(index: Record<string, unknown> | null): string[] {
  return cloud.dirsOf(index).filter((name) => cloud.dirTags(index, name).includes(TAG_PROMPTS))
}

export interface MirrorResult {
  directories: number
  mirrored: number
  added: number
  removed: number
  covers: number
  offline: string[]
}

/**
 * 云端提示词目录 → 提示词池：缺的条补进池子，云端删掉的条一并从池子里收掉。
 * 断网时目录索引回落到缓存那份：照旧扫（幂等，不会重写），但**不删**（`offline` 记着这几处）。
 */
export async function syncPromptMirror(index?: Record<string, unknown> | null): Promise<MirrorResult> {
  const idx = index ?? (await cloud.mainIndex())
  const dirs = taggedDirs(idx)
  const result: MirrorResult = {
    directories: dirs.length, mirrored: 0, added: 0, removed: 0, covers: 0, offline: [],
  }
  if (!dirs.length) return result

  const updates: Record<string, string[]> = {}
  const drops: string[] = []
  for (const dirName of dirs) {
    const entry = cloud.dirEntry(idx, dirName)
    const rev = cloud.revOf(entry)
    let data: Record<string, unknown>
    try {
      data = await cloud.dirIndex(dirName)
    } catch (exc) {
      // 目录索引拿不到（断网且没缓存过）：这一处本轮不动，更不删。
      if (exc instanceof cloud.CloudError) {
        console.warn(`[prompt_mirror] 目录索引拿不到，跳过 ${dirName}：${exc.message}`)
        result.offline.push(dirName)
        continue
      }
      throw exc
    }
    const fresh = Boolean(rev) && String(data.rev ?? '') === rev
    const rows = cloud.itemsOf(data).filter((item) => String(item.filename ?? ''))
    if (!rows.length) continue
    result.mirrored += rows.length

    const titles: Record<string, string> = {}
    const previews: Record<string, string> = {}
    for (const item of rows) {
      const filename = String(item.filename)
      titles[filename] = rowTitle(filename, String(item.txt_content ?? ''))
      previews[filename] = bodyKey(String(item.txt_content ?? ''))
    }

    const [imagePool, videoPool] = pools(dirName)
    const existing = mirrorFiles(dirName).map((p) => [p, localBodyKey(p)] as [string, string])
    const taken = new Set(existing.map(([p]) => mirrorKey(path.basename(p, '.txt'))))
    const missing = rows.filter((item) => {
      const filename = String(item.filename)
      return !existing.some(([p, key]) => pair(path.basename(p, '.txt'), key, titles[filename] as string, previews[filename] as string))
    })

    for (const item of missing) {
      const filename = String(item.filename)
      const stem = path.basename(filename, path.extname(filename))
      let sidecar: string
      try {
        sidecar = await cloud.ensureFile(dirName, `${stem}.txt`)
      } catch (exc) {
        if (exc instanceof cloud.CloudError) {
          console.warn(`[prompt_mirror] 旁车取不到 ${dirName}/${stem}.txt：${exc.message}`)
          continue
        }
        throw exc
      }
      let text: string
      try {
        text = fs.readFileSync(sidecar, 'utf8')
      } catch {
        continue
      }
      const [title, body, tags] = sidecarSplit(text)
      const name = mirrorName(title || titles[filename] || '')
      if (!body || !name || taken.has(mirrorKey(name))) continue
      const isVideo = String(item.type ?? '') === 'video'
      const pool = isVideo ? videoPool : imagePool
      fs.mkdirSync(pool, { recursive: true })
      const target = path.join(pool, `${name}.txt`)
      const tmp = `${target}.tmp`
      fs.writeFileSync(tmp, `${body}\n`, 'utf8')
      fs.renameSync(tmp, target)
      taken.add(mirrorKey(name))
      updates[`${isVideo ? `${prompts.KIND_VIDEO}/` : ''}${dirName}/${name}`] = tags
      result.added += 1
      const thumbRel = String(item.thumbnail ?? '')
      if (thumbRel) {
        const cover = coverPath(target)
        try {
          const thumb = await cloud.ensureThumb(thumbRel, rev)
          if (await writeCover(thumb, cover)) {
            result.covers += 1
            writeCoverPointer(cover, filename, dirName, isVideo ? 'video' : 'image')
          }
        } catch (exc) {
          if (exc instanceof cloud.CloudError) {
            console.warn(`[prompt_mirror] 封面取不到 ${thumbRel}：${exc.message}`)
          } else {
            throw exc
          }
        }
      }
    }

    // 图位补齐：上一发只落了 .txt 的条目在这一发把图补上；正文对上多条就不动，宁缺不猜。
    for (const [p, key] of existing) {
      const cover = coverPath(p)
      if (isFile(cover)) continue
      const hits = rows.filter((item) => pair(
        path.basename(p, '.txt'), key,
        titles[String(item.filename)] as string, previews[String(item.filename)] as string,
      ))
      const thumbRel = hits.length === 1 ? String((hits[0] as Record<string, unknown>).thumbnail ?? '') : ''
      if (!thumbRel) continue
      try {
        const thumb = await cloud.ensureThumb(thumbRel, rev)
        if (await writeCover(thumb, cover)) {
          result.covers += 1
          writeCoverPointer(cover, String((hits[0] as Record<string, unknown>).filename), dirName,
            String((hits[0] as Record<string, unknown>).type ?? '') === 'video' ? 'video' : 'image')
        }
      } catch (exc) {
        if (exc instanceof cloud.CloudError) continue
        throw exc
      }
    }

    if (!fresh) {
      // 手上这份目录索引不是主索引当前那一版（断网回落）：拿它当依据删条目，一次断网清掉整池。
      console.warn(`[prompt_mirror] ${dirName} 的目录索引不是当前 rev，本轮不删`)
      if (!result.offline.includes(dirName)) result.offline.push(dirName)
      continue
    }
    for (const [p, key] of existing) {
      const name = path.basename(p, '.txt')
      if (Object.entries(titles).some(([filename, title]) => pair(name, key, title, previews[filename] as string))) {
        continue
      }
      try {
        fs.unlinkSync(p)
      } catch {
        continue
      }
      const cover = coverPath(p)
      try {
        fs.unlinkSync(cover)
      } catch {
        /* missing_ok */
      }
      const pointer = path.join(path.dirname(cover), path.basename(cover).slice(0, -4) + COVER_POINTER_SUFFIX)
      try {
        fs.unlinkSync(pointer)
      } catch {
        /* missing_ok */
      }
      result.removed += 1
      drops.push(`${dirName}/${name}`, `${prompts.KIND_VIDEO}/${dirName}/${name}`)
    }
  }

  tagsApply(updates, drops)
  if (result.added || result.removed) {
    console.info(`[prompt_mirror] 镜像 ${result.directories} 处目录：+${result.added} −${result.removed} 封面 ${result.covers}`)
  }
  return result
}

function isFile(p: string): boolean {
  try {
    return fs.statSync(p).isFile()
  } catch {
    return false
  }
}