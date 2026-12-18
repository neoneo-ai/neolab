/**
 * 提示词库：Python 参照实现 `prompts.py` 的逐条移植。
 *
 * 词库形态（`data/prompts/`）：
 *
 * | 形态           | 落点                                        | 谁往里写        |
 * | -------------- | ------------------------------------------- | --------------- |
 * | 预设池（只读） | `presets/<目录>/<条>.txt`                   | 云端镜像        |
 * | 自定义池       | `custom/<条>.txt`、`custom/video/<条>.txt`  | 用户与迁移链    |
 * | 标签索引       | `presets/_tags_index.json`、`custom/_tags_index.json` | 镜像与写侧 |
 * | 封面 sidecar   | `<条>.jpg` + `<条>.cover.json`              | 镜像与写侧      |
 * | 分家标记       | `custom/_kind_split.json`                   | 旧平铺分家那一次 |
 *
 * 三条口径：
 * 1. 扫描名 = 池内相对名（`人物/武士`、`video/couple/地铁`）。首段 `video/` 是池子标记。
 * 2. 整篇正文不在列表里读：列表扫的是目录，摘要只按名字开那一页的文件。
 * 3. 以 `_` 开头的文件是索引与记账，不是提示词。
 *
 * 与参照实现的差异（记账）：
 * - rglob 枚举序：Python 按文件系统序，这里排序后走（集合一致、序确定，抽样本就随机）；
 * - `_read_text` 的 `errors="ignore"`：Node 的 utf8 解码用替换符，坏文件文案有差；
 * - 随机抽样：Python `random` 与 JS `Math.random` 不同源，只保「不重复 / 条数 / 出自池子」；
 * - 云端指针的直链翻址走 media/cloud 读侧子集（批次 3 只认已落盘缓存，不联网）。
 */
import fs from 'node:fs'
import path from 'node:path'
import * as cloud from './cloud.ts'
import * as files from './files.ts'
import * as fsutil from './fsutil.ts'
import { writeJpegSidecar } from './imaging.ts'
import * as media from './media.ts'
import * as paths from './paths.ts'

export const PREVIEW_CHARS = 220
export const PREVIEW_MAX_NAMES = 60
export const RANDOM_MAX = 16
export const LINES_LIMIT_MAX = 1000
export const COVER_SUFFIX = '.jpg'
export const COVER_EXTS = ['.jpg', '.jpeg', '.png', '.webp']
export const COVER_SOURCE_SUFFIX = '.cover.json'
export const COVER_MAX_SIDE = 512
export const COVER_QUALITY = 85
export const TAGS_FILENAME = '_tags_index.json'
export const KIND_SPLIT_FILENAME = '_kind_split.json'
export const KIND_VIDEO = 'video'
export const KIND_IMAGE = 'image'
export const SOURCES = ['custom', 'presets'] as const

// 写侧：存一条提示词的封顶。名字最多 6 段、正文 20000 字。
export const PROMPT_TEXT_MAX = 20000
export const NAME_SEG_MAX = 60
export const NAME_SEGMENTS_MAX = 6
export const SAVE_SOURCES = ['custom', KIND_VIDEO] as const

export class PromptError extends Error {
  readonly code: string
  readonly status: number
  constructor(message: string, status = 400, code = 'prompts_bad_request') {
    super(message)
    this.code = code
    this.status = status
    this.name = 'PromptError'
  }
}

export function promptsRoot(): string {
  const root = paths.promptsDir()
  fs.mkdirSync(root, { recursive: true })
  return root
}

/** 一个来源的池根：presets 是云端镜像的落点（只读），custom 是用户自己的。 */
export function poolDir(source: string): string {
  const directory = path.join(promptsRoot(), SOURCES.includes(source as (typeof SOURCES)[number]) ? source : 'custom')
  fs.mkdirSync(directory, { recursive: true })
  return directory
}

/** 来源对应的标签索引：presets 与 custom 各一份。 */
export function tagsFile(source: string): string {
  return path.join(poolDir(source), TAGS_FILENAME)
}

/** 一份标签索引：文件缺失或被写坏时当空表，不阻断条目扫描。 */
export function loadTagsIndex(p: string): Record<string, string[]> {
  const raw = fsutil.readJson(p, 'prompt tags')
  if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) return {}
  const out: Record<string, string[]> = {}
  for (const [name, value] of Object.entries(raw)) {
    const key = fsutil.text(name, 200).replace(/^\/+|\/+$/g, '')
    const tags = (Array.isArray(value) ? value : [])
      .map((tag) => fsutil.text(tag, 40))
      .filter((tag) => tag)
    if (key && tags.length) out[key] = tags
  }
  return out
}

/** 标签索引原子写：`.tmp` 落全再换，半途断盘不会留下一份坏索引。 */
export function saveTagsIndex(p: string, index: Record<string, unknown>): void {
  fsutil.writeJsonAtomic(p, index)
}

function readText(p: string): string {
  try {
    return fs.readFileSync(p, 'utf8').trim()
  } catch {
    return ''
  }
}

/** 正文旁边那张封面 sidecar：`<条>.jpg`（源端口径），旧形状的 png/webp 一并认。 */
export function coverOf(txtPath: string): string | null {
  const stem = media.withSuffix(txtPath, '')
  for (const ext of COVER_EXTS) {
    const candidate = media.withSuffix(stem, ext)
    try {
      if (fs.statSync(candidate).isFile()) return candidate
    } catch {
      /* 这一级没有，下一级 */
    }
  }
  return null
}

/**
 * 封面那条指针（`<条>.cover.json`）：视频池卡片自动播的就是它记的那条成片。
 * 指针记的是云端来路，这里翻成自己的直链（`local=1` 只吃本机缓存那份）——
 * 前端从此不认云端地址，也不联网。云端来路顺手带一枚 `cached`。
 */
export function coverMediaOf(cover: string, token = ''): Record<string, unknown> {
  const data = fsutil.readJson(
    path.join(path.dirname(cover), `${path.basename(cover, path.extname(cover))}${COVER_SOURCE_SUFFIX}`),
    'prompt cover source',
  )
  if (data === null || !data.filename) return {}
  const filename = String(data.filename)
  const subfolder = String(data.subfolder ?? '').replace(/^\/+|\/+$/g, '')
  const mediaRow: Record<string, unknown> = {
    filename,
    subfolder,
    kind: data.kind === 'image' || data.kind === 'video' ? data.kind : 'image',
  }
  const width = data.w
  const height = data.h
  if (Number.isInteger(width) && Number.isInteger(height) && (width as number) > 0 && (height as number) > 0) {
    mediaRow.w = width
    mediaRow.h = height
  }
  if (subfolder.startsWith('cloud/')) {
    const name = subfolder.slice('cloud/'.length)
    const rel = `${name}/${filename}`
    mediaRow.src = media.assetUrl('cloud', rel, 'file', token, 0, true)
    mediaRow.url = media.assetUrl('cloud', rel, 'thumb', token, 0, true)
    // 没缓存那发：灯箱要原图就走按需下载那条链（local=0，路由吃云端流），
    // 不落 512 sidecar 充数 —— 同一扇灯箱里来路不一是最眼的歧义。
    mediaRow.src_cloud = media.assetUrl('cloud', rel, 'file', token, 0, false)
    mediaRow.cached = cloud.cachedFile(name, filename) !== null
    if (mediaRow.kind === 'video') {
      // 卡片自动播吃发布侧压好的那一片：这一条**不**走 local=1（预览小片按需下载才铺得开）。
      // 只认落盘的目录索引（不联网）：索引没缓存过就不发这一条，卡片落静封面，不留 404。
      let hasPreview = false
      try {
        hasPreview = Boolean(String(cloud.findItem(name, filename).preview ?? ''))
      } catch {
        hasPreview = false
      }
      if (hasPreview) {
        mediaRow.preview_src = media.assetUrl('cloud', rel, 'preview', token)
      }
    }
  } else if (subfolder !== '') {
    // 本地素材那发封面：指针记的是完整坐标（`<根>/<相对路径>`），翻成本机直链 ——
    // 灯箱要的是原图，不是 512 sidecar；根认不出就空着（前端落 sidecar 兜底）。
    const at = subfolder.indexOf('/')
    const rootId = at < 0 ? subfolder : subfolder.slice(0, at)
    const relInRoot = [at < 0 ? '' : subfolder.slice(at + 1), filename].filter(Boolean).join('/')
    try {
      mediaRow.src = media.assetUrl(rootId, relInRoot, 'file', token, 0, true)
      mediaRow.url = media.assetUrl(rootId, relInRoot, 'thumb', token, 0, true)
      mediaRow.cached = true
    } catch {
      /* 根认不出：指针留着，前端落 sidecar 兜底 */
    }
  }
  return mediaRow
}

/** 递归找一份池根下的全部 `.txt`（排序走，序确定）。 */
function walkTxt(base: string): string[] {
  const out: string[] = []
  const stack = [base]
  while (stack.length) {
    const dir = stack.pop() as string
    let entries: fs.Dirent[]
    try {
      entries = fs.readdirSync(dir, { withFileTypes: true })
    } catch {
      continue
    }
    for (const entry of entries) {
      const full = path.join(dir, entry.name)
      if (entry.isDirectory()) stack.push(full)
      else if (entry.isFile() && entry.name.toLowerCase().endsWith('.txt')) out.push(full)
    }
  }
  return fsutil.sortPaths(out)
}

export interface PromptRow {
  name: string
  source: string
  tags: string[]
  size: number
  modified: number
  _mtime: number
  has_cover: boolean
  cover_v: number
  cover?: string
  cover_media?: Record<string, unknown>
  dir_cover?: { filename: string; subfolder: string; cover_url: string }
}

/** 一个来源的全部条目：扫描名、标签、来源、体积与修改时间、封面与封面指针。 */
export function scanPrompts(source: string, token = ''): PromptRow[] {
  const base = poolDir(source)
  const tags = loadTagsIndex(tagsFile(source))
  const rows: PromptRow[] = []
  for (const full of walkTxt(base)) {
    const rel = path.relative(base, full).split(path.sep).join('/')
    const name = path.basename(full)
    if (name.startsWith('_') || rel.includes('/_')) continue
    const st = fs.statSync(full)
    const scanName = rel.slice(0, -4)
    const row: PromptRow = {
      name: scanName,
      source,
      tags: tags[scanName] ?? [],
      size: st.size,
      modified: fsutil.mtimeSeconds(st),
      _mtime: fsutil.mtimeSeconds(st),
      has_cover: false,
      cover_v: 0,
    }
    const cover = coverOf(full)
    if (cover !== null) {
      row.has_cover = true
      // cover 是 sidecar 的文件名（源端口径：有封面就是真名，空就是没有）。
      row.cover = path.basename(cover)
      row.cover_v = fsutil.mtimeSeconds(fs.statSync(cover))
      const mediaRow = coverMediaOf(cover, token)
      if (Object.keys(mediaRow).length) row.cover_media = mediaRow
    }
    rows.push(row)
  }
  return rows
}

/**
 * 预设池里没封面 sidecar 的条目补上云端目录那张封面（只读本地缓存的主索引，不发网络请求）。
 * 镜像写过的条目自带 sidecar；镜像没跑过的条目从此也有图位。
 */
export function attachDirCovers(entries: PromptRow[], token = ''): void {
  const index = cloud.mainIndexCached()
  if (!index) return
  const byPool = new Map<string, [string, string]>()
  for (const name of cloud.dirsOf(index)) {
    if (!cloud.dirTags(index, name).includes(cloud.TAG_PROMPTS)) continue
    const entry = cloud.dirEntry(index, name)
    const rev = String(entry.rev ?? entry.generated_at ?? '')
    const covers = Array.isArray(entry.covers) ? entry.covers : []
    for (const item of covers) {
      const thumbRel = item !== null && typeof item === 'object'
        ? String((item as Record<string, unknown>).thumbnail ?? '')
        : ''
      if (thumbRel) {
        byPool.set(name.toLowerCase(), [cloud.thumbUrl(thumbRel, rev, token), thumbRel])
        break
      }
    }
  }
  if (!byPool.size) return
  for (const row of entries) {
    const name = String(row.name ?? '')
    if (row.has_cover || name.includes('/')) continue
    const hit = byPool.get(name.toLowerCase())
    if (hit) {
      const [url, thumbRel] = hit
      // filename 是这一位的门：前端认「有文件名才算有一张目录封面」。
      row.dir_cover = {
        filename: thumbRel.split('/').pop() as string,
        subfolder: `cloud/${name}`,
        cover_url: url,
      }
    }
  }
}

/** 整份条目：custom 在前、presets 在后，组内按修改时间倒序。 */
export function listPromptEntries(token = ''): PromptRow[] {
  const groups = [scanPrompts('custom', token), scanPrompts('presets', token)]
  for (const group of groups) {
    group.sort((a, b) => b.modified - a.modified)
  }
  const combined = [...groups[0], ...groups[1]]
  attachDirCovers(combined, token)
  return combined
}

/**
 * 扫描名 → .txt 物理路径：`presets/` 前缀认预设池，其余 custom 优先、presets 兜底。
 * 越界判定走 `files.resolveIn`：绝对路径 / 盘符 / `..` 全在这一道挡掉。
 */
export function resolvePromptFile(name: unknown): string | null {
  const raw = String(name ?? '').replace(/\\/g, '/').replace(/^\/+|\/+$/g, '')
  if (!raw) return null
  let bases: string[]
  let rest = raw
  if (raw.startsWith('presets/')) {
    bases = [poolDir('presets')]
    rest = raw.slice('presets/'.length)
  } else {
    bases = [poolDir('custom'), poolDir('presets')]
  }
  for (const base of bases) {
    try {
      return files.resolveIn(base, `${rest}.txt`, '提示词')
    } catch (exc) {
      if (exc instanceof files.FileError) continue
      throw exc
    }
  }
  return null
}

/** 按扫描名读整篇正文：选中那一发才打开文件。 */
export function readPromptText(name: string): string | null {
  const target = resolvePromptFile(name)
  if (target === null) return null
  return readText(target)
}

/** 一批提示词的卡片摘要：正文压成一行、截到 220 字。 */
export function promptPreviewTexts(names: unknown[]): Record<string, string> {
  const previews: Record<string, string> = {}
  for (const rawName of Array.isArray(names) ? names : []) {
    const name = String(rawName ?? '')
    const target = resolvePromptFile(name)
    if (target === null) continue
    const body = readText(target)
    const line = body.split(/\s+/).filter(Boolean).join(' ')
    if (!line) continue
    const cut = fsutil.cpSlice(line, PREVIEW_CHARS)
    previews[name] = cut + (line.length > PREVIEW_CHARS ? '…' : '')
  }
  return previews
}

/** 多行集合按空行分段：一段一条（源端 `collections/` 约定）。 */
export function splitLines(text: string): string[] {
  const blocks: string[] = []
  let current: string[] = []
  // Python str.splitlines() 的断行族：\n \r \v \f \x1c-\x1e \x85 \u2028 \u2029
  for (const raw of text.split(/[\n\r\v\f\u0085\u2028\u2029\x1c\x1d\x1e]/)) {
    const line = raw.trim()
    if (!line) {
      if (current.length) {
        blocks.push(current.join(' '))
        current = []
      }
      continue
    }
    current.push(line)
  }
  if (current.length) blocks.push(current.join(' '))
  return blocks.filter((block) => block)
}

/** 视频提示词 = 扫描名首段是 `video`。 */
export function isVideoPrompt(name: unknown): boolean {
  return String(name ?? '').split('/')[0] === KIND_VIDEO
}

/** 两池计数：图像 / 视频各多少条。 */
export function poolCounts(rows: Array<{ name?: unknown }>): { image: number; video: number } {
  const video = rows.filter((row) => isVideoPrompt(row.name)).length
  return { image: rows.length - video, video }
}

// ---------------- 旧平铺迁移（M9f） ----------------

// 视频提示词写的是「一段镜头里发生了什么」，图像提示词写的是「一张图里有什么」。
// 强标记记 1 分；弱标记（构图词）记半分。阈值照源端实测取 10。
const VIDEO_MARKERS = [
  '视频', '镜头', '运镜', '分镜', '首帧', '尾帧', '关键帧', '转场', '慢动作', '长镜头',
  '逐帧', '时长', '秒', '动画', '俯拍', '仰拍', '跟拍', '环绕', '景别', '出场',
  '入画', '走位', '节奏', '配乐', '音效', '对白', '影片', '片段', '一镜', '升格',
] as const
const WEAK_MARKERS = ['特写', '全景', '中景', '远景', '画面', '动态', '运动', '缓慢', '渐变', '音乐'] as const
const EN_VIDEO_MARKERS = [
  'video', 'footage', 'clip', 'timelapse', 'slow motion', 'tracking', 'dolly', 'pan',
  'tilt', 'zoom', 'sequence', 'transition', 'animation', 'animated', 'cinematic',
  'camera', 'shot', 'frames', 'seconds', 'scene', 'film', 'motion', 'movement', 'loop', 'fade',
] as const
const VIDEO_KIND_SCORE = 10

/**
 * 按正文特征判一条提示词是视频还是图像。
 * 英文标记的词边界按 Python `\b` 的 Unicode 口径：CJK 也算词字符 ——
 * 「视频video镜头」里的 video 在参照实现里**不**算边界命中。
 */
export function classifyPromptKind(text: unknown): string {
  const source = String(text ?? '')
  const low = source.toLowerCase()
  const countOf = (mark: string): number => source.split(mark).length - 1
  let score = 0
  for (const mark of VIDEO_MARKERS) score += countOf(mark)
  for (const mark of EN_VIDEO_MARKERS) {
    const escaped = mark.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
    const re = new RegExp(`(?<![\\p{L}\\p{N}_])${escaped}(?![\\p{L}\\p{N}_])`, 'gu')
    score += low.match(re)?.length ?? 0
  }
  score += 0.5 * WEAK_MARKERS.reduce((sum, mark) => sum + countOf(mark), 0)
  return score >= VIDEO_KIND_SCORE ? KIND_VIDEO : KIND_IMAGE
}

/** 旧平铺搬进 `custom/`：只动根层；旧索引的键就是扫描名，搬完原样落进 custom。 */
export function migrateFlatPrompts(): string[] {
  const root = promptsRoot()
  let entries: string[]
  try {
    entries = fsutil.sortPaths(fs.readdirSync(root))
  } catch {
    return []
  }
  const flat: string[] = []
  const trees: string[] = []
  for (const name of entries) {
    const full = path.join(root, name)
    let st: fs.Stats
    try {
      st = fs.statSync(full)
    } catch {
      continue
    }
    if (st.isFile() && path.extname(name).toLowerCase() === '.txt' && !name.startsWith('_')) flat.push(full)
    else if (st.isDirectory() && !(SOURCES as readonly string[]).includes(name)) trees.push(full)
  }
  if (!flat.length && !trees.length) return []
  const custom = poolDir('custom')
  const legacyTags = loadTagsIndex(path.join(root, 'tags.json'))
  const moved: string[] = []
  for (const full of flat) {
    const dest = path.join(custom, path.basename(full))
    if (existsSync(dest)) continue
    fs.renameSync(full, dest)
    moved.push(path.basename(full, '.txt'))
  }
  for (const full of trees) {
    const dest = path.join(custom, path.basename(full))
    if (existsSync(dest)) continue
    fs.renameSync(full, dest)
    moved.push(`${path.basename(full)}/`)
  }
  if (!moved.length) return moved
  try {
    fs.unlinkSync(path.join(root, 'tags.json'))
  } catch {
    /* 不在就不在 */
  }
  if (Object.keys(legacyTags).length) saveTagsIndex(tagsFile('custom'), legacyTags)
  console.info(`[prompts] 旧平铺搬进 custom/：${moved.length} 项`)
  return moved
}

function existsSync(p: string): boolean {
  try {
    return fs.statSync(p) !== null
  } catch {
    return false
  }
}

export function kindSplitMarker(): string {
  return path.join(poolDir('custom'), KIND_SPLIT_FILENAME)
}

export interface KindSplit {
  done_at: number
  moved: string[]
}

/** 读分家标记：文件缺失或被写坏时当「从没跑过」，全量判一遍。 */
export function loadKindSplit(): KindSplit {
  const data = fsutil.readJson(kindSplitMarker(), 'prompt kind split')
  if (data === null || typeof data !== 'object' || Array.isArray(data)) {
    return { done_at: 0, moved: [] }
  }
  const doneAtRaw = (data as Record<string, unknown>).done_at
  let doneAt = 0
  if (typeof doneAtRaw === 'number' && Number.isFinite(doneAtRaw)) doneAt = doneAtRaw
  else if (typeof doneAtRaw === 'string' && doneAtRaw.trim()) {
    const n = Number(doneAtRaw)
    if (!Number.isNaN(n)) doneAt = n
  }
  const moved = (data as Record<string, unknown>).moved
  return { done_at: doneAt, moved: Array.isArray(moved) ? moved.map((m) => String(m)) : [] }
}

/** 搬家后把标签索引的键改成新扫描名：索引不存在就没得改。 */
export function renameTagsKeys(p: string, renames: Record<string, string>): void {
  if (!Object.keys(renames).length) return
  const index = loadTagsIndex(p) as unknown as Record<string, unknown>
  const changed = Object.entries(renames).filter(([old]) => old in index)
  if (!changed.length) return
  for (const [oldName, newName] of changed) {
    index[newName] = index[oldName]
    delete index[oldName]
  }
  saveTagsIndex(p, index)
}

/** 旧平铺的自定义提示词分家：明显是视频的搬进 `custom/video/`，其余留在根层。 */
export function migrateCustomPromptKinds(): string[] {
  const custom = poolDir('custom')
  const boundary = loadKindSplit().done_at
  const moved: string[] = []
  const renames: Record<string, string> = {}
  let entries: string[]
  try {
    entries = fsutil.sortPaths(fs.readdirSync(custom))
  } catch {
    return moved
  }
  for (const name of entries) {
    const full = path.join(custom, name)
    let st: fs.Stats
    try {
      st = fs.statSync(full)
    } catch {
      continue
    }
    if (!st.isFile() || path.extname(name).toLowerCase() !== '.txt' || name.startsWith('_')) continue
    if (fsutil.mtimeSeconds(st) <= boundary) continue
    if (classifyPromptKind(readText(full)) !== KIND_VIDEO) continue
    const videoDir = path.join(custom, KIND_VIDEO)
    fs.mkdirSync(videoDir, { recursive: true })
    const dest = path.join(videoDir, name)
    if (existsSync(dest)) continue
    fs.renameSync(full, dest)
    const stem = path.basename(name, '.txt')
    renames[stem] = `${KIND_VIDEO}/${stem}`
    moved.push(`${KIND_VIDEO}/${stem}`)
  }
  if (!moved.length) return moved
  renameTagsKeys(tagsFile('custom'), renames)
  // 标记只在这一趟真的搬了东西时写。
  const merged = [...new Set([...loadKindSplit().moved, ...moved])].sort()
  fsutil.writeJsonAtomic(kindSplitMarker(), { done_at: Date.now() / 1000, moved: merged })
  console.info(`[prompts] 自定义提示词分家进 video/：${moved.length} 条`)
  return moved
}

/** 读取前的两步迁移：旧平铺 → `custom/`，再按正文特征分家。 */
export function migratePrompts(): { flat_moved: number; video_moved: number } {
  return {
    flat_moved: migrateFlatPrompts().length,
    video_moved: migrateCustomPromptKinds().length,
  }
}

// ---------------- 写侧 ----------------

/** 条目落在哪一池：`presets/` 在路径段里出现就是只读池。 */
export function poolOfPrompt(target: string): string {
  return path.resolve(target).split(/[\\/]/).includes('presets') ? 'presets' : 'custom'
}

/** 扫描名 → 标签索引里的键：索引按池存，键是池内相对名。 */
export function scanKey(name: string, source: string): string {
  const prefix = `${source}/`
  return name.startsWith(prefix) ? name.slice(prefix.length) : name
}

/**
 * 素材库那一发（filename + subfolder）→ 本机文件：坐标一律走 media 那四棵根。
 * 设封面只吃本机在盘的那一份，云端根也一样 —— 拿不到就显式说，不在这发里联网。
 */
export function coverSourceFile(filename: unknown, subfolder: unknown): [string, string, string] {
  const parts = [String(subfolder ?? '').replace(/^\/+|\/+$/g, ''), String(filename ?? '').replace(/^\/+|\/+$/g, '')]
    .filter(Boolean)
  const rel = parts.join('/')
  const parsed = media.parseId(rel)
  if (parsed === null) {
    throw new PromptError(
      `素材坐标认不出来：${rel || '(空)'}（要 gallery/… | output/… | input/… | cloud/…）`,
      400, 'prompts_cover_source_missing',
    )
  }
  const [rootId, inside] = parsed
  if (!inside) {
    throw new PromptError('这条坐标指的是目录，设封面要指到具体素材', 400, 'prompts_cover_source_missing')
  }
  try {
    const root = media.rootDir(rootId)
    return [rootId, inside, files.resolveIn(root as string, inside, '素材')]
  } catch (exc) {
    if (exc instanceof files.FileError) {
      const status = exc.code === 'file_not_found' ? 404 : exc.code === 'path_forbidden' ? 403 : 400
      throw new PromptError(exc.message, status, 'prompts_cover_source_missing')
    }
    throw exc
  }
}

/** 把一张素材落成正文旁边的封面 sidecar：512px 长边 JPEG，`.tmp` 写完再换。 */
export async function writeCoverSidecar(source: string, cover: string): Promise<[number, number] | null> {
  return writeJpegSidecar(source, cover, COVER_MAX_SIDE, COVER_QUALITY)
}

/** 把封面的来路落在它旁边那条指针里：`<条>.cover.json`。 */
export function writeCoverPointer(
  cover: string,
  filename: string,
  subfolder: string,
  kind: string,
  size?: [number, number] | null,
): void {
  const row: Record<string, unknown> = { filename, subfolder, kind }
  if (size && size[0] > 0 && size[1] > 0) {
    row.w = Math.trunc(size[0])
    row.h = Math.trunc(size[1])
  }
  const stem = media.withSuffix(cover, '')
  fsutil.writeJsonAtomic(path.join(path.dirname(cover), `${path.basename(stem)}${COVER_SOURCE_SUFFIX}`), row)
}

/** 把素材库那张产物钉成这条提示词的封面。 */
export async function setPromptCover(name: string, filename: unknown, subfolder: unknown): Promise<Record<string, unknown>> {
  const entry = resolvePromptFile(name)
  if (entry === null) {
    throw new PromptError(`提示词不存在：${name}`, 404, 'prompts_not_found')
  }
  const source = poolOfPrompt(entry)
  if (source === 'presets') {
    throw new PromptError('出厂预设是只读池，不能设封面', 403, 'prompts_readonly_pool')
  }
  const [rootId, rel, target] = coverSourceFile(filename, subfolder)
  const ext = path.extname(target).toLowerCase()
  if (media.kindOf(ext) !== KIND_IMAGE) {
    throw new PromptError(`封面要一张图片，${ext || '(无扩展名)'} 出不了图`, 400, 'prompts_cover_type_unsupported')
  }
  const cover = media.withSuffix(entry, COVER_SUFFIX)
  const size = await writeCoverSidecar(target, cover)
  if (!size) {
    throw new PromptError('那张素材读不动，出不了封面', 400, 'prompts_cover_decode_failed')
  }
  // 指针记的是完整坐标：coverMediaOf 就吃这一位翻直链。
  const coord = `${rootId}/${rel}`
  writeCoverPointer(cover, path.basename(target), coord.includes('/') ? coord.slice(0, coord.lastIndexOf('/')) : '', KIND_IMAGE, size)
  return {
    name,
    cover: path.basename(cover),
    cover_v: fsutil.mtimeSeconds(fs.statSync(cover)),
    w: size[0],
    h: size[1],
    source,
    cover_source: coord,
  }
}

/** 删一条提示词与它旁边的封面 sidecar、指针，并把标签索引里那条键一起收。 */
export function deletePrompt(name: string): Record<string, unknown> {
  const entry = resolvePromptFile(name)
  if (entry === null) {
    throw new PromptError(`提示词不存在：${name}`, 404, 'prompts_not_found')
  }
  const source = poolOfPrompt(entry)
  if (source === 'presets') {
    throw new PromptError('出厂预设是只读池，不能删', 403, 'prompts_readonly_pool')
  }
  const removed = ['txt']
  try {
    fs.unlinkSync(entry)
  } catch {
    /* 不在就不在 */
  }
  const stem = media.withSuffix(entry, '')
  for (const ext of COVER_EXTS) {
    const sidecar = media.withSuffix(stem, ext)
    try {
      if (fs.statSync(sidecar).isFile()) {
        fs.unlinkSync(sidecar)
        removed.push('cover')
      }
    } catch {
      /* 没有就不收 */
    }
  }
  const pointer = media.withSuffix(stem, COVER_SOURCE_SUFFIX)
  try {
    if (fs.statSync(pointer).isFile()) {
      fs.unlinkSync(pointer)
      removed.push('pointer')
    }
  } catch {
    /* 没有就不收 */
  }
  const key = scanKey(name, source)
  const indexFile = tagsFile(source)
  const index = loadTagsIndex(indexFile) as unknown as Record<string, unknown>
  if (key in index) {
    delete index[key]
    saveTagsIndex(indexFile, index)
    removed.push('tag')
  }
  console.info(`[prompts] 删除 ${source}/${key}：${removed.join('/')}`)
  return { name, source, removed }
}

/**
 * 扫描名归一（写侧）：只留「段 / 段」，段里的 `..`、盘符、反斜杠、前导 `_` 全挡掉。
 * 名字直接拼进落盘路径 —— 读侧有 `files.resolveIn` 兜底，写侧没有第二道闸。
 */
export function cleanPromptName(raw: unknown): string {
  const parts: string[] = []
  for (const seg of String(raw ?? '').replace(/\\/g, '/').split('/')) {
    const item = fsutil.text(seg, NAME_SEG_MAX)
      .replace(/^\.+|\.+$/g, '')
      .replace(/^_+|_+$/g, '')
    if (!item || item === '..' || item.includes(':')) continue
    parts.push(item)
  }
  return parts.slice(0, NAME_SEGMENTS_MAX).join('/')
}

/**
 * 存一条提示词进 custom 池：`source="video"` 落 `custom/video/`，同名只追加序号不覆盖。
 * 同名追加 `-1` / `-2`：把「当前这条提示词」存成一份新条目是高频动作。
 */
export function savePrompt(name: unknown, text: unknown, source = 'custom'): Record<string, unknown> {
  const body = String(text ?? '').trim()
  if (!body) {
    throw new PromptError('提示词正文是空的', 400, 'prompts_text_empty')
  }
  // 参照实现钳位用 Python len(body) = 码点；body.length 是 UTF-16 单元，emoji / 扩展汉字
  // 一个字算两 —— 用 fsutil.cpLen 同口径（本文件其余钳位走 cpSlice，同一把尺）。
  const bodyLen = fsutil.cpLen(body)
  if (bodyLen > PROMPT_TEXT_MAX) {
    throw new PromptError(`提示词正文超过 ${PROMPT_TEXT_MAX} 字上限（当前 ${bodyLen} 字）`, 413, 'prompts_text_too_large')
  }
  const pool = (SAVE_SOURCES as readonly string[]).includes(source) ? 'custom' : ''
  if (!pool) {
    throw new PromptError(`来源只认 ${SAVE_SOURCES.join(' / ')}（预设池只读）`, 400, 'prompts_source_invalid')
  }
  let rel = cleanPromptName(name)
  if (source === KIND_VIDEO && rel.split('/')[0] !== KIND_VIDEO) {
    rel = `${KIND_VIDEO}/${rel}`
  }
  if (!rel) {
    throw new PromptError('name 不能为空（要一个提示词名）', 400, 'prompts_name_missing')
  }
  const base = poolDir(pool)
  try {
    fsutil.relInside(base, path.join(base, rel)) // 越界在这一发显式拒绝
  } catch (exc) {
    if (exc instanceof fsutil.FsError) {
      throw new PromptError(exc.message, 403, 'prompts_path_forbidden')
    }
    throw exc
  }
  const stem = path.join(base, rel)
  // Path.with_suffix 口径：末段扩展名整段换掉（'v1.0' → 'v1.txt'）—— 参照实现就是这个行为。
  let target = media.withSuffix(stem, '.txt')
  let counter = 1
  let renamed = false
  while (existsSync(target)) {
    // with_name 口径：整名拼序号（'v1.0' → 'v1.0-1.txt'），不做后缀替换
    target = path.join(path.dirname(stem), `${path.basename(stem)}-${counter}.txt`)
    counter += 1
    renamed = true
  }
  const tmp = `${target}.tmp`
  fs.mkdirSync(path.dirname(tmp), { recursive: true }) // 名字带子目录是常态（人物/武士）
  fs.writeFileSync(tmp, body, 'utf8')
  fs.renameSync(tmp, target)
  const saved = path.relative(base, target).split(path.sep).join('/').slice(0, -4)
  console.info(`[prompts] 保存 ${pool}/${saved}（${body.length} 字${renamed ? `，同名追加 -${counter - 1}` : ''}）`)
  return {
    name: saved,
    source: pool,
    path: target,
    size: Buffer.byteLength(body, 'utf8'),
    renamed,
    kind: isVideoPrompt(saved) ? KIND_VIDEO : KIND_IMAGE,
  }
}

// ---------------- 运行时随机池 ----------------

/**
 * 运行时随机候选池：collections 文件按行拆成多条，普通条目整篇一条。
 * `kind` 筛池子（image / video / 空 = 混池）。
 */
export function iterRandomCandidates(kind = ''): string[] {
  const want = String(kind ?? '').trim().toLowerCase()
  const pool: string[] = []
  for (const source of SOURCES) {
    const base = poolDir(source)
    for (const full of walkTxt(base)) {
      const rel = path.relative(base, full).split(path.sep).join('/')
      const name = path.basename(full)
      if (name.startsWith('_') || rel.includes('/_')) continue
      if (rel.split('/')[0] === 'collections') continue // collections 子树交给下方按行展开
      if (want && isVideoPrompt(rel) !== (want === 'video')) continue
      const body = readText(full)
      if (body) pool.push(body)
    }
    const collections = path.join(base, 'collections')
    for (const full of walkTxt(collections)) {
      const rel = path.relative(base, full).split(path.sep).join('/')
      if (path.basename(full).startsWith('_')) continue
      if (want && isVideoPrompt(rel) !== (want === 'video')) continue
      pool.push(...splitLines(readText(full)))
    }
  }
  // 去重保序：同一段提示词可能存于多个文件。
  return [...new Set(pool.filter((p) => p.trim()))]
}

function shuffleInPlace(list: string[]): void {
  for (let i = list.length - 1; i > 0; i -= 1) {
    const j = Math.floor(Math.random() * (i + 1))
    const tmp = list[i] as string
    list[i] = list[j] as string
    list[j] = tmp
  }
}

/** 从池子不重复抽取 count 条；池子不足时全量乱序返回。 */
export function sampleRuntimePrompts(count: number, kind = ''): string[] {
  const pool = iterRandomCandidates(kind)
  if (!pool.length) return []
  if (pool.length <= count) {
    shuffleInPlace(pool)
    return pool
  }
  // 部分 Fisher-Yates：抽 count 条，不重复。
  for (let i = 0; i < count; i += 1) {
    const j = i + Math.floor(Math.random() * (pool.length - i))
    const tmp = pool[i] as string
    pool[i] = pool[j] as string
    pool[j] = tmp
  }
  return pool.slice(0, count)
}