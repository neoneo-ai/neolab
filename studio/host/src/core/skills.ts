/**
 * 技能（M11）：Python 参照实现 `skills.py` 的逐条移植。
 *
 * 技能 = `skill.md` 正文（进 LLM 系统位）+ `config.json` 默认生成参数。两池：
 * 预设池随包只读（`<安装目录>/skills/presets/<id>/`），自定义池落数据根
 * （`data/skills/custom/<id>/`）。id 就是落盘文件名，一律走 `fsutil.safeId` 那道门。
 *
 * 预设技能的元数据在 `skill.md` 的 frontmatter 里：不引 YAML 依赖，自带一份
 * 只吃「标量 + 块列表 + 一层嵌套」子集的解析器；**正文永远按原始 Markdown 返回** ——
 * 正文里出现 `---` 与冒号是常态，按 YAML 解析必炸。
 */
import fs from 'node:fs'
import path from 'node:path'
import * as fsutil from './fsutil.ts'
import * as paths from './paths.ts'
import { pyRound } from './sysinfo.ts'

export const SKILL_FILE = 'skill.md'
export const CONFIG_FILE = 'config.json'
export const SOURCES = ['presets', 'custom'] as const
export const MAX_SKILLS = 200
export const TITLE_MAX = 60
export const DESC_MAX = 200
export const BODY_MAX = 20000
export const DEFAULT_KEYS = ['family', 'width', 'height', 'steps', 'cfg', 'count', 'duration', 'fps', 'seed'] as const
const NUM_LIMITS: Record<string, [number, number]> = {
  width: [64, 4096], height: [64, 4096], steps: [1, 100], cfg: [0, 20],
  count: [1, 12], duration: [1, 60], fps: [1, 60], seed: [-1, 2 ** 31 - 1],
}

// 分类表：键名与顺序逐字照源端（数据契约）；标签走前端 i18n。
export const CATEGORIES = [
  'image_enhance', 'video_enhance', 'vision', 'image_gen', 'custom',
  'video_gen', 'task', 'audio_gen',
] as const
// 本引擎零 ComfyUI、没有模板执行层：这三类跑不动，预设池一条都没有，不进技能下拉。
export const GEN_CATEGORIES = ['image_gen', 'video_gen', 'audio_gen'] as const
export const CATEGORY_FALLBACK = 'image_enhance'
const CATEGORY_MAX = 24
const TAG_MAX = 24
const TAG_COUNT = 12
const INPUT_MAX = 16
const INPUT_COUNT = 8
const KEY_MAX = 32
const MAX_TOKENS_META = 200000
// frontmatter 只扫前这么多行：解析器不是给整篇文档用的。
const META_SCAN_LINES = 400

const KEY_RE = /^([A-Za-z0-9_][A-Za-z0-9_-]*):(.*)$/
const LIST_ITEM_RE = /^-\s*(.*)$/
const INT_RE = /^-?\d+$/

export class SkillError extends Error {
  readonly code: string
  readonly status: number
  constructor(message: string, status = 400, code = 'skills_bad_request') {
    super(message)
    this.code = code
    this.status = status
    this.name = 'SkillError'
  }
}

/** 数据侧技能根：自定义池落这里（预设池是随包资产，见 poolDir）。 */
export function skillsRoot(): string {
  const root = paths.skillsDir()
  fs.mkdirSync(root, { recursive: true })
  return root
}

/**
 * 两池的根：presets = 包内资产（只读），custom = 数据根（可写）。
 * 预设技能不落数据根 —— `data/` 整目录进 .gitignore，落那里等于不随包走。
 */
export function poolDir(source: string): string {
  const directory = source === 'presets'
    ? paths.packagedSkillsPresetsDir()
    : path.join(paths.skillsDir(), SOURCES.includes(source as (typeof SOURCES)[number]) ? source : 'custom')
  fs.mkdirSync(directory, { recursive: true })
  return directory
}

export function skillDir(skillId: unknown, source: string): string {
  const clean = fsutil.safeId(skillId)
  if (!clean) {
    throw new SkillError(`技能 id 形状不认识：${String(skillId ?? '') || '(空)'}`, 400, 'skills_id_invalid')
  }
  return path.join(poolDir(source), clean)
}

/** 正文原子落盘：`.tmp` 写完再换（与 writeJsonAtomic 同一口径，这份是 markdown）。 */
function writeTextAtomic(p: string, text: string): void {
  fs.mkdirSync(path.dirname(p), { recursive: true })
  const tmp = `${p}.tmp`
  fs.writeFileSync(tmp, text, 'utf8')
  fs.renameSync(tmp, p)
}

/** 默认参数：白名单键逐条夹进区间，认不出的键整份忽略（读侧不炸）。 */
export function cleanDefaults(raw: unknown): Record<string, unknown> {
  const out: Record<string, unknown> = {}
  const source = raw !== null && typeof raw === 'object' && !Array.isArray(raw)
    ? raw as Record<string, unknown>
    : {}
  for (const [key, value] of Object.entries(source)) {
    if (key === 'family') {
      const family = fsutil.text(value, 60)
      if (family) out.family = family
      continue
    }
    if (!(DEFAULT_KEYS as readonly string[]).includes(key)) continue
    const [low, high] = NUM_LIMITS[key] as [number, number]
    const number = fsutil.num(value, 0)
    if (key === 'seed' && number === -1) {
      out.seed = -1
      continue
    }
    if (number >= low) {
      out[key] = key === 'cfg' ? pyRound(fsutil.clamp(number, low, high), 3)
        : Math.trunc(fsutil.clamp(number, low, high))
    }
  }
  return out
}

// ---------------- frontmatter 解析子集 ----------------

/** 去掉成对的引号：单引号串里 `''` 是一个 `'`，双引号串里 `\"` 是一个 `"`。 */
function unquote(raw: string): string {
  const item = String(raw ?? '')
  if (item.length >= 2 && item[0] === item[item.length - 1] && (item[0] === "'" || item[0] === '"')) {
    const inner = item.slice(1, -1)
    return item[0] === "'" ? inner.replace(/''/g, "'") : inner.replace(/\\"/g, '"')
  }
  return item
}

/** frontmatter 的一个值：标量 / 流式列表（`[image, text]`）/ 整数 / 布尔。认不出的当字符串。 */
function scalar(raw: unknown): unknown {
  const item = String(raw ?? '').trim()
  if (item === '[]') return []
  if (item.startsWith('[') && item.endsWith(']')) {
    return item.slice(1, -1).split(',').filter((part) => String(part).trim()).map((part) => scalar(part))
  }
  if (item.slice(0, 1) === "'" || item.slice(0, 1) === '"') return unquote(item)
  if (INT_RE.test(item)) return parseInt(item, 10)
  if (item === 'true' || item === 'false') return item === 'true'
  return item
}

function indent(line: string): number {
  return line.length - line.replace(/^ +/, '').length
}

/**
 * 键后挂的那一层是什么：`(缩进, 是不是列表)`；没有就 null。
 * 块列表可以与键同缩进 —— 预设技能就是这么写的，只认「更深」会把 tags 读成空串。
 */
function peekBlock(lines: string[], start: number, depth: number): [number, boolean] | null {
  for (let index = start; index < lines.length; index += 1) {
    const stripped = lines[index].trim()
    if (!stripped || stripped.startsWith('#')) continue
    const pad = indent(lines[index])
    if (LIST_ITEM_RE.test(stripped) && pad >= depth) return [pad, true]
    return pad > depth ? [pad, false] : null
  }
  return null
}

function parseList(lines: string[], start: number, depth: number): [unknown[], number] {
  const out: unknown[] = []
  let index = start
  while (index < lines.length) {
    const stripped = lines[index].trim()
    if (!stripped || stripped.startsWith('#')) {
      index += 1
      continue
    }
    const item = LIST_ITEM_RE.exec(stripped)
    if (indent(lines[index]) !== depth || !item) break // 列表到这一行就结束
    const value = scalar(item[1])
    if (value !== '' && value !== null && value !== undefined) out.push(value)
    index += 1
  }
  return [out, index]
}

/** 缩进块 → 对象：`key: 标量`、`key:` 挂一层。认不出的行跳过，不炸。 */
function parseMap(lines: string[], start: number, depth: number): [Record<string, unknown>, number] {
  const out: Record<string, unknown> = {}
  let index = start
  while (index < lines.length) {
    const line = lines[index]
    const stripped = line.trim()
    if (!stripped || stripped.startsWith('#')) {
      index += 1
      continue
    }
    const pad = indent(line)
    if (pad < depth) break
    if (pad > depth) {
      index += 1 // 比本层深却没挂在键下：畸形块，跳过
      continue
    }
    const found = KEY_RE.exec(stripped)
    if (!found) {
      index += 1
      continue
    }
    const key = found[1]
    const rest = found[2].trim()
    if (rest) {
      out[key] = scalar(rest)
      index += 1
      continue
    }
    const child = peekBlock(lines, index + 1, depth)
    if (child === null) {
      out[key] = ''
      index += 1
      continue
    }
    const [childPad, isList] = child
    if (isList) {
      const [values, next] = parseList(lines, index + 1, childPad)
      out[key] = values
      index = next
    } else {
      const [nested, next] = parseMap(lines, index + 1, childPad)
      out[key] = nested
      index = next
    }
  }
  return [out, index]
}

/**
 * 找闭合的那一行 `---`：跳过「引号没关上」的那些行。
 * 预设里 `my_variants` 的 `separator` 是一段多行引号串，值里就含一行 `---` ——
 * 按字面扫会把值里那一行当闭合符，正文从此错位在一坨 YAML 上。
 */
function scanFence(lines: string[]): number {
  let quote = ''
  const end = Math.min(lines.length, META_SCAN_LINES)
  for (let index = 1; index < end; index += 1) {
    const line = lines[index]
    if (quote) {
      if (countOf(line, quote) % 2 === 1) quote = ''
      continue
    }
    if (line.trim() === '---') return index
    const head = (line.includes(':') ? line.slice(line.indexOf(':') + 1) : line).trim()
    if ((head.slice(0, 1) === "'" || head.slice(0, 1) === '"') && countOf(head, head.slice(0, 1)) % 2 === 1) {
      quote = head.slice(0, 1)
    }
  }
  return -1
}

function countOf(text: string, ch: string): number {
  return text.split(ch).length - 1
}

/** skill.md → (元数据, 正文)：没有闭合的 `---` 就当没有 frontmatter，整篇是正文。 */
export function splitFrontmatter(content: string): [Record<string, unknown>, string] {
  const raw = String(content ?? '').replace(/\r\n/g, '\n').replace(/\r/g, '\n').replace(/^\uFEFF/, '')
  if (raw.split('\n', 1)[0].trim() !== '---') return [{}, raw]
  const lines = raw.split('\n')
  const end = scanFence(lines)
  if (end < 0) return [{}, raw]
  const [meta] = parseMap(lines, 1, 0)
  return [meta, lines.slice(end + 1).join('\n').replace(/^\n+/, '')]
}

// ---------------- 条目形状 ----------------

/** frontmatter 里的一项列表：块列表、流式列表、单个标量三种形状都吃得下。 */
function metaList(meta: Record<string, unknown>, key: string, limit: number, count: number): string[] {
  const raw = meta[key]
  const items = Array.isArray(raw) ? raw : (raw === null || raw === undefined || raw === '' ? [] : [raw])
  const out: string[] = []
  for (const item of items) {
    const value = fsutil.text(item, limit)
    if (value && !out.includes(value)) out.push(value)
    if (out.length >= count) break
  }
  return out
}

/** 技能声明的 max_tokens：只作展示，不改 LLM 请求。布尔与非整数一律 0。 */
function metaMaxTokens(meta: Record<string, unknown>): number {
  const raw = meta.max_tokens
  if (typeof raw === 'boolean' || typeof raw !== 'number' || !Number.isInteger(raw)) return 0
  return raw > 0 && raw <= MAX_TOKENS_META ? raw : 0
}

/** 一条技能落哪个分类：自定义池用户挑的 > frontmatter 写的 > 池的缺省。 */
function categoryOf(meta: Record<string, unknown>, config: Record<string, unknown>, source: string): string {
  if (source === 'custom') {
    const picked = fsutil.text(config.category, CATEGORY_MAX).toLowerCase()
    if ((CATEGORIES as readonly string[]).includes(picked)) return picked
  }
  const declared = fsutil.text(meta.category, CATEGORY_MAX).toLowerCase()
  if ((CATEGORIES as readonly string[]).includes(declared)) return declared
  return source === 'custom' ? 'custom' : CATEGORY_FALLBACK
}

function readRaw(directory: string): string {
  try {
    return fs.readFileSync(path.join(directory, SKILL_FILE), 'utf8')
  } catch {
    return ''
  }
}

/** 技能正文：剥掉 frontmatter 的那一份。 */
function readBody(directory: string): string {
  return splitFrontmatter(readRaw(directory))[1]
}

export interface SkillRow {
  id: string
  source: string
  title: string
  desc: string
  size: number
  modified: number
  chars: number
  defaults: Record<string, unknown>
  category: string
  tags: string[]
  inputs: string[]
  max_tokens: number
  result_key: string
  read_only: boolean
}

function row(directory: string, source: string): SkillRow {
  const [meta, body] = splitFrontmatter(readRaw(directory))
  const config = (fsutil.readJson(path.join(directory, CONFIG_FILE), 'skill config') || {}) as Record<string, unknown>
  const skillFile = path.join(directory, SKILL_FILE)
  const st = fs.statSync(skillFile)
  const defaults = cleanDefaults(config.defaults)
  // 标题与说明优先 frontmatter（预设技能就写在那儿），config.json 是自定义池的那一份
  const title = fsutil.text(meta.cn_name, TITLE_MAX)
    || fsutil.text(meta.name, TITLE_MAX)
    || fsutil.text(config.title, TITLE_MAX)
    || path.basename(directory)
  return {
    id: path.basename(directory),
    source,
    title,
    desc: fsutil.text(meta.description || config.desc, DESC_MAX),
    size: st.size,
    modified: fsutil.mtimeSeconds(st),
    chars: fsutil.cpLen(body),
    defaults,
    category: categoryOf(meta, config, source),
    tags: metaList(meta, 'tags', TAG_MAX, TAG_COUNT),
    inputs: metaList(meta, 'inputs', INPUT_MAX, INPUT_COUNT),
    max_tokens: metaMaxTokens(meta),
    result_key: fsutil.text(meta.result_key, KEY_MAX),
    read_only: source === 'presets',
  }
}

/** 两池逐条扫：只认「目录里有 skill.md」的那一些。 */
export function scanSkills(): SkillRow[] {
  const rows: SkillRow[] = []
  for (const source of SOURCES) {
    const base = poolDir(source)
    let names: string[]
    try {
      names = fsutil.sortPaths(fs.readdirSync(base))
    } catch {
      continue
    }
    for (const name of names) {
      const directory = path.join(base, name)
      try {
        if (!fs.statSync(directory).isDirectory()) continue
        if (!fs.statSync(path.join(directory, SKILL_FILE)).isFile()) continue
      } catch {
        continue
      }
      try {
        rows.push(row(directory, source))
      } catch (exc) {
        console.warn(`[skills] 扫不动 ${directory}：${String(exc)}`)
      }
      if (rows.length >= MAX_SKILLS) return rows
    }
  }
  return rows
}

/** 点名一条技能：custom 优先、presets 兜底（与提示词库同一顺序）。 */
export function findSkillDir(skillId: unknown): [string, string] | null {
  const clean = fsutil.safeId(skillId)
  if (!clean) return null
  for (const source of ['custom', 'presets'] as const) {
    const directory = path.join(poolDir(source), clean)
    try {
      if (fs.statSync(path.join(directory, SKILL_FILE)).isFile()) return [directory, source]
    } catch {
      /* 这一池没有，下一池 */
    }
  }
  return null
}

/**
 * 技能正文（进 LLM 系统位那一份）：认不出给空串，调用方按「没带技能」走。
 * 交回的是剥掉 frontmatter 的正文。
 */
export function systemPrompt(skillId: unknown): string {
  const found = findSkillDir(skillId)
  if (found === null) return ''
  return readBody(found[0]).trim().slice(0, BODY_MAX)
}

export function loadSkill(skillId: unknown): Record<string, unknown> {
  const found = findSkillDir(skillId)
  if (found === null) {
    throw new SkillError(`技能不存在：${String(skillId ?? '')}`, 404, 'skills_not_found')
  }
  const [directory, source] = found
  return { ...row(directory, source), body: readBody(directory), path: path.join(directory, SKILL_FILE) }
}

/** 落盘 id：标题里的 ASCII 压成 slug，纯中文标题落 `skill-<时间>`；同名追加序号。 */
function slug(raw: unknown, taken: Set<string>): string {
  const base = String(raw ?? '').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 40)
  const stem = base || `skill-${Math.floor(Date.now()).toString(16)}`
  let candidate = stem
  let counter = 1
  while (taken.has(candidate)) {
    counter += 1
    candidate = `${stem}-${counter}`
  }
  return candidate
}

/** 写一条自定义技能：正文 + 标题 + 说明 + 默认参数。预设池 403。 */
export function saveSkill(payload: unknown): Record<string, unknown> {
  if (payload === null || typeof payload !== 'object' || Array.isArray(payload)) {
    throw new SkillError('技能请求体必须是对象', 400, 'skills_body_invalid')
  }
  const body0 = payload as Record<string, unknown>
  let source = String(body0.source ?? 'custom') || 'custom'
  if (!(SOURCES as readonly string[]).includes(source)) source = 'custom'
  if (source === 'presets') {
    throw new SkillError('预设技能是只读池，不能改', 403, 'skills_readonly')
  }
  const body = String(body0.body ?? '').trim()
  if (!body) {
    throw new SkillError('技能正文是空的：skill.md 要有内容', 400, 'skills_body_empty')
  }
  if (body.length > BODY_MAX) {
    throw new SkillError(`技能正文超过 ${BODY_MAX} 字上限（当前 ${body.length} 字）`, 413, 'skills_body_too_large')
  }
  const title = fsutil.text(body0.title, TITLE_MAX)
  const desc = fsutil.text(body0.desc, DESC_MAX)
  const category = fsutil.text(body0.category, CATEGORY_MAX).toLowerCase()
  if ('category' in body0 && !(CATEGORIES as readonly string[]).includes(category)) {
    throw new SkillError(`技能分类不认识：${category || '(空)'}（要 ${CATEGORIES.join(' / ')}）`, 400, 'skills_category_unknown')
  }
  const taken = new Set(scanSkills().filter((r) => r.source === 'custom').map((r) => r.id))
  let skillId = fsutil.safeId(body0.id)
  if (skillId) {
    // 点名要写进哪一条（编辑已有技能）：自定义池里就是覆盖，预设池那一名不认
    const found = findSkillDir(skillId)
    if (found !== null && found[1] === 'presets') {
      throw new SkillError(`「${skillId}」是预设技能，只读：要改就换一个新的 id`, 403, 'skills_readonly')
    }
  } else {
    skillId = slug(title || fsutil.cpSlice(body, 12), taken)
  }
  const directory = skillDir(skillId, 'custom')
  let finalCategory = category
  if (!finalCategory) {
    // 没带 category 的整份交回（只改正文那一发）：沿用这条已挑的分类，不抹回 custom
    const old = (fsutil.readJson(path.join(directory, CONFIG_FILE), 'skill config') || {}) as Record<string, unknown>
    finalCategory = fsutil.text(old.category, CATEGORY_MAX).toLowerCase()
  }
  finalCategory = (CATEGORIES as readonly string[]).includes(finalCategory) ? finalCategory : 'custom'
  writeTextAtomic(path.join(directory, SKILL_FILE), body)
  fsutil.writeJsonAtomic(path.join(directory, CONFIG_FILE), {
    title: title || skillId,
    desc,
    category: finalCategory,
    defaults: cleanDefaults(body0.defaults),
  })
  console.info(`[skills] 保存 custom/${skillId}（${body.length} 字）`)
  return { ...row(directory, 'custom'), body, path: path.join(directory, SKILL_FILE) }
}

/** 删一条自定义技能（连目录一起收）：预设池 403。 */
export function deleteSkill(skillId: unknown): Record<string, unknown> {
  const found = findSkillDir(skillId)
  if (found === null) {
    throw new SkillError(`技能不存在：${String(skillId ?? '')}`, 404, 'skills_not_found')
  }
  const [directory, source] = found
  if (source === 'presets') {
    throw new SkillError('预设技能是只读池，不能删', 403, 'skills_readonly')
  }
  fs.rmSync(directory, { recursive: true, force: true })
  console.info(`[skills] 删除 custom/${skillId}`)
  return { id: String(skillId ?? ''), source, removed: true }
}

// ---------------- 路由辅助 ----------------

/** 请求体（缝层已收原始 Buffer）：解析失败抛 skills_body_invalid；不是对象给空对象。 */
export function bodyOf(rawBody: unknown): Record<string, unknown> {
  let data: unknown
  const text = Buffer.isBuffer(rawBody) ? rawBody.toString('utf8') : String(rawBody ?? '')
  try {
    data = JSON.parse(text)
  } catch {
    throw new SkillError('请求体不是 JSON', 400, 'skills_body_invalid')
  }
  return data !== null && typeof data === 'object' && !Array.isArray(data) ? data as Record<string, unknown> : {}
}