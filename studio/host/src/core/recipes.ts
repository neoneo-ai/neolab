/**
 * 配方（recipe）后端：Python 参照实现 `recipes.py` 的逐条移植。
 *
 * 命名组合 = 提示词正文 + 有序素材，一份配方一个目录：
 *
 *     data/recipes/custom/<name>/recipe.json     # 用户保存的配方
 *     data/recipes/custom/<name>/assets/         # 配方素材（首帧 / 尾帧 / 参考）
 *     data/recipes/custom/<name>/samples/        # 示例结果（只读）
 *     data/recipes/presets/<name>/               # 内置预设（只读）
 *     data/recipes/.thumbs/                      # 缩略图缓存（按内容哈希，可整目录删）
 *
 * `custom` 优先于 `presets`：同名时用户改过的那一份生效。
 *
 * 导演 spec 的素材解析口径照搬参照实现：段的首帧 / 尾帧 / 多路参考逐条从 `assets/`
 * **复制进 `input/`** 并交回 input 相对名 —— 引擎的 first_frame / last_frame /
 * ref_images 只吃磁盘路径，这一层就是配方与引擎之间的桥。
 *
 * 与参照实现的差异（记账）：缩略图 Pillow → sharp（计划技术选型）；
 * `shutil.copytree` → `fs.cpSync`；缩略图失败码里的异常类名是 Node 的（Error），
 * 不是 Python 的（UnidentifiedImageError 一类）—— 只影响失败文案的类名一格。
 */
import crypto from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'
import * as fsutil from './fsutil.ts'
import { jpegThumbBuffer } from './imaging.ts'
import * as media from './media.ts'
import * as paths from './paths.ts'
import * as uploads from './uploads.ts'

export const THUMB_SIZE = 256 // 详情网格尺寸；卡片封面用 112

// 参考面上限：与引擎 REF_LIMITS 同值，越界的段在载入时就截掉。
export const DIRECTOR_REF_CAPS: Record<string, number> = { images: 9, videos: 3, audios: 3 }
export const DIRECTOR_IDENTITY_CAP = 4
export const DIRECTOR_SEC_MIN = 1
export const DIRECTOR_SEC_MAX = 3600
export const DIRECTOR_MODES = ['t2v', 'i2v', 'l2v', 'fl2v', 'r2v', 'v2v', 'rv2v'] as const

export const SEGMENTS_MAX = 64
export const PROMPT_MAX = 4000
export const NAME_MAX = 80

export class RecipeError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'RecipeError'
  }
}

/** 配方名只认单层安全名：`..` / 斜杠 / 反斜杠一律拒（名字直接拼进目录名）。 */
export function validName(name: unknown): boolean {
  const text = String(name ?? '')
  return Boolean(text) && fsutil.cpLen(text) <= NAME_MAX && !text.includes('..')
    && !text.includes('/') && !text.includes('\\') && !text.startsWith('.')
}

export function customDir(): string {
  return paths.recipesCustomDir()
}

export function presetsDir(): string {
  return paths.recipesPresetsDir()
}

export function thumbDir(): string {
  const directory = path.join(paths.recipesDir(), '.thumbs')
  fs.mkdirSync(directory, { recursive: true })
  return directory
}

export function ensureDirs(): void {
  for (const directory of [paths.recipesDir(), customDir(), presetsDir(), thumbDir()]) {
    fs.mkdirSync(directory, { recursive: true })
  }
}

/** 定位配方目录：用户配方（custom）优先于预设（presets）。 */
export function findRecipeDir(name: unknown): string | null {
  if (!validName(name)) return null
  for (const base of [customDir(), presetsDir()]) {
    const candidate = path.join(base, String(name))
    try {
      if (fs.statSync(path.join(candidate, 'recipe.json')).isFile()) return candidate
    } catch {
      /* 这一池没有，下一池 */
    }
  }
  return null
}

function recipeMeta(recipeDir: string): Record<string, unknown> {
  const meta = fsutil.readJson(path.join(recipeDir, 'recipe.json'), 'recipe')
  if (meta === null) {
    throw new RecipeError(`配方读取失败：${path.basename(recipeDir)}`)
  }
  return meta
}

/** 封面文件是否存在：hero 指到 assets/ 里的图才算有封面。 */
function coverFile(recipeDir: string, asset: string): string | null {
  if (!asset) return null
  for (const base of [path.join(recipeDir, 'assets'), path.join(recipeDir, 'samples')]) {
    try {
      if (fs.statSync(path.join(base, asset)).isFile()) return asset
    } catch {
      /* 这一级没有，下一级 */
    }
  }
  return null
}

function recipeRow(recipeDir: string, source: string): Record<string, unknown> | null {
  let meta: Record<string, unknown>
  try {
    meta = recipeMeta(recipeDir)
  } catch {
    return null
  }
  const segments = Array.isArray(meta.segments) ? meta.segments : []
  const hero = String(meta.hero ?? '')
  return {
    name: path.basename(recipeDir),
    source,
    type: String(meta.type ?? '') || 'video_director',
    title: fsutil.cpSlice(String(meta.title ?? '') || path.basename(recipeDir), NAME_MAX),
    segments: segments.length,
    hero,
    cover: coverFile(recipeDir, hero),
    modified: fsutil.mtimeSeconds(fs.statSync(path.join(recipeDir, 'recipe.json'))),
  }
}

/** 配方清单：custom 在前、presets 在后，同序给前端。 */
export function listRecipes(): Array<Record<string, unknown>> {
  ensureDirs()
  const rows: Array<Record<string, unknown>> = []
  for (const [source, base] of [['custom', customDir()], ['presets', presetsDir()]] as const) {
    let dirs: string[] = []
    try {
      if (fs.statSync(base).isDirectory()) {
        dirs = fsutil.sortPaths(fs.readdirSync(base)
          .map((name) => path.join(base, name))
          .filter((p) => {
            try {
              return fs.statSync(p).isDirectory()
            } catch {
              return false
            }
          }))
      }
    } catch {
      dirs = []
    }
    for (const recipeDir of dirs) {
      const row = recipeRow(recipeDir, source)
      if (row) rows.push(row)
    }
  }
  return rows
}

function assetListing(directory: string): Array<Record<string, unknown>> {
  let isDirectory = false
  try {
    isDirectory = fs.statSync(directory).isDirectory()
  } catch {
    return []
  }
  if (!isDirectory) return []
  const out: Array<Record<string, unknown>> = []
  for (const name of fsutil.sortPaths(fs.readdirSync(directory))) {
    const full = path.join(directory, name)
    let st: fs.Stats
    try {
      st = fs.statSync(full)
    } catch {
      continue
    }
    if (!st.isFile()) continue
    out.push({
      file: name,
      kind: uploads.kindOf(path.extname(name).toLowerCase()),
      size: st.size,
      modified: fsutil.mtimeSeconds(st),
    })
  }
  return out
}

/** 读一份配方：meta + assets + samples，素材名都是配方目录内相对名。 */
export function loadRecipe(name: string): Record<string, unknown> {
  const recipeDir = findRecipeDir(name)
  if (recipeDir === null) {
    throw new RecipeError(`配方不存在：${name}`)
  }
  const meta = recipeMeta(recipeDir)
  return {
    name: path.basename(recipeDir),
    source: path.dirname(recipeDir) === customDir() ? 'custom' : 'presets',
    dir: recipeDir,
    recipe: meta,
    assets: assetListing(path.join(recipeDir, 'assets')),
    samples: assetListing(path.join(recipeDir, 'samples')),
  }
}

/** 配方资产的物理路径：dir=samples 只读示例结果；未指定时 assets 优先、samples 兜底。 */
export function assetPath(recipeDir: string, file: unknown, dirParam = ''): string | null {
  const base = String(file ?? '')
  if (!base || base.includes('/') || base.includes('\\') || base.includes('..')) return null
  const search = dirParam === 'samples'
    ? [path.join(recipeDir, 'samples')]
    : [path.join(recipeDir, 'assets'), path.join(recipeDir, 'samples')]
  for (const candidateDir of search) {
    const candidate = path.join(candidateDir, base)
    try {
      if (fs.statSync(candidate).isFile()) return candidate
    } catch {
      /* 这一级没有，下一级 */
    }
  }
  return null
}

/** 缩略图缓存路径：源文件绝对路径 + 大小 + mtime 参与哈希，覆盖写入后旧缓存自然失效。 */
function thumbKey(sourcePath: string, size: number): string {
  const st = fs.statSync(sourcePath)
  const key = `${path.resolve(sourcePath).split(path.sep).join('/')}|${size}|${fsutil.mtimeSeconds(st)}`
  return path.join(thumbDir(), `${crypto.createHash('md5').update(key, 'utf8').digest('hex').slice(0, 12)}_${size}.jpg`)
}

/** 配方素材缩略图：sharp 出图，缓存键含体积与 mtime。 */
export async function makeThumb(sourcePath: string, size: number): Promise<string> {
  const cache = thumbKey(sourcePath, size)
  try {
    if (fs.statSync(cache).isFile()) return cache
  } catch {
    /* 缓存不在，现做 */
  }
  const buffer = await jpegThumbBuffer(sourcePath, size, 82)
  fs.mkdirSync(path.dirname(cache), { recursive: true })
  const tmp = `${cache}.tmp`
  fs.writeFileSync(tmp, buffer)
  fs.renameSync(tmp, cache)
  return cache
}

/** 配方素材 → 输入目录：复制一份并交回 input 相对名（引擎的 refs 只吃磁盘路径）。 */
export function copyAssetToInput(source: string, label = ''): string {
  const ext = path.extname(source).toLowerCase()
  if (!uploads.ALLOWED_EXT.has(ext)) return ''
  const [stem, safeExt] = fsutil.dropName(label || path.basename(source))
  const dest = fsutil.uniquePath(paths.inputRoot(), stem, safeExt)
  fs.copyFileSync(source, dest)
  return path.basename(dest)
}

/** 配方内素材名：单层、无穿越。 */
function safeAsset(value: unknown): string {
  const name = fsutil.text(value, 200).replace(/^\/+|\/+$/g, '')
  return !name || name.includes('/') || name.includes('\\') || name.includes('..') ? '' : name
}

/** 规范化一条配方结果引用：只记产物根内的相对名，不复制文件。 */
function normResult(ref: unknown): { name: string } | null {
  let name: string
  if (typeof ref === 'string') {
    name = ref
  } else if (ref !== null && typeof ref === 'object' && !Array.isArray(ref)) {
    const item = ref as Record<string, unknown>
    name = String(item.name ?? item.filename ?? '')
  } else {
    return null
  }
  name = fsutil.text(name, 200).replace(/^\/+|\/+$/g, '')
  if (!name || name.includes('..') || name.includes('\\')) return null
  return { name }
}

/** 段表归一化：草稿允许 prompt 为空，越上限截断。 */
export function normalizeSegments(rawSegments: unknown): Array<Record<string, unknown>> {
  const segments: Array<Record<string, unknown>> = []
  for (const raw of (Array.isArray(rawSegments) ? rawSegments : []).slice(0, SEGMENTS_MAX)) {
    if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) continue
    const item = raw as Record<string, unknown>
    const seg: Record<string, unknown> = {
      prompt: fsutil.text(item.prompt, PROMPT_MAX),
      skill_id: fsutil.text(item.skill_id, 80),
      duration_sec: Math.trunc(fsutil.clamp(fsutil.num(item.duration_sec, 5), DIRECTOR_SEC_MIN, DIRECTOR_SEC_MAX)),
    }
    const mode = String(item.mode ?? '')
    seg.mode = (DIRECTOR_MODES as readonly string[]).includes(mode) ? mode : ''
    for (const key of ['first_frame', 'last_frame']) {
      const asset = safeAsset(item[key])
      if (asset) seg[key] = asset
    }
    const refs = item.refs !== null && typeof item.refs === 'object' && !Array.isArray(item.refs)
      ? item.refs as Record<string, unknown>
      : {}
    const kept: Record<string, string[]> = {}
    for (const [key, cap] of Object.entries(DIRECTOR_REF_CAPS)) {
      const vals = (Array.isArray(refs[key]) ? refs[key] : [])
        .map((v) => safeAsset(v))
        .filter((v) => v)
        .slice(0, cap)
      if (vals.length) kept[key] = vals
    }
    if (Object.keys(kept).length) seg.refs = kept
    const rawResults = Array.isArray(item.results) ? item.results.slice(0, 12) : []
    seg.results = rawResults.map((r) => normResult(r)).filter((r): r is { name: string } => r !== null)
    segments.push(seg)
  }
  return segments
}

/** 全局参数：只收白名单键，值做形态钳制。 */
export function normalizeShared(rawShared: unknown): Record<string, unknown> {
  const raw = rawShared !== null && typeof rawShared === 'object' && !Array.isArray(rawShared)
    ? rawShared as Record<string, unknown>
    : {}
  const shared: Record<string, unknown> = {}
  const mode = String(raw.mode ?? '')
  shared.mode = [...DIRECTOR_MODES, 'mixed'].includes(mode) ? mode : 'mixed'
  for (const [key, limit] of [['model', 120], ['resolution', 40], ['skill_id', 80], ['prompt', PROMPT_MAX]] as const) {
    const value = fsutil.text(raw[key], limit)
    if (value) shared[key] = value
  }
  for (const [key, low, high] of [['fps', 1, 120], ['seed', -1, 2 ** 31 - 1]] as const) {
    if (raw[key] !== null && raw[key] !== undefined) {
      shared[key] = Math.trunc(fsutil.clamp(fsutil.num(raw[key], 0), low, high))
    }
  }
  return shared
}

/** 角色参考图（identity_images）：单层安全名、去重、封顶 DIRECTOR_IDENTITY_CAP。
 *  directorSpec 读回这一键；写侧（saveRecipe / fromStoryboard）落同一份，两边不再各认各的。 */
function normalizeIdentity(raw: unknown): string[] {
  const out: string[] = []
  for (const item of Array.isArray(raw) ? raw : []) {
    const asset = safeAsset(item)
    if (asset && !out.includes(asset)) out.push(asset)
    if (out.length >= DIRECTOR_IDENTITY_CAP) break
  }
  return out
}

/** 整份配方校验后原子落盘（只写 custom/）：presets 是随包只读，改不动。 */
export function saveRecipe(payload: unknown): Record<string, unknown> {
  ensureDirs()
  const body = payload !== null && typeof payload === 'object' && !Array.isArray(payload)
    ? payload as Record<string, unknown>
    : {}
  const name = String(body.name ?? '').trim()
  if (!validName(name)) {
    throw new RecipeError('配方名不合法：不能含斜杠、`..`、点开头，长度上限 80')
  }
  const target = path.join(customDir(), name)
  const meta = (fsutil.readJson(path.join(target, 'recipe.json'), 'recipe') || {}) as Record<string, unknown>
  const title = (fsutil.text(body.title || name, NAME_MAX) || name)
  const hero = safeAsset(body.hero ?? meta.hero)
  const identity = normalizeIdentity(body.identity_images ?? meta.identity_images)
  const doc: Record<string, unknown> = {
    type: fsutil.text(body.type ?? meta.type ?? 'video_director', 40) || 'video_director',
    title,
    shared: normalizeShared(body.shared),
    segments: normalizeSegments(body.segments),
    updated: Date.now() / 1000,
  }
  if (hero) doc.hero = hero
  if (identity.length) doc.identity_images = identity
  fs.mkdirSync(path.join(target, 'assets'), { recursive: true })
  fsutil.writeJsonAtomic(path.join(target, 'recipe.json'), doc)
  return { name, source: 'custom', recipe: doc }
}

/** 镜头行 → 段提示词：与 web 侧 shotPrompt 同一口径（景别 · 运镜。plot；没有就只剩 plot）。
 *  plot 空的行给空串 —— fromStoryboard 按这一位跳行（与 web 解析器「缺 plot 的行跳过」同据）。
 *  词表与系统提示词都是中文常量，这一格不进 i18n（与 lib/storyboard.ts 的豁免同理）。 */
function shotPromptOf(shot: Record<string, unknown>): string {
  const plot = fsutil.text(shot.plot, PROMPT_MAX)
  if (!plot) return ''
  const head = [fsutil.text(shot.size, 40), fsutil.text(shot.camera, 120)].filter(Boolean).join(' · ')
  return head ? `${head}。${plot}` : plot
}

/** 媒体坐标（output/… 等）→ 配方 assets/ 里的一份：resolveId 认磁盘真身再复制，交回配方内资产名。
 *  同一坐标一次只复制一份；坐标认不出 / 文件已不在盘上给空 —— 那一行落纯文本段
 *  （与 directorSpec 的 resolve 同一容忍：帧可能被清走，镜头表照样值得存）。 */
function importFrameToAssets(recipeDir: string, raw: unknown, copied: Map<string, string>): string {
  const id = String(raw ?? '').trim()
  if (!id) return ''
  const hit = copied.get(id)
  if (hit !== undefined) return hit
  let name = ''
  const resolved = media.resolveId(id)
  if (resolved.ok) {
    try {
      const [stem, safeExt] = fsutil.dropName(path.basename(resolved.target))
      const dest = fsutil.uniquePath(path.join(recipeDir, 'assets'), stem, safeExt)
      fs.copyFileSync(resolved.target, dest)
      name = path.basename(dest)
    } catch {
      name = ''
    }
  }
  copied.set(id, name)
  return name
}

/** 故事板镜头表 → video_director 配方（画布坞「存为配方」那一发）：逐行一段
 *  （prompt = shotPromptOf），行首帧复制进 assets/ 落 first_frame，行参考图去重落
 *  identity_images（≤ DIRECTOR_IDENTITY_CAP），mode 认 DIRECTOR_MODES 才钉。
 *  段表交 saveRecipe 归一落盘 —— 存完 directorSpec 照跑（段就是 spec 段）。 */
export function fromStoryboard(payload: unknown): Record<string, unknown> {
  ensureDirs()
  const body = payload !== null && typeof payload === 'object' && !Array.isArray(payload)
    ? payload as Record<string, unknown>
    : {}
  const name = String(body.name ?? '').trim()
  if (!validName(name)) {
    throw new RecipeError('配方名不合法：不能含斜杠、`..`、点开头，长度上限 80')
  }
  const target = path.join(customDir(), name)
  fs.mkdirSync(path.join(target, 'assets'), { recursive: true })
  const copied = new Map<string, string>()
  const identity: string[] = []
  const segments: Array<Record<string, unknown>> = []
  for (const raw of (Array.isArray(body.shots) ? body.shots : []).slice(0, SEGMENTS_MAX)) {
    if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) continue
    const shot = raw as Record<string, unknown>
    const prompt = shotPromptOf(shot)
    if (!prompt) continue
    const seg: Record<string, unknown> = { prompt }
    if (shot.duration_sec !== undefined && shot.duration_sec !== null) seg.duration_sec = shot.duration_sec
    const mode = String(shot.mode ?? '')
    if ((DIRECTOR_MODES as readonly string[]).includes(mode)) seg.mode = mode
    const frame = importFrameToAssets(target, shot.frame, copied)
    if (frame) seg.first_frame = frame
    const refs = shot.refs !== null && typeof shot.refs === 'object' && !Array.isArray(shot.refs)
      ? shot.refs as Record<string, unknown>
      : {}
    for (const ref of Array.isArray(refs.images) ? refs.images : []) {
      const asset = importFrameToAssets(target, ref, copied)
      if (asset && !identity.includes(asset)) identity.push(asset)
      if (identity.length >= DIRECTOR_IDENTITY_CAP) break
    }
    segments.push(seg)
  }
  if (!segments.length) {
    throw new RecipeError('故事板里没有一行能用的镜头（表为空或逐行都缺 plot）')
  }
  saveRecipe({ name, title: body.title, type: 'video_director', segments, identity_images: identity })
  return { name, segments: segments.length, identity_images: identity.length }
}

/** 预设 → 用户配方：整目录复制（含 assets/），同名追加序号。 */
export function copyRecipe(name: string, newName = ''): Record<string, unknown> {
  const source = findRecipeDir(name)
  if (source === null) {
    throw new RecipeError(`配方不存在：${name}`)
  }
  ensureDirs()
  const trimmed = String(newName ?? '').trim()
  const base = (validName(trimmed) ? trimmed : '') || `${path.basename(source)}-copy`
  let target = path.join(customDir(), base)
  let counter = 1
  const exists = (): boolean => {
    try {
      return fs.statSync(target).isDirectory()
    } catch {
      return false
    }
  }
  while (exists()) {
    target = path.join(customDir(), `${base}-${counter}`)
    counter += 1
  }
  fs.cpSync(source, target, { recursive: true })
  const meta = (fsutil.readJson(path.join(target, 'recipe.json'), 'recipe') || {}) as Record<string, unknown>
  meta.title = fsutil.text(newName || path.basename(target), NAME_MAX) || path.basename(target)
  fsutil.writeJsonAtomic(path.join(target, 'recipe.json'), meta)
  return { name: path.basename(target), source: 'custom' }
}

/** 删一份配方：只删 custom/，presets 是随包预设，一张都不删。 */
export function deleteRecipe(name: string): string {
  const recipeDir = findRecipeDir(name)
  if (recipeDir === null) {
    throw new RecipeError(`配方不存在：${name}`)
  }
  if (path.dirname(recipeDir) !== customDir()) {
    throw new RecipeError('预设配方只读：先「另存为我的配方」再删')
  }
  fs.rmSync(recipeDir, { recursive: true, force: true })
  return path.basename(recipeDir)
}

/** 取可改配方的 (目录, meta)：预设只读，改之前必须先另存为自己的配方。 */
function editableMeta(name: string): [string, Record<string, unknown>] {
  const recipeDir = findRecipeDir(name)
  if (recipeDir === null) {
    throw new RecipeError(`配方不存在：${name}`)
  }
  if (path.dirname(recipeDir) !== customDir()) {
    throw new RecipeError('预设配方只读：先「另存为我的配方」再改')
  }
  return [recipeDir, recipeMeta(recipeDir)]
}

/** 设封面：hero 必须指到 assets/ 或 samples/ 里真实存在的文件。 */
export function setHero(name: string, asset: unknown): string {
  const [recipeDir, meta] = editableMeta(name)
  const wanted = safeAsset(asset)
  if (wanted && assetPath(recipeDir, wanted) === null) {
    throw new RecipeError(`封面素材不存在：${wanted}`)
  }
  if (wanted) meta.hero = wanted
  else delete meta.hero
  fsutil.writeJsonAtomic(path.join(recipeDir, 'recipe.json'), meta)
  return wanted
}

/** 删一条示例结果：只删配方目录里的文件，产物根里的原件不动。 */
export function deleteSample(name: string, asset: unknown): string {
  const [recipeDir] = editableMeta(name)
  const wanted = safeAsset(asset)
  const target = assetPath(recipeDir, wanted, 'samples')
  if (target === null) {
    throw new RecipeError(`示例结果不存在：${wanted}`)
  }
  fs.unlinkSync(target)
  return wanted
}

/** 把产物回填到某一段：只记产物根内的相对名并按名去重，返回该段现有条数。 */
export function addResults(name: string, segmentIndex: unknown, refs: unknown): number {
  const [recipeDir, meta] = editableMeta(name)
  const segments = normalizeSegments(meta.segments)
  const index = strictInt(segmentIndex)
  if (index === null) {
    throw new RecipeError('段序号必须是整数')
  }
  if (!(index >= 0 && index < segments.length)) {
    throw new RecipeError(`段序号越界：${index}（共 ${segments.length} 段）`)
  }
  const existing = ((segments[index].results as Array<{ name: string }>) ?? []).map((r) => r.name)
  for (const ref of Array.isArray(refs) ? refs : []) {
    const norm = normResult(ref)
    if (norm && !existing.includes(norm.name)) existing.push(norm.name)
    if (existing.length >= 12) break
  }
  segments[index].results = existing.map((item) => ({ name: item }))
  meta.segments = segments
  fsutil.writeJsonAtomic(path.join(recipeDir, 'recipe.json'), meta)
  return existing.length
}

/** 改一段时长（整数秒）：边界与导演页输入框同一份 min-max。 */
export function setSegmentDuration(name: string, segmentIndex: unknown, seconds: unknown): number {
  const [recipeDir, meta] = editableMeta(name)
  const segments = normalizeSegments(meta.segments)
  const index = strictInt(segmentIndex)
  if (index === null) {
    throw new RecipeError('段序号必须是整数')
  }
  if (!(index >= 0 && index < segments.length)) {
    throw new RecipeError(`段序号越界：${index}（共 ${segments.length} 段）`)
  }
  const value = Math.trunc(fsutil.clamp(fsutil.num(seconds, 5), DIRECTOR_SEC_MIN, DIRECTOR_SEC_MAX))
  segments[index].duration_sec = value
  meta.segments = segments
  fsutil.writeJsonAtomic(path.join(recipeDir, 'recipe.json'), meta)
  return value
}

function strictInt(value: unknown): number | null {
  if (typeof value === 'number') return Number.isFinite(value) ? Math.trunc(value) : null
  if (typeof value === 'boolean') return value ? 1 : 0
  if (typeof value === 'string') {
    const t = value.trim()
    return /^[+-]?\d+$/.test(t) ? parseInt(t, 10) : null
  }
  return null
}

/**
 * 导演页要的配方 spec：把每段有效首帧 / 尾帧 / 多路参考解析成 input 相对名。
 * 素材从配方 `assets/` **复制进 `input/`**，交回 input 相对名 ——
 * 引擎的 first_frame / last_frame / ref_images 只吃磁盘路径。
 * 额外交回 `identity_images`：配方「角色参考图」解析出的身份参考（有才写该键）。
 */
export function directorSpec(name: string): Record<string, unknown> {
  const recipeDir = findRecipeDir(name)
  if (recipeDir === null) {
    throw new RecipeError(`配方不存在：${name}`)
  }
  const meta = recipeMeta(recipeDir)
  if (meta.type !== 'video_director') {
    throw new RecipeError(`配方不是 video_director 类型：${name}`)
  }
  const shared = normalizeShared(meta.shared)

  // 同一份素材一次 spec 只复制一次：首帧与 refs.images[0] 是同一张图时交回同一个名字。
  const copied = new Map<string, string>()
  const resolve = (asset: unknown): string => {
    const key = safeAsset(asset)
    if (!key) return ''
    const hit = copied.get(key)
    if (hit !== undefined) return hit
    const source = assetPath(recipeDir, key)
    const got = source !== null ? copyAssetToInput(source, key) : ''
    copied.set(key, got)
    return got
  }

  const segments: Array<Record<string, unknown>> = []
  normalizeSegments(meta.segments).forEach((seg, index) => {
    const refs = (seg.refs ?? {}) as Record<string, unknown>
    const refImages = Array.isArray(refs.images) ? refs.images as string[] : []
    const first = seg.first_frame || refImages[0] || ''
    const entry: Record<string, unknown> = {
      index,
      prompt: seg.prompt || '',
      skill_id: seg.skill_id || shared.skill_id || '',
      duration_sec: seg.duration_sec,
      mode: seg.mode || shared.mode || '',
      ref_input: first ? resolve(first) : null,
      last_input: seg.last_frame ? resolve(seg.last_frame) : null,
      refs: {},
      results: ((seg.results as Array<{ name: string }>) ?? []).map((r) => r.name),
    }
    const resolved: Record<string, string[]> = {}
    for (const key of Object.keys(DIRECTOR_REF_CAPS)) {
      const names: string[] = []
      for (const asset of Array.isArray(refs[key]) ? refs[key] as unknown[] : []) {
        const got = resolve(asset)
        if (got && !names.includes(got)) names.push(got)
      }
      if (names.length) resolved[key] = names
    }
    if (Object.keys(resolved).length) entry.refs = resolved
    segments.push(entry)
  })

  const identity: string[] = []
  const rawIdentity = Array.isArray(meta.identity_images) ? meta.identity_images : []
  for (const asset of rawIdentity) {
    const got = resolve(safeAsset(asset))
    if (got && !identity.includes(got)) identity.push(got)
    if (identity.length >= DIRECTOR_IDENTITY_CAP) break
  }

  const spec: Record<string, unknown> = {
    name: path.basename(recipeDir),
    title: String(meta.title ?? '') || path.basename(recipeDir),
    shared,
    segments,
  }
  if (identity.length) spec.identity_images = identity
  return spec
}