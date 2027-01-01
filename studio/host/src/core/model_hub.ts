/**
 * 模型取件 hub（P1）：Python 参照实现 `model_hub.py` 的逐条移植 ——
 * 缺口清单里的那几条，直接从双源（ModelScope / HuggingFace）拉进模型根。
 *
 * 口径要点（与参照实现一致，差异在文末记账）：
 * - **落点 = 模型根 + 清单目录**：清单 `category` 定落点，越出模型根一律拒（这条路由能写盘）。
 * - **只取缺口清单声明过的仓库**：放开成「给什么 URL 下什么」就是任意主机抓取 + 任意落盘。
 *   整仓浏览条目挑中的文件要先在实时文件树里对得上才放行 —— 不发明 URL。
 * - **断点形状**：`<目标名>.part` + `.part.meta.json`；续传吃 Range；断点与本次文件不一致
 *   就清掉重下并在快照里说清。
 * - **暂停留断点、取消清断点**；单任务 + 队列（后点的进队列，前一条落定自动接力）。
 * - 完整性两道关：字节数（`done == total` 才原子落位）+ 清单摘要（sha256 优先、
 *   没有 hash 对账 size_bytes；不吻合 = `.part` 改名 `.bad` 保留现场 + 显式报码）。
 *
 * 与参照实现的差异（记账）：
 * - 系统代理：aiohttp `trust_env=True` → undici `EnvHttpProxyAgent`（同一语义：认环境变量代理）；
 * - `sock_read` 空闲超时：aiohttp 内建 → 这里逐块重置的看门狗（语义同：多久没 chunk 算断）；
 * - 磁盘对账：`shutil.disk_usage` → `fs.statfsSync`（读不到不拦路，与参照同口径）；
 * - sha256：线程池 → crypto 流（同样不占事件循环）。
 */
import crypto from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'
import { EnvHttpProxyAgent, fetch as hubFetch, type Dispatcher } from 'undici'
import * as fsutil from './fsutil.ts'
import type { EngineProvider } from './engine_provider.ts'
import * as modelCatalog from './model_catalog.ts'
import * as modelFamilies from './model_families.ts'
import * as paths from './paths.ts'
import { pyRound } from './sysinfo.ts'

export const MS_BASE = 'https://modelscope.cn'
export const HF_DEFAULT_ENDPOINT = 'https://huggingface.co'
export const USER_AGENT = 'neo-studio'
// 国内网络默认解析不到 huggingface.co：报错要给「换镜像端点」这条出路
export const HF_UNREACHABLE_HINT = '（HF 端点连不上：把「HF 端点」改成镜像站根地址，如 https://hf-mirror.com）'
export const MS_UNREACHABLE_HINT = '（ModelScope 连不通：检查本机网络与代理后重试，或改用 HF 端点）'
export const SETTINGS_FILENAME = 'model_hub.json'
export const SOURCES = ['modelscope', 'huggingface'] as const
export const PART_SUFFIX = '.part'
export const META_SUFFIX = '.part.meta.json'
export const BAD_SUFFIX = '.bad' // 引擎 acquire.BAD_SUFFIX 同口径：坏件保留为 <名>.bad 供人工比对
export const DISK_MARGIN_BYTES = 512 * 1024 * 1024 // 引擎 acquire.DISK_MARGIN_BYTES 同值
export const FILE_CACHE_TTL_SEC = 600
export const MAX_QUEUE = 12
export const MAX_HISTORY = 24
export const MAX_REPO_FILES = 400

export interface HubSettings {
  source: string
  hf_endpoint: string
  hf_token: string
  ms_token: string
  timeout_total: number
  sock_read: number
}

export const DEFAULT_SETTINGS: HubSettings = {
  source: 'modelscope',
  hf_endpoint: HF_DEFAULT_ENDPOINT,
  hf_token: '',
  ms_token: '',
  timeout_total: 3600,
  sock_read: 180,
}

// 仓库里的模型文件扩展名：非这一批不进可下载清单（config.json / .md 不是权重）
export const MODEL_EXTENSIONS = new Set(['.safetensors', '.bin', '.pth', '.pt', '.ckpt', '.gguf', '.onnx', '.npz'])

// split_files/<category>/ 是 Comfy-Org repackaged 仓库的落盘约定；仓库根散放的那批按文件名关键词兜底
export const SPLIT_CATEGORY: Record<string, string> = {
  checkpoints: 'checkpoints',
  diffusion_models: 'diffusion_models',
  transformer: 'diffusion_models',
  unet: 'diffusion_models',
  vae: 'vae',
  vae_encode: 'vae',
  vae_decode: 'vae',
  audio_vae: 'audio_vae',
  text_encoders: 'text_encoders',
  text_encoder: 'text_encoders',
  clip: 'text_encoders',
  clip_vision: 'clip_vision',
  loras: 'loras',
  lora: 'loras',
  controlnet: 'controlnet',
  model_patches: 'model_patches',
  upscale_models: 'upscale_models',
  latent_upscale_models: 'upscale_models',
  audio_encoders: 'audio_encoders',
}

export const FILENAME_CATEGORY: Array<[string, string]> = [
  ['clip_vision', 'clip_vision'],
  ['audio_vae', 'audio_vae'],
  ['vae', 'vae'],
  ['lora', 'loras'],
  ['esrgan', 'upscale_models'],
  ['upscale', 'upscale_models'],
  ['upscaler', 'upscale_models'],
  ['controlnet', 'controlnet'],
  ['text_encoder', 'text_encoders'],
  ['t5', 'text_encoders'],
  ['qwen', 'text_encoders'],
  ['gemma', 'text_encoders'],
  ['llama', 'text_encoders'],
]

// 非法字符类两个版本共用一个源：替换要全局版（Python re.sub 是全换），
// 形状检查用非全局版 —— /g 的 .test() 带 lastIndex 状态，逐段检查会串味。
const BAD_FILE_CHARS = /[<>:"/\\|?*\u0000-\u001f]/g
const BAD_FILE_CHAR_RE = /[<>:"/\\|?*\u0000-\u001f]/
const WINDOWS_RESERVED = new Set(['con', 'prn', 'aux', 'nul'])

/** 取件层的显式错误：code 进响应体、status 进 HTTP 状态，不粉饰成「操作失败」。 */
export class HubError extends Error {
  readonly code: string
  readonly status: number
  constructor(code: string, message: string, status = 400) {
    super(message)
    this.code = code
    this.name = 'HubError'
    this.status = status
  }
}

// ---------------------------------------------------------------------------
// 设置（`<数据根>/configs/model_hub.json`）
// ---------------------------------------------------------------------------

export function settingsPath(): string {
  return path.join(paths.configsDir(), SETTINGS_FILENAME)
}

/** 镜像端点必须是 http(s) 绝对地址；非法值回落官方端点。 */
export function cleanEndpoint(value: unknown): string {
  const ep = String(value ?? '').trim().replace(/\/+$/, '')
  if (ep.startsWith('https://') || ep.startsWith('http://')) return ep
  return HF_DEFAULT_ENDPOINT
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

export function coerceSettings(raw: Record<string, unknown> | null): HubSettings {
  const settings: Record<string, unknown> = { ...DEFAULT_SETTINGS }
  for (const [key, value] of Object.entries(raw ?? {})) {
    if (key in DEFAULT_SETTINGS) settings[key] = value
  }
  settings.source = (SOURCES as readonly string[]).includes(String(settings.source)) ? String(settings.source) : 'modelscope'
  settings.hf_endpoint = cleanEndpoint(settings.hf_endpoint)
  for (const key of ['hf_token', 'ms_token']) {
    settings[key] = String(settings[key] ?? '').trim()
  }
  for (const key of ['timeout_total', 'sock_read']) {
    const parsed = strictInt(settings[key])
    settings[key] = parsed === null ? DEFAULT_SETTINGS[key as keyof HubSettings] : Math.max(10, parsed)
  }
  return settings as unknown as HubSettings
}

export function loadSettings(): HubSettings {
  const stored = fsutil.readJson(settingsPath(), 'hub settings')
  return coerceSettings(stored !== null && typeof stored === 'object' ? stored : null)
}

export const SECRET_KEYS = ['hf_token', 'ms_token'] as const

/**
 * 合并落盘：只吃白名单键；Token 只写这一份本机设置文件，回前端一律抹值。
 * 留空保存 = 不改（merged 语义），清除要显式发空串。
 */
export function saveSettings(patch: unknown): HubSettings {
  const merged = loadSettings() as unknown as Record<string, unknown>
  if (patch !== null && typeof patch === 'object' && !Array.isArray(patch)) {
    for (const [key, value] of Object.entries(patch as Record<string, unknown>)) {
      if (key in DEFAULT_SETTINGS) merged[key] = value
    }
  }
  const settings = coerceSettings(merged)
  fsutil.writeJsonAtomic(settingsPath(), settings)
  return settings
}

/**
 * 给前端的设置：Token 只回「填过没有」，绝不回值 —— 取件快照每 ~1s 轮一发、
 * 面板每轮重画，token 明文进页面就是进 devtools、进 console 历史。
 */
export function publicSettings(settings: HubSettings): Record<string, unknown> {
  const publicRow = { ...settings } as Record<string, unknown>
  for (const key of SECRET_KEYS) {
    publicRow[`${key}_set`] = Boolean(String(publicRow[key] ?? '').trim())
    publicRow[key] = ''
  }
  return publicRow
}

// ---------------------------------------------------------------------------
// 源 URL 与请求头
// ---------------------------------------------------------------------------

export function hfApiModelUrl(endpoint: string, repo: string): string {
  return `${cleanEndpoint(endpoint)}/api/models/${repo}`
}

export function hfResolveUrl(endpoint: string, repo: string, filePath: string): string {
  return `${cleanEndpoint(endpoint)}/${repo}/resolve/main/${filePath}`
}

export function msFilesUrl(repo: string, root = ''): string {
  const url = `${MS_BASE}/api/v1/models/${repo}/repo/files?Revision=master`
  return root ? `${url}&Root=${root}` : url
}

export function msResolveUrl(repo: string, filePath: string): string {
  return `${MS_BASE}/models/${repo}/resolve/master/${filePath}`
}

export function resolveUrl(source: string, repo: string, filePath: string, settings: HubSettings): string {
  if (source === 'modelscope') return msResolveUrl(repo, filePath)
  return hfResolveUrl(settings.hf_endpoint, repo, filePath)
}

export function sourceHeaders(source: string, settings: HubSettings): Record<string, string> {
  const headers: Record<string, string> = { 'User-Agent': USER_AGENT }
  const token = String((source === 'modelscope' ? settings.ms_token : settings.hf_token) ?? '').trim()
  if (token) headers.Authorization = `Bearer ${token}`
  return headers
}

export function unreachableHint(source: string): string {
  if (source === 'huggingface') return HF_UNREACHABLE_HINT
  if (source === 'modelscope') return MS_UNREACHABLE_HINT
  return ''
}

// 系统代理：aiohttp `trust_env=True` 的同语义 —— 认环境变量里的代理（HF 那一路直连必挂）。
// fetch 走 npm undici 自家的 fetch（`hubFetch`）：与 EnvHttpProxyAgent 同一版本族，
// dispatcher 原生收它的 Dispatcher，不再跨到 Node 内置 undici 的类型宇宙。
// （2026-12-21 实机：Node 24 内置 undici 7.21 的 fetch handler 没有 onRequestStart，
//  npm undici 8 的 Client 校验必拒 —— invalid onRequestStart method，hub 全腿挂。
//  用自家 fetch 版本族自洽，不赌内置版本；Node 22–24（内置 undici 7）与 26（内置 8）都通。）
let hubDispatcher: Dispatcher | null = null

function dispatcher(): Dispatcher {
  if (hubDispatcher === null) hubDispatcher = new EnvHttpProxyAgent()
  return hubDispatcher
}

/** 数组字段的容错读法：网关把列表发成字符串或对象是常态。 */
function listOf(value: unknown): unknown[] {
  return Array.isArray(value) ? value : []
}

function isObjectRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

// ---------------------------------------------------------------------------
// 名称安全与落点
// ---------------------------------------------------------------------------

/** 仓库内文件名 → 安全 basename：去目录、去非法字符、拒 `..` 与 Windows 保留名。 */
export function sanitizeFilename(raw: unknown): string {
  let name = String(raw ?? '').replace(/\\/g, '/').split('/').pop()?.trim() ?? ''
  name = name.replace(BAD_FILE_CHARS, '_').replace(/^[ .]+|[ .]+$/g, '')
  if (!name || name === '..' || (name.split('.')[0] ?? '').toLowerCase() && WINDOWS_RESERVED.has(name.split('.')[0].toLowerCase())) {
    return ''
  }
  return fsutil.cpSlice(name, 180)
}

/** 模型根下的相对目录：丢掉 `.` / `..` 与非法段。 */
export function sanitizeRelDir(raw: unknown): string {
  const text = String(raw ?? '').replace(/\\/g, '/').replace(/^\/+|\/+$/g, '')
  const parts = text.split('/').filter((p) => p && p !== '.' && p !== '..' && !BAD_FILE_CHAR_RE.test(p))
  return fsutil.cpSlice(parts.join('/'), 180)
}

export function validateRepo(raw: unknown): string {
  const repo = String(raw ?? '').trim().replace(/^\/+|\/+$/g, '')
  const parts = repo.split('/').filter(Boolean)
  if (parts.length < 2 || parts.some((p) => p === '..' || BAD_FILE_CHAR_RE.test(p))) {
    throw new HubError('repo_invalid', `非法仓库名：${repo}`, 400)
  }
  return parts.join('/')
}

export function validateRepoPath(raw: unknown): string {
  const filePath = String(raw ?? '').replace(/\\/g, '/').replace(/^\/+|\/+$/g, '')
  const parts = filePath.split('/').filter(Boolean)
  if (!parts.length || parts.some((p) => p === '..')) {
    throw new HubError('path_invalid', `非法仓库内路径：${filePath}`, 400)
  }
  return parts.join('/')
}

/** 仓库内路径 → 模型根下的落点目录（split_files 约定优先，文件名关键词兜底）。 */
export function inferCategory(relPath: string): string {
  const norm = String(relPath ?? '').replace(/\\/g, '/')
  const parts = norm.split('/')
  if (parts.length >= 2 && parts[0] === 'split_files') {
    const mapped = SPLIT_CATEGORY[(parts[1] ?? '').toLowerCase()] ?? ''
    if (mapped) return mapped
  }
  const name = (parts[parts.length - 1] ?? '').toLowerCase()
  if (name.endsWith('.gguf')) return 'diffusion_models'
  for (const [keyword, category] of FILENAME_CATEGORY) {
    if (name.includes(keyword)) return category
  }
  return 'diffusion_models'
}

export function isModelFile(relPath: string): boolean {
  return MODEL_EXTENSIONS.has(path.extname(String(relPath ?? '').replace(/\\/g, '/')).toLowerCase())
}

/** 落点 = 模型根 / 清单目录 / 安全文件名；越出模型根显式拒。 */
export function targetFor(category: string, filename: string): string {
  const root = paths.modelRoot()
  const name = sanitizeFilename(filename)
  if (!name) {
    throw new HubError('name_invalid', `非法落盘文件名：${filename}`, 400)
  }
  if (!MODEL_EXTENSIONS.has(path.extname(name).toLowerCase())) {
    throw new HubError('name_invalid', `不是模型文件（扩展名不在白名单）：${name}`, 400)
  }
  const parts = sanitizeRelDir(category).split('/').filter(Boolean)
  const dest = parts.length ? path.join(root, ...parts, name) : path.join(root, name)
  try {
    fsutil.relInside(root, dest)
  } catch (exc) {
    if (exc instanceof fsutil.FsError) {
      throw new HubError(exc.code, `落盘路径越出模型根：${dest}`, 403)
    }
    throw exc
  }
  return dest
}

export function partPaths(dest: string): [string, string] {
  return [
    path.join(path.dirname(dest), path.basename(dest) + PART_SUFFIX),
    path.join(path.dirname(dest), path.basename(dest) + META_SUFFIX),
  ]
}

export function readResumeMeta(metaPath: string): Record<string, unknown> {
  const data = fsutil.readJson(metaPath, 'resume meta')
  return data !== null && typeof data === 'object' ? data : {}
}

export function writeResumeMeta(metaPath: string, state: DownloadState): void {
  fsutil.writeJsonAtomic(metaPath, {
    source: String(state.source ?? ''),
    repo: String(state.repo ?? ''),
    path: String(state.path ?? ''),
    total: Math.trunc(Number(state.total ?? 0) || 0),
    etag: String(state.etag ?? ''),
    done: Math.trunc(Number(state.done ?? 0) || 0),
  })
}

export function clearPart(part: string, meta: string): void {
  for (const p of [part, meta]) {
    try {
      fs.unlinkSync(p)
    } catch {
      /* 不在就不在 */
    }
  }
}

// ---------------------------------------------------------------------------
// 仓库放行（allowlist = 缺口清单，真源在引擎侧）
// ---------------------------------------------------------------------------

export interface CatalogIndex {
  declared: Map<string, string>
  browse: Set<string>
  repos: Map<string, Set<string>>
  items: Map<string, modelCatalog.CatalogItem>
}

/** 清单索引：`(仓库, 路径)` → 条目 id；`(来源, 仓库)` → 整仓浏览；仓库集合按来源分桶。 */
export function catalogIndex(catalog?: modelCatalog.CatalogPayload | null): CatalogIndex {
  const cat = catalog ?? modelCatalog.loadCatalog()
  const declared = new Map<string, string>()
  const browse = new Set<string>()
  const repos = new Map<string, Set<string>>()
  const items = new Map<string, modelCatalog.CatalogItem>()
  for (const item of cat.items ?? []) {
    items.set(String(item.id), item)
    for (const src of item.sources ?? []) {
      const source = String(src.source ?? '')
      const repo = String(src.repo ?? '').trim().toLowerCase()
      const filePath = String(src.path ?? '').trim()
      if (!repo || !(SOURCES as readonly string[]).includes(source)) continue
      let bucket = repos.get(source)
      if (!bucket) {
        bucket = new Set()
        repos.set(source, bucket)
      }
      bucket.add(repo)
      if (filePath) {
        // 同一份 repack 文件在两个源各解析一次：放行按仓库 + 路径认，不绑来源
        declared.set(`${repo}\u0000${filePath.toLowerCase()}`, String(item.id))
      } else {
        browse.add(`${source}\u0000${repo}`)
      }
    }
  }
  return { declared, browse, repos, items }
}

/** 这一条走哪个源：用户点名的优先，其次设置里的默认源，再落清单里的第一条。 */
export function itemSource(item: { sources?: unknown }, wanted: string, settings: HubSettings): string {
  const available = listOf(item.sources)
    .filter(isObjectRecord)
    .map((s) => String(s.source ?? ''))
    .filter((s) => (SOURCES as readonly string[]).includes(s))
  for (const cand of [wanted, settings.source]) {
    if (available.includes(cand)) return cand
  }
  return available.length ? available[0] : ''
}

export function sourceEntry(item: { sources?: unknown }, source: string): Record<string, unknown> {
  for (const src of listOf(item.sources)) {
    if (isObjectRecord(src) && String(src.source) === source) return src
  }
  return {}
}

export interface DownloadPlan {
  item_id: string
  source: string
  repo: string
  path: string
  filename: string
  category: string
  size_gb: number
  sha256: string
  size_bytes: number
  browse_only: boolean
}

/**
 * 把「点哪一条取件」翻成可执行的四元组；清单外的仓库 / 文件名 / 路径一律显式拒。
 * `path` 只吃清单声明过的那一条；整仓浏览条目允许挑文件，但要过实时文件树那一关。
 */
export function resolveRequest(
  payload: Record<string, unknown>, settings: HubSettings,
  catalog?: modelCatalog.CatalogPayload | null,
): DownloadPlan {
  const index = catalogIndex(catalog)
  const itemId = String(payload.item_id ?? '').trim()
  const item = index.items.get(itemId)
  if (item === undefined) {
    throw new HubError('item_not_found', `缺口清单里没有这一条：${itemId}`, 404)
  }
  const wantedSource = String(payload.source ?? '').trim()
  const source = itemSource(item, wantedSource, settings)
  if (!(SOURCES as readonly string[]).includes(source)) {
    throw new HubError('source_unknown', `这一条没有可用的下载源：${itemId}`, 400)
  }
  if (wantedSource && wantedSource !== source) {
    const options = listOf(item.sources)
      .map((s) => String(isObjectRecord(s) ? s.source ?? '' : ''))
      .sort()
      .join('、')
    // 用户点了某一枚源就吃某一枚：静默换源在 HF 解析不到的机器上是「按了 ModelScope 却在拉 HF」
    throw new HubError('source_unknown', `这一条没有源 ${wantedSource}（可用：${options}）`, 400)
  }
  const entry = sourceEntry(item, source)
  const repo = validateRepo(entry.repo)
  const declaredPath = String(entry.url_path ?? entry.path ?? '').trim()
  const picked = String(payload.path ?? '').trim()
  let filePath: string
  if (picked) {
    filePath = validateRepoPath(picked)
    if (declaredPath && filePath.toLowerCase() !== declaredPath.toLowerCase()) {
      throw new HubError('path_not_declared', `这一条清单认的是 ${declaredPath}，挑中的是 ${filePath}`, 400)
    }
  } else {
    if (!declaredPath) {
      throw new HubError('path_missing',
        `清单只认到仓库（${repo}）：先进仓库挑一个文件再下载`, 400)
    }
    filePath = validateRepoPath(declaredPath)
  }
  const wanted = String(payload.filename ?? '').trim() || filePath.replace(/\\/g, '/').split('/').pop() || ''
  const name = sanitizeFilename(wanted)
  const allowed = [...(item.files ?? []), ...(item.alt_files ?? [])]
    .map((f) => String(f ?? '').toLowerCase())
  if (allowed.length && !allowed.includes(name.toLowerCase())) {
    // 落名必须是引擎认得的那个：名字写歪了，文件就躺在盘上而引擎看不见
    throw new HubError('name_not_in_catalog',
      `落名 ${name} 不在这一条的期望文件里（${(item.files ?? []).map(String).join('、')}）`, 400)
  }
  // 校验位只在文件与清单声明路径吻合时才带 —— 宁可不校验，不可校验错。
  const verified = Boolean(declaredPath) && filePath.toLowerCase() === declaredPath.toLowerCase()
  return {
    item_id: itemId,
    source,
    repo,
    path: filePath,
    filename: name,
    category: String(item.category ?? '').trim(),
    size_gb: fsutil.num(item.size_gb, 0),
    sha256: verified ? String(entry.sha256 ?? '') : '',
    size_bytes: verified ? Math.trunc(fsutil.num(entry.size_bytes, 0)) : 0,
    browse_only: !declaredPath,
  }
}

/**
 * 放行判据：仓库必须在清单里；路径要么清单声明过，要么在实时文件树里对得上。
 * 仓库名大小写按清单归一后的形态比（清单会小写），拼 URL 仍用原样。
 */
export async function ensurePathAllowed(
  plan: DownloadPlan, settings: HubSettings, catalog?: modelCatalog.CatalogPayload | null,
): Promise<void> {
  const index = catalogIndex(catalog)
  const bucket = index.repos.get(plan.source)
  if (!bucket || !bucket.has(plan.repo.toLowerCase())) {
    throw new HubError('repo_not_allowed', `仓库不在缺口清单里，不代为下载：${plan.repo}`, 403)
  }
  if (index.declared.has(`${plan.repo.toLowerCase()}\u0000${plan.path.toLowerCase()}`)) return
  const files = await repoFiles(plan.source, plan.repo, settings)
  if (!files.some((f) => String(f.path).toLowerCase() === plan.path.toLowerCase())) {
    throw new HubError('path_not_in_repo', `仓库树里没有这个文件：${plan.repo}/${plan.path}`, 404)
  }
}

// ---------------------------------------------------------------------------
// 实时文件树（整仓浏览条目挑文件用）
// ---------------------------------------------------------------------------

const fileCache = new Map<string, [number, Array<{ path: string; size: number }>]>()

export function normalizeHfFiles(body: Record<string, unknown> | null): Array<{ path: string; size: number }> {
  const out: Array<{ path: string; size: number }> = []
  for (const entry of (body?.siblings as unknown[]) ?? []) {
    const item = entry !== null && typeof entry === 'object' ? entry as Record<string, unknown> : {}
    const filePath = String(item.rfilename ?? '').replace(/\\/g, '/')
    if (!filePath) continue
    const lfs = item.lfs !== null && typeof item.lfs === 'object' ? item.lfs as Record<string, unknown> : {}
    out.push({ path: filePath, size: Math.trunc(fsutil.num(lfs.size ?? item.size, 0)) })
  }
  return out
}

export function normalizeMsFiles(entries: unknown, prefix = ''): Array<{ path: string; size: number }> {
  const out: Array<{ path: string; size: number }> = []
  for (const entry of (Array.isArray(entries) ? entries : [])) {
    const item = entry !== null && typeof entry === 'object' ? entry as Record<string, unknown> : {}
    const name = String(item.Name ?? '').trim()
    if (!name) continue
    const filePath = prefix ? `${prefix}/${name}` : name
    if (String(item.Type ?? '').toLowerCase() === 'blob') {
      out.push({ path: filePath, size: Math.trunc(fsutil.num(item.Size, 0)) })
    }
  }
  return out
}

async function getJson(
  url: string, headers: Record<string, string>, params?: Record<string, string>,
  timeoutSec = 30, source = '',
): Promise<Record<string, unknown>> {
  const query = params ? `?${new URLSearchParams(params).toString()}` : ''
  let res: Response
  try {
    res = await hubFetch(url + query, {
      headers,
      signal: AbortSignal.timeout(timeoutSec * 1000),
      dispatcher: dispatcher(),
    })
  } catch (exc) {
    throw new HubError('source_unreachable',
      `网络请求失败：${describeFetchError(exc)}${unreachableHint(source)}`, 502)
  }
  if (res.status === 404) {
    throw new HubError('not_found', `仓库在该源不存在${unreachableHint(source)}`, 404)
  }
  if (res.status === 401) {
    throw new HubError('need_token', '该源需要有效 Token（受限仓库或未登录）', 401)
  }
  if (res.status !== 200) {
    throw new HubError('source_http', `源返回 HTTP ${res.status}`, 502)
  }
  try {
    const data: unknown = await res.json()
    if (data === null || typeof data !== 'object' || Array.isArray(data)) {
      throw new Error('not-an-object')
    }
    return data as Record<string, unknown>
  } catch (exc) {
    throw new HubError('source_body', `源返回的不是预期 JSON：${exc instanceof Error ? exc.constructor.name : 'Error'}`, 502)
  }
}

function describeFetchError(exc: unknown): string {
  const err = exc as { name?: string; message?: string; cause?: { message?: string } }
  const cause = err?.cause?.message ? ` (${err.cause.message})` : ''
  return `${err?.name ?? 'Error'}: ${String(err?.message ?? exc)}${cause}`
}

/** 仓库内的全部模型文件（ModelScope 逐层下探，上限 60 次请求；HF 一发 API）。 */
export async function repoFiles(
  source: string, repo: string, settings: HubSettings, refresh = false,
): Promise<Array<{ path: string; size: number }>> {
  const key = `${source}\u0000${repo}`
  const cached = fileCache.get(key)
  if (cached && !refresh && (Date.now() / 1000 - cached[0]) < FILE_CACHE_TTL_SEC) {
    return cached[1]
  }
  const collected: Array<{ path: string; size: number }> = []
  if (source === 'modelscope') {
    const headers = sourceHeaders(source, settings)
    const dirs = ['']
    let requests = 0
    while (dirs.length && requests < 60) {
      const root = dirs.shift() as string
      const body = await getJson(msFilesUrl(repo, root), headers, undefined, 30, source)
      requests += 1
      const data = body.Data !== null && typeof body.Data === 'object' ? body.Data as Record<string, unknown> : {}
      const entries = Array.isArray(data.Files) ? data.Files : []
      collected.push(...normalizeMsFiles(entries, root))
      for (const entry of entries) {
        const item = entry !== null && typeof entry === 'object' ? entry as Record<string, unknown> : {}
        const name = String(item.Name ?? '').trim()
        if (String(item.Type ?? '').toLowerCase() === 'tree' && name) {
          dirs.push(root ? `${root}/${name}` : name)
        }
      }
    }
  } else {
    const body = await getJson(
      hfApiModelUrl(settings.hf_endpoint, repo), sourceHeaders(source, settings),
      { blobs: 'true' }, 30, source,
    )
    collected.push(...normalizeHfFiles(body))
  }
  const files = collected.filter((f) => isModelFile(f.path))
  fileCache.set(key, [Date.now() / 1000, files])
  return files
}

/** 给文件树贴上下手信息：建议落点目录 + 清单里对应的条目 id。 */
export function enrichRepoFiles(
  files: Array<Record<string, unknown>>, catalog?: modelCatalog.CatalogPayload | null,
): Array<Record<string, unknown>> {
  const declared = catalogIndex(catalog).declared
  const out: Array<Record<string, unknown>> = []
  for (const entry of files) {
    const filePath = String(entry.path ?? '')
    const size = Math.trunc(fsutil.num(entry.size, 0))
    out.push({
      path: filePath,
      size,
      size_gb: pyRound(size / 1024 ** 3, 3),
      filename: filePath.replace(/\\/g, '/').split('/').pop(),
      category: inferCategory(filePath),
      item_id: declared.get(`${String(entry.repo ?? '').toLowerCase()}\u0000${filePath.toLowerCase()}`) ?? '',
    })
  }
  out.sort((a, b) => (String(a.path) < String(b.path) ? -1 : String(a.path) > String(b.path) ? 1 : 0))
  return out.slice(0, MAX_REPO_FILES)
}

// ---------------------------------------------------------------------------
// 下载（单任务 + 队列 + HTTP Range 断点续传）
// ---------------------------------------------------------------------------

export interface DownloadState {
  item_id: string
  source: string
  repo: string
  path: string
  filename: string
  category: string
  dest: string
  dest_rel: string
  total: number
  done: number
  speed: number
  etag: string
  sha256: string
  size_bytes: number
  state: string
  error: string
  code: string
  note: string
  started: number
  updated: number
  pause: boolean
  cancel: boolean
}

let active: DownloadState | null = null
const queue: DownloadState[] = []
let workerRunning = false
let workerAbort: AbortController | null = null
const history: Array<Record<string, unknown>> = []

const PUBLIC_KEYS = ['item_id', 'source', 'repo', 'path', 'filename', 'category', 'dest_rel',
  'total', 'done', 'speed', 'state', 'error', 'code', 'note', 'started', 'updated'] as const

export function pctOf(done: number, total: number): number {
  return total && total > 0 ? pyRound(Math.min(100, (done / total) * 100), 2) : 0
}

/** 剩余秒数：速度是 0.5s 窗口里的瞬时值，算不出给 null（UI 上落「估算中」）。 */
export function etaOf(done: number, total: number, speed: number): number | null {
  if (speed && speed > 0.01 && total && total > done) {
    return pyRound((total - done) / speed, 1)
  }
  return null
}

/** 快照：内部旗标（pause / cancel / dest 绝对路径）不出网关。 */
export function publicState(st: DownloadState | null): Record<string, unknown> | null {
  if (!st) return null
  const out: Record<string, unknown> = {}
  for (const key of PUBLIC_KEYS) out[key] = st[key]
  out.pct = pctOf(Math.trunc(st.done || 0), Math.trunc(st.total || 0))
  out.eta_s = etaOf(Math.trunc(st.done || 0), Math.trunc(st.total || 0), Number(st.speed || 0))
  return out
}

/** 取件快照：面板每 ~1s 轮一发的那一份（内部旗标不出网关，见 publicState）。 */
export interface HubSnapshot {
  active: Record<string, unknown> | null
  queue: Array<Record<string, unknown>>
  history: Array<Record<string, unknown>>
}

export function snapshot(): HubSnapshot {
  return {
    active: publicState(active),
    // 队列里的条目都是真实状态（没有 null 档）：publicState 的 null 分支只给 active 用
    queue: queue.map((st) => publicState(st) as Record<string, unknown>),
    history: history.slice(-MAX_HISTORY),
  }
}

/** 测试与热重启用：停 worker、清空内存态（盘上的 `.part` 不动 —— 断点本来就是可续的）。 */
export function resetHubState(): void {
  if (workerAbort) {
    workerAbort.abort()
    workerAbort = null
  }
  active = null
  workerRunning = false
  queue.length = 0
  history.length = 0
  fileCache.clear()
}

function newState(plan: DownloadPlan, dest: string, rel: string): DownloadState {
  const now = Date.now() / 1000
  return {
    item_id: plan.item_id, source: plan.source, repo: plan.repo,
    path: plan.path, filename: plan.filename, category: plan.category,
    dest, dest_rel: rel,
    total: 0, done: 0, speed: 0, etag: '',
    sha256: String(plan.sha256 ?? ''), size_bytes: Math.trunc(plan.size_bytes ?? 0),
    state: 'queued', error: '', code: '', note: '',
    started: now, updated: now, pause: false, cancel: false,
  }
}

/** 落定一条：终态写清 + 速度清零；done 顺带作废模型库清单缓存（补齐落位 = 模型根多了权重）。 */
function finish(st: DownloadState, state: string, code = '', error = '', note = ''): void {
  st.state = state
  st.code = code
  st.error = error
  if (note) st.note = note
  st.speed = 0
  st.updated = Date.now() / 1000
  if (state === 'done') {
    // 补齐落位 = 模型根里多了一发权重：点名作废 Studio 侧的清单缓存（引擎侧的指纹自己会变）。
    // 不作废就是「补完 2.1GB 打开模型库还是那一发」—— 要等 TTL 到期才看得见。
    // 作废失败不许把下载收掉：清单最迟 TTL 到期就重扫。
    try {
      modelFamilies.invalidateListing()
    } catch (exc) {
      console.warn(`补齐落位后作废模型库清单缓存没成（下一发最迟等 TTL）：${String(exc)}`)
    }
  }
}

/** 落定的一条进历史：补齐面板要说「已补 3 项」，重进页面还在。 */
function record(st: DownloadState): void {
  if (st.state !== 'done') return
  history.push({
    item_id: st.item_id, rel: st.dest_rel,
    size: Math.trunc(Number(st.total) || 0), at: st.updated,
  })
  while (history.length > MAX_HISTORY) history.shift()
}

/** 断点元数据判定：源 / 仓库 / 路径三者全对得上才续，对不上就是别人的断点。 */
export function resumeReason(meta: Record<string, unknown>, st: DownloadState, partSize: number): string {
  if (!Object.keys(meta).length) return partSize ? 'stale_part' : 'fresh'
  if (String(meta.source ?? '') !== st.source
    || String(meta.repo ?? '') !== st.repo
    || String(meta.path ?? '') !== st.path) {
    return 'mismatch'
  }
  const total = Math.trunc(Number(meta.total ?? 0) || 0)
  if (total && partSize >= total) return 'complete'
  return 'resume'
}

/** 分块 sha256（引擎 acquire.sha256_file 同口径：大块读、流式算）。 */
async function sha256OfFile(p: string): Promise<string> {
  const hash = crypto.createHash('sha256')
  const stream = fs.createReadStream(p, { highWaterMark: 8 * 1024 * 1024 })
  for await (const chunk of stream) hash.update(chunk as Buffer)
  return hash.digest('hex')
}

/**
 * 磁盘对账（引擎 acquire 同口径）：剩余不足 = disk_full（留 margin）。
 * 读不到剩余空间（盘符未挂载等）不拦路：让写本身说话。
 */
export function checkDisk(root: string, needed: number): void {
  if (needed <= 0) return
  let probe = path.resolve(root)
  while (!fs.existsSync(probe) && path.dirname(probe) !== probe) {
    probe = path.dirname(probe)
  }
  let free: number | null = null
  try {
    const stat = fs.statfsSync(probe)
    free = Number(stat.bavail) * Number(stat.bsize)
  } catch {
    return
  }
  if (free !== null && free < needed + DISK_MARGIN_BYTES) {
    throw new HubError('disk_full',
      `磁盘剩余空间不足：需要约 ${(needed / 2 ** 30).toFixed(2)}GB（含余量），`
      + `只剩 ${(free / 2 ** 30).toFixed(2)}GB（${probe}）`, 409)
  }
}

/** 坏件保留现场：`.part` 改名 `.bad`，元数据清掉。 */
function quarantineBad(st: DownloadState, part: string, meta: string): string {
  const bad = path.join(path.dirname(st.dest), path.basename(st.dest) + BAD_SUFFIX)
  try {
    fs.renameSync(part, bad)
  } catch {
    return part // 改名失败就留着 .part（断点口径），错误态照样报
  }
  try {
    fs.unlinkSync(meta)
  } catch {
    /* 不在就不在 */
  }
  return bad
}

/**
 * 落位前校验：sha256 优先，没 hash 对账字节数。
 * 不吻合 = 隔离 + 显式 checksum_mismatch / size_mismatch，不静默删用户盘上的东西。
 * 取消标记在哈希期间按下也认（校验完即收）。
 */
async function verifyPart(st: DownloadState, part: string, meta: string): Promise<boolean> {
  const expected = String(st.sha256 ?? '')
  const sizeBytes = Math.trunc(Number(st.size_bytes ?? 0))
  st.state = 'verifying'
  st.updated = Date.now() / 1000
  if (expected) {
    const digest = await sha256OfFile(part)
    if (digest.toLowerCase() !== expected.toLowerCase()) {
      const bad = quarantineBad(st, part, meta)
      finish(st, 'error', 'checksum_mismatch',
        `sha256 校验失败：${path.basename(st.dest)}\n预期 ${expected}\n`
        + `实际 ${digest}\n坏文件保留为 ${path.basename(bad)}（供人工比对），删除后重试`)
      return false
    }
  } else if (sizeBytes) {
    const actual = fs.statSync(part).size
    if (actual !== sizeBytes) {
      const bad = quarantineBad(st, part, meta)
      finish(st, 'error', 'size_mismatch',
        `字节数对账失败：${path.basename(st.dest)}\n预期 ${sizeBytes}\n`
        + `实际 ${actual}\n坏文件保留为 ${path.basename(bad)}（供人工比对），删除后重试`)
      return false
    }
  }
  if (st.cancel) {
    clearPart(part, meta)
    finish(st, 'cancelled', '', '', '已取消（断点已清）')
    return false
  }
  st.state = 'running'
  st.updated = Date.now() / 1000
  return true
}

/** 排一条取件：先过放行与落点两关，再进队列（队列上限 MAX_QUEUE 条）。 */
export async function startDownload(
  payload: Record<string, unknown>, settings: HubSettings,
  catalog?: modelCatalog.CatalogPayload | null,
): Promise<HubSnapshot> {
  const plan = resolveRequest(payload, settings, catalog)
  const dest = targetFor(plan.category, plan.filename)
  await ensurePathAllowed(plan, settings, catalog)
  const rel = fsutil.relInside(paths.modelRoot(), dest)
  const st = newState(plan, dest, rel)
  if (fs.existsSync(dest)) {
    // 本机已有：不发网络、不落断点 —— 缺口扫描按文件名认它，重扫就归零
    st.total = st.done = fs.statSync(dest).size
    finish(st, 'done', '', '', '本机已有这一发，未联网')
    active = st
    record(st)
    return snapshot()
  }
  if (queue.length >= MAX_QUEUE) {
    throw new HubError('queue_full', `下载队列已满（${MAX_QUEUE} 条），先取消几条`, 409)
  }
  queue.push(st)
  if (!workerRunning) {
    // 没有进行中任务时当场认领：进度面板按了这一发就该看见这一条，不该空一秒
    active = st
    spawnWorker(settings)
  }
  return snapshot()
}

/**
 * 家族 → 缺件 id 表（单份共用：`studio_model_fetch` handler、hub 路由 start_batch 的
 * family 位、P2 能力面都吃这一份，不抄第二份）：缺口扫描里这一家缺的、
 * 且有精确源（非整仓浏览）的条目全入队。空家族 id = 空表。
 */
export async function resolveFamilyGapIds(
  engine: EngineProvider | null, family: string,
): Promise<string[]> {
  const id = String(family ?? '').trim().toLowerCase()
  if (!id) return []
  const listing = await modelFamilies.listingCached(engine, false)
  const manifest = engine === null
    ? null
    : await engine.manifest().catch(() => null) as { families?: Record<string, unknown> } | null
  const gaps = modelCatalog.scan(listing, undefined, manifest?.families ?? null)
  return gaps.items
    .filter((item) => item.family === id && !item.present
      && (item.sources ?? []).some((src) => String(src.path ?? '').trim()))
    .map((item) => item.id)
}

/**
 * 批量取件（向导「一键补缺」）：先整批解析 + 放行，再一起入队 —— 任一条被拒整批不动。
 * 批量级磁盘对账按各条 size_bytes 总和先行。
 */
export async function startBatch(
  payload: Record<string, unknown>, settings: HubSettings,
  catalog?: modelCatalog.CatalogPayload | null,
): Promise<HubSnapshot> {
  const itemIds: string[] = []
  for (const raw of (Array.isArray(payload.item_ids) ? payload.item_ids : [])) {
    const text = String(raw ?? '').trim()
    if (text && !itemIds.includes(text)) itemIds.push(text)
  }
  if (!itemIds.length) {
    throw new HubError('batch_empty', '批量下载要带 item_ids（缺口清单的条目 id）', 400)
  }
  const source = String(payload.source ?? '').trim()
  const plans: DownloadPlan[] = []
  for (const itemId of itemIds) {
    const plan = resolveRequest({ item_id: itemId, source }, settings, catalog)
    await ensurePathAllowed(plan, settings, catalog)
    plans.push(plan)
  }
  const knownBytes = plans.reduce((sum, p) => sum + Math.trunc(Number(p.size_bytes ?? 0)), 0)
  if (knownBytes) checkDisk(paths.modelRoot(), knownBytes)
  if (queue.length + plans.length > MAX_QUEUE) {
    throw new HubError('queue_full',
      `下载队列放不下这一批（${plans.length} 条，上限 ${MAX_QUEUE}），先取消几条`, 409)
  }
  let first: DownloadState | null = null
  for (const plan of plans) {
    const dest = targetFor(plan.category, plan.filename)
    const st = newState(plan, dest, fsutil.relInside(paths.modelRoot(), dest))
    if (fs.existsSync(dest)) {
      st.total = st.done = fs.statSync(dest).size
      finish(st, 'done', '', '', '本机已有这一发，未联网')
      record(st)
      continue
    }
    queue.push(st)
    if (first === null) first = st
  }
  if (queue.length && !workerRunning) {
    if (active === null && first !== null) active = first
    spawnWorker(settings)
  }
  return snapshot()
}

function spawnWorker(settings: HubSettings): void {
  if (workerRunning) return
  workerRunning = true
  const abort = new AbortController()
  workerAbort = abort
  void (async () => {
    try {
      await workerLoop(settings, abort)
    } finally {
      workerRunning = false
      workerAbort = null
    }
  })()
}

/** 单任务循环：队列里的一条接一条（大文件并发拉是带宽互抢）。 */
async function workerLoop(settings: HubSettings, abort: AbortController): Promise<void> {
  while (queue.length) {
    const st = queue.shift() as DownloadState
    active = st
    st.state = 'running'
    st.started = Date.now() / 1000
    st.updated = Date.now() / 1000
    await run(st, settings, abort)
    record(st)
  }
}

export function pauseActive(): boolean {
  if (active !== null && active.state === 'running') {
    active.pause = true
    return true
  }
  return false
}

/** 取消：清掉这一条的断点（与「暂停留断点」是两件事）。queue=true 连队列一起清。 */
export function cancelActive(discardQueue = false): boolean {
  let hit = false
  if (active !== null && (active.state === 'running' || active.state === 'verifying')) {
    active.cancel = true
    hit = true
  }
  if (discardQueue) {
    queue.length = 0
    hit = true
  }
  return hit
}

function resumeNote(reason: string): string {
  if (reason === 'mismatch') return '旧断点与本次文件不一致（换源或换文件），已清掉重下'
  if (reason === 'stale_part') return '旧断点缺元数据，已清掉重下'
  return ''
}

/** 一条取件跑到底；服务端换文件 / 断点越界这类可自愈的事给一次重来的机会。 */
async function run(st: DownloadState, settings: HubSettings, abort: AbortController): Promise<void> {
  const dest = st.dest
  const [part, meta] = partPaths(dest)
  try {
    fs.mkdirSync(path.dirname(dest), { recursive: true })
  } catch (exc) {
    finish(st, 'error', 'dest_dir_failed', `建目标目录失败：${String(exc)}`)
    return
  }
  if (fs.existsSync(dest)) {
    st.total = st.done = fs.statSync(dest).size
    finish(st, 'done', '', '', '本机已有这一发，未联网')
    return
  }
  for (const attempt of [1, 2]) {
    if (await attemptOnce(st, settings, dest, part, meta, attempt, abort) !== 'retry') return
  }
}

/**
 * 一发下载：Range 续传 + 逐块落 `.part`（4MB 一块同步追加写，与参照实现同口径 ——
 * 取件是一条一条跑的，写盘本来就串在流上）。暂停留断点、取消清断点、
 * 完整性两道关（字节数 + 摘要）都在这一发里。
 */
async function attemptOnce(
  st: DownloadState, settings: HubSettings, dest: string, part: string, meta: string,
  attempt: number, abort: AbortController,
): Promise<'done' | 'retry'> {
  let partSize = 0
  try {
    partSize = fs.statSync(part).size
  } catch {
    partSize = 0
  }
  let metaData = readResumeMeta(meta)
  const reason = resumeReason(metaData, st, partSize)
  if (reason === 'mismatch' || reason === 'stale_part') {
    clearPart(part, meta)
    st.note = resumeNote(reason)
    partSize = 0
    metaData = {}
  }
  if (reason === 'complete') {
    if (!await verifyPart(st, part, meta)) return 'done'
    fs.renameSync(part, dest)
    try { fs.unlinkSync(meta) } catch { /* 不在就不在 */ }
    st.total = st.done = partSize
    finish(st, 'done', '', '', '断点已完整，直接落位')
    return 'done'
  }

  const start = reason === 'resume' ? partSize : 0
  const headers: Record<string, string> = { ...sourceHeaders(st.source, settings) }
  if (start) headers.Range = `bytes=${start}-`
  const url = resolveUrl(st.source, st.repo, st.path, settings)
  st.done = start
  st.speed = 0
  let tick = Date.now() / 1000
  let tickBytes = 0
  let lastMeta = Date.now() / 1000
  const keepPartNote = '断点已保留，可续传'

  // sock_read 看门狗：多久没 chunk 算断（aiohttp 的 sock_read 同语义）
  let idleTimer: NodeJS.Timeout | null = null
  const bumpIdle = (): void => {
    if (idleTimer) clearTimeout(idleTimer)
    idleTimer = setTimeout(() => abort.abort(), Math.trunc(settings.sock_read) * 1000)
  }
  // 总时长闸门（timeout_total 同语义）
  const totalTimer = setTimeout(() => abort.abort(), Math.trunc(settings.timeout_total) * 1000)

  let fd: number | null = null
  try {
    const res = await hubFetch(url, {
      headers,
      signal: abort.signal,
      dispatcher: dispatcher(),
    })
    if (res.status === 401) {
      throw new HubError('need_token', '该源需要有效 Token（受限仓库）', 401)
    }
    if (res.status === 403) {
      throw new HubError('source_forbidden', '该源拒绝访问（需登录 / 协议限制）', 403)
    }
    if (res.status === 404) {
      throw new HubError('not_found', `文件在该源不存在${unreachableHint(st.source)}`, 404)
    }
    if (res.status === 416) {
      if (attempt === 1) {
        clearPart(part, meta)
        st.note = '断点位置超出文件大小，已清掉重下'
        return 'retry'
      }
      throw new HubError('range_beyond_file', '断点位置超出文件大小（清掉断点重来仍越界）', 416)
    }
    if ([429, 500, 502, 503, 504].includes(res.status)) {
      throw new HubError('source_busy', `源繁忙（HTTP ${res.status}）：稍后点续传`, res.status)
    }
    if (res.status !== 200 && res.status !== 206) {
      throw new HubError('source_http', `源返回 HTTP ${res.status}`, 502)
    }
    const resumed = res.status === 206
    const contentRange = res.headers.get('content-range') ?? ''
    let total = contentRange.includes('/') ? Math.trunc(Number(contentRange.split('/').pop())) || 0 : 0
    if (!total) {
      total = Math.trunc(Number(res.headers.get('content-length') ?? 0)) + (resumed ? start : 0)
    }
    const etag = (res.headers.get('etag') ?? '').trim().replace(/^"|"$/g, '')
    const oldEtag = String(metaData.etag ?? '')
    if (resumed && oldEtag && etag && oldEtag !== etag) {
      clearPart(part, meta)
      st.note = '服务端文件变了（ETag 变了），已清断点重下'
      if (attempt === 1) return 'retry'
    }
    st.total = total
    st.etag = etag
    if (!resumed) st.done = 0
    // 磁盘对账（引擎 acquire 同口径：写前按缺口对账，留 margin）
    if (total && st.done < total) {
      checkDisk(path.dirname(dest), total - st.done)
    }
    writeResumeMeta(meta, st)

    bumpIdle()
    fd = fs.openSync(part, resumed ? 'a' : 'w')
    const reader = res.body?.getReader()
    if (reader) {
      for (;;) {
        if (st.pause) {
          writeResumeMeta(meta, st)
          finish(st, 'paused', '', '', '已暂停（断点保留，可续传）')
          break
        }
        if (st.cancel) break
        const { done: streamDone, value } = await reader.read()
        bumpIdle()
        if (streamDone) break
        const chunk = Buffer.from(value as Uint8Array)
        fs.writeSync(fd, chunk)
        st.done += chunk.length
        st.updated = Date.now() / 1000
        tickBytes += chunk.length
        const elapsed = st.updated - tick
        if (elapsed >= 0.5) {
          st.speed = tickBytes / elapsed
          tick = st.updated
          tickBytes = 0
        }
        if (st.updated - lastMeta >= 2.0) {
          writeResumeMeta(meta, st)
          lastMeta = st.updated
        }
      }
    }
    if (fd !== null) {
      fs.closeSync(fd)
      fd = null
    }
    if (st.state !== 'running') return 'done' // 暂停在流里落定：断点与元数据都留在盘上
    if (st.cancel) {
      // 句柄关掉才删得掉：Windows 上开着句柄 unlink 必失败
      clearPart(part, meta)
      finish(st, 'cancelled', '', '', '已取消（断点已清）')
      return 'done'
    }
    if (total && st.done !== total) {
      throw new HubError('incomplete', `下载不完整（${st.done}/${total}）`, 502)
    }
    if (!await verifyPart(st, part, meta)) return 'done'
    fs.renameSync(part, dest)
    try { fs.unlinkSync(meta) } catch { /* 不在就不在 */ }
    st.total = total || st.done
    finish(st, 'done')
    return 'done'
  } catch (exc) {
    if (fd !== null) {
      try { fs.closeSync(fd) } catch { /* 已关 */ }
      fd = null
    }
    if (exc instanceof HubError) {
      finish(st, 'error', exc.code, exc.message, fs.existsSync(part) ? keepPartNote : '')
      return 'done'
    }
    finish(st, 'error', 'source_interrupt',
      `下载中断：${describeFetchError(exc)}${unreachableHint(st.source)}`,
      fs.existsSync(part) ? keepPartNote : '')
    return 'done'
  } finally {
    if (idleTimer) clearTimeout(idleTimer)
    clearTimeout(totalTimer)
  }
}