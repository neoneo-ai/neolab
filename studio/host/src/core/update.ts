/**
 * update.ts — 版本更新机制（host 驱动；2026-12-31 UI 轮（六），参照桌面版「查新 → 下载 → 装 → 重启」）。
 *
 * 为什么 host 驱动而不是 tauri-plugin-updater：仓库当前是私有的，updater 插件用裸 HTTP
 * 拉 latest.json 与 asset（无 token）—— 私有仓 404。host 侧可带凭据（`NEO_GITHUB_TOKEN`，
 * 凭据类走环境变量、不进参数面，与 AGENTS 口径一致），公开仓无 token 也照查；检查失败
 * 一律显式码上屏（update_repo_unreachable / update_check_failed），不静默吞。
 *
 * 安装（避免 Job Object 连坐）：host 是 sidecar、挂进 KILL_ON_JOB_CLOSE 的作业 —— 应用退出
 * 时 host 与引擎全收。host 拉起的安装壳会随 job 被杀，等不到应用退出。所以安装壳由**壳**
 * （NeoStudio.exe，不在 job 里）拉起（lib.rs 的 spawn_update_wrapper）：等本应用进程退出 →
 * 静装（/S）→ 重启新 exe。host 只负责检查与下载（进度内存态，GET 轮询）。
 */
import fs from 'node:fs'
import path from 'node:path'
import os from 'node:os'
import { logLine } from './diag_log.ts'
import { APP_VERSION } from './version.ts'

const REPO = 'neoneo-ai/neolab'
const RELEASES_API = `https://api.github.com/repos/${REPO}/releases/latest`
/** 检查结果缓存时长：更新检查不必每发都打 GitHub（1 小时够新）。force 可破。 */
const CACHE_TTL_MS = 3600_000

export interface UpdateInfo {
  current: string
  latest: string
  has_update: boolean
  /** Release 页（浏览器直连形态下用户自己去下安装包）。 */
  url: string
  /** 安装包下载直链（host 下载用；Release 上没有 .exe 时为空）。 */
  asset_url: string
  asset_name: string
  published_at: string
  notes: string
}

export interface UpdateError {
  code: string
  message: string
  remedy?: string
}

export interface DownloadProgress {
  phase: 'idle' | 'downloading' | 'done' | 'failed'
  received: number
  total: number
  path: string
  error: string
}

let cache: { at: number; info: UpdateInfo | null; err: UpdateError | null } | null = null
let download: DownloadProgress = { phase: 'idle', received: 0, total: 0, path: '', error: '' }

/** 判据缝：清检查缓存与下载态（测试之间互不串账；生产不走这一发）。 */
export function resetUpdateState(): void {
  cache = null
  download = { phase: 'idle', received: 0, total: 0, path: '', error: '' }
}

/** semver 比较（数值逐位；缺位 / 非数按 0）。a > b → 1，a < b → -1，相等 → 0。 */
export function compareSemver(a: string, b: string): number {
  const pa = String(a).replace(/^v/, '').split('.')
  const pb = String(b).replace(/^v/, '').split('.')
  for (let i = 0; i < 3; i++) {
    const na = Number.parseInt(pa[i] ?? '', 10)
    const nb = Number.parseInt(pb[i] ?? '', 10)
    const va = Number.isFinite(na) ? na : 0
    const vb = Number.isFinite(nb) ? nb : 0
    if (va > vb) return 1
    if (va < vb) return -1
  }
  return 0
}

function authHeaders(): Record<string, string> {
  const headers: Record<string, string> = {
    Accept: 'application/vnd.github+json',
    'User-Agent': 'neolab-studio',
  }
  // 凭据类走环境变量（AGENTS 口径）：私有仓带 token 才查得动；公开仓无 token 照查。
  const token = (process.env.NEO_GITHUB_TOKEN ?? '').trim()
  if (token) headers.Authorization = `Bearer ${token}`
  return headers
}

/** 查最新 release 并与本应用版本对比。缓存 1 小时（force 破）。失败显式码。 */
export async function checkUpdate(force = false): Promise<UpdateInfo> {
  if (!force && cache !== null && Date.now() - cache.at < CACHE_TTL_MS) {
    if (cache.info) return cache.info
    throw cache.err as UpdateError
  }
  let res: Response
  try {
    res = await fetch(RELEASES_API, { headers: authHeaders(), signal: AbortSignal.timeout(15_000) })
  } catch (exc) {
    const err: UpdateError = {
      code: 'update_check_failed',
      message: exc instanceof Error ? exc.message : String(exc),
      remedy: '网络不通或 GitHub 不可达；稍后重试，或手动打开 Release 页对照版本',
    }
    cache = { at: Date.now(), info: null, err }
    throw err
  }
  if (!res.ok) {
    const err: UpdateError = res.status === 404
      ? {
          code: 'update_repo_unreachable',
          message: `GitHub 上读不到 ${REPO} 的最新 release（404）`,
          remedy: '仓库可能是私有的（设 NEO_GITHUB_TOKEN 再查），或网络不通；也可手动打开 Release 页对照版本',
        }
      : {
          code: 'update_check_failed',
          message: `GitHub release 查询失败（HTTP ${res.status}）`,
          remedy: '网络或限流；稍后重试，或手动打开 Release 页',
        }
    cache = { at: Date.now(), info: null, err }
    throw err
  }
  let rel: {
    tag_name?: string
    html_url?: string
    published_at?: string
    body?: string
    assets?: Array<{ name?: string; browser_download_url?: string }>
  }
  try {
    rel = await res.json() as typeof rel
  } catch (exc) {
    const err: UpdateError = {
      code: 'update_check_failed',
      message: `release 响应解析失败：${exc instanceof Error ? exc.message : String(exc)}`,
      remedy: '稍后重试，或手动打开 Release 页',
    }
    cache = { at: Date.now(), info: null, err }
    throw err
  }
  const latest = String(rel.tag_name ?? '').replace(/^v/, '')
  const assets = Array.isArray(rel.assets) ? rel.assets : []
  // 安装包资产：认 setup*.exe（命名档），退而求其次任一 .exe（Release 上只有这一种可执行档）。
  const exe = assets.find((a) => /setup.*\.exe$/i.test(String(a.name ?? '')))
    ?? assets.find((a) => /\.exe$/i.test(String(a.name ?? '')))
  const info: UpdateInfo = {
    current: APP_VERSION,
    latest,
    has_update: latest !== '' && compareSemver(latest, APP_VERSION) > 0,
    url: String(rel.html_url ?? `https://github.com/${REPO}/releases`),
    asset_url: String(exe?.browser_download_url ?? ''),
    asset_name: String(exe?.name ?? ''),
    published_at: String(rel.published_at ?? ''),
    notes: String(rel.body ?? ''),
  }
  cache = { at: Date.now(), info, err: null }
  logLine('info', 'update', `update check: current=${info.current} latest=${info.latest} has_update=${info.has_update}`)
  return info
}

export function downloadProgress(): DownloadProgress {
  return { ...download }
}

/** 安装包下载落点：`<TEMP>/neolab-update/`（临时档，不占数据根；装完即弃）。 */
export function updateTempDir(): string {
  return path.join(os.tmpdir(), 'neolab-update')
}

/**
 * 下载安装包到临时目录（流式，进度内存态供 GET 轮询）。幂等：装中再发回当前态；
 * 装好（done）再发直接回 done（不重下）。失败落 failed + 显式码，可重试。
 */
export async function downloadInstaller(info: UpdateInfo): Promise<DownloadProgress> {
  if (download.phase === 'downloading') return { ...download }
  if (download.phase === 'done' && download.path && fs.existsSync(download.path)) return { ...download }
  if (!info.asset_url) {
    download = { phase: 'failed', received: 0, total: 0, path: '', error: 'update_asset_missing' }
    return { ...download }
  }
  const dir = updateTempDir()
  fs.mkdirSync(dir, { recursive: true })
  const target = path.join(dir, info.asset_name || `neolab-${info.latest}-setup.exe`)
  // 重下先清旧件：半截的旧 exe 不留给安装器吃。
  if (fs.existsSync(target)) fs.rmSync(target)
  download = { phase: 'downloading', received: 0, total: 0, path: target, error: '' }
  logLine('info', 'update', `update download start: ${info.asset_url} -> ${target}`)
  try {
    const res = await fetch(info.asset_url, {
      headers: authHeaders(),
      signal: AbortSignal.timeout(300_000),
      redirect: 'follow',
    })
    if (!res.ok || !res.body) {
      throw Object.assign(new Error(`HTTP ${res.status}`), { code: 'update_download_failed' })
    }
    const total = Number(res.headers.get('content-length') ?? 0) || 0
    download = { ...download, total }
    const out = fs.createWriteStream(target)
    let received = 0
    try {
      // undici 的 body 运行时是 Node Readable、类型却声明 web ReadableStream —— 与 llm.ts 同口径：
      // 转 AsyncIterable 迭代，背压走 drain（写满等排空，不囤内存）。
      for await (const chunk of res.body as unknown as AsyncIterable<Uint8Array>) {
        received += chunk.length
        download = { ...download, received }
        if (!out.write(chunk)) await new Promise<void>((resolve) => out.once('drain', resolve))
      }
      out.end()
      await new Promise<void>((resolve, reject) => {
        out.on('error', reject)
        out.on('finish', () => resolve())
      })
    } catch (exc) {
      out.destroy()
      throw exc
    }
    if (!fs.existsSync(target) || fs.statSync(target).size === 0) {
      throw Object.assign(new Error('downloaded file empty'), { code: 'update_download_failed' })
    }
    download = { phase: 'done', received, total: total || received, path: target, error: '' }
    logLine('info', 'update', `update download done: ${target} (${received} bytes)`)
    return { ...download }
  } catch (exc) {
    const code = (exc as { code?: unknown }).code
    download = {
      phase: 'failed',
      received: download.received,
      total: download.total,
      path: target,
      error: typeof code === 'string' ? code : (exc instanceof Error ? exc.message : String(exc)),
    }
    logLine('error', 'update', `update download failed: ${download.error}`)
    return { ...download }
  }
}