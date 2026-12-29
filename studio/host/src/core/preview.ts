/**
 * 视频预览：首帧封面 + 480p 静音小片（M9j）：Python 参照实现 `preview.py` 的逐条移植。
 *
 * 口径：
 * 1. **只用 ffmpeg 单进程，不碰 ffprobe。** 时长与像素不是生成预览的必需输入 ——
 *    卡片比例由前端 `loadedmetadata` 写真值。
 * 2. **ffmpeg 是软依赖。** 探测不到就显式失败（PreviewError），卡片落回静封面 /
 *    浏览器自己截首帧，不报错、不破图。探测与 `caps.features.ffmpeg` 同源
 *    （PATH → 仓库 .venv 里 imageio-ffmpeg 自带二进制），进程内缓存一次。
 * 3. 缓存落 gallery 根的 `.previews/` 与 `.covers/`（与缩略图 `.thumbs/` 同一政策）：
 *    键含 `root_id/rel/mtime/size`，文件换了内容自然是新键 —— 不需要清缓存路由。
 *
 * 与参照实现的差异（记账）：缓存键里的 mtime 用 `mtimeMs`（float，纳秒精度在值里）
 * 而不是 Python 的 `st_mtime_ns` 整数 —— 键只在单栈缓存目录内自洽，不跨栈互认。
 */
import crypto from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'
import { execFile } from 'node:child_process'
import { promisify } from 'node:util'
import * as paths from './paths.ts'
import { ffmpegExe } from './caps.ts'

// ffmpeg 探测与它的「探测一次缓存一辈子」都在 caps.ts（与 caps.features.ffmpeg 同一份探测，
// 参照实现 lru_cache(maxsize=1) 同口径）；这里原样转出，吃 preview 这头的调用方不改 import。
export { ffmpegExe }

const execFileAsync = promisify(execFile)

export const PREVIEW_DIRNAME = '.previews'
export const COVER_DIRNAME = '.covers'
export const TAILFRAME_DIRNAME = '.tailframes'

// 源端口径：卡片吃 480p、10s、静音、循环。再大就是拿首屏带宽换看不出来的清晰度。
export const PREVIEW_WIDTH = 480
export const PREVIEW_SECONDS = 10
export const PREVIEW_CRF = 30
export const COVER_WIDTH = 512
export const COVER_QUALITY = '4'
export const GEN_TIMEOUT = 90

/** 预览生成失败：`code` 是给前端的稳定口径，`message` 是给人看的那一句。 */
export class PreviewError extends Error {
  readonly code: string
  constructor(code: string, message: string) {
    super(message)
    this.code = code
    this.name = 'PreviewError'
  }
}

export function ffmpegAvailable(): boolean {
  return ffmpegExe() !== ''
}

/** ffmpeg 软依赖闸：探测不到显式失败（preview_unavailable）。放在 stat 之前 ——
 *  没有编码器是主导原因：没 ffmpeg 时「文件不存在」不该抢先抛裸 ENOENT（失败原因口径在前）。 */
function requireFfmpeg(): void {
  if (!ffmpegExe()) {
    throw new PreviewError('preview_unavailable', '本机没有 ffmpeg：预览与首帧封面做不了')
  }
}

/** 预览缓存根：藏在 gallery 根的 `.previews/`，浏览树与清单都不认它。 */
export function previewDir(): string {
  const directory = path.join(paths.galleryDir(), PREVIEW_DIRNAME)
  fs.mkdirSync(directory, { recursive: true })
  return directory
}

/** 首帧封面缓存根：同上，落 `.covers/`。 */
export function coverDir(): string {
  const directory = path.join(paths.galleryDir(), COVER_DIRNAME)
  fs.mkdirSync(directory, { recursive: true })
  return directory
}

/** 尾帧缓存根：同上，落 `.tailframes/`（故事板尾帧链锚点用，机器输入不浏览）。 */
export function tailFrameDir(): string {
  const directory = path.join(paths.galleryDir(), TAILFRAME_DIRNAME)
  fs.mkdirSync(directory, { recursive: true })
  return directory
}

/** 缓存键含根、相对名、mtime 与体积：与 media 的缩略图键同一口径。 */
export function cacheKey(rootId: string, rel: string, st: fs.Stats, suffix: string): string {
  const raw = `${rootId}/${rel}/${st.mtimeMs}/${st.size}`
  return crypto.createHash('sha1').update(raw, 'utf8').digest('hex').slice(0, 24) + suffix
}

/**
 * 跑一发 ffmpeg 落缓存：先写 `.tmp` 再换名（原子落盘）。
 * 编码失败必须把 `.tmp` 收干净 —— 半截文件被当缓存读走，卡片就是一辈子坏的那一张。
 */
async function run(extra: string[], out: string, label: string): Promise<string> {
  const exe = ffmpegExe()
  if (!exe) {
    throw new PreviewError('preview_unavailable', '本机没有 ffmpeg：预览与首帧封面做不了')
  }
  // 临时名保留真后缀（`<键>.tmp.jpg`）：ffmpeg 按输出文件的扩展名猜封装格式，
  // 落在 `<键>.jpg.tmp` 上它认不出格式，直接 "Error opening output files: Invalid argument"。
  const ext = path.extname(out)
  const tmp = path.join(path.dirname(out), `${path.basename(out, ext)}.tmp${ext}`)
  fs.mkdirSync(path.dirname(out), { recursive: true })
  const args = ['-hide_banner', '-loglevel', 'error', '-y', ...extra, tmp]
  let stderr = ''
  let failed = true
  let timedOut = false
  try {
    const done = await execFileAsync(exe, args, {
      timeout: GEN_TIMEOUT * 1000,
      windowsHide: true,
      maxBuffer: 16 * 1024 * 1024,
    })
    stderr = String(done.stderr || '')
    failed = false
  } catch (exc) {
    const err = exc as { killed?: unknown; stderr?: unknown; message?: string }
    stderr = String(err.stderr || '')
    timedOut = Boolean(err.killed)
    try {
      fs.unlinkSync(tmp)
    } catch {
      /* tmp 本来就不在 */
    }
    if (timedOut) {
      throw new PreviewError('preview_timeout', `${label}生成超时（${GEN_TIMEOUT}s）`)
    }
    throw new PreviewError('preview_failed', `${label}生成失败：${String(err.message || exc)}`)
  }
  if (failed || !fs.existsSync(tmp) || fs.statSync(tmp).size === 0) {
    try {
      fs.unlinkSync(tmp)
    } catch {
      /* 收不收都不影响显式报错 */
    }
    const tail = stderr.split(/\r?\n/).map((line) => line.trim()).filter(Boolean)
    throw new PreviewError('preview_failed',
      `${label}生成失败：${tail.length ? tail[tail.length - 1] as string : 'ffmpeg 未产出文件'}`)
  }
  fs.renameSync(tmp, out)
  return out
}

/**
 * 一条视频 → 480p / 10s 静音小片（命中缓存直接给）。
 *
 * `-an` 是硬要求：卡片自动播只在静音下被浏览器放行，带音轨的整段会被拒。
 * `+faststart` 把 moov 挪到文件头 —— 卡片边下边播，不等整片落完。
 */
export async function makePreview(rootId: string, target: string, rel: string): Promise<string> {
  requireFfmpeg()
  const st = fs.statSync(target)
  const cache = path.join(previewDir(), cacheKey(rootId, rel, st, '.mp4'))
  if (isFile(cache)) return cache
  return run([
    '-i', target, '-an',
    '-vf', `scale='min(${PREVIEW_WIDTH},iw)':-2:flags=bicubic`,
    '-t', String(PREVIEW_SECONDS),
    '-c:v', 'libx264', '-preset', 'veryfast', '-crf', String(PREVIEW_CRF),
    '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
  ], cache, '预览')
}

/** 一条视频 → 首帧 JPEG（命中缓存直接给）：卡片 poster 与灯箱静图位吃这一张。 */
export async function makeCover(rootId: string, target: string, rel: string): Promise<string> {
  requireFfmpeg()
  const st = fs.statSync(target)
  const cache = path.join(coverDir(), cacheKey(rootId, rel, st, '.jpg'))
  if (isFile(cache)) return cache
  return run([
    '-i', target, '-frames:v', '1',
    '-vf', `scale='min(${COVER_WIDTH},iw)':-2`,
    '-q:v', COVER_QUALITY,
  ], cache, '首帧封面')
}

/** 一条视频 → 尾帧 PNG（命中缓存直接给）：故事板尾帧链锚点 —— 上一行的续接记录
 *  缺失 / 被逐出时，尾帧当下一行的 first_frame（引擎只吃磁盘路径，路由交回磁盘路径）。
 *  `-sseof` 反向 seek 到片尾（不从头解）；`-update 1` 单帧写出（不编号不续名）；
 *  PNG 无损 —— 这张图是引擎的锚点输入，不是摆着看的缩略图。 */
export async function makeTailFrame(rootId: string, target: string, rel: string): Promise<string> {
  requireFfmpeg()
  const st = fs.statSync(target)
  const cache = path.join(tailFrameDir(), cacheKey(rootId, rel, st, '.png'))
  if (isFile(cache)) return cache
  return run(['-sseof', '-0.5', '-i', target, '-frames:v', '1', '-update', '1'], cache, '尾帧')
}

function isFile(p: string): boolean {
  try {
    return fs.statSync(p).isFile()
  } catch {
    return false
  }
}

// 首屏十几张卡同时进视口就会同时点同一发编码：同一把键只让一发在飞。
const inflight = new Map<string, Promise<string>>()
const INFLIGHT_MAX = 512

/**
 * 异步口：编码是子进程活；同一发编码只让一个请求在飞，其余等同一份缓存。
 * 长跑的进程不涨无顶：在飞表到上限整表收掉 —— 最坏是同一发编码排队两次，
 * 不会出坏产物（缓存键在盘上认账）。
 */
export async function generate(kind: string, rootId: string, target: string, rel: string): Promise<string> {
  requireFfmpeg()
  const st = fs.statSync(target)
  const key = cacheKey(rootId, rel, st, kind === 'preview' ? '.mp4' : '.jpg')
  const running = inflight.get(key)
  if (running) return running
  if (inflight.size >= INFLIGHT_MAX) inflight.clear()
  const work = (kind === 'cover' ? makeCover(rootId, target, rel) : makePreview(rootId, target, rel))
  const tracked = work.finally(() => {
    if (inflight.get(key) === tracked) inflight.delete(key)
  })
  inflight.set(key, tracked)
  return tracked
}