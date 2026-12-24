/**
 * llm-tasks.ts — LLM 任务层：系统位模板 + 任务输出解析 + 反推素材面。
 *
 * 从 llm.ts（配置 / 传输 / 模型列表 / 请求体那一层）拆出来：每加一条任务，系统位与它
 * 回文的解析住这里；反推的素材面（旁车缓存 / 抽帧 / 入参装配）也住这里 —— 反推是
 * 唯一有重 IO 面的任务。依赖方向单向：本文件 → llm.ts；llm.ts 不回看、不重导出。
 *
 * 装配线：systemFor(task, skill, extra) 摊系统位（出厂模板 + 技能正文 + 调用方临时位）；
 * buildMessages（llm.ts）拼 messages；chat / streamChat 交回文本后由任务自己的解析校验
 * （目前只有故事板镜头表这一档）。
 * （`imageDataUrl` / `IMAGE_LONG_EDGE` 是 agent 循环 deps 也在用的公共件，留 llm.ts，本文件去借。）
 */
import fs from 'node:fs'
import path from 'node:path'
import { execFile } from 'node:child_process'
import { promisify } from 'node:util'
import * as cloud from './cloud.ts'
import * as files from './files.ts'
import * as fsutil from './fsutil.ts'
import { jpegThumbBuffer } from './imaging.ts'
import * as media from './media.ts'
import * as preview from './preview.ts'
import * as skills from './skills.ts'
import { pyRound } from './sysinfo.ts'
import {
  IMAGE_LONG_EDGE, LlmError, PROMPT_CHARS_MAX, imageDataUrl, type LlmConfig,
} from './llm.ts'

const execFileAsync = promisify(execFile)

// ---------- 提示词模板：出厂几条，技能正文叠在系统位上 ----------

export const ENHANCE_SYSTEM = `你是 AI 绘画提示词工程师。把用户的想法写成一段能直接出图的提示词。
要求：
1. 只输出提示词正文，不要标题、编号、解释、前后缀。
2. 中文为主，关键风格词可以带英文。
3. 按「主体 → 外貌与服装 → 场景与背景 → 光线与氛围 → 构图与镜头 → 风格与画质」组织成一段。
4. 不写「一幅」「描绘」这类指令词，不写负面词。
5. 长度 60-220 字。`

export const REVERSE_SYSTEM = `你是提示词反推专家。看图说出能复现这张图的提示词。
要求：
1. 只输出提示词正文，一段，不分点、不加标题。
2. 依次覆盖：主体与动作 → 外貌与服装 → 场景 → 光线 → 构图与视角 → 风格与媒介 → 画质词。
3. 只写看得见的，不猜画外信息。
4. 长度 60-220 字，中文为主。`

export const VIDEO_REVERSE_SYSTEM = `你是视频提示词反推专家。按顺序看完这几帧，写一段能复现这段视频的提示词。
要求：只输出正文，一段，依次覆盖主体与动作、镜头运动、场景与光线、节奏与氛围；
只写看得见的，长度 60-220 字。`

export const STORYBOARD_SYSTEM = `你是分镜脚本作者。把用户的想法写成一段一段的镜头脚本。
要求：
1. 每段 2-4 句，写清「画面里发生什么」与「镜头怎么走」。
2. 每两段之间空一行；段首不写编号、不写标题；结尾不写总结。
3. 只写镜头内容，不写拍摄说明。`

/** 镜头表档（storyboard_shots）：结构化输出（JSON 数组），与散文档并存——一任务一输出契约。
 *  UI 腿（画布故事板节点）走散文档那档的 SSE 逐 token 上屏、收口自己解析；这一档是非流式进料
 *  （路由 POST /studio/llm/storyboard + 工具 studio_storyboard_shots 同构吃它）。 */
export const STORYBOARD_SHOTS_SYSTEM = `你是分镜脚本作者。把用户的想法拆成镜头表。
要求：
1. 只输出 JSON 数组（不带 markdown 围栏、不带解释文字、不带标题）。
2. 每项四个键：plot（画面里发生什么，2-4 句，含镜头怎么走）、size（景别：特写 / 近景 / 中景 / 全景 / 远景）、camera（运镜短语：推 / 拉 / 摇 / 移 / 跟 / 升降 / 固定等）、duration_sec（整数秒）。
3. 4-16 个镜头；duration_sec 为 3-15 的整数（用户另有说明从其说明）。
4. plot 只写画面里发生什么与镜头怎么走，不写拍摄说明、不写标题。
5. 相邻镜头的同主体换景别或换运镜，避免重复。`

/** 景别词表（LibTV 分镜单元格口径）：认不出落空串（卡面不摆 chip）。 */
export const SHOT_SIZES = ['特写', '近景', '中景', '全景', '远景'] as const

/** 行数上限：与画布故事板节点同族（LibTV 分镜组 ≤25，这边给宽一点）。 */
export const SHOTS_MAX = 32

/** 剥模型常包的围栏：```json … ``` 或裸 ``` … ```。 */
function stripCodeFences(text: string): string {
  const fenced = /^```[a-zA-Z]*\s*\n?([\s\S]*?)\n?\s*```$/.exec(text)
  return fenced ? fenced[1].trim() : text
}

/**
 * 模型回文 → shots[]（storyboard_shots 档）：坏形状显式 llm_storyboard_invalid，不静默回落散文。
 * 整份解析 → 失败取首 '[' 末 ']' 再试一次（ tolerate 模型前面带一句人话）；
 * 非对象 / 缺 plot 的行跳过；一条不剩显式拒；size 认不出落空串；
 * duration 钳 1-3600（与 recipes.setSegmentDuration 同边界）；超 SHOTS_MAX 行截断。
 * web 侧 lib/storyboard.ts 是同口径第二份（parity 判据：同一份 fixture 两份出同一 items）。
 */
export function parseStoryboardShots(raw: string): Array<Record<string, unknown>> {
  const text = stripCodeFences(String(raw ?? '').trim())
  const bad = (): LlmError => new LlmError('llm_storyboard_invalid',
    `镜头表不是合法 JSON：${text.slice(0, 120) || '(空)'}`)
  let data: unknown
  try {
    data = JSON.parse(text)
  } catch {
    const start = text.indexOf('[')
    const end = text.lastIndexOf(']')
    if (start < 0 || end <= start) throw bad()
    try {
      data = JSON.parse(text.slice(start, end + 1))
    } catch {
      throw bad()
    }
  }
  if (!Array.isArray(data)) {
    throw new LlmError('llm_storyboard_invalid', `镜头表不是数组：${text.slice(0, 120) || '(空)'}`)
  }
  const shots: Array<Record<string, unknown>> = []
  for (const item of data.slice(0, SHOTS_MAX)) {
    if (item === null || typeof item !== 'object' || Array.isArray(item)) continue
    const row = item as Record<string, unknown>
    const plot = String(row.plot ?? '').trim()
    if (!plot) continue
    const size = String(row.size ?? '').trim()
    shots.push({
      plot,
      size: (SHOT_SIZES as readonly string[]).includes(size) ? size : '',
      camera: String(row.camera ?? '').trim(),
      duration_sec: Math.trunc(fsutil.clamp(fsutil.num(row.duration_sec, 5), 1, 3600)),
    })
  }
  if (!shots.length) {
    throw new LlmError('llm_storyboard_invalid', '镜头表里没有一条能用的镜头（数组为空或逐行都缺 plot）')
  }
  return shots
}

export const TASK_SYSTEMS: Record<string, string> = {
  enhance: ENHANCE_SYSTEM,
  reverse: REVERSE_SYSTEM,
  reverse_video: VIDEO_REVERSE_SYSTEM,
  storyboard: STORYBOARD_SYSTEM,
  storyboard_shots: STORYBOARD_SHOTS_SYSTEM,
  chat: '',
}

/** 系统位：任务模板 + 技能正文 + 调用方临时给的那一段。 */
export function systemFor(task: string, skill = '', extra = ''): string {
  const parts = [
    TASK_SYSTEMS[task] ?? '',
    skill ? skills.systemPrompt(skill) : '',
    String(extra ?? ''),
  ]
  return parts.map((p) => String(p ?? '').trim()).filter((p) => p).join('\n\n')
}

// ---------- 反推语言位：骨架只管「反推要输出什么」，这一条管「用哪种语言输出」 ----------

export const REVERSE_LANGS = ['zh', 'en'] as const

export const REVERSE_LANG_NOTES: Record<string, Record<string, string>> = {
  reverse: {
    zh: '输出用中文写这条提示词，附带中文质量词（杰作、最佳画质、高分辨率、细节丰富、8k）。',
    en: 'Write the prompt in English, with English quality tags (masterpiece, best quality, '
      + 'high resolution, highly detailed, 8k).',
  },
  reverse_video: {
    zh: '输出用中文写这条提示词，附带中文视频质量词（电影感、运镜流畅、细节丰富、高画质、稳定画面）。',
    en: 'Write the prompt in English, with English video quality tags (cinematic, smooth '
      + 'camera movement, highly detailed, high quality, stable footage).',
  },
}

/** 反推语言档：认 zh / en，认不出落中文。 */
export function normalizeReverseLang(raw: unknown): string {
  const text = String(raw ?? '').trim().toLowerCase()
  return (REVERSE_LANGS as readonly string[]).includes(text) ? text : REVERSE_LANGS[0]
}

/** 系统位 = 任务骨架 + 技能正文 + 语言指令。 */
export function reverseSystem(task: string, language: string, extra = ''): string {
  const base = systemFor(task, '', extra)
  const note = (REVERSE_LANG_NOTES[task] ?? REVERSE_LANG_NOTES.reverse)[normalizeReverseLang(language)] as string
  return `${base}\n${note}`.trim()
}

// ---------- 反推素材面：旁车缓存 ----------

export const REVERSE_SIDECAR_SUFFIX = '.rp-lang'
export const REVERSE_MAX_FRAMES = 12

/** 旁车两条路径：图片 `.txt` / 视频 `.rp.txt`，加语言标记 `.rp-lang`。 */
export function reverseSidecars(target: string): [string, string] {
  const suffix = media.kindOf(path.extname(target).toLowerCase()) === 'video' ? '.rp.txt' : '.txt'
  return [media.withSuffix(target, suffix), media.withSuffix(target, REVERSE_SIDECAR_SUFFIX)]
}

/** 标记 = 语言（+ 视频那一发的帧数）：帧数换了就是换了一次采样，旧结果不再对得上。 */
export function reverseLangMarker(language: string, signature?: number | null): string {
  return signature === null || signature === undefined ? language : `${language}|${Math.trunc(signature)}`
}

/** 旁车在、标记对得上就交回缓存文本；对不上交回空串（要重跑）。 */
export function reverseCacheHit(target: string, language: string, signature?: number | null): string {
  const [txtPath, langPath] = reverseSidecars(target)
  if (!isFile(txtPath)) return ''
  const cached = readTextLenient(txtPath).trim()
  if (!cached) return ''
  if (!isFile(langPath)) return ''
  const marker = readTextLenient(langPath).trim()
  return marker === reverseLangMarker(language, signature) ? cached : ''
}

/** 旁车与标记一起落，交回旁车文件名（页面上写「已写进 xxx.txt」）。 */
export function reverseSave(target: string, text: string, language: string, signature?: number | null): string {
  const [txtPath, langPath] = reverseSidecars(target)
  fs.writeFileSync(txtPath, text, 'utf8')
  fs.writeFileSync(langPath, reverseLangMarker(language, signature), 'utf8')
  return path.basename(txtPath)
}

// ---------- 反推素材面：帧 ----------

export const VIDEO_FRAMES_DEFAULT = 8
export const VIDEO_FRAMES_MAX = 12
export const VIDEO_FRAME_INTERVAL = 6 // 每 6 秒取一帧（不探时长：只用 ffmpeg，不碰 ffprobe）
export const VIDEO_FRAME_EDGE = 512

/** 秒 → mm:ss.mmm：与前端抽帧轨道同一套标签。 */
export function reverseFrameStamp(sec: unknown): string {
  const ms = Math.trunc(pyRound(fsutil.num(sec, 0) * 1000, 0)) // Python int(round(float(sec) * 1000))
  return `${String(Math.floor(ms / 60000)).padStart(2, '0')}:${String(Math.floor(ms / 1000) % 60).padStart(2, '0')}.${String(ms % 1000).padStart(3, '0')}`
}

/**
 * 前端抽好的帧 `[{t, data}]` → [(秒, JPEG 字节)]。data 收裸 base64，也收 data URI 前缀。
 * 帧一律重压到长边 768 的 JPEG；解不动的帧跳过（一条坏 data URI 不该把整发反推打死）。
 */
export async function decodeReverseFrames(raw: unknown): Promise<Array<[number, Buffer]>> {
  const rows: Array<[number, Buffer]> = []
  const list = Array.isArray(raw) ? raw : []
  for (const item of list) {
    if (item === null || typeof item !== 'object' || Array.isArray(item)) continue
    const entry = item as Record<string, unknown>
    const data = String(entry.data ?? '')
    if (!data) continue
    const payload = data.startsWith('data:') ? (data.includes(',') ? data.slice(data.indexOf(',') + 1) : '') : data
    try {
      const blob = Buffer.from(payload, 'base64')
      const buffer = await jpegThumbBuffer(blob, IMAGE_LONG_EDGE, 88)
      rows.push([fsutil.num(entry.t, 0), buffer])
    } catch {
      continue
    }
    if (rows.length >= REVERSE_MAX_FRAMES) break
  }
  return rows
}

/** 正文：逐帧时间戳写进去 —— 模型知道每一帧发生在哪一段，才说得出运镜与节奏。 */
export function reverseVideoUserText(times: number[], language: string, duration = 0): string {
  const stamps = times.map((t) => reverseFrameStamp(t))
  if (normalizeReverseLang(language) === 'en') {
    const labels = stamps.map((stamp, i) => `frame ${i + 1} at ${stamp}`).join(', ')
    let text = `Here are ${stamps.length} frames from one video, in chronological order: ${labels}. `
      + 'Reconstruct them into a single prompt that could generate this video.'
    if (duration) text += ` The full video is ${reverseFrameStamp(duration)} long.`
    return text
  }
  const labels = stamps.map((stamp, i) => `帧${i + 1}@${stamp}`).join('、')
  let text = `这是同一条视频按时间顺序抽出的 ${stamps.length} 帧：${labels}。`
    + '把这些帧还原成一条能生成这条视频的提示词。'
  if (duration) text += ` 整片时长 ${reverseFrameStamp(duration)}。`
  return text
}

/** image2pipe 吐出来的那一串字节按 JPEG 结束标记（FFD9）切成一帧一帧。 */
export function splitJpegs(raw: Buffer): Buffer[] {
  const out: Buffer[] = []
  let start = 0
  let at = 0
  while (at < raw.length) {
    const end = raw.indexOf(Buffer.from([0xff, 0xd9]), at)
    if (end < 0) break
    const frame = raw.subarray(start, end + 2)
    if (frame.length > 200) out.push(Buffer.from(frame))
    at = start = end + 2
  }
  return out
}

/**
 * 一段视频 → 若干帧 JPEG 字节：每 6 秒取一帧，从片头开始。
 * 不探时长（preview 的口径：本机可用的是 ffmpeg 那份二进制，它不打包 ffprobe）。
 */
export async function videoFrameBytes(target: string, count = VIDEO_FRAMES_DEFAULT): Promise<Buffer[]> {
  const exe = preview.ffmpegExe()
  if (!exe) {
    throw new LlmError('llm_ffmpeg_missing',
      '本机没有 ffmpeg：视频反推做不了（图片反推不受影响）', 409)
  }
  const args = [
    '-hide_banner', '-loglevel', 'error', '-i', target, '-an',
    '-vf', `fps=1/${VIDEO_FRAME_INTERVAL},scale='min(${VIDEO_FRAME_EDGE},iw)':-2`,
    '-frames:v', String(Math.trunc(count)), '-f', 'image2pipe', '-vcodec', 'mjpeg',
    '-q:v', '5', 'pipe:1',
  ]
  let stdout: Buffer
  try {
    const done = await execFileAsync(exe, args, {
      timeout: preview.GEN_TIMEOUT * 1000,
      windowsHide: true,
      maxBuffer: 64 * 1024 * 1024,
      encoding: 'buffer' as const,
    })
    stdout = Buffer.isBuffer(done.stdout) ? done.stdout : Buffer.from(String(done.stdout ?? ''), 'binary')
  } catch (exc) {
    const err = exc as { killed?: unknown; stderr?: Buffer | string; message?: string }
    if (err.killed) {
      throw new LlmError('llm_timeout', `取帧超时（${preview.GEN_TIMEOUT}s）`, 504)
    }
    if (err.stderr) {
      const tail = String(err.stderr).split(/\s+/).filter(Boolean).join(' ')
      throw new LlmError('llm_ffmpeg_failed', `取帧失败：${tail ? tail.slice(-240) : 'ffmpeg 未产出帧'}`)
    }
    throw new LlmError('llm_ffmpeg_failed', `取帧失败：${String(err.message ?? exc)}`)
  }
  return splitJpegs(stdout)
}

// ---------- 反推素材面：进料装配 ----------

/** 反推吃哪一发模型：请求体点名优先，没点名落配置档的「模型名」。 */
export function reverseModelOf(body: Record<string, unknown>, cfg: LlmConfig, label: string): string {
  const model = String(body.model ?? '') || cfg.model
  if (!model) {
    throw new LlmError('llm_model_missing',
      `${label}反推要模型名：设置 → 模型（LLM）里填模型名`, 409)
  }
  return model
}

/**
 * 素材坐标 → 本机文件：id 优先，源端形状（filename + subfolder）兜底。
 * 云端只认本机缓存的那一份 —— 反推这一发不联网，与词库封面同口径。
 */
export function resolveMedia(idRaw = '', filename = '', subfolder = ''): string {
  const parts = [String(subfolder ?? '').trim().replace(/^\/+|\/+$/g, ''), String(filename ?? '').trim().replace(/^\/+|\/+$/g, '')]
  const rel = parts.filter(Boolean).join('/')
  const raw = String(idRaw ?? '').trim() || rel
  const parsed = media.parseId(raw)
  if (parsed === null) {
    throw new LlmError('llm_media_id_invalid',
      `素材坐标认不出来：${raw || '(空)'}（要 input/… | output/… | gallery/… | cloud/… | d-…/…）`)
  }
  const [rootId, inside] = parsed
  if (!inside) {
    throw new LlmError('llm_media_id_invalid', '这条坐标指的是目录，反推要指到具体素材')
  }
  if (rootId === 'cloud') {
    const slash = inside.indexOf('/')
    const name = slash < 0 ? inside : inside.slice(0, slash)
    const fname = slash < 0 ? '' : inside.slice(slash + 1)
    const cached = cloud.cachedFile(name, fname)
    if (cached === null) {
      throw new LlmError('llm_media_not_cached',
        `这一条本机没缓存：${raw}（联网进它的目录看一眼就会落盘）`, 404)
    }
    return cached
  }
  try {
    return files.resolveIn(media.rootDirStrict(rootId), inside, '素材')
  } catch (exc) {
    if (exc instanceof files.FileError) {
      const status = exc.code === 'file_not_found' ? 404 : exc.code === 'path_forbidden' ? 403 : 400
      throw new LlmError(exc.code, exc.message, status)
    }
    throw exc
  }
}

/** 请求体里的素材坐标（反推两条路由共用）。 */
export function mediaOf(body: Record<string, unknown>): string {
  return resolveMedia(String(body.id ?? ''), String(body.filename ?? ''), String(body.subfolder ?? ''))
}

/**
 * 反推一发的进料：(素材, 视觉分段, 正文, 帧数签名)。
 * 图片吃 id 指的那张图；视频优先吃前端抽好的帧，没给帧才退回本机 ffmpeg 均分取帧。
 */
export async function reverseInputs(
  task: string, body: Record<string, unknown>, language: string,
): Promise<[string, string[], string, number | null]> {
  const target = mediaOf(body)
  const kind = media.kindOf(path.extname(target).toLowerCase())
  if (task === 'reverse') {
    if (kind !== 'image') {
      throw new LlmError('llm_media_type_unsupported',
        `图片反推只认图片：${path.extname(target) || '(无扩展名)'}（视频走视频反推）`)
    }
    const images = [await imageDataUrl(target)]
    const prompt = fsutil.cpSlice(String(body.prompt ?? '').trim(), PROMPT_CHARS_MAX) || '反推这张图的提示词。'
    return [target, images, prompt, null]
  }
  if (kind !== 'video') {
    throw new LlmError('llm_media_type_unsupported',
      `视频反推只认视频：${path.extname(target) || '(无扩展名)'}`)
  }
  const raw = body.frames
  const picked = Array.isArray(raw) ? await decodeReverseFrames(raw) : []
  if (Array.isArray(raw) && !picked.length) {
    throw new LlmError('llm_reverse_frames_missing',
      '没有收到能用的帧：先在页上抽帧（解不动的帧会被跳过）')
  }
  let blobs: Buffer[]
  let prompt: string
  if (picked.length) {
    const window = raw !== null && typeof body.range === 'object' && body.range !== null && !Array.isArray(body.range)
      ? body.range as Record<string, unknown>
      : {}
    prompt = reverseVideoUserText(picked.map(([t]) => t), language, fsutil.num(window.duration, 0))
    blobs = picked.map(([, b]) => b)
  } else {
    const count = Math.trunc(fsutil.clamp(
      Math.trunc(fsutil.num(Array.isArray(raw) ? VIDEO_FRAMES_DEFAULT : raw, VIDEO_FRAMES_DEFAULT)),
      1, Math.min(VIDEO_FRAMES_MAX, REVERSE_MAX_FRAMES)))
    blobs = await videoFrameBytes(target, count)
    if (!blobs.length) {
      throw new LlmError('llm_ffmpeg_failed', '这段视频取不出帧（片长太短或编码不支持）')
    }
    prompt = fsutil.cpSlice(String(body.prompt ?? '').trim(), PROMPT_CHARS_MAX) || '反推这段视频的提示词。'
  }
  const images = blobs.map((row) => 'data:image/jpeg;base64,' + row.toString('base64'))
  return [target, images, prompt, images.length]
}

function isFile(p: string): boolean {
  try {
    return fs.statSync(p).isFile()
  } catch {
    return false
  }
}

function readTextLenient(p: string): string {
  try {
    return fs.readFileSync(p, 'utf8')
  } catch {
    return ''
  }
}