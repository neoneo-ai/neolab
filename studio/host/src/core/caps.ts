/**
 * 能力闸门：Python 参照实现 `caps.py` 的移植 —— 把引擎 manifest 的能力位翻成前端
 * 唯一可读的开关表。
 *
 * 口径：
 * 1. 前端只读 `/studio/info` 的 `caps` **这一张表**，各页不各自判断能力位。
 * 2. 能力位为假的功能**不出控件**，并在 `notes` 里写明原因。
 * 3. 引擎能力位是权威来源，本项目只在其上叠加「这条腿在 Neo-Studio 里做没做」的
 *    落地开关（FEATURES），不覆盖引擎的 false。
 *
 * 与参照实现的显式差异（记账，不静默）：
 * - `engineLoraFamily` 参照实现问引擎 registry（Python 进程内）；Node 侧阶段 0 恒给
 *   空串 —— LoRA 文件在盘上时 families 一格会与参照有差（批次 2 起经引擎子进程补齐）。
 * - ffmpeg 探测第二腿参照实现吃 `imageio_ffmpeg` 自带二进制（Python import）；
 *   这里直接扫仓库 `.venv` 里那份二进制文件（同一份文件，不经 import）。
 */
import fs from 'node:fs'
import path from 'node:path'
import * as paths from './paths.ts'
import { findExecutable, pyRound } from './sysinfo.ts'

export const CAPS_VERSION = 2

// 视频帧数网格：H3 的时间切片是 17n+5（22 / 39 / 56 / 73 …），越格引擎直接拒。
export const FRAMES_GRID_N = 17
export const FRAMES_GRID_OFFSET = 5
export const FRAMES_GRID_NOTE = '17n+5'

export interface Features {
  outpaint: boolean
  mask_edit: boolean
  controlnet: boolean
  sam3: boolean
  pose_3d: boolean
  llm: boolean
  ffmpeg: boolean
  task_history: boolean
}

/** 本项目落地开关：引擎能力位**之外**的「这条腿在 Neo-Studio 里做没做」。 */
export const FEATURES: Features = {
  outpaint: false, // 运行时按扩图 LoRA 在不在盘上填（probeLoras）
  mask_edit: false, // 引擎 mask_edit 全家族 false
  controlnet: false, // 引擎 controlnet 全家族 false
  sam3: false, // SAM3 分割服务未迁：删除走遮罩那条腿
  pose_3d: false, // 运行时按姿势扩展装没装填（plugins 两级里有没有 pose 这一份）
  llm: false, // 运行时按 key 可用性填
  ffmpeg: false, // 运行时按本机 ffmpeg 可用性填
  task_history: true,
}

// 引擎能力位里前端要读的那几项：缺项按 false 处理（旧版 manifest 少字段也不崩）。
export const IMAGE_CAP_KEYS = ['t2i', 'edit_multi_ref', 'negative_cfg', 'lora', 'tae_preview']
export const VIDEO_CAP_KEYS = ['video', 't2va', 'keyframe_anchors', 'references', 'ref_images',
  'ref_videos', 'ref_audios', 'lora', 'latent_upscale', 'tae_preview', 'two_pass']

export const DEFAULT_REF_LIMITS: Record<string, number> = { images: 9, videos: 3, audios: 3 }

export interface LoraPreset {
  id: string
  mode: string
  label: string
  path: string
  strength: number
}

/** 编辑页要 LoRA 文件才发得出去的那几发：路径与强度逐字照参照实现。 */
export const LORA_PRESETS: LoraPreset[] = [
  { id: 'outpaint', mode: 'outpaint', label: '扩图',
    path: 'QwenImage2.1/qwen-image-2.1-outpaint-v2.safetensors', strength: 1.0 },
  { id: 'head_swap', mode: 'head_swap', label: '换头',
    path: 'QwenImage2.1/Qwen21-换头bfs_head_v1.1_qwen_2.1.safetensors', strength: 1.0 },
  { id: 'body_swap', mode: 'body_swap', label: '换身',
    path: 'QwenImage2.1/Qwen21-换身bfs_body_swap_v1.0_qwen_2.1.safetensors', strength: 1.0 },
]

export interface LoraProbe extends LoraPreset {
  abs_path: string
  available: boolean
  family: string
}

/**
 * 问引擎这颗 LoRA 属于哪一族（header 键签名，Python 引擎侧才有 registry）。
 * Node 侧阶段 0 恒空串：这一枚是「没有根据」，前端落回按能力位挑家族，不猜。
 */
export function engineLoraFamily(_absPath: string): string {
  return ''
}

/** 逐张探测 LoRA 在不在盘上：`<model_root>/loras/<preset.path>`。纯本地探测，不发网络请求。 */
export function probeLoras(modelRoot: string | null): Record<string, LoraProbe> {
  const base = modelRoot ? path.join(String(modelRoot), 'loras') : null
  const out: Record<string, LoraProbe> = {}
  for (const preset of LORA_PRESETS) {
    const target = base !== null ? path.join(base, preset.path) : null
    let available = false
    if (target !== null) {
      try {
        available = fs.statSync(target).isFile()
      } catch {
        available = false
      }
    }
    out[preset.id] = {
      ...preset,
      abs_path: available && target !== null ? target : '',
      available,
      family: engineLoraFamily(available && target !== null ? target : ''),
    }
  }
  return out
}

function capsOf(raw: Record<string, unknown>, keys: string[]): Record<string, boolean> {
  const out: Record<string, boolean> = {}
  for (const key of keys) out[key] = Boolean(raw[key])
  return out
}

/** 时长（秒）→ 引擎帧数：落在 17n+5 网格上才给值，越格给 null（调用方显式拒绝上屏）。 */
export function framesForSeconds(seconds: unknown): number | null {
  const n = pyFloat(seconds)
  if (n === null) return null
  const frames = pyRound(n * 24.0)
  if (!Number.isFinite(frames) || frames < FRAMES_GRID_OFFSET) return null
  if ((frames - FRAMES_GRID_OFFSET) % FRAMES_GRID_N !== 0) return null
  return frames
}

/** 帧数 → 时长（秒）：不在网格上给 null。 */
export function secondsForFrames(frames: unknown): number | null {
  const value = strictInt(frames)
  if (value === null || value < FRAMES_GRID_OFFSET
    || (value - FRAMES_GRID_OFFSET) % FRAMES_GRID_N !== 0) {
    return null
  }
  return pyRound(value / 24.0, 3)
}

/** float() 的忠实口径：数字/布尔直收，字符串只认能解析的数（'' / 'abc' 拒），其余拒。 */
function pyFloat(value: unknown): number | null {
  if (typeof value === 'number') return value
  if (typeof value === 'boolean') return value ? 1 : 0
  if (typeof value === 'string') {
    const t = value.trim()
    if (t === '') return null
    const n = Number(t)
    return Number.isNaN(n) ? null : n
  }
  return null
}

/** int() 的忠实口径（同 settings.toInt）：'39.5' / 'abc' 拒。 */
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
 * 本机 ffmpeg 在哪：PATH 上那份优先，没有就吃仓库 .venv 里 imageio-ffmpeg 自带的
 * 二进制（与参照实现同一份文件，只是不经 Python import）。认不到给空串 ——
 * `caps.features.ffmpeg` 据此翻，前端据此不铺预览位。
 *
 * **探测一次缓存一辈子**（参照实现 lru_cache(maxsize=1) 同口径）：caps / info 每请求
 * 都发这一发，全 PATH 扫描 × PATHEXT 不该每发重跑；preview 侧直接吃这一枚（不再各缓存一份）。
 */
let exeCache: string | null = null

export function ffmpegExe(): string {
  if (exeCache === null) exeCache = probeFfmpegExe()
  return exeCache
}

function probeFfmpegExe(): string {
  const onPath = findExecutable('ffmpeg')
  if (onPath) return onPath
  const venv = path.resolve(paths.installRoot(), '..', '.venv')
  for (const sitePackages of venvSitePackages(venv)) {
    const dir = path.join(sitePackages, 'imageio_ffmpeg', 'binaries')
    if (!fs.existsSync(dir)) continue
    try {
      const files = fs.readdirSync(dir)
        .filter((f) => f.toLowerCase().startsWith('ffmpeg')
          && (process.platform !== 'win32' || f.toLowerCase().endsWith('.exe')))
        .sort()
      if (files.length) return path.join(dir, files[0])
    } catch {
      /* 这一级读不动，继续下一级 */
    }
  }
  return ''
}

/** venv 里所有可能的 site-packages 根：win 一层，posix 要过 python3.x 那层。 */
function venvSitePackages(venv: string): string[] {
  const roots: string[] = []
  const win = path.join(venv, 'Lib', 'site-packages')
  if (fs.existsSync(win)) roots.push(win)
  const lib = path.join(venv, 'lib')
  if (fs.existsSync(lib)) {
    try {
      for (const entry of fs.readdirSync(lib)) {
        if (entry.startsWith('python')) {
          const sp = path.join(lib, entry, 'site-packages')
          if (fs.existsSync(sp)) roots.push(sp)
        }
      }
    } catch {
      /* lib 读不动就不猜 */
    }
  }
  return roots
}

export function ffmpegAvailable(): boolean {
  return ffmpegExe() !== ''
}

export interface FamilyEntry {
  display: string
  media: string
  caps: Record<string, boolean>
}

export interface CapsPayload {
  version: number
  engine_ready: boolean
  engine_version?: string
  image_families: Record<string, FamilyEntry>
  video_families: Record<string, FamilyEntry>
  frames_grid: string
  frames_grid_note?: string
  ref_limits: Record<string, number>
  nodes_unsupported?: string[]
  features: Features
  loras: Record<string, LoraProbe>
  notes: string[]
}

/** 能力表：引擎就绪时逐家族照抄能力位，未就绪时给显式空表（前端据此整页自述不可用）。 */
export function buildCaps(manifest: Record<string, unknown> | null, llmReady = false): CapsPayload {
  const features: Features = { ...FEATURES }
  features.llm = Boolean(llmReady)
  features.ffmpeg = ffmpegAvailable()
  features.pose_3d = paths.extDir('pose') !== null
  const modelRoot = paths.modelRoot()
  const loras = probeLoras(modelRoot)
  features.outpaint = Boolean(loras.outpaint?.available)

  if (!manifest) {
    return {
      version: CAPS_VERSION,
      engine_ready: false,
      image_families: {},
      video_families: {},
      frames_grid: FRAMES_GRID_NOTE,
      ref_limits: { ...DEFAULT_REF_LIMITS },
      features,
      loras,
      notes: ['引擎未就绪：生成类页面全部自述不可用，不出控件。', ...loraNotes(loras, modelRoot)],
    }
  }

  const families = (manifest.families ?? {}) as Record<string, Record<string, unknown> | null>
  const imageFamilies: Record<string, FamilyEntry> = {}
  const videoFamilies: Record<string, FamilyEntry> = {}
  for (const familyId of Object.keys(families).sort()) {
    const spec = families[familyId] || {}
    const caps = capsOf((spec.capabilities ?? {}) as Record<string, unknown>,
      [...IMAGE_CAP_KEYS, ...VIDEO_CAP_KEYS])
    const entry: FamilyEntry = {
      display: String(spec.display || familyId),
      media: String(spec.media || 'image'),
      caps,
    }
    if (entry.media === 'video') videoFamilies[familyId] = entry
    else imageFamilies[familyId] = entry
  }

  const manifestLimits = (manifest.ref_limits ?? {}) as Record<string, unknown>
  const refLimits: Record<string, number> = { ...DEFAULT_REF_LIMITS }
  for (const [k, v] of Object.entries(manifestLimits)) {
    if (k in DEFAULT_REF_LIMITS && typeof v === 'number') refLimits[k] = v
  }

  return {
    version: CAPS_VERSION,
    engine_ready: true,
    engine_version: String(manifest.version || ''),
    image_families: imageFamilies,
    video_families: videoFamilies,
    frames_grid: FRAMES_GRID_NOTE,
    frames_grid_note: `帧数必须落在 ${FRAMES_GRID_NOTE} 网格上（24fps）`,
    ref_limits: refLimits,
    nodes_unsupported: Array.isArray(manifest.nodes_unsupported)
      ? (manifest.nodes_unsupported as unknown[]).map(String)
      : [],
    features,
    loras,
    notes: notes(imageFamilies, videoFamilies, features, loras, modelRoot),
  }
}

/** 缺 LoRA 文件时的自述：点名缺的是哪几颗、该放进哪。引擎在不在都照说（探测与引擎无关）。 */
function loraNotes(loras: Record<string, LoraProbe>, modelRoot: string | null): string[] {
  const missing = Object.values(loras).filter((v) => !v.available).map((v) => v.path)
  if (!missing.length) return []
  const where = modelRoot ? path.join(String(modelRoot), 'loras') : '设置 → 模型根 / loras'
  return [`扩图 / 换头 / 换身这三发要 LoRA 文件，本机缺：${missing.join('、')}`
    + `（放进 ${where} 下即出控件）。`]
}

/** 不可用功能的自述：每条说清「哪一发没了」与「为什么」，页面原样显示。 */
function notes(
  imageFamilies: Record<string, FamilyEntry>,
  videoFamilies: Record<string, FamilyEntry>,
  features: Features,
  loras?: Record<string, LoraProbe> | null,
  modelRoot?: string | null,
): string[] {
  const out: string[] = []
  const all: Record<string, FamilyEntry> = { ...imageFamilies, ...videoFamilies }
  const loraFamilies = Object.entries(all)
    .filter(([, entry]) => entry.caps.lora)
    .map(([fid]) => fid)
  if (!Object.values(imageFamilies).some((entry) => entry.caps.lora)) {
    out.push('出图家族未验收 LoRA 注入能力：扩图 / 换头 / 换身三发不出控件'
      + '（引擎 capability_unsupported）。'
      + (loraFamilies.length ? `已验收 LoRA 的家族：${loraFamilies.join('、')}（视频）。` : ''))
  }
  out.push(...loraNotes(loras ?? {}, modelRoot ?? null))
  if (!Object.values(imageFamilies).some((entry) => entry.caps.edit_multi_ref)) {
    out.push('出图家族未验收多图编辑：编辑页全部模式不出控件。')
  }
  if (!features.mask_edit) {
    out.push('引擎无 mask_edit 能力位：局部重绘与删除走「遮罩当第二张参考图」这条腿，'
      + '不是 VAE 局部去噪。')
  }
  if (!features.sam3) {
    out.push('SAM3 分割服务未迁：删除模式不铺点选分割，要删的自己涂抹出来。')
  }
  if (!features.controlnet) {
    out.push('引擎无 controlnet 能力位：姿势走「控制图当第二张参考图」这条腿。')
  }
  if (!Object.keys(videoFamilies).length) {
    out.push('引擎无视频家族：故事板节点与出视频页自述不可用。')
  } else if (!Object.values(videoFamilies).some((entry) => entry.caps.keyframe_anchors)) {
    out.push('视频家族未验收首/尾帧锚点：故事板节点 [片] 腿与出视频页首尾帧档不出。')
  }
  if (!features.llm) {
    out.push('未配置 LLM 密钥：提示词增强 / 图片反推 / 画布的增强·反推·故事板三条链自述'
      + '不可用，不出按钮（设置 → 模型（LLM）里填接口地址与密钥）。')
  }
  if (!features.ffmpeg) {
    out.push('本机没有 ffmpeg（PATH 上那份与 imageio-ffmpeg 自带的都没有）：视频卡不出'
      + '预览小片与首帧封面，卡片落一片静封面。')
  }
  if (!features.pose_3d) {
    out.push('本机没有 3D 姿势扩展（neolab-pose-ext）：装进数据根 plugins/pose（或随包 plugins/）'
      + '后热重载挂载，姿势页只出安装指引。')
  }
  return out
}