/**
 * 首页版式：Python 参照实现 `home_layout.py` 的逐条移植 ——
 * 卡片顺序与显隐、板块顺序、自建卡、标题区文案、网格列数。
 *
 * 只读写 `data/configs/home_layout.json`。版式存数据根而不是浏览器 localStorage：
 * 桌面窗口、手机页与浏览器是三份互看不见的本机存储，偏好落在文件上才是「我排好的首页」。
 *
 * 这里只守形状与规模：哪张卡真实存在、跳到哪一屏归前端注册表。
 * 自建卡可以自带一枚参数预设（`target: "preset"` / `"edit"`）：预设收不下时**卡照留、
 * 预设照丢**（问题写日志）—— 静默删掉用户排好的格子是最难查的一类坑。
 */
import fs from 'node:fs'
import path from 'node:path'
import * as fsutil from './fsutil.ts'
import * as paths from './paths.ts'
import { pyRound } from './sysinfo.ts'
import { PROVIDER_COMFYUI, PROVIDER_NEOLAB, PROVIDER_TELA } from './providers/types.ts'

// 空版式 = 首页按前端注册表的默认卡片与默认文案渲染：文件缺失、文件坏掉、
// 前端读到一半认不出的键，全都落回这里，首页不空屏。
export const DEFAULT_LAYOUT: Record<string, unknown> = {
  sections: [], // 板块顺序；空 = 注册表默认顺序
  hidden_sections: [], // 收起来的板块
  order: {}, // 板块 → 该板块卡片 id 顺序（整板块写入）
  hidden: [], // 隐藏的卡片 id
  custom: [], // 自建卡：{id,section,title,sub,icon,target,value,url}
  cols: 0, // 网格列数；0 = 跟随窗口档位
  hero: {}, // 标题区：{title,accent,suffix,sub,cta,off,cta_off}
}

const HERO_KEYS = ['title', 'accent', 'suffix', 'sub', 'cta'] as const
const MAX_SECTIONS = 20
const MAX_CARDS = 60
const MAX_CUSTOM = 20
const MAX_TITLE = 40
const MAX_SUB = 80 // 与前端 PRESET_SUB_MAX 同值：卡面要说得出一枚钉住的 DiT 模型名
const MAX_ICON = 24
const MAX_VALUE = 120
const MAX_URL = 500
const COLS = [0, 2, 3, 4, 5] // 0 = 跟随窗口档位；手机上与窄窗口里网格自己收到单列

// 自建卡的跳转类型：前端 openHomeCard 按同一份清单落地，多给一种就是前端接不住的一条死路。
// "recipe" / "skill" / "app" 是旧版式里存着的落点：界面不再产出，但旧卡要能存回来 ——
// 从这一张表里删掉就等于一次保存把用户排好的卡丢掉。
export const CUSTOM_TARGETS = ['url', 'recipe', 'skill', 'page', 'app', 'preset', 'edit']

// ---------------- 参数预设的形状门（自建卡的 preset 那一份）----------------
export const GEN_PAGES = ['image', 'video']
export const GEN_PROMPT_MAX = 2000 // 预填的提示词是一段话，不是一行（不吃 fsutil.text 的折行压平）
const GEN_LORA_MAX = 8
const GEN_MODELS_MAX = 8
const GEN_LORA_STRENGTH: [number, number] = [0.0, 2.0]
const GEN_ROLE_MAX = 32
const GEN_PATH_MAX = 300
// 参数键白名单与前端 `GenParamSeed`（web/src/lib/gen-params.ts）逐字一致：
// 多收一键就是往请求体里塞一颗内核不认的键。范围照引擎契约给。
const GEN_TEXT_KEYS = ['family', 'sampler', 'scheduler', 'attn', 'quant', 'negative', 'plato_key', 'step_cache', 'preset', 'provider']
const GEN_TEXT_MAX: Record<string, number> = {
  negative: 800, family: 64, sampler: 32, scheduler: 32, attn: 16,
  quant: 16, plato_key: GEN_PATH_MAX, step_cache: 8, preset: 16, provider: 16,
}
// 提供方词表唯一真源在 providers/types.ts（PROVIDERS）：预设里钉的 provider 必须是认得的值，
// 认不出的显式拒（与 quant 同一道门）—— 存下去一条谁也钉不回的预设比不收更坑。
const GEN_PROVIDERS = [PROVIDER_NEOLAB, PROVIDER_TELA, PROVIDER_COMFYUI] as readonly string[]
const GEN_NUM_KEYS: Record<string, [number, number, number]> = {
  width: [64, 2048, 0], height: [64, 2048, 0],
  steps: [1, 100, 0], cfg: [0.0, 30.0, 2], seed: [-1, 9000000000000000, 0],
  shift: [0.0, 20.0, 3], fps: [1, 64, 0], frames: [5, 999, 0],
  duration: [1, 60, 0], upscale: [1, 4, 0], keyframe_noise: [0.0, 2.0, 3],
  step_cache_threshold: [0.0, 10.0, 3],
}
const GEN_BOOL_KEYS = ['tae', 'audio', 'two_pass']
// DiT 档：逐字照前端 QUANT_LABEL。认不出的一律不收，不静默落成一档。
const GEN_QUANTS = ['int8', 'fp8', 'nvfp4', 'bf16']

function layoutFile(): string {
  return path.join(paths.configsDir(), 'home_layout.json')
}

/** 读首页版式：文件缺失或读坏了都回空版式，首页照默认卡片渲染。 */
export function getLayout(): Record<string, unknown> {
  const stored = fsutil.readJson(layoutFile(), 'home layout')
  if (stored === null) return blank()
  return normalizeLayout(stored)
}

/** 整份版式校验后原子落盘，返回存下来的那一份。 */
export function saveLayout(patch: Record<string, unknown>): Record<string, unknown> {
  const layout = normalizeLayout(patch)
  fsutil.writeJsonAtomic(layoutFile(), layout)
  return layout
}

/** 删掉版式文件：首页回到注册表的默认版式。 */
export function resetLayout(): Record<string, unknown> {
  try {
    fs.unlinkSync(layoutFile())
  } catch (exc) {
    const code = (exc as NodeJS.ErrnoException).code
    if (code !== 'ENOENT') console.warn(`[home-layout] reset failed: ${String(exc)}`)
  }
  return blank()
}

/** 形状与规模守门：认不出的键丢掉，越界的值钳回边界内。 */
export function normalizeLayout(patch: unknown): Record<string, unknown> {
  const src = patch !== null && typeof patch === 'object' && !Array.isArray(patch)
    ? patch as Record<string, unknown>
    : {}
  const layout = blank()
  layout.sections = fsutil.ids(src.sections, MAX_SECTIONS)
  layout.hidden_sections = fsutil.ids(src.hidden_sections, MAX_SECTIONS)
  const order = src.order
  if (order !== null && typeof order === 'object' && !Array.isArray(order)) {
    for (const [rawKey, value] of Object.entries(order as Record<string, unknown>).slice(0, MAX_SECTIONS)) {
      const section = String(rawKey ?? '')
      const ids = fsutil.ids(Array.isArray(value) ? value : [], MAX_CARDS)
      if (ids.length && fsutil.safeId(section)) {
        (layout.order as Record<string, string[]>)[section] = ids
      }
    }
  }
  layout.hidden = fsutil.ids(src.hidden, MAX_CARDS)
  layout.custom = customCards(src.custom)
  layout.cols = cols(src.cols)
  layout.hero = hero(src.hero !== null && typeof src.hero === 'object' && !Array.isArray(src.hero)
    ? src.hero as Record<string, unknown>
    : {})
  return layout
}

function blank(): Record<string, unknown> {
  const out: Record<string, unknown> = {}
  for (const [key, val] of Object.entries(DEFAULT_LAYOUT)) {
    out[key] = Array.isArray(val) ? [] : val !== null && typeof val === 'object' ? {} : val
  }
  return out
}

/** 外链只认 http / https：js: 与 data: 这类 scheme 不落进文件（前端开外链同一口径）。 */
function url(value: unknown): string {
  const text = String(value ?? '').trim().slice(0, MAX_URL)
  const lower = text.toLowerCase()
  return lower.startsWith('http://') || lower.startsWith('https://') ? text : ''
}

/** 预填提示词那一段：只剥首尾空白、截长度，**不折行压平**（与 fsutil.text 唯一的分别）。 */
function multiline(value: unknown, limit: number): string {
  return String(value ?? '').trim().slice(0, limit)
}

/** int() 的忠实口径（同 settings 的 toInt）：数字截断、布尔 1/0、字符串只认纯十进制。 */
function toInt(value: unknown): number | null {
  if (typeof value === 'number') return Number.isFinite(value) ? Math.trunc(value) : null
  if (typeof value === 'boolean') return value ? 1 : 0
  if (typeof value === 'string') {
    const t = value.trim()
    return /^[+-]?\d+$/.test(t) ? parseInt(t, 10) : null
  }
  return null
}

export interface GenSeedResult {
  seed: Record<string, unknown> | null
  note: string
}

/**
 * 参数预设那一份（形状 = 前端 GenParamSeed）→ (清洗后的 seed, 问题)。
 *
 * 空预设不收：一张「只是开生成页」的卡不配占一格首页。
 * 超范围的值显式报问题，不夹逼 —— 预设是用户钉的那一发，静默改数等于按一个他没选过的参数出图。
 * 这里只认形状与范围，**不判本机跑不跑得起这一发**（家族在不在盘上是 caps 的事）。
 * export 给生成预设库（plugins/gen_presets.ts）共用同一道形状门 —— 两库形状同，门只有一份。
 */
export function genSeed(raw: unknown): GenSeedResult {
  const src = raw !== null && typeof raw === 'object' && !Array.isArray(raw)
    ? raw as Record<string, unknown>
    : {}
  const seed: Record<string, unknown> = {}
  for (const key of GEN_TEXT_KEYS) {
    if (!(key in src)) continue
    const value = fsutil.text(src[key], GEN_TEXT_MAX[key] ?? 64)
    if (!value) continue
    if (key === 'quant' && !GEN_QUANTS.includes(value)) {
      return { seed: null, note: `DiT 档认不出：${value}（只认 ${GEN_QUANTS.join(' / ')}）` }
    }
    if (key === 'provider' && !GEN_PROVIDERS.includes(value)) {
      return { seed: null, note: `提供方认不出：${value}（只认 ${GEN_PROVIDERS.join(' / ')}）` }
    }
    seed[key] = value
  }
  for (const [key, bounds] of Object.entries(GEN_NUM_KEYS)) {
    if (!(key in src)) continue
    const [low, high, digits] = bounds
    // 缺值/坏值用 low-1 当哨兵：必落范围外 → 显式报问题，不静默吞
    const value = fsutil.num(src[key], low - 1)
    if (value < low || value > high) {
      return { seed: null, note: `${key} 不在能用的范围（${low}~${high}）` }
    }
    seed[key] = digits === 0 ? Math.trunc(value) : pyRound(value, digits)
  }
  for (const key of GEN_BOOL_KEYS) {
    if (key in src) seed[key] = Boolean(src[key])
  }

  const rawModels = src.models
  if (rawModels !== null && typeof rawModels === 'object' && !Array.isArray(rawModels)) {
    const models = rawModels as Record<string, unknown>
    if (Object.keys(models).length > GEN_MODELS_MAX) {
      return { seed: null, note: `角色权重最多 ${GEN_MODELS_MAX} 格` }
    }
    const clean: Record<string, string> = {}
    for (const [role, name] of Object.entries(models)) {
      const roleKey = fsutil.text(role, GEN_ROLE_MAX)
      const fileName = fsutil.text(name, GEN_PATH_MAX)
      if (roleKey && fileName) clean[roleKey] = fileName
    }
    if (Object.keys(clean).length) seed.models = clean
  }

  const rawLoras = src.loras
  if (Array.isArray(rawLoras)) {
    if (rawLoras.length > GEN_LORA_MAX) {
      return { seed: null, note: `LoRA 最多 ${GEN_LORA_MAX} 颗` }
    }
    const loras: Array<Record<string, unknown>> = []
    for (const item of rawLoras) {
      const entry = item !== null && typeof item === 'object' && !Array.isArray(item)
        ? item as Record<string, unknown>
        : {}
      const entryPath = fsutil.text(entry.path, GEN_PATH_MAX)
      if (!entryPath) continue
      const strength = fsutil.clamp(fsutil.num(entry.strength, 1),
        GEN_LORA_STRENGTH[0], GEN_LORA_STRENGTH[1])
      loras.push({ path: entryPath, strength: pyRound(strength, 3) })
    }
    if (loras.length) seed.loras = loras
  } else if (rawLoras !== null && rawLoras !== undefined) {
    return { seed: null, note: 'LoRA 要是一颗一颗的 {path, strength}' }
  }

  if (!Object.keys(seed).length) {
    return { seed: null, note: '参数预设是空的：至少给一颗家族、一枚权重或一颗 LoRA' }
  }
  return { seed, note: '' }
}

/**
 * 自建卡的参数预设 → (收下的预设, 问题)。
 * 收不下就交回 (null, 问题)：**卡照留，预设照丢** —— 调用方把问题写进日志。
 */
function preset(raw: unknown): { value: Record<string, unknown> | null; note: string } {
  const src = raw !== null && typeof raw === 'object' && !Array.isArray(raw)
    ? raw as Record<string, unknown>
    : {}
  const page = String(src.page ?? '').trim()
  if (!GEN_PAGES.includes(page)) {
    return { value: null, note: `落点页认不出：${page || '(空)'}（只认 ${GEN_PAGES.join(' / ')}）` }
  }
  const gate = genSeed(src.seed)
  if (gate.seed === null) return { value: null, note: gate.note }
  return {
    value: { page, seed: gate.seed, prompt: multiline(src.prompt, GEN_PROMPT_MAX) },
    note: '',
  }
}

function cols(value: unknown): number {
  const n = toInt(value)
  if (n === null) return 0
  return COLS.includes(n) ? n : 0
}

function hero(patch: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = {}
  for (const key of HERO_KEYS) {
    const line = fsutil.text(patch[key], key === 'sub' ? MAX_SUB : MAX_TITLE)
    if (line) out[key] = line
  }
  for (const key of ['off', 'cta_off']) {
    if (key in patch) out[key] = Boolean(patch[key])
  }
  return out
}

/**
 * 自建卡三件齐全才留：id 形态合格、标题非空、跳转类型在清单内。
 * section 与 value 只认形态：板块名与目标页是前端注册表里的名字，落回默认不算坑。
 * `target == "preset" / "edit"` 的卡再过一道预设门：预设收不下时卡照留，问题写进日志。
 */
function customCards(values: unknown): Array<Record<string, unknown>> {
  const out: Array<Record<string, unknown>> = []
  const list = Array.isArray(values) ? values : []
  for (const item of list) {
    if (item === null || typeof item !== 'object' || Array.isArray(item)) continue
    const card = item as Record<string, unknown>
    const cardId = fsutil.safeId(card.id)
    const section = fsutil.safeId(card.section)
    const title = fsutil.text(card.title, MAX_TITLE)
    const target = String(card.target ?? '')
    if (!cardId || !title || !CUSTOM_TARGETS.includes(target)) continue
    if (out.length >= MAX_CUSTOM) break
    const entry: Record<string, unknown> = {
      id: cardId,
      section,
      title,
      sub: fsutil.text(card.sub, MAX_SUB),
      icon: fsutil.text(card.icon, MAX_ICON),
      target,
      value: fsutil.text(card.value, MAX_VALUE),
      url: url(card.url),
    }
    if (target === 'preset' || target === 'edit') {
      const gate = preset(card.preset)
      if (gate.value) entry.preset = gate.value
      else if (gate.note) console.warn(`[home-layout] 首页卡「${title}」的参数预设没收下：${gate.note}`)
    }
    out.push(entry)
  }
  return out
}