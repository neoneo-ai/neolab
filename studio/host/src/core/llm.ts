/**
 * LLM 链（M11）：Python 参照实现 `llm.py` 的逐条移植 ——
 * 远程 OpenAI 兼容接口 + 增强 / 反推 / 流式生成。
 *
 * 三条口径：
 * 1. **只走远程。** 本机模型（GGUF / transformers）在源端是第二条腿，本仓库不迁。
 * 2. **密钥只进不出。** 读侧一律交回掩码（`sk-…abcd` 那一形），写侧「空串 = 保留原值」。
 *    密钥只写本机 `configs/llm_config.json`，不进响应、不进 git。
 * 3. **没密钥就是没这一发。** `caps.features.llm = False` 时前端不出按钮，后端这一发
 *    显式 409 `llm_key_missing`。
 *
 * 流式那一条是 SSE，帧格式与源端逐字一致：`data: {"text","kind"}` → `data: {"meta":{…}}`
 * → `data: [DONE]`，出错给 `data: [ERROR] 码 · 人话`。
 *
 * 与参照实现的差异（记账）：
 * - HTTP 腿 aiohttp → npm undici 自家 fetch；代理走 undici ProxyAgent（每请求一枚，不碰全局环境）；
 * - 超时语义对齐：AbortSignal.timeout → llm_timeout(504)，连接类错误 → llm_unreachable(502)；
 * - 异常类名进文案的一格（`接口连不上：{类名}: …`）是 Node 的类名，不是 aiohttp 的；
 * - Pillow → sharp（image_data_url / decode_reverse_frames 同口径：长边 768、JPEG q88）。
 */
import fs from 'node:fs'
import path from 'node:path'
import os from 'node:os'
import { execFile } from 'node:child_process'
import { promisify } from 'node:util'
import { ProxyAgent, fetch as llmFetch, type Dispatcher, type RequestInit as UndiciRequestInit } from 'undici'
import * as cloud from './cloud.ts'
import * as files from './files.ts'
import * as fsutil from './fsutil.ts'
import { jpegThumbBuffer } from './imaging.ts'
import * as media from './media.ts'
import * as paths from './paths.ts'
import * as preview from './preview.ts'
import * as skills from './skills.ts'
import { pyRound } from './sysinfo.ts'

const execFileAsync = promisify(execFile)

export const CONFIG_NAME = 'llm_config.json'
export const DEFAULT_BASE_URL = 'https://api.deepseek.com/v1'
export const DEFAULT_MODEL = 'deepseek-chat'

export const TIMEOUT_DEFAULT = 120
export const TIMEOUT_MAX = 600
export const TEMPERATURE_MAX = 2.0
export const MAX_TOKENS_DEFAULT = 2048
export const MAX_TOKENS_MAX = 8192
export const PROMPT_CHARS_MAX = 8000
export const SYSTEM_CHARS_MAX = 12000
export const REPLY_CHARS_MAX = 4000
export const MODELS_LIMIT = 200

// 图片反推：长边压到 768 再交视觉模型 —— 原图 4K 交上去就是按像素计费的账单。
export const IMAGE_LONG_EDGE = 768
export const VIDEO_FRAMES_DEFAULT = 8
export const VIDEO_FRAMES_MAX = 12
export const VIDEO_FRAME_INTERVAL = 6 // 每 6 秒取一帧（不探时长：只用 ffmpeg，不碰 ffprobe）
export const VIDEO_FRAME_EDGE = 512

export const REASONING_EFFORTS = ['', 'low', 'medium', 'high'] as const

// 非流式瞬态重试（可靠性借鉴 · 2026-12-17）：429 / 5xx / 超时 / 连不上退避重试，
// 其余（密钥缺失、永久 4xx、坏 JSON）不重试。退避 1s / 2s（LLM_RETRY_BASE_MS × 2^n）。
export const LLM_RETRY_MAX = 2
export const LLM_RETRY_BASE_MS = 1000

/** 瞬态重试退避时长（attempt 从 1 起）：两缝（request() 与循环侧 chatWithRetry）共用一份公式。 */
export function transientRetryDelayMs(attempt: number): number {
  return LLM_RETRY_BASE_MS * 2 ** (attempt - 1)
}

// 取模型列表这一发的超时：不吃配置里的 timeout —— 那一枚是给推理请求定的。
export const MODELS_TIMEOUT = 12

// 本机 / 局域网端点：LM Studio 与 Ollama 本来就不鉴权，取列表挡密钥等于把本地用户挡在门外。
export const LOCAL_HOST_NAMES = new Set(['localhost', '0.0.0.0', '::1', 'host.docker.internal'])
const PRIVATE_IPV4_RE = /^(?:10\.|192\.168\.|172\.(?:1[6-9]|2\d|3[01])\.|169\.254\.|127\.)/

/** 出厂供应商档：base_url 与模型名照各家公开文档写死，自定义档留空由用户填。 */
export interface ProviderSpec {
  id: string
  label: string
  base_url: string
  model: string
  note: string
  show_api_key: boolean
  requires_api_key: boolean
  model_mode: string
}

export const PROVIDERS: ProviderSpec[] = [
  {
    id: 'deepseek', label: 'DeepSeek', base_url: 'https://api.deepseek.com/v1',
    model: 'deepseek-chat',
    note: '没有视觉能力：图片与视频反推这一发出不了，增强与流式生成照常用',
    show_api_key: true, requires_api_key: true, model_mode: 'hybrid',
  },
  {
    id: 'openai', label: 'OpenAI', base_url: 'https://api.openai.com/v1',
    model: 'gpt-4o-mini', note: '',
    show_api_key: true, requires_api_key: true, model_mode: 'hybrid',
  },
  {
    id: 'openrouter', label: 'OpenRouter', base_url: 'https://openrouter.ai/api/v1',
    model: 'deepseek/deepseek-chat', note: '',
    show_api_key: true, requires_api_key: true, model_mode: 'hybrid',
  },
  {
    id: 'moonshot', label: 'Moonshot（Kimi）', base_url: 'https://api.moonshot.cn/v1',
    model: 'moonshot-v1-8k', note: '',
    show_api_key: true, requires_api_key: true, model_mode: 'hybrid',
  },
  {
    id: 'siliconflow', label: 'SiliconFlow（硅基流动）', base_url: 'https://api.siliconflow.cn/v1',
    model: 'deepseek-ai/DeepSeek-V3', note: '',
    show_api_key: true, requires_api_key: true, model_mode: 'hybrid',
  },
  {
    id: 'lmstudio', label: 'LM Studio（本机）', base_url: 'http://127.0.0.1:1234/v1',
    model: '',
    note: '本机 LM Studio：不用密钥，选这档就去取模型列表（服务没起会报「接口连不上」）',
    show_api_key: false, requires_api_key: false, model_mode: 'dropdown',
  },
  {
    id: 'ollama', label: 'Ollama（本机）', base_url: 'http://127.0.0.1:11434/v1',
    model: '',
    note: '本机 Ollama：不用密钥，模型名会自动取（没加载的模型首次请求由 Ollama 自己加载）',
    show_api_key: false, requires_api_key: false, model_mode: 'dropdown',
  },
  {
    id: 'strata', label: 'Strata（本机）', base_url: 'http://127.0.0.1:8080/v1',
    model: '',
    note: '本机 Strata/Basalt：要密钥（填与 Strata 一致的 Bearer key，实测 /v1 无 key 回 401）；'
      + '模型名自动取，没加载的模型首次请求由 Strata 自己装载',
    show_api_key: true, requires_api_key: true, model_mode: 'dropdown',
  },
  {
    id: 'custom', label: '自定义（OpenAI 兼容）', base_url: '', model: '',
    note: '任何 OpenAI 兼容端点都走这一档：vLLM / SGLang / 自建网关 / 局域网里别人的 LM Studio',
    show_api_key: true, requires_api_key: false, model_mode: 'hybrid',
  },
]
export const PROVIDER_IDS = PROVIDERS.map((row) => row.id)

/** 自定义提供商（参考 Kilo 的具名 provider 表）：`provider: "custom:<id>"` 指到表里那一枚，
 *  一枚自带 base_url / api_key / model，与出厂档并存、互不顶掉。 */
export const CUSTOM_PREFIX = 'custom:'
export const CUSTOM_ID_RE = /^[a-z0-9][a-z0-9_-]{0,39}$/
export const CUSTOM_PROVIDERS_MAX = 8

export interface CustomProvider {
  id: string
  label: string
  base_url: string
  api_key: string
  model: string
}

export function isCustomProviderId(id: unknown): boolean {
  return String(id ?? '').startsWith(CUSTOM_PREFIX)
}

export function customIdOf(id: unknown): string {
  return String(id ?? '').slice(CUSTOM_PREFIX.length)
}

export interface LlmConfig {
  provider: string
  base_url: string
  api_key: string
  model: string
  temperature: number
  max_tokens: number
  thinking: boolean
  reasoning_effort: string
  timeout: number
  proxy: string
  title: string
  custom_providers: CustomProvider[]
}

export const DEFAULTS: LlmConfig = {
  provider: 'deepseek',
  base_url: DEFAULT_BASE_URL,
  api_key: '',
  model: DEFAULT_MODEL,
  temperature: 0.7,
  max_tokens: MAX_TOKENS_DEFAULT,
  thinking: false,
  reasoning_effort: '',
  timeout: TIMEOUT_DEFAULT,
  proxy: '',
  title: '',
  custom_providers: [],
}

/** LLM 这一发的显式失败：code 原样上屏，status 由路由照抄。
 *  `httpStatus` 是端点回的原始状态码（缺省 null）—— 429 与永久 4xx 的区分靠它，
 *  `status` 是被压过的路由档（429 落 400），两者不可互推。 */
export class LlmError extends Error {
  readonly code: string
  readonly status: number
  readonly httpStatus: number | null
  constructor(code: string, message: string, status = 400, httpStatus: number | null = null) {
    super(message)
    this.code = code
    this.name = 'LlmError'
    this.status = status
    this.httpStatus = httpStatus
  }
}

/**
 * 窗口期交互禁发闸（权限控制缝，2026-12-23）：引擎作业占卡的窗口期，本地 LLM 须保持卸载 /
 * 缩驻——任何一发「交互」（chat/completions）都会触发 Strata 自动重载（实测卸载约 10s 起自
 * reload、50s 吃回 ~72GB 显存 + GPU），把 GPU/宿主内存抢回去、撞翻引擎 DiT 宿主内存门。故在
 * LLM 唯一发起口（chat / streamChat）设硬闸：guard 由组装根注入（llm.ts 不反依赖 llm_window，
 * 保持参照镜像纯客户端），按这发的端点判——**只管本地**（远程端点不占本地 GPU，放行）；返回
 * 理由 = 禁发（显式 llm_window_open，不发请求）；返回 null / 未注入 = 放行。判据核心见
 * llm_window.llmInteractionGuard。
 */
let interactionGuard: ((baseUrl: string) => string | null) | null = null
export function setInteractionGuard(fn: ((baseUrl: string) => string | null) | null): void {
  interactionGuard = fn
}
function assertInteractionAllowed(cfg: LlmConfig): void {
  if (interactionGuard === null) return
  const reason = interactionGuard(String(cfg.base_url ?? ''))
  if (reason) throw new LlmError('llm_window_open', reason, 409)
}

/** 瞬态错误判定（重试分类的唯一口径）：超时 / 连不上 / 429 / 5xx 才重试；
 *  密钥缺失、永久 4xx（401 / 403 / 404 等）、坏 JSON、模型名缺失一律不重试。 */
export function isTransientLlmError(exc: unknown): boolean {
  if (!(exc instanceof LlmError)) return false
  if (exc.code === 'llm_timeout' || exc.code === 'llm_unreachable') return true
  if (exc.code !== 'llm_http_error') return false
  const status = exc.httpStatus
  return status !== null && (status === 429 || status >= 500)
}

export function configPath(): string {
  return path.join(paths.configsDir(), CONFIG_NAME)
}

/** 密钥的显示形：只留头三位与尾四位。短密钥全掩掉 —— 不给猜的机会。 */
export function maskKey(key: string): string {
  const item = String(key ?? '')
  if (item.length <= 8) return '•'.repeat(item.length)
  return `${item.slice(0, 3)}…${item.slice(-4)}`
}

/** 自定义提供商表归一：白名单键逐条校验，认不出的条目丢掉（读侧不炸）；
 *  `write` 档把坏输入显式拒（id 形状 / 重复 / 越限 / 地址打头）。 */
function sanitizeCustomProviders(raw: unknown, write: boolean): CustomProvider[] {
  const rows = Array.isArray(raw) ? raw : []
  const out: CustomProvider[] = []
  const seen = new Set<string>()
  for (const item of rows) {
    if (item === null || typeof item !== 'object' || Array.isArray(item)) {
      if (write) throw new LlmError('llm_config_custom_invalid', '自定义提供商的每一条都要是对象')
      continue
    }
    const row = item as Record<string, unknown>
    const id = String(row.id ?? '').trim()
    if (!CUSTOM_ID_RE.test(id)) {
      if (write) {
        throw new LlmError('llm_config_custom_invalid',
          `自定义提供商 id 不认：${id || '(空)'}（要 ${CUSTOM_ID_RE.source}）`)
      }
      continue
    }
    if (seen.has(id)) {
      if (write) throw new LlmError('llm_config_custom_invalid', `自定义提供商 id 重复：${id}`)
      continue
    }
    seen.add(id)
    const base_url = String(row.base_url ?? '').trim().replace(/\/+$/, '')
    if (write && base_url && !base_url.startsWith('http://') && !base_url.startsWith('https://')) {
      throw new LlmError('llm_config_base_url_invalid', `接口地址要 http:// 或 https:// 打头：${base_url}`)
    }
    out.push({
      id,
      label: fsutil.text(row.label, 60) || id,
      base_url,
      api_key: String(row.api_key ?? '').trim(),
      model: fsutil.text(row.model, 120),
    })
  }
  if (write && rows.length > CUSTOM_PROVIDERS_MAX) {
    throw new LlmError('llm_config_custom_too_many', `自定义提供商至多 ${CUSTOM_PROVIDERS_MAX} 枚`)
  }
  return write ? out : out.slice(0, CUSTOM_PROVIDERS_MAX)
}

/** 生效解析：`custom:<id>` 把那一枚的 base_url / api_key / model 摊进顶层 ——
 *  下游（chat / stream / listModels / 闸门）只认顶层三格，不各认各的档。 */
function applyCustomProvider(cfg: LlmConfig): void {
  if (!isCustomProviderId(cfg.provider)) return
  const entry = cfg.custom_providers.find((row) => row.id === customIdOf(cfg.provider))
  if (!entry) {
    cfg.provider = DEFAULTS.provider
    return
  }
  cfg.base_url = entry.base_url
  cfg.api_key = entry.api_key
  cfg.model = entry.model
}

/** 一份配置：白名单键逐条归一，越界夹进区间，认不出的键整份忽略（读侧不炸）。
 *  `resolveCustom=false` 是写盘档：顶层不摊自定义档的值（自定义档住 custom_providers，顶层是出厂/手改档）。 */
export function cleanConfig(raw: Record<string, unknown> | null, resolveCustom = true): LlmConfig {
  const source = raw ?? {}
  const cfg = { ...DEFAULTS, custom_providers: [] } as LlmConfig
  for (const [key, value] of Object.entries(source)) {
    if (key in cfg) (cfg as unknown as Record<string, unknown>)[key] = value
  }
  cfg.custom_providers = sanitizeCustomProviders(cfg.custom_providers, false)
  const providerRaw = String(cfg.provider)
  cfg.provider = PROVIDER_IDS.includes(providerRaw) || isCustomProviderId(providerRaw)
    ? providerRaw
    : DEFAULTS.provider
  cfg.base_url = String(cfg.base_url ?? '').trim().replace(/\/+$/, '')
  cfg.api_key = String(cfg.api_key ?? '').trim()
  cfg.model = fsutil.text(cfg.model, 120)
  cfg.proxy = String(cfg.proxy ?? '').trim()
  cfg.title = fsutil.text(cfg.title, 60)
  cfg.temperature = fsutil.clamp(fsutil.num(cfg.temperature, DEFAULTS.temperature), 0, TEMPERATURE_MAX)
  cfg.max_tokens = Math.trunc(fsutil.clamp(Math.trunc(fsutil.num(cfg.max_tokens, MAX_TOKENS_DEFAULT)), 64, MAX_TOKENS_MAX))
  cfg.timeout = Math.trunc(fsutil.clamp(Math.trunc(fsutil.num(cfg.timeout, TIMEOUT_DEFAULT)), 10, TIMEOUT_MAX))
  cfg.thinking = Boolean(cfg.thinking)
  cfg.reasoning_effort = String(cfg.reasoning_effort ?? '')
  if (!(REASONING_EFFORTS as readonly string[]).includes(cfg.reasoning_effort)) {
    cfg.reasoning_effort = ''
  }
  if (resolveCustom) applyCustomProvider(cfg)
  return cfg
}

/** 当前配置：文件缺失或被外部编辑器写坏时落出厂默认，不阻断页面。 */
export function loadConfig(): LlmConfig {
  return cleanConfig(fsutil.readJson(configPath(), 'llm config'))
}

/** 交回前端的配置：密钥换成掩码，另给一枚 api_key_set 让表单知道该不该留空。
 *  自定义提供商跟着 `providers` 表下发（id 带 `custom:` 前缀），密钥同样只给掩码。 */
export function publicConfig(cfg?: LlmConfig | null): Record<string, unknown> {
  const row = { ...(cfg ?? loadConfig()) } as Record<string, unknown>
  const key = String(row.api_key ?? '')
  delete row.api_key
  row.api_key_masked = maskKey(key)
  row.api_key_set = Boolean(key)
  const customs = (cfg ?? loadConfig()).custom_providers
  row.custom_providers = customs.map((entry) => ({
    id: entry.id, label: entry.label, base_url: entry.base_url, model: entry.model,
    api_key_masked: maskKey(entry.api_key), api_key_set: Boolean(entry.api_key),
  }))
  row.providers = [
    ...PROVIDERS,
    ...customs.map((entry) => ({
      id: `${CUSTOM_PREFIX}${entry.id}`, label: entry.label,
      base_url: entry.base_url, model: entry.model, note: '',
      show_api_key: true, model_mode: 'hybrid', custom: true,
    })),
  ]
  row.limits = {
    temperature_max: TEMPERATURE_MAX, max_tokens_max: MAX_TOKENS_MAX,
    timeout_max: TIMEOUT_MAX, prompt_chars: PROMPT_CHARS_MAX,
  }
  return row
}

/** 写侧：白名单键逐条校验，空密钥 = 保留原值（表单整份交回时不会把密钥抹空）。
 *  当前档是 `custom:<id>` 时，base_url / api_key / model 三格落进那一枚自定义档，顶层不动；
 *  `custom_providers` 是整份替换（表单一次交回全表），坏输入显式拒。 */
export function saveConfig(patch: unknown): LlmConfig {
  if (patch === null || typeof patch !== 'object' || Array.isArray(patch)) {
    throw new LlmError('llm_config_body_invalid', '配置请求体必须是对象')
  }
  const body = patch as Record<string, unknown>
  const unknown = Object.keys(body).filter((k) => !(k in DEFAULTS)).sort()
  if (unknown.length) {
    // 与引擎「未知字段显式拒绝」同口径，不静默吞掉（settings.py 同一做法）。
    throw new LlmError('llm_config_field_unknown', `不支持的配置项：${unknown.join(', ')}`)
  }
  const cfg = cleanConfig(fsutil.readJson(configPath(), 'llm config'), false)
  if ('custom_providers' in body) {
    cfg.custom_providers = sanitizeCustomProviders(body.custom_providers, true)
  }
  if ('provider' in body) {
    const want = String(body.provider)
    if (!PROVIDER_IDS.includes(want) && !(isCustomProviderId(want)
      && cfg.custom_providers.some((row) => row.id === customIdOf(want)))) {
      throw new LlmError('llm_config_provider_unknown',
        `供应商不认识：${want}（要 ${PROVIDER_IDS.join(' / ')} 或 custom:<id>）`)
    }
    cfg.provider = want
  }
  const entry = isCustomProviderId(cfg.provider)
    ? cfg.custom_providers.find((row) => row.id === customIdOf(cfg.provider)) ?? undefined
    : undefined
  for (const [key, value] of Object.entries(body)) {
    if (value === null || value === undefined) continue
    if (key === 'api_key') {
      const text = String(value).trim()
      if (!text) continue // 空串 = 保留原值
      if (entry) entry.api_key = text
      else cfg.api_key = text
      continue
    }
    if (key === 'provider' || key === 'custom_providers') continue
    if (key === 'base_url') {
      const text = String(value ?? '').trim().replace(/\/+$/, '')
      if (text && !text.startsWith('http://') && !text.startsWith('https://')) {
        throw new LlmError('llm_config_base_url_invalid',
          `接口地址要 http:// 或 https:// 打头：${text || '(空)'}`)
      }
      if (entry) entry.base_url = text
      else cfg.base_url = text
    } else if (key === 'model') {
      if (entry) entry.model = fsutil.text(value, 120)
      else cfg.model = fsutil.text(value, 120)
    } else if (key === 'temperature') {
      cfg.temperature = fsutil.clamp(fsutil.num(value, cfg.temperature as number), 0, TEMPERATURE_MAX)
    } else if (key === 'max_tokens') {
      cfg.max_tokens = Math.trunc(fsutil.clamp(Math.trunc(fsutil.num(value, cfg.max_tokens as number)), 64, MAX_TOKENS_MAX))
    } else if (key === 'timeout') {
      cfg.timeout = Math.trunc(fsutil.clamp(Math.trunc(fsutil.num(value, cfg.timeout as number)), 10, TIMEOUT_MAX))
    } else if (key === 'thinking') {
      cfg.thinking = Boolean(value)
    } else if (key === 'reasoning_effort') {
      const text = String(value ?? '')
      if (!(REASONING_EFFORTS as readonly string[]).includes(text)) {
        throw new LlmError('llm_config_reasoning_invalid',
          `推理强度只认 ${REASONING_EFFORTS.slice(1).join(' / ')}（空 = 不传）`)
      }
      cfg.reasoning_effort = text
    } else if (key === 'proxy') {
      const text = String(value ?? '').trim()
      if (text && !text.startsWith('http://') && !text.startsWith('https://') && !text.startsWith('socks5://')) {
        throw new LlmError('llm_config_proxy_invalid',
          `代理要 http:// / https:// / socks5:// 打头：${text}`)
      }
      cfg.proxy = text
    } else if (key === 'title') {
      cfg.title = fsutil.text(value, 60)
    } else {
      throw new LlmError('llm_config_field_unhandled', `配置项未实现校验：${key}`)
    }
  }
  // 当前档的自定义提供商被这一发删掉 / 改 id：落回出厂档，不把悬空的 `custom:<id>` 写进盘。
  if (isCustomProviderId(cfg.provider) && !entry) {
    cfg.provider = DEFAULTS.provider
  }
  fsutil.writeJsonAtomic(configPath(), cleanConfig(cfg as unknown as Record<string, unknown>, false))
  return loadConfig()
}

/** 供应商档的元数据：认不出来的档按「要密钥」保守处理。 */
export function providerSpec(providerId: unknown): ProviderSpec | Record<string, never> {
  for (const row of PROVIDERS) {
    if (row.id === String(providerId ?? '')) return row
  }
  return {}
}

/**
 * 这一档要不要密钥：云厂商要；本机 / 局域网端点不要。
 * LM Studio 与 Ollama 本来就不鉴权，拿密钥挡闸门等于把本地用户永远挡在模型列表外面。
 * 例外是声明式的（实测 2026-12-15）：Strata 本机但鉴权 —— /v1 无 key 回 401 ——
 * 档里显式 `requires_api_key: true` 压过「本机不要密钥」的启发式。
 */
export function requiresApiKey(cfg: LlmConfig): boolean {
  const spec = providerSpec(cfg.provider) as Partial<ProviderSpec>
  if (spec.requires_api_key === true) return true
  if (spec.requires_api_key === false) return false
  return !isLocalEndpoint(String(cfg.base_url ?? ''))
}

/** 能力闸门（caps.features.llm）：这一档发得出去的最低条件 —— 不发网络请求。 */
export function isReady(cfg?: LlmConfig | null): boolean {
  const row = cfg ?? loadConfig()
  if (!String(row.base_url ?? '').trim()) return false
  if (!requiresApiKey(row)) return true
  return Boolean(String(row.api_key ?? '').trim())
}

// ---------- 远程调用：一条 chat/completions 口，非流式与流式共用同一份请求体 ----------

/** 接口地址 + 路径：用户把整条 `…/chat/completions` 贴进地址栏是常态，这里不再叠一遍。 */
export function endpointOf(cfg: { base_url?: string }, pathSuffix: string): string {
  const base = String(cfg.base_url ?? '').trim().replace(/\/+$/, '')
  if (!base) {
    throw new LlmError('llm_base_url_missing',
      '接口地址是空的：设置 → 模型（LLM）里填 OpenAI 兼容端点地址')
  }
  if (pathSuffix.endsWith('chat/completions') && base.endsWith('chat/completions')) {
    return base
  }
  return `${base}/${pathSuffix}`
}

function headersOf(cfg: LlmConfig): Record<string, string> {
  return { Authorization: `Bearer ${cfg.api_key}`, 'Content-Type': 'application/json' }
}

/** 密钥闸门：只对「要密钥」的档生效（本机 / 局域网端点与自建档不收 key）。
 *  路由在开流 / 吃缓存之前显式把一道 —— 参照实现同序（没密钥连旁车缓存都不给吃）。 */
export function requireKey(cfg: LlmConfig): void {
  if (requiresApiKey(cfg) && !String(cfg.api_key ?? '').trim()) {
    throw new LlmError('llm_key_missing',
      '未配置 LLM 密钥：设置 → 模型（LLM）里填接口地址与密钥', 409)
  }
}

export type Message = { role: string; content: unknown }

/** 请求体：thinking 只在流式时开（非流式带上这一键 DeepSeek 直接拒）。 */
function payloadOf(
  cfg: LlmConfig, messages: Message[], model: string,
  temperature: unknown, maxTokens: unknown, stream: boolean, jsonMode: boolean,
): Record<string, unknown> {
  const body: Record<string, unknown> = { model, messages, stream }
  body.temperature = temperature === null || temperature === undefined
    ? cfg.temperature
    : fsutil.clamp(fsutil.num(temperature, cfg.temperature), 0, TEMPERATURE_MAX)
  body.max_tokens = maxTokens === null || maxTokens === undefined
    ? cfg.max_tokens
    : Math.trunc(fsutil.clamp(Math.trunc(fsutil.num(maxTokens, cfg.max_tokens)), 64, MAX_TOKENS_MAX))
  if (jsonMode) body.response_format = { type: 'json_object' }
  if (cfg.reasoning_effort) body.reasoning_effort = cfg.reasoning_effort
  if (stream && cfg.thinking) {
    // DeepSeek 的公开口径：思考档只在流式下生效，非流式带上这一键就是 400。
    body.thinking = { type: 'enabled' }
  }
  return body
}

/** 每请求一枚代理（undici ProxyAgent）：不碰全局环境，配置清空即不走代理。
 *  fetch 用 npm undici 自家 fetch：与 ProxyAgent 同一版本族 —— Node 24 内置 undici 7 的
 *  fetch handler 没有 onRequestStart，npm undici 8 的 Client 校验必拒（model_hub.ts 同账）。 */
function dispatcherFor(cfg: LlmConfig): Dispatcher | undefined {
  const proxy = String(cfg.proxy ?? '').trim()
  return proxy ? new ProxyAgent(proxy) : undefined
}

async function fetchWithProxy(url: string, init: Record<string, unknown>, cfg: LlmConfig): Promise<Response> {
  const dispatcher = dispatcherFor(cfg)
  return llmFetch(url, { ...(dispatcher ? { dispatcher } : {}), ...init } as UndiciRequestInit)
}

/** 响应体里那一句人话：压成一行、截到 400 字（码点口径）—— 网关的 HTML 错误页不摊到界面上。 */
function brief(raw: unknown): string {
  const line = String(raw ?? '').split(/\s+/).filter(Boolean).join(' ')
  const cut = fsutil.cpSlice(line, 400)
  return cut + (line.length > 400 ? '…' : '')
}

// 端点拒绝图片输入时的字样（各家写法不一）：只用来把英文原文翻成一句人话，不做能力判定。
const IMAGE_REJECT_RE = /image|vision|multimodal|modalit|does not support|unsupported/i

function hasImagePart(messages: Message[]): boolean {
  for (const msg of Array.isArray(messages) ? messages : []) {
    const content = msg !== null && typeof msg === 'object' ? (msg as Record<string, unknown>).content : undefined
    if (Array.isArray(content)) {
      for (const part of content) {
        if (part !== null && typeof part === 'object' && !Array.isArray(part)
          && String((part as Record<string, unknown>).type ?? '') === 'image_url') {
          return true
        }
      }
    }
  }
  return false
}

/**
 * 端点回了 4xx/5xx：状态码与响应体尾巴原样上屏。
 * 这一发带了图、端点又提到「不吃图」这类字样时补一句人话 —— 只补一句：不改错误码。
 */
function httpError(status: number, raw: unknown, hasImages = false): LlmError {
  let text = `接口返回 ${status}：${brief(raw)}`
  if (hasImages && IMAGE_REJECT_RE.test(String(raw ?? ''))) {
    text += '（这一发模型可能不吃图片输入：换一发支持视觉的模型）'
  }
  return new LlmError('llm_http_error', text, status >= 500 ? 502 : 400, status)
}

function textOf(data: Record<string, unknown>): string {
  const choices = data.choices
  const first = (Array.isArray(choices) && choices.length ? choices[0] : {}) as Record<string, unknown>
  const msg = (first.message ?? {}) as Record<string, unknown>
  let content = msg.content
  if (Array.isArray(content)) {
    // 部分网关把 content 发成分段数组。Python 的 `str(x)` 口径：None → 'None'（大写），
    // dict 段缺 text 键同样是 'None' —— 畸形分段照字面拼，不替网关擦屁股。
    content = content.map((part) => {
      if (part !== null && typeof part === 'object' && !Array.isArray(part)) {
        const t = (part as Record<string, unknown>).text
        return t === undefined || t === null ? 'None' : String(t)
      }
      return part === null || part === undefined ? 'None' : String(part)
    }).join('')
  }
  return String(content ?? '')
}

function usageOf(data: Record<string, unknown>): Record<string, unknown> {
  const usage = data.usage
  return usage !== null && typeof usage === 'object' && !Array.isArray(usage)
    ? { ...(usage as Record<string, unknown>) }
    : {}
}

/** fetch 的异常 → 参照实现的两枚码：超时 504 / 连不上 502（类名进文案是 Node 的）。 */
function toLlmFetchError(exc: unknown, cfg: LlmConfig, url: string): LlmError {
  const err = exc as { name?: string; cause?: unknown }
  if (err?.name === 'TimeoutError' || err?.name === 'AbortError') {
    return new LlmError('llm_timeout', `接口超时（${cfg.timeout}s）：${url}`, 504)
  }
  const cause = err?.cause ? String((err.cause as Error).message ?? err.cause) : ''
  return new LlmError('llm_unreachable',
    `接口连不上：${err?.name ?? 'Error'}: ${String((exc as Error)?.message ?? exc)}${cause ? ` (${cause})` : ''}`, 502)
}

async function readTextBody(res: Response): Promise<string> {
  return res.text()
}

/** 一发非流式请求：状态码与响应体尾巴原样进错误消息，不粉饰成「调用失败」。
 *  瞬态错误（isTransientLlmError）退避重试 ≤ LLM_RETRY_MAX 次；每次重试 console.warn
 *  一行英文 ASCII（host 诊断日志口径）。非瞬态与用尽位原样上抛，不静默降级。 */
async function request(
  cfg: LlmConfig, pathSuffix: string, payload: Record<string, unknown> | null,
  method = 'POST', hasImages = false, timeoutSec?: number,
): Promise<Record<string, unknown>> {
  let attempt = 0
  for (;;) {
    try {
      return await requestOnce(cfg, pathSuffix, payload, method, hasImages, timeoutSec)
    } catch (exc) {
      if (!isTransientLlmError(exc) || attempt >= LLM_RETRY_MAX) throw exc
      attempt += 1
      const delay = transientRetryDelayMs(attempt)
      console.warn(`[llm] transient error ${exc instanceof LlmError ? exc.code : 'unknown'}, `
        + `retry ${attempt}/${LLM_RETRY_MAX} in ${delay}ms`)
      await new Promise((resolve) => setTimeout(resolve, delay))
    }
  }
}

async function requestOnce(
  cfg: LlmConfig, pathSuffix: string, payload: Record<string, unknown> | null,
  method = 'POST', hasImages = false, timeoutSec?: number,
): Promise<Record<string, unknown>> {
  const url = endpointOf(cfg, pathSuffix)
  let res: Response
  try {
    res = await fetchWithProxy(url, {
      method,
      headers: headersOf(cfg),
      body: payload === null ? undefined : JSON.stringify(payload),
      signal: AbortSignal.timeout((timeoutSec ?? cfg.timeout) * 1000),
    }, cfg)
  } catch (exc) {
    throw toLlmFetchError(exc, cfg, url)
  }
  const raw = await readTextBody(res)
  if (res.status >= 400) throw httpError(res.status, raw, hasImages)
  try {
    const data: unknown = JSON.parse(raw)
    if (data === null || typeof data !== 'object' || Array.isArray(data)) {
      throw new LlmError('llm_bad_json', '接口返回的不是 JSON 对象')
    }
    return data as Record<string, unknown>
  } catch (exc) {
    if (exc instanceof LlmError) throw exc
    throw new LlmError('llm_bad_json', `接口返回的不是 JSON：${String(exc)}`)
  }
}

/** 一发非流式对话：交回 {text, model, usage}。 */
export async function chat(
  cfg: LlmConfig, messages: Message[], model = '',
  temperature: unknown = null, maxTokens: unknown = null, jsonMode = false,
): Promise<{ text: string; model: string; usage: Record<string, unknown> }> {
  assertInteractionAllowed(cfg)
  requireKey(cfg)
  const use = model || cfg.model
  if (!use) {
    throw new LlmError('llm_model_missing', '模型名是空的：设置 → 模型（LLM）里填模型名')
  }
  const data = await request(cfg, 'chat/completions',
    payloadOf(cfg, messages, use, temperature, maxTokens, false, jsonMode),
    'POST', hasImagePart(messages))
  return { text: textOf(data), model: String(data.model ?? '') || use, usage: usageOf(data) }
}

/** 端点是否指向本机 / 局域网服务（按 host 判，与 provider 名无关）。 */
export function isLocalEndpoint(baseUrl: string): boolean {
  let host = ''
  try {
    host = (new URL(String(baseUrl ?? '')).hostname || '').trim().toLowerCase()
  } catch {
    return false
  }
  if (!host) return false
  if (LOCAL_HOST_NAMES.has(host) || host.endsWith('.local')) return true
  return PRIVATE_IPV4_RE.test(host)
}

/**
 * 本机地址集（环回 + 各网卡 IPv4/IPv6）：本地 LLM 可能挂任一张网卡——不止 127.0.0.1，
 * 还有局域网卡地址（http://192.168.1.5:8080 的 .5 即本机网卡），甚至 IPv6 / 非典型私网段
 * （CGNAT 100.64.x 一类）。一次取齐缓存（运行期地址不变；网卡热插拔属边缘，重启刷新）。
 */
let machineHostCache: Set<string> | null = null
export function machineHosts(): Set<string> {
  if (machineHostCache !== null) return machineHostCache
  const hosts = new Set<string>(['localhost', '127.0.0.1', '::1'])
  try {
    for (const rows of Object.values(os.networkInterfaces())) {
      for (const row of rows ?? []) {
        const ip = String(row.address ?? '').trim().toLowerCase()
        if (ip) hosts.add(ip)
      }
    }
  } catch { /* 网卡读不出 = 只留环回缺省（不猜） */ }
  machineHostCache = hosts
  return hosts
}

/**
 * 端点本地性判（窗口闸专用）：isLocalEndpoint 的口径（环回 / 私网 / .local）之外，再认
 * 「本机网卡地址」——局域网卡地址可能不在典型私网段、或是 IPv6，那些同样是本机这块 GPU，
 * 同样该拦。公网 / 云端点仍判远程。IPv6 的 hostname 带方括号（[::1]），比对前去括。
 */
export function isLocalServiceEndpoint(baseUrl: string): boolean {
  if (isLocalEndpoint(baseUrl)) return true
  let host = ''
  try {
    host = (new URL(String(baseUrl ?? '')).hostname || '').trim().toLowerCase()
  } catch {
    return false
  }
  host = host.replace(/^\[|\]$/g, '')
  if (!host) return false
  return machineHosts().has(host)
}

/** 剥掉 /models、/v1、/api 尾巴得到服务根：把整条 `http://host:1234/v1/models` 贴进地址栏是常态。 */
export function serviceRoot(baseUrl: string): string {
  let root = String(baseUrl ?? '').trim().replace(/\/+$/, '')
  for (;;) {
    let stripped = false
    for (const suffix of ['/models', '/v1', '/api']) {
      if (root.endsWith(suffix)) {
        root = root.slice(0, -suffix.length)
        stripped = true
        break
      }
    }
    if (!stripped) return root
  }
}

/**
 * 取模型列表要打的端点，按顺序试、首个有结果者胜：LM Studio 的 `/api/v1/models` 列出全部
 * 已下载模型，Ollama 的 `/api/tags` 列出已 pull 的模型；远程端点不探别人家的管理口。
 */
export function listEndpoints(baseUrl: string): Array<[string, string]> {
  if (!isLocalEndpoint(baseUrl)) {
    return [['openai', endpointOf({ base_url: baseUrl }, 'models')]]
  }
  const root = serviceRoot(baseUrl)
  return [
    ['lmstudio', `${root}/api/v1/models`],
    ['ollama', `${root}/api/tags`],
    ['openai', endpointOf({ base_url: baseUrl }, 'models')],
  ]
}

/**
 * 列表项里声明了的视觉能力：认两种常见写法，没声明交 null（未知，不是「不支持」）。
 * 没有统一标准，所以只透传、不猜模型名、不做校验。
 */
function declaredVision(row: Record<string, unknown>): boolean | null {
  const caps = row.capabilities
  if (caps !== null && typeof caps === 'object' && !Array.isArray(caps)
    && typeof (caps as Record<string, unknown>).vision === 'boolean') {
    return Boolean((caps as Record<string, unknown>).vision)
  }
  const modalities = row.supported_input_modalities
  if (Array.isArray(modalities)) {
    return modalities.some((item) => String(item ?? '').toLowerCase() === 'image')
  }
  return null
}

/** 各服务的模型列表响应归一化成 `[{id, name, size?, vision?, loaded?}]`；端点没声明的键不带。 */
export function parseServiceModels(
  kind: string, payload: unknown, running?: Record<string, unknown> | null,
): Array<Record<string, unknown>> {
  const out: Array<Record<string, unknown>> = []
  const entry = (
    modelId: string, name = '', size = 0,
    vision: boolean | null = null, loaded: boolean | null = null,
  ): Record<string, unknown> => {
    const item: Record<string, unknown> = {
      id: fsutil.text(modelId, 120),
      name: fsutil.text(name || modelId, 120),
    }
    if (size) item.size = Math.trunc(size)
    if (vision !== null) item.vision = Boolean(vision)
    if (loaded !== null) item.loaded = Boolean(loaded)
    return item
  }
  const body = payload !== null && typeof payload === 'object' && !Array.isArray(payload)
    ? payload as Record<string, unknown>
    : {}
  // 网关把 "data"/"models" 发成字符串或对象是常态：照字面迭代就出一堆单字模型名
  const rows = (key: string): unknown[] => {
    const got = body[key]
    return Array.isArray(got) ? got : []
  }
  const seen = new Set<string>()
  const push = (row: Record<string, unknown>): void => {
    // 同名模型在部分网关的列表里出现两次：下拉里重复一项就是噪声
    const id = String(row.id ?? '')
    if (id && !seen.has(id)) {
      seen.add(id)
      out.push(row)
    }
  }
  const rowName = (row: unknown): string => {
    if (row !== null && typeof row === 'object' && !Array.isArray(row)) {
      const item = row as Record<string, unknown>
      return String(item.name ?? item.model ?? '')
    }
    return String(row ?? '')
  }

  if (kind === 'ollama') {
    const loaded = new Set<string>()
    const runningRows = running !== null && typeof running === 'object' ? (running as Record<string, unknown>).models : undefined
    for (const row of Array.isArray(runningRows) ? runningRows : []) {
      const name = rowName(row)
      if (name) loaded.add(name)
    }
    for (const row of rows('models')) {
      const name = rowName(row)
      if (!name) continue
      // 跑着的模型在 /api/ps 里；没加载的照样可选 —— 首次请求由 Ollama 自己加载
      push(entry(name, name, 0, null, loaded.has(name)))
    }
    return out
  }

  if (kind === 'lmstudio') {
    for (const row of rows('models')) {
      if (row === null || typeof row !== 'object' || Array.isArray(row)) continue
      const item = row as Record<string, unknown>
      if (item.type === 'embedding') continue
      const modelId = item.key ?? item.id ?? ''
      if (!modelId) continue
      push(entry(String(modelId), String(item.display_name ?? ''),
        Number(item.size_bytes ?? 0) || 0, declaredVision(item), Boolean(item.loaded_instances)))
    }
    return out
  }

  // OpenAI 兼容 /v1/models
  for (const row of rows('data')) {
    if (row === null || typeof row !== 'object' || Array.isArray(row)) {
      if (row) push(entry(String(row)))
      continue
    }
    const item = row as Record<string, unknown>
    const modelId = item.id ?? item.name ?? ''
    if (!modelId) continue
    const loaded = item.loaded
    push(entry(String(modelId), String(item.display_name ?? ''), 0, declaredVision(item),
      typeof loaded === 'boolean' ? loaded : null))
  }
  return out
}

/** 一发 GET（取列表专用）：状态码与响应体尾巴原样进错误消息。 */
async function getJson(url: string, cfg: LlmConfig, timeoutSec = MODELS_TIMEOUT): Promise<Record<string, unknown>> {
  let res: Response
  try {
    res = await fetchWithProxy(url, {
      headers: headersOf(cfg),
      signal: AbortSignal.timeout(timeoutSec * 1000),
    }, cfg)
  } catch (exc) {
    throw toLlmFetchError(exc, cfg, url)
  }
  const raw = await res.text()
  if (res.status >= 400) {
    throw new LlmError('llm_http_error', `接口返回 ${res.status}：${brief(raw)}`,
      res.status >= 500 ? 502 : 400, res.status)
  }
  try {
    const data: unknown = JSON.parse(raw)
    if (data === null || typeof data !== 'object' || Array.isArray(data)) {
      throw new LlmError('llm_bad_json', '接口返回的不是 JSON 对象')
    }
    return data as Record<string, unknown>
  } catch (exc) {
    if (exc instanceof LlmError) throw exc
    throw new LlmError('llm_bad_json', `接口返回的不是 JSON：${String(exc)}`)
  }
}

/**
 * 取模型清单：设置页「自动获取模型名」那一发（M15）。交回 {models, source, endpoint}。
 * 三条口径：地址随请求走；本机端点不吃密钥；候选按顺序试、首个有结果者胜，
 * 三条全空才报错并把每一条为什么空逐条报出来。
 */
export async function listModels(cfg: LlmConfig, baseUrl = ''): Promise<Record<string, unknown>> {
  // Python 的 `base_url or cfg.get("base_url") or ""`：空串也落回配置档（`??` 会放空串过去）
  const base = String(baseUrl || cfg.base_url || '').trim().replace(/\/+$/, '')
  if (!base) {
    throw new LlmError('llm_base_url_missing',
      '接口地址是空的：设置 → 模型（LLM）里填接口地址')
  }
  const probe: LlmConfig = { ...cfg, base_url: base, timeout: MODELS_TIMEOUT }
  if (requiresApiKey(probe)) requireKey(probe)
  const root = serviceRoot(base)
  const failures: string[] = []
  for (const [kind, url] of listEndpoints(base)) {
    let payload: Record<string, unknown>
    try {
      payload = await getJson(url, probe)
    } catch (exc) {
      if (exc instanceof LlmError) {
        failures.push(`${kind} · ${exc.message}`)
        continue
      }
      throw exc
    }
    let running: Record<string, unknown> | null = null
    if (kind === 'ollama') {
      // 「已加载」是加分项不是必需项：/api/ps 打不通照样把列表交回去
      try {
        running = await getJson(`${root}/api/ps`, probe)
      } catch {
        running = null
      }
    }
    const parsed = parseServiceModels(kind, payload, running)
    if (parsed.length) {
      return { models: parsed.slice(0, MODELS_LIMIT), source: kind, endpoint: url }
    }
    failures.push(`${kind} · 接口回了空列表`)
  }
  throw new LlmError('llm_models_unreachable',
    '取不到模型列表：' + failures.slice(0, 3).join(' ｜ '), 502)
}

// ---------- 本机 LLM 服务自动检测：哪几家在跑（LM Studio / Ollama / Strata / 自建本地端点） ----------

/** 一枚本机服务的探测结果：`alive` 在跑；`needs_key` 要密钥才列得出模型（Strata 本机但鉴权）；
 *  `models` 列到的条数，`-1` 是没列到（缺密钥 / 非 JSON / 形状不对）。 */
export interface LocalServiceProbe {
  id: string
  label: string
  base_url: string
  alive: boolean
  needs_key: boolean
  models: number
}

/** 探测超时：本机服务不该慢，2 秒打不通就当没在跑。 */
const DETECT_TIMEOUT_SEC = 2

/** 出厂档里住本机的那几枚。Strata 本机但鉴权，靠档里 `requires_api_key` 区分，不在这里特判。 */
const FACTORY_LOCAL_IDS = new Set(['lmstudio', 'ollama', 'strata'])

/** 每家的健康口：LM Studio / Ollama 有自家管理口；其余（Strata / 自建档）走 OpenAI 兼容口。 */
const DETECT_PATHS: Record<string, string> = {
  lmstudio: '/api/v1/models',
  ollama: '/api/tags',
}

function detectPathOf(id: string): string {
  return DETECT_PATHS[id] || '/v1/models'
}

/**
 * 探一枚本机服务：打它的健康口，任何 HTTP 响应都算「在跑」。
 * 401 / 403 算「在跑但要密钥」（Strata 本机但鉴权：无 key 回 401）；拒连 / 超时算没在跑。
 * 不带密钥探 —— 探测只问「在不在」，列不列得出模型是另一回事。也不走配置里的代理
 * （localhost 过代理反而绕远）。
 */
export async function probeLocalService(
  target: { id: string; label: string; base_url: string },
): Promise<LocalServiceProbe> {
  const out: LocalServiceProbe = {
    id: target.id, label: target.label, base_url: target.base_url,
    alive: false, needs_key: false, models: -1,
  }
  const url = `${serviceRoot(target.base_url)}${detectPathOf(target.id)}`
  const probeCfg: LlmConfig = { ...DEFAULTS, base_url: target.base_url, api_key: '', proxy: '', timeout: DETECT_TIMEOUT_SEC }
  let res: Response
  try {
    res = await fetchWithProxy(url, { signal: AbortSignal.timeout(DETECT_TIMEOUT_SEC * 1000) }, probeCfg)
  } catch {
    return out
  }
  out.alive = true
  if (res.status === 401 || res.status === 403) {
    out.needs_key = true
    return out
  }
  if (res.status >= 400) return out
  const raw = await res.text().catch(() => '')
  try {
    const data = JSON.parse(raw) as Record<string, unknown>
    const rows = Array.isArray(data.models) ? data.models
      : Array.isArray(data.data) ? data.data
        : []
    out.models = rows.length
  } catch {
    // 在跑但列表读不出（非 JSON / 形状不对）：models 留 -1，不影响 alive
  }
  return out
}

/**
 * 自动检测：逐一探住本机的那几枚出厂档（LM Studio / Ollama / Strata）+ 配置里指向本机地址的自建档。
 * 只问「在不在跑」，不发 chat；探不动的（拒连）算没在跑，不报错。自建档指公网的不收。
 */
export async function detectLocalServices(cfg?: LlmConfig | null): Promise<LocalServiceProbe[]> {
  const row = cfg ?? loadConfig()
  const targets: Array<{ id: string; label: string; base_url: string }> = []
  for (const spec of PROVIDERS) {
    if (FACTORY_LOCAL_IDS.has(spec.id)) {
      targets.push({ id: spec.id, label: spec.label, base_url: spec.base_url })
    }
  }
  for (const custom of row.custom_providers ?? []) {
    const base = String(custom.base_url ?? '').trim()
    if (base && isLocalEndpoint(base)) {
      targets.push({ id: `custom:${custom.id}`, label: custom.label, base_url: base })
    }
  }
  return Promise.all(targets.map((target) => probeLocalService(target)))
}

export interface StreamRow {
  kind: string
  text?: string
  model?: string
  usage?: Record<string, unknown>
}

/**
 * 流式对话：逐段交回 {kind, text}，最后一条 {kind: "meta", …}。
 * 推理模型的 reasoning_content 走 kind="thinking" —— 正文才是能拿去出图的那一段。
 */
export async function* streamChat(
  cfg: LlmConfig, messages: Message[], model = '',
  temperature: unknown = null, maxTokens: unknown = null,
  signal?: AbortSignal,
): AsyncGenerator<StreamRow, void, unknown> {
  assertInteractionAllowed(cfg)
  requireKey(cfg)
  const use = model || cfg.model
  if (!use) {
    throw new LlmError('llm_model_missing', '模型名是空的：设置 → 模型（LLM）里填模型名')
  }
  const url = endpointOf(cfg, 'chat/completions')
  const payload = payloadOf(cfg, messages, use, temperature, maxTokens, true, false)
  const usage: Record<string, unknown> = {}
  let used = use
  let buf = ''
  let res: Response
  try {
    // 外部取消腿（agent 循环取消位）与超时腿合流：取消即断流，不再烧完整发推理。
    const timeoutSignal = AbortSignal.timeout(cfg.timeout * 1000)
    res = await fetchWithProxy(url, {
      method: 'POST',
      headers: headersOf(cfg),
      body: JSON.stringify(payload),
      signal: signal === undefined ? timeoutSignal : AbortSignal.any([timeoutSignal, signal]),
    }, cfg)
  } catch (exc) {
    throw toLlmFetchError(exc, cfg, url)
  }
  try {
    if (res.status >= 400) {
      const raw = await res.text()
      throw httpError(res.status, raw, hasImagePart(messages))
    }
    if (!res.body) return
    const decoder = new TextDecoder('utf-8') // Python 的 decode('utf-8','ignore')：坏字节这里落替换符，只影响坏字节的显示
    for await (const chunk of res.body as unknown as AsyncIterable<Uint8Array>) {
      buf += decoder.decode(chunk, { stream: true })
      while (buf.includes('\n')) {
        const nl = buf.indexOf('\n')
        let line = buf.slice(0, nl)
        buf = buf.slice(nl + 1)
        line = line.trim()
        if (!line.startsWith('data:')) continue
        const body = line.slice(5).trim()
        if (body === '[DONE]') {
          buf = ''
          break
        }
        let data: Record<string, unknown>
        try {
          const parsed: unknown = JSON.parse(body)
          if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) continue
          data = parsed as Record<string, unknown>
        } catch {
          continue
        }
        if (data.usage !== null && typeof data.usage === 'object' && !Array.isArray(data.usage)) {
          // Python 的 `usage = dict(data["usage"])` 是**整份替换**不是合并：后到的 usage 说了算
          for (const key of Object.keys(usage)) delete usage[key]
          Object.assign(usage, data.usage)
        }
        if (data.model) used = String(data.model)
        const choices = data.choices
        const delta = (Array.isArray(choices) && choices.length
          ? (choices[0] as Record<string, unknown>).delta
          : {}) as Record<string, unknown>
        if (delta.reasoning_content) {
          yield { kind: 'thinking', text: String(delta.reasoning_content) }
        }
        if (delta.content) {
          yield { kind: 'content', text: String(delta.content) }
        }
      }
    }
  } catch (exc) {
    if (exc instanceof LlmError) throw exc
    throw toLlmFetchError(exc, cfg, url)
  }
  yield { kind: 'meta', model: used, usage }
}

// ---------- 视觉输入：图片与视频帧都换成 data URL（远程接口不吃本机路径） ----------

/** 一张图 → data URL：长边压到 768 的 JPEG。读不动就显式失败。 */
export async function imageDataUrl(target: string): Promise<string> {
  try {
    const buffer = await jpegThumbBuffer(target, IMAGE_LONG_EDGE, 88)
    return 'data:image/jpeg;base64,' + buffer.toString('base64')
  } catch (exc) {
    throw new LlmError('llm_image_decode_failed',
      `这张图读不动：${exc instanceof Error ? exc.constructor.name : 'Error'}: ${String(exc)}`)
  }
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

// ---------- 提示词模板：出厂四条，技能正文叠在系统位上 ----------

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

export const TASK_SYSTEMS: Record<string, string> = {
  enhance: ENHANCE_SYSTEM,
  reverse: REVERSE_SYSTEM,
  reverse_video: VIDEO_REVERSE_SYSTEM,
  storyboard: STORYBOARD_SYSTEM,
  chat: '',
}

/**
 * 拼 messages：系统位（出厂模板 + 技能正文）+ 用户位（正文 + 视觉分段）。
 * 没有图时用户位是纯字符串 —— 兼容端点对字符串与数组的接受度不一，无图就不换形状。
 */
export function buildMessages(prompt: string, system = '', images?: string[] | null): Message[] {
  const messages: Message[] = []
  const head = String(system ?? '').trim()
  if (head) {
    messages.push({ role: 'system', content: fsutil.cpSlice(head, SYSTEM_CHARS_MAX) })
  }
  const text = String(prompt ?? '')
  if (!images || !images.length) {
    messages.push({ role: 'user', content: text })
    return messages
  }
  const content: Array<Record<string, unknown>> = [{ type: 'text', text }]
  for (const url of images) {
    content.push({ type: 'image_url', image_url: { url } })
  }
  messages.push({ role: 'user', content })
  return messages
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

// ---------- 反推（图片 / 视频）：旁车落盘、前端抽好的帧 ----------

export const REVERSE_LANGS = ['zh', 'en'] as const
export const REVERSE_SIDECAR_SUFFIX = '.rp-lang'
export const REVERSE_MAX_FRAMES = 12

// 语言指令：骨架只管「反推要输出什么」，这一条管「用哪种语言输出」。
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

/** 请求体里的素材坐标（反推两条路由共用）。 */
export function mediaOf(body: Record<string, unknown>): string {
  return resolveMedia(String(body.id ?? ''), String(body.filename ?? ''), String(body.subfolder ?? ''))
}

/** 路由请求体：坏 JSON 显式 llm_body_invalid；不是对象给空对象。 */
export function bodyOf(rawBody: unknown): Record<string, unknown> {
  let data: unknown
  const text = Buffer.isBuffer(rawBody) ? rawBody.toString('utf8') : String(rawBody ?? '')
  try {
    data = JSON.parse(text)
  } catch {
    throw new LlmError('llm_body_invalid', '请求体不是 JSON')
  }
  return data !== null && typeof data === 'object' && !Array.isArray(data) ? data as Record<string, unknown> : {}
}

/** prompt 那一位：空显式拒，超长截断（码点口径）。 */
export function promptOf(body: Record<string, unknown>): string {
  const text = String(body.prompt ?? body.text ?? '')
  if (!text.trim()) {
    throw new LlmError('llm_prompt_missing', 'prompt 不能为空')
  }
  return fsutil.cpSlice(text.trim(), PROMPT_CHARS_MAX)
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