/**
 * 三家共用的口径类型与错误形状：provider 缝的判据都认这一份，不各写各的。
 *
 * 概念口径（计划 §3）：一次生成作业**显式选** provider（inhouse 缺省），永不自动路由 ——
 * 自动降级 / 自动换 provider 违反「不静默降级」铁律；provider 不可用 = 显式失败码上屏。
 */
export const PROVIDER_INHOUSE = 'inhouse'
export const PROVIDER_TELA = 'tela'
export const PROVIDER_COMFYUI = 'comfyui'
export const PROVIDERS = [PROVIDER_INHOUSE, PROVIDER_TELA, PROVIDER_COMFYUI] as const
export type ProviderId = (typeof PROVIDERS)[number]

/** 显式失败明细（照 engine_link 的明细形态：code/message/detail/remedy/trace）。 */
export interface ProviderDetail {
  code: string
  message: string
  detail?: string
  remedy?: string
  trace?: string
}

/** 显式失败（provider 不可用 / 作业失败 / 响应非法）：路由层转 503/409 信封。 */
export class ProviderError extends Error {
  readonly code: string
  readonly provider: ProviderId
  readonly detail: ProviderDetail

  constructor(detail: ProviderDetail, provider: ProviderId = PROVIDER_INHOUSE) {
    super(detail.message)
    this.name = 'ProviderError'
    this.code = detail.code
    this.provider = provider
    this.detail = detail
  }
}

/** provider 作业显式拒的错误（路由层转 409 信封；不静默排队、不自动换家）。 */
export class ProviderBusy extends Error {
  readonly code = 'provider_busy'
  constructor(message: string) {
    super(message)
    this.name = 'ProviderBusy'
  }
}

/** 降级明账：provider 作业缺 neolab 账面的哪几项（任务卡与 request 都吃它）。 */
export const DEGRADED_ITEMS = ['metrics', 'provenance', 'determinism', 'session_ledger'] as const

/**
 * 带引擎标识的错误文案：外部 provider 返回的错误必须认得出是哪家。
 * 文案里已经含家名（大小写不敏感）就不重复前缀（免得 `[tela] tela serve …` 叠床架屋）；
 * 否则前缀 `[provider]` —— 任务卡 / 监控页 / toast 都是原样上屏，标识得跟着文案走。
 */
export function providerTaggedText(provider: string, message: string): string {
  const text = String(message ?? '')
  const id = String(provider ?? '').trim().toLowerCase()
  if (!id || !text) return text
  if (text.toLowerCase().includes(id)) return text
  return `[${provider}] ${text}`
}

/**
 * ComfyUI 作业失败明细：光一个 status_str 只会说「error」，说不出哪一步炸了 ——
 * 从 `status.messages` 里尽力把 execution_error / message 文本捞出来（截断），
 * 捞不到就只剩状态串；家名 comfyui 恒在文案里（引擎标识跟着错误走）。
 */
export function comfyFailureText(status: Record<string, unknown>): string {
  const level = String(status.status_str ?? '').trim() || 'error'
  const bits: string[] = []
  const messages = Array.isArray(status.messages) ? status.messages : []
  for (const item of messages) {
    const payload = Array.isArray(item) ? item[1] : item
    if (!payload || typeof payload !== 'object') continue
    const record = payload as Record<string, unknown>
    const text = String(record.exception_message ?? record.message ?? '').trim()
    if (text) bits.push(text)
  }
  const detail = bits.join('; ').slice(0, 500)
  return detail ? `comfyui job failed (${level}): ${detail}` : `comfyui job failed (${level})`
}

/** 作业快照（提交 / 轮询共用的最小形状）：字段全 optional，缺哪枚由消费方判。 */
export interface ProviderKind {
  id: string
  kind?: string
  prompt?: unknown
  family?: unknown
  status: unknown
  stage?: unknown
  step?: unknown
  steps?: unknown
  artifacts?: unknown
  code?: unknown
  error?: unknown
  created?: unknown
  started?: unknown
  finished?: unknown
  request?: unknown
}

/** 提交参数：模式档（t2va / fl2va / ref2va）与素材位随请求走，适配器按家给口径吃或拒。 */
export interface SubmitParams {
  kind: 'video' | 'image'
  prompt: string
  mode?: string
  firstFrame?: string
  lastFrame?: string
  refImages?: string[]
  refVideos?: string[]
  refAudios?: string[]
  width?: number
  height?: number
  frames?: number
  steps?: number
  seed?: number
  cfg?: number
  outPrefix?: string
}

export interface ProviderAdapter {
  id: ProviderId
  probe(): Promise<ProviderDetail | null>
  submit(params: SubmitParams): Promise<ProviderKind>
  poll(id: string): Promise<ProviderKind>
  cancel(id: string): Promise<void>
}