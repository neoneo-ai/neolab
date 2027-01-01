/** 闸与注册表：同卡不并发政策位 + 家名 → 适配器映射。 */
import {
  ProviderBusy, PROVIDER_NEOLAB, PROVIDER_COMFYUI, PROVIDER_TELA, PROVIDERS,
  type ProviderAdapter, type ProviderId,
} from './types.ts'
import type { ProviderConfig } from './config.ts'
import { TelaAdapter } from './tela.ts'
import { ComfyUiAdapter } from './comfyui.ts'

/** 同卡不并发两 provider 重作业（政策位，显式拒；neolab 不参与）。 */
export class ProviderGate {
  private busy = false

  acquire(provider: ProviderId): void {
    if (provider === PROVIDER_NEOLAB) return
    if (this.busy) {
      throw new ProviderBusy(
        `外部 provider 已在跑作业（${provider} 提交被拒）：同卡不并发两 provider 重作业，等上一发落地再提交`,
      )
    }
    this.busy = true
  }

  release(provider: ProviderId): void {
    if (provider !== PROVIDER_NEOLAB && this.busy) this.busy = false
  }

  get inFlight(): boolean {
    return this.busy
  }
}

export function makeAdapter(id: ProviderId, cfg: ProviderConfig, modelRoot: string, outRoot: string): ProviderAdapter {
  if (id === PROVIDER_TELA) return new TelaAdapter(cfg, modelRoot, outRoot)
  if (id === PROVIDER_COMFYUI) return new ComfyUiAdapter(cfg, modelRoot, outRoot)
  throw new Error(`未知 provider：${id}`)
}

/**
 * 适配器按 provider 共享一份（2026-12-14 实机事故）：tela CLI 的进程跟踪表是**实例字段**，
 * 每请求新建适配器 = submit 与 poll 落在两个实例上，poll 必报 provider_job_not_found。
 * 配置变了才重建 —— 设置热生效口径不变。探测腿（health.ts）与提交 / 轮询腿共用这一份缓存：
 * 单腿探测只此一份实现，不再抄第二份。
 */
const adapterCache = new Map<string, { cfgKey: string; adapter: ProviderAdapter }>()

export function cachedAdapter(id: ProviderId, cfg: ProviderConfig, modelRoot: string, outRoot: string): ProviderAdapter {
  const cfgKey = JSON.stringify(cfg)
  const hit = adapterCache.get(id)
  if (hit && hit.cfgKey === cfgKey) return hit.adapter
  const adapter = makeAdapter(id, cfg, modelRoot, outRoot)
  adapterCache.set(id, { cfgKey, adapter })
  return adapter
}

/** 测试钩子：清适配器缓存（换数据根 / 换配置后不留旧实例）。 */
export function clearAdapterCache(): void {
  adapterCache.clear()
}

/**
 * 旧名兼容（2026-12-16 统一改名 inhouse → neolab）：落盘旧值（任务行 provider 列、
 * 请求体 provider 字段、gen-memory 存档）显式认回 `neolab`，不静默 —— 认回是唯一出口，
 * 认不出的照旧给 null（调用方落缺省或显式拒）。
 */
export const LEGACY_PROVIDER_ALIASES: Record<string, ProviderId> = { inhouse: PROVIDER_NEOLAB }

export function normalizeProviderId(value: unknown): ProviderId | null {
  const text = String(value ?? '').trim()
  if (!text) return null
  const legacy = LEGACY_PROVIDER_ALIASES[text]
  if (legacy) return legacy
  return (PROVIDERS as readonly string[]).includes(text) ? (text as ProviderId) : null
}

/** 任务卡 provider 列：缺省 neolab（历史行没这枚 = neolab，不编新值；旧名 inhouse 显式认回）。 */
export function providerOf(row: Record<string, unknown> | null | undefined): string {
  return normalizeProviderId(row?.provider) ?? PROVIDER_NEOLAB
}