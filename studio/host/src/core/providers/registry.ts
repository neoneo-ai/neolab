/** 闸与注册表：同卡不并发政策位 + 家名 → 适配器映射。 */
import {
  ProviderBusy, PROVIDER_INHOUSE, PROVIDER_COMFYUI, PROVIDER_TELA, PROVIDERS,
  type ProviderAdapter, type ProviderId,
} from './types.ts'
import type { ProviderConfig } from './config.ts'
import { TelaAdapter } from './tela.ts'
import { ComfyUiAdapter } from './comfyui.ts'

/** 同卡不并发两 provider 重作业（政策位，显式拒；inhouse 不参与）。 */
export class ProviderGate {
  private busy = false

  acquire(provider: ProviderId): void {
    if (provider === PROVIDER_INHOUSE) return
    if (this.busy) {
      throw new ProviderBusy(
        `外部 provider 已在跑作业（${provider} 提交被拒）：同卡不并发两 provider 重作业，等上一发落地再提交`,
      )
    }
    this.busy = true
  }

  release(provider: ProviderId): void {
    if (provider !== PROVIDER_INHOUSE && this.busy) this.busy = false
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

/** 任务卡 provider 列：缺省 inhouse（历史行没这枚 = inhouse，不编新值）。 */
export function providerOf(row: Record<string, unknown> | null | undefined): string {
  const value = String(row?.provider ?? '').trim()
  return PROVIDERS.includes(value as ProviderId) ? value : PROVIDER_INHOUSE
}