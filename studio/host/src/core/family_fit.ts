/**
 * 「本机跑得动吗」的判据（引导里的 fit 徽标）：预估（family_ram）× 读数（sysinfo）→ 四态。
 *
 * 纯函数：读数由调用方注入（路由拿 sysinfo、测试直接给数）——
 * 池化判据先例在 llm_window.ts：`vramFree + hostFree >= need`（权重可拆驻显存与内存）。
 * 引擎没起 / 家族认不出 / 读数读不出 = `unknown`：明账不猜，不静默降级。
 * Windows 上 nvidia-smi 兜底读数虚高（根 AGENTS 口径）：fit 只作引导参考，执行权在引擎。
 */
import type { FamilyRamEstimate } from './family_ram.ts'

export type FitVerdictKind = 'fits' | 'may_run_slower' | "won't_fit" | 'unknown'

export interface FitVerdict {
  /** 要装载的文件大小和（MiB）；预估不出给 null */
  need_mib: number | null
  verdict: FitVerdictKind
  /** 口径明账：family_ram 的 basis / 读数缺席的原因 */
  basis: string
}

/**
 * - 预估 null（引擎没起 / 家族认不出 / 清单读不到）→ `unknown`；
 * - 显存或内存空闲读不出 → `unknown`（拿 0 冒充读数就是猜）；
 * - 池化（显存空闲 + 内存空闲）不够 fileSum → `won't_fit`；
 * - 权重（fileSum）超显存空闲但池化够 → `may_run_slower`（要卸内存 / 分页才装得下）；
 * - 权重进得下显存空闲 → `fits`（最小的那家就该是最顺的那家）。
 */
export function fitVerdict(
  est: FamilyRamEstimate | null, vramFreeMib: number | null, hostFreeMib: number | null,
): FitVerdict {
  if (est === null) return { need_mib: null, verdict: 'unknown', basis: 'engine-unavailable' }
  if (vramFreeMib === null || hostFreeMib === null) {
    return { need_mib: est.fileSumMib, verdict: 'unknown', basis: 'readings-unavailable' }
  }
  const need = est.fileSumMib ?? est.residentMib
  const pooled = vramFreeMib + hostFreeMib
  if (pooled < need) return { need_mib: need, verdict: "won't_fit", basis: est.basis }
  if (need > vramFreeMib) return { need_mib: need, verdict: 'may_run_slower', basis: est.basis }
  return { need_mib: need, verdict: 'fits', basis: est.basis }
}