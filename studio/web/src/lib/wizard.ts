/* ============ 向导判据层：缺口 → 批量取件 → 预装载探针 ============
 * 2026-12-19 起开机向导页并入生成预设引导页（lib/preset-guide.ts）：这一层是它吃纯判据的出处。
 *  - 取件复用 model-hub 的队列（一键补缺 = hub/start_batch 那一发）；
 *  - 就绪判据复用 model-gaps 的清单（items 里还有 !present 的就绪不了）；
 *  - 装载走 /engine/session/load（preload 代理），引擎把权重读进显存才算就绪。
 * 这个文件只放纯判据（尺寸算术 / 批量集合 / 轮询开关），页面只画与接线。
 */
import type { HubState, Manifest, ModelGaps } from "../engine";
import { batchBusy, batchItems, shouldPoll } from "./model-hub";

/** 探针像素下限：再小学不到东西（16 下采样 × 2 patch = 32 是理论下限，但 32px 的
 *  图出出来的潜变量只有 2×2 格，一次前向什么都测不出来 —— 512 起步才像「跑通」。 */
export const PROBE_FLOOR = 512;

/** 探针尺寸（像素）：必须同时被 align 与 spatial_down×patch 整除，否则引擎侧
 *  潜变量对不齐，探针就白跑。公式与引擎 grid() 同一判法，不猜。 */
export function probeSizeOf(family: Manifest["families"][string] | null | undefined): { width: number; height: number } {
  const latent = family?.latent;
  const align = Number(latent?.align ?? 0) || 32;
  const patch = Number(latent?.patch ?? 0) || 1;
  const down = Number(latent?.spatial_down ?? 0) || 16;
  const unit = Math.max(align, down * patch);          // 两轴都要是它的倍数
  const side = Math.max(PROBE_FLOOR, Math.ceil(PROBE_FLOOR / unit) * unit);
  return { width: side, height: side };
}

/** 家族表里认得的给 id；认不得（清单缺失 / 拼错）给空串，向导好显示「未选」。 */
export function familyOf(id: string, manifest: Manifest | null): string {
  const key = String(id || "");
  return manifest && manifest.families[key] ? key : "";
}

/** 一键补缺要排进队列的 item id：
 *  缺的（!present）且有精确源（非整仓浏览）的才进 —— 整仓浏览条目要先进仓库挑文件，
 *  与模型库面板「批量补缺」同一判据（lib/model-hub.batchItems），不另立。
 *  给了 hub 状态时再扣掉已在跑 / 在队 / 校验中的（撞 queue_full 是骗人）。 */
export function batchIdsOf(gaps: ModelGaps | null, hub?: HubState | null): string[] {
  const base = batchItems(gaps, hub ?? null).map((i) => i.id);
  return base;
}

/** 轮询开关与批量忙闲：直接转发 model-hub —— 判据只有一份，页面不许自己再写一遍。 */
export const shouldPollHub = shouldPoll;
export const batchBusyOf = batchBusy;