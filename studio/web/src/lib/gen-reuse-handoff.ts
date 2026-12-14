/**
 * gen-reuse-handoff.ts — 素材库那发「复用参数」到生成页的交接槽。
 *
 * 与提示词交接（prompts-view）同一副形态：槽存模块里、取走即清、带 TTL 防
 * 「昨天的点今天冒出来」。不走 URL：坐标虽短，但「跳到那一页」本身就是意图的
 * 全部，塞 hash 会留一条历史与地址栏的尾巴。
 *
 * 槽里**只存坐标与页型**，不存参数：生成页拿着坐标自己去拉出处
 * （result-actions.reuseParams → 宿主 /studio/media/provenance），数据没有第二份，
 * 交接槽也就没有过期内容之说 —— 过期的是「这一发还要不要」。
 */
export type GenReuseKind = "image" | "video";

export interface GenReuseHandoff {
  /** 媒体 id（`output/…` / `gallery/…` / `input/…` / `d-…/…`）：出处不限根 */
  id: string;
  kind: GenReuseKind;
  at: number;
}

/** 与提示词交接同一窗（prompts-view.HANDOFF_TTL_MS） */
const HANDOFF_TTL_MS = 120000;

let slot: GenReuseHandoff | null = null;

/** 存一次：空坐标不存（认不出的坐标交过去也是一发 404，不如不交）。 */
export function setGenReuseHandoff(id: string, kind: GenReuseKind): boolean {
  const value = String(id || "").trim();
  if (!value) return false;
  slot = { id: value, kind, at: Date.now() };
  return true;
}

/** 取走属于这一页的那一发：页型对不上、过期了、没有都返回 null（对不上的那份留着给它的页）。 */
export function takeGenReuseHandoff(kind: GenReuseKind, now = Date.now()): GenReuseHandoff | null {
  const got = slot;
  if (!got) return null;
  if (got.kind !== kind) return null;
  slot = null;
  if (now - got.at > HANDOFF_TTL_MS) return null;
  return got;
}

/** 判据与调试用的只读一眼：不动槽。 */
export function peekGenReuseHandoff(): GenReuseHandoff | null {
  return slot;
}

export function clearGenReuseHandoff(): void {
  slot = null;
}