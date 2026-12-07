/**
 * canvas-handoff.ts — 结果板 → 画布的那一条交接（源 `gen-utils.openCanvasPlace` + `canvas/page.js placeItems`）。
 *
 * 出图 / 出片页生成完的那一批要一次铺进画布：一次几十张，逐张鼠标落点铺不开（上游 ComfyUI 只有逐个落点），
 * 这一发要的是「主图排最前 + 不重叠网格 + 画面自己拉回来」。交接槽与提示词那条同一套（`lib/prompts-view.ts`）：
 * 存一次 → 切页 → 画布页起手取走，取走即清，配 TTL 防「昨天的点今天冒出来」。
 *
 * 画布节点里存的是媒体坐标（`output/<日期>/<文件>.png` 这一族，见 canvas-store 的 resolveAssetId），
 * 交接槽里带的就得是同一份坐标 —— 把 `artifactUrl` 那条 http 直链写进节点，换台机器就是满画布破图。
 */
import { placeGrid } from "./canvas-geometry";
import type { NodeBox, Vec } from "./canvas-geometry";

export type HandoffKind = "image" | "video";

/** 一批交接里的那一份：path 是媒体坐标，hero 是「这一发的主图」（画布上排最前、当生成参考的主图） */
export interface HandoffItem { path: string; kind?: HandoffKind; hero?: boolean }

/** 交接槽的保质期：切页要过 main.ts 重渲染，正常一眨眼就取走；过期还留着就是「昨天的点今天冒出来」 */
export const HANDOFF_TTL_MS = 5 * 60 * 1000;

/** 一次交接最多收多少张：一次跑几十张的批量已经到顶，再多就是画布文件与撤销栈的自杀式保存 */
export const HANDOFF_MAX = 64;

let handoff: { items: HandoffItem[]; at: number } | null = null;

/** 排布顺序：主图排最前（源 placeItems 的 hero 排序；sort 稳定，其余按交过来的顺序） */
export function orderHandoff(items: HandoffItem[]): HandoffItem[] {
  return [...(items || [])].sort((a, b) => Number(b?.hero === true) - Number(a?.hero === true));
}

/** 存一次交接：空 path 的那几份收掉，空表不存（点了个没出图的那一发不该让画布页起手弹一句「已摆到画布」）。
 *  返回真正收下的那一份 —— 调用方拿它判「这一发到底存没存进去」 */
export function setCanvasHandoff(items: HandoffItem[]): HandoffItem[] {
  const list = (items || []).filter((it) => String(it?.path || "").trim());
  if (!list.length) return [];
  const kept = list.slice(0, HANDOFF_MAX);
  handoff = { items: kept, at: Date.now() };
  return kept;
}

/** 画布页起手取走：取走即清；过期给空表（画布页不认昨天的那一发） */
export function takeCanvasHandoff(now = Date.now()): HandoffItem[] {
  const got = handoff;
  if (!got) return [];
  handoff = null;
  if (now - got.at > HANDOFF_TTL_MS) return [];
  return got.items;
}

/** 判据与调试用的只读一眼：不动槽 */
export function peekCanvasHandoff(): HandoffItem[] {
  return handoff ? handoff.items : [];
}

export function clearCanvasHandoff(): void {
  handoff = null;
}

/** 落点（源 placeItems）：起点在视口中心往左一整格，逐张 placeGrid 避开已有节点。
 *  往左偏一整格是源端口径 —— 一次几十张往右下方铺开，指针那一格留给「正在看的那一张」；
 *  图与片各自的框不同（图片 340×360 / 视频输入 340×360 / 音频 340×104），网格步长按各自那一档算 */
export function handoffPositions(
  items: HandoffItem[],
  nodes: NodeBox[],
  center: Vec,
  specFor: (kind: HandoffKind) => { width: number; height: number },
): { item: HandoffItem; at: Vec }[] {
  const pool: NodeBox[] = [...nodes];
  const out: { item: HandoffItem; at: Vec }[] = [];
  for (const item of orderHandoff(items)) {
    const kind: HandoffKind = item.kind === "video" ? "video" : "image";
    const spec = specFor(kind);
    const start = { x: center.x - spec.width, y: center.y - spec.height / 2 };
    const at = placeGrid(pool, spec, start);
    pool.push({ id: `handoff-${out.length}`, position: at, width: spec.width, height: spec.height });
    out.push({ item, at });
  }
  return out;
}
