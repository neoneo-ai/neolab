/**
 * connections.ts — 连线层（源 studio/web/studio/pages/canvas/connections.js 移植）。
 *
 * 贝塞尔路径画进世界层那张 svg，加上拉线中的虚线与候选节点高亮。
 * 命中靠那条透明宽描边（.ns-canvas-line-hit），细的那条只负责看得见。
 * 世界坐标直接落在 path 上，缩放靠世界层的 transform —— 描边宽度要除以 k 才在屏幕上一样粗，
 * 这一位交给 styles.css 的 vector-effect: non-scaling-stroke，线宽在 CSS 里一份。
 */
import { activeConnectionPathD, connectionPathD } from "../../lib/canvas-geometry";
import type { CanvasCtx } from "./context";

const SVG_NS = "http://www.w3.org/2000/svg";

function $svg(tag: string, opts: Record<string, string> = {}): SVGElement {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(opts)) node.setAttribute(key, value);
  return node;
}

/** 连线画进世界层那一张 svg：端点不在表上的连线画不出路径，直接跳过 */
export function renderConnections(ctx: CanvasCtx, selectedConnectionId = ""): void {
  const byId = new Map(ctx.state.nodes.map((node) => [node.id, node]));
  const paths: SVGElement[] = [];
  for (const conn of ctx.state.connections) {
    const from = byId.get(conn.fromNodeId), to = byId.get(conn.toNodeId);
    if (!from || !to) continue;
    const d = connectionPathD(from, to);
    // 一条透明宽描边负责命中（上游 16px 透明描边同一形状），细的那条只画线
    paths.push($svg("path", { d, class: "ns-canvas-line-hit", "data-connection-id": conn.id }));
    paths.push($svg("path", {
      d,
      class: "ns-canvas-line" + (conn.id === selectedConnectionId ? " ns-canvas-line-on" : ""),
      "data-connection-id": conn.id,
    }));
  }
  // 重画 = 整层换掉：只把常驻那一根虚线留在第一格，旧连线那一套必须摘干净。
  // 「留下所有非 active 的孩子」等于每重画一次就多一整套 path —— 拖动每帧都要重画一次连线，
  // 拖一次节点就叠出几十套线，屏幕上刷成一把扫帚（2026-11-27 实测）
  ctx.svg.replaceChildren(ensureActivePath(ctx), ...paths);
}

/** 拉线中的那一条虚线 + 候选节点高亮：connecting 是手势层那份拉线状态（handle / mouseWorld / targetId） */
export interface ConnectingState {
  handle: { handleType: "source" | "target"; side?: "left" | "top" | "right" | "bottom"; nodeId: string };
  mouseWorld: { x: number; y: number };
  targetId: string | null;
}

export function renderActiveConnection(ctx: CanvasCtx, connecting: ConnectingState | null): void {
  const active = activePath(ctx);
  if (!connecting) {
    active.setAttribute("d", "");
    for (const nodeEl of Array.from(ctx.nodeLayer.children) as HTMLElement[]) {
      nodeEl.classList.remove("ns-canvas-node-drop");
    }
    return;
  }
  const node = ctx.state.nodes.find((n) => n.id === connecting.handle.nodeId) || null;
  const target = connecting.targetId ? ctx.state.nodes.find((n) => n.id === connecting.targetId) : null;
  active.setAttribute("d", activeConnectionPathD(node, connecting.handle, connecting.mouseWorld, target || null));
  for (const nodeEl of Array.from(ctx.nodeLayer.children) as HTMLElement[]) {
    nodeEl.classList.toggle("ns-canvas-node-drop", nodeEl.dataset.nodeId === connecting.targetId);
  }
}

/** 拉线虚线那一根 path：常驻在 svg 第一格，重画连线时不动它 */
export function ensureActivePath(ctx: CanvasCtx): SVGElement {
  const existing = ctx.svg.querySelector("[data-keep='active']");
  if (existing) return existing as SVGElement;
  const node = $svg("path", { class: "ns-canvas-active-line", "data-keep": "active", d: "" });
  ctx.svg.insertBefore(node, ctx.svg.firstChild);
  return node;
}

function activePath(ctx: CanvasCtx): SVGElement {
  return ensureActivePath(ctx);
}
