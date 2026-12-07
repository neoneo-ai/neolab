/**
 * context.ts — 画布页的共享上下文（类型与常量）。
 *
 * 页面（page.ts）持有 state 与那一叠 DOM，节点卡面 / 连线层 / 手势层 / 运行链四个模块
 * 都从这一份上下文读写。类型单独一件是为了避开循环 import：page 装 nodes / interactions / gen，
 * 三个模块只认 context 的形状，不回头 import page。
 */
import type { Caps } from "../../engine";
import type { Viewport } from "../../lib/canvas-geometry";
import type { CanvasNode, CanvasNodeMeta, CanvasState, History } from "../../lib/canvas-store";
import type { ConnectionRow, Vec } from "../../lib/canvas-geometry";

export interface CanvasCtx {
  /* ---- 画面 ---- */
  /** 视口容器：屏幕坐标基准（getBoundingClientRect 从这一层取） */
  stage: HTMLElement;
  /** 世界层：transform: translate(x,y) scale(k) */
  world: HTMLElement;
  nodeLayer: HTMLElement;
  svg: SVGSVGElement;
  /** 空画布提示（.ns-canvas-hint）：铺上第一张就收 */
  hint: HTMLElement;
  status: HTMLElement;
  saveState: HTMLElement;

  /* ---- 数据 ---- */
  state: CanvasState;
  selection: Set<string>;
  history: History;
  nodeEls: Map<string, HTMLElement>;
  caps: Caps | null;
  /** 离线锁：锁住时平移照常，拖节点 / 缩放 / 编辑 / 加节点全停 */
  locked: boolean;

  /* ---- 动作 ---- */
  setViewport(v: Viewport): void;
  applyViewport(): void;
  /** 记一份栈前快照（落笔之前喊一声） */
  pushHistory(): void;
  /** 节点与连线换完之后的统一收尾：重画 + 标脏 + 上限上屏 */
  commit(): void;
  markDirty(): void;
  setStatus(text: string): void;
  toast(text: string): void;
  select(ids: string[], additive?: boolean): void;
  renderAll(): void;
  renderNodes(): void;
  /** 只改一台节点卡上的那一行状态文字（进度每来一格走这一条，不整层重画）：节点不在层里给 false */
  updateGenStatus(nodeId: string): boolean;
  renderConnections(): void;
  addNode(type: string, at: Vec, meta?: CanvasNodeMeta): CanvasNode | null;
  openAddMenu(at: { world: Vec; screen: Vec; anchor?: HTMLElement }): void;
  removeIds(ids: string[]): void;
  duplicateSelected(): void;
  undo(): void;
  redo(): void;
  fitView(): void;
  setBackground(mode: string): void;
  /** 运行链入口（gen.ts 挂上来） */
  runNode(node: CanvasNode): void;
  /** 切画布 / 卸页：停掉在跑的结果流，结果不写旧画布 */
  detachRuns(): void;
  /** 离线锁复探：health 抛 service_unreachable 才算离线 */
  refreshLock(): Promise<boolean>;
  /** 素材库选一张（nodes.ts 的「取用素材」与菜单里 act:material 共用） */
  pickMaterial(accept: "image" | "video" | "audio", onPick: (path: string, kind: string) => void): void;
  /** 拖放落点：本地文件走 studio.canvasUpload */
  uploadFile(file: File): Promise<{ filename: string; subfolder: string; path: string }>;
  /** 素材坐标归一（预览用）：节点里存的绝对路径 / 裸文件名 / 坐标都换成媒体 id */
  resolveAsset(raw: string): string;
  /** 素材坐标 → 磁盘路径（引擎只吃磁盘路径，见 docs/engine_gaps.md:17） */
  resolveDisk(raw: string): string;
}

export type { CanvasNode, CanvasNodeMeta, CanvasState, ConnectionRow, Vec, Viewport };
