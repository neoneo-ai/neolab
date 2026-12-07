/**
 * interactions.ts — 画布手势层（源 studio/web/studio/pages/canvas/interactions.js 移植）。
 *
 * 平移 / 缩放 / 拖节点 / 尺寸柄 / 框选 / 拉线 / 删除与方向键 nudge，以及素材与本地文件的拖放落点。
 * 手势状态（pan / drag / marquee / resizing / connecting / spaceDown）留在这一个闭包里，
 * 画布内容本身是页面的：一律经 host 读、经 host 交下来的回调写，改完由页面重画。
 *
 * 离线锁（locked()）在这一层落：锁住时平移照常，拖节点 / 缩放 / 尺寸柄 / 拉线 / 框选 /
 * 加节点 / 删除 / nudge / 粘贴全停 —— 只读浏览不受影响。
 */
import { t } from "../../lib/i18n";
import {
  canvasToScreen, getConnectionDropTarget, marqueeSelect, panViewport, resizeNode, screenToCanvas, zoomViewportAt,
} from "../../lib/canvas-geometry";
import type { Vec, Viewport } from "../../lib/canvas-geometry";
import { faceFor } from "../../lib/canvas-store";
import type { CanvasNode, CanvasState } from "../../lib/canvas-store";
import type { ConnectingState } from "./connections";

const NUDGE = 8, NUDGE_BIG = 40;
/** 铺满整张卡的那两片内容面（正文框与视频）：起手交浏览器选字与翻播放，拖过这一截才算拖节点 */
const CONTENT_DRAG_GATE = 8;
/** 浏览器在 video 上自绘的那一条播控（进度条 / 音量 / 全屏）有多高 */
const NATIVE_MEDIA_BAR_PX = 36;
/** 空白起手拖过这一截才算框选 / 平移，没拖过就是点空白（点空白要收走选中） */
const CLICK_GATE = 3;
/** 节点那四键：光标在正文里时按了要说一句怎么走回节点 */
const CLIP_NODE_KEYS = new Set(["c", "v", "x", "a"]);
/** 素材卡片的自定义拖放载荷（素材卡写这一份，认不出时回退 text/plain） */
const NEO_GALLERY_MIME = "application/x-neo-gallery";

/** 光标坐在画布的哪一格可写里：节点上的正文框、数框与下拉。这一位决定「这一按要把焦点交出去」
 *  与「键盘那一套要让给浏览器」 */
const CARET_SELECTOR = ".ns-canvas-node textarea, .ns-canvas-node input, .ns-canvas-node select";
const CARET_IN_BODY = () => Boolean(document.activeElement?.closest?.(CARET_SELECTOR));
/** 一条连线是两个 path（宽命中描边 + 可见细线），点哪一条都算点这条线 */
const LINE_SELECTOR = ".ns-canvas-line, .ns-canvas-line-hit";
/** 节点上真正吃这一按的控件：浮出栏的动作钮与取素材钮、生成卡上的胶囊 / 按钮 / 数框、卡上的下拉、
 *  视频那一段片 —— 起手交浏览器发 click，按下去是选中这张节点。
 *  参数胶囊是一副壳（label / button 里藏着 select），壳上也得吃这一按：不然点在胶囊上先起了拖动，
 *  下拉与面板都开不出来 */
const NODE_CTL_SELECTOR = ".ns-canvas-node-act, .ns-canvas-node-pick, .ns-canvas-node-video-el, "
  + ".ns-canvas-node-audio-el, .ns-canvas-gen-btn, .ns-canvas-gen-ctl input, .ns-canvas-gen-ctl select, "
  + ".ns-canvas-gen-ctl .ns-chip, .ns-canvas-gen-ctl .ns-chip-btn, .ns-canvas-node select";

export interface DropPayload {
  files: File[];
  picked: { filename: string; subfolder: string } | null;
  at: Vec;
  nodeId: string | null;
}

/** 页面交下来的读写面：手势层不持有任何画布内容 */
export interface InteractionHost {
  state(): CanvasState;
  isPageActive(): boolean;
  /** 离线锁：锁住时只读浏览照常，改动全停 */
  locked(): boolean;
  setViewport(v: Viewport): void;
  selection(): Set<string>;
  setSelection(ids: string[], connectionId?: string | null): void;
  /** 落笔之前记一份栈前快照 */
  beginEdit(): void;
  setNodePositions(list: [string, Vec][]): void;
  applyResize(id: string, out: { width: number; height: number; x: number; y: number }): void;
  connect(fromNodeId: string, toNodeId: string): void;
  markDirty(): void;
  toast(text: string): void;
  paintActive(connecting: ConnectingState | null): void;
  openAddMenu(at: { world: Vec; screen: Vec }): void;
  dropMedia(payload: DropPayload): void;
  centerWorld(): Vec;
  undo(): void;
  redo(): void;
  duplicateSelection(): void;
  copySelection(): void;
  pasteClipboard(): void;
  cutSelection(): void;
  selectAll(): void;
  deleteSelection(): void;
  moveSelected(ids: string[], dx: number, dy: number): void;
  world: HTMLElement;
}

interface PanState { startX: number; startY: number; viewport: Viewport; blank?: boolean; moved?: boolean }
interface DragState { startX: number; startY: number; moved: boolean; gate: number; initial: Map<string, Vec> }
interface MarqueeState {
  startWorldX: number; startWorldY: number; currentWorldX: number; currentWorldY: number;
  startX: number; startY: number; moved: boolean; additive: boolean; base: string[];
}
interface ResizeState {
  nodeId: string; nodeEl: HTMLElement; corner: string; startX: number; startY: number;
  pushed: boolean; startNode: CanvasNode; keepRatio: boolean;
}
interface ConnectState extends ConnectingState { isNearNode: boolean; linkEl: HTMLElement }


/** 把手势挂到舞台上：stage 是那一页的舞台元素，host 是页面交下来的读写面。回卸页用的解绑函数 */
export function attachCanvasInteractions(stage: HTMLElement, host: InteractionHost): () => void {
  let pan: PanState | null = null, drag: DragState | null = null, marquee: MarqueeState | null = null;
  let resizing: ResizeState | null = null, connecting: ConnectState | null = null;
  let spaceDown = false;
  // 拖放落点的两份状态挂在闭包起手这一段：函数声明会提升，let 不会 —— 挂在下面那个 return 之后
  // 就是永远不执行的语句，dragover / drop 里一碰就是 "Cannot access ... before initialization"，
  // 整发拖放在浏览器里被全局异常闸兜成一句 toast，画布看着就是「拖放没支持」
  let dropHalo: HTMLElement | null = null;
  let lastDragPoint: { x: number; y: number; nodeEl: HTMLElement | null } | null = null;

  const state = () => host.state();
  const worldPoint = (clientX: number, clientY: number) =>
    screenToCanvas(state().viewport, clientX, clientY, stage.getBoundingClientRect());

  const wheel = (e: WheelEvent) => {
    if (!host.isPageActive() || host.locked()) return;
    if ((e.target as HTMLElement | null)?.closest?.(".ns-canvas-node textarea, .ns-canvas-node input, "
      + ".ns-canvas-node select, .ns-canvas-node video, .ns-canvas-node audio")) return;
    e.preventDefault();
    const rect = stage.getBoundingClientRect();
    host.setViewport(zoomViewportAt(state().viewport, e.clientX - rect.left, e.clientY - rect.top, e.deltaY));
  };
  const pointerdown = (e: PointerEvent) => onPointerDown(e);
  const dblclick = (e: MouseEvent) => onDoubleClick(e);
  const dragover = (e: DragEvent) => {
    if (!host.isPageActive()) return;
    // 本地文件不吃离线锁：拖放是文件操作，上传走应用自己那条路由，不吃内核队列（dropMedia 同一口径）。
    // 锁住时这一发也得 preventDefault —— 不接 dragover，浏览器就不发 drop，
    // 从资源管理器拖一张图进画布就是「没支持」这一句。素材卡片那条是画布写侧，锁住时照旧不接。
    const local = hasLocalFiles(e);
    if (!local && (host.locked() || !galleryPayload(e))) return;
    e.preventDefault();
    if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
    // 从资源管理器拖进来时这一发的坐标是系统拖放循环给的，Chromium / WebView2 在原生文件拖放上
    // 会交出 (0,0)（crbug 那一条老问题）：把这一发的指针位置与指针下那枚节点留着，drop 那一发
    // 不带坐标时用它。坐标没带就不要存，存了一枚假节点比没有更坏
    if (e.clientX || e.clientY) lastDragPoint = { x: e.clientX, y: e.clientY, nodeEl: dropTargetNode(e) };
    paintDropHalo(dropTargetNode(e));
  };
  // dragenter 也要 preventDefault：Chromium 只靠 dragover 就放行，WebKit / Safari 那一派
  // 两发都要接住才给 drop（MDN：dragenter 与 dragover 都得拦）。多接这一发不亏
  const dragenter = (e: DragEvent) => {
    if (!host.isPageActive()) return;
    if (hasLocalFiles(e) || (!host.locked() && galleryPayload(e))) e.preventDefault();
  };
  const dragleave = (e: DragEvent) => { if (!stage.contains(e.relatedTarget as Node)) paintDropHalo(null); };
  const drop = (e: DragEvent) => onDrop(e);
  // 拖动与拉线要跑到容器外还在跟手，收笔统一交给 window（上游同一形状）
  const pointermove = (e: PointerEvent) => onPointerMove(e);
  const pointerup = () => onPointerUp();
  // 收笔不止 pointerup 这一条：浏览器把这一发接走（正文里拖出文本、触屏那一按被系统手势拿走）只发
  // pointercancel，桌面窗口拖到一半失焦只发 blur。这两发不来，drag 就挂在窗口上跟着光栅跑，
  // 舞台与节点上那几层 pointer-events: none 也留在身上，整张画布从此按不动任何东西
  const pointercancel = () => onPointerUp();
  const blur = () => abortGestures();
  const dragstart = () => onDragStart();
  const keydown = (e: KeyboardEvent) => onKeyDown(e);
  const keyup = (e: KeyboardEvent) => { if (e.code === "Space") spaceDown = false; };

  stage.addEventListener("wheel", wheel, { passive: false });
  stage.addEventListener("pointerdown", pointerdown);
  stage.addEventListener("dblclick", dblclick);
  stage.addEventListener("dragenter", dragenter);
  stage.addEventListener("dragover", dragover);
  stage.addEventListener("dragleave", dragleave);
  stage.addEventListener("drop", drop);
  window.addEventListener("pointermove", pointermove);
  window.addEventListener("pointerup", pointerup);
  window.addEventListener("pointercancel", pointercancel);
  window.addEventListener("blur", blur);
  document.addEventListener("dragstart", dragstart, true);
  // 键盘手势挂在 window 的 capture 相位：装配层 initClipboardKeys 在 document 的 capture 上把
  // Ctrl+C/V/X/A/Z/Y 用 stopImmediatePropagation 摘走，挂在 window 冒泡相位的这条排在那之后，
  // 事件一路到不了这儿 —— 画布的撤销与剪贴板键按下去没反应就是这条
  window.addEventListener("keydown", keydown, true);
  window.addEventListener("keyup", keyup);

  return () => {
    stage.removeEventListener("wheel", wheel);
    stage.removeEventListener("pointerdown", pointerdown);
    stage.removeEventListener("dblclick", dblclick);
    stage.removeEventListener("dragenter", dragenter);
    stage.removeEventListener("dragover", dragover);
    stage.removeEventListener("dragleave", dragleave);
    stage.removeEventListener("drop", drop);
    window.removeEventListener("pointermove", pointermove);
    window.removeEventListener("pointerup", pointerup);
    window.removeEventListener("pointercancel", pointercancel);
    window.removeEventListener("blur", blur);
    document.removeEventListener("dragstart", dragstart, true);
    window.removeEventListener("keydown", keydown, true);
    window.removeEventListener("keyup", keyup);
  };

  function onPointerDown(e: PointerEvent) {
    if (!host.isPageActive()) return;
    const ids = host.selection();
    const isBackground = !(e.target as HTMLElement).closest?.(".ns-canvas-node, " + LINE_SELECTOR);
    const locked = host.locked();
    // 中键直接平移；空格是临时抓手（ComfyUI 口径：空白那一拖默认就是拖动画面）。离线锁下平移照常
    if (e.button === 1 || (spaceDown && isBackground)) {
      e.preventDefault();
      pan = { startX: e.clientX, startY: e.clientY, viewport: { ...state().viewport } };
      stage.classList.add("ns-canvas-grabbing");
      return;
    }
    if (e.button !== 0) return;
    // 节点头上的动作钮与生成卡上的胶囊 / 按钮 / 数框交浏览器发 click：起手不拖、也不 preventDefault
    // （拦了 pointerdown 就没有 click 了）。生成卡整张铺的都是控件，按完不选就看不出按的是哪一张
    const ctlEl = (e.target as HTMLElement).closest?.(NODE_CTL_SELECTOR) as HTMLElement | null;
    if (ctlEl) {
      const ctlNodeEl = ctlEl.closest(".ns-canvas-node") as HTMLElement | null;
      if (!ctlNodeEl) return;
      selectNode(ctlNodeEl.dataset.nodeId || "", e);
      // 视频整张是那一段片，点一下是浏览器在翻播放：起手照拖这一张节点，没拖过那一截就把这一发整个交回浏览器。
      // 底部那一条是浏览器自绘的播控（拖进度条是 seek），那一发起手不拖节点，不然 seek 一刀把整张卡搬走
      if (ctlEl.classList.contains("ns-canvas-node-video-el") && !locked
        && !onNativeMediaBar(e, ctlNodeEl.dataset.nodeId || "")) {
        startNodeDrag(e, CONTENT_DRAG_GATE);
      }
      return;
    }
    const handleEl = (e.target as HTMLElement).closest?.(".ns-canvas-handle") as HTMLElement | null;
    if (handleEl) {
      if (locked) return;
      const sourceEl = handleEl.closest(".ns-canvas-node") as HTMLElement;
      const nodeId = sourceEl.dataset.nodeId || "";
      // side 是这一枚接线点在节点的哪一面：拉线中的虚线与落点锚都从那一面出发
      connecting = {
        handle: {
          handleType: (handleEl.dataset.handle || "source") as "source" | "target",
          side: (handleEl.dataset.side || "right") as "left" | "top" | "right" | "bottom",
          nodeId,
        },
        mouseWorld: worldPoint(e.clientX, e.clientY), targetId: null, isNearNode: false, linkEl: sourceEl,
      };
      // 起手这一张挂 ns-canvas-node-linking：四枚接线点亮着（style.css），节点里的正文与图片让位
      sourceEl.classList.add("ns-canvas-node-linking");
      e.preventDefault();
      host.paintActive(connecting);
      return;
    }
    const cornerEl = (e.target as HTMLElement).closest?.(".ns-canvas-resize") as HTMLElement | null;
    if (cornerEl) {
      if (locked) return;
      const cornerNodeEl = cornerEl.closest(".ns-canvas-node") as HTMLElement;
      const node = state().nodes.find((n) => n.id === cornerNodeEl.dataset.nodeId);
      if (!node) return;
      resizing = {
        nodeId: node.id,
        nodeEl: cornerNodeEl,
        corner: cornerEl.dataset.corner || "bottom-right",
        startX: e.clientX, startY: e.clientY,
        pushed: false,
        startNode: { ...node, position: { ...node.position } },
        // 图片节点锁比例（上游 keepRatio），提示词节点自由缩放
        keepRatio: node.type === "image" && node.metadata.freeResize !== true,
      };
      // 缩放中的节点挂 ns-canvas-node-resizing：里面的正文框与图片要让位，不然拖到一半焦点被文本框吃掉
      cornerNodeEl.classList.add("ns-canvas-node-resizing");
      e.preventDefault();
      return;
    }
    const nodeEl = (e.target as HTMLElement).closest?.(".ns-canvas-node") as HTMLElement | null;
    if (nodeEl) {
      // 正文框整张铺满节点：起手算选中，光标与选字留给浏览器（preventDefault 会把光标拦掉），
      // 拖过 CONTENT_DRAG_GATE 那一截才把节点挪走
      const fromText = (e.target as HTMLElement).classList.contains("ns-canvas-node-textarea");
      selectNode(nodeEl.dataset.nodeId || "", e);
      if (!locked) startNodeDrag(e, fromText ? CONTENT_DRAG_GATE : 0);
      // 光标在正文里时这一按交浏览器：焦点从正文框换走才发得出 blur，编辑才出得来
      if (!fromText && !CARET_IN_BODY() && !locked) e.preventDefault();
      return;
    }
    const lineEl = (e.target as HTMLElement).closest?.(LINE_SELECTOR) as HTMLElement | null;
    if (lineEl) {
      host.setSelection([], lineEl.dataset.connectionId || null);
      e.preventDefault();
      return;
    }
    // 触屏没有空格与 Ctrl 可按：空白那一拖留给平移，框选只给鼠标与笔
    if (e.pointerType === "touch") {
      pan = { startX: e.clientX, startY: e.clientY, viewport: { ...state().viewport } };
      stage.classList.add("ns-canvas-grabbing");
      e.preventDefault();
      return;
    }
    // 空白处起手：Ctrl / Shift 是框选（Shift 在起点那一刻的选中集上加选），其余就是平移那一拖
    // （ComfyUI 口径：默认那一拖是拖动画面，框选要按住 Ctrl）。离线锁下框选停，空白那一拖就是平移
    if (locked || (!e.ctrlKey && !e.shiftKey)) {
      pan = { startX: e.clientX, startY: e.clientY, viewport: { ...state().viewport }, blank: !locked };
      stage.classList.add("ns-canvas-grabbing");
      if (!CARET_IN_BODY()) e.preventDefault();
      return;
    }
    const world = worldPoint(e.clientX, e.clientY);
    marquee = {
      startWorldX: world.x, startWorldY: world.y, currentWorldX: world.x, currentWorldY: world.y,
      startX: e.clientX, startY: e.clientY, moved: false,
      additive: e.shiftKey, base: e.shiftKey ? [...ids] : [],
    };
    stage.classList.add("ns-canvas-marqueeing");
    if (!CARET_IN_BODY()) e.preventDefault();
  }

  /** gate 是「让给浏览器的那一截」：0 = 起手就拖；正文框与视频面上手是选字与翻播放，拖过 gate 才算拖节点 */
  function startNodeDrag(e: PointerEvent, gate = 0) {
    const ids = [...host.selection()];
    drag = {
      startX: e.clientX, startY: e.clientY, moved: false, gate,
      initial: new Map(state().nodes.filter((n) => ids.includes(n.id)).map((n) => [n.id, { ...n.position }])),
    };
    // 让位类要等真拖起来那一帧才挂（在 onPointerMove 里挂）：起手就挂的话，style.css 那条 pointer-events
    // 落在正文框与视频上，这一发的 click 就落不到它们身上 —— 点一下选字与翻播放全没了
    if (!gate) stage.classList.add("ns-canvas-dragging");
  }

  /** 落在浏览器自绘的那一条 video 播控上（进度条 / 音量 / 全屏）：这一发起手交浏览器，不拖节点。
   *  播控子控件住在 video 自己那一层里，页面只拿得到 .ns-canvas-node-video-el 这一个落点，只能按几何认那一条 ——
   *  片面的底（style.css 的 inset: 6px）往上 NATIVE_MEDIA_BAR_PX 乘当前缩放 k。走 canvasToScreen 不查
   *  getBoundingClientRect：世界层的平移与缩放本来就在 state.viewport 上，节点几何也是 */
  function onNativeMediaBar(e: PointerEvent, nodeId: string): boolean {
    const node = state().nodes.find((n) => n.id === nodeId);
    if (!node) return false;
    const viewport = state().viewport;
    const videoBottom = canvasToScreen(viewport, node.position.x,
      node.position.y + node.height - 6, stage.getBoundingClientRect()).y;
    return e.clientY > videoBottom - NATIVE_MEDIA_BAR_PX * viewport.k;
  }

  function onPointerMove(e: PointerEvent) {
    if (pan) {
      // 起手过 CLICK_GATE 那一截才算平移：点空白那一下不该被一像素的抖挪走画面
      if (!pan.moved && Math.max(Math.abs(e.clientX - pan.startX), Math.abs(e.clientY - pan.startY)) > CLICK_GATE) {
        pan.moved = true;
      }
      if (pan.moved) host.setViewport(panViewport(pan.viewport, pan.startX, pan.startY, e.clientX, e.clientY));
      return;
    }
    if (drag) {
      const sx = e.clientX - drag.startX, sy = e.clientY - drag.startY;
      // 铺满卡面的那两片（正文框 / 视频）起手交浏览器：这一截之内是选字与翻播放，不动节点
      if (drag.gate && !drag.moved && Math.max(Math.abs(sx), Math.abs(sy)) < drag.gate) return;
      // 真拖起来了才压撤销栈：点一下节点不算一次改动
      if (!drag.moved && (Math.abs(sx) > 3 || Math.abs(sy) > 3)) {
        drag.moved = true;
        host.beginEdit();
        stage.classList.add("ns-canvas-dragging");   // 到这一帧内容面才让位（含带 gate 的那两片）
        if (drag.gate) (document.activeElement as HTMLElement | null)?.blur?.();   // 拖起来了就收走光标
      }
      // 屏幕位移除以 k 才是世界位移：缩到 50% 时鼠标走 100px，节点在世界上要走 200px
      const dx = sx / state().viewport.k, dy = sy / state().viewport.k;
      // 落点一律从起手那一份快照算：每帧交的是绝对位置，帧与帧之间不累加位移
      host.setNodePositions([...drag.initial].map(([id, pos]) => [id, { x: pos.x + dx, y: pos.y + dy }]));
      return;
    }
    if (resizing) {
      if (!resizing.pushed) { resizing.pushed = true; host.beginEdit(); }
      const out = resizeNode(resizing.startNode, resizing.corner,
        (e.clientX - resizing.startX) / state().viewport.k,
        (e.clientY - resizing.startY) / state().viewport.k, resizing.keepRatio);
      host.applyResize(resizing.nodeId, out);
      return;
    }
    if (connecting) {
      const world = worldPoint(e.clientX, e.clientY);
      const drop = getConnectionDropTarget(world, state().nodes, connecting.handle, state().viewport.k);
      connecting = { ...connecting, mouseWorld: world, targetId: drop.nodeId, isNearNode: drop.isNearNode };
      host.paintActive(connecting);
      return;
    }
    if (marquee) {
      // 框起手先跟手画框，拖过那一格才动选中集：点空白那一下不该被一像素的抖清掉选中
      if (!marquee.moved && Math.max(Math.abs(e.clientX - marquee.startX),
        Math.abs(e.clientY - marquee.startY)) > CLICK_GATE) marquee.moved = true;
      const world = worldPoint(e.clientX, e.clientY);
      marquee.currentWorldX = world.x;
      marquee.currentWorldY = world.y;
      if (marquee.moved) {
        const box = {
          left: Math.min(marquee.startWorldX, world.x), top: Math.min(marquee.startWorldY, world.y),
          width: Math.abs(world.x - marquee.startWorldX), height: Math.abs(world.y - marquee.startWorldY),
        };
        host.setSelection(marqueeSelect(state().nodes, box, marquee.base), null);
      }
      paintMarquee();
    }
  }

  function onPointerUp() {
    if (pan) {
      // 空白那一拖没挪开就是点空白：收笔收走选中；中键与空格那发是抓手，从来不动选中集
      const clearSelection = pan.blank && !pan.moved;
      pan = null;
      stage.classList.remove("ns-canvas-grabbing");
      if (clearSelection) host.setSelection([], null);
    }
    if (drag) {
      if (drag.moved) host.markDirty();
      drag = null;
      stage.classList.remove("ns-canvas-dragging");
    }
    if (resizing) {
      resizing.nodeEl?.classList.remove("ns-canvas-node-resizing");
      resizing = null;
      host.markDirty();
    }
    if (connecting) {
      connecting.linkEl?.classList.remove("ns-canvas-node-linking");
      if (connecting.targetId) host.connect(connecting.handle.nodeId, connecting.targetId);
      else host.toast(t("连线要落在一个节点上"));   // 落在空白处要说话，不能松手就没声
      connecting = null;
      host.paintActive(null);
    }
    if (marquee) {
      // 空白处按下没拖开就是点空白：收笔收走选中；Shift 那一发是加选，点空白不动选中集
      const clearSelection = !marquee.moved && !marquee.additive;
      marquee = null;
      stage.classList.remove("ns-canvas-marqueeing");
      paintMarquee();
      if (clearSelection) host.setSelection([], null);
    }
  }



  /** 这一发被浏览器接走（正文文本拖出去、系统手势拿走那一按）或窗口中途失焦：pointerup 不会来了。
   *  已经挪出去的落点收下（跟正常收笔一样标脏），其余状态全丢掉 —— 不连线、不清选中，
   *  舞台与节点上那几层 pointer-events: none 的类一并摘掉，画布不能因为一次没收到收笔就再也拖不动 */
  function abortGestures() {
    const movedNode = !!drag?.moved || !!resizing;
    if (resizing) resizing.nodeEl?.classList.remove("ns-canvas-node-resizing");
    if (connecting) {
      connecting.linkEl?.classList.remove("ns-canvas-node-linking");
      host.paintActive(null);
    }
    const hadMarquee = !!marquee;
    pan = drag = marquee = resizing = connecting = null;
    stage.classList.remove("ns-canvas-grabbing", "ns-canvas-marqueeing", "ns-canvas-dragging");
    if (hadMarquee) paintMarquee();   // 状态清了再画一次：框选框跟着收掉
    if (movedNode) host.markDirty();
  }

  /** 原生拖拽起来了就是这一发的收笔：节点拖动的 pointer 会话被拖拽接管，往后没有 pointerup，
   *  不收笔的话 drag 会挂在窗口上，之后每一下裸移动都把节点按旧起点搬走 */
  function onDragStart() {
    if (!host.isPageActive()) return;
    if (!pan && !drag && !marquee && !resizing && !connecting) return;
    abortGestures();
  }

  /** 点节点选它（上游 selectNodeByEvent）：Shift / Ctrl / Cmd 加选或减选；
   *  点在已选中的一组里时不动选中集，整组照拖 */
  function selectNode(id: string, e: PointerEvent) {
    const ids = host.selection();
    if (e.shiftKey || e.ctrlKey || e.metaKey) {
      const next = new Set(ids);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      host.setSelection([...next], null);
    } else {
      // 点在已选中的一组里时不动选中集，整组照拖
      host.setSelection(ids.has(id) ? [...ids] : [id], null);
    }
  }

  function onDoubleClick(e: MouseEvent) {
    if (!host.isPageActive()) return;
    const nodeEl = (e.target as HTMLElement).closest?.(".ns-canvas-node") as HTMLElement | null;
    if (nodeEl) {
      const node = state().nodes.find((n) => n.id === nodeEl.dataset.nodeId);
      if (!node) return;
      // 重画之后手上那一个元素已经不在层里，焦点要落给重画出来的那一块正文框。带正文框的卡写在注册表那一行
      if (faceFor(node.type).bodyText) {
        host.world.querySelector<HTMLElement>(`[data-node-id="${node.id}"]`)?.querySelector("textarea")?.focus();
      }
      return;
    }
    // 空白处双击 = 就地挑要加的节点（ComfyUI 那一条）：「加节点」菜单钉在指针上，选完就在这一点铺一张。
    // 离线锁不在这里哑拦：页面那一头会给一句「离线锁住时不能改画布」，点了没反应比给一句话更糟
    host.openAddMenu({ world: worldPoint(e.clientX, e.clientY), screen: { x: e.clientX, y: e.clientY } });
  }

  function onKeyDown(e: KeyboardEvent) {
    if (!host.isPageActive()) return;
    const ids = [...host.selection()];
    const typing = CARET_IN_BODY();
    const locked = host.locked();
    if (e.code === "Space" && !typing) { spaceDown = true; e.preventDefault(); return; }
    // Ctrl/Cmd 编辑命令：正文框里打字时不抢（那一段是浏览器自己的文本撤销与复制粘贴）
    if ((e.ctrlKey || e.metaKey) && !typing) {
      const key = (e.key || "").toLowerCase();
      if (key === "z") { e.preventDefault(); if (!locked) (e.shiftKey ? host.redo : host.undo)(); return; }
      if (key === "y") { e.preventDefault(); if (!locked) host.redo(); return; }
      if (locked) return;
      if (key === "d") { e.preventDefault(); host.duplicateSelection(); return; }
      if (key === "c") { e.preventDefault(); host.copySelection(); return; }
      if (key === "v") { e.preventDefault(); host.pasteClipboard(); return; }
      if (key === "x") { e.preventDefault(); host.cutSelection(); return; }
      if (key === "a") { e.preventDefault(); host.selectAll(); return; }   // 正文框里那一条是浏览器全选文字
    }
    // 光标在正文里时那四键是浏览器自己的文字动作，节点剪不动：按键不拦（拦了连划词复制一起没了），
    // 只说一句怎么走回节点；Esc 先把光标从正文里收出来，收出来之后就是节点的一套
    if (typing) {
      if ((e.ctrlKey || e.metaKey) && CLIP_NODE_KEYS.has((e.key || "").toLowerCase())) {
        host.toast(t("光标在正文里 · Esc 出编辑后再剪节点"));
        return;
      }
      if (e.key === "Escape") (document.activeElement as HTMLElement | null)?.blur?.();
      return;
    }
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === "Escape") { host.setSelection([], null); return; }
    if (locked) return;
    if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); host.deleteSelection(); return; }
    const step = e.shiftKey ? NUDGE_BIG : NUDGE;
    const by: Record<string, [number, number]> = {
      ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step],
    };
    const move = by[e.key];
    if (!move || !ids.length) return;
    e.preventDefault();
    host.beginEdit();   // 方向键一步一个落点：每步都可撤销
    host.moveSelected(ids, move[0], move[1]);
    host.markDirty();   // 方向键那一步没有收笔可等，落点在键盘上
  }

  // ====== 拖放落点（素材卡片 + 本地文件） ======
  /** 素材卡片的载荷（素材卡写的 application/x-neo-gallery）；回退 text/plain 的文件名 */
  function galleryPayload(e: DragEvent) {
    const dt = e.dataTransfer;
    if (!dt || typeof dt.getData !== "function") return null;
    const raw = dt.getData(NEO_GALLERY_MIME) || dt.getData("text/plain");
    if (!raw) return null;
    try {
      const parsed = JSON.parse(raw) as { filename?: string; subfolder?: string; id?: string };
      if (parsed?.filename) return { filename: parsed.filename, subfolder: parsed.subfolder || "" };
      // 新 app 的素材卡写的是媒体 id（root/name）：认这一位就够，节点存的本就是媒体 id
      return parsed?.id ? { filename: parsed.id, subfolder: "" } : null;
    } catch {
      // 素材卡片在 iframe 边界外传不进自定义 mime，只剩 text/plain 的文件名
      return /^[^\s/\\]+\.[A-Za-z0-9]{1,5}$/.test(raw.trim())
        ? { filename: raw.trim(), subfolder: "" } : null;
    }
  }

  /** 这一放带的是不是本地文件：dragover 阶段浏览器不交出 files（安全边界），只交出 types */
  function hasLocalFiles(e: DragEvent) {
    const dt = e.dataTransfer;
    if (!dt) return false;
    if (dt.files && dt.files.length) return true;
    return Array.from(dt.types || []).includes("Files");
  }

  /** 指针下那一枚节点就是更换落点；落在节点外就是添加 */
  function dropTargetNode(e: DragEvent): HTMLElement | null {
    return ((e.target as HTMLElement | null)?.closest?.(".ns-canvas-node")) as HTMLElement | null;
  }

  /** 更换落点的描边：用户要看得见这一放是换它，不是往它身上叠一张
   *  （状态 dropHalo / lastDragPoint 在闭包起手那一段，不在这里 —— 见上面那两句注释） */
  function paintDropHalo(node: HTMLElement | null) {
    if (dropHalo === node) return;
    dropHalo?.classList.remove("ns-canvas-node-dropon");
    dropHalo = node;
    dropHalo?.classList.add("ns-canvas-node-dropon");
  }

  function onDrop(e: DragEvent) {
    if (!host.isPageActive()) return;
    const files = e.dataTransfer?.files ? Array.from(e.dataTransfer.files) : [];
    const picked = galleryPayload(e);
    if (!files.length && !picked) return;
    // 本地文件那条不吃离线锁：拖放是文件操作，上传走应用自己那条路由，不吃内核队列
    // （dropMedia 同一口径 —— 服务真不可达时上传自己会说一句，不在这里把整发闷掉）。
    // 素材卡片那条是画布写侧，锁住时照旧不接。
    if (!files.length && host.locked()) return;
    e.preventDefault();
    // 整发收在这里：桌面壳在 document 上可能有一份全局文件导入，浏览器在没有处理器时也会把窗口
    // 导航到 file:///，两条都在这一发之后
    e.stopPropagation();
    const painted = Boolean(e.clientX || e.clientY);
    const at = painted ? worldPoint(e.clientX, e.clientY)
      : (lastDragPoint ? worldPoint(lastDragPoint.x, lastDragPoint.y) : host.centerWorld());
    // 更换落点跟着落点走：坐标没带过来的那一发，事件 target 是 (0,0) 那头的元素，指针下那枚节点
    // 只可能在 dragover 里拿到
    const targetEl = painted ? dropTargetNode(e) : lastDragPoint?.nodeEl || null;
    paintDropHalo(null);
    host.dropMedia({ files, picked, at, nodeId: targetEl?.dataset?.nodeId || null });
  }

  /** 框选框画在世界层里：跟着画面一起缩放，框与节点永远对得上 */
  function paintMarquee() {
    const box = host.world.querySelector<HTMLElement>(".ns-canvas-marquee");
    if (!marquee) { box?.remove(); return; }
    const x = Math.min(marquee.startWorldX, marquee.currentWorldX);
    const y = Math.min(marquee.startWorldY, marquee.currentWorldY);
    const w = Math.abs(marquee.currentWorldX - marquee.startWorldX);
    const h = Math.abs(marquee.currentWorldY - marquee.startWorldY);
    const css: Record<string, string> = { left: `${x}px`, top: `${y}px`, width: `${w}px`, height: `${h}px` };
    if (box) Object.assign(box.style, css);
    else {
      const node = document.createElement("div");
      node.className = "ns-canvas-marquee";
      Object.assign(node.style, css);
      host.world.appendChild(node);
    }
  }
}

