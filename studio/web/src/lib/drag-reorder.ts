/**
 * drag-reorder.ts — 首页卡片的落位手势（无第三方依赖）。
 *
 * 源端用 vendored Sortable（web/studio/vendor/sortable.min.js）。目标端不引第三方运行时依赖，
 * 这一枚自研，取舍两条（都是源端 home-layout.js 注释里点出的坑，这里给的是对应解法）：
 *
 *   1)「预览挪卡 → 落点跟着变 → 预览重放」这条自追循环：这里**拖拽期间完全不动 DOM**——
 *      落点只按指针与网格元素的矩形算，算完只画一根插入标线。落点判定不读我们自己的预览，
 *      循环从根上不存在；松手才把结果交出去，由宿主写草稿、重画整页。
 *   2) 系统的 HTML5 拖放不吃合成鼠标事件（自动化里拖不起来）：这里走 Pointer Events，
 *      合成 pointerdown / pointermove / pointerup 就能在判据里跑完整一条落位。
 *
 * 让位动画（Sortable 的 animation）没有照搬：拖拽期间不动 DOM 就没有让位可动画。
 */

/** 一格卡片的矩形：slotIndexAt 只吃这一份数据，判据里能用假矩形跑。 */
export interface SlotRect {
  top: number;
  left: number;
  width: number;
  height: number;
}

/** 一次落位：from / to 是板块 id，index 是**可见卡**里的下标（移出首页的卡不在网格里占格）。 */
export interface DropInfo {
  cardId: string;
  fromSection: string;
  toSection: string;
  fromIndex: number;
  toIndex: number;
}

export interface ReorderOptions {
  /** 这条网格属于哪一个板块：跨板块落点由 canCross 裁决。 */
  section: string;
  onDrop: (info: DropInfo) => void;
  onStart?: (cardId: string) => void;
  /** 内置卡的板块是注册表定死的，落进别的板块要退回原位并说一句——由调用方裁决。 */
  canCross?: (cardId: string, toSection: string) => boolean;
}

const CARD_SEL = ".ns-home-card";
/** 卡上的控件不算拖起点：整条 ignore 里写 button 会把卡片自己的拖动一起挡掉（卡面就是 <button>）。 */
const IGNORE_SEL = ".ns-home-card-tools, select, input, textarea, a";
const START_PX = 3;      // 按下先走出 3px 才算拖起来：点一下卡不误入拖动
const ROW_TOL = 2;      // 同一行的卡片 top 允许差这几像素（字体与换行带来的亚像素）
const ROW_GAP = 10;     // 行带上下各吃这一段余量：落在两行之间也要认得出最近那一行

/**
 * 指针落点 → 可见卡下标：先按 y 认行，再按 x 与卡片中线认左右。
 *
 * 纯函数（只吃矩形），判据 m8-home.test.mjs 跑的就是它——落点算错在界面上表现为「拖到 A 落到 B」，
 * 是最难查的一类。rects 必须是网格里的 DOM 顺序（行优先），返回的下标就是那一份顺序里的下标。
 */
export function slotIndexAt(rects: SlotRect[], x: number, y: number): number {
  if (!rects.length) return 0;
  // 分行：top 相近的算同一行（网格一行几张卡，同一行的 top 只差亚像素）
  const rows: number[][] = [];
  for (let i = 0; i < rects.length; i += 1) {
    const r = rects[i];
    const row = rows.find((ids) => Math.abs(rects[ids[0]].top - r.top) <= ROW_TOL);
    if (row) row.push(i);
    else rows.push([i]);
  }
  // 认行：指针落在哪一行的行带里（行带 = 那一行的 top..bottom 各吃 ROW_GAP 余量）
  let rowIds = rows[0];
  for (const ids of rows) {
    const top = Math.min(...ids.map((i) => rects[i].top));
    const bottom = Math.max(...ids.map((i) => rects[i].top + rects[i].height));
    if (y >= top - ROW_GAP && y <= bottom + ROW_GAP) { rowIds = ids; break; }
    if (y > bottom + ROW_GAP) rowIds = ids;   // 落在最后一行之下：留最近那一行
  }
  // 认左右：指针在卡片中线以左就是「插到这张之前」
  for (const i of rowIds) {
    const r = rects[i];
    if (x < r.left + r.width / 2) return i;
  }
  // 这一行最右以右 = 插到这一行末尾；落在最后一行之下 = 排到最后
  const lastRow = rows[rows.length - 1];
  if (rowIds === lastRow) return rects.length;
  return Math.max(...rowIds) + 1;
}

/** 插入标线的位置：落在第 index 张卡之前就是它的左沿，排到末尾就是最后一张的右沿。 */
function markerAt(rects: SlotRect[], index: number): { x: number; top: number; height: number } {
  if (!rects.length) return { x: 0, top: 0, height: 0 };
  const at = index >= rects.length ? rects[rects.length - 1] : rects[index];
  return {
    x: index >= rects.length ? at.left + at.width : at.left,
    top: at.top,
    height: at.height,
  };
}

/** 给一条网格装上落位手势，返回 destroy。重画一次首页就换一批网格元素，旧的一批必须 destroy——
 *  实例挂在 window 上的那批事件不跟着网格走，会一直留在页上。 */
export function attachReorder(grid: HTMLElement, opts: ReorderOptions): () => void {
  let dragging = false;
  let armed = false;
  let startX = 0, startY = 0;
  let card: HTMLElement | null = null;
  let fromIndex = 0;
  let ghost: HTMLElement | null = null;
  let marker: HTMLElement | null = null;
  let targetGrid: HTMLElement | null = null;
  let targetIndex = 0;
  let targetOk = false;

  const cardIdOf = (node: HTMLElement | null): string => node?.dataset.cardId || "";

  /** 目标网格与落点下标：elementFromPoint 不吃影子卡（pointer-events:none），落点只读真实网格。 */
  function locate(x: number, y: number): void {
    const hit = document.elementFromPoint(x, y) as HTMLElement | null;
    const gridEl = hit?.closest<HTMLElement>(".ns-home-grid") || null;
    targetGrid = gridEl;
    if (!gridEl) {
      targetOk = false;
      marker?.remove();
      marker = null;
      return;
    }
    const toSection = gridEl.dataset.section || "";
    targetOk = toSection === opts.section || (opts.canCross?.(cardIdOf(card), toSection) ?? false);
    const rects = Array.from(gridEl.querySelectorAll<HTMLElement>(CARD_SEL))
      .filter((n) => n !== card)
      .map((n) => {
        const r = n.getBoundingClientRect();
        return { top: r.top, left: r.left, width: r.width, height: r.height };
      });
    targetIndex = slotIndexAt(rects, x, y);
    if (!targetOk) {
      marker?.remove();
      marker = null;
      return;
    }
    if (!marker) {
      marker = document.createElement("div");
      marker.className = "ns-reorder-marker";
      document.body.appendChild(marker);
    }
    const at = markerAt(rects, targetIndex);
    marker.style.left = `${Math.max(0, at.x - 3)}px`;
    marker.style.top = `${at.top}px`;
    marker.style.height = `${at.height}px`;
  }

  /** 影子卡钉在 body 上：卡面带着 transform / scale，影子跟着祖先的变换跑就与指针脱开。 */
  function begin(x: number, y: number): void {
    if (!card) return;
    dragging = true;
    document.body.classList.add("ns-reorder-lock");
    const r = card.getBoundingClientRect();
    ghost = card.cloneNode(true) as HTMLElement;
    ghost.classList.add("is-dragging");
    ghost.classList.remove("sortable-chosen");
    ghost.style.cssText = `position:fixed;left:0;top:0;margin:0;pointer-events:none;z-index:9900;`
      + `width:${r.width}px;transform:translate(${x - r.width / 2}px, ${y - r.height / 2}px)`;
    document.body.appendChild(ghost);
    card.classList.add("sortable-chosen");
    opts.onStart?.(cardIdOf(card));
    locate(x, y);
  }

  function move(x: number, y: number): void {
    if (!dragging || !ghost || !card) return;
    const r = card.getBoundingClientRect();
    ghost.style.transform = `translate(${x - r.width / 2}px, ${y - r.height / 2}px)`;
    locate(x, y);
  }

  /** 松手：先把结果从闭包里取干净再清场——commit 为 false（Esc / 指针取消）时不交结果，草稿原样留着。 */
  function finish(commit: boolean): void {
    const fromSection = opts.section;
    const id = cardIdOf(card);
    const toSection = targetGrid?.dataset.section || fromSection;
    const index = targetIndex;
    const ok = targetOk;
    dragging = false;
    armed = false;
    document.body.classList.remove("ns-reorder-lock");
    ghost?.remove();
    ghost = null;
    marker?.remove();
    marker = null;
    card?.classList.remove("sortable-chosen");
    card = null;
    targetGrid = null;
    if (!commit || !ok || !id) return;
    opts.onDrop({ cardId: id, fromSection, toSection, fromIndex, toIndex: index });
  }

  function onPointerDown(e: PointerEvent): void {
    if (e.button !== 0 || !e.isPrimary) return;
    const target = e.target as HTMLElement;
    if (target.closest(IGNORE_SEL)) return;
    const hit = target.closest<HTMLElement>(CARD_SEL);
    if (!hit || !grid.contains(hit)) return;
    armed = true;
    card = hit;
    startX = e.clientX;
    startY = e.clientY;
    fromIndex = Array.from(grid.querySelectorAll<HTMLElement>(CARD_SEL)).indexOf(hit);
  }

  function onPointerMove(e: PointerEvent): void {
    if (!armed && !dragging) return;
    const dx = e.clientX - startX, dy = e.clientY - startY;
    if (!dragging) {
      if (!armed || Math.hypot(dx, dy) < START_PX) return;
      begin(e.clientX, e.clientY);
      e.preventDefault();
      return;
    }
    move(e.clientX, e.clientY);
    e.preventDefault();
  }

  function onPointerUp(e: PointerEvent): void {
    if (!armed && !dragging) return;
    if (dragging) {
      move(e.clientX, e.clientY);
      finish(true);
      return;
    }
    armed = false;
    card = null;
  }

  function onCancel(): void {
    const was = dragging;
    armed = false;
    if (was) finish(false);
    dragging = false;
    card = null;
  }

  grid.addEventListener("pointerdown", onPointerDown);
  window.addEventListener("pointermove", onPointerMove, { passive: false });
  window.addEventListener("pointerup", onPointerUp);
  window.addEventListener("pointercancel", onCancel);

  return function destroy(): void {
    grid.removeEventListener("pointerdown", onPointerDown);
    window.removeEventListener("pointermove", onPointerMove);
    window.removeEventListener("pointerup", onPointerUp);
    window.removeEventListener("pointercancel", onCancel);
    onCancel();
  };
}

