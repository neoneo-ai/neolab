/**
 * lib-modal.ts — Studio 素材库 / 配方弹窗的通用外壳（源 js/core/lib-modal.js 移植）。
 * 外壳只管：开合、Esc / 遮罩 / ✕ 关闭、最大化与还原、拖标题栏挪窗（拖完就是浮窗，右缘调宽）、
 * 底部「取用已选」条的显隐；内容（画廊宿主、配方面板）由调用方 setContent 塞进来。
 * 开在哪、铺多大存 localStorage：max 是「下次铺满整窗」偏好，x / y / w / h 是浮窗摆位。
 * 取用语义交给调用方：setPickMode 传入后，单点素材卡片 = 取用并关窗；卡片左上角勾选进
 * 底部取用条批量取用。不传则卡片保持画廊原行为（点开灯箱）。
 *
 * 卡片契约与源端一致：取用模式认 .neo-gallery-thumb-container[data-filename][data-subfolder]，
 * M8 画廊照搬源端形状即可接上，外壳不认识画廊内部结构。
 */
import { el } from "../ui";
import { icon } from "./icons";
import { t, tf } from "./i18n";

export type PickAccept = "image" | "video" | "audio";

/** 收窗的缘由：取用那两条出口（单点卡片、「取用已选」）会**先收窗再回调**，宿主必须分得出
 *  「这一发是取用」与「这一发是取消」——分不出就会把取用当取消交回空手（窗收了，槽没填）。 */
export type CloseReason = "pick" | "close";

/** 取用只认后端下发的 kind：M9b 起「这一条是什么」由 app/neostudio/fsutil.py 那张表定，
 *  前端不再判扩展名。两处各判一套正是破图的老根子——后端认成图、前端认成视频，
 *  落进 <img> 就是一张永远读不出来的占位图。 */
const MEDIA_KINDS = new Set(["image", "video", "audio"]);

// 取用方收哪一类：图片编辑的原图与参考位只吃图，视频落进 <img> 就是破图；出片参考区与抽帧页吃的
// 正是视频；声音克隆页要的是音频。不传 accept 就是媒体全收——导演页一直靠这条路透视频，
// 把默认值收紧会连出片的素材一起挡掉。
/** 这一扇弹窗收不收得下这一类：accept 为空时媒体全收，否则只放行该类。
 *  单点卡片由 content 上那道 capture 挡；「取用已选」是宿主从自己的多选集合直接取值，不经那道闸，
 *  要拿同一个判定自己筛——不筛的话勾进集合的目录卡与文本卡会一路落进只吃图像的槽位。 */
export function acceptsPick(accept: PickAccept | null | undefined, kind: string): boolean {
  return accept ? kind === accept : MEDIA_KINDS.has(kind);
}

export interface PickedMedia {
  /** 后端坐标 `<root>/<相对路径>`：取用之后的 take 与直链一律吃它。 */
  id: string;
  filename: string;
  subfolder: string;
  kind: string;
}

export interface PickMode {
  onPick?: (items: PickedMedia[]) => void;
  onBulk?: () => void;
  onClear?: () => void;
  accept?: PickAccept | null;
  /** 点了一颗这一扇收不下的素材卡（图格上的视频）：由宿主说一句「这一格收不下」，卡片自己的灯箱不开。 */
  onReject?: (kind: string) => void;
}

export interface LibraryModal {
  el: HTMLElement;
  open: (title?: string) => void;
  close: () => void;
  isOpen: () => boolean;
  setContent: (node: Node) => void;
  setTitlebarExtra: (...nodes: (Node | null)[]) => void;
  setPickMode: (mode?: PickMode) => void;
  setPickCount: (n: number) => void;
  /** 收窗回调：吃收窗缘由（"pick" = 取用出口，"close" = Esc / ✕ / 遮罩）。 */
  setOnClose: (fn: ((reason: CloseReason) => void) | null) => void;
}

interface Geo { x: number; y: number; w: number; h: number; max: boolean; float: boolean; }

// 浮窗下限：再窄也留得下画廊顶栏与右侧表单，拖出的摆位不能把窗口弄没
const MIN_W = 640, MIN_H = 400;

/** 建一枚弹窗外壳；宿主自己挂进 document.body。
 *  storageKey 存浮窗摆位与最大化偏好，scope 写进 data-lib-scope 供页面定位这扇窗。 */
export function createLibraryModal(opts: { storageKey?: string; scope?: string } = {}): LibraryModal {
  const storageKey = opts.storageKey ?? "neo_studio_libmodal";
  const scope = opts.scope ?? "assets";

  let opened = false;
  let pickHandler: ((items: PickedMedia[]) => void) | null = null;
  let pickAccept: PickAccept | null = null;
let pickReject: ((kind: string) => void) | null = null;
  let bulkHandler: (() => void) | null = null;
  let clearHandler: (() => void) | null = null;
  let onCloseCb: ((reason: CloseReason) => void) | null = null;
  let geo: Geo = { x: 0, y: 0, w: 0, h: 0, max: false, float: false };
  let maxed = false;   // 本窗铺满状态：拖一下就转浮窗，max 偏好留给下一次开
  let lastFloated: { x: number; y: number; w: number; h: number } | null = null;
  let endGesture: (() => void) | null = null;

  const overlay = el("div", {
    class: "ns-libmodal ns-hidden",
    attrs: { role: "dialog", "aria-modal": "true", "data-lib-scope": scope },
  });
  const titleEl = el("span", { class: "ns-libmodal-title" });
  // 标题栏右侧的插槽（最大化钮之前）：宿主把自己的搜索框塞进来，空着就不占标题栏的宽度
  const titleSlot = el("div", { class: "ns-libmodal-titlebar-slot" });
  const maxBtn = el("button", { class: "ns-libmodal-btn ns-libmodal-max", attrs: { type: "button" } });
  const closeBtn = el("button", {
    class: "ns-libmodal-btn ns-libmodal-close", attrs: { type: "button", title: t("关闭（Esc）") },
  }, [icon("cross", 14)]);
  const head = el("div", { class: "ns-libmodal-titlebar" }, [titleEl, titleSlot, maxBtn, closeBtn]);
  const content = el("div", { class: "ns-libmodal-content" });
  const pickCount = el("span", { class: "ns-libmodal-pick-count" });
  const pickClear = el("button", { class: "ns-btn ns-libmodal-pick-clear", attrs: { type: "button" }, text: t("清空") });
  const pickUse = el("button", { class: "ns-btn ns-libmodal-pick-use", attrs: { type: "button" } });
  const pickbar = el("div", { class: "ns-libmodal-pickbar ns-libmodal-pick ns-hidden" }, [pickCount, pickClear, pickUse]);
  const resizeEl = el("div", { class: "ns-libmodal-resize", attrs: { title: t("拖动调整宽度（下限 640px）") } });
  const box = el("div", { class: "ns-libmodal-box" }, [head, content, pickbar, resizeEl]);
  overlay.appendChild(box);

  const renderMaxBtn = () => {
    maxBtn.replaceChildren(icon(maxed ? "restore" : "maximize", 14));
    maxBtn.title = maxed ? t("还原") : t("最大化");
  };

  // 视口夹紧：落盘的摆位来自上一扇更大的窗（换过分辨率、之前在带外框的桌面窗里拖宽过）时，盒子
  // 比视口还宽、左缘为负，标题栏右端那排钮（含 ✕）整块落在屏幕外，这扇窗就再也关不掉了。
  // 整盒钳进视口 —— 标题栏在盒子顶边、✕ 在标题栏右端，盒子不出界 ✕ 就一定够得着。
  const fitGeo = () => {
    geo.w = Math.min(Math.max(MIN_W, geo.w || MIN_W), Math.max(MIN_W, window.innerWidth));
    geo.h = Math.min(Math.max(MIN_H, geo.h || MIN_H), Math.max(MIN_H, window.innerHeight));
    geo.x = Math.min(Math.max(0, geo.x), Math.max(0, window.innerWidth - geo.w));
    geo.y = Math.min(Math.max(0, geo.y), Math.max(0, window.innerHeight - geo.h));
  };

  const readGeo = (): Geo | null => {
    try {
      const raw = JSON.parse(localStorage.getItem(storageKey) || "null") as Partial<Geo> | null;
      if (!raw || typeof raw !== "object") return null;
      const n = (v?: number) => (typeof v === "number" && Number.isFinite(v) && v >= 0 ? Math.round(v) : 0);
      return {
        x: n(raw.x), y: n(raw.y), w: n(raw.w), h: n(raw.h),
        max: raw.max === true, float: raw.float === true,
      };
    } catch { return null; }
  };
  const saveGeo = () => {
    try { localStorage.setItem(storageKey, JSON.stringify(geo)); } catch { /* 偏好写不进不影响用 */ }
    if (geo.float && !maxed) lastFloated = { x: geo.x, y: geo.y, w: geo.w, h: geo.h };
  };
  const applyGeo = () => {
    const floated = geo.float && !maxed;
    overlay.classList.toggle("ns-libmodal-maximized", maxed);
    overlay.classList.toggle("ns-libmodal-floated", floated);
    if (floated) {
      fitGeo();   // 拖与调宽每条路都从这里出窗，钳位落在写内联样式这一处，摆位才不会跑到屏外
      box.style.left = `${geo.x}px`;
      box.style.top = `${geo.y}px`;
      box.style.width = `${geo.w}px`;
      box.style.height = `${geo.h}px`;
    } else {
      box.style.left = box.style.top = box.style.width = box.style.height = "";
    }
    renderMaxBtn();
  };
  const toggleMax = () => { geo.max = !geo.max; maxed = geo.max; applyGeo(); saveGeo(); };

  // 拖窗与调宽共用一套收尾。move / up 只在起点元素上收的话，光标一离开那条标题栏
  // （或 8px 宽的调宽条），松手那一发就不经过它 —— 手势永不结束，弹窗就一直跟着鼠标跑，
  // 也就是「拖动了释放不掉」。move / up 一律在 window 上收；再配上指针捕获，
  // 在窗口外松手那一发 up 也会回到页面（pywebview 里把窗拖出窗口很常见）。
  const beginGesture = (captureEl: HTMLElement, e: PointerEvent,
    move: (ev: PointerEvent) => void, onEnd: () => void): void => {
    if (endGesture) endGesture();   // 上一段还没收尾的手势先收掉，不留挂着的 window 监听
    try { captureEl.setPointerCapture(e.pointerId); } catch { /* 捕获不上，window 上照收 */ }
    const end = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", end);
      window.removeEventListener("pointercancel", end);
      endGesture = null;
      onEnd();
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", end);
    window.addEventListener("pointercancel", end);
    endGesture = end;
  };

  // 挪窗：标题栏空白处按下接管指针，按钮与插槽里的控件上的按下不抢，交给它们自己
  // （标题栏搜索框里按下就是打字，抢走指针等于一点输入框就把窗拖走）。最大化下拖一下就是浮窗。
  head.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || (e.target as HTMLElement).closest("button, .ns-libmodal-titlebar-slot")) return;
    e.preventDefault();
    const r = box.getBoundingClientRect();
    // 铺满整窗时拖窗 = 先还原成上一次浮窗的摆位再跟着鼠标走（Windows 同款手势）：
    // 铺满那一档正好等于视口，钳位会把它钉在 0,0，拖了等于拖不动。没有历史摆位就用最小档
    const back = maxed ? (lastFloated || { x: 0, y: 0, w: MIN_W, h: MIN_H }) : null;
    if (back) { geo.x = back.x; geo.y = back.y; geo.w = back.w; geo.h = back.h; }
    else { geo.w = Math.round(r.width); geo.h = Math.round(r.height); }
    const sx = e.clientX, sy = e.clientY, ox = back ? back.x : r.left, oy = back ? back.y : r.top;
    beginGesture(head, e, (ev) => {
      maxed = false;   // 铺满的窗拖一下就是浮窗，max 偏好不动
      geo.float = true;
      geo.x = Math.round(ox + ev.clientX - sx);
      geo.y = Math.round(oy + ev.clientY - sy);
      applyGeo();
    }, saveGeo);
  });

  // 右缘调整条：只改宽度，宽度下限 640px
  resizeEl.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    const r = box.getBoundingClientRect();
    maxed = false;
    geo.float = true;
    geo.x = Math.round(r.left);
    geo.y = Math.round(r.top);
    geo.h = Math.round(r.height);
    const sx = e.clientX, ow = r.width;
    beginGesture(resizeEl, e, (ev) => {
      geo.w = Math.min(Math.max(MIN_W, ow + ev.clientX - sx), Math.max(MIN_W, window.innerWidth - geo.x));
      applyGeo();
    }, saveGeo);
  });

  const onKey = (e: KeyboardEvent) => {
    if (e.key !== "Escape" || !opened) return;
    // 灯箱叠在弹窗之上时这一发 Esc 归灯箱（它自己监听关窗），弹窗不能抢着把自己关掉
    if (document.querySelector(".neo-lightbox")) return;
    close();
  };

  // capture 抢在卡片自己的 onclick（开灯箱）之前：取用模式下单点即取用并关窗
  content.addEventListener("click", (e) => {
    if (!pickHandler) return;
    const target = e.target as HTMLElement;
    const card = target.closest<HTMLElement>(".neo-gallery-thumb-container");
    if (!card || !card.dataset.id) return;
    // 勾选框 / ⋯ 菜单 / 发送钮这类控件由卡片自己的监听处理，capture 不截它们
    if (target.closest(".neo-gallery-select-check, .neo-gallery-thumb-bookmark-btn, "
      + ".neo-gallery-thumb-img-send-btn, .neo-gallery-card-lora-send-btn, "
      + ".neo-gallery-card-dir-menu-btn, .neo-gallery-audio-play-btn")) return;
    // 只放行取用方收得动的素材：图片编辑开的那扇不认视频与音频，点上去落回卡片自己的灯箱浏览
    const kind = card.dataset.kind || "";
    if (!acceptsPick(pickAccept, kind)) {
      // 取用窗里点一颗取不走的素材：不放开给卡片自己的灯箱 —— 在「挑素材」里点开一张
      // 取不走的大图是死路（用户只会以为「素材库不能选视频」）。目录卡是位置，照旧进层。
      if (card.dataset.card === "asset" && pickReject) {
        e.preventDefault();
        e.stopPropagation();
        pickReject(kind);
      }
      return;
    }
    e.preventDefault();
    e.stopPropagation();
    const picked: PickedMedia = {
      id: card.dataset.id ?? "",
      filename: card.dataset.filename ?? "",
      subfolder: card.dataset.subfolder || "",
      kind,
    };
    const fn = pickHandler;
    // 缘由在收窗那一发就带上：onCloseCb 跑在 fn 之前，宿主那一刻只知道「窗收了」，
    // 收窗缘由是它分得出「取用」与「取消」的唯一依据。
    close("pick");
    fn([picked]);
  }, true);

  function open(title?: string): void {
    if (title) titleEl.textContent = title;
    opened = true;
    geo = readGeo() || geo;
    maxed = geo.max;
    fitGeo();   // 越界存档在开窗这一发就夹回来，紧跟着的 saveGeo 把它落盘，下次开就是干净摆位
    overlay.classList.remove("ns-hidden");
    applyGeo();
    saveGeo();   // 首开落一份默认摆位，之后拖窗与最大化才有基线可比
    document.addEventListener("keydown", onKey);
  }

  function close(reason: CloseReason = "close"): void {
    if (!opened) return;
    opened = false;
    overlay.classList.add("ns-hidden");
    document.removeEventListener("keydown", onKey);
    if (endGesture) endGesture();   // 拖到一半按 Esc / 点遮罩关窗：手势与 window 上的 move 一起收掉
    pickHandler = null;
    pickAccept = null;
    pickReject = null;
    bulkHandler = null;
    setPickCount(0);
    if (onCloseCb) onCloseCb(reason);
  }

  maxBtn.onclick = (e) => { e.stopPropagation(); toggleMax(); };
  closeBtn.onclick = (e) => { e.stopPropagation(); close(); };
  // 只算点在遮罩空白上的点击：box 里的任何点击都会冒泡到 overlay
  overlay.addEventListener("click", (e) => { if (e.target === overlay) close(); });
  pickClear.onclick = () => { if (clearHandler) clearHandler(); setPickCount(0); };
  pickUse.onclick = () => {
    const fn = bulkHandler;
    if (!fn) return;
    close("pick");   // 同单点那一条：先收窗再回调，缘由要在收窗那一发就交出去
    fn();
  };

  /** 取用模式：onPick 单点卡片取用（关窗后调用）；onBulk 底部取用条；onClear 清宿主多选。
   *  accept 声明这一扇收哪一类（"image" / "video" / "audio"，不传 = 媒体全收）：类别对不上的卡片
   *  点下去不取用；批量那条路（onBulk 直连宿主的取值）由宿主拿 acceptsPick 筛同一口径。 */
  function setPickMode(mode: PickMode = {}): void {
    pickHandler = mode.onPick || null;
    bulkHandler = mode.onBulk || null;
    clearHandler = mode.onClear || null;
    pickAccept = mode.accept ?? null;
    pickReject = mode.onReject || null;
    setPickCount(0);
  }

  /** 底部取用条：有取用目标且勾选数 > 0 才出现；计数由宿主的多选变化喂进来。 */
  function setPickCount(n: number): void {
    pickCount.textContent = tf("已选 {0} 项", n);
    pickUse.textContent = tf("取用已选 {0} 项", n);
    pickbar.classList.toggle("ns-hidden", !(pickHandler && bulkHandler && n > 0));
  }

  return {
    el: overlay,
    open,
    close,
    isOpen: () => opened,
    setContent: (node: Node) => content.replaceChildren(node),
    /** 标题栏右侧插槽的内容（一颗搜索框、宿主用得少的那几颗钮）：插槽是外壳的，塞什么由宿主定。 */
    setTitlebarExtra: (...nodes: (Node | null)[]) =>
      titleSlot.replaceChildren(...nodes.filter((n): n is Node => n !== null)),
    setPickMode,
    setPickCount,
    setOnClose: (fn: ((reason: CloseReason) => void) | null) => { onCloseCb = fn; },
  };
}

