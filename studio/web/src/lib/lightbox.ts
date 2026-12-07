/**
 * lightbox.ts — Neo Studio 通用 Lightbox 组件（源 studio/web/lightbox.js 移植，自包含、可复用）。
 *
 * 全屏媒体查看：深色遮罩 + 居中卡片；图片滚轮缩放(0.5–5x) + 拖拽平移；
 * ←/→ 翻页（箭头按钮 + i/n 计数）；Esc 关闭/退出全屏；F 键全屏；点空白关闭（见 _isBlank）：
 * 遮罩 / 卡片边缘 / 媒体区四周 / 空侧栏都算，图本体与按钮不算，刚拖过一张图也不算。
 * 单例：同一时刻只有一个实例，再次 open() 会替换当前实例并清理其监听器。
 *
 * 用法：
 *   Lightbox.open({
 *     items: [{ kind: 'image'|'video'|'audio', url, title, resolve }],
 *     index: 0,        // 可选：起始项
 *     compact: true,   // 可选：弹出窗口形态（薄遮罩 + 收小卡片），右栏产物预览用，不铺满整扇窗口
 *     bare: true,      // 可选：看片形态 —— 灯箱那圈卡框整圈摘掉（边框 / 卡底 / 卡影 / 内层灰底全去），
 *                      //       图直接落在遮罩上；翻页 / 关闭 / 底栏细注照常浮在图上（出图页结果区吃这一发）
 *     actions: (item, index) => [...],   // 按项定额外按钮；也接受普通数组
 *     panel: (item, index) => Node | Promise<Node> | null,   // 右侧信息栏，按项重建；返回空则不占位
 *   });
 *
 * item.resolve 为可选的异步取源函数，返回可直接赋给 src 的地址（blob:/http:）。
 * 用于需要鉴权或需精确判断加载完成的媒体：加载期间显示 spinner，地址由本组件回收。
 * 缩放/平移跨翻页保持，仅关闭时复位；翻页时新图按上一张渲染尺寸占位，避免布局跳动。
 */
import { el } from "../ui";
import { icon } from "./icons";
import { t } from "./i18n";

export type LightboxKind = "image" | "video" | "audio";

export interface LightboxItem {
  kind?: LightboxKind;
  url: string;
  title?: string;
  resolve?: () => Promise<string>;
  [key: string]: unknown;
}

export interface LightboxAction {
  label: string;
  title?: string;
  icon?: string;
  onClick?: (item: LightboxItem, box: Lightbox, btn: HTMLElement) => void;
}

export type LightboxActions = LightboxAction[] | ((item: LightboxItem, index: number) => LightboxAction[]);
/** 侧栏内容：同步 Node、异步取回（正文要一发请求才到）的 Promise，或这一项压根没有侧栏。 */
export type LightboxPanel = Node | Promise<Node | null> | null;

export interface LightboxOptions {
  items?: LightboxItem[];
  index?: number;
  actions?: LightboxActions | null;
  panel?: ((item: LightboxItem, index: number) => LightboxPanel) | null;
  compact?: boolean;
  /** 看片形态：卡框整圈摘掉（见 styles.css 的 `.neo-lightbox-bare`），图直接落在遮罩上 */
  bare?: boolean;
}

interface ZoomHandlers {
  wheel: (e: WheelEvent) => void;
  down: (e: MouseEvent) => void;
  move: (e: MouseEvent) => void;
  up: () => void;
  leave: () => void;
}

export class Lightbox {
  items: LightboxItem[] = [];
  index = 0;
  actionsProvider: LightboxActions | null = null;
  panelProvider: ((item: LightboxItem, index: number) => LightboxPanel) | null = null;

  private static _instance: Lightbox | null = null;
  static get instance(): Lightbox {
    if (!this._instance) this._instance = new Lightbox();
    return this._instance;
  }

  /** 打开 Lightbox；重复调用会替换当前实例。 */
  static open(options: LightboxOptions): Lightbox { return Lightbox.instance.open(options); }

  static close(): Lightbox { return Lightbox.instance.close(); }

  private _resolved = new Map<LightboxItem, string>();   // 预加载完成但尚未展示的媒体地址
  private _loadToken = 0;
  private _panelToken = 0;

  private _root: HTMLElement | null = null;      // 遮罩
  private _box: HTMLElement | null = null;       // 卡片
  private _main: HTMLElement | null = null;      // 媒体区 + 底栏那一列
  private _stage: HTMLElement | null = null;     // 媒体区
  private _media: HTMLElement | null = null;     // 当前媒体元素
  private _caption: HTMLElement | null = null;
  private _counter: HTMLElement | null = null;
  private _dims: HTMLElement | null = null;
  private _toolbar: HTMLElement | null = null;
  private _prevBtn: HTMLButtonElement | null = null;
  private _nextBtn: HTMLButtonElement | null = null;
  private _fullBtn: HTMLButtonElement | null = null;
  private _closeBtn: HTMLButtonElement | null = null;
  private _panelHost: HTMLElement | null = null;

  // 图片缩放/平移状态
  private _scale = 1;
  private _panX = 0;
  private _panY = 0;
  private _dragging = false;
  private _dragged = false;      // 这一发刚拖过：拖完的 mouseup 会退到共同祖先，不能算点空白
  private _dragStartX = 0;
  private _dragStartY = 0;
  private _zoomHandlers: ZoomHandlers | null = null;

  private _onKey: ((e: KeyboardEvent) => void) | null = null;
  private _onFsChange: (() => void) | null = null;

  open(opts: LightboxOptions = {}): this {
    const { items = [], index = 0, actions = null, panel = null, compact = false, bare = false } = opts;
    this.close();
    if (!items.length) return this;

    this.items = items;
    this.actionsProvider = actions;
    this.panelProvider = panel;
    this.index = Math.max(0, Math.min(index, items.length - 1));

    this._root = el("div", {
      // 形态叠着挂：卡片形态（compact）与看片形态（bare）互不遮挡各自的判定
      class: ["neo-lightbox", compact ? "neo-lightbox-compact" : "", bare ? "neo-lightbox-bare" : ""]
        .filter(Boolean).join(" "),
      on: { click: (e: Event) => {
        // 刚拖过一张图：这一发是平移收尾（target 会退到媒体区），不是要点空白
        if (this._dragged) { this._dragged = false; return; }
        if (this._isBlank(e.target as Node)) this.close();
      } },
    });
    this._closeBtn = el("button", {
      class: "neo-lightbox-close", text: "×", attrs: { type: "button", title: t("关闭（Esc）") },
      on: { click: (e: Event) => { e.stopPropagation(); this.close(); } },
    }) as HTMLButtonElement;
    this._prevBtn = el("button", {
      class: "neo-lightbox-nav neo-lightbox-prev", text: "‹", attrs: { type: "button", title: t("上一张（←）") },
      on: { click: (e: Event) => { e.stopPropagation(); this.navigate(-1); } },
    }) as HTMLButtonElement;
    this._nextBtn = el("button", {
      class: "neo-lightbox-nav neo-lightbox-next", text: "›", attrs: { type: "button", title: t("下一张（→）") },
      on: { click: (e: Event) => { e.stopPropagation(); this.navigate(1); } },
    }) as HTMLButtonElement;
    this._fullBtn = el("button", {
      class: "neo-lightbox-nav neo-lightbox-full", text: "⛶", attrs: { type: "button", title: t("全屏（F）") },
      on: { click: (e: Event) => { e.stopPropagation(); this.toggleFullscreen(); } },
    }) as HTMLButtonElement;

    // 关闭/全屏按钮挂在媒体区内：贴图片角落，不遮挡侧栏
    this._stage = el("div", { class: "neo-lightbox-stage" }, [this._closeBtn, this._fullBtn]);
    this._caption = el("div", { class: "neo-lightbox-caption" });
    this._counter = el("span", { class: "neo-lightbox-counter" });
    this._dims = el("span", { class: "neo-lightbox-dims" });
    this._toolbar = el("div", { class: "neo-lightbox-toolbar" });
    const meta = el("div", { class: "neo-lightbox-meta" },
      [this._counter, this._caption, this._dims, this._toolbar]);
    this._panelHost = el("div", { class: "neo-lightbox-panel" });
    const main = this._main = el("div", { class: "neo-lightbox-main" }, [this._stage, meta]);
    this._box = el("div", { class: "neo-lightbox-box" }, [main, this._panelHost, this._prevBtn, this._nextBtn]);
    this._root.appendChild(this._box);
    document.body.appendChild(this._root);
    this._render();

    this._onKey = (e: KeyboardEvent) => {
      switch (e.key) {
        case "ArrowLeft": this.navigate(-1); break;
        case "ArrowRight": this.navigate(1); break;
        case "Escape":
          if (document.fullscreenElement) void document.exitFullscreen();
          else this.close();
          break;
        case "f":
        case "F":
          // 视频项不响应 F 全屏（用原生控件全屏）
          if (this.items[this.index]?.kind !== "video") this.toggleFullscreen();
          break;
        default: break;
      }
    };
    document.addEventListener("keydown", this._onKey);

    this._onFsChange = () => {
      if (!document.fullscreenElement) {
        this._box?.classList.remove("fullscreen-mode");
        this._root?.classList.remove("neo-lightbox-fullscreen");
      }
    };
    document.addEventListener("fullscreenchange", this._onFsChange);
    return this;
  }

  /** 这一发算不算「点空白」：遮罩、卡片边缘、媒体列、媒体区四周、还没内容的侧栏都算。
   *  图本体 / 播放器 / 底栏按钮 / 侧栏内容都不算 —— 那一发点下去是要选字、要播、要按的。
   *  只认遮罩本体是不够的：卡片铺 94vw × 92vh，遮罩只剩一圈细边，用户点的从来是图四周那一片。 */
  private _isBlank(target: Node): boolean {
    if (!target) return false;
    if (target === this._root || target === this._box) return true;
    if (target === this._main || target === this._stage) return true;
    const host = this._panelHost;
    return target === host && !!host && !host.childElementCount;
  }

  private _render(): void {
    if (!this._stage) return;
    const item = this.items[this.index];
    if (!item) return;

    // 释放远离当前项的预加载结果，避免 blob 随翻页累积
    for (const [key, url] of this._resolved) {
      if (Math.abs(this.items.indexOf(key) - this.index) > 1) {
        this._resolved.delete(key);
        URL.revokeObjectURL(url);
      }
    }

    this._removeZoom();
    // 记录旧媒体渲染尺寸：新图未加载前撑住布局，避免翻页时面板跳动
    let keepW = 0, keepH = 0;
    if (this._media) {
      keepW = this._media.clientWidth;
      keepH = this._media.clientHeight;
      const movie = this._media as HTMLVideoElement;
      if (this._media.tagName === "VIDEO") { movie.pause(); movie.src = ""; }
      this._media.remove();
      this._media = null;
    }

    const kind: LightboxKind = item.kind || "image";
    const tag = kind === "video" ? "video" : kind === "audio" ? "audio" : "img";
    const media = document.createElement(tag);
    media.className = `neo-lightbox-media neo-lightbox-${kind}`;
    media.draggable = false;
    if (tag === "video") {
      const movie = media as HTMLVideoElement;
      movie.controls = true; movie.autoplay = true; movie.loop = true;
    } else if (tag === "audio") {
      (media as HTMLAudioElement).controls = true;
    } else {
      (media as HTMLImageElement).alt = item.title || "";
    }
    if (keepW && keepH) {
      media.style.width = `${keepW}px`;
      media.style.height = `${keepH}px`;
      const releaseKeep = () => { media.style.width = ""; media.style.height = ""; };
      media.addEventListener(kind === "image" ? "load" : "loadedmetadata", releaseKeep, { once: true });
      media.addEventListener("error", releaseKeep, { once: true });
    }
    this._stage.appendChild(media);
    this._media = media;

    if (kind === "image") {
      this._loadImageSource(media as HTMLImageElement, item);
      this._attachZoom();
      if (this._scale !== 1) this._applyTransform();
    } else {
      (media as HTMLVideoElement).src = item.url;
    }

    const dims = this._dims!, caption = this._caption!, counter = this._counter!;
    dims.textContent = "";
    const showDims = () => {
      dims.textContent = kind === "video"
        ? `${(media as HTMLVideoElement).videoWidth} × ${(media as HTMLVideoElement).videoHeight}`
        : `${(media as HTMLImageElement).naturalWidth} × ${(media as HTMLImageElement).naturalHeight}`;
    };
    media.addEventListener(kind === "image" ? "load" : "loadedmetadata", showDims, { once: true });

    caption.textContent = item.title || "";
    counter.textContent = this.items.length > 1 ? `${this.index + 1} / ${this.items.length}` : "";
    this._prevBtn!.disabled = this.index <= 0;
    this._nextBtn!.disabled = this.index >= this.items.length - 1;
    // 视频原生控件自带全屏按钮，隐藏自定义全屏按钮
    this._fullBtn!.classList.toggle("neo-lightbox-hidden", kind === "video");

    // 动作按钮：函数可按当前项定制，数组则所有项相同
    const toolbar = this._toolbar!;
    toolbar.textContent = "";
    const actions = typeof this.actionsProvider === "function"
      ? (this.actionsProvider(item, this.index) || [])
      : (this.actionsProvider || []);
    for (const a of actions) {
      const btn = el("button", {
        class: "neo-lightbox-action",
        attrs: { type: "button", title: a.title || a.label },
        on: { click: (e: Event) => { e.stopPropagation(); a.onClick?.(item, this, btn); } },
      }, a.icon ? [icon(a.icon, 14), document.createTextNode(` ${a.label}`)] : [document.createTextNode(a.label)]);
      toolbar.appendChild(btn);
    }

    // 侧栏：调用方按项构建，可异步填充；返回空则不占位
    this._renderPanel(item);

    this._root!.classList.toggle("neo-lightbox-single", this.items.length <= 1);
    this._preloadNeighbors();
  }

  // panelProvider 可返回 Node、Promise<Node> 或 null；异步结果晚到时丢弃过期渲染
  private _renderPanel(item: LightboxItem): void {
    const token = ++this._panelToken;
    if (!this._panelHost) return;
    this._panelHost.textContent = "";
    this._box?.classList.remove("neo-lightbox-with-panel");

    const panel = this.panelProvider ? this.panelProvider(item, this.index) : null;
    if (!panel) return;

    const append = (node: Node | null) => {
      if (token !== this._panelToken || !node) return;
      this._panelHost?.appendChild(node);
      this._box?.classList.add("neo-lightbox-with-panel");
    };
    if (typeof (panel as Promise<Node | null>).then === "function") {
      (panel as Promise<Node | null>).then(append).catch(() => { /* 侧栏读不到就不占位 */ });
      return;
    }
    append(panel as Node);
  }

  /** 面板内容变化后（如反推完成）由调用方刷新当前侧栏。 */
  refreshPanel(): void {
    const item = this.items[this.index];
    if (item) this._renderPanel(item);
  }

  // item.resolve() 返回可赋给 src 的地址（blob:/http:），加载完成后由本组件回收
  private _loadImageSource(media: HTMLImageElement, item: LightboxItem): void {
    if (!item.resolve) { media.src = item.url; return; }

    const cached = this._resolved.get(item);
    if (cached !== undefined) {
      this._resolved.delete(item);
      const revokeCached = () => URL.revokeObjectURL(cached);
      media.addEventListener("load", revokeCached, { once: true });
      media.addEventListener("error", revokeCached, { once: true });
      media.src = cached;
      return;
    }

    const token = ++this._loadToken;
    const spinner = el("div", { class: "neo-lightbox-spinner" });
    this._stage?.appendChild(spinner);
    const finish = () => { if (spinner.isConnected) spinner.remove(); };
    media.addEventListener("load", finish, { once: true });
    media.addEventListener("error", finish, { once: true });
    item.resolve().then((url) => {
      if (token !== this._loadToken) { URL.revokeObjectURL(url); return; }
      const revoke = () => URL.revokeObjectURL(url);
      media.addEventListener("load", revoke, { once: true });
      media.addEventListener("error", revoke, { once: true });
      media.src = url;
    }).catch(finish);
  }

  private _preloadNeighbors(): void {
    for (const idx of [this.index - 1, this.index + 1]) {
      const neighbor = this.items[idx];
      if (!neighbor?.resolve || this._resolved.has(neighbor)) continue;
      neighbor.resolve().then((url) => {
        if (!this.items.includes(neighbor)) { URL.revokeObjectURL(url); return; }
        this._resolved.set(neighbor, url);
      }).catch(() => { /* 邻居预取失败不影响当前项 */ });
    }
  }

  navigate(direction: number): void {
    const next = this.index + direction;
    if (next < 0 || next >= this.items.length) return;
    this.index = next;
    this._render();
  }

  /* ===== 图片缩放 / 拖拽平移 ===== */

  private _attachZoom(): void {
    const stage = this._stage;
    if (!stage || !this._media || this._media.tagName !== "IMG") return;
    const handlers: ZoomHandlers = {} as ZoomHandlers;

    handlers.wheel = (e: WheelEvent) => {
      e.preventDefault(); e.stopPropagation();
      this._scale = Math.max(0.5, Math.min(5, this._scale + (e.deltaY > 0 ? -0.1 : 0.1)));
      this._applyTransform();
    };
    handlers.down = (e: MouseEvent) => {
      if (this._scale <= 1) return;
      e.preventDefault(); e.stopPropagation();
      this._dragging = true;
      this._dragged = false;
      this._dragStartX = e.clientX - this._panX;
      this._dragStartY = e.clientY - this._panY;
    };
    handlers.move = (e: MouseEvent) => {
      if (!this._dragging) return;
      e.preventDefault(); e.stopPropagation();
      this._panX = e.clientX - this._dragStartX;
      this._panY = e.clientY - this._dragStartY;
      this._dragged = true;
      this._applyTransform();
    };
    handlers.up = () => { this._dragging = false; this._applyTransform(); };
    handlers.leave = () => { this._dragging = false; this._applyTransform(); };

    stage.addEventListener("wheel", handlers.wheel, { passive: false });
    stage.addEventListener("mousedown", handlers.down);
    stage.addEventListener("mousemove", handlers.move);
    stage.addEventListener("mouseup", handlers.up);
    stage.addEventListener("mouseleave", handlers.leave);
    this._zoomHandlers = handlers;
  }

  private _removeZoom(): void {
    const handlers = this._zoomHandlers, stage = this._stage;
    if (!handlers || !stage) return;
    stage.removeEventListener("wheel", handlers.wheel);
    stage.removeEventListener("mousedown", handlers.down);
    stage.removeEventListener("mousemove", handlers.move);
    stage.removeEventListener("mouseup", handlers.up);
    stage.removeEventListener("mouseleave", handlers.leave);
    this._zoomHandlers = null;
  }

  // 缩放/平移跨翻页保持，仅在关闭时复位
  private _resetTransform(): void {
    this._scale = 1;
    this._panX = 0;
    this._panY = 0;
    this._dragging = false;
    this._dragged = false;
  }

  private _applyTransform(): void {
    if (!this._media) return;
    if (this._scale === 1) {
      this._media.style.transform = "none";
      this._media.style.cursor = "default";
    } else {
      this._media.style.transform = `translate(${this._panX}px, ${this._panY}px) scale(${this._scale})`;
      this._media.style.cursor = this._dragging ? "grabbing" : "grab";
    }
  }

  /* ===== 全屏 ===== */

  toggleFullscreen(): void {
    if (!this._box) return;
    if (!document.fullscreenElement) {
      this._box.classList.add("fullscreen-mode");
      this._root?.classList.add("neo-lightbox-fullscreen");
      void this._box.requestFullscreen?.();
    } else {
      this._box.classList.remove("fullscreen-mode");
      this._root?.classList.remove("neo-lightbox-fullscreen");
      void document.exitFullscreen?.();
    }
  }

  close(): this {
    this._removeZoom();
    this._resetTransform();
    this._panelToken++;   // 丢弃尚未返回的异步面板结果
    for (const url of this._resolved.values()) URL.revokeObjectURL(url);
    this._resolved.clear();
    if (this._onKey) { document.removeEventListener("keydown", this._onKey); this._onKey = null; }
    if (this._onFsChange) { document.removeEventListener("fullscreenchange", this._onFsChange); this._onFsChange = null; }
    if (this._root) { this._root.remove(); this._root = null; }
    this.items = [];
    this.index = 0;
    this.actionsProvider = null;
    this.panelProvider = null;
    return this;
  }
}



