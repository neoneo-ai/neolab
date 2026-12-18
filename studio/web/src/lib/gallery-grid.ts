/**
 * gallery-grid.ts — 素材库卡片网格（M9b，M9g 改瀑布流）。
 *
 * 排版：卡片按媒体**真实比例**占位（夹在 3:4 ~ 2:1），装箱交给 lib/gallery-masonry.ts
 * （词库页 M9f 起就用那一份）：列宽固定 280、最多 7 列，卡片按真实高度落进最短列。
 * 本模块只造卡片与容器 —— 不再算列数、不再把卡片塞进列，也不再有「卡宽滑块」：
 * 列宽由装箱器给，宽度由页宽排（M9g 删掉了那个滑块，它只改宽度、不改裁图）。
 *
 * 卡里的图不裁：`.ns-g-media` 是 `object-fit: contain`。M9g 之前是 `cover` + 估出来的
 * 三档比例，竖图被裁成方图 —— 用户要的是「一眼看清这张是什么」。
 * 后端给不出像素的（视频、svg/avif、音频）先按竖档占位，媒体自己到位后由
 * `load` / `loadedmetadata` 写真比例，装箱器观察到卡高变化再重排。
 *
 * 卡片契约与 lib-modal.ts 一致：`.neo-gallery-thumb-container[data-filename][data-subfolder]`
 * 是取用模式认的那两把钥匙，M9b 另给 `data-id` / `data-kind`（后端下发的坐标与类别）。
 *
 * 目录卡与图片卡要一眼分得开：堆叠卡、目录角标、计数、底部名字条、强调色描边、压暗封面，
 * 且目录卡没有删除钮 —— 根里都是用户自己铺的层级，删目录不是素材库该干的事。
 */
import { clear, el } from "../ui";
import { icon } from "./icons";
import {
  dirCoverFor,
  dirMetaText,
  dirTagsOf,
  isCloudId,
  matchesQuery,
  mediaRatioOf,
  thumbPxOf,
  withThumbWidth,
  MASONRY_COLUMN_W,
} from "./gallery-layout";
import { acceptsPick, type PickAccept } from "./lib-modal";
import type { MediaAsset, MediaDir, MediaList } from "../engine";
import { t } from "./i18n";

export interface GalleryGridHooks {
  /** 点开一张素材（灯箱）。 */
  onOpen: (item: MediaAsset) => void;
  /** 进一层目录。 */
  onEnter: (dir: MediaDir) => void;
  /** 删一条素材（确认由调用方弹）。 */
  onDelete?: (item: MediaAsset) => void;
  /** 取用模式：勾选一张。 */
  onPickToggle?: (item: MediaAsset, on: boolean) => void;
  /** 只收得下删除的页才画那颗钮。 */
  deletable?: boolean;
  /** 取用模式：卡片左上角出勾选框。 */
  pickable?: boolean;
  /** 取用模式：这一扇收哪一类（不传 = 媒体全收）。收不下的那一类不出勾选、卡面压暗。 */
  accept?: PickAccept | null;
}

/** 目录卡没有封面时的占位：它不是照片，没封面就方形。 */
const DIR_EMPTY_RATIO = 1;

/** 媒体到位后写真比例：后端给不出像素的那一类（视频 / svg / avif / 云端封面）靠这一发补。
 *  比例写在 `face` 上（给了就用它）—— 目录卡的高度由卡面给，写在图片上量不到。 */
function fitOnLoad(node: HTMLElement, known: boolean, face?: HTMLElement): void {
  if (known) return;
  const write = () => {
    const box = node as HTMLImageElement & HTMLVideoElement;
    const w = box.naturalWidth || box.videoWidth || 0;
    const h = box.naturalHeight || box.videoHeight || 0;
    if (w > 0 && h > 0) (face || node).style.aspectRatio = `${mediaRatioOf(w, h)}`;
  };
  node.addEventListener("load", write, { once: true });
  node.addEventListener("loadedmetadata", write, { once: true });
}


/** 要少动效的用户：这一发不自动播（停在封面上，不抢这一发）。 */
export function prefersReducedMotion(): boolean {
  return typeof matchMedia === "function"
    && matchMedia("(prefers-reduced-motion: reduce)").matches;
}

/** 视口自动播（M9j）：卡片进视野才播，出视野停回第一帧。

    一屏十几路解码同时抢带宽是源端踩过的坑（源端 `studio/gallery.py` 的自动预览同一发），
    这里整页共用一把观察器，只播看得见的那几路。观察器强引用它的目标 —— 整页换掉时不放手
    就会一路累积，`releaseCardPlay` 管这一发。 */
let cardWatcher: IntersectionObserver | null = null;

/** 播一路预览：被拦下多半是解码还没就绪（预览要现压 / 现下载），等第一帧到位追这一发。
 *  不追就是永久静封面 —— 用户看到的「没有自动播」正是这一发缺的。 */
function playCard(movie: HTMLVideoElement): void {
  const done = movie.play?.();
  if (!done || typeof done.catch !== "function") return;
  done.catch(() => {
    if (movie.readyState >= 2 /* HAVE_FUTURE_DATA */) return;
    movie.addEventListener("loadeddata", () => {
      void movie.play?.()?.catch?.(() => { /* 追完还不行就停在封面上 */ });
    }, { once: true });
  });
}

function cardWatcherGet(): IntersectionObserver | null {
  if (typeof IntersectionObserver !== "function") return null;
  if (!cardWatcher) {
    cardWatcher = new IntersectionObserver((rows) => {
      for (const row of rows) {
        const movie = row.target as HTMLVideoElement;
        if (row.isIntersecting) {
          // 静音预览的 play() 不会被策略拦；真被拦（解码没就绪）由 playCard 追一发
          playCard(movie);
        } else {
          movie.pause?.();
          try { movie.currentTime = 0; } catch { /* 元数据还没到，没有第一帧可回 */ }
        }
      }
    }, { rootMargin: "200px 0px", threshold: 0.01 });
  }
  return cardWatcher;
}

function observeCardPlay(node: HTMLVideoElement): void {
  if (prefersReducedMotion()) return;
  cardWatcherGet()?.observe(node);
}

/** 网格重铺前调一发：旧卡全部放手（M9j）。 */
export function releaseCardPlay(): void {
  cardWatcher?.disconnect();
  cardWatcher = null;
}


function faceOf(it: MediaAsset, px: number): Node {
  // 后端说这一类出不了缩略图（svg / avif / 视频 / 音频），就直接吃原文件那条链
  // 缩略图那条按卡面实宽取尺寸（`px`）：后端默认 320 在 150% 缩放的屏幕上是放大铺的 = 糊
  const src = it.thumb_ok && it.url ? withThumbWidth(it.url, px) : it.src;
  const known = it.w > 0 && it.h > 0;
  const style = `aspect-ratio: ${mediaRatioOf(it.w, it.h)}`;
  if (it.kind === "video") {
    // 卡面两条由后端拼好（M9j）：`preview_url` 是 480p/10s 静音小片，`url` 是静封面
    // （本机首帧 / 云端缩略图）。视频位吃视频本体这条老口径不动：静封面走 `poster`，
    // 把 jpg 喂进 `<video src>` 那条路照旧不走（放不出就没有 `loadedmetadata`，比例停在占位档 = 黑边）。
    // 没有预览位就落回 M9j 之前：吃原文件 + `preload=metadata` 让浏览器自己截首帧 ——
    // 本机没有 ffmpeg 时，卡片不该比今天更差。
    const preview = it.preview_url || "";
    const node = el("video", {
      class: "ns-g-media ns-g-video",
      attrs: {
        src: preview || it.src,
        ...(it.url ? { poster: withThumbWidth(it.url, px) } : {}),
        ...(preview ? { loop: "true" } : {}),
        preload: "metadata", playsinline: "true", loading: "lazy", style,
      },
    }) as HTMLVideoElement;
    // 静音与内联播走属性赋值：content attribute 的反射在 WebView 上不一致，
    // 带音轨的预览会被浏览器当"有声播放"整段拒掉
    node.muted = true;
    node.playsInline = true;
    fitOnLoad(node, known);
    if (preview) observeCardPlay(node);
    return node;
  }
  if (it.kind === "audio") {
    // 音频没有画面：方形占位，比例不跟着时长跑（后端不给音频像素）
    return el("div", { class: "ns-g-audio", attrs: { style: "aspect-ratio: 1" } }, [
      el("span", { class: "ns-g-audio-mark" }, [icon("volume", 22)]),
    ]);
  }
  if (it.kind === "text" || it.kind === "json") {
    return el("div", { class: "ns-g-text", attrs: { style: "aspect-ratio: 1" } }, [
      el("span", { class: "ns-g-text-mark" }, [icon(it.kind === "json" ? "list" : "pencil", 20)]),
      el("span", { class: "ns-g-text-name", text: it.basename }),
    ]);
  }
  const node = el("img", {
    class: "ns-g-media",
    attrs: { src, alt: it.basename, loading: "lazy", decoding: "async", style },
  }) as HTMLImageElement;
  fitOnLoad(node, known);
  return node;
}


function assetCard(it: MediaAsset, hooks: GalleryGridHooks, px: number): HTMLElement {
  // 取用模式里收不下的那一类（图格上的视频、视频格上的图）：不出勾选、卡面压暗，
  // 点下去由弹窗外壳拦下来说一句「这一格收不下」—— 铺一颗勾不走、点开又是死路的卡最糟。
  const pickOk = !hooks.pickable || acceptsPick(hooks.accept, it.kind);
  // 勾选框要点在卡上（is-picked 是卡上的态）：卡在这一发之后才建，闭包吃住它就行。
  let card: HTMLElement;
  const face = el("div", { class: "ns-g-face" });
  face.append(faceOf(it, px));
  // 视频角标（M9j）：卡面是一片静封面，要看得见「这一格会动起来」。
  // 要少动效的用户不铺这一枚 —— 那一发根本不自动播，标出来就是骗它。
  if (it.kind === "video" && !prefersReducedMotion()) {
    face.append(el("span", {
      class: "ns-g-kind",
      attrs: { title: it.preview_url ? t("视频：进视野自动播") : t("视频") },
    }, [icon("play", 12)]));
  }
  const kids: Node[] = [face];
  if (hooks.pickable && pickOk) {
    kids.push(el("button", {
      class: "ns-g-check neo-gallery-select-check",
      attrs: { type: "button", title: t("勾选") },
      on: {
        click: (e: Event) => {
          e.stopPropagation();
          const on = card.classList.toggle("is-picked");
          if (hooks.onPickToggle) hooks.onPickToggle(it, on);
        },
      },
    }));
  }
  // 云端坐标是只读根：删除钮不铺（详情里同一发，见 views/assets.ts 的 openLightbox）。
  // 认的是这一条的坐标，不是「当前在哪一层」—— 归类视图里云端条目与本机条目混着铺。
  if (hooks.deletable && hooks.onDelete && !isCloudId(it.id)) {
    kids.push(el("button", {
      class: "ns-g-del",
      attrs: { type: "button", title: t("删除这条素材") },
      on: {
        click: (e: Event) => {
          e.stopPropagation();
          if (hooks.onDelete) hooks.onDelete(it);
        },
      },
    }, [icon("trash", 13)]));
  }
  kids.push(el("span", { class: "ns-g-name", text: it.basename, attrs: { title: it.name } }));
  // 云端条目只留一枚淡云图标：取用与灯箱要按需下载，这一发点到为止（说清落在 title 里）。
  if (isCloudId(it.id)) {
    kids.push(el("span", {
      class: `ns-g-ondisk${it.cached ? " is-on" : ""}`,
      attrs: { title: it.cached ? t("原文件已在本地缓存") : t("取用时才下载原文件") },
    }, [icon("cloud", 11)]));
  }
  // 卡必须最后建：`el` 在创建那一刻就把 children 挂完，先建卡再往数组里 push 是死代码
  // （M9b 起勾选框 / 文件名 / 删除钮 / 云标全数丢在卡外 —— 勾选取用整条路就此断掉）。
  card = el("div", {
    class: `neo-gallery-thumb-container ns-g-card${pickOk ? "" : " is-nopick"}${hooks.pickable && pickOk ? " is-pickable" : ""}`,
    attrs: {
      "data-filename": it.basename,
      "data-subfolder": it.name.includes("/") ? it.name.slice(0, it.name.lastIndexOf("/")) : "",
      "data-id": it.id,
      "data-kind": it.kind,
      "data-card": "asset",
      // 判据与排障都读这一位：卡片占位比例由卡里的媒体带着，不由卡片自己钉
      "data-ratio": `${mediaRatioOf(it.w, it.h)}`,
      ...(pickOk ? {} : { title: t("这一格收不下这一类：点它不取用") }),
    },
    on: { click: () => hooks.onOpen(it) },
  }, kids);
  return card;
}

function dirCard(dir: MediaDir, hooks: GalleryGridHooks, px: number): HTMLElement {
  const cover = dirCoverFor(dir);
  const cloud = isCloudId(dir.id);
  const tags = dirTagsOf(dir);
  // 目录卡按封面自己的比例占位（M9h）：竖封面铺进方卡就是上下各裁一刀。
  // 后端给不出像素的（云端索引不带像素）先按竖档占位，图到位由 `load` 写真比例。
  const known = (dir.cover_w ?? 0) > 0 && (dir.cover_h ?? 0) > 0;
  const ratio = cover ? mediaRatioOf(dir.cover_w ?? 0, dir.cover_h ?? 0) : DIR_EMPTY_RATIO;
  const coverImg = cover
    ? el("img", {
      class: "ns-g-media",
      attrs: { src: withThumbWidth(cover, px), alt: dir.name, loading: "lazy", decoding: "async" },
    }) as HTMLImageElement
    : null;
  const face = el("div", { class: "ns-g-face", attrs: { style: `aspect-ratio: ${ratio}` } }, [
    coverImg || el("div", { class: "ns-g-dir-empty" }, [icon("folder", 26)]),
    el("span", { class: "ns-g-count", text: `${dir.count}` }),
  ]);
  const kids: Node[] = [
    el("span", { class: "ns-g-stack" }),
    face,
    el("span", { class: "ns-g-name", text: dir.name, attrs: { title: dir.id } }),
  ];
  // 云端目录卡多一行标签与缓存标记：这一层有没有把索引取到本地，用户要看得见。
  // 角标不钉在封面上（M9h）：封面是「这一层的脸」，图标跟着标签那一行走；
  // 缓存与否只剩一个点 —— 用户不关心这一发，别和计数抢视野，说清落在 title 里。
  if (cloud) {
    kids.push(el("span", { class: "ns-g-tags" }, [
      el("span", { class: "ns-g-mark", attrs: { title: t("云端目录") } }, [icon("cloud", 11)]),
      ...tags.slice(0, 2).map((tag) => el("span", { class: "ns-g-tag", text: tag })),
      el("span", {
        class: `ns-g-cached${dir.cached ? " is-on" : ""}`,
        attrs: { title: dir.cached ? t("这一层的索引已在本地") : t("这一层还没取过索引") },
      }),
    ]));
  }
  // 自定义目录卡（M9g）：写明它是挂进来的，不是本库那三棵根 —— 摘掉它只摘配置，
  // 目录里的文件归用户自己（title 里带着落点全路径）。
  if (dir.source === "custom") {
    kids.push(el("span", { class: "ns-g-tags" }, [
      el("span", { class: "ns-g-tag is-custom", text: t("自定义") }),
    ]));
  }
  const card = el("div", {
    class: `neo-gallery-thumb-container ns-g-card ns-g-dir${cloud ? " ns-g-cloud" : ""}`,
    attrs: {
      "data-filename": dir.name,
      "data-subfolder": dir.id,
      "data-id": dir.id,
      "data-kind": "dir",
      "data-card": "dir",
      // 目录卡也写占位比例（M9h）：判据读得到「这张卡按封面的哪一档占的位」
      "data-ratio": `${ratio}`,
      title: `${dir.id} · ${dirMetaText(dir)}`,
    },
    on: { click: () => hooks.onEnter(dir) },
  }, kids);
  // 云端索引不带像素：封面到位后由这一发把卡面改成封面的真比例
  if (coverImg) fitOnLoad(coverImg, known, face);
  return card;
}


/** 素材库网格：`render` 吃一页清单，卡片直接铺进容器 —— 装箱由调用方 `attachMasonry` 接管。 */
export function createGalleryGrid(hooks: GalleryGridHooks, columnWidth: number = MASONRY_COLUMN_W): {
  el: HTMLElement;
  render: (payload: MediaList, query?: string) => void;
  append: (payload: MediaList) => void;
  rows: () => MediaAsset[];
} {
  const grid = el("div", { class: "ns-g-grid" });
  let dirs: MediaDir[] = [];
  let items: MediaAsset[] = [];
  let query = "";

  // kind "other"（`.jsonl` 这类认不出的扩展名）永不铺卡：卡面只剩原文件直链 = 一张破图
  const visibleItems = (): MediaAsset[] =>
    items.filter((it) => it.kind !== "other" && matchesQuery(it.name, query));

  // 卡面缩略图的尺寸档（M9k）：装箱器按容器实宽排卡片，缩略图就得跟着实宽取 ——
  // 400 卡宽在 150%~175% 缩放的屏幕上要 580~680 设备像素，后端默认那发 320 是放大铺的（糊）。
  const dpr = typeof devicePixelRatio === "number" ? devicePixelRatio : 1;
  const thumbPx = () => thumbPxOf(grid.clientWidth || columnWidth, dpr, columnWidth);

  function paint(): void {
    const px = thumbPx();
    // 目录在前、条目在后：装箱器按 DOM 顺序逐张放进最矮的一列，这一层顺序就是阅读顺序
    clear(grid);
    releaseCardPlay();   // 旧卡全部放手：观察器强引用着上一批视频，不放手就一路累积（M9j）
    for (const dir of dirs) grid.appendChild(dirCard(dir, hooks, px));
    for (const it of visibleItems()) grid.appendChild(assetCard(it, hooks, px));
  }

  return {
    el: grid,
    render(payload: MediaList, nextQuery = "") {
      dirs = payload.dirs;
      items = payload.items;
      query = nextQuery;
      paint();
    },
    append(payload: MediaList) {
      // 滚动加载：目录只认第一页那份，条目按 id 去重后追加，装箱器观察到增卡自己重排。
      const seen = new Set(items.map((it) => it.id));
      items = [...items, ...payload.items.filter((it) => !seen.has(it.id))];
      paint();
    },
    rows: visibleItems,
  };
}


/** 一页清单里按名字筛（前端侧过滤，不重新请求）：目录不参与过滤，永远在最前。 */
export function filterPage(payload: MediaList, query: string): MediaList {
  const q = query.trim().toLowerCase();
  if (!q) return payload;
  const hit = (name: string) => name.toLowerCase().includes(q);
  return { ...payload, items: payload.items.filter((it) => hit(it.name)) };
}
