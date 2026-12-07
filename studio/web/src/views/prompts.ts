/** 提示词库页（M9f 源端形状）：一条提示词一张卡，卡上铺封面、正文摘要与动作。
 *
 *  逐条照源端 `studio/web/prompt-library/prompt-library.js`：
 *  读侧三发都在本端服务的能力表里（`/studio/prompts/*`：list、cover、previews），离线窗口里
 *  这一页照读、照看封面、照铺摘要；写侧那两发（设封面 / 删提示词）按池子出钮 —— 预设池只读，
 *  界面上不铺一颗只会 403 的钮。
 *  封面是正文旁边的 sidecar（`presets|custom/<扫描名>.jpg`，512px 长边的 JPEG），只有用户点名
 *  那一发才写；出厂预设是代码目录，界面上不铺「设封面 / 删除」，后端同一处也挡（403）。
 *  卡片上的正文摘要按页批量取（一次最多那一页的条数），整篇正文仍是「填入 / 复制」那一发才读。
 *  筛子条一排是池子、来源、排序与标签词表（排序吃条目自己的文件时间，标签词表从条目标签的频次来），
 *  一屏 24 张卡，滚到底那一发才追加下一屏；列表到位之前网格铺一屏骨架卡。
 *  标题行行尾那枚「刷新」先把云端索引整片强制重拉，再重读列表：卡片上的云端图与预览配对只读
 *  磁盘上那份目录索引缓存，不发这一发，云端刚发布的卡可以整天不动。
 *  「填入绘画页 / 填入视频页」走交接槽（lib/prompts-view.ts 的 setPromptHandoff），与增强页把
 *  回话填回页面是同一发落点。「设为封面」开素材库时先铺这条的出图搜索词。
 *  纯逻辑（池子、筛子、排序、词表、图位来路、媒体位比例）在 lib/prompts-view.ts，这一份只管请求与 DOM。 */
import { studio, type PromptEntry } from "../engine";
import { button, clear, el, field, modal, select, textarea, textInput, toast } from "../ui";
import { icon, setIconLabel } from "../lib/icons";
import { errText } from "../composer";
import { attachMasonry } from "../lib/gallery-masonry";
import { Lightbox, type LightboxItem } from "../lib/lightbox";
import { openMaterialPicker } from "./assets";
import {
  CARD_COLUMN_WIDTH, CARD_MAX_COLUMNS, PAGE_SIZE, POOL_FILTERS, PREVIEW_BATCH,
  SORT_FILTERS, SOURCE_FILTERS, TAG_FILTER_LIMIT, agoText,
  cardBadges, cardCoverSrc, cardOriginalSrc, cardPreviewMedia, cardTitle, countText,
  coverSearchTerm, emptyStateText, filterPromptCards, mediaHeightRatio, poolLabel, poolOf,
  setPromptHandoff, sortLabel, sourceLabel, topTags,
  type PromptPool, type PromptSort, type PromptSource,
} from "../lib/prompts-view";
import { t, tf } from "../lib/i18n";

export async function renderPrompts(host: HTMLElement): Promise<void> {
  const el2 = el;   // 源端宿主吃注入的 $el；这里直接吃 ui.el，形状一致
  let items: PromptEntry[] = [];
  let note = "";         // 列表读取失败那一发落在网格上的话
  let armedDelete = "";  // 删除要按两次：这一条已 armed，再按一次才真删
  let query = "";
  let tag = "all";                     // 标签筛子选中那一发
  let shown = 0;                       // 已铺进网格的条数：滚到底才追加下一屏
  const previews = new Map<string, { mtime: number; text: string }>();   // 扫描名 → {mtime, text}

  const body = el2("div", { class: "ns-pl-body" });
  const grid = el2("div", { class: "ns-pl-grid" });
  const noteEl = el2("div", { class: "ns-pl-note" });   // 空池 / 读取失败那句话落在网格之外：瀑布流只装箱卡片
  const moreEl = el2("div", { class: "ns-pl-more" });   // 底部那一行：还有下一屏是「载入更多…」，铺完是「已全部 N 条」
  body.append(grid, noteEl, moreEl);
  attachMasonry(grid, CARD_COLUMN_WIDTH, CARD_MAX_COLUMNS);
  const countEl = el2("span", { class: "ns-pl-count" });

  // 卡片预览进视野才挂 src：一屏十几条视频，同时挂着就是十几路解码一起抢这一发带宽
  const previewObserver = typeof IntersectionObserver === "function"
    ? new IntersectionObserver((rows) => {
      for (const row of rows) {
        if (row.isIntersecting) {
          const video = row.target as HTMLVideoElement;
          if (!video.src && video.dataset.src) video.src = video.dataset.src;
          void video.play?.()?.catch?.(() => { });
        } else (row.target as HTMLVideoElement).pause?.();
      }
    }, { root: body, threshold: 0.4 })
    : null;
  // 滚到底那一发才追加下一屏：观察者吃这一页自己的滚动容器，底部那一行进视野就补一屏
  const moreObserver = typeof IntersectionObserver === "function"
    ? new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting)) appendMore();
    }, { root: body, rootMargin: "300px 0px" })
    : null;
  moreObserver?.observe(moreEl);

  const search = el2("input", {
    class: "ns-pl-search",
    attrs: { type: "text", placeholder: t("搜索提示词与标签…") },
  }) as HTMLInputElement;
  search.addEventListener("input", () => {
    query = search.value;
    render();
    body.scrollTop = 0;
  });
  const poolChips = chips(POOL_FILTERS, poolLabel, () => render());
  const sourceChips = chips(SOURCE_FILTERS, sourceLabel, () => render());
  const sortChips = chips(SORT_FILTERS, sortLabel, () => render());
  const tagBox = el2("div", { class: "ns-pl-chips ns-pl-tagbox" });   // 词表随这一份列表铺，重新读取才重铺
  // 刷新是一发动作，图标旁要有字（图标 + 文案那枚钮走 icons.ts 的 setIconLabel）：
  // 这一位在顶栏行尾，纯图标会被读成列表控件
  const refresh = el2("button", {
    class: "ns-pl-btn ns-pl-refresh",
    attrs: { type: "button", title: t("重拉云端预设索引并重读提示词列表") },
  }) as HTMLButtonElement;
  setIconLabel(refresh, "refresh", t("刷新"), 14);
  refresh.onclick = () => void refreshAll();
  // 写侧那一发（M11）：词库页自己就能存一条，不绕到生成页「先出一发再存」
  const saveBtn = button(t("新建提示词"), () => void openSaveModal(), "primary");
  saveBtn.classList.add("ns-pl-save");

  const page = el2("div", { class: "ns-prompt-library" }, [
    el2("div", { class: "ns-pl-top" }, [
      el2("h2", { class: "ns-pl-h1", text: t("提示词库") }),
      countEl, saveBtn, refresh,
    ]),
    el2("div", { class: "ns-pl-bar" }, [search, poolChips.box, sourceChips.box, sortChips.box, tagBox]),
    body,
  ]);
  clear(host);

  /** 一排单选筛子：点一颗就把这一排的 is-on 挪过去，选中的值由 value 读。
   *  文案吃 prompts-view 那一层的 label 函数（认语言在渲染这一发才发生）。 */
  function chips<T extends string>(values: T[], label: (v: T) => string, onPick: () => void) {
    const box = el2("div", { class: "ns-pl-chips" });
    let value: T = values[0];
    for (const v of values) {
      const b = el2("button", {
        class: "ns-pl-chip is-on",
        text: label(v),
        attrs: { type: "button", "aria-pressed": "true" },
      });
      b.dataset.value = v;
      b.onclick = () => {
        value = v;
        for (const c of Array.from(box.children) as HTMLElement[]) {
          const on = c.dataset.value === v;
          c.classList.toggle("is-on", on);
          c.setAttribute("aria-pressed", String(on));
        }
        onPick();
        body.scrollTop = 0;   // 换筛子就是换了一叠：滚在下面的视口留在空档上
      };
      box.appendChild(b);
    }
    return { box, get value(): T { return value; } };
  }

  /** 标签筛子：词表从这一份列表的标签里来，点一颗就只留带那一发的条目。
   *  词表只有一颗标签就不铺这一排——一颗筛子筛不出任何东西。 */
  function renderTagChips(rows: PromptEntry[]): void {
    tagBox.textContent = "";
    tag = "all";
    const words = topTags(rows, TAG_FILTER_LIMIT);
    if (words.length < 2) return;
    for (const w of ["all", ...words]) {
      const on = w === "all";
      const b = el2("button", {
        class: "ns-pl-chip" + (on ? " is-on" : ""),
        text: w === "all" ? t("全部标签") : w,
        attrs: { type: "button", "aria-pressed": String(on) },
      });
      b.dataset.value = w;
      b.onclick = () => {
        tag = w;
        for (const c of Array.from(tagBox.children) as HTMLElement[]) {
          const hit = c.dataset.value === w;
          c.classList.toggle("is-on", hit);
          c.setAttribute("aria-pressed", String(hit));
        }
        render();
        body.scrollTop = 0;
      };
      tagBox.appendChild(b);
    }
  }

  /** 列表到位之前铺一屏卡形占位：瀑布流先有一屏的形状，比一句「加载中…」更说得清在等什么。 */
  function skeleton(): void {
    grid.textContent = "";
    for (let i = 0; i < PAGE_SIZE; i++) {
      grid.appendChild(el2("div", { class: "ns-pl-card ns-pl-skel" }, [
        el2("div", { class: "ns-pl-skel-media" }),
        el2("div", { class: "ns-pl-skel-line is-name" }),
        el2("div", { class: "ns-pl-skel-line" }),
        el2("div", { class: "ns-pl-skel-line is-short" }),
      ]));
    }
  }

  // 动作排在卡片身上是开灯箱的落点，点动作排的那一发不冒到卡片上
  // 文案在调用点就翻（t 在渲染这一发才认语言），这一层只管图标与落点
  function action(iconKey: string, label: string, onClick: (btn: HTMLElement) => void): HTMLElement {
    const b = el2("button", {
      class: "ns-pl-btn", attrs: { type: "button", title: label },
    }, [icon(iconKey, 13)]);
    b.onclick = (e: Event) => { e.stopPropagation(); onClick(b); };
    return b;
  }

  async function textOf(name: string): Promise<string> {
    const data = await studio.promptsLoad(name);
    const text = String(data?.text || "");
    if (!text.trim()) throw new Error(t("这条提示词是空的"));
    return text;
  }

  /** 填页那一发认池子：视频条只给填入视频页，图像条只给填入绘画页。 */
  async function fillPage(mode: "paint" | "video", name: string): Promise<void> {
    try {
      const text = await textOf(name);
      if (!setPromptHandoff(mode === "video" ? "video" : "image", text, name)) {
        toast(t("这条提示词是空的：正文读不到，填进框里也没法生成"));
        return;
      }
      location.hash = mode === "video" ? "/video" : "/image";
      toast(mode === "video" ? t("已填入视频页") : t("已填入绘画页"));
    } catch (e) { toast(`${t("填入失败")}：${errText(e)}`); }
  }

  async function copyText(name: string): Promise<void> {
    try {
      await navigator.clipboard.writeText(await textOf(name));
      toast(t("提示词已复制"));
    } catch (e) { toast(`${t("复制失败")}：${errText(e)}`); }
  }

  /** 素材库只放行图片：本端没有视频抽帧那条口（源端 `video_thumb` 在迁移表里是砍掉的），
   *  「设封面」这一发只能钉一张静图。会动的封面另有来路 —— 云端镜像写的那条指针
   *  （`cover_media.kind === "video"`），卡片照播，见 cardPreviewMedia。
   *  开窗先铺这条的出图搜索词：素材库靠它筛出这条自己的出图。 */
  async function pickCover(name: string): Promise<void> {
    // 先读这条的正文：素材库靠它筛出这条自己的出图，正文读不到就不开窗
    let term;
    try { term = coverSearchTerm(await textOf(name)); }
    catch (e) { toast(`${t("封面设置失败")}：${errText(e)}`); return; }
    const rows = await openMaterialPicker({
      label: t("挑一张当封面"),
      accept: "image",
      query: term,
    });
    const src = rows[0];
    if (!src?.id && !src?.name) return;
    // 坐标一律吃 `<根名>/<相对路径>`：take 交回的 id 才是全坐标，name 是根内相对名（少一段根名）
    const coord = String(src.id || src.name);
    const at = coord.lastIndexOf("/");
    try {
      const res = await studio.promptsSetCover(name, {
        filename: at < 0 ? coord : coord.slice(at + 1),
        subfolder: at < 0 ? "" : coord.slice(0, at),
      });
      toast(t("已设为提示词封面"));
      void res;
      await loadList();
    } catch (e) { toast(`${t("封面设置失败")}：${errText(e)}`); }
  }

  async function removePrompt(name: string, btn: HTMLElement): Promise<void> {
    if (armedDelete !== name) {
      armedDelete = name;
      btn.textContent = t("确认删除");
      btn.title = t("再按一次删除这条提示词与它的封面");
      return;
    }
    try {
      await studio.promptsDelete(name);
      armedDelete = "";
      toast(t("已删除提示词"));
      await loadList();
    } catch (e) { toast(`${t("删除失败")}：${errText(e)}`); }
  }


  /** 云端预设只读那一行：卡上与灯箱侧栏共用同一句。两颗写侧钮不铺是「挡」，这一行是「说」——
   *  对着一张没有删除钮的卡片猜为什么没有，比铺一颗点了必红的钮更糟，所以口径要写在界面上。
   *  后端同一处也挡（403 prompts_readonly_pool）：镜像每轮会把云端还在的条目补回来，
   *  本地删了下一轮就回来，这一池从设计上就不给删。 */
  function readonlyNote(): HTMLElement {
    return el2("span", {
      class: "ns-pl-readonly",
      attrs: { title: t("云端预设由镜像写入，不能设封面，也不能删除") },
      text: t("云端预设只读"),
    });
  }

  /** 一张卡：版式照源端 card()。封面自动播两条链都认（见 mediaTile 与 cardPreviewMedia）：
   *  云端预设走 480p 预览，自定义走封面指针那条本地成片；没有画面就铺文字位，
   *  这一页不铺假缩略图，也不给空卡留一整档空档。 */
  function card(it: PromptEntry): HTMLElement {
    const name = String(it.name);
    const shownName = cardTitle(name);
    const writable = it.source !== "presets";
    const kids: Node[] = [];
    const preview = cardPreviewMedia(it);
    const coverSrc = cardCoverSrc(it);
    const head = el2("div", { class: "ns-pl-head" }, [
      el2("div", { class: "ns-pl-name", attrs: { title: name }, text: shownName }),
      el2("div", { class: "ns-pl-badges" },
        cardBadges(it).map((s) => el2("span", { class: "ns-pl-badge", text: s }))),
    ]);
    if (coverSrc) {
      kids.push(mediaTile(it, coverSrc, preview));
      kids.push(head);
    } else {
      // 没有画面的卡先认名字：这一张没有画面压住顶部，名字落在最上方，下面才是正文那一格
      kids.push(head);
      kids.push(textTile(name));   // 摘要位在文字位里，下面不再铺一次
    }
    // 摘要位先空着：正文按页那一发回来才填，:empty 把这一位整位收掉，卡片落名字与标签
    if (coverSrc) kids.push(el2("div", { class: "ns-pl-excerpt", text: previews.get(name)?.text || "" }));
    const tags = (it.tags || []).slice(0, 3);
    if (tags.length) {
      kids.push(el2("div", { class: "ns-pl-tags" },
        tags.map((s) => el2("span", { class: "ns-pl-tag", text: s }))));
    }
    kids.push(el2("div", { class: "ns-pl-foot" }, [
      el2("span", {
        class: "ns-pl-src",
        text: `${writable ? t("自定义") : t("预设")} · ${agoText(Number(it._mtime ?? it.modified ?? 0))}`,
      }),
      // 预设池没有下面那两颗钮：把「为什么没有」写在同一行，不让人对着卡片猜
      ...(writable ? [] : [readonlyNote()]),
      // 填页那一发认池子：视频条只给填入视频页，图像条只给填入绘画页，卡上不留一颗用不上的钮
      el2("div", { class: "ns-pl-actions" }, [
        poolOf(name) === "video"
          ? action("film", t("填入视频页"), () => void fillPage("video", name))
          : action("sparkles", t("填入绘画页"), () => void fillPage("paint", name)),
        action("copy", t("复制这条提示词全文"), () => void copyText(name)),
        ...(writable ? [action("image", t("设为封面"), () => void pickCover(name))] : []),
        ...(writable ? [action("trash", t("删除"), (b) => void removePrompt(name, b))] : []),
      ]),
    ]));
    // 有画面的卡整张点开灯箱（见 openCardLightbox）；文字位卡片没有可放的画面，不铺这一发
    const viewable = Boolean(coverSrc);
    const cardEl = el2("div", {
      class: "ns-pl-card" + (viewable ? " is-viewable" : ""),
      ...(viewable
        ? { attrs: { title: t("点击放大查看") }, on: { click: () => openCardLightbox(it) } }
        : {}),
    }, kids);
    cardEl.dataset.name = name;   // 摘要回填认这一位：只落在还挂在网格上的那张卡
    return cardEl;
  }

  /** 没有画面的卡铺文字位：正文摘要那一格，不铺假缩略图（摘要位仍是 .ns-pl-excerpt，
   *  按页那一发照同一发回填）。池子标签在上方那两枚徽标里，这一格不再铺第二枚同样的标签。 */
  function textTile(name: string): HTMLElement {
    return el2("div", { class: "ns-pl-tile" }, [
      el2("div", { class: "ns-pl-excerpt", text: previews.get(name)?.text || "" }),
    ]);
  }

  host.appendChild(page);


  /** 媒体位：高度跟着画面朝向的那一档（见 bindMediaRatio），横版裁切铺满、竖版整宽；
   *  铺预览位时带一枚播放角标，与素材方块那枚同一口径。 */
  function mediaTile(
    it: PromptEntry, coverSrc: string, preview: ReturnType<typeof cardPreviewMedia>,
  ): HTMLElement {
    const wrap = el2("div", { class: "ns-pl-media" });
    const face = preview ? previewVideo(preview, coverSrc) : coverImage(coverSrc);
    wrap.append(face);
    // 少动效那条路不挂 src（见 previewVideo），没有要播的片就不铺这枚角标
    if (face.dataset.src) wrap.append(el2("span", { class: "ns-pl-kind" }, [icon("play", 12)]));
    bindMediaRatio(wrap, face, coverSrc, it.cover_media);
    return wrap;
  }

  /** 媒体位的高度认画面朝向：横版裁到 3/4 卡宽，竖版整宽、最长 2 倍卡宽（9:16 整幅进位，
   *  长截图不铺成长条）。尺寸优先吃写封面那一步记在指针里的 w/h —— 卡片落位就定高，
   *  瀑布流不在画面到位之后整页重排。云端那条媒体与出厂目录封面没有这份记录，退回探测：
   *  图在 load 认，视频在 loadedmetadata 认；预览位先探它那张 poster —— poster 就是这条的封面，
   *  比例与成片一致，等 metadata 的话竖版卡会先以 4:3 落位、片头一齐来整页重排。
   *  卡片随之长高，瀑布流的 ResizeObserver 接住这一发重排。 */
  function bindMediaRatio(
    wrap: HTMLElement, face: HTMLElement, coverSrc: string,
    known?: PromptEntry["cover_media"],
  ): void {
    const fit = (w?: number, h?: number): boolean => {
      const height = mediaHeightRatio(Number(w || 0), Number(h || 0));
      if (!height) return false;
      wrap.style.aspectRatio = `1 / ${Number(height.toFixed(4))}`;
      return true;
    };
    if (fit(known?.w, known?.h)) return;
    if (face.tagName === "VIDEO") {
      const movie = face as HTMLVideoElement;
      movie.addEventListener("loadedmetadata", () => fit(movie.videoWidth, movie.videoHeight));
      if (!coverSrc) return;
      const poster = document.createElement("img");
      poster.onload = () => fit(poster.naturalWidth, poster.naturalHeight);
      poster.src = coverSrc;
      return;
    }
    const img = face as HTMLImageElement;
    img.addEventListener("load", () => fit(img.naturalWidth, img.naturalHeight));
  }

  /** 封面取不到就换一个缓存键重取一次：`v=` 是封面 mtime，长周期缓存把服务重启窗口里那次失败的
   *  响应钉在原 URL 上，浏览器不再发请求，卡片便一直空着。查询参数一变就是新的缓存键，
   *  浏览器必须重新取图。第二次仍失败连图位一起收掉——只摘 <img> 的话，
   *  .ns-pl-media 那一段 raised 底色就是一段谁都不认得的空档。 */
  function coverImage(src: string): HTMLImageElement {
    const img = el2("img", {
      class: "ns-pl-cover", attrs: { loading: "lazy", alt: "", src },
    }) as HTMLImageElement;
    img.onerror = () => {
      if (img.dataset.probed) { (img.parentElement || img).remove(); return; }
      img.dataset.probed = "1";
      img.setAttribute("src", `${src}${src.includes("?") ? "&" : "?"}r=${Date.now()}`);
    };
    return img;
  }

  /** 预览位：<video> 先只带 poster，src 由视野观察者挂上（两条链的地址都在 cardPreviewMedia 里定）；
   *  要少动效的用户就停在封面上。 */
  function previewVideo(
    preview: NonNullable<ReturnType<typeof cardPreviewMedia>>, poster: string,
  ): HTMLVideoElement {
    const video = el2("video", {
      class: "ns-pl-preview",
      attrs: { poster, preload: "none", autoplay: "true" },
    }) as HTMLVideoElement;
    // 静音/循环/内联播按属性赋值：content attribute 的反射在 WebView 上不一致，
    // 带音轨的预览会被浏览器当有声播放整段拒掉
    video.muted = true;
    video.loop = true;
    video.playsInline = true;
    video.setAttribute("playsinline", "");
    if (typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches) {
      return video;
    }
    video.dataset.src = preview.src;
    previewObserver?.observe(video);
    return video;
  }


  /** 灯箱里那一条：播与放的都是本体，不是卡片那一格那一发（云端图像走 512 缩略图代理、
   *  云端视频走 480p 预览，本体的口径见 cardCoverSrc 与 cardOriginalSrc）。 */
  function lightboxItem(it: PromptEntry): LightboxItem | null {
    const preview = cardPreviewMedia(it);
    const url = preview ? preview.original : cardOriginalSrc(it);
    if (!url) return null;
    return { raw: it, kind: preview ? "video" : "image", url, title: cardTitle(String(it.name)) };
  }

  /** 卡片整张点开灯箱：←/→ 在当前筛子那叠有画面的卡之间翻，文字位卡片不进这一叠。 */
  function openCardLightbox(it: PromptEntry): void {
    const rows = filteredRows().map(lightboxItem).filter(Boolean) as LightboxItem[];
    const index = rows.findIndex((x) => String((x.raw as PromptEntry)?.name) === String(it.name));
    if (index < 0) return;
    Lightbox.open({
      items: rows,
      index,
      actions: (item) => lightboxActions(item.raw as PromptEntry),
      panel: (item) => lightboxPanel(item.raw as PromptEntry),
    });
  }

  /** 灯箱底栏的动作与卡上同一口径，认这条的池子：视频条只有填入视频页，图像条只有填入绘画页。 */
  function lightboxActions(it: PromptEntry) {
    const name = String(it.name);
    const fill = poolOf(name) === "video"
      ? { icon: "film", label: t("填入视频页"), title: t("填入视频页"), onClick: () => void fillPage("video", name) }
      : { icon: "sparkles", label: t("填入绘画页"), title: t("填入绘画页"), onClick: () => void fillPage("paint", name) };
    const acts = [
      fill,
      { icon: "copy", label: t("复制全文"), title: t("复制这条提示词全文"), onClick: () => void copyText(name) },
    ];
    if (it.source !== "presets") {
      acts.push({ icon: "image", label: t("设为封面"), title: t("设为封面"), onClick: () => void pickCover(name) });
    }
    return acts;
  }

  /** 灯箱侧栏：这条的标签与全文（正文走 loadPrompt 那一发，读不到就只铺标签，全空就不占位）。 */
  async function lightboxPanel(it: PromptEntry): Promise<HTMLElement | null> {
    const box = el2("div", { class: "neo-lightbox-panel-body" });
    const tags = it.tags || [];
    if (tags.length) box.appendChild(el2("div", { class: "neo-lightbox-panel-tags" },
      tags.map((s) => el2("span", { class: "neo-lightbox-panel-tag", text: s }))));
    let text = "";
    try { text = String((await studio.promptsLoad(String(it.name)))?.text || ""); }
    catch { /* 正文读不到就只铺标签 */ }
    const lines = text.split(/\n+/).map((s) => s.trim()).filter(Boolean);
    if (lines.length) box.appendChild(el2("div", { class: "neo-lightbox-panel-plain" },
      lines.map((s) => el2("div", { class: "neo-lightbox-panel-line", text: s }))));
    if (!box.childNodes.length) return null;
    return el2("div", { class: "neo-lightbox-panel-inner" }, [
      el2("div", { class: "neo-lightbox-panel-header" }, [
        el2("span", { class: "neo-lightbox-panel-title", text: t("提示词全文") }),
        el2("span", {
          class: "ns-pl-src",
          text: `${it.source === "presets" ? t("预设") : t("自定义")} · ${agoText(Number(it._mtime ?? it.modified ?? 0))}`,
        }),
        // 灯箱底栏同样不铺写侧钮（见 lightboxActions）：侧栏这一行把口径说出来
        ...(it.source === "presets" ? [readonlyNote()] : []),
      ]),
      box,
    ]);
  }


  /** 摘要按页取：只发这一页缺的那几个名字，回填只落在还挂在网格上的那张卡。 */
  async function fillPreviews(rows: PromptEntry[]): Promise<void> {
    const stamps = new Map<string, number>();
    const missing: string[] = [];
    for (const it of rows) {
      const name = String(it.name);
      const stamp = Number(it._mtime ?? it.modified ?? 0);
      stamps.set(name, stamp);
      if (previews.get(name)?.mtime === stamp) continue;
      if (missing.length < PREVIEW_BATCH) missing.push(name);   // 与服务端那一发的上限同口径
    }
    if (!missing.length) return;
    const got = await studio.promptsPreviews(missing);
    const table = got?.previews || {};
    if (!Object.keys(table).length) return;
    const slots = new Map<string, HTMLElement>();
    for (const cardEl of Array.from(grid.children) as HTMLElement[]) {
      if (cardEl.classList?.contains("ns-pl-card") && cardEl.dataset.name) slots.set(cardEl.dataset.name, cardEl);
    }
    for (const [name, text] of Object.entries(table)) {
      previews.set(name, { mtime: stamps.get(name) ?? 0, text });
      const slot = slots.get(name)?.querySelector(".ns-pl-excerpt");
      if (slot) slot.textContent = text;
    }
  }

  function render(): void {
    previewObserver?.disconnect();   // 重画即换卡：旧卡上的观察者不留
    const rows = filteredRows();
    shown = 0;
    grid.textContent = "";
    countEl.textContent = countText(rows);
    if (note) { noteEl.textContent = note; renderMore(rows.length); return; }
    noteEl.textContent = rows.length ? "" : emptyStateText({ query, total: rows.length });
    armedDelete = "";   // 重画即 disarm：armed 的那一发不能挂到重画后的卡片上
    appendPage(rows);
  }

  /** 当前搜索词与筛子筛出来的那一叠。 */
  function filteredRows(): PromptEntry[] {
    return filterPromptCards(items, {
      query, pool: poolChips.value as PromptPool, source: sourceChips.value as PromptSource,
      tag, sort: sortChips.value as PromptSort,
    });
  }

  /** 滚到底那一发：追加下一屏；整叠已在手里，这一发只往网格里补卡。 */
  function appendMore(): void {
    const rows = filteredRows();
    if (shown >= rows.length) { renderMore(rows.length); return; }
    appendPage(rows);
  }

  function appendPage(rows: PromptEntry[]): void {
    const batch = rows.slice(shown, shown + PAGE_SIZE);
    shown += batch.length;
    for (const it of batch) grid.appendChild(card(it));
    void fillPreviews(batch);
    renderMore(rows.length);
    // 底部那一行还在视野里就接着补：IntersectionObserver 只在相交状态变化时回调，
    // 不重新观察的话铺完一屏就停在「载入更多…」上，用户得再滚一下才动
    moreObserver?.unobserve(moreEl);
    if (shown < rows.length) moreObserver?.observe(moreEl);
  }

  function renderMore(total: number): void {
    moreEl.textContent = !total ? ""
      : shown >= total ? tf("已全部 {0} 条", total) : t("载入更多…");
  }

  /** 存一条提示词（M11 写侧）：只写自定义池，`video` 那一档落 `custom/video/`（生视频页的词落点）。
   *  同名后端追加 `-1` / `-2` 并回报 `renamed` —— 这一发要说清存成了哪一条，不静默改名。 */
  function openSaveModal(seed = "", source: "custom" | "video" = "custom"): void {
    const nameIn = textInput("", { placeholder: t("名字（就是落盘文件名）") });
    const textIn = textarea(seed, 12);
    const poolSel = select([
      { value: "custom", label: t("自定义 · 图像（填入生图页）") },
      { value: "video", label: t("自定义 · 视频（填入生视频页）") },
    ], source);
    const form = el2("div", { class: "ns-pl-editor" }, [
      field(t("名字"), nameIn, t("落盘文件名：同名后端追加 -1 / -2，不覆盖已有的那条")),
      field(t("落在哪一池"), poolSel, t("预设池只读：界面写进去的词一律落自定义池")),
      field(t("正文"), textIn),
    ]);
    const win = modal({ title: t("新建提示词"), body: form, width: 640, storageKey: "neo_studio_prompt_save" });
    /** 一次开一份、关一份就摘掉：只 close() 会把一份份隐藏层堆在 body 上。
     *  关闭的三条路（Esc / 右上角 × / 点遮罩）都落在 modal 内部的 close 上，这一发盯着 ns-hidden
     *  摘 DOM —— 自己挂一个 Esc 监听只堵得住一条路，另两条会把隐藏层与监听一起留在 body 上。 */
    const reaper = new MutationObserver(() => {
      if (!win.root.classList.contains("ns-hidden")) return;
      reaper.disconnect();
      win.root.remove();
    });
    const closeWin = (): void => win.close();
    const save = button(t("保存"), () => void doSave(), "primary") as HTMLButtonElement;
    form.appendChild(el("div", { class: "ns-pl-editor-actions" }, [
      save, button(t("关闭"), closeWin),
    ]));
    document.body.appendChild(win.root);
    reaper.observe(win.root, { attributes: true, attributeFilter: ["class"] });
    win.open();

    async function doSave(): Promise<void> {
      const text = textIn.value.trim();
      if (!text) { toast(t("正文是空的：存进去是一条空提示词")); return; }
      save.disabled = true;
      try {
        const res = await studio.promptsSave(nameIn.value.trim(), text, poolSel.value as "custom" | "video");
        toast(res.renamed ? tf("已存为「{0}」（同名追加了序号）", res.name) : tf("已存为「{0}」", res.name));
        closeWin();
        await loadList();
      } catch (exc) {
        toast(`${t("保存失败")}：${errText(exc)}`);
      } finally {
        save.disabled = false;
      }
    }
  }

  async function loadList(): Promise<void> {
    skeleton();
    noteEl.textContent = "";
    countEl.textContent = "";
    moreEl.textContent = "";
    note = "";
    shown = 0;
    try {
      const res = await studio.promptsList();
      items = Array.isArray(res?.prompts) ? res.prompts : [];
    } catch (e) {
      // 服务不在与词库真空是两件事：这一发必须点明「要服务在跑」，不能被一句「词库是空的」盖过去
      items = [];
      note = errText(e);
    }
    renderTagChips(items);
    render();
  }

  /** 刷新那一发：先强制重拉云端索引（主索引 + 逐目录索引），再重读列表。
   *  只重读列表不够——卡片上的云端图与预览配对吃的是磁盘上那份目录索引缓存，主索引在进程里
   *  按 sync_interval_hours（缺省 24 小时）缓存，云端刚发布的卡在两页上都可以一发都不动。
   *  云端提示词目录同一发镜像进提示词池：池子那批 .txt 才是卡片单位，云端新发的条补进池子、
   *  云端删掉的条从池子里收掉，数量与旧卡才会跟着这一发变。在飞时这颗钮收着：一发在路上就不排第二发。 */
  async function refreshAll(): Promise<void> {
    if (refresh.disabled) return;
    refresh.disabled = true;
    refresh.classList.add("is-busy");
    let cloud: {
      ok: boolean; dirs?: number; items?: number; refreshed?: number;
      imported?: number; pruned?: number; reason?: string; message?: string;
    } = { ok: false };
    try {
      const st = await studio.cloudRefresh("");
      const mirror = st.mirror;
      cloud = {
        ok: true, dirs: st.dirs, items: st.items_total, refreshed: st.dirs_cached,
        imported: Number(mirror?.added) || 0, pruned: Number(mirror?.removed) || 0,
      };
    } catch (e) {
      const code = (e as { code?: string })?.code || "";
      cloud = {
        ok: false,
        reason: code === "cloud_disabled" ? "not_configured"
          : (code === "cloud_offline" || code === "service_unreachable") ? "offline" : "network",
        message: errText(e),
      };
    }
    await loadList();
    refresh.classList.remove("is-busy");
    refresh.disabled = false;
    if (cloud.ok) {
      // 云端提示词目录这一发镜像进了提示词池：条数变了才报这一步，一条没动就只报索引
      const mirror = (cloud.imported || cloud.pruned)
        ? tf("，云端提示词 +{0} / -{1}", cloud.imported || 0, cloud.pruned || 0) : "";
      toast(tf("已刷新：{0} 个云端目录 / {1} 项（重拉 {2} 个目录索引）",
        cloud.dirs || 0, cloud.items || 0, cloud.refreshed || 0) + mirror);
    } else if (cloud.reason === "not_configured") {
      toast(t("未配置云端预设，已重读本地列表"));
    } else if (cloud.reason === "offline") {
      toast(t("云端索引需要服务运行，已重读本地列表"));
    } else {
      toast(`${t("刷新云端索引失败")}：${cloud.message}`);
    }
  }

  await loadList();
}

