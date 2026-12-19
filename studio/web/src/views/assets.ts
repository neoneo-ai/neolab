/**
 * assets.ts — 素材库页与「挑素材」取用链（M9f：合并根 + 全库归类视图；M9g：自定义目录 + 瀑布流）。
 *
 * 两个 tab：素材（一个 tab 看三样 —— 素材库 / 输入素材 / 云端素材，加上用户挂进来的目录）与产物。
 * 坐标只有一个 `id`（`<root>/<相对路径>`）—— 后端给什么就传什么，前端不拼路径、不判扩展名。
 * 直链一律吃后端下发的 `url` / `src`（token 只有服务端知道，手拼的址在配对端上就是破图）。
 *
 * 自定义目录（M9g）：根名两拨 —— 固定四棵写死在 `ROOT_LABEL`，自定义的（`d-<10 hex>`）由
 * `/studio/media/roots` 现给。这一页的根闸（面包屑、打开根目录、只读闸）都认这两拨；
 * 「管理素材目录」弹窗只开在素材库页（取用浮层里不开），摘掉一条只摘配置、不删磁盘文件。
 *
 * 归类视图（`视频 128` 那一排 chip）是**看的一面**，不是本页过滤：它聚合整个 tab 的根
 * （素材 = 素材库 + 输入 + 云端已缓存 + 自定义目录；产物 = 产物根），文件不搬、目录不建。条目复用现有
 * 坐标 —— 缩略图、灯箱、取用、删除一行都不新增，云端条目走 `local=1` 只吃本机缓存那份。
 *
 * 这一页同时是「挑素材」那扇浮层的本体：编辑页的原图位、出片页的参考位都开同一副面板，
 * 差别只在 pickable（卡片出勾选、底部出取用条）与 accept（只收图 / 只收视频 / 只收音频）。
 * 取用一律走 `POST /studio/media/take`：把选中的文件落进输入根，交回引擎能直接吃的 path。
 *
 * 目录卡只进不出：根里都是用户自己铺的层级，删目录不是素材库该干的事，卡片上也就没有删除钮。
 */
import {
  openDir,
  studio,
  importPackageUpload,
  type DirKind,
  type LibraryTabId,
  type MediaAsset,
  type MediaDir,
  type MediaKindResponse,
  type MediaList,
  type MediaRoot,
  type MediaRootId,
} from "../engine";
import { clear, el, iconBtn, kv, modal, toast } from "../ui";
import { icon } from "../lib/icons";
import { createGalleryGrid, filterPage } from "../lib/gallery-grid";
import { attachMasonry } from "../lib/gallery-masonry";
import {
  LIBRARY_TABS, MASONRY_COLUMN_W, MASONRY_MAX_COLUMNS, assetId, crumbSegments, isCloudId,
  isCloudRoot, kindBarVisible, kindChipsOf, kindCrumb, mergePages, nextOffset, rootOfDirId,
  rootOfTab, shouldLoadMore, viewKeyOf, type KindDim,
} from "../lib/gallery-layout";
import { acceptsPick, createLibraryModal, type PickAccept } from "../lib/lib-modal";
import { errText, setMaterialPicker, type SlotItem } from "../composer";
import { PROVENANCE_EXTS, sharePackage, showRequestJson } from "../lib/result-actions";
import { pickForCompare } from "../lib/compare-view";
import { setGenReuseHandoff } from "../lib/gen-reuse-handoff";
import { t, tf } from "../lib/i18n";

const PAGE_LIMIT = 60;
/** 滚动位置按视图存：切 tab、进目录、换维度各自记自己的位置，回来还在原地（源端口径）。 */
const SCROLL_KEY = "neo_studio_asset_scroll";
const SCROLL_KEEP = 24;

/** 固定四棵根的名字：自定义根（`d-…`）的名字由后端 `/studio/media/roots` 现给。 */
const ROOT_LABEL: Record<string, string> = {
  gallery: t("素材库"),
  output: t("产物"),
  input: t("输入素材"),
  cloud: t("云端素材"),
};

const TAB_LABEL: Record<LibraryTabId, string> = {
  material: t("素材"),
  output: t("产物"),
};

const KIND_LABEL: Record<KindDim, string> = {
  image: t("图片"),
  video: t("视频"),
  audio: t("音频"),
};

/** 根 → 引擎认的那四类目录：「打开所在目录」只能开这四类；云端根没有本地目录可开。 */
const ROOT_DIRKIND: Partial<Record<MediaRootId, DirKind>> = {
  gallery: "data",
  output: "output",
  input: "input",
};

function readScrollAt(): Record<string, number> {
  try {
    const raw = JSON.parse(localStorage.getItem(SCROLL_KEY) || "{}");
    return raw && typeof raw === "object" ? raw as Record<string, number> : {};
  } catch { return {}; }
}

function saveScrollAt(map: Record<string, number>): void {
  try { localStorage.setItem(SCROLL_KEY, JSON.stringify(map)); } catch { /* 偏好写不进不影响用 */ }
}

/** 一条素材的元信息行（灯箱与确认窗共用）。 */
function assetMeta(item: MediaAsset): string[] {
  const size = item.size >= 1024 * 1024
    ? `${(item.size / 1024 / 1024).toFixed(1)} MB`
    : `${Math.max(1, Math.round(item.size / 1024))} KB`;
  const dims = item.w > 0 && item.h > 0 ? `${item.w}×${item.h}` : item.kind;
  return [item.id, dims, size];
}

/** 归类视图的一页拼回清单形状：网格只认一种数据形状，不为虚拟视图开第二条渲染路。 */
function kindAsList(tab: LibraryTabId, got: MediaKindResponse): MediaList {
  return {
    id: `${ROOT_LABEL[tab === "output" ? "output" : "gallery"]} · ${got.kind}`,
    root: tab === "output" ? "output" : "gallery",
    path: t("全库归类：文件不搬、目录不建"),
    dirs: [],
    total: got.total,
    offset: got.offset,
    limit: got.limit,
    items: got.items,
    truncated: got.truncated,
  };
}

export interface AssetsPanelOptions {
  /** 取用模式：卡片出勾选框，底部出取用条。 */
  pickable?: boolean;
  /** 这一扇收哪一类（不传 = 媒体全收）。 */
  accept?: PickAccept | null;
  /** 画删除钮：素材库页收删除，取用浮层不收。 */
  deletable?: boolean;
  /** 可切的 tab，默认两个都给。 */
  tabs?: LibraryTabId[];
  /** 瀑布流列宽（挑素材浮层传小档：弹窗里缩略图别按整页 400 摆）。 */
  columnWidth?: number;
  /** 取用回调：单点与「取用已选」都从这一条出。 */
  onPick?: (rows: MediaAsset[]) => void;
  /** 勾选数变化：喂给弹窗外壳的取用条。 */
  onCount?: (n: number) => void;
  /** 开面板时先铺的搜索词（源端「设为封面」那一发：窗里那几条就是用它生成过的产物，清空那一格才看全部）。 */
  initialQuery?: string;
  /** 开面板时先铺的归类维度（M9h）：挑素材把 accept 直接喂进来 —— 只收图片的那扇开窗就是全库全部图片，
   *  只收视频的那扇就是全库全部视频（跨目录、含云端）。不铺这一发开窗就是根层那排目录卡，
   *  挑的人得先选根、再选层。空 = 目录视图（按位置看）。 */
  initialKind?: string;
  /** 页级「管理素材目录」入口（M9g）：只在素材库页开 —— 挑素材的人不该改库的根。 */
  manageDirs?: boolean;
}


export interface AssetsPanel {
  el: HTMLElement;
  refresh: () => Promise<void>;
  /** 「取用已选」的取值面。 */
  pickedRows: () => MediaAsset[];
  clearPicked: () => void;
}

/** 素材库面板：顶栏（tab / 面包屑 / 搜索 / 归类维度 / 尺寸）+ 网格 + 分页条。 */
export function createAssetsPanel(o: AssetsPanelOptions = {}): AssetsPanel {
  const tabs = LIBRARY_TABS.filter((item) => !o.tabs || !o.tabs.length || o.tabs.includes(item.id));
  const accept = o.accept ?? null;
  const picked = new Map<string, MediaAsset>();

  let tab: LibraryTabId = (tabs[0] || LIBRARY_TABS[0]).id;
  let root: MediaRootId = (tabs[0] || LIBRARY_TABS[0]).root;
  let rel = "";
  let kind = String(o.initialKind || "");   // 归类视图的维度；空串 = 目录视图（看的是「位置」）
  let query = "";
  let offset = 0;
  let page: MediaList | null = null;
  let kindPage: MediaKindResponse | null = null;
  let kindCounts: Record<string, number> = {};
  let loading = false;    // 滚动加载的并发闸：一页在飞就不再发下一页
  let sentinelWatcher: IntersectionObserver | null = null;   // 滚到底接下一页的观察器（装配那一段建）
  const scrollAt = readScrollAt();
  /** 后端认得的根（固定四棵 + 用户挂进来的自定义根，M9g）：面包屑名字与根闸都读这一份。
   *  自定义根的名字与「在不在」只有后端知道 —— 注册表在 `studio_config.json` 里。 */
  let knownRoots: MediaRoot[] = [];

  const rootLabel = (id: MediaRootId): string => {
    const hit = knownRoots.find((row) => row.id === id);
    return hit?.label || ROOT_LABEL[id] || String(id);
  };

  /** 这一根后端认不认：认得就照常吃，不认得（摘掉了 / 目录没了）由 `load()` 显式报错。 */
  const isKnownRoot = (id: MediaRootId): boolean =>
    Boolean(ROOT_LABEL[id]) || knownRoots.some((row) => row.id === id);

  async function loadRoots(): Promise<void> {
    try {
      const got = await studio.mediaRoots();
      knownRoots = got.roots || [];
    } catch {
      knownRoots = [];
    }
  }


  const title = el("span", { class: "ns-g-title", text: t("素材库") });
  const status = el("span", { class: "ns-g-status" });
  const crumbs = el("div", { class: "ns-g-crumbs" });
  const tabChips = el("div", { class: "ns-g-seg ns-g-roots" });
  const kindChips = el("div", { class: "ns-g-seg ns-g-kinds" });
  const search = el("input", {
    class: "ns-g-search",
    attrs: { type: "search", placeholder: t("搜索本页素材…") },
  }) as HTMLInputElement;
  // 开面板时先铺的搜索词：「设为封面」那一发要的是「这条出过的图」，不是整库
  query = String(o.initialQuery || "");
  search.value = query;
  const foot = el("div", { class: "ns-g-foot" });

  const scroll = el("div", { class: "ns-g-scroll" });
  // 滚动加载的哨兵：铺在网格之后，滚到它附近就接下一页（观察器的 root 就是这一层滚动容器）。
  const sentinel = el("div", { class: "ns-g-sentinel" });
  // 云端根专属：状态条（缓存了多少）与「同步这一层」（强制重取主索引 + 这一层目录索引）。
  const cloudChip = el("span", { class: "ns-g-cloud-chip" });
  const syncBtn = iconBtn("refresh", t("同步这一层"), () => void syncCloud()) as HTMLButtonElement;

  const columnWidth = o.columnWidth ?? MASONRY_COLUMN_W;
  const grid = createGalleryGrid({
    onOpen: (it) => openLightbox(it),
    onEnter: (dir) => enterDir(dir),
    onDelete: o.deletable ? (it) => askDelete(it) : undefined,
    deletable: o.deletable,
    pickable: o.pickable,
    accept,
    onPickToggle: (it, on) => {
      if (on) picked.set(it.id, it);
      else picked.delete(it.id);
      if (o.onCount) o.onCount(picked.size);
    },
  }, columnWidth);

  const curId = (): string => assetId(root, rel);
  const viewKey = (): string => viewKeyOf(root, rel, kind);
  let lastKey = viewKey();

  /** 换视图前记下这一层看到哪儿，回来还在原地（tab / 目录 / 维度各自记自己的位置）。 */
  function rememberScroll(): void {
    scrollAt[lastKey] = scroll.scrollTop;
    const keys = Object.keys(scrollAt);
    if (keys.length > SCROLL_KEEP) {
      for (const key of keys.slice(0, keys.length - SCROLL_KEEP)) delete scrollAt[key];
    }
    saveScrollAt(scrollAt);
  }

  function restoreScroll(): void {
    const at = Number(scrollAt[viewKey()] || 0);
    lastKey = viewKey();
    if (at > 0) requestAnimationFrame(() => { scroll.scrollTop = at; });
  }

  function renderTabChips(): void {
    clear(tabChips);
    for (const item of tabs) {
      tabChips.appendChild(el("button", {
        class: `ns-g-seg-btn${item.id === tab ? " is-on" : ""}`,
        text: TAB_LABEL[item.id],
        attrs: { type: "button" },
        on: { click: () => setTab(item.id) },
      }));
    }
  }

  /** 归类维度的 chip：计数为 0 的不铺，可用维度少于 2 个整行不铺（一个维度不是一面维度）。
   *  取用模式只铺这一扇收得下的那一面：铺一颗点不动的 chip（图格上的「视频 85」）是最糟的
   *  结果 —— 点进去铺的全是取不走的卡，用户只会以为「素材库不能选视频」。 */
  function renderKindChips(): void {
    const all = kindChipsOf(kindCounts);
    const chips = accept ? all.filter((c) => acceptsPick(accept, c.key)) : all;
    // 取用模式下一面也铺这一行：「全部」是目录视图，那一层还能进、还能勾
    const bar = accept ? chips.length >= 1 : kindBarVisible(chips);
    clear(kindChips);
    kindChips.style.display = bar ? "" : "none";
    if (!bar) return;
    kindChips.appendChild(el("button", {
      class: `ns-g-seg-btn${kind === "" ? " is-on" : ""}`,
      text: t("全部"),
      attrs: { type: "button", title: t("回到目录视图（按位置看）") },
      on: { click: () => setKind("") },
    }));
    for (const chip of chips) {
      kindChips.appendChild(el("button", {
        class: `ns-g-seg-btn${chip.key === kind ? " is-on" : ""}`,
        text: tf("{0} {1}", KIND_LABEL[chip.key], chip.count),
        attrs: { type: "button", title: t("全库归类：这一类的全部（跨目录，含云端已缓存）") },
        on: { click: () => setKind(chip.key) },
      }));
    }
  }

  function renderCrumbs(): void {
    clear(crumbs);
    const segs = kind
      ? kindCrumb(rootLabel(rootOfTab(tab)), KIND_LABEL[kind as KindDim] || kind,
        kindPage ? kindPage.total : 0)
      : crumbSegments(rel, rootLabel(root));

    segs.forEach((seg, i) => {
      if (i) crumbs.appendChild(el("span", { class: "ns-g-crumb-sep" }, [icon("chevron", 12)]));
      const last = i === segs.length - 1;
      crumbs.appendChild(el("button", {
        class: `ns-g-crumb${last ? " is-here" : ""}`,
        text: seg.label,
        attrs: { type: "button", title: kind ? t("归类是看的一面：点回来按位置看") : assetId(root, seg.rel) },
        on: {
          click: () => {
            if (kind) { setKind(""); return; }
            if (seg.rel === rel) return;
            rememberScroll();
            rel = seg.rel;
            offset = 0;
            void load();
          },
        },
      }));
    });
  }

  function renderFoot(): void {
    clear(foot);
    const total = kind ? (kindPage?.total ?? 0) : (page?.total ?? 0);
    const shown = kind ? (kindPage?.items.length ?? 0) : (page?.items.length ?? 0);
    const truncated = kind ? Boolean(kindPage?.truncated) : Boolean(page?.truncated);
    const next = nextOffset(offset, shown, total, truncated);
    foot.appendChild(el("span", {
      class: "ns-g-foot-id",
      text: kind ? tf("全库归类 · {0}", KIND_LABEL[kind as KindDim] || kind) : curId(),
      attrs: { title: kind ? t("文件不搬、目录不建：这一面看的是整个 tab 的根") : (page?.path ?? "") },
    }));
    if (kind && kindPage?.capped) {
      foot.appendChild(el("span", { class: "ns-g-foot-note", text: t("· 全库超过 400 条，只铺前 400 条") }));
    }
    if (offset > 0) {
      foot.appendChild(el("button", {
        class: "ns-btn", text: t("上一页"), attrs: { type: "button" },
        on: { click: () => { offset = Math.max(0, offset - PAGE_LIMIT); void load(); } },
      }));
    }
    if (next !== null) {
      // 还有下一页：页脚只报「滚到底接着铺」，不让用户去找那颗钮
      foot.appendChild(el("span", { class: "ns-g-foot-note", text: t("· 滚到底接着铺") }));
    }
    if (next !== null && typeof IntersectionObserver !== "function") {
      // 只有滚动加载起不来的环境才铺这一颗钮（接法同一条：接一页，不跳页，跳页会把看过的顶掉）。
      foot.appendChild(el("button", {
        class: "ns-btn", text: t("下一页"), attrs: { type: "button" },
        on: { click: () => void loadMore() },
      }));
    }
  }

  function renderStatus(): void {
    if (kind) {
      const got = kindPage?.items.length ?? 0;
      status.textContent = kindPage
        ? tf("{0} · 全库 {1} 条{2}", KIND_LABEL[kind as KindDim] || kind, kindPage.total,
          query.trim() ? tf(" · 筛出 {0}", got) : "")
        : t("读取中…");
      return;
    }
    status.textContent = page
      ? tf("{0} / {1} 项{2}", page.items.length, page.total, page.truncated ? t(" · 有分页") : "")
      : t("读取中…");
  }

  /** 归类计数：与条目同一次扫描出来（chip 上写 128、点进去 0 条是最糟的结果）。
   *  只在进 tab、重读、同步云端这几发取 —— 每次进一层目录都全库扫一遍不值得。 */
  async function loadCounts(): Promise<void> {
    try {
      const got = await studio.mediaKind({ tab, kind: "" });
      kindCounts = got.counts || {};
    } catch {
      kindCounts = {};
    }
    renderKindChips();
  }

  async function load(): Promise<void> {
    renderHeadRow();
    renderTabChips();
    renderKindChips();
    renderCrumbs();
    status.textContent = t("读取中…");
    scroll.classList.add("is-busy");
    try {
      if (kind) {
        const got = await studio.mediaKind({ tab, kind, limit: PAGE_LIMIT, offset });
        kindPage = got;
        kindCounts = got.counts || kindCounts;
        grid.render(filterPage(kindAsList(tab, got), query), query);
      } else {
        const payload = await studio.mediaList({ id: curId(), limit: PAGE_LIMIT, offset });
        page = payload;
        grid.render(filterPage(payload, query), query);
      }
    } catch (exc) {
      status.textContent = errText(exc);
      toast(errText(exc));
    } finally {
      scroll.classList.remove("is-busy");
      renderStatus();
      renderKindChips();
      renderFoot();
      restoreScroll();
    }
    if (showCloudRow()) void renderCloudChip();
  }

  /** 云端那一行铺不铺：云端根的各层，以及素材 tab 的根层（云端卡就铺在那一层）。 */
  function showCloudRow(): boolean {
    return isCloudRoot(root) || (tab === "material" && root === "gallery" && !rel);
  }

  /** 云端状态条：只读本地缓存那份（`/studio/cloud/status` 不打云端）。 */
  async function renderCloudChip(): Promise<void> {
    try {
      const st = await studio.cloudStatus();
      cloudChip.textContent = tf("云端 {0} 目录 · 已缓存 {1} · 本地 {2} 个文件",
        st.dirs, st.dirs_cached, st.files_cached);
      cloudChip.title = st.index_cached
        ? tf("主索引缓存于 {0}（{1}）", st.index_path, st.generated_at)
        : t("主索引还没缓存过：第一次进云端目录时取");
    } catch (exc) {
      cloudChip.textContent = errText(exc);
    }
  }

  /** 滚动加载：接后一页（目录不重复铺，条目按 id 去重）。归类视图与目录视图同一条路。 */
  async function loadMore(): Promise<void> {
    const base = kind ? kindPage : page;
    if (!base) return;
    const shown = base.items.length;
    if (!shouldLoadMore(shown, base.total, base.truncated, loading)) return;
    loading = true;
    scroll.classList.add("is-busy");
    try {
      if (kind) {
        const next = await studio.mediaKind({ tab, kind, limit: PAGE_LIMIT, offset: shown });
        const seen = new Set(base.items.map((it) => it.id));
        kindPage = { ...next, items: [...base.items, ...next.items.filter((it) => !seen.has(it.id))] };
        grid.append(filterPage(kindAsList(tab, next), query));
      } else {
        const next = await studio.mediaList({ id: curId(), limit: PAGE_LIMIT, offset: shown });
        page = mergePages(page as MediaList, next);
        grid.append(filterPage(next, query));
      }
      renderStatus();
      renderFoot();
    } catch (exc) {
      toast(errText(exc));
    } finally {
      loading = false;
      scroll.classList.remove("is-busy");
      rearmSentinel();
    }
  }

  /** 接完一页重新观察一次：观察器只在「相交状态变化」那一下回调，哨兵接完一页还压在视野里
   *  就要接着补（词库页 M9f 同一发）。不重观察，铺完一页就停在原地等用户去点「下一页」。 */
  function rearmSentinel(): void {
    if (!sentinelWatcher) return;
    sentinelWatcher.unobserve(sentinel);
    sentinelWatcher.observe(sentinel);
  }

  function setTab(next: LibraryTabId): void {
    if (next === tab) return;
    rememberScroll();
    tab = next;
    root = rootOfTab(next);
    rel = "";
    kind = "";
    kindPage = null;
    kindCounts = {};
    offset = 0;
    void load();
    void loadCounts();
  }

  /** 换归类维度：`""` 是回到目录视图（按位置看），其余是全库看这一类的全部。 */
  function setKind(next: string): void {
    if (next === kind) return;
    rememberScroll();
    kind = next;
    kindPage = null;
    offset = 0;
    void load();
  }

  /** 进一层目录：id 首段就是根名 —— 跨根虚拟卡（云端 / 输入）在这一发把 root 换掉。 */
  function enterDir(dir: MediaDir): void {
    const next = rootOfDirId(dir.id);
    if (!next) return;
    const at = dir.id.indexOf("/");
    rememberScroll();
    root = next;
    rel = at < 0 ? "" : dir.id.slice(at + 1);
    kind = "";
    kindPage = null;
    offset = 0;
    void load();
  }

  /* ---------- 灯箱：大图 / 视频 / 音频 / 文本预览，带取用与删除 ---------- */
  function openLightbox(item: MediaAsset): void {
    const media = el("div", { class: "ns-g-light-media" });
    if (item.kind === "video") {
      media.appendChild(el("video", {
        attrs: { src: item.src, controls: "true", playsinline: "true" },
      }));
    } else if (item.kind === "audio") {
      media.appendChild(el("div", { class: "ns-g-light-audio" }, [
        el("span", { class: "ns-g-audio-mark" }, [icon("volume", 30)]),
        el("audio", { attrs: { src: item.src, controls: "true" } }),
      ]));
    } else if (item.kind === "text" || item.kind === "json") {
      const pre = el("pre", { class: "ns-g-light-text", text: t("读取中…") });
      media.appendChild(pre);
      studio.mediaText(item.id)
        .then((res) => { pre.textContent = res.text; })
        .catch((exc: unknown) => { pre.textContent = errText(exc); });
    } else {
      media.appendChild(el("img", { attrs: { src: item.src, alt: item.basename } }));
    }
    const acts = el("div", { class: "ns-g-light-acts" });
    if (o.onPick && acceptsPick(accept, item.kind)) {
      acts.appendChild(el("button", {
        class: "btn btn-primary", text: t("取用这一张"), attrs: { type: "button" },
        on: { click: () => { if (o.onPick) o.onPick([item]); } },
      }));
    }
    // 出处两枚：嵌得住的载体（.png/.mp4/.mov/.m4v）才铺 —— 读不读得回由路由按内容说
    // （没内嵌显式 404），页面侧不预筛、不限根：素材库 / 输入 / 自定义根里的一视同仁。
    if (PROVENANCE_EXTS.has(extOf(item.id))) {
      acts.appendChild(el("button", {
        class: "btn", text: t("查看 request"), attrs: { type: "button" },
        on: { click: () => void showRequestJson(item.id) },
      }));
      acts.appendChild(el("button", {
        class: "btn", text: t("复用参数"), attrs: { type: "button" },
        on: { click: () => void reuseFromLibrary(item) },
      }));
      acts.appendChild(el("button", {
        class: "btn", text: t("分享打包"), attrs: { type: "button" },
        on: { click: () => void sharePackage(item.id) },
      }));
      // 加入对比（B4）：A/B 对比的第一选 —— 再点第二张（同库或结果卡都行）开并排 viewer
      if (item.kind === "image" || item.kind === "video") {
        const kind = item.kind;   // 收进局部：闭包里属性收窄不跟（item.kind 是可变的访问路径）
        acts.appendChild(el("button", {
          class: "btn", text: t("加入对比"), attrs: { type: "button" },
          on: {
            click: () => void pickForCompare({
              mediaId: item.id, url: item.src, title: item.basename, kind,
            }),
          },
        }));
      }
    }
    // 云端坐标是只读根：详情里不铺「删除这条」（卡片上同一发，见 gallery-grid.ts）。
    // 认的是这一条的坐标，不是「当前在哪一层」—— 归类视图里云端条目与本机条目混着铺。
    if (o.deletable && !isCloudId(item.id)) {
      acts.appendChild(el("button", {
        class: "btn btn-danger", text: t("删除这条"), attrs: { type: "button" },
        on: { click: () => askDelete(item) },
      }));
    }
    const meta = assetMeta(item);
    const metaRows = kv([[t("坐标"), meta[0]], [t("规格"), meta[1]], [t("大小"), meta[2]]]);
    const body = el("div", { class: "neo-lightbox ns-g-light" }, [media, metaRows, acts]);
    // 空白名单：图位那一片深色区、坐标行、卡片本体、弹窗内边距（onOpen 里补 host）。
    // 图本体 / 播放器 / 正文 / 按钮都是 media 与 acts 的孩子，不进名单 —— 那一发是要选字、要播、要按。
    const BLANK: Node[] = [media, metaRows, body];
    const win = modal({
      title: item.basename, body, width: 860,
      // 灯箱是「看这一张」的窗：点图四周那一片空白（连弹窗内边距与遮罩）就该收掉。
      // 只认遮罩本体不够 —— 卡片 860px 铺在中间，用户点的从来是图旁边那一片。
      onOpen: (host, close) => {
        BLANK.push(host);
        host.addEventListener("click", (e: Event) => { if (BLANK.includes(e.target as Node)) close(); });
      },
    });
    document.body.appendChild(win.root);
    win.open();
  }

  /* ---------- 出处两枚：查看弹同一份 JSON 窗；复用 = 坐标进交接槽、跳去生成页自己填 ---------- */

  /** 小写扩展名：出处载体闸只认这几族（与引擎写侧的载体一一对应） */
  function extOf(name: string): string {
    const dot = String(name || "").lastIndexOf(".");
    return dot < 0 ? "" : name.slice(dot).toLowerCase();
  }

  /** 「复用参数」：素材库页没有面板 —— 坐标落进交接槽、跳到对应生成页，
   *  页拿着坐标自己拉出处填进去（gen-reuse-handoff + result-actions.reuseParams）。 */
  function reuseFromLibrary(item: MediaAsset): void {
    const kind = [".mp4", ".mov", ".m4v"].includes(extOf(item.id)) ? "video" : "image";
    if (!setGenReuseHandoff(item.id, kind)) return;
    location.hash = kind === "video" ? "/video" : "/image";
  }

  /* ---------- 删除确认：坐标与路径同框，删完重读这一页 ---------- */
  function askDelete(item: MediaAsset): void {
    // 云端坐标是只读根：本机缓存的那份是「看过的痕迹」，不是用户的文件，不给删。
    // 认的是这一条的坐标，不是「当前在哪一层」—— 归类视图里云端条目与本机条目混着铺。
    if (isCloudId(item.id)) {
      toast(t("云端素材是只读根：本机缓存的那份不删"));
      return;
    }
    let win: { root: HTMLElement; open: () => void; close: () => void };
    const drop = el("button", {
      class: "btn btn-danger", text: t("删除"), attrs: { type: "button" },
      on: {
        click: async () => {
          drop.disabled = true;
          try {
            await studio.mediaDelete(item.id);
            toast(tf("已删除 {0}", item.basename));
            win.close();
            if (picked.delete(item.id) && o.onCount) o.onCount(picked.size);
            await loadCounts();
            await load();
          } catch (exc) {
            drop.disabled = false;
            toast(errText(exc));
          }
        },
      },
    }) as HTMLButtonElement;
    const body = el("div", { class: "ns-g-ask" }, [
      el("div", { class: "ns-g-ask-line", text: t("删除这一条素材？") }),
      kv([[t("坐标"), item.id], [t("路径"), item.path || item.id]]),
      el("div", { class: "ns-g-ask-hint", text: t("直接从磁盘删掉这个文件，不可撤销。") }),
      el("div", { class: "ns-g-ask-acts" }, [
        el("button", {
          class: "ns-btn", text: t("取消"), attrs: { type: "button" },
          on: { click: () => win.close() },
        }),
        drop,
      ]),
    ]);
    win = modal({ title: t("删除素材"), body, width: 460 });
    document.body.appendChild(win.root);
    win.open();
  }

  /** 同步这一层：强制重取主索引（在云端目录里时连这一层的目录索引一起重取），顺带镜像云端提示词。 */
  async function syncCloud(): Promise<void> {
    syncBtn.disabled = true;
    try {
      const st = await studio.cloudRefresh(rel);
      const mirror = st.mirror;
      toast(tf("云端已同步 · {0} 个目录{1}", st.dirs,
        mirror && (mirror.added || mirror.removed)
          ? tf(" · 提示词镜像 +{0} −{1}", mirror.added || 0, mirror.removed || 0) : ""));
      await loadCounts();
      await load();
    } catch (exc) {
      toast(errText(exc));
    } finally {
      syncBtn.disabled = false;
    }
  }

  /* ---------- 目录管理（M9g）：挂 / 摘用户自己的目录，摘掉只摘配置、不删磁盘文件 ---------- */
  function openDirManager(): void {
    const list = el("div", { class: "ns-md-list" });
    const pathInput = el("input", {
      class: "ns-md-input",
      attrs: { type: "text", placeholder: t("目录的绝对路径，例如 D:\\素材\\参考图") },
    }) as HTMLInputElement;
    let rows: MediaRoot[] = [];
    let max = 24;

    function paint(): void {
      clear(list);
      if (!rows.length) {
        list.appendChild(el("div", {
          class: "ns-md-empty",
          text: t("还没挂自定义目录：在下面填一个目录的绝对路径"),
        }));
        return;
      }
      for (const row of rows) {
        list.appendChild(el("div", { class: "ns-md-row" }, [
          el("span", { class: "ns-md-label", text: row.label, attrs: { title: row.id } }),
          el("span", { class: "ns-md-path", text: row.path, attrs: { title: row.path } }),
          el("span", {
            class: `ns-md-exists${row.exists ? " is-on" : ""}`,
            text: row.exists ? t("在") : t("不在"),
            attrs: { title: row.exists ? t("目录在盘上") : t("目录不在盘上了：这一条根打不开，摘掉再挂回来即可") },
          }),
          el("button", {
            class: "ns-md-drop",
            attrs: { type: "button", title: t("摘掉这条目录（只摘配置，不删磁盘文件）") },
            on: { click: () => void drop(row) },
          }, [icon("trash", 13)]),
        ]));
      }
    }

    async function reload(): Promise<void> {
      try {
        const got = await studio.mediaDirs();
        rows = got.dirs || [];
        max = got.max || rows.length;
        paint();
      } catch (exc) {
        toast(errText(exc));
      }
    }

    /** 挂完 / 摘完重读三样：根表（面包屑名字）、归类计数（chip 数的是盘上真有的）、这一页。
     *  正在看的那条根被摘掉就落回 tab 的根 —— 留在一条没了的根上只会反复报错。 */
    async function afterChange(): Promise<void> {
      await loadRoots();
      if (!isKnownRoot(root)) {
        root = rootOfTab(tab);
        rel = "";
        kind = "";
        kindPage = null;
        offset = 0;
      }
      await loadCounts();
      await load();
    }

    async function drop(row: MediaRoot): Promise<void> {
      try {
        const got = await studio.mediaDirRemove(row.path);
        rows = got.dirs || [];
        paint();
        toast(tf("已摘掉 {0}（目录里的文件没动）", row.label));
        await afterChange();
      } catch (exc) {
        toast(errText(exc));
      }
    }

    const addBtn = el("button", {
      class: "btn btn-primary", text: t("挂上"), attrs: { type: "button" },
    }) as HTMLButtonElement;
    addBtn.addEventListener("click", () => void add());

    async function add(): Promise<void> {
      const raw = pathInput.value.trim();
      if (!raw) { toast(t("先填一个目录路径")); return; }
      addBtn.disabled = true;
      try {
        const got = await studio.mediaDirAdd(raw);
        rows = got.dirs || [];
        pathInput.value = "";
        paint();
        toast(tf("已挂上 {0}", got.dir.label));
        await afterChange();
      } catch (exc) {
        // 校验话术由后端给：不是绝对路径 / 目录不存在 / 不是目录 / 已经是固定根 / 超出条数
        toast(errText(exc));
      } finally {
        addBtn.disabled = false;
      }
    }

    const body = el("div", { class: "ns-md" }, [
      el("div", {
        class: "ns-md-hint",
        text: t("挂进来的目录是一条真根：能浏览、能取用、能删条目。摘掉只摘配置，不删磁盘文件。"),
      }),
      list,
      el("div", { class: "ns-md-add" }, [pathInput, addBtn]),
      el("div", {
        class: "ns-md-foot",
        text: tf("最多 {0} 条 · 坐标是 d-<10 位>：同一条目录摘掉再挂是同一个坐标", max),
      }),
    ]);
    // 空白名单：列表区、整块正文、弹窗内边距（与灯箱同一发：点旁边那片就该收窗，拖动不误收）
    const BLANK: Node[] = [list, body];
    const win = modal({
      title: t("管理素材目录"), body, width: 640,
      onOpen: (host, close) => {
        BLANK.push(host);
        host.addEventListener("click", (e: Event) => { if (BLANK.includes(e.target as Node)) close(); });
      },
    });
    document.body.appendChild(win.root);
    win.open();
    void reload();
  }

  /* ---------- 面板组装 ---------- */

  const headRow = el("div", { class: "ns-g-row" });

  /* 「解包」：挑一个 neolab 分享包 → 素材落输入根、产物落产物根、内嵌出处改写重嵌。
     隐藏 input 不进版面（detached 也点得动），选完即清 value —— 同一个包再挑一次也触发。 */
  const importInput = el("input", { class: "ns-hidden", attrs: { type: "file", accept: ".zip" } }) as HTMLInputElement;
  importInput.addEventListener("change", () => {
    const file = importInput.files?.[0];
    importInput.value = "";
    if (file) void unpackPackage(file);
  });

  /** 解包回执照实说：落了几件、当时就没在包里的点名、出处改写失败也说破。 */
  async function unpackPackage(file: File): Promise<void> {
    try {
      const rep = await importPackageUpload(file);
      const bits = [tf("解包完成 · 产物 {0} · 素材 {1} 件", rep.artifact, rep.materials)];
      if (rep.missing.length) bits.push(tf("，{0} 当时就没在包里，需重选", rep.missing.join("、")));
      if (!rep.rewritten) bits.push(t("，出处改写失败：素材需重选"));
      toast(bits.join(""));
      await loadCounts();
      await load();
    } catch (exc) {
      toast(errText(exc));
    }
  }

  /** 顶栏那一行按所在根重铺：云端根与素材 tab 根层多云端状态条与同步钮，本机固定根才有「打开根目录」。 */
  function renderHeadRow(): void {
    clear(headRow);
    headRow.appendChild(title);
    headRow.appendChild(status);
    if (showCloudRow()) {
      headRow.appendChild(cloudChip);
      headRow.appendChild(syncBtn);
    }
    headRow.appendChild(el("span", { class: "ns-g-spacer" }));
    headRow.appendChild(iconBtn("plus", t("解包"), () => importInput.click()));
    headRow.appendChild(iconBtn("refresh", t("重读这一页"), () => { void loadCounts(); void load(); }));
    const dirKind = ROOT_DIRKIND[root];
    if (dirKind) {
      // 「打开根目录」只认后端那四类落点；自定义根的路径在目录管理弹窗里逐条写着（这一发不新开开目录的口子）
      headRow.appendChild(iconBtn("folder", tf("打开{0}根目录", rootLabel(root)), () => void openDir(dirKind)));
    }
    if (o.manageDirs) {
      headRow.appendChild(iconBtn("gear", t("管理素材目录"), () => openDirManager()));
    }
  }


  // 搜索是本地过滤：归类视图筛的是这一面的全部条目，目录视图筛的是这一层。
  search.addEventListener("input", () => {
    query = search.value;
    if (kind && kindPage) grid.render(filterPage(kindAsList(tab, kindPage), query), query);
    else if (page) grid.render(filterPage(page, query), query);
    renderStatus();
  });

  const head = el("div", { class: "ns-g-head" }, [
    headRow,
    el("div", { class: "ns-g-row" }, [tabChips, crumbs]),
    el("div", { class: "ns-g-row" }, [
      el("label", { class: "ns-g-search-wrap" }, [icon("search", 13), search]),
      kindChips,
    ]),
  ]);
  scroll.appendChild(grid.el);
  scroll.appendChild(sentinel);
  // 瀑布流装箱（M9g）：列宽 400（M9k 加宽）、最多 7 列，卡片按真实高度落进最短列 —— 装箱器与词库页同一份，
  // 词库页那一档自己管（`prompts-view.CARD_COLUMN_WIDTH` = 280）。
  // 卡里的媒体到位会变高（视频探测出尺寸、svg 出自然宽），装箱器观察到卡片尺寸自己重排。
  attachMasonry(grid.el, columnWidth, MASONRY_MAX_COLUMNS);

  // 滚动加载：哨兵进视野（提前 400px）就接下一页。观察器的 root 是这一页自己的滚动容器 ——
  // 页壳必须自己吃满整页（见 styles.css 的 .ns-g.ns-g-page），容器才真在滚；
  // 没有 IntersectionObserver 的环境只剩「下一页」那颗钮。
  if (typeof IntersectionObserver === "function") {
    sentinelWatcher = new IntersectionObserver((entries) => {
      if (entries.some((entry) => entry.isIntersecting)) void loadMore();
    }, { root: scroll, rootMargin: "400px" });
    sentinelWatcher.observe(sentinel);
  }
  const rootEl = el("div", { class: "ns-g" }, [head, scroll, foot]);

  return {
    el: rootEl,
    refresh: async () => { await loadRoots(); await loadCounts(); await load(); },
    pickedRows: () => Array.from(picked.values()).filter((r) => acceptsPick(accept, r.kind)),

    clearPicked: () => {
      picked.clear();
      if (o.onCount) o.onCount(0);
      void load();
    },
  };
}

/** 素材库页（路由 `#/assets`）：两个 tab 全给、收删除、不收勾选、给页级「管理素材目录」。 */
export async function renderAssets(host: HTMLElement): Promise<void> {
  clear(host);
  const panel = createAssetsPanel({ deletable: true, manageDirs: true });

  // 页壳认这一发解锁满幅宽度（#app:has(.ns-g-page)）：浮层里那一份 .ns-g 是同一枚面板，
  // 宽度归浮层自己管，不能跟着页壳一起放开。
  panel.el.classList.add("ns-g-page");
  host.appendChild(panel.el);
  await panel.refresh();
}

/** 挑素材浮层：开同一副面板，卡片单点即取用，底部「取用已选」批量取用。
 *  取用一律走 take —— 引擎吃的是输入根里的文件，返回的行带 path 与全套直链。
 *  默认落在素材 tab 的全库归类那一面：accept 就是开窗的归类维度 —— 只收图片的窗开窗就是全库全部图片，
 *  只收视频的窗就是全库全部视频（跨目录、含云端）。挑的人不用先选根、再选层；要点回来按位置看，
 *  归类 chip 上的「全部」与面包屑都通着目录视图。 */
export function openMaterialPicker(o: {
  label: string;
  accept?: PickAccept | null;
  tabs?: LibraryTabId[];
  /** 开窗先铺的搜索词（提示词库「设为封面」那一发）。 */
  query?: string;
}): Promise<MediaAsset[]> {
  return new Promise((resolve) => {
    const win = createLibraryModal({ storageKey: "neo_studio_assetpicker", scope: "asset-pick" });
    let settled = false;
    const finish = (rows: MediaAsset[]): void => {
      if (settled) return;
      settled = true;
      win.close();
      win.el.remove();
      resolve(rows);
    };
    const takeIds = async (ids: string[]): Promise<MediaAsset[]> => {
      const out: MediaAsset[] = [];
      for (const id of ids) {
        try {
          out.push(await studio.mediaTake(id));
        } catch (exc) {
          toast(tf("取用失败：{0}", errText(exc)));
        }
      }
      return out;
    };
    const panel = createAssetsPanel({
      pickable: true,
      accept: o.accept ?? null,
      deletable: false,
      // 弹窗里缩略图小一档：整页那副 400 列宽在窗里是一排巨卡
      columnWidth: 200,
      tabs: o.tabs,
      initialQuery: o.query,
      initialKind: o.accept ?? "",   // 开窗直接铺全库这一类：accept 收什么就铺那一类的全部
      onPick: (rows) => { void takeIds(rows.map((r) => r.id)).then(finish); },
      onCount: (n) => win.setPickCount(n),
    });
    win.setContent(panel.el);
    win.setPickMode({
      onPick: (rows) => { void takeIds(rows.map((r) => r.id)).then(finish); },
      onBulk: () => { void takeIds(panel.pickedRows().map((r) => r.id)).then(finish); },
      onClear: () => panel.clearPicked(),
      accept: o.accept ?? null,
      // 图格上点视频、视频格上点图：拦下来说一句「这一格收不下」，卡片自己的灯箱不开
      // （在挑素材里点开一张取不走的大图，用户只会以为素材库不能选这一类）
      onReject: (kind: string) => {
        const want = KIND_LABEL[o.accept as KindDim] || o.accept || "";
        const got = KIND_LABEL[kind as KindDim] || kind;
        toast(tf("{0}这一格只收{1}：{2}请点收{2}的那一格", o.label, want, got));
      },
    });
    // 收窗缘由是这一发的判据：取用那两条出口先收窗再回调，回调跑在 take 之前。
    // 只认「非取用」收窗为取消 —— 把取用也当取消就是窗收了、槽没填（选而无果）。
    win.setOnClose((reason) => { if (reason !== "pick") finish([]); });
    document.body.appendChild(win.el);
    win.open(tf("挑素材 · {0}", o.label));
    // 浮层这一条路自己发加载：面板装配时不铺数据（顶栏连标题都在 load 里才铺），
    // 页级那条路是 renderAssets 里 `await panel.refresh()`。浮层不发这一发就是一扇空窗。
    void panel.refresh();
  });
}

/** 把挑素材接进输入卡的「素材库」入口：main.ts 启动时注册一次，页面谁先渲染都不影响。 */
export function installMaterialPicker(): void {
  setMaterialPicker(async (o) => {
    const rows = await openMaterialPicker({ label: o.label, accept: o.accept });
    const out: SlotItem[] = [];
    for (const r of rows.slice(0, o.max)) {
      out.push({
        path: r.path ?? "",
        id: r.id,
        name: r.name,
        url: r.src,
        kind: r.kind === "video" || r.kind === "audio" ? r.kind : "image",
        w: r.w,
        h: r.h,
      });
    }
    return out;
  });
}
