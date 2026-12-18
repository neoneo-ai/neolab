/**
 * prompts-view.ts — 提示词库页的纯逻辑（源端 `studio/web/prompt-library/prompt-library.js`
 * 的判据逐条移植，M9f）。请求与 DOM 在 views/prompts.ts，这一层只放判据与文案，
 * 判据要在 Node 里跑（web/tests/js/m9e-prompts.test.mjs），不引 jsdom、不引 engine.ts。
 *
 * 三条口径照源端：
 * 1. 卡片单位是一条提示词（`presets/` 与 `custom/` 里的 .txt），封面是正文旁边的 sidecar；
 *    出厂预设池只读，界面上不铺「设封面 / 删除」（后端同一处也挡）。
 * 2. 整篇正文不在列表里读：列表扫目录，摘要按页批量取（一次最多那一页的条数，源端 32）。
 * 3. 筛子条是池子、来源、排序与标签词表四排 + 搜索；排序吃条目自己的文件时间，
 *    标签词表从条目标签的频次来。热度/作者/点赞那一排在 prompts.chat 靠云端数据，这一页没有，
 *    界面就不铺。
 *
 * 与 LLM 无关：这一页只做「读词库 → 填进生图/生视频那个框」。增强、图片反推是 M12 另一条链。
 */
import type { PromptEntry } from "../engine";
import { promptCoverUrl } from "./prompt-urls";
import { t, tf } from "./i18n";

/* ---------- 源端那一组常量（prompt-library.js 顶部，一字不动） ---------- */

/** 一屏 24 张卡：滚到底才追加下一屏，摘要那一发的批量也夹在这一屏的条数里（服务端同一口径夹上限）。 */
export const PAGE_SIZE = 24;
/** 瀑布流的列宽下限与列数上限（装箱器与素材页同一份，gallery-masonry.js）：定宽 280 那一档在 2K 屏上
 *  排出 9 列，一张卡的正文摘要只剩四个字宽，列数就夹在 7 这一档，余下的宽度摊给每一列。
 *  M9k 起素材页那一档加宽到 400（`gallery-layout.MASONRY_COLUMN_W`）—— 素材卡要看清画面；
 *  词库卡的主语是正文摘要，宽度不能让给封面，这一档照旧 280。 */
export const CARD_COLUMN_WIDTH = 280;
export const CARD_MAX_COLUMNS = 7;
/** 媒体位高度夹档：横版裁到 3/4 卡宽，竖版整宽最长 2 倍卡宽（9:16 整幅进位，长截图不铺成长条）。 */
export const MEDIA_HEIGHT_FLOOR = 0.75;
export const MEDIA_HEIGHT_CEIL = 2;

/** 摘要一批的名字上限：与服务端 `PREVIEW_MAX_NAMES` 同值（app/neostudio/prompts.py）。
 *  一屏 24 张卡，这一发把整页缺的摘要一次取完；超过就是后端默默截断，卡上少一行摘要。 */
export const PREVIEW_BATCH = 60;
/** 「设为封面」开素材库时铺的出图搜索词长度：读端只吃副文件前 500 字，这一发夹在 60。 */
export const COVER_SEARCH_CHARS = 60;
/** 标签筛子只铺前 14 颗。 */
export const TAG_FILTER_LIMIT = 14;
/** 交接槽的有效期：过了这一发就作废，避免「昨天点的词今天突然冒出来」。 */
export const HANDOFF_TTL_MS = 120000;

export type PromptPool = "all" | "image" | "video";
export type PromptSource = "all" | "presets" | "custom";
export type PromptSort = "new" | "old" | "name";
/** 一条提示词能去的页面。 */
export type PromptKind = "image" | "video";

export const POOL_FILTERS: PromptPool[] = ["all", "image", "video"];
export const SOURCE_FILTERS: PromptSource[] = ["all", "presets", "custom"];
export const SORT_FILTERS: PromptSort[] = ["new", "old", "name"];

/* 筛子条那一排的文案走函数、不走模块级常量：语言在 main.ts 里解析一次，比所有 import 都晚，
 * 常量会把语言钉在导入那一刻。渲染那一发才认才翻得动（与 cardBadges 同一口径）。 */
export function poolLabel(v: PromptPool): string {
  return v === "image" ? t("图像") : v === "video" ? t("视频") : t("全部");
}
export function sourceLabel(v: PromptSource): string {
  return v === "presets" ? t("预设") : v === "custom" ? t("自定义") : t("全部来源");
}
export function sortLabel(v: PromptSort): string {
  return v === "old" ? t("最早") : v === "name" ? t("名称") : t("最新");
}

/** 这一条属于哪一池：扫描名首段是 video 落视频池，其余落图像池。 */
export function isVideoPromptName(name: string): boolean {
  return String(name || "").split("/")[0] === "video";
}

export function poolOf(name: string): PromptKind {
  return isVideoPromptName(name) ? "video" : "image";
}

/** 行上的名字只去 `video/` 这一段池子标记：浮层与列表已经按池子分了，行上再写一遍是噪音。
 *  子目录那一段留着（`couple/地铁通勤` 标的是这条词在池子里的位置）；键与请求照旧吃扫描名全名。 */
export function promptDisplayName(name: string): string {
  const raw = String(name || "");
  return (isVideoPromptName(raw) ? raw.split("/").slice(1).join("/") : raw) || raw;
}

/** 卡片标题只写名字本身：这一页顶部有池子筛子，标题里再写一遍目录段就是白占一行。
 *  整条扫描名在这张卡的 `title` 上，搜索照旧吃带目录段的全名。 */
export function cardTitle(name: string): string {
  const parts = promptDisplayName(name).split("/");
  return parts[parts.length - 1] || String(name || "");
}

/** 卡上的分组行：去掉池子标记后剩下的目录段（`人物/武士` → `人物`；根条目空串）。 */
export function groupOf(name: string): string {
  return promptDisplayName(name).split("/").slice(0, -1).join("/");
}

/** 排这一叠：默认最新的在前（条目带的 `_mtime`），最早与名称是筛子条上那一排的另一发。 */
export function sortPromptCards(rows: PromptEntry[], sort: PromptSort | string = "new"): PromptEntry[] {
  const list = (rows || []).slice();
  const stamp = (it: PromptEntry) => Number(it?._mtime ?? it?.modified ?? 0);
  if (sort === "old") return list.sort((a, b) => stamp(a) - stamp(b));
  if (sort === "name") {
    return list.sort((a, b) =>
      promptDisplayName(String(a?.name)).localeCompare(promptDisplayName(String(b?.name)), "zh-Hans-CN"));
  }
  return list.sort((a, b) => stamp(b) - stamp(a));
}

/** 筛出要铺的那一叠：搜索吃显示名与标签，池子、来源与标签各筛一发，筛完交 sortPromptCards 排。
 *  列表里的配方条目（isRecipe）不入池 —— 配方有导演页那一张自己的入口。 */
export function filterPromptCards(
  items: PromptEntry[],
  { query = "", pool = "all", source = "all", tag = "all", sort = "new" }:
    { query?: string; pool?: PromptPool; source?: PromptSource; tag?: string; sort?: PromptSort | string } = {},
): PromptEntry[] {
  const q = String(query || "").trim().toLowerCase();
  const rows = (items || []).filter((it) => {
    const name = String(it?.name || "");
    if (!name || it?.isRecipe) return false;
    if (pool !== "all" && poolOf(name) !== pool) return false;
    if (source !== "all" && it?.source !== source) return false;
    if (tag !== "all" && !(it?.tags || []).includes(tag)) return false;
    if (!q) return true;
    return promptDisplayName(name).toLowerCase().includes(q)
      || (it?.tags || []).join(" ").toLowerCase().includes(q);
  });
  return sortPromptCards(rows, sort);
}

/** 标签筛子的词表：按出现次数从多到少，次数相同保持条目里的先后（Array#sort 稳定）；只铺前 limit 颗。 */
export function topTags(items: PromptEntry[], limit = TAG_FILTER_LIMIT): string[] {
  const count = new Map<string, number>();
  for (const it of items || []) {
    for (const tag of (it?.tags || [])) count.set(tag, (count.get(tag) || 0) + 1);
  }
  return [...count.entries()].sort((a, b) => b[1] - a[1]).slice(0, limit).map(([tag]) => tag);
}

/** 卡上那两枚徽标：预设 / 自定义 说得清这条改不改得动，图像 / 视频 说得清它给哪一池用。 */
export function cardBadges(item: PromptEntry): string[] {
  return [
    item?.source === "presets" ? t("预设") : t("自定义"),
    poolOf(item?.name) === "video" ? t("视频") : t("图像"),
  ];
}

/** 卡上那句「多久前」：吃列表条目自带的文件时间，只到「月」这一档，分钟级对这一页没有意义。 */
export function agoText(mtime: number): string {
  const days = Math.floor((Date.now() / 1000 - Number(mtime || 0)) / 86400);
  if (days <= 0) return t("今天");
  if (days === 1) return t("昨天");
  if (days < 30) return tf("{0} 天前", days);
  return tf("{0} 个月前", Math.floor(days / 30));
}

/** 这条的出图搜索词：正文首行（旁车首行就是正文的第一行），夹到副文件读得到的长度里。 */
export function coverSearchTerm(text: string): string {
  return String(text || "").split("\n")[0].trim().slice(0, COVER_SEARCH_CHARS);
}


/* ---------- 图位与预览位的来路（源端 cardCoverSrc / cardPreviewMedia / cardOriginalSrc） ----------
 * 三条来路都认，认不出就不铺图位：
 *   1. 云端那条媒体（镜像时记下的产物本体）—— 图像媒体直接铺那张图（512 缩略图），
 *      视频媒体带 preview 时是卡片上自动播的那一发；
 *   2. 正文旁边的封面 sidecar（条名 + .jpg，512px 长边）+ 它旁边那条指针（.cover.json），
 *      指针说这张封面是那条视频截出来的，卡片就播它 —— 图像池的提示词也能有一张会动的封面；
 *   3. 随包预设没有 sidecar 时拿云端目录那张封面补一张（条目带的 dir_cover）。
 * 直链一律由后端拼好下发（src 是本体、url 是缩略图）：token 只有服务端知道，
 * 前端不认云端地址、也不联网。 */

/** 卡片要自动播的那一发预览（云端预设那条）：视频池的条目、云端那条带预览的媒体、
 *  有封面当 poster，缺一就不铺预览。预览是发布时压的 480p 静音片；没配上对的条目这一位就是封面图。 */
export function cloudPreviewMedia(item: PromptEntry): PromptEntry["media"] | null {
  const media = item?.media;
  if (!media?.filename || media.type !== "video" || !media.preview) return null;
  if (poolOf(String(item?.name || "")) !== "video") return null;
  return item.cover ? media : null;
}

export type CardPreview = {
  media: NonNullable<PromptEntry["media"] | PromptEntry["cover_media"]>;
  src: string;
  original: string;
};

/** 卡片要自动播的那一发预览，两条来源都认，认不出一条就不铺预览位（卡片落一张静封面）：
 *  云端预设走发布时压的 480p 静音片；自定义那条走封面旁边那条指针指的本地成片。
 *  预览永远带着封面当 poster —— 两条链都只在封面已经在卡上时才铺预览。
 *  original 是同一发的本体：卡片要小片，灯箱要原片。 */
export function cardPreviewMedia(item: PromptEntry): CardPreview | null {
  const cloud = cloudPreviewMedia(item);
  if (cloud) {
    const src = cloud.preview_src || cloud.src || "";
    return { media: cloud, src, original: cloud.src || src };
  }
  const local = item?.cover_media;
  // 指针说这张封面就是那条视频截出来的，就播它：池子筛子只筛列表，不决定一张封面的来路。
  // 云端镜像下来的那一条优先吃发布侧压好的 480p 静音片（`preview_src`，M9j）：它比原片小一到
  // 两个数量级，一屏十几张视频卡逐张下载原片就是把首屏交给带宽。
  // `cached === false` 是「本机没缓存那条成片」：没有预览位时播它，每一张卡都要吃一发 404，
  // 落一张静封面就好；有预览位时原片那条只交给灯箱（`original`）。
  if (item?.cover && local?.kind === "video" && local.src) {
    const original = local.cached !== false ? local.src : "";
    const preview = local.preview_src || original;
    if (!preview) return null;
    return { media: local, src: preview, original: original || preview };
  }
  return null;
}

/** 卡片那张图的地址：云端那条媒体是这条提示词真正的产物，图像媒体直接铺那张图（512 缩略图代理）；
 *  没有媒体才看正文旁边的封面 sidecar，随包预设没有 sidecar 时再拿云端目录那张封面补一张；
 *  一样都没有就不铺图位。 */
export function cardCoverSrc(item: PromptEntry): string {
  const media = item?.media;
  if (media?.filename && media.type === "image") return media.url || media.src || "";
  if (item?.cover) return promptCoverUrl(String(item.name), Number(item.cover_v || 0));
  return item?.dir_cover?.filename ? (item.dir_cover.cover_url || "") : "";
}

/** 灯箱里那一张：来路与卡片那一格一一相对，只把「缩着的那一份」换成本体。
 *  三条来路都没有才是正文旁边那张 sidecar。 */
export function cardOriginalSrc(item: PromptEntry): string {
  const media = item?.media;
  if (media?.filename && media.type === "image") return media.src || media.url || "";
  const pointer = item?.cover_media;
  // 指针那条直链只在本机缓存了那一发原文件时才算图：`local=1` 对没缓存的云端坐标是显式 404
  // （`media.py:_cloud_local`），灯箱照着铺就是一张破图。退回正文旁边那张 sidecar ——
  // 镜像写下的 512px 长边一直在盘，卡片图位铺的本来就是它，灯箱不能比卡片那一格更挑
  // 指针有 image 来路：缓存了吃本机那份，没缓存吃按需下载那条 —— 灯箱一律原图，
  // 512 sidecar 只在指针根本没有 image 来路时兜底。
  if (item?.cover && pointer?.filename && pointer.kind === "image") {
    const original = pointer.cached !== false
      ? (pointer.src || pointer.url || "")
      : (pointer.src_cloud || "");
    if (original) return original;
  }
  if (item?.cover) return promptCoverUrl(String(item.name), Number(item.cover_v || 0));
  const dirCover = item?.dir_cover;
  if (!dirCover?.filename) return "";
  return dirCover.src || dirCover.cover_url || "";
}

/** 媒体位那一档的高度：横版裁到 3/4 卡宽，竖版整宽最长 2 倍卡宽（9:16 整幅进位，长截图不铺成长条）。
 *  返回 h / w 夹进 [MEDIA_HEIGHT_FLOOR, MEDIA_HEIGHT_CEIL] 的那个数，CSS 写 aspect-ratio: 1 / 这个数。
 *  尺寸优先吃写封面那一步记在指针里的 w/h —— 卡片落位就定高，瀑布流不在画面到位之后整页重排。 */
export function mediaHeightRatio(w: number, h: number): number {
  const width = Number(w), height = Number(h);
  if (!(width > 0) || !(height > 0)) return 0;
  return Math.min(MEDIA_HEIGHT_CEIL, Math.max(MEDIA_HEIGHT_FLOOR, height / width));
}

/** 摘要压成一行：折行吃成空格（服务端已压过，这一发管前端自己拼的那一段）。 */
export function previewLine(text: string): string {
  return String(text || "").replace(/\s+/g, " ").trim();
}

/** 顶栏那一行的条数：源端是「N 条」，筛子筛过之后数的是筛出来的那一叠。 */
export function countText(rows: PromptEntry[]): string {
  return tf("{0} 条", (rows || []).length);
}

/** 空态那一行：读取失败（要服务在跑）、搜索无匹配、词库真空是三件事，一句「暂无」盖不住前两件。 */
export function emptyStateText(opts: { note?: string; query?: string; total?: number } = {}): string {
  const note = String(opts.note || "").trim();
  if (note) return note;
  if ((Number(opts.total) || 0) > 0) return "";
  if (String(opts.query || "").trim()) return t("无匹配提示词");
  return t("提示词库是空的，生成面板里存的提示词会出现在这里");
}

/* ---------- 生图 / 生视频交接槽：点卡上的「填入绘画页 / 填入视频页」= 存这一发 + 跳页 ----------
 * 源端走装配层那条现成链（applyToPage）；本端没有装配层，交接走这一发槽：
 * 不走 URL —— 一条提示词是整段文字（多行、上千字都常见），塞进 hash 会把地址栏撑爆，
 * 编码来回一趟还会把换行吃掉。槽存在模块里，取走即清，配 TTL 防「昨天的点今天冒出来」。 */

export type PromptHandoff = { kind: PromptKind; text: string; name: string; at: number };

let handoff: PromptHandoff | null = null;

/** 存一次交接：空正文不存（点了个空文件不该把生图页填成空框）。 */
export function setPromptHandoff(kind: PromptKind, text: string, name = ""): boolean {
  const body = String(text || "");
  if (!body.trim()) return false;
  handoff = { kind, text: body, name: String(name || ""), at: Date.now() };
  return true;
}

/** 取走属于这一页的那一发：页型对不上、过期了、没有都返回 null（对不上的那份留着给它的页）。 */
export function takePromptHandoff(kind: PromptKind, now = Date.now()): { text: string; name: string } | null {
  const got = handoff;
  if (!got) return null;
  if (got.kind !== kind) return null;
  handoff = null;
  if (now - got.at > HANDOFF_TTL_MS) return null;
  return { text: got.text, name: got.name };
}

/** 判据与调试用的只读一眼：不动槽。 */
export function peekPromptHandoff(): PromptHandoff | null {
  return handoff;
}

export function clearPromptHandoff(): void {
  handoff = null;
}

