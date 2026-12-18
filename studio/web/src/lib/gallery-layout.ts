/**
 * gallery-layout.ts — 素材库排版的纯逻辑（M9b 坐标口径，M9g 改瀑布流）。
 *
 * 装箱不在这里：卡片以真实高度落进最短列由 lib/gallery-masonry.ts 干（词库页 M9f 起
 * 就用那一份）。这里只留「一张卡该占多高」的口径 —— 卡片按媒体**真实比例**占位，
 * 夹在 [9:16, 2.5] 之间：卡里的媒体是 `object-fit: contain`（不裁），夹到哪一档
 * 就留多高的黑边，所以区间要罩住常见素材比例（2:3、9:16、16:9 都在里面）。
 *
 * M9g 之前这里是「估高装箱」：三档比例（3:4 / 1:1 / 3:2）+ 前端算列数 + 卡片塞进列，
 * 卡宽由页面上的滑块定。那套的代价是裁图 —— 卡片高度由估出来的比例钉死，
 * `object-fit: cover` 把竖图裁成方图；用户要的是「一眼看清这张是什么」，不是齐整。
 */
import type { MediaDir, MediaList, MediaRootId, LibraryTabId } from "../engine";
import { GAP as MASONRY_GAP } from "./gallery-masonry";
import { tf } from "./i18n";

/** 卡片占位比例的上下限：夹住极端长宽比（横幅占整屏高、细条点不动）。
 *  下限取 9:16（M9h）：卡里的媒体是 `contain` 不裁，夹逼区间就是黑边的来源 ——
 *  原来的 3:4 把 2:3 / 9:16 这类竖素材夹出上下两条黑边，用户看到的「视频没按视频比例」是这一条。
 *  上限取 2.5：4:1 以上的横幅照旧夹住，不让一张图吃掉整屏宽。 */
export const RATIO_MIN = 9 / 16;
export const RATIO_MAX = 2.5;

/** 瀑布流列宽与列数上限：M9k 起卡面加宽到 400（用户要看清这张是什么，280 在 2K 屏上就是一排拇指）。
 *  词库页那一档（`prompts-view.CARD_COLUMN_WIDTH`）留 280 —— 词库卡要吃正文摘要的宽度，两页不再同一发。 */
export const MASONRY_COLUMN_W = 400;
export const MASONRY_MAX_COLUMNS = 7;

/* ---------- 卡面缩略图要多大（M9k：图不糊） ----------
 * 后端旧口径是「固定 320」（抄的源端 THUMBNAIL_SIZE），而卡面是 400 CSS px 定宽列：
 * Windows 150%~175% 缩放（devicePixelRatio 1.5~1.75）下 388 CSS px 的内容宽要 ~580~680
 * 设备像素，320 那份被放大铺上去就是糊的。取尺寸这条口径在前端 —— 只有它知道容器实宽
 * 与屏幕放大比，后端只认 `w=`。 */

/** 卡片那圈壳占掉的宽：padding 5+5 与 border 1+1（styles.css 的 `.ns-g-card`）。 */
export const CARD_CHROME_PX = 12;

/** 装箱器会排出的列宽：算法与 `gallery-masonry.ts` 的 `_layout` 逐字一致，两处不能各算一套。
 *  宽屏夹到 7 列时卡片会长过定宽列（余宽摊给每一列），缩略图也要跟着长。 */
export function cardWidthOf(containerWidth: number,
                            columnWidth: number = MASONRY_COLUMN_W,
                            maxColumns: number = MASONRY_MAX_COLUMNS): number {
  const width = Math.floor(Number(containerWidth) || 0);
  if (width <= 0) return Math.max(1, columnWidth);
  let cw = Math.min(columnWidth, width);
  const columns = Math.max(1, Math.floor((width + MASONRY_GAP) / (cw + MASONRY_GAP)));
  if (maxColumns && columns > maxColumns) {
    cw = Math.floor((width - (maxColumns - 1) * MASONRY_GAP) / maxColumns);
  }
  return Math.max(1, cw);
}

/** 缩略图尺寸档：向上取最近的一档。尺寸进后端缓存键（`media._thumb_key`），
 *  一发一个数 = 同一张图缓存一堆份，档位表就是「缓存份数」与「清晰度」之间的那一夹。 */
export const THUMB_LADDER = [320, 448, 576, 704, 832, 1024];

/** 这一副网格要多大的缩略图（设备像素）：卡面 CSS 宽 × 屏幕放大比，向上取档。
 *  `columnWidth` 跟装箱器同一档（挑素材浮层那种小卡网格传小列宽，缩略图别按 400 取）。 */
export function thumbPxOf(containerWidth: number, devicePixelRatio: number = 1, columnWidth: number = MASONRY_COLUMN_W): number {
  const css = Math.max(0, cardWidthOf(containerWidth, columnWidth) - CARD_CHROME_PX);
  const need = css * Math.max(1, Number(devicePixelRatio) || 1);
  return THUMB_LADDER.find((step) => step >= need) || THUMB_LADDER[THUMB_LADDER.length - 1];
}

/** 后端下发的直链上改尺寸：只动 `w=` 那一段，token 与 `local=1` 原样留着 —— 前端手拼址
 *  在配对端上就是破图（`media.asset_url` 那段注释），改一个既有的数不拼址。 */
export function withThumbWidth(url: string, px: number): string {
  const link = String(url || "");
  if (!link || !(px > 0)) return link;
  const size = Math.max(32, Math.min(THUMB_LADDER[THUMB_LADDER.length - 1], Math.round(px)));
  if (/[?&]w=\d+/.test(link)) return link.replace(/([?&]w=)\d+/, `$1${size}`);
  return `${link}${link.includes("?") ? "&" : "?"}w=${size}`;
}

/** 一张卡占多高：媒体真实比例夹在 [3:4, 2:1]；拿不到像素（视频未探测、非图）给竖档占位。 */
export function mediaRatioOf(w: number, h: number): number {
  if (!(w > 0) || !(h > 0)) return RATIO_MIN;
  return Math.min(RATIO_MAX, Math.max(RATIO_MIN, w / h));
}

/** 目录卡封面：后端只给这一层最新那张出得了图的图片；没有就是空串（卡片走占位）。 */
export function dirCoverFor(dir: MediaDir): string {
  return dir.cover_url || "";
}

/** 目录卡底部那行字：条数 + 最近一次改动。 */
export function dirMetaText(dir: MediaDir): string {
  const count = tf("{0} 项", dir.count);
  if (!(dir.modified > 0)) return count;
  const d = new Date(dir.modified * 1000);
  if (Number.isNaN(d.getTime())) return count;
  const pad = (n: number) => `${n}`.padStart(2, "0");
  return `${count} · ${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
}

/** 下一页游标：这一页没填满、总数还没吃完才给下一页，取完给 null。 */
export function nextOffset(offset: number, got: number, total: number, truncated: boolean): number | null {
  const next = offset + got;
  if (!truncated || got <= 0 || next >= total) return null;
  return next;
}

/** 搜索过滤：名字与相对路径都算命中面（大小写不敏感）。 */
export function matchesQuery(name: string, query: string): boolean {
  const q = query.trim().toLowerCase();
  if (!q) return true;
  return name.toLowerCase().includes(q);
}

/* ---------- 滚动加载：一页页接上去（纯逻辑，DOM 与观察器在 views/assets.ts） ---------- */

/** 下一页该不该发：这一页没填满、总数还没吃完、且不在加载中。 */
export function shouldLoadMore(loaded: number, total: number, truncated: boolean, loading: boolean): boolean {
  return !loading && truncated && loaded < total;
}

/** 把后一页接上前一页：目录只认第一页那份，条目按 id 去重后追加（翻页期间云端重发过就不重贴）。 */
export function mergePages(base: MediaList, next: MediaList): MediaList {
  const seen = new Set(base.items.map((it) => it.id));
  const added = next.items.filter((it) => !seen.has(it.id));
  return {
    ...base,
    id: next.id,
    path: next.path,
    total: next.total,
    offset: next.offset,
    limit: next.limit,
    truncated: next.truncated,
    items: [...base.items, ...added],
  };
}

/** 云端目录卡的标签：主索引给的 `tags`，没有就是空数组（本地根的目录没有这一项）。 */
export function dirTagsOf(dir: MediaDir): string[] {
  return Array.isArray(dir.tags) ? dir.tags : [];
}

/** 这一层是不是云端根（面包屑、只读闸、同步钮都认这一条）。 */
export function isCloudRoot(root: MediaRootId): boolean {
  return root === "cloud";
}

/* ---------- 坐标：一个 id 走天下（M9b 媒体契约） ----------
 * 后端只认一种坐标 `<root>/<相对 posix 路径>`，根不带尾斜杠。前端不拼文件系统路径、
 * 不判扩展名——这两件都由 app/neostudio/fsutil.py 与 media.py 定，两处各判一套就是破图的根子。
 *
 * 根名两拨：固定四棵（`MEDIA_ROOT_IDS`）+ 用户挂进来的自定义根（M9g，形状 `d-<10 hex>`）。
 * 自定义根是运行期从后端读出来的，前端认它靠**前缀**，不靠注册表 —— 与后端 `parse_id`
 * 同一口径：形状闸在前端与 `parse_id`，存在闸在后端 `root_dir`（摘掉的根给显式错误）。 */

export const MEDIA_ROOT_IDS = ["gallery", "output", "input", "cloud"] as const;

/** 自定义目录根的 id 前缀（与后端 `media_dirs.ID_PREFIX` 逐字一致）。 */
export const CUSTOM_ROOT_PREFIX = "d-";

/** 这一看就是自定义根的坐标（纯形状，不查注册表）。 */
export function isCustomRootId(root: string): boolean {
  return String(root || "").startsWith(CUSTOM_ROOT_PREFIX);
}

/** 坐标首段 → 根名：固定根与自定义根都认，认不出给空串。 */
function headOfId(id: string): string {
  const at = String(id || "").indexOf("/");
  return at < 0 ? String(id || "") : String(id).slice(0, at);
}

/** 根内相对路径（`""` = 根本身）→ 后端坐标。 */
export function assetId(root: MediaRootId, rel: string): string {
  return rel ? `${root}/${rel}` : root;
}

/** 后端坐标拆回 [根, 相对路径]：根认不出给 null，让调用方报错而不是拼出一个非法坐标。 */
export function splitAssetId(id: string): [MediaRootId, string] | null {
  const head = headOfId(id);
  if (!head || (!isCustomRootId(head) && !(MEDIA_ROOT_IDS as readonly string[]).includes(head))) return null;
  const at = String(id).indexOf("/");
  return [head as MediaRootId, at < 0 ? "" : String(id).slice(at + 1)];
}


/** 面包屑逐段：每段带回根的路径，点哪段就回哪层（根名由调用方给，纯逻辑不掺文案表）。
 *  根不进参数：面包屑只需要根名，根本身由调用方拿着去切页 —— 塞一个不吃的参数等于骗读代码的人。 */
export function crumbSegments(rel: string, rootLabel: string): { label: string; rel: string }[] {
  const out = [{ label: rootLabel, rel: "" }];
  if (!rel) return out;
  const parts = rel.split("/");
  for (let i = 0; i < parts.length; i += 1) {
    out.push({ label: parts[i], rel: parts.slice(0, i + 1).join("/") });
  }
  return out;
}

/* ---------- 两个 tab 与全库归类维度（M9f：合并根 + 虚拟维度） ----------
 * tab 定「看哪几棵根」，kind 定「看这一类的全部」：两者都不搬文件、不建目录，
 * 坐标照旧是 `<root>/<相对路径>` —— tab 与 kind 只是页面上的取景范围。
 * 标签文案在 views/assets.ts（这一层不掺文案表，判据要能在 Node 里跑）。 */

export type { LibraryTabId } from "../engine";
/** 归类维度（M9h 取消 `text`）：文本绝大多数是媒体带的旁车（提示词 `.txt`、任务记录 `.json`），
 *  把它们立成一个维度，chip 上就是「文本 746 / 图片 40」这种带偏的数。后端 counts 照旧四维，
 *  前端只铺这三面 —— 用户自己铺的纯文本在目录清单里照旧铺卡，不靠这个维度看。 */
export type KindDim = "image" | "video" | "audio";

export interface LibraryTab {
  id: LibraryTabId;
  /** 这一 tab 取景的根（素材 tab = 素材库 + 输入 + 云端；产物 tab = 产物根）。 */
  roots: MediaRootId[];
  /** 进 tab 的落点：素材 tab 落素材库根层，产物 tab 落产物根层。 */
  root: MediaRootId;
}

export const LIBRARY_TABS: LibraryTab[] = [
  { id: "material", roots: ["gallery", "input", "cloud"], root: "gallery" },
  { id: "output", roots: ["output"], root: "output" },
];

/** 根 → tab：输入与云端都归素材 tab（合并根后它们不再是能切的根，是素材 tab 里的目录）。 */
export function tabOfRoot(root: MediaRootId): LibraryTabId {
  return root === "output" ? "output" : "material";
}

/** tab → 进 tab 的落点根。 */
export function rootOfTab(tab: LibraryTabId): MediaRootId {
  return tab === "output" ? "output" : "gallery";
}

/** 这一根归不归素材 tab（云端与输入都归：只读闸与同步钮的显示都跟着这一条）。 */
export function isMaterialRoot(root: MediaRootId): boolean {
  return root !== "output";
}

/** 跨根虚拟目录卡的 id：`cloud` / `input` / `d-…` 三类卡的 id 首段就是根名，enterDir 吃这一条换根。 */
export function rootOfDirId(id: string): MediaRootId | null {
  const head = headOfId(id);
  if (!head) return null;
  return isCustomRootId(head) || (MEDIA_ROOT_IDS as readonly string[]).includes(head)
    ? (head as MediaRootId) : null;
}


/** 这一条是不是云端坐标（只读闸、删除闸都认这一条，不认「当前在哪一层」）。 */
export function isCloudId(id: string): boolean {
  return rootOfDirId(id) === "cloud";
}

/** 目录卡只读不读：云端根与云端来的跨根卡是只读根，本机缓存那份不是用户的文件。 */
export function dirReadOnly(dir: MediaDir): boolean {
  return Boolean(dir.read_only) || isCloudId(dir.id);
}

export const KIND_DIMS: KindDim[] = ["image", "video", "audio"];

/** chip 计数表：计数为 0 的维度不出 chip（源端口径 —— 点进去是空页的 chip 不是维度，是坑）。 */
export function kindChipsOf(counts: Record<string, number> | null | undefined): { key: KindDim; count: number }[] {
  return KIND_DIMS
    .map((key) => ({ key, count: Number((counts || {})[key] || 0) }))
    .filter((row) => row.count > 0);
}

/** chip 行铺不铺：可用维度少于 2 个就不铺 —— 只有一个维度时它是这一页的全部，不是维度。 */
export function kindBarVisible(chips: { key: KindDim; count: number }[]): boolean {
  return chips.length >= 2;
}

/** 归类视图的面包屑：`素材库 / 视频 128`，点第一段回目录视图（归类是看的一面，不是位置）。 */
export function kindCrumb(rootLabel: string, kindLabel: string, count: number): { label: string; rel: string }[] {
  return [{ label: rootLabel, rel: "" }, { label: tf("{0} {1}", kindLabel, count), rel: "" }];
}

/** 视图键：滚动位置按视图存 —— 切 tab、进目录、换维度各自记自己的滚动位置，回来还在原地。 */
export function viewKeyOf(root: MediaRootId, rel: string, kind: string): string {
  return kind ? `asset_kind:${kind}` : `asset_dir:${root}/${rel}`;
}
