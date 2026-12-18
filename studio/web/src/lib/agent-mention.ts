/**
 * @ 提及纯逻辑：词元识别 / 名单过滤 / 选中替换。视图只管 DOM 与键位；
 * 后续逻辑（视频参考图位、更多本地文件来源等）在这一层长，判据钉在这儿。
 *
 * 来源口径：本机磁盘根（gallery / output / input / 自定义挂载）——云端不算本机，
 * 不进名单；text 档不进拾取器（提及的是真实文件，不是文本内容）。
 */
import type { MediaAsset } from "../engine";


/** 浮层一次铺的目录行上限（再多的目录靠类型档与搜索收窄）。 */
export const MENTION_DIR_MAX = 4;
/** 拾取器取的档：媒体三档 + 提示词库 / 模型库联动（提及的提示词进账本体、提及的模型进生成模型位）。 */
export const MENTION_PICK_KINDS = ["image", "video", "audio", "prompt", "model"] as const;
/** 合并名单封顶（新在前，超了截断）。 */
export const MENTION_ROWS_CAP = 100;

/** 认光标处的 @ 词元：行首或空白后到光标为止的 `@xxx`（xxx 可空）；回 [起, 光标, needle]。 */
export function mentionTokenAt(value: string, caret: number): [number, number, string] | null {
  const upto = value.slice(0, caret);
  const matched = /(^|\s)@([^\s@]*)$/.exec(upto);
  if (matched === null) return null;
  return [upto.length - matched[2].length - 1, caret, matched[2]];
}

/** 预览位三选一：图铺缩略图直链；视频有静封面（url）按图铺、没封面落原文件位
 *  （视图侧抓首帧，取回前字母占位）；都铺不了落类型字母占位 —— 不看名字也认得出是什么。 */
export function mentionPreview(row: MediaAsset): { tag: "img" | "video" | "kind"; src: string; letter: string } {
  const kind = String(row.kind ?? "");
  const url = String(row.url ?? "");
  if (url !== "" && (row.thumb_ok === true || kind === "video")) return { tag: "img", src: url, letter: "" };
  if (kind === "video") {
    // 有静封面/预览位先铺它（即见），没有才落原文件抓帧
    const pv = String(row.preview_url ?? "");
    if (pv !== "") return { tag: "img", src: pv, letter: "" };
    return { tag: "video", src: String(row.src ?? ""), letter: "v" };
  }
  return { tag: "kind", src: "", letter: kind.slice(0, 1) || "?" };
}

/** 云端坐标不算本机文件：`cloud/` 开头的 id 不进名单。 */
export function isLocalAsset(row: MediaAsset): boolean {
  return !String(row.id ?? "").startsWith("cloud/");
}

/**
 * 按类型交错：每类各自新在前轮流出（image / video / audio 一轮一轮排）。
 * 默认视图不让一类吃满前排 —— 最近连出的几条视频不该把整库的图埋掉。
 * kinds 里没列到的类排末尾；传入顺序即每类内部顺序（调用方先排新在前）。
 */
export function interleaveByKind(rows: MediaAsset[], kinds: readonly string[]): MediaAsset[] {
  const byKind = new Map<string, MediaAsset[]>();
  for (const row of rows) {
    const key = String(row.kind ?? "");
    const list = byKind.get(key);
    if (list === undefined) byKind.set(key, [row]);
    else list.push(row);
  }
  const lists: MediaAsset[][] = [];
  for (const kind of kinds) {
    const list = byKind.get(kind);
    if (list !== undefined && list.length > 0) lists.push(list);
  }
  for (const [key, list] of byKind) {
    if (!kinds.includes(key)) lists.push(list);
  }
  const out: MediaAsset[] = [];
  const depth = Math.max(0, ...lists.map((list) => list.length));
  for (let i = 0; i < depth; i += 1) {
    for (const list of lists) {
      if (list[i]) out.push(list[i]);
    }
  }
  return out;
}

/** 按 needle 过滤（大小写不敏感，basename 或全名命中）；空 needle 全给。 */
export function filterMentionRows(rows: MediaAsset[], needle: string): MediaAsset[] {
  const low = needle.toLowerCase();
  if (!low) return rows;
  return rows.filter((row) => {
    return row.basename.toLowerCase().includes(low) || row.name.toLowerCase().includes(low);
  });
}

/** @ 词元换 `@<basename> `；回新正文与光标位。 */
export function applyMention(value: string, range: [number, number], row: MediaAsset): { value: string; caret: number } {
  return {
    value: `${value.slice(0, range[0])}@${row.basename} ${value.slice(range[1])}`,
    caret: range[0] + row.basename.length + 2,
  };
}

/** 类型档：空 = 全部。浮层顶排的类型浏览用这一份。 */
export const MENTION_TYPE_FILTERS = ["", "image", "video", "audio", "prompt", "model"] as const;

/** 一条素材的目录段：id 去掉末段（`output/sub/a.png` → `output/sub`）；无斜杠给空串。 */
export function directoryOf(row: MediaAsset): string {
  const id = String(row.id ?? "");
  const slash = id.lastIndexOf("/");
  return slash <= 0 ? "" : id.slice(0, slash);
}

/** 目录条目：按首现顺序去重（名单已新在前），带条数 —— 浮层的按目录浏览用这一份。 */
export function listDirectories(rows: MediaAsset[]): Array<{ dir: string; count: number }> {
  const seen = new Map<string, number>();
  for (const row of rows) {
    const dir = directoryOf(row);
    if (dir === "") continue;
    seen.set(dir, (seen.get(dir) ?? 0) + 1);
  }
  return [...seen.entries()].map(([dir, count]) => ({ dir, count }));
}

/** 先按类型档过滤（空 = 全给），再按目录段收窄（空 = 不收）。 */
export function scopeRows(
  rows: MediaAsset[],
  needle: string,
  type: string,
  dir: string,
): MediaAsset[] {
  let out = filterMentionRows(rows, needle);
  if (type) out = out.filter((row) => row.kind === type);
  if (dir) out = out.filter((row) => directoryOf(row) === dir);
  return out;
}