/**
 * 缺口面板的纯逻辑（无 DOM，判据在 tests/js/m16-models.test.mjs）：引擎侧 catalog × 本机清单
 * → 面板要摆的那几叠。
 *
 * 双源 URL 构造照参考端 `studio/model_hub.py`：ModelScope 走 `resolve/master`，
 * HuggingFace 走 `resolve/main`（端点可换镜像站）。`path` 为空 = 清单只知道仓库，
 * 给「整仓浏览」的落点 —— 编造一个具体文件 URL 就是让用户对着 404 猜。
 */
import type { ModelGapFamily, ModelGapItem, ModelGapSource, ModelGaps } from "../engine";

export const MS_BASE = "https://modelscope.cn";
export const HF_DEFAULT_ENDPOINT = "https://huggingface.co";
/** 角色在面板里的排序：主模型 → 文本编码器 → VAE → 附属位 */
export const ROLE_ORDER = ["dit", "te", "vae", "video_vae", "audio_vae", "tae", "upscaler", "lora"];

export const cleanEndpoint = (endpoint: string): string =>
  (String(endpoint || "").trim() || HF_DEFAULT_ENDPOINT).replace(/\/+$/, "");

/** 这一条有没有精确到文件（没有就只能整仓浏览） */
export const isRepoBrowse = (src: ModelGapSource): boolean => !String(src.path || "").trim();

export function gapUrl(src: ModelGapSource, endpoint = HF_DEFAULT_ENDPOINT): string {
  const tail = isRepoBrowse(src) ? "" : `/${String(src.path).replace(/^\/+/, "")}`;
  return src.source === "modelscope"
    ? `${MS_BASE}/models/${src.repo}/resolve/master${tail}`
    : `${cleanEndpoint(endpoint)}/models/${src.repo}/resolve/main${tail}`;
}

/** 整仓浏览的落点（`path` 为空的条目）：网页仓库页，不是文件直链 */
export function repoBrowseUrl(src: ModelGapSource, endpoint = HF_DEFAULT_ENDPOINT): string {
  return src.source === "modelscope"
    ? `${MS_BASE}/models/${src.repo}`
    : `${cleanEndpoint(endpoint)}/models/${src.repo}`;
}

/** 清单可用才给数据：读不到 / 解析失败一律 null（面板要说「清单不可用」，不能装没缺口） */
export function usable(gaps: ModelGaps | null): ModelGaps | null {
  return gaps && gaps.success === true ? gaps : null;
}

export function familyGap(gaps: ModelGaps | null, family: string): ModelGapFamily | null {
  const g = usable(gaps);
  if (!g) return null;
  const want = String(family || "").toLowerCase();
  return g.families.find((f) => f.family === want) ?? null;
}

export function gapItemsOf(gaps: ModelGaps | null, family = ""): ModelGapItem[] {
  const g = usable(gaps);
  if (!g) return [];
  const want = String(family || "").toLowerCase();
  return byRoleOrder(g.items.filter((i) => !want || i.family === want));
}

/** 缺的那几条（`required` 排前面：面板要先说「不补就跑不起来」的那几发） */
export function missingItems(items: ModelGapItem[]): ModelGapItem[] {
  return byRoleOrder(items.filter((i) => !i.present).slice())
    .sort((a, b) => Number(b.required) - Number(a.required));
}

export function presentItems(items: ModelGapItem[]): ModelGapItem[] {
  return byRoleOrder(items.filter((i) => i.present));
}

export function byRoleOrder(items: ModelGapItem[]): ModelGapItem[] {
  const rank = (i: ModelGapItem) => {
    const at = ROLE_ORDER.indexOf(i.role);
    return at < 0 ? ROLE_ORDER.length : at;
  };
  return items.slice().sort((a, b) => rank(a) - rank(b) || a.id.localeCompare(b.id));
}

/** 家族卡上的那一枚缺口徽标：齐了就不摆（徽标是催办的，不是状态展示） */
export function gapBadge(gaps: ModelGaps | null, family: string): { n: number; gb: number; blocking: boolean } | null {
  const sum = familyGap(gaps, family);
  if (!sum || sum.missing <= 0) return null;
  return { n: sum.missing, gb: sum.missing_gb, blocking: sum.required_missing > 0 };
}

/** 首启自动进入补齐视图的门槛：必需项缺才算阻塞（可选项缺只给徽标，不弹窗） */
export function autoFillGaps(gaps: ModelGaps | null): boolean {
  return usable(gaps) !== null && (gaps as ModelGaps).required_missing > 0;
}

const rowKey = (family: string, dir: string, name: string): string =>
  `${String(family).toLowerCase()}|${String(dir).toLowerCase()}|${String(name).toLowerCase()}`;

/** 行徽标的索引：`family|目录|文件名` → 清单条目 id（本机有 / 缺都进表，缺的才摆徽标） */
export function gapRowIndexes(gaps: ModelGaps | null): Map<string, string> {
  const out = new Map<string, string>();
  const g = usable(gaps);
  if (!g) return out;
  for (const item of g.items) {
    for (const name of [...item.files, ...item.alt_files]) {
      out.set(rowKey(item.family, item.category, name), item.id);
    }
  }
  return out;
}

/** 这一行在缺口清单里的条目 id：只有「清单里标缺」的那几发才拿得到（齐的返回空串） */
export function rowGapId(gaps: ModelGaps | null, indexes: Map<string, string>,
                         row: { family: string; dir: string; name: string }): string {
  const g = usable(gaps);
  if (!g) return "";
  const id = indexes.get(rowKey(row.family, row.dir, row.name)) ?? "";
  if (!id) return "";
  const item = g.items.find((i) => i.id === id);
  return item && !item.present ? id : "";
}
