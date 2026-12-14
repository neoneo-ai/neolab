/**
 * reuse-materials.ts — 请求素材位的归一（「复用参数」里素材的那一半）。
 *
 * 请求里的 refs / ref_* / first_frame / last_frame 是**磁盘路径**（引擎只吃那个 ——
 * `docs/engine_gaps.md:17`），要还原回界面就得先按根表换回媒体 id。换不回的 =
 * 那件素材已不在这台机器的地图上（挪走 / 删掉 / 换机器）—— 收名字说破，不静默丢：
 * 参数全同、素材缺一发的出片与那一发相差的不是「一点」，是另一段片。
 *
 * 只管「坐标与名字」，不管缩略图与格子：出视频页拿它填格（缩略图走 assetUrl），
 * 画布拿它落上游素材节点。纯函数，判据在 m25 里真跑。
 */
import { resolveAssetId, type CanvasAssetRoot } from "./canvas-store";

export type MaterialKey =
  | "refs" | "ref_images" | "ref_videos" | "ref_audios" | "first_frame" | "last_frame";

export interface MaterialItem {
  /** 原磁盘路径（槽里与画布节点的 path 落的就是它 —— 引擎吃这一份） */
  path: string;
  /** 归一后的媒体 id；认不出的不进 byKey，进 missing */
  mediaId: string;
  /** 末段名：说破与 toast 里报的就是它 */
  name: string;
  kind: "image" | "video" | "audio";
}

export interface MaterialPlan {
  /** 按请求键名分桶：归一成功的素材；请求里没有 / 全归不回的键不占位 */
  byKey: Partial<Record<MaterialKey, MaterialItem[]>>;
  /** 归不回媒体 id 的（已不在这台机器的地图上）：说破，不静默丢 */
  missing: MaterialItem[];
}

const KEY_KIND: Record<MaterialKey, "image" | "video" | "audio"> = {
  refs: "image", ref_images: "image", first_frame: "image", last_frame: "image",
  ref_videos: "video", ref_audios: "audio",
};

/** 字符串与列表两种形状都收（first_frame / last_frame 是单值，refs / ref_* 是列表）。 */
function listOf(value: unknown): string[] {
  if (typeof value === "string") return value.trim() ? [value.trim()] : [];
  if (Array.isArray(value)) return value.map((v) => String(v || "").trim()).filter(Boolean);
  return [];
}

function baseNameOf(path: string): string {
  const parts = path.split(/[\\/]+/).filter(Boolean);
  return parts[parts.length - 1] || path;
}

export function planMaterialRestore(
  request: Record<string, unknown>, roots: CanvasAssetRoot[],
): MaterialPlan {
  const byKey: MaterialPlan["byKey"] = {};
  const missing: MaterialItem[] = [];
  for (const key of Object.keys(KEY_KIND) as MaterialKey[]) {
    const raw = listOf(request[key]);
    if (!raw.length) continue;
    const items: MaterialItem[] = [];
    for (const path of raw) {
      const mediaId = resolveAssetId(path, roots);
      const item: MaterialItem = { path, mediaId, name: baseNameOf(path), kind: KEY_KIND[key] };
      if (mediaId) items.push(item);
      else missing.push(item);
    }
    if (items.length) byKey[key] = items;
  }
  return { byKey, missing };
}