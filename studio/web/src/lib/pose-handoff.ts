/**
 * pose-handoff.ts — 姿势页 → 编辑页的那一条交接：槽 "pose" 上的薄壳。
 *
 * 总线本体在 lib/handoff-bus.ts（命名槽 + TTL + 取一次就没，三条款逐字沿用旧版）。
 * 扩展页经 `__NEO_EXT__.handoff.set("pose", …)` 写同形载荷 —— 槽名即命名空间，
 * 扩展不 import studio 内部；edit.ts 的消费（takePoseHandoff / poseTargetMp）不动。
 */
import { handoffClear, handoffPeek, handoffSet, handoffTake } from "./handoff-bus";

/** 交接的有效期：与总线缺省同一数值（导完图就切页是这条链的正常走法）。 */
export const POSE_HANDOFF_TTL_MS = 5 * 60 * 1000;

export interface PoseHandoff {
  /** 编辑页要落到的模式：姿势锁形（编辑页模式表里的 pose 那一发）。 */
  mode: "pose";
  /** 素材库坐标：`gallery/Pose/<文件>` —— 编辑页经 studio.mediaTake 落进输入根才有 path。 */
  id: string;
  /** 出图尺寸：照导出的边长（方形控制图配长方形出图最稳，长方形会把控制图拉变形）。 */
  width: number;
  height: number;
  /** 锁形句：深度 / 法线 / 线稿 / 剪影各一句（骨架档由编辑页姿势模式自己认）。 */
  prompt: string;
}

export function setPoseHandoff(payload: PoseHandoff): PoseHandoff {
  return handoffSet("pose", payload) as PoseHandoff;
}

/** 取走交接（取一次就没了）：过期给空，调用处按「没有交接」走正常开机。 */
export function takePoseHandoff(now = Date.now()): PoseHandoff | null {
  return handoffTake("pose", now) as PoseHandoff | null;
}

export function peekPoseHandoff(): PoseHandoff | null {
  return handoffPeek("pose") as PoseHandoff | null;
}

export function clearPoseHandoff(): void {
  handoffClear("pose");
}

/** 控制图坐标 → 素材库 id：后端导出回报的是 `gallery/Pose/<文件>`，旧回报只有文件名时补成同一形状。 */
export function poseAssetId(subfolder: string, filename: string): string {
  const name = String(filename ?? "").trim();
  if (!name) return "";
  return name.includes("/") ? name : `gallery/${subfolder || "Pose"}/${name}`;
}

/** 出图的目标像素数（MP）：照导出的边长算，方形封顶 4MP（与编辑页 DEFAULT_TARGET_MP 同一量级）。 */
export function poseTargetMp(width: number, height: number): number {
  const w = Number(width) || 0, h = Number(height) || 0;
  if (w <= 0 || h <= 0) return 0;
  return Math.min(4, Math.round((w * h / 1e6) * 10) / 10);
}