/**
 * pose-handoff.ts — 姿势页 → 编辑页的那一条交接（源 `pose.js` 的 `handoffControl` + `openEdit`）。
 *
 * 参考端是宿主注入一枚 `openEdit(payload)`；本仓库没有跨页注入通道（页由路由按 id 点名，
 * 页与页不互相引用），照画布那条交接的口径做：页 A 写一份交接，页 B 开机取一次。
 * 三条口径与 lib/canvas-handoff.ts 逐字一致：
 * 1. **取一次就没了** —— 刷新编辑页不会把同一张控制图第二次塞进方块；
 * 2. **TTL 封顶** —— 用户在姿势页导完图去干别的，半小时后回编辑页不该冒出半年前那张；
 * 3. **只交坐标不交字节** —— 交的是素材库坐标（`gallery/Pose/<文件>`），编辑页自己 take 进输入根。
 */

/** 交接的有效期：与画布那条同一数值（导完图就切页是这条链的正常走法）。 */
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

let handoff: { payload: PoseHandoff; at: number } | null = null;

export function setPoseHandoff(payload: PoseHandoff): PoseHandoff {
  handoff = { payload, at: Date.now() };
  return payload;
}

/** 取走交接（取一次就没了）：过期给空，调用处按「没有交接」走正常开机。 */
export function takePoseHandoff(now = Date.now()): PoseHandoff | null {
  const got = handoff;
  handoff = null;
  if (!got) return null;
  if (now - got.at > POSE_HANDOFF_TTL_MS) return null;
  return got.payload;
}

export function peekPoseHandoff(): PoseHandoff | null {
  return handoff ? handoff.payload : null;
}

export function clearPoseHandoff(): void {
  handoff = null;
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
