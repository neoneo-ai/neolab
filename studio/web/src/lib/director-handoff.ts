/**
 * director-handoff.ts — 导演台 → 生视频页的那一条交接：槽 "director" 上的薄壳。
 *
 * 总线本体在 lib/handoff-bus.ts（命名槽 + TTL + 取一次就没，三条款逐字沿用旧版）。
 * 扩展页经 `__NEO_EXT__.handoff.set("director", …)` 写同形载荷 —— 槽名即命名空间，
 * 扩展不 import studio 内部；video.ts 的消费（takeDirectorHandoff）与反推交接同一套口径。
 */
import { handoffClear, handoffPeek, handoffSet, handoffTake } from "./handoff-bus";

export interface DirectorHandoff {
  /** 素材库坐标：`gallery/Director/<文件>` —— 生视频页经 studio.mediaTake 落进输入根才有 path。
   *  frames 载荷在场时走批量路，不用它（单图旧路才认这一条）。 */
  id?: string;
  /** 镜头名：状态行念给人听（「导演台镜头已进首帧：<label>」）。 */
  label: string;
  /** 镜头备注：有就预填进提示框当运镜 / 氛围提示（可空）。 */
  note?: string;
  /** 参考帧坐标（动画导出闭环）：`gallery/Director/<name>/frame_*.png`，≤9 枚（引擎 ref_images 上限）——
   *  有就整批 mediaTake 进参考图槽（ref2va）；没有走单 id 旧路。两仓可分别落地：
   *  旧 video.ts 不认这一条，新 video.ts 两种形状都吃。 */
  frames?: string[];
}

export function setDirectorHandoff(payload: DirectorHandoff): DirectorHandoff {
  return handoffSet("director", payload) as DirectorHandoff;
}

/** 取走交接（取一次就没了）：过期给空，调用处按「没有交接」走正常开机。 */
export function takeDirectorHandoff(now = Date.now()): DirectorHandoff | null {
  return handoffTake("director", now) as DirectorHandoff | null;
}

export function peekDirectorHandoff(): DirectorHandoff | null {
  return handoffPeek("director") as DirectorHandoff | null;
}

export function clearDirectorHandoff(): void {
  handoffClear("director");
}