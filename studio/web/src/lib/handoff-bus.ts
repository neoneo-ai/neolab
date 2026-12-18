/**
 * handoff-bus.ts — 命名槽交接总线：页 A 写一份交接，页 B 开机取一次。
 *
 * 三条款与旧 pose-handoff / canvas-handoff 逐字一致：
 * 1. **取一次就没了** —— 刷新目标页不会把同一份载荷第二次塞进去；
 * 2. **TTL 封顶** —— 交完去干别的，半小时后回目标页不该冒出半年前那份；
 * 3. **只交坐标不交字节** —— 交的是素材库坐标，目标页自己 take 进输入根。
 *
 * 扩展页经 `__NEO_EXT__.handoff.set("pose", …)` 写同形载荷 —— 槽名就是命名空间，
 * 扩展不 import studio 内部。studio 侧 pose-handoff.ts 是槽 "pose" 的薄壳（edit.ts 消费不动）。
 */

/** 交接的有效期（与画布 / 姿势旧值同一数值：交完就切页是这条链的正常走法）。 */
export const HANDOFF_TTL_MS = 5 * 60 * 1000;

const slots = new Map<string, { payload: unknown; at: number }>();

export function handoffSet(slot: string, payload: unknown): unknown {
  slots.set(slot, { payload, at: Date.now() });
  return payload;
}

/** 取走交接（取一次就没了）：过期给 null，调用处按「没有交接」走正常开机。 */
export function handoffTake(slot: string, now = Date.now()): unknown {
  const got = slots.get(slot);
  slots.delete(slot);
  if (!got) return null;
  if (now - got.at > HANDOFF_TTL_MS) return null;
  return got.payload;
}

export function handoffPeek(slot: string): unknown {
  return slots.get(slot)?.payload ?? null;
}

export function handoffClear(slot: string): void {
  slots.delete(slot);
}