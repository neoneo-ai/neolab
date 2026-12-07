/**
 * cache.ts — 前端共享缓存守卫（源 studio/web/js/core/cache.js 移植）。
 * 配方 spec、skill 模板这类「用户会改掉内容」的拉取结果，只按 key 缓存不失效，
 * 就会在整页会话里一直用旧数据；统一走这里，TTL 兜底 + 保存事件显式清空。
 */

export const DEFAULT_TTL_MS = 120000;

export interface TtlCache<V> {
  get(key: string): V | undefined;
  set<T extends V>(key: string, value: T): T;
  clear(): void;
  readonly size: number;
}

export function ttlCache<V>(ttlMs: number = DEFAULT_TTL_MS): TtlCache<V> {
  const entries = new Map<string, { value: V; at: number }>();
  return {
    get(key: string): V | undefined {
      const hit = entries.get(key);
      if (!hit) return undefined;
      if (Date.now() - hit.at > ttlMs) {
        entries.delete(key);
        return undefined;
      }
      return hit.value;
    },
    set<T extends V>(key: string, value: T): T {
      entries.set(key, { value, at: Date.now() });
      return value;
    },
    clear(): void {
      entries.clear();
    },
    get size(): number {
      return entries.size;
    },
  };
}
