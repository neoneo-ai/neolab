/**
 * engine-error.ts — 引擎错误的统一文案折法：`code · message`，码缺了落 `unknown`。
 *
 * 为什么单独一个模块：composer.ts 的 errText 吃 `EngineError`（instanceof），而纯判据 lib
 * （compare-view 这类）不能吃 engine 的静态导入图（顶层摸 location，Node 直测就炸）——
 * 于是各处自己折一份，折着折着就分了岔（同一发失败两个入口两套文案）。这里按 EngineError
 * 的**形状**（`{code, message}` 两个公开字段）鸭舌折一份，谁都能吃：
 * - EngineError → 与 composer 旧版逐字符同口径；
 * - 普通 Error / 字符串 / null → `unknown · <String(exc)>`（与旧版 instanceof 不中时的落点一致）。
 */
export function errText(exc: unknown): string {
  const e = (exc ?? {}) as { code?: unknown; message?: unknown };
  const code = e.code === undefined || e.code === null ? "unknown" : String(e.code);
  const msg = e.message === undefined || e.message === null ? String(exc) : String(e.message);
  return `${code} · ${msg}`;
}