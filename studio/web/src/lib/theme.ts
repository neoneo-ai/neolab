/**
 * theme.ts —— 界面深浅：深色是基准，浅色只覆盖同名 token，auto 交给系统（源端 `js/core/theme.js` 同口径）。
 *
 * 与源端差一处：选择存在后端设置里（`theme` 键，桌面壳与页面读同一份文件），localStorage 只当
 * 「开机第一帧」的缓存 —— 壳注入 `__NEO_THEME__`（壳自己落好的深浅），浏览器直连没有这座桥就吃这份缓存。
 * 配置里存的是**选择**（auto/light/dark），生效深浅由读的一方落：这里吃 matchMedia，
 * 桌面壳吃系统注册表（`desktop/src-tauri/src/win_chrome.rs` 的 resolve_theme），两边同一口径。
 * 换配色不整页刷新：纯 CSS 级联没有模块级常量要重建（语言要刷新是另一回事）。
 */

import { t } from "./i18n";

export const THEME_KEY = "neo_studio_theme";

export type ThemeChoice = "auto" | "light" | "dark";
export type Theme = "light" | "dark";

/** 设置页那三档（源端 THEMES 同序：跟随系统 / 浅色 / 深色；label 走 t()，与档表同一口径）。 */
export const THEMES: { value: ThemeChoice; label: string }[] = [
  { value: "auto", label: t("跟随系统") },
  { value: "light", label: t("浅色") },
  { value: "dark", label: t("深色") },
];

/** 系统那一套深浅。 */
export function systemTheme(): Theme {
  return window.matchMedia?.("(prefers-color-scheme: dark)")?.matches ? "dark" : "light";
}

/** 选择 → 生效深浅：auto 交给系统，浅色/深色照选，认不出的一律落回深色（不闪白）。 */
export function resolveTheme(choice: string): Theme {
  if (choice === "light") return "light";
  if (choice === "auto") return systemTheme();
  return "dark";
}

/** 页面上此刻生效的深浅（首帧由 index.html 的内联脚本钉好，这里读的就是那一枚）。 */
export function effectiveTheme(): Theme {
  return document.documentElement.dataset.neoTheme === "light" ? "light" : "dark";
}

/** 第一帧的缓存：脏值与缺项落回深色 —— 后端设置才是真值，这里只决定开机那一帧穿什么。 */
export function cachedThemeChoice(): ThemeChoice {
  try {
    const saved = localStorage.getItem(THEME_KEY);
    return saved === "light" || saved === "auto" ? saved : "dark";
  } catch {
    return "dark";   // 隐私模式下 localStorage.getItem 直接抛
  }
}

/** 把选择镜像进 localStorage：桌面壳下次开机读配置，浏览器直连读这一份。 */
export function mirrorThemeChoice(choice: string): void {
  try {
    localStorage.setItem(THEME_KEY, choice === "light" || choice === "auto" ? choice : "dark");
  } catch {
    /* 隐私模式：这一轮生效，落不了盘 */
  }
}

/** 写进 <html> 并回报桌面壳：CSS 只认 data-neo-theme，壳要的是落好的深浅（标题栏与那圈缩放边框色）。 */
export function applyThemeChoice(choice: string): Theme {
  const theme = resolveTheme(choice);
  document.documentElement.dataset.neoTheme = theme;
  document.documentElement.dataset.neoThemeResolved = theme;
  window.dispatchEvent(new CustomEvent("neo:theme", { detail: theme }));
  return theme;
}

/** 选了 auto 就要在系统翻面时跟着翻；选死深浅时不动（源端 watchSystemTheme 同口径）。 */
export function watchSystemTheme(): void {
  const mq = window.matchMedia?.("(prefers-color-scheme: dark)");
  mq?.addEventListener?.("change", () => {
    if (cachedThemeChoice() === "auto") applyThemeChoice("auto");
  });
}
