/**
 * i18n 机制 —— 中文原文作 key 的英文字典，字典缺项回落中文。
 *
 * 照源端 `studio/web/js/core/i18n.js` 的口径：中文是源码里的原文，不是 key 的别名。
 * 漏译只会退回中文，不会在界面上露出 `menu.settings` 这种占位符。
 *
 * 语言存在 localStorage（`neo_studio_lang`）；没存过时读设置里的 `language`
 * （`zh-CN` / `en`，桌面壳与设置页都写这一份）；再没有就按浏览器语言判定。
 * 切换语言走整页刷新：模块级常量与已渲染的 DOM 都要重建，热替换只会留下半中半英的界面。
 */
import { EN } from "./i18n-en";

const LANG_KEY = "neo_studio_lang";

export const LANGS = [
  { value: "zh", label: "中文" },
  { value: "en", label: "English" },
] as const;

export type Lang = "zh" | "en";

let lang: Lang = "zh";

function detectLang(): Lang {
  return /^zh/i.test(navigator.language || "") ? "zh" : "en";
}

/** 启动时解析一次语言：localStorage 优先，没存过按浏览器语言（源端同口径）。 */
export function initLang(): Lang {
  let stored: string | null = null;
  try {
    stored = localStorage.getItem(LANG_KEY);
  } catch {
    stored = null;
  }
  lang = stored === "en" ? "en" : stored === "zh" ? "zh" : detectLang();
  return lang;
}

export function getLang(): Lang {
  return lang;
}

/** 切语言：存 localStorage + 写设置里的 language（写失败不挡切换），随后整页刷新。 */
export async function setLang(value: Lang): Promise<void> {
  try {
    localStorage.setItem(LANG_KEY, value);
  } catch {
    // 隐私模式下存不住：本次会话内生效即可。
  }
  lang = value;
  try {
    const { engine } = await import("../engine");
    await engine.saveSettings({ language: value === "en" ? "en" : "zh-CN" });
  } catch {
    // 设置写不进（服务不可达）也照切，localStorage 已记住。
  }
  location.reload();
}

export function t(key: string): string {
  return lang === "en" ? EN[key] ?? key : key;
}

/** 带占位符的文案：`tf("已加载 {0} / {1} 项", a, b)`。 */
export function tf(key: string, ...args: (string | number)[]): string {
  return t(key).replace(/\{(\d+)\}/g, (whole, index) => {
    const value = args[Number(index)];
    return value === undefined || value === null ? whole : String(value);
  });
}

export function dictSize(): number {
  return Object.keys(EN).length;
}
