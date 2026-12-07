/**
 * shell.ts — 桌面壳（Tauri）调用面：页面里唯一碰壳的那一处。
 *
 * 浏览器直连没有壳：tauriCore() 给 null，调用方自己把那一层控件收起（main.ts 的 shell-none），
 * 不静默失败。每一次 invoke 的失败都要看得见 —— 静默失败就是「点了没反应」，最难查。
 */
import { toast } from "../ui";
import { t, tf } from "./i18n";

export interface ShellCore {
  invoke: (cmd: string, args?: Record<string, unknown>) => Promise<unknown>;
}

export function tauriCore(): ShellCore | null {
  const t = (window as unknown as {
    __TAURI__?: { core?: { invoke?: (c: string, a?: object) => Promise<unknown> } };
  }).__TAURI__;
  return t?.core?.invoke ? (t.core as ShellCore) : null;
}

export function shellInvoke(
  core: ShellCore,
  cmd: string,
  args?: Record<string, unknown>,
): Promise<unknown> {
  return core.invoke(cmd, args).catch((exc: unknown) => {
    const msg = exc instanceof Error ? exc.message : String(exc);
    toast(tf("桌面壳调用失败 {0}：{1}", cmd, msg));
    return null;
  });
}

/** 首页自建卡「外部链接」的落点：壳里交系统默认浏览器（open_url，scheme 门在 Rust 那一侧），
 *  浏览器直连走 window.open。两条路都要看得见结果：壳里失败由 shellInvoke 上屏，
 *  浏览器里 window.open 返回 null 就是被弹窗拦截挡下了。 */
export function openExternalUrl(url: string): void {
  const core = tauriCore();
  if (core) {
    void shellInvoke(core, "open_url", { url });
    return;
  }
  if (!window.open(url, "_blank", "noopener,noreferrer")) {
    toast(t("浏览器拦下了这一发外链：请在地址栏允许本站弹出窗口"));
  }
}
