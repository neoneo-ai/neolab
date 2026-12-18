/**
 * ext-pages.ts — 动态页覆盖层：开机拉 `/studio/ext/pages`，把扩展页描述符登记进
 * 路由表 / 首页卡 / 页名门（静态注册表不动，覆盖单独一层，见 lib/registry.ts）。
 *
 * 渲染器 = 注入 css link → `import(module)` → 调默认导出 `{ render(host, ctx) }`。
 * 模块一律 no-store 伺服 + `?gen=` 参数：热更新 = 浏览器刷新一发，宿主不重启。
 * import 失败 / 没有 render 导出 → `ext_page_failed`（显式，不空白页）。
 */
import { EngineError } from "../engine";
import { tf } from "./i18n";

export interface ExtPageDescriptor {
  id: string;
  /** 解析后的模块地址：`/ext/<id>/<module>?gen=<加载代>`。 */
  module: string;
  css: string[];
  title: string;
  icon: string;
  section: string;
  deep: string;
  gen: number;
}

export interface ExtRenderContext {
  query: Record<string, string>;
}

/** 开机拉页描述符：读不到（服务没起 / 路由不存在）给空表 —— 静态页不受影响。 */
export async function fetchExtPages(): Promise<ExtPageDescriptor[]> {
  try {
    const res = await fetch("/studio/ext/pages");
    if (!res.ok) return [];
    const data = (await res.json()) as { pages?: ExtPageDescriptor[] };
    return Array.isArray(data.pages)
      ? data.pages.filter((page) => page && typeof page.id === "string" && typeof page.module === "string")
      : [];
  } catch {
    return [];
  }
}

export interface ExtCanvasDescriptor {
  id: string;
  /** 节点登记模块地址：`/ext/<id>/<module>?gen=<加载代>`。 */
  module: string;
  gen: number;
}

/** 开机拉画布节点登记模块（与页同一枚回包的 canvas 字段）：读不到给空表。 */
export async function fetchExtCanvas(): Promise<ExtCanvasDescriptor[]> {
  try {
    const res = await fetch("/studio/ext/pages");
    if (!res.ok) return [];
    const data = (await res.json()) as { canvas?: ExtCanvasDescriptor[] };
    return Array.isArray(data.canvas)
      ? data.canvas.filter((item) => item && typeof item.id === "string" && typeof item.module === "string")
      : [];
  } catch {
    return [];
  }
}

/** css 注入去重：页切换不重复插同一份 link（href 带 gen 参数，重载天然是新 href）。 */
const injectedCss = new Set<string>();

function injectCss(href: string): void {
  if (injectedCss.has(href)) return;
  injectedCss.add(href);
  const link = document.createElement("link");
  link.rel = "stylesheet";
  link.href = href;
  document.head.appendChild(link);
}

export async function renderExtPage(
  descriptor: ExtPageDescriptor,
  host: HTMLElement,
  ctx: ExtRenderContext,
): Promise<void> {
  for (const href of descriptor.css) injectCss(href);
  let mod: { default?: { render?: (host: HTMLElement, ctx: ExtRenderContext) => Promise<void> } };
  try {
    mod = await import(/* @vite-ignore */ descriptor.module);
  } catch (exc) {
    throw new EngineError(
      "ext_page_failed",
      tf("扩展页模块加载失败：{0}（{1}）", descriptor.module, exc instanceof Error ? exc.message : String(exc)),
      0,
    );
  }
  const render = mod?.default?.render;
  if (typeof render !== "function") {
    throw new EngineError("ext_page_failed", tf("扩展页模块没有 render 导出：{0}", descriptor.module), 0);
  }
  await render(host, ctx);
}