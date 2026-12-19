/**
 * palette.ts — 命令面板 + 快捷键表（B2，ref: FreeVideo web/palette.js，Apache-2.0）。
 *
 * Ctrl+K 开面板：命令源 = 注册表 STUDIO_APPS（页面跳转）+ 各页登记的动作（生成 / 取消 /
 * 打开队列等，lib/shortcuts.ts 的注册表，按当前页过滤）。模糊匹配只做子序列打分 ——
 * FreeVideo 的手写模糊匹配留这个骨架就够，不抄全文：query 的每个字符按序出现在文本里
 * （大小写不敏感），连续命中与词首命中加分。↑↓ 移选中、Enter 执行、Esc / 点遮罩收。
 *
 * "?" 开快捷键表：注册表里带 keys 的命令静态列一份（面板是搜索，快捷键表是翻阅，同一份表两种看法）。
 *
 * 纯逻辑（打分 / 排序 / 选中移动 / 命令收集）在文件前半，Node 可直测（palette.test.mjs）；
 * 浮层 DOM 在后半。engine 不在导入图里（面板只碰注册表与路由），测试导入不炸。
 */
import { el } from "../ui";
import { t, tf } from "./i18n";
import { parseHash, STUDIO_APPS } from "./registry";
import { shortcuts, type CommandDef, type ShortcutRegistry } from "./shortcuts";

/* ---------------- 纯逻辑（Node 直测） ---------------- */

/** 子序列模糊打分：query 每个字符按序出现在 text（小写对小写）才算命中；
 *  每个命中字符 +1，连续命中每格再 +2，词首（串首或前一个字符是空白/标点）+3；
 *  有一个字符找不到 = -1（不命中）。空 query = 0（全收，中性分）。 */
export function fuzzyScore(query: string, text: string): number {
  const q = String(query ?? "").toLowerCase();
  const s = String(text ?? "").toLowerCase();
  if (!q) return 0;
  if (!s) return -1;
  let score = 0;
  let pos = 0;
  let prev = -2;
  for (const ch of q) {
    const at = s.indexOf(ch, pos);
    if (at < 0) return -1;
    score += 1;
    if (at === prev + 1) score += 2;
    if (at === 0 || !/[\p{L}\p{N}]/u.test(s[at - 1])) score += 3;
    prev = at;
    pos = at + 1;
  }
  return score;
}

export interface PaletteItem {
  id: string;
  title: string;
  sub?: string;
  keys?: string;
  run: () => void;
}

/** 收窄并排序：空 query 原序全收；非空只留命中（分 > 0），分高在前、同分原序在前。
 *  sub 也吃打分但减 2 分 —— 标题命中永远排在副文案命中前面。 */
export function rankItems(items: PaletteItem[], query: string): PaletteItem[] {
  const q = String(query ?? "").trim();
  if (!q) return items;
  const scored = items
    .map((item, i) => {
      const title = fuzzyScore(q, item.title);
      const sub = item.sub ? fuzzyScore(q, item.sub) - 2 : -1;
      return { item, i, score: Math.max(title, sub) };
    })
    .filter((r) => r.score > 0);
  scored.sort((a, b) => b.score - a.score || a.i - b.i);
  return scored.map((r) => r.item);
}

/** ↑↓ 选中移动（循环绕回）：count 0 = 无处 selectable（-1）；从「无选中」出发
 *  往下落第一行、往上落最后一行。 */
export function moveSelection(index: number, delta: number, count: number): number {
  if (count <= 0) return -1;
  const cur = index < 0 ? (delta > 0 ? -1 : count) : index;
  return ((cur + delta) % count + count) % count;
}

/** 面板命令源：注册表动作（全局 + 当前页；`noPalette` 的键落专用命令不进）在前，
 *  页面跳转（STUDIO_APPS 派生、去掉当前页）在后。
 *  跳转的 run 只写 hash —— 路由怎么落是壳的事（与队列面板「到该页」同一交法）。 */
export function paletteCommands(reg: ShortcutRegistry, page: string): PaletteItem[] {
  const acts: PaletteItem[] = reg.list()
    .filter((def: CommandDef) => !def.noPalette && (!def.page || def.page === page))
    .map((def: CommandDef) => ({
      id: def.id, title: def.title, keys: def.keys,
      sub: def.page ? "" : t("全局"),
      run: def.run,
    }));
  const jumps: PaletteItem[] = STUDIO_APPS
    .filter((app) => app.ready && app.id !== page)
    .map((app) => ({
      id: `page.${app.id}`,
      title: app.title ?? app.tab ?? app.id,
      sub: app.sub ?? "",
      run: () => { location.hash = `/${app.id}`; },
    }));
  return [...acts, ...jumps];
}

/* ---------------- 浮层 DOM ---------------- */

let overlay: HTMLElement | null = null;
let backdropEl: HTMLElement | null = null;
/** 面板开着时归面板的键落（↑↓/Enter）：capture 相位截住后派发给这里（Esc 就地收）。 */
let keyHandler: ((key: string) => void) | null = null;

function closePalette(): void {
  overlay?.remove();
  backdropEl?.remove();
  overlay = null;
  backdropEl = null;
  keyHandler = null;
  document.removeEventListener("keydown", onOverlayKey, true);
}

function onOverlayKey(e: KeyboardEvent): void {
  if (!overlay) return;
  if (e.key === "Escape") {
    e.preventDefault();
    e.stopPropagation();
    closePalette();
    return;
  }
  // capture 抢在页面自己的键落之前：面板开着时 ↑↓/Enter 归面板，不放给底下的页
  if (keyHandler && (e.key === "ArrowDown" || e.key === "ArrowUp" || e.key === "Enter")) {
    e.preventDefault();
    e.stopPropagation();
    keyHandler(e.key);
  }
}

function makeBackdrop(onClose: () => void): HTMLElement {
  return el("div", {
    class: "ns-palette-backdrop",
    on: { click: (e) => { if (e.target === backdropEl) onClose(); } },
  });
}

/** 开命令面板（Ctrl+K）：已开着不叠第二份。 */
export function openPalette(): void {
  if (overlay) return;
  const page = parseHash(location.hash).page;
  const items = paletteCommands(shortcuts, page);
  let query = "";
  let ranked = items;
  let sel = 0;

  backdropEl = makeBackdrop(closePalette);
  const input = el("input", {
    class: "ns-palette-input",
    attrs: { type: "text", placeholder: t("输入命令或页面名…"), spellcheck: "false", autocomplete: "off" },
  }) as HTMLInputElement;
  const list = el("div", { class: "ns-palette-list" });
  const empty = el("div", { class: "ns-palette-empty" });
  empty.hidden = true;
  const box = el("div", { class: "ns-palette", attrs: { role: "dialog", "aria-modal": "true" } }, [
    input, list, empty,
  ]);
  overlay = box;
  document.body.append(backdropEl, box);
  document.addEventListener("keydown", onOverlayKey, true);

  const paintSel = (): void => {
    for (const node of Array.from(list.children)) {
      node.classList.toggle("is-on", (node as HTMLElement).dataset.idx === String(sel));
    }
    list.children[sel]?.scrollIntoView({ block: "nearest" });
  };
  const runSel = (): void => {
    const item = ranked[sel];
    closePalette();
    item?.run();
  };
  const paintList = (): void => {
    list.replaceChildren();
    ranked.forEach((item, i) => {
      const row = el("button", {
        class: "ns-palette-row",
        attrs: { type: "button", "data-idx": String(i) },
      }, [
        el("span", { class: "ns-palette-title", text: item.title }),
        item.sub ? el("span", { class: "ns-palette-sub", text: item.sub }) : null,
        item.keys ? el("kbd", { class: "ns-palette-keys", text: item.keys }) : null,
      ]);
      row.addEventListener("click", () => { sel = i; runSel(); });
      row.addEventListener("pointerenter", () => { sel = i; paintSel(); });
      list.appendChild(row);
    });
    empty.hidden = ranked.length > 0;
    empty.textContent = query ? tf("没有匹配「{0}」的命令", query) : t("没有匹配的命令");
    sel = 0;
    paintSel();
  };

  input.addEventListener("input", () => {
    query = input.value;
    ranked = rankItems(items, query);
    paintList();
  });
  keyHandler = (key: string): void => {
    if (key === "Enter") { runSel(); return; }
    sel = moveSelection(sel, key === "ArrowDown" ? 1 : -1, ranked.length);
    paintSel();
  };

  paintList();
  input.focus();
}

/** 开快捷键表（?）：注册表里带 keys 的命令静态列一份 —— 单一来源（Ctrl+K / ?  themselves
 *  也是注册表里的命令，不再手写引导行：手写的会与注册表那行重复，改绑一边另一边就旧）。 */
export function openShortcutHelp(): void {
  if (overlay) return;
  backdropEl = makeBackdrop(closePalette);
  const rows: HTMLElement[] = [];
  for (const def of shortcuts.list()) {
    const keys = String(def.keys ?? "");
    if (!keys) continue;
    rows.push(el("div", { class: "ns-palette-help-row" }, [
      el("kbd", { class: "ns-palette-keys", text: keys }),
      el("span", { class: "ns-palette-title", text: def.title }),
      def.page ? el("span", { class: "ns-palette-sub", text: def.page }) : null,
    ]));
  }
  const box = el("div", {
    class: "ns-palette ns-palette-help",
    attrs: { role: "dialog", "aria-modal": "true" },
  }, [
    el("div", { class: "ns-palette-help-head" }, [
      el("span", { class: "ns-palette-title", text: t("快捷键表") }),
      el("span", { class: "ns-palette-sub", text: t("Esc 关闭") }),
    ]),
    ...rows,
  ]);
  overlay = box;
  document.body.append(backdropEl, box);
  document.addEventListener("keydown", onOverlayKey, true);
}