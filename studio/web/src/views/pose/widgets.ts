/**
 * widgets.ts — 姿势页的小件工厂（形态与类名照参考端 studio/web/pose/pose.js）。
 *
 * 全是纯 DOM 工厂：不吃页面状态，也不往门禁数组里塞自己造的东西（btn/sel 的 gate 由调用处传进来）。
 * 文案一律由调用处 t() 包好再传进来 —— i18n 闸（tests/js/m9d-i18n.test.mjs）认的是调用处那一层，
 * 工厂里再 t() 一次等于把中文字面量藏在函数体内，扫描口径就瞎了。
 * 类名一律 ns-pose-*，与 styles.css 里那一段和参考端同名，不自创同义类名。
 */
import { setIconLabel } from "../../lib/icons";
import { el } from "../../ui";
import type { GateEl, MetaRow } from "./context";

/** 一颗带图标 + 文字的工具条钮：hostUi=true 下这是画布上唯一的界面，纯图标在中文宿主里认不出
 *  「姿势库 / 道具」是哪颗。造出来就进调用处那一道门禁。 */
export function btn(label: string, iconKey: string, gate: GateEl[], extra = ""): HTMLButtonElement {
  const b = el("button", { class: "ns-pose-btn" + extra, attrs: { type: "button" } }) as HTMLButtonElement;
  setIconLabel(b, iconKey, label);
  b.title = label;
  gate.push(b);
  return b;
}
export function sel(label: string, gate: GateEl[]): HTMLSelectElement {
  const s = el("select", { class: "ns-pose-sel", attrs: { title: label } }) as HTMLSelectElement;
  gate.push(s);
  return s;
}
export function field(placeholder: string): HTMLInputElement {
  return el("input", {
    class: "ns-pose-name",
    attrs: { type: "text", spellcheck: "false", placeholder },
  }) as HTMLInputElement;
}
export function row(kids: (Node | null)[]): HTMLElement {
  return el("div", { class: "ns-pose-row" }, kids);
}
export function list(extra = ""): HTMLElement {
  return el("div", { class: "ns-pose-list" + extra });
}
export function head(label: string): HTMLElement {
  return el("div", { class: "ns-pose-head", text: label });
}
export function group(label: string, kids: (Node | null)[]): HTMLElement {
  return el("section", { class: "ns-pose-group" }, [head(label), ...kids]);
}
export function opt(value: string, label: string): HTMLOptionElement {
  return el("option", { attrs: { value }, text: label }) as HTMLOptionElement;
}
export function imgEl(src: string, alt: string, cls: string): HTMLImageElement {
  return el("img", { class: cls, attrs: { src, alt, loading: "lazy" } }) as HTMLImageElement;
}
/** 一列分类 chip：整屏弹窗里的筛选要点着走 —— 下拉得先点开再挑一项，chip 让这一下点击落在分类名
 *  本身上。空串 key 就是「全部」那一颗；chip 每筛一遍重造一批，造出来按传进来的门禁落 disabled。 */
export function chipRow(rows: MetaRow[], active: string,
                        onPick: (k: string) => void, gated: boolean): HTMLButtonElement[] {
  return rows.map(({ key, label }) => {
    const on = key === active;
    const b = el("button", {
      class: "ns-pose-chip" + (on ? " ns-pose-chip-on" : ""),
      attrs: { type: "button", title: label, "aria-pressed": String(on) },
      text: label,
    }) as HTMLButtonElement;
    b.disabled = gated === false;
    b.addEventListener("click", () => onPick(key));
    return b;
  });
}
/** 下拉的一次重填：道具那一项页面给的是 { propKey, label }，value 落空时浏览器会拿 label 文本当
 *  value，面板发出去的就是「椅子」这种显示名，页面的道具定义表查不到。 */
export function fill(select: HTMLSelectElement, rows: { key?: string; propKey?: string; label?: string }[],
                     placeholder: string): void {
  select.replaceChildren(
    opt("", placeholder),
    ...rows.map((r) => opt(String(r.key ?? r.propKey ?? ""), r.label || r.key || r.propKey || "")),
  );
}
/** 画布状态一行：键名在左、值在右；空值出破折号，不出「undefined」 */
export function stateRow(key: string, label: string, value: string): HTMLElement {
  return el("div", { class: "ns-pose-state-row", attrs: { "data-state-key": key } }, [
    el("span", { class: "ns-pose-state-key", text: label }),
    el("span", { class: "ns-pose-state-val", text: value }),
  ]);
}
/** meta/list 的一行归一：页面给的是字符串数组或 { key, label, hint } 数组，两档都吃得下 */
export function metaRows(raw: unknown): MetaRow[] {
  return ((raw as (string | { key?: string; label?: string; hint?: string })[]) || [])
    .filter((r) => !r || typeof r === "string" || typeof r === "object")
    .map((r) => {
      if (typeof r === "string") return { key: r, label: r, hint: "" };
      const key = String(r?.key ?? "");
      return { key, label: r?.label || key, hint: r?.hint || "" };
    })
    .filter((r) => r.key);
}
