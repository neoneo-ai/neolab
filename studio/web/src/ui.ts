/** 极简 DOM 基件：六页共用，不引框架。 */
import { icon, setIcon } from "./lib/icons";
import { t } from "./lib/i18n";

export type El = HTMLElement;

export function el(tag: string, opts: {
  class?: string;
  text?: string;
  html?: string;
  attrs?: Record<string, string>;
  on?: Record<string, (e: Event) => void>;
} = {}, children: (Node | null)[] = []): El {
  const node = document.createElement(tag);
  if (opts.class) node.className = opts.class;
  if (opts.text !== undefined) node.textContent = opts.text;
  if (opts.html) node.innerHTML = opts.html;
  for (const [k, v] of Object.entries(opts.attrs ?? {})) node.setAttribute(k, v);
  for (const [k, fn] of Object.entries(opts.on ?? {})) node.addEventListener(k, fn);
  for (const child of children) if (child) node.appendChild(child);
  return node;
}

export function panel(title: string, subtitle = ""): { root: El; body: El } {
  const body = el("div", { class: "panel-body" });
  const head = el("div", { class: "panel-head" }, [
    el("span", { class: "panel-title", text: title }),
    subtitle ? el("span", { class: "panel-sub", text: subtitle }) : null,
  ]);
  const root = el("section", { class: "panel" }, [head, body]);
  return { root, body };
}

export function row(children: (Node | null)[]): El {
  return el("div", { class: "row" }, children);
}

export function field(label: string, input: El, hint = ""): El {
  return el("label", { class: "field" }, [
    el("span", { class: "field-label", text: label }),
    input,
    hint ? el("span", { class: "field-hint", text: hint }) : null,
  ]);
}

export function textInput(value = "", attrs: Record<string, string> = {}): HTMLInputElement {
  return el("input", { class: "input", attrs: { value, ...attrs } }) as HTMLInputElement;
}

export function numberInput(value: number, attrs: Record<string, string> = {}): HTMLInputElement {
  return el("input", {
    class: "input",
    attrs: { type: "number", value: String(value), ...attrs },
  }) as HTMLInputElement;
}

export function select(options: { value: string; label: string; disabled?: boolean }[], value = ""): HTMLSelectElement {
  const node = el("select", { class: "input select" },
    options.map((o) => {
      const option = el("option", { text: o.label, attrs: { value: o.value } }) as HTMLOptionElement;
      // 分组标题（技能下拉那一发）：锁住选不中，值不进请求体
      if (o.disabled) option.disabled = true;
      return option;
    })) as HTMLSelectElement;
  if (value) node.value = value;
  return node;
}

export function textarea(value = "", rows = 4): HTMLTextAreaElement {
  return el("textarea", { class: "input textarea", attrs: { rows: String(rows) } },
    [document.createTextNode(value)]) as HTMLTextAreaElement;
}

export function button(label: string, onClick: () => void, kind: "primary" | "ghost" | "danger" = "ghost"): El {
  return el("button", {
    class: `btn btn-${kind}`,
    text: label,
    on: { click: () => onClick() },
  });
}

export function kv(pairs: [string, string | number][]): El {
  return el("dl", { class: "kv" },
    pairs.flatMap(([k, v]) => [el("dt", { text: k }), el("dd", { text: String(v) })]));
}

/** 引擎错误码原样上屏：不翻译、不粉饰成「生成失败」。 */
export function errorBox(code: string, message: string): El {
  return el("div", { class: "errbox" }, [
    el("code", { class: "errbox-code", text: code }),
    el("span", { class: "errbox-msg", text: message }),
  ]);
}

export function clear(node: El): void {
  while (node.firstChild) node.removeChild(node.firstChild);
}

/** 顶栏状态灯：离线只报状态，不弹错误框。 */
export function setEngineState(text: string, tone: "ok" | "warn" | "bad"): void {
  const node = document.getElementById("engine-state");
  if (!node) return;
  node.textContent = text;
  node.dataset.tone = tone;
}

export function toast(text: string): void {
  const host = document.getElementById("toasts");
  if (!host) return;
  const node = el("div", { class: "toast", text: text });
  host.appendChild(node);
  window.setTimeout(() => node.remove(), 4200);
}

/* ---------- M7 基件扩充：图标钮 / 复选 / 浮层菜单 / 轻量弹窗 ---------- */

/** 纯图标钮：钮面只有图标，文案交给 title（图标名见 lib/icons.ts）。 */
export function iconBtn(iconName: string, title: string, onClick: () => void, size = 14): El {
  const node = el("button", {
    class: "ns-icon-btn",
    attrs: { type: "button", title },
    on: { click: () => onClick() },
  });
  setIcon(node, iconName, size);
  return node;
}

/** 复选：文字就是勾选框右侧那一行，onChange 收到勾选后的值。 */
export function checkbox(label: string, checked: boolean, onChange?: (on: boolean) => void): El {
  const box = el("input", { class: "ns-checkbox", attrs: { type: "checkbox" } }) as HTMLInputElement;
  box.checked = checked;
  box.addEventListener("change", () => onChange?.(box.checked));
  return el("label", { class: "ns-check" }, [box, el("span", { text: label })]);
}

/* ---------- ⋯ 菜单：挂在锚点下方，点外面 / Esc 收窗。同一时刻只开一份。 ---------- */

export interface MenuItem {
  label: string;
  icon?: string;
  danger?: boolean;
  onClick: () => void;
}

let openedMenu: { overlay: HTMLElement; onKey: (e: KeyboardEvent) => void; onPress: (e: Event) => void } | null = null;

/** 菜单锚点：钉在一枚元素下方（工具条那种），或直接钉在屏幕上的一个点（画布空白处双击就地铺菜单）。
 *  点这一族吃 clientX/clientY —— `.ns-menu` 是 `position: fixed`，视口坐标就是落点坐标。 */
export type MenuAnchor = El | { x: number; y: number };

function anchorRect(anchor: MenuAnchor): { left: number; top: number; right: number; bottom: number } {
  const node = anchor as El;
  if (node && typeof node.getBoundingClientRect === "function") return node.getBoundingClientRect();
  const point = anchor as { x: number; y: number };
  return { left: point.x, top: point.y, right: point.x, bottom: point.y };
}

export function closeMenu(): void {
  if (!openedMenu) return;
  document.removeEventListener("keydown", openedMenu.onKey, true);
  document.removeEventListener("pointerdown", openedMenu.onPress, true);
  openedMenu.overlay.remove();
  openedMenu = null;
}

export function menu(anchor: MenuAnchor, items: MenuItem[]): void {
  if (openedMenu) closeMenu();
  const overlay = el("div", { class: "ns-menu", attrs: { style: "z-index:9950" } });
  for (const item of items) {
    overlay.appendChild(el("button", {
      class: `ns-menu-item${item.danger ? " ns-menu-danger" : ""}`,
      attrs: { type: "button" },
      on: {
        click: () => {
          closeMenu();
          item.onClick();
        },
      },
    }, [
      item.icon ? el("i", { class: "ns-menu-icon" }, [icon(item.icon, 14)]) : null,
      el("span", { text: item.label }),
    ]));
  }
  document.body.appendChild(overlay);
  const r = anchorRect(anchor);
  const w = overlay.offsetWidth, h = overlay.offsetHeight;
  overlay.style.left = `${Math.max(8, Math.min(r.left, window.innerWidth - 8 - w))}px`;
  overlay.style.top = `${r.bottom + h > window.innerHeight - 8 ? Math.max(8, r.top - h - 4) : r.bottom + 4}px`;

  const onKey = (e: KeyboardEvent) => {
    if (e.key !== "Escape") return;
    e.stopPropagation();
    closeMenu();
  };
  const onPress = (e: Event) => {
    if (!openedMenu) return;
    const t = e.target as HTMLElement;
    const node = anchor as El;
    if (openedMenu.overlay.contains(t)) return;
    if (node && typeof node.contains === "function" && node.contains(t)) return;   // 点这一族没有「自身」可豁免
    closeMenu();
  };
  openedMenu = { overlay, onKey, onPress };
  document.addEventListener("keydown", onKey, true);
  document.addEventListener("pointerdown", onPress, true);
}

/* ---------- 轻量弹窗：几何存 localStorage，Esc / 遮罩 / ✕ 三条退路。
 *  素材库与配方那种带拖窗与最大化的大窗用 lib/lib-modal.ts，这一枚是确认/表单窗。 ---------- */

export function modal(opts: {
  title: string;
  body: El;
  storageKey?: string;
  width?: number;
  onOpen?: (host: El, close: () => void) => void;
}): { root: El; open: () => void; close: () => void } {
  const key = opts.storageKey ?? "neo_studio_modal";
  const overlay = el("div", { class: "ns-modal ns-hidden", attrs: { role: "dialog", "aria-modal": "true" } });
  const titleEl = el("span", { class: "ns-modal-title", text: opts.title });
  const closeBtn = el("button", {
    class: "ns-icon-btn ns-modal-close", attrs: { type: "button", title: t("关闭（Esc）") }, text: "×",
  });
  const bodyHost = el("div", { class: "ns-modal-body" }, [opts.body]);
  const box = el("div", { class: "ns-modal-box" }, [
    el("div", { class: "ns-modal-head" }, [titleEl, closeBtn]),
    bodyHost,
  ]);
  if (opts.width) box.style.width = `${opts.width}px`;
  overlay.appendChild(box);

  let opened = false;
  const onKey = (e: KeyboardEvent) => { if (e.key === "Escape" && opened) close(); };

  function close(): void {
    if (!opened) return;
    opened = false;
    overlay.classList.add("ns-hidden");
    document.removeEventListener("keydown", onKey);
  }
  function open(): void {
    opened = true;
    overlay.classList.remove("ns-hidden");
    try {
      const raw = JSON.parse(localStorage.getItem(key) || "null") as { w?: number } | null;
      if (raw?.w && Number.isFinite(raw.w)) box.style.width = `${Math.max(320, Math.round(raw.w))}px`;
    } catch { /* 偏好读不到就用默认宽 */ }
    document.addEventListener("keydown", onKey);
    opts.onOpen?.(bodyHost, close);
  }
  closeBtn.onclick = (e) => { e.stopPropagation(); close(); };
  overlay.addEventListener("click", (e) => { if (e.target === overlay) close(); });
  return { root: overlay, open, close };
}

