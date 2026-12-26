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

export function numberInput(value: number | null, attrs: Record<string, string> = {}): HTMLInputElement {
  return el("input", {
    class: "input",
    attrs: { type: "number", value: value === null || value === undefined ? "" : String(value), ...attrs },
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
  enhanceSelectPopover(node);
  return node;
}

/** 列表层的一行（尺寸列表层与 select 换层共用）：图标可选（朝向记号那类），锁住档列得见选不中；
 *  dir = 候选所在的子目录（模型 / LoRA 那类清单按目录过滤芯片吃这一枚，空 = 不在子目录里） */
export interface ChipListItem {
  value: string;
  label: string;
  title?: string;
  icon?: string;
  dir?: string;
  /** 文件 mtime（毫秒）：排序切换的「时间」档吃它（清单 stat 那一枚，读不动 = 0） */
  mtime?: number;
  disabled?: boolean;
}

/** 列表层本体（尺寸列表层与 select 换层吃同一件）：可滚的行 + 档多时顶上一枚过滤框。
 *  过滤 = 大小写不敏感的子串收窄；阈值（10 档）以下不铺框 —— 模式那种三档的列表不需要。
 *  行渲染 / 选中标记 / 滚进视野 / Enter 挑收窄后第一档全在这一处：两层列表各写一份就会走样。
 *  过滤框 sticky 在面板顶（面板自己滚，框 stays 顶上）。 */
export function buildListBody(o: {
  items: ChipListItem[];
  filterThreshold?: number;
  onPick: (value: string) => void;
  /** 过滤收窄后回调一次：层要按新高度重新锚回触发源（不重锚就缩成一小块飘在半空） */
  onFilter?: (q: string) => void;
  /** 排序钮只给文件列表（模型 / LoRA 那类带子目录的候选）：尺寸 / 模式 / 家族这些
   *  列表按时间排没有意义（用户拍「排序只用于模型或 lora 等文件列表」） */
  sortable?: boolean;
}): {
  body: HTMLElement;
  mark: (value: string) => void;
  /** 开层默认落点：光标回第一行、列表回顶 */
  landFirst: () => void;
  focusFilter: () => void;
  resetFilter: () => void;
} {
  const threshold = o.filterThreshold ?? 10;
  // 壳 = 列表区（滚）+ 过滤框（钉在壳底、贴着锚点上方）：过滤框放层顶的话，一收窄重锚
  // 顶边就跳、打字时框跟着跑（用户拍的就是这个）；放层底则无论列表怎么缩框都不动
  const body = el("div", { class: "ns-chip-list-wrap" });
  const list = el("div", { class: "ns-chip-list" });
  body.appendChild(list);
  const rows: { value: string; node: HTMLElement; label: string; dir: string; mtime: number; disabled: boolean }[] = [];
  for (const it of o.items) {
    const row = el("button", {
      class: "ns-chip-list-row",
      attrs: { type: "button", title: it.title || it.label || "" },
      text: it.label || "",
    }) as HTMLButtonElement;
    if (it.icon) {
      const mk = icon(it.icon, 12);
      mk.classList.add("ns-size-orient");
      row.prepend(mk);
    }
    // 锁住的候选（分组标题那类）：列得见、选不中
    if (it.disabled) row.disabled = true;
    row.addEventListener("click", () => o.onPick(it.value));
    rows.push({
      value: it.value, node: row, label: it.label || "", dir: it.dir || "",
      mtime: it.mtime ?? 0, disabled: !!it.disabled,
    });
    list.appendChild(row);
  }
  let dirFilter = "";
  // 滤空时给一行说明：空面板看着像坏了，说破比静默强
  const emptyRow = el("div", { class: "ns-chip-list-empty", text: t("无匹配档") });
  emptyRow.hidden = true;
  list.appendChild(emptyRow);
  const applyFilter = (): void => {
    const q = filter ? filter.value.trim().toLowerCase() : "";
    let vis = 0;
    for (const r of rows) {
      const textOk = !q || r.label.toLowerCase().includes(q);
      const dirOk = !dirFilter || r.dir === dirFilter;
      r.node.hidden = !(textOk && dirOk);
      if (!r.node.hidden) vis += 1;
    }
    emptyRow.hidden = vis > 0;
  };
  const filter = o.items.length >= threshold
    ? el("input", {
        class: "input ns-chip-list-filter",
        attrs: { type: "text", placeholder: t("输入关键词过滤"), autocomplete: "off" },
      }) as HTMLInputElement
    : null;
  // 子目录过滤芯片：模型 / LoRA 的候选行把子目录信息拉平成文件名，输入框上面补一排芯片
  // 按目录收窄（单选切换，点选中的那颗回全部）；目录不够多不铺（同一目录芯片纯噪声）。
  // 标签在上、框在下（用户拍的顺序）：先挑目录再打字，视线一路往下
  const dirs = Array.from(new Set(o.items.map((it) => it.dir || "").filter(Boolean)));
  let syncNav: () => void = () => {};
  if (dirs.length >= 2) {
    // 单行 + 两侧箭头钮换页滚：横向滚动条那 ~5px 行高省掉（用户拍的）—— 箭头与左右
    // 键盘键同走 scrollBy，滚到头那头disabled压暗
    const dirRow = el("div", { class: "ns-chip-list-dirs" });
    const navRow = el("div", { class: "ns-chip-list-dirnav-row" });
    const mkNav = (left: boolean): HTMLButtonElement => {
      const label = left ? t("向左滚动标签") : t("向右滚动标签");
      const btn = el("button", {
        class: "ns-chip-list-dirnav",
        attrs: { type: "button", title: label, "aria-label": label },
      }) as HTMLButtonElement;
      const svg = icon("chevron", 12);
      if (left) svg.style.transform = "rotate(180deg)";
      btn.appendChild(svg);
      btn.addEventListener("click", () => { dirRow.scrollBy({ left: left ? -96 : 96 }); syncNav(); });
      return btn;
    };
    const leftBtn = mkNav(true);
    const rightBtn = mkNav(false);
    syncNav = (): void => {
      const max = dirRow.scrollWidth - dirRow.clientWidth;
      leftBtn.disabled = dirRow.scrollLeft <= 0;
      rightBtn.disabled = dirRow.scrollLeft >= max - 1;
    };
    dirRow.addEventListener("scroll", syncNav);
    const chips: { node: HTMLElement; dir: string }[] = [];
    const mkChip = (label: string, dir: string): void => {
      const chip = el("button", {
        class: dir === dirFilter ? "ns-chip-list-dir is-on" : "ns-chip-list-dir",
        attrs: { type: "button", "data-dir": dir, title: dir },
        text: label,
      }) as HTMLButtonElement;
      chip.addEventListener("click", () => {
        dirFilter = dirFilter === dir ? "" : dir;
        for (const c of chips) c.node.classList.toggle("is-on", c.dir === dirFilter);
        applyFilter();
        landFirst();
        // 单行横滚：点到的那颗滚进视野（滚到一半点的标签不跑出视野外）
        chip.scrollIntoView({ block: "nearest", inline: "nearest" });
        syncNav();
        o.onFilter?.(filter ? filter.value.trim().toLowerCase() : "");
      });
      chips.push({ node: chip, dir });
      dirRow.appendChild(chip);
    };
    mkChip(t("全部"), "");
    // 芯片面只铺叶子段（相当于标签）：全目录进悬浮 title，过滤与点亮仍认全目录
    for (const d of dirs) mkChip(d.slice(d.lastIndexOf("/") + 1) || d, d);
    navRow.append(leftBtn, dirRow, rightBtn);
    body.appendChild(navRow);
    requestAnimationFrame(syncNav);
  }
  if (filter) {
    filter.addEventListener("input", () => {
      applyFilter();
      // 过滤过程中光标跟回收窄结果的第一行（Enter = 顶匹配）：不跟的话光标留在被滤掉
      // 的行上，回车就选了一条看不见的
      landFirst();
      syncNav();
      o.onFilter?.(filter.value.trim().toLowerCase());
    });
  }
  // 排序钮只给文件列表（模型 / LoRA 那类带 data-dir 的候选）：尺寸 / 模式 / 家族这些
  // 列表按时间排没有意义（用户拍「排序只用于模型或 lora 等文件列表」）
  let sortBtn: HTMLButtonElement | null = null;
  let applySort: () => void = () => {};
  if (o.sortable && filter) {
    let sortMode: "name" | "time" = "name";
    applySort = (): void => {
      const sorted = [...rows].sort((a, b) => sortMode === "time"
        ? (b.mtime - a.mtime) || a.value.localeCompare(b.value, "en")
        : a.value.localeCompare(b.value, "en"));
      rows.length = 0;
      rows.push(...sorted);
      for (const r of rows) list.appendChild(r.node);
      list.appendChild(emptyRow);
    };
    const sortLabel = (): string => (sortMode === "name" ? t("名称") : t("时间"));
    sortBtn = el("button", {
      class: "ns-chip-list-dir ns-chip-list-sortbtn",
      attrs: { type: "button" },
    }) as HTMLButtonElement;
    // 图标打头；标签进 span —— 切换时只换标签不连图标一起替掉（textContent 一把换会把它抹掉）
    sortBtn.appendChild(icon("arrow-up-down", 12));
    const sortLabelNode = el("span", { text: sortLabel() });
    sortBtn.appendChild(sortLabelNode);
    sortBtn.addEventListener("click", () => {
      sortMode = sortMode === "name" ? "time" : "name";
      sortLabelNode.textContent = sortLabel();
      applySort();
      applyFilter();
      landFirst();
    });
  }
  // 过滤行：过滤框够阈值就一定进 DOM（它是键盘导航的落点，藏不得），排序钮才按文件列表加；
  // 输入框吃余宽、排序钮钉右：同一行（钉在壳底，列表怎么缩框都不跑）
  if (filter) {
    const filterRow = el("div", { class: "ns-chip-list-filter-row" });
    filterRow.appendChild(filter);
    if (sortBtn) filterRow.appendChild(sortBtn);
    body.appendChild(filterRow);
    applySort();
  }
  const mark = (value: string): void => {
    for (const r of rows) r.node.classList.toggle("is-on", r.value === value);
  };
  /* 键盘导航：光标（is-active）与选中档（is-on）分开 —— 开层光标落第一行（用户拍的默认），
     上下箭头走光标、回车选光标行；过滤把光标行滤掉时光标作废，下次走光标从第一行起 */
  const visibleRows = (): HTMLElement[] => rows.filter((r) => !r.disabled && !r.node.hidden).map((r) => r.node);
  const scrollRow = (node: HTMLElement): void => {
    const lr = list.getBoundingClientRect();
    const rr = node.getBoundingClientRect();
    if (rr.top < lr.top) list.scrollTop -= lr.top - rr.top;
    else if (rr.bottom > lr.bottom) list.scrollTop += rr.bottom - lr.bottom;
  };
  const cursorNode = (): HTMLElement | null => list.querySelector(".ns-chip-list-row.is-active");
  const setActive = (node: HTMLElement | null): void => {
    for (const r of rows) r.node.classList.remove("is-active");
    if (!node) return;
    node.classList.add("is-active");
    scrollRow(node);
  };
  const move = (delta: number): void => {
    const vs = visibleRows();
    if (!vs.length) return;
    const cur = cursorNode();
    const i = cur ? vs.indexOf(cur) : -1;
    const next = i < 0 ? (delta > 0 ? 0 : vs.length - 1) : Math.min(vs.length - 1, Math.max(0, i + delta));
    setActive(vs[next]);
  };
  const confirm = (): void => {
    const cur = cursorNode();
    const hit = rows.find((r) => r.node === cur);
    if (hit) o.onPick(hit.value);
  };
  const landFirst = (): void => {
    list.scrollTop = 0;
    setActive(visibleRows()[0] ?? null);
  };
  body.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") { e.preventDefault(); move(1); }
    else if (e.key === "ArrowUp") { e.preventDefault(); move(-1); }
    else if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      // 标签排单行横滚：左右箭头推着走（上下箭头是列表光标，这两枚归标签排）
      const dr = body.querySelector(".ns-chip-list-dirs");
      if (!dr) return;
      e.preventDefault();
      dr.scrollBy({ left: e.key === "ArrowLeft" ? -96 : 96 });
    }
    else if (e.key === "Enter") { e.preventDefault(); confirm(); }
    else if (e.key === "Home" || e.key === "End") {
      // 光标直达头 / 尾（长列表里逐格按太磨人）
      e.preventDefault();
      const vs = visibleRows();
      if (vs.length) setActive(e.key === "Home" ? vs[0] : vs[vs.length - 1]);
    }
    else if (e.key === "PageDown" || e.key === "PageUp") {
      // 整页翻：步长 = 列表高除行高（行高按 31px 估，差一格不伤导航）
      e.preventDefault();
      move(e.key === "PageDown" ? Math.max(1, Math.floor(list.clientHeight / 31))
        : -Math.max(1, Math.floor(list.clientHeight / 31)));
    }
  });
  return {
    body,
    mark,
    landFirst,
    focusFilter: () => filter?.focus(),
    resetFilter: () => {
      if (!filter) return;
      filter.value = "";
      for (const r of rows) r.node.hidden = false;
    },
  };
}

/** 原生 select 的固有宽度吃最宽的那枚选项（Chromium 口径），不是选中值 ——
 *  拿画布量选中那行的文字宽度回写 select 宽度：胶囊读的是选中值整值，宽度跟值走。
 *  没挂进文档时计算样式不可信（字体回落画布默认），等挂上再量。 */
const measureCtx = typeof document === "undefined" ? null : document.createElement("canvas").getContext("2d");
export function fitSelectWidth(select: HTMLSelectElement): void {
  const apply = (): void => {
    const text = select.selectedOptions?.[0]?.textContent ?? "";
    if (!measureCtx || !text) {
      select.style.width = "";
      return;
    }
    const style = getComputedStyle(select);
    measureCtx.font = `${style.fontSize} ${style.fontFamily}`;
    select.style.width = `${Math.ceil(measureCtx.measureText(text).width) + 2}px`;
  };
  if (select.isConnected) {
    apply();
    return;
  }
  let frames = 0;
  const wait = (): void => {
    if (select.isConnected) {
      apply();
      return;
    }
    frames += 1;
    if (frames < 60) requestAnimationFrame(wait);
  };
  requestAnimationFrame(wait);
}

/** 原生弹出层换成可滚列表层：系统下拉一次铺满整档、没有行距也没有高度上限 ——
 *  模型文件那类二十几枚的清单弹开就是半屏密铺。select 本身仍是状态容器（取值 / change /
 *  候选重铺全走原路），这里只拦「打开」那一发手势，换上钉住高度、内部滚、行有行距的层
 *  （浮层外观与 .ns-chip-list-panel 同一副）。键盘路（Enter / 空格 / 方向键）同走层，Esc 收。 */
export function enhanceSelectPopover(sel: HTMLSelectElement): void {
  let panel: HTMLElement | null = null;
  const onDoc = (e: Event): void => {
    if (panel && !panel.contains(e.target as Node) && e.target !== sel) close();
  };
  const onKey = (e: Event): void => {
    if ((e as KeyboardEvent).key === "Escape") close();
  };
  const close = (): void => {
    if (!panel) return;
    panel.remove();
    panel = null;
    cancelAnimationFrame(raf);
    document.removeEventListener("pointerdown", onDoc, true);
    document.removeEventListener("keydown", onKey, true);
    // 浮层挂在 body 上：换页（路由重建）时不收就会飘在新页面上 —— 与 chipPanel 同一条离场线
    window.removeEventListener("neo:page-leave", close);
  };
  let raf = 0;
  const open = (): void => {
    if (panel) { close(); return; }
    if (sel.disabled) return;
    // 过滤收窄的回调要重锚触发源：place 在层建好后才赋值，onFilter 只调这个变量
    let place = (): void => {};
    const body = buildListBody({
      items: Array.from(sel.options).map((op) => ({
        value: op.value, label: op.label || "", title: op.title || "",
        dir: op.getAttribute("data-dir") ?? "", mtime: Number(op.getAttribute("data-mtime") ?? 0),
        disabled: op.disabled,
      })),
      // 文件列表的认法：候选带 data-dir（角色格 / LoRA 格都带；家族 / 模式 / 采样这些不带你
      // 就不是文件列表）。开层时选项早重铺完，这一眼看得准
      sortable: Array.from(sel.options).some((op) => op.hasAttribute("data-dir")),
      onPick: (v) => {
        sel.value = v;
        sel.dispatchEvent(new Event("change", { bubbles: true }));
        close();
      },
      onFilter: () => place(),
    });
    panel = el("div", { class: "ns-param-panel ns-chip-list-panel ns-chip-list-panel-auto" }, [body.body]);
    document.body.appendChild(panel);
    const p = panel;
    /** 锚回触发源：上方放不下才落到下沿。过滤收窄后层会缩 —— 不重锚就缩成一小块飘在半空 */
    place = (): void => {
      const r = sel.getBoundingClientRect();
      const w = p.offsetWidth;
      const h = p.offsetHeight;
      const left = Math.max(8, Math.min(r.left, window.innerWidth - w - 8));
      const above = r.top - h - 6;
      p.style.left = `${left}px`;
      p.style.top = `${above > 8 ? above : Math.min(r.bottom + 6, window.innerHeight - h - 8)}px`;
    };
    place();
    body.mark(sel.value);
    // 开层光标落第一行（键盘导航的默认落点），列表回顶
    body.landFirst();
    // 档多的层（模型文件那类）开就把光标送进过滤框：手不用先挪到框上
    body.focusFilter();
    document.addEventListener("pointerdown", onDoc, true);
    document.addEventListener("keydown", onKey, true);
    window.addEventListener("neo:page-leave", close, { once: true });
    // 锚每帧看着：触发源被重铺 / 收起（select 换了节点、面板被收）时浮层就没了锚 ——
    // 悬在半空谁也不挨着就是用户看到的样子，当场收
    const watch = (): void => {
      if (!panel) return;
      if (sel.getClientRects().length === 0) { close(); return; }
      raf = requestAnimationFrame(watch);
    };
    raf = requestAnimationFrame(watch);
  };
  // 原生弹出由 pointerdown 触发：先拦掉手势，click / 键盘再开自己的层
  sel.addEventListener("pointerdown", (e) => { e.preventDefault(); });
  sel.addEventListener("click", (e) => { e.preventDefault(); open(); });
  sel.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " " || e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      open();
    }
  });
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

