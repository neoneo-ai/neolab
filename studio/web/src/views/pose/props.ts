/**
 * props.ts — 道具弹窗：一整页卡片（和姿势库同一扇素材库外壳）。
 *
 * 一件一张卡片，点卡片就是加一件（posemy 那种口径），不先选中再按「添加道具」——
 * 多一步只为了让用户再确认一次自己刚点的那张图。道具表只有页面 meta/list 那一份，宿主不复刻定义。
 * 一页 PROP_PAGE_SIZE 件：分类 chip 在卡片上面，页码条在下方，搜索框住标题栏右侧。
 * 页码是布局偏好，落在 localStorage，重开停在同一页。
 */
import { t, tf } from "../../lib/i18n";
import { el, toast } from "../../ui";
import type { LibraryModal } from "../../lib/lib-modal";
import {
  MODELS_PREFIX, PROP_PAGE_KEY, PROP_PAGE_SIZE, PROPS_DIRNAME, propSourceOf, propSourceRows,
  resolvePropChoice, type PropChoice,
} from "../../lib/pose-bridge";
import type { PoseCtx } from "./context";
import type { Chrome } from "./chrome";
import { chipRow, head, imgEl, row } from "./widgets";

export interface PropsPanel {
  modal: LibraryModal;
  /** 工具条上那颗「道具」钮（亮起态跟着弹窗开合走） */
  chip: HTMLButtonElement;
  /** 搜索框钉在弹窗标题栏右侧，由本模块持有 */
  search: HTMLInputElement;
  open(): void;
  close(): void;
  isOpen(): boolean;
  paintGrid(): void;
  /** 场上道具一行一件：落点写在行上 —— 道具自己找的空位，用户要能看见它落在哪（面板不猜坐标，页面算完报回来） */
  paintOnStage(data: Record<string, unknown>): void;
  /** 道具变动则重问一次 prop/list */
  refresh(): Promise<void>;
}

export function createPropsPanel(ctx: PoseCtx, chrome: Chrome): PropsPanel {
  const { dom, state, panelGate } = ctx;

  const modal = chrome.makeModal({ storageKey: "neo_studio_pose_propmodal", scope: "pose" });
  const search = el("input", {
    class: "ns-pose-prop-search",
    attrs: { type: "search", spellcheck: "false", placeholder: t("搜索道具（名字 / 云端）") },
  }) as HTMLInputElement;
  const chips = el("div", { class: "ns-pose-row ns-pose-prop-chips" });
  const grid = el("div", { class: "ns-pose-prop-grid" });
  const meta = el("p", { class: "ns-pose-prop-meta" });
  const pager = el("div", { class: "ns-pose-prop-pager" });
  pager.hidden = true;
  panelGate.push(search);

  const pane = el("div", { class: "ns-pose-proppane" }, [
    el("div", { class: "ns-pose-prop-tools" }, [dom.propName]),
    chips,
    meta,
    grid,
    pager,
    row([dom.btnGroundProp, dom.btnDelProp]),
    el("div", { class: "ns-pose-prop-added" }, [head(t("场上道具")), dom.propList]),
  ]);
  modal.setContent(pane);
  modal.setTitlebarExtra(search);
  const chip = chrome.dockAction("left", { label: t("道具"), iconKey: "target", action: () => { api.open(); } });
  modal.setOnClose(() => chrome.paintDockModal(chip, modal));

  function allChoices(): PropChoice[] {
    return state.propChoices.map((c) => ({
      key: String(c.key ?? c.propKey ?? ""),
      label: c.label,
      source: String(c.source || ""),
      preview: String(c.preview || ""),
    }));
  }
  /** 卡片的预览图地址：注册表 preview 是道具目录里的相对路径，本机那一级就是页面写死的 /models/props/；
   *  内置道具没有注册表行，按 preview/builtin-<id>.png 这条约定名取。
   *  两处都没图就是真没图，卡片出「无预览」，不给它挂一张转圈的 <img> */
  function previewUrl(c: PropChoice): string {
    const builtinId = c.key.startsWith("builtin:") ? c.key.slice("builtin:".length) : "";
    const rel = c.preview || (builtinId ? `preview/builtin-${builtinId}.png` : "");
    if (!rel) return "";
    return `${MODELS_PREFIX}/${PROPS_DIRNAME}/${rel.replace(/^\/+/, "")}`;
  }


  function card(c: PropChoice): HTMLButtonElement {
    const url = previewUrl(c);
    const pic = el("span", { class: "ns-pose-prop-pic" });
    if (url) {
      const img = imgEl(url, c.label, "ns-pose-prop-thumb");
      // 图不在仓库里（道具没渲染过、随包只发了 GLB 没发图）就在卡片里说，不挂一张坏图
      img.onerror = () => img.replaceWith(el("span", { class: "ns-pose-prop-noimg", text: t("无预览") }));
      pic.append(img);
    } else {
      pic.append(el("span", { class: "ns-pose-prop-noimg", text: t("无预览") }));
    }
    const node = el("button", {
      class: "ns-pose-prop-card",
      attrs: { type: "button", title: tf("点到画布上：{0}", c.label), "data-prop-key": c.key },
    }, [
      pic,
      el("span", { class: "ns-pose-prop-label", text: c.label }),
      ...(c.cloud ? [el("span", { class: "ns-pose-prop-badge", text: t("云端") })] : []),
    ]) as HTMLButtonElement;
    // 卡片不在 panelGate 里（每画一页就重造一批）：缺命令层时整页禁用，点了只会在页面里空转
    node.disabled = state.caps.hostUi !== true;
    node.onclick = () => void ctx.run(() => addChoice(c.key));
    return node;
  }
  /** 搜索框与分类 chip 当前筛出来的那批：卡片、页码条与「搜索回车」共用这一份，不各算一遍 */
  function rows(): PropChoice[] {
    const q = search.value.trim().toLowerCase();
    const all = state.propSourceKey
      ? allChoices().filter((c) => propSourceOf(c) === state.propSourceKey)
      : allChoices();
    return q ? all.filter((c) => `${c.label} ${c.key}`.toLowerCase().includes(q)) : all;
  }
  function savePage(): void {
    try { localStorage.setItem(PROP_PAGE_KEY, String(state.propPageIdx)); } catch { /* 隐私模式写不进偏好，页码本次有效就够 */ }
  }
  /** 页码条：首页三颗、当前页前后各一颗、末页三颗，中间空档用省略号接上；一页装得下就整条不出 */
  function paintPager(pages: number): void {
    if (pages <= 1) { pager.hidden = true; pager.replaceChildren(); return; }
    pager.hidden = false;
    const idx: number[] = [];
    const push = (p: number) => { if (p >= 0 && p < pages && !idx.includes(p)) idx.push(p); };
    push(0); push(1); push(2);
    push(state.propPageIdx - 1); push(state.propPageIdx); push(state.propPageIdx + 1);
    push(pages - 3); push(pages - 2); push(pages - 1);
    idx.sort((a, b) => a - b);
    const kids: Node[] = [];
    let prev = -2;
    for (const p of idx) {
      if (p > prev + 1) kids.push(el("span", { class: "ns-pose-prop-page-dots", text: "…" }));
      const cur = p === state.propPageIdx;
      const b = el("button", {
        class: "ns-pose-btn ns-pose-prop-page" + (cur ? " ns-pose-prop-page-on" : ""),
        attrs: { type: "button", ...(cur ? { "aria-current": "page" } : {}) },
        text: String(p + 1),
      });
      b.onclick = () => { state.propPageIdx = p; savePage(); paintGrid(); };
      kids.push(b);
      prev = p;
    }
    pager.replaceChildren(...kids);
  }
  /** 道具表一页卡片：搜索与分类 chip 一次重画卡片、chip、页码条与数量行，四者同一份筛选结果 */
  function paintGrid(): void {
    const all = allChoices();
    const hit = rows();
    const pages = Math.max(1, Math.ceil(hit.length / PROP_PAGE_SIZE));
    state.propPageIdx = Math.min(state.propPageIdx, pages - 1);
    const slice = hit.slice(state.propPageIdx * PROP_PAGE_SIZE, (state.propPageIdx + 1) * PROP_PAGE_SIZE);
    chips.replaceChildren(...chipRow(propSourceRows(all), state.propSourceKey, (key) => {
      state.propSourceKey = key;
      state.propPageIdx = 0;   // 换分类就是换了一批东西：带着上一页的偏移进新列表会落在空档上
      savePage();
      paintGrid();
    }, state.panelOn));
    grid.replaceChildren(...(slice.length
      ? slice.map(card)
      : [el("p", { class: "ns-pose-prop-blank", text: t("道具表里没有匹配的道具") })]));
    paintPager(pages);
    meta.textContent = tf("{0} 件道具 · 第 {1}/{2} 页", all.length, state.propPageIdx + 1, pages);
  }
  /** 一件道具上画布：propKey 是页面认的那一条（内置 builtin:chair / 注册表 glb:arrow.glb） */
  async function addChoice(key: string): Promise<void> {
    const hit = allChoices().find((c) => c.key === key);
    if (!hit) throw new Error(t("道具表里没有这一件"));
    await ctx.action("prop/add", { propKey: hit.key });
    state.pickedProp = hit.key;
    paintGrid();
    toast(tf("已放上道具：{0}", hit.label));
  }

  /** 场上道具一行一件：落点写在行上 —— 道具自己找的空位，用户要能看见它落在哪（面板不猜坐标，页面算完报回来） */
  function paintOnStage(data: Record<string, unknown>): void {
    const items = (data.items as { id: string; label?: string; attach?: { bone?: string }; position?: number[] }[]) || [];
    if (!items.some((it) => it.id === state.pickedProp)) state.pickedProp = items[0]?.id || "";
    dom.propList.replaceChildren(...(items.length
      ? items.map((it) => {
        const where = it.attach?.bone
          ? tf("挂在 {0}", it.attach.bone)
          : (Array.isArray(it.position)
            ? `(${Number(it.position[0]).toFixed(2)}, ${Number(it.position[2]).toFixed(2)})`
            : t("未挂载"));
        const rowEl = el("div", {
          class: "ns-pose-item" + (it.id === state.pickedProp ? " ns-pose-item-on" : ""),
          attrs: { title: it.id },
        }, [el("span", { class: "ns-pose-item-label", text: `${it.label || it.id} · ${where}` })]);
        rowEl.onclick = () => { state.pickedProp = it.id; void refresh(); };
        return rowEl;
      })
      : [el("div", { class: "ns-pose-blank", text: t("场上没有道具") })]));
  }
  const refresh = (): Promise<void> => ctx.action("prop/list").then(paintOnStage)
    .catch((e: Error) => toast(tf("道具列表失败：{0}", e.message)));

  /** 开道具弹窗：先按当前清单重画一页再开壳；同一条钮再点一次就是关 —— 弹窗的关法只有 Esc / 遮罩 /
   *  标题栏 ✕，用户在这颗钮上点第二下原本只是把同一页卡片重刷一遍，收不掉这扇盖住整屏的窗 */
  function open(): void {
    if (modal.isOpen()) { modal.close(); return; }
    paintGrid();
    modal.open(t("道具"));
    chrome.paintDockModal(chip, modal);
    ctx.closeLibModal();   // 两扇弹窗不叠：开这一扇就把姿势库那扇收起
  }

  search.oninput = () => paintGrid();
  /* 回车即添加（不点任何按钮）：搜索框回车加筛出来的第一件，道具名框回车按名字解析 ——
     名字在清单里找不到就不发请求 */
  search.onkeydown = (e) => {
    if (e.key !== "Enter") return;
    e.preventDefault();
    const hit = rows()[0];
    if (!hit) { toast(t("道具表里没有匹配的道具")); return; }
    void ctx.run(() => addChoice(hit.key));
  };
  dom.propName.onkeydown = (e) => {
    if (e.key !== "Enter") return;
    e.preventDefault();
    const choices = allChoices();
    const typed = dom.propName.value.trim();
    dom.propName.value = "";   // 一次性输入：写完就清，下一发不覆盖上一发
    if (!typed) { toast(t("道具名还空着：写 椅子 / 桌子 / 剑 这类名字再回车")); return; }
    const key = resolvePropChoice(typed, choices);
    if (!key) {
      toast(tf("道具表里没有「{0}」：可输入 椅子 / 桌子 / 剑 这类名字（共 {1} 项），或点一张卡片", typed, choices.length));
      return;
    }
    void ctx.run(() => addChoice(key));
  };
  dom.btnGroundProp.onclick = () => void ctx.run(async () => {
    if (!state.pickedProp) { toast(t("先选一个道具")); return; }
    await ctx.action("prop/ground", { id: state.pickedProp });
    await refresh();
  });
  dom.btnDelProp.onclick = () => void ctx.run(async () => {
    if (!state.pickedProp) { toast(t("先选一个道具")); return; }
    await ctx.action("prop/remove", { id: state.pickedProp });
    state.pickedProp = "";
    await refresh();
  });

  const api: PropsPanel = {
    modal, chip, search,
    open, close: () => modal.close(), isOpen: () => modal.isOpen(),
    paintGrid, paintOnStage, refresh,
  };
  return api;
}

