/**
 * library.ts — 姿势库弹窗：合并库的整场卡片 + 本机姿势存档那一列（共用素材库那扇弹窗外壳）。
 *
 * 库是数据根里另一批读得到的文件（<数据根>/pose/lib），Neo-Studio 这边只读它：
 * 「存为姿势」写的还是 pose/scenes/，库里一份条目读回来就是一次 scene/apply。
 * 弹窗吃满一整屏时，上半是库的卡片网格，下半是本机存档那一列，两边共用一条装载路 ——
 * 用户在同一个窗口里挑预设的整场与自己存的场景。
 *
 * 筛选全是 chip，全在一块里：出处 / 基座 / 分组排在一行，分组 chip 多，自己续行，组间一条竖线分开。
 * 整屏弹窗里「点开下拉再挑一项」太绕，chip 让这一下点击直接落在档位名上；
 * 每一颗的条数按上一档过滤后的行数出来。
 * 库读不到（未同步 / 旧后端）也要开窗 —— 空浏览器比不开窗诚实，弹窗里那句同步指引就是给这一发看的。
 */
import { engine, type PoseLibEntry } from "../../engine";
import { t, tf } from "../../lib/i18n";
import { icon } from "../../lib/icons";
import { el, toast } from "../../ui";
import type { LibraryModal } from "../../lib/lib-modal";
import {
  BRIDGE, DEFAULT_CHAR_KEY, LIB_LIST_PAGE, LIB_ORIGIN_ORDER, LIB_ORIGIN_TITLE, LIB_PAGE,
  LIB_PREFIX, LIB_SYNC_HINT, libFilter, libGroups, libTagsOf, originClass, originLabel, previewOf,
} from "../../lib/pose-bridge";
import type { MetaRow, PoseCtx } from "./context";
import type { Chrome } from "./chrome";
import { chipRow, head, imgEl, list } from "./widgets";

export interface LibraryPanel {
  modal: LibraryModal;
  /** 工具条上那颗「姿势库」钮（亮起态跟着弹窗开合走） */
  chip: HTMLButtonElement;
  /** 本机姿势文件的导入入口（只吃 .json），由 page.ts 挂进版面 */
  fileInput: HTMLInputElement;
  open(): void;
  close(): void;
  isOpen(): boolean;
  loadIndex(): Promise<void>;
  paintGrid(): void;
  paintList(): void;
  /** 基座 chip 的档位 = 面板那两具基座 ∩ 这份清单里真出现的 charKey，再加上画布当前那具 */
  charRows(): MetaRow[];
  /** 门禁翻了要主动补一遍 chip（灰掉的 chip 自己点不动） */
  repaintChips(): void;
}

export function createLibraryPanel(ctx: PoseCtx, chrome: Chrome): LibraryPanel {
  const { state, libGate, panelGate } = ctx;

  const modal = chrome.makeModal({ storageKey: "neo_studio_pose_libmodal", scope: "pose" });
  const search = el("input", {
    class: "ns-pose-lib-search",
    attrs: { type: "search", spellcheck: "false", placeholder: t("搜索姿势（名字 / 分类 / 标签）") },
  }) as HTMLInputElement;
  // 筛选全是 chip，全在一块里：出处 / 基座 / 分组排在一行，分组 chip 多，自己续行，组间一条竖线分开
  const chipGroup = (name: string) => el("span", { class: `ns-pose-lib-chipgroup ns-pose-lib-chips-${name}` });
  const charChips = chipGroup("char");
  const originChips = chipGroup("origin");
  const groupChips = chipGroup("group");
  const filters = el("div", { class: "ns-pose-lib-filters" });
  const blank = el("p", { class: "ns-pose-lib-blank" });
  const grid = el("div", { class: "ns-pose-lib-grid" });
  const more = el("button", {
    class: "ns-pose-btn ns-pose-lib-more", attrs: { type: "button" },
  }) as HTMLButtonElement;
  libGate.push(more, search);
  const fileInput = el("input", {
    class: "ns-pose-file", attrs: { type: "file", accept: ".json" },
  }) as HTMLInputElement;

  /* ---- 本机存档那一列：只带名字搜索，一屏 LIB_LIST_PAGE 行走「加载更多」 ---- */
  const listSearch = el("input", {
    class: "ns-pose-list-search",
    attrs: { type: "search", spellcheck: "false", placeholder: t("搜索本机姿势（按名字）") },
  }) as HTMLInputElement;
  const poseList = list(" ns-pose-pose-list");
  const listMore = el("button", {
    class: "ns-pose-btn ns-pose-list-more", attrs: { type: "button" },
  }) as HTMLButtonElement;
  listMore.hidden = true;
  libGate.push(listSearch, listMore);

  const pane = el("div", { class: "ns-pose-libpane" }, [
    el("div", { class: "ns-pose-lib-preset" }, [filters, blank, grid, more]),
    el("div", { class: "ns-pose-lib-local" }, [
      head(t("本机存档")), listSearch, poseList, listMore,
    ]),
  ]);
  modal.setContent(pane);
  const chip = chrome.dockAction("left", { label: t("姿势库"), iconKey: "list", action: () => { api.open(); } });
  modal.setOnClose(() => chrome.paintDockModal(chip, modal));


  /** 库卡片的预览图地址：本机库走 /pose-lib/ 前缀（后端 pose.py 那一级伺服），封面只是一张 <img>，
   *  不碰姿势页的任何契约，也就无须为它开第二条伺服通路 */
  function thumbUrl(thumb: string): string {
    return `${LIB_PREFIX}/${thumb.replace(/^\/+/, "")}`;
  }
  /** 出处角标：合并库里一条落在哪根库由同步脚本写的 origin 说；旧版清单没有这一字段 = 本地库那份 */
  function originBadge(e: PoseLibEntry): HTMLElement {
    const key = e.origin === "lib" ? "lib" : "lab";
    return el("span", {
      class: `ns-pose-lib-origin-badge ns-pose-lib-origin-${originClass(key)}`,
      attrs: { title: LIB_ORIGIN_TITLE[key] },
      text: originLabel(key),
    });
  }

  /** 一条库卡片 = 一整场（多人 + 道具 + 自带视角）。卡片整张可点：套场是卡片上唯一那颗钮，
   *  预览图不再套一层「放大看」的钮 —— 库要点着走 */
  function card(e: PoseLibEntry): HTMLButtonElement {
    const label = e.label || e.id;
    const thumb = previewOf(e);
    // 预览图是姿势仓库对着来源参考图渲染的那一张：参考图版式可以把同一个人画两遍（「手臂绘图参考」
    // 就是一张纸两个视角），图上的个数比场景文件里的人数多 —— 角上标住这张是参考图，人数只在副标题说
    const pic = thumb
      ? el("div", { class: "ns-pose-lib-thumbbox" }, [
        imgEl(thumbUrl(thumb), label, "ns-pose-lib-thumb"),
        el("span", { class: "ns-pose-lib-ref", text: t("参考图") }),
        originBadge(e),
      ])
      : el("div", { class: "ns-pose-lib-noimgbox" }, [
        el("div", { class: "ns-pose-lib-noimg", text: t("无预览") }), originBadge(e),
      ]);
    const node = el("button", {
      class: "ns-pose-lib-card",
      attrs: { type: "button", title: label, "data-lib-id": String(e.id) },
    }, [
      pic,
      el("p", { class: "ns-pose-lib-label", text: label }),
      el("p", { class: "ns-pose-lib-tags", text: libTagsOf(e) }),
    ]) as HTMLButtonElement;
    node.onclick = () => void ctx.run(async () => {
      const file = await engine.poseLibFile(e.path || "");
      // 整场套用是页面自己的一条命令，走 pose:call；库文件自带视角，套完镜头对着整场
      const r = await ctx.action("scene/apply", { file });
      const rigs = Number(r.rigsApplied) || 0;
      const props = Number(r.propsApplied) || 0;
      toast(tf("已套用整场：{0}（{1} 副骨架 · {2} 个物体）", label, rigs, props));
      modal.close();
    });
    panelGate.push(node);
    return node;
  }

  /** 基座 chip 的档位 = 面板那两具基座（meta/list 那份 label）∩ 这份清单里真出现的 charKey，
   *  再加上画布当前那具 —— 库默认就是「套得上当前素体」的那一批，这一档没有条目也要停在那儿，
   *  比把筛选清成「全部基座」诚实（挂在女基座上的姿态筛到男素体上，上半身全歪） */
  function charRows(): MetaRow[] {
    const labels = new Map(state.metaModels.map((m) => [m.key, m.label]));
    const keys = [...new Set((state.libIndex?.entries || []).map((e) => String(e.charKey || "")))]
      .filter((k) => labels.has(k));
    const current = labels.has(String(state.canvas.model || "")) ? String(state.canvas.model) : DEFAULT_CHAR_KEY;
    if (labels.has(current) && !keys.includes(current)) keys.unshift(current);
    return [{ key: "", label: t("全部基座") }, ...keys.map((k) => ({ key: k, label: labels.get(k) || k }))];
  }

  /** 门禁翻了要主动补一遍 chip（chip 每筛一遍重造一颗，灰掉的 chip 自己点不动） */
  function repaintChips(): void {
    [charChips, originChips, groupChips].forEach((box) => {
      box.querySelectorAll("button").forEach((b) => { (b as HTMLButtonElement).disabled = !state.libOn; });
    });
  }

  /** 库的卡片网格：一屏 LIB_PAGE 条，「加载更多」续屏（库里 700+ 条全塞进 DOM，首屏与滚动都撑不住） */
  function paintGrid(): void {
    const all = state.libIndex?.entries || [];
    const hit = libFilter(all, {
      q: search.value, group: state.libGroupKey, charKey: state.libCharKey, origin: state.libOriginKey,
    });
    state.libShown = Math.max(LIB_PAGE, Math.min(state.libShown, Math.max(LIB_PAGE, hit.length)));
    grid.replaceChildren(...hit.slice(0, state.libShown).map(card));
    more.hidden = !(hit.length > state.libShown);
    more.textContent = tf("加载更多（还有 {0} 条）", hit.length - state.libShown);
    more.onclick = () => { state.libShown += LIB_PAGE; paintGrid(); };
    blank.hidden = hit.length > 0;
    blank.textContent = state.libIndex
      ? (search.value.trim() || state.libGroupKey || state.libCharKey || state.libOriginKey
        ? t("没有符合的姿势")
        : t("库里还没有姿势：运行 tools\\sync_pose_lib.ps1 同步预设与本机 pose-lab。"))
      : LIB_SYNC_HINT;
    // 每一颗 chip 的条数按上一档过滤后的行数出来：分组那一档吃「出处 + 基座 + 搜索」的结果；
    // 清单 groups 自带那份 count 是预设集自己算的，本机 pose-lab 新写的姿态不在里面，一筛出处就对不上屏上的卡
    const pool = libFilter(all, { q: search.value, group: "", charKey: state.libCharKey, origin: state.libOriginKey });
    charChips.replaceChildren(...chipRow(
      charRows(), state.libCharKey,
      (k) => { state.libCharKey = k; state.libShown = LIB_PAGE; paintGrid(); }, state.libOn));
    originChips.replaceChildren(...chipRow(
      LIB_ORIGIN_ORDER, state.libOriginKey,
      (k) => { state.libOriginKey = k; state.libShown = LIB_PAGE; paintGrid(); }, state.libOn));
    groupChips.replaceChildren(...chipRow(
      libGroups(pool, state.libIndex?.groups).map((sec) => ({ key: sec.key, label: `${sec.label}（${sec.count}）` })),
      state.libGroupKey, (k) => { state.libGroupKey = k; state.libShown = LIB_PAGE; paintGrid(); }, state.libOn));
    filters.replaceChildren(charChips, originChips, groupChips);
    repaintChips();
  }

  /** 本机存档那一列：只带名字搜索，一屏 LIB_LIST_PAGE 行走「加载更多」 */
  function paintList(): void {
    const q = listSearch.value.trim().toLowerCase();
    const names = q ? state.sceneNames.filter((n) => n.toLowerCase().includes(q)) : state.sceneNames.slice();
    const shown = names.slice(0, state.libListShown);
    poseList.replaceChildren(...shown.map((name) => {
      const apply = el("button", { class: "ns-pose-btn", attrs: { type: "button" } }, [icon("check", 14)]);
      apply.title = t("套用这个姿势");
      apply.onclick = () => void ctx.run(async () => {
        const res = await ctx.request(BRIDGE.openScene, { name });
        const scene = (res as Record<string, unknown>)?.scene as Record<string, unknown> | undefined;
        if (!scene) throw new Error(t("本机姿势文件读不到"));
        await ctx.action("scene/apply", { scene });
        toast(tf("已套用姿势「{0}」", name));
      });
      const del = el("button", { class: "ns-pose-btn", attrs: { type: "button" } }, [icon("trash", 14)]);
      del.title = t("删除本机姿势文件");
      del.onclick = () => void ctx.run(async () => {
        // 删除只发一条删除请求：把 `_delete` 混进场景对象再存一次，后端不认这个键，盘上那份原样留着
        await engine.poseSceneDelete(name);
        state.sceneNames = state.sceneNames.filter((n) => n !== name);
        paintList();
        toast(tf("已删除「{0}」", name));
      });
      return el("div", { class: "ns-pose-item" }, [
        el("span", { class: "ns-pose-item-name", text: name }),
        el("span", { class: "ns-pose-item-acts" }, [apply, del]),
      ]);
    }));
    listMore.hidden = !(names.length > state.libListShown);
    listMore.textContent = tf("加载更多（还有 {0} 条）", names.length - state.libListShown);
    listMore.onclick = () => { state.libListShown += LIB_LIST_PAGE; paintList(); };
  }

  /** 开姿势库弹窗：先铺本机存档再开壳；同一条钮再点一次就是关 —— 弹窗的关法只有 Esc / 遮罩 /
   *  标题栏 ✕，用户在这颗钮上点第二下原本只是把同一批卡重刷一遍，收不掉这扇盖住整屏的窗 */
  function open(): void {
    if (modal.isOpen()) { modal.close(); return; }
    ctx.closePropModal();
    modal.open(t("姿势库"));
    chrome.paintDockModal(chip, modal);
    paintList();
    void loadIndex();
  }
  /** 库索引一次读全：未同步 / 旧后端没这条路由时落 null，弹窗出同步指引，不出一个空浏览器 */
  async function loadIndex(): Promise<void> {
    try {
      state.libIndex = await engine.poseLibIndex();
    } catch {
      state.libIndex = null;
    }
    state.libShown = LIB_PAGE;
    paintGrid();
  }

  search.oninput = () => { state.libShown = LIB_PAGE; paintGrid(); };
  listSearch.oninput = () => { state.libListShown = LIB_LIST_PAGE; paintList(); };

  const api: LibraryPanel = {
    modal, chip, fileInput,
    open, close: () => modal.close(), isOpen: () => modal.isOpen(),
    loadIndex, paintGrid, paintList, charRows, repaintChips,
  };
  return api;
}

