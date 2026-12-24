/**
 * page.ts — 画布页装配（源 studio/web/studio/pages/canvas/page.js 移植到新 app 的引擎口）。
 *
 * 页面持有 state 与那一叠 DOM：节点层是 DOM、连线层是一张 svg，两层都住在世界层里，
 * 平移与缩放只改世界层那一条 transform。数据读写走 studio.canvas*（app/neostudio/canvas.py），
 * 生成链走 gen.ts（出图与出片两条，LLM 三条要等 M11）。
 *
 * 生命周期四条写在最前面：
 *  1) 改动 → 防抖 900ms 落盘（后端 _canvas_lock 同一把锁，两次保存撞上来也不会写坏索引）；
 *  2) 离开页面（neo:page-leave）→ 先 flush 落盘，再停掉在跑的结果流；
 *  3) 切画布 → 清撤销栈、停结果流：上一张的改动与在跑的链不能落到这一张上；
 *  4) 离线锁 → engine.health() 抛 service_unreachable 才锁：平移照常，改动与运行全停，给重试钮。
 */
import { el, menu, modal, textInput, toast } from "../../ui";
import { icon } from "../../lib/icons";
import { t, tf } from "../../lib/i18n";
import { EngineError, engine, studio } from "../../engine";
import { errText, onPageLeave, pickFromLibrary } from "../../composer";
import { openPresetPicker } from "../../lib/preset-picker";
import {
  ADD_GROUPS, menuRows, BACKGROUND_MODES, DUPLICATE_OFFSET, MAX_NODES, TITLE_MAX, assetBaseName,
  createCanvasNode, createHistory, duplicateNodes, emptyCanvasState, extNodeFor, faceFor, fitImageSize, heroOf,
  isDisabled, limitIssue, metaStr, nodePath, nodeShots, readCanvas, resolveAssetId, resolveDiskPath,
  serializeCanvas, snapshotCanvas,
} from "../../lib/canvas-store";
import {
  addConnection, fitViewport, gridGeometry, moveNodes, placeGrid, removeNodes,
} from "../../lib/canvas-geometry";
import type { Vec, Viewport } from "../../lib/canvas-geometry";
import type { AddRow, CanvasAssetRoot, CanvasNode, CanvasNodeMeta, CanvasState } from "../../lib/canvas-store";
import { mediaKindOf } from "../../lib/media-kind";
import { handoffPositions, takeCanvasHandoff } from "../../lib/canvas-handoff";
import { handoffTake } from "../../lib/handoff-bus";
import type { HandoffItem } from "../../lib/canvas-handoff";
import { requestToSeed } from "../../lib/gen-memory";
import { shotPrompt, type StoryboardShot } from "../../lib/storyboard";
import { planMaterialRestore, type MaterialKey } from "../../lib/reuse-materials";
import { showRequestJson } from "../../lib/result-actions";
import { ensureActivePath, renderActiveConnection, renderConnections } from "./connections";
import { applyNodeGeometry, paintGenStatus, paintSelection, renderNodes } from "./nodes";
import type { NodeHooks } from "./nodes";
import { attachCanvasInteractions } from "./interactions";
import type { DropPayload, InteractionHost } from "./interactions";
import { createGenCtl } from "./gen";
import { shortcuts } from "../../lib/shortcuts";
import type { CanvasCtx } from "./context";

const LAST_KEY = "neo_studio_canvas_last";
const SAVE_DEBOUNCE_MS = 900;

function errNote(exc: unknown): string {
  return exc instanceof EngineError ? `${exc.code} · ${exc.message}` : String(exc);
}

/* ---------- 拖进来的输入（源 page.js 顶部 DROP_* 那一族 + dropKindOf / readDroppedText） ---------- */

/** 拖进来的素材是哪一类：正文与媒体分开认，认不出就是「画布不收」 */
type DropKind = "image" | "video" | "audio" | "text";

/** 一次拖放攒下来的那一份素材：path 是落进 input/ 之后的媒体坐标，content 是正文文件读出来的字 */
interface DropItem { kind: DropKind; name: string; path?: string; content?: string }

/** 落哪一类节点（源 DROP_NODE） */
export const DROP_NODE: Record<DropKind, string> = {
  image: "image", video: "video_in", audio: "audio_in", text: "text",
};

/** 节点吃哪一类素材（源 DROP_ACCEPT）：gen / edit 不在表里 —— 拖到生成节点上就是另建一张输入，
 *  把一段片换进图片节点，卡上是一张读不出来的占位图，出片也吃不到它 */
export const DROP_ACCEPT: Record<string, DropKind> = {
  image: "image", video_in: "video", audio_in: "audio", video: "video", text: "text",
};

/** 正文类扩展名：提示词节点吃的是 metadata.content，这一发不发上传 */
export const DROP_TEXT_EXT = /\.(txt|md|markdown|csv)(?=&|#|$)/i;

/** 正文要进 textarea 又跟着整张画布的 JSON 落盘，长过这一截就是自杀式保存 */
export const DROP_TEXT_MAX_CHARS = 20000;

/** 说给用户听的那一类名字（源 ACCEPT_LABEL，取现成的节点标题，不再各写一份） */
const ACCEPT_LABEL: Record<DropKind, string> = {
  image: t("图片"), video: t("视频"), audio: t("音频"), text: t("正文"),
};

/** 拖进来的文件是哪一类素材（源 dropKindOf）：heic / .zip 这类浏览器与后端都吃不动的收在外面，
 *  落一张永远读不出来的节点不如把话说清楚 */
export function dropKindOf(name: string): DropKind | null {
  if (DROP_TEXT_EXT.test(name)) return "text";
  return mediaKindOf(name, true);
}

/** 本地正文文件读进内存（源 readDroppedText）：FileReader 是这一发的唯一读法（浏览器、桌面窗口与 jsdom 都只有它稳） */
function readDroppedText(file: File): Promise<string> {
  return new Promise((resolve) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => resolve("");
    reader.readAsText(file);
  });
}

export async function renderCanvas(host: HTMLElement): Promise<void> {
  /* ---------- 骨架：工具条 + 舞台（背景层 / 世界层 / 空画布提示）+ 状态行 ---------- */
  // 条上每一枚图标钮：只有图标，名字写在悬停提示与 aria-label 里（参考端 page.js 的 mk 同形态）。
  // 「加节点」菜单里的行共用这一条，所以它住在页面这一层而不是条里。
  const mkTool = (label: string, name: string, fn: () => void): HTMLElement => {
    const btn = el("button", {
      class: "ns-canvas-tool",
      attrs: { type: "button", title: label, "aria-label": label },
    });
    btn.appendChild(icon(name, 14));
    btn.addEventListener("click", fn);
    return btn;
  };
  // 画布切换自绘面板：条上只有当前画布名与箭头，点开是一列画布，改名与删除在每一行右端 ——
  // 原生 select 与通用菜单的弹层里铺不出「行名 + 行右端两枚钮」这一形（参考端 buildBar /
  // renderProjectPanel 同形态：.ns-canvas-project-btn / -panel / -row / -row-name / -row-act / -new）。
  const projectName = el("span", { class: "ns-canvas-project-name", text: t("未命名画布") });
  const projectCaret = el("span", { class: "ns-canvas-project-caret" }, [icon("chevron", 13)]);
  const projectPanel = el("div", { class: "ns-canvas-project-panel" });
  const projectBtn = el("button", {
    class: "ns-canvas-project-btn",
    attrs: { type: "button", "aria-label": t("画布"), "aria-expanded": "false" },
  }, [projectName, projectCaret]);
  let canvasList: { id: string; title: string }[] = [];
  let canvasValue = "";
  const zoomLabel = el("span", { class: "ns-canvas-zoom", text: "100%" });
  const saveState = el("span", { class: "ns-canvas-save", text: t("已保存") });
  const status = el("div", { class: "ns-canvas-status" });
  const lockBar = el("div", { class: "ns-canvas-lock ns-hidden" });

  const grid = el("div", { class: "ns-canvas-grid" });
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg") as SVGSVGElement;
  svg.setAttribute("class", "ns-canvas-links");
  const nodeLayer = el("div", { class: "ns-canvas-nodes" });
  const world = el("div", { class: "ns-canvas-world" }, [svg, nodeLayer]);
  const hint = el("div", { class: "ns-canvas-hint", text: t("把图拖进来，或加一个提示词节点") });
  const stage = el("div", { class: "ns-canvas-stage" }, [grid, world, hint]);

  const bgBtn = mkTool(t("背景"), "eye", () => openBackgroundMenu(bgBtn));
  const addBtn = mkTool(t("加节点"), "plus", () => (
    // 条上这枚不给 screen：落点照钮自己的视口矩形算（钉在它下方）；双击空白那一发才带指针坐标
    addMenu.classList.contains("ns-canvas-add-menu-open")
      ? closeAddMenu()
      : openAddMenu({ world: centerWorld(), anchor: addBtn })
  ));
  // 「加节点」菜单：三大类各一小行标题（不可按），标题下是那一档里的行 —— 顺序、图标、名字与落档
  // 都在 canvas-store 的 ADD_GROUPS / ADD_MENU 里（参考端 addMenu 同形态，钉在视口固定层）
  const addMenu = el("div", { class: "ns-canvas-add-menu" });
  for (const group of ADD_GROUPS) {
    addMenu.appendChild(el("div", {
      class: "ns-canvas-add-group", attrs: { "aria-hidden": "true" }, text: group.label,
    }));
    for (const row of menuRows().filter((r) => r.group === group.key)) {
      addMenu.appendChild(addMenuItem(row));
    }
  }

  const barGroup = (...kids: HTMLElement[]) => el("span", { class: "ns-canvas-bar-group" }, kids);
  const barSep = () => el("span", { class: "ns-canvas-bar-sep" });
  /* 一键链编排（D8 限制住调用方）：选中一台视频生成节点当链头，串行提交 N 段 ——
     每段 continue_from = 上一段记录 id、chain_id 全链共用、out_prefix 带段号后缀防互覆；
     每段落一台新生成节点，链在画布上 visibly 生长。 */
  let chaining = false;
  const chainCount = el("input", {
    class: "ns-chain-count",
    attrs: {
      type: "number", min: "1", max: "8", step: "1", value: "3",
      title: t("链段数（1-8；<10s 段 ≤4 段）"),
    },
  }) as HTMLInputElement;
  const chainGo = el("button", {
    class: "ns-chain-go",
    attrs: { type: "button", title: t("一键链：串行提交 N 段，每段续接上一段记录") },
    text: t("一键链"),
    on: { click: () => void runChain(Number(chainCount.value) || 1) },
  });
  const bar = el("div", { class: "ns-canvas-bar" }, [
    // 三组：画布本身 / 加节点与撤销重做 / 视图。整条不换行，窗口不够宽就在条内横向滚（参考端同口径）
    barGroup(projectBtn, projectPanel),
    barSep(),
    barGroup(addBtn, addMenu, barSep(),
      mkTool(`${t("撤销")}（Ctrl+Z）`, "undo", () => undo()),
      mkTool(`${t("重做")}（Ctrl+Shift+Z）`, "redo", () => redo())),
    barSep(),
    barGroup(el("span", { class: "ns-chain-label", text: t("链段数") }), chainCount, chainGo),
    el("span", { class: "ns-canvas-bar-gap" }),
    // 缩放只留「适应内容」这一发：缩放本身走滚轮（interactions.ts 的锚点缩放，指针那一格不漂），
    // 条上不再铺 1:1 / 缩小 / 放大 / 比例那一排（2026-11-27 用户实测「缩放仅保留一自适应就行」）。
    // 百分比读数留着 —— 滚轮缩放没有别的反馈，这一格是唯一的「现在缩到多少」。
    barGroup(zoomLabel, barSep(), mkTool(t("适应内容"), "target", () => fitView()), bgBtn, saveState),
  ]);

  host.appendChild(el("div", { class: "ns-canvas-page" }, [bar, lockBar, stage, status]));

  /* ---------- 页面持有的 state 与上下文：节点层 / 连线层 / 手势层 / 运行链都从这一份读写 ---------- */
  let state: CanvasState = emptyCanvasState();
  let selectedConnection = "";
  let pageActive = true;
  let dirty = false;
  let saveTimer: number | null = null;
  let saving = false;
  let typingNode: string | null = null;
  let clipboard: {
    nodes: CanvasNode[];
    connections: { id: string; fromNodeId: string; toNodeId: string }[];
    ids: string[];
  } | null = null;
  let unbindGestures: (() => void) | null = null;
  /** 素材根表（studio.mediaRoots() 的 `{id, path}`）：节点里存的绝对路径要靠它换回媒体 id。
   *  读不到就是空表 —— 坐标照旧能用（形状闸认得根名），只有绝对路径换不出 id，卡面落占位 */
  let roots: CanvasAssetRoot[] = [];
  const resolveAsset = (raw: string): string => resolveAssetId(raw, roots);
  const resolveDisk = (raw: string): string => resolveDiskPath(raw, roots);

  const history = createHistory();
  const selection = new Set<string>();
  const nodeEls = new Map<string, HTMLElement>();
  const ctx = {} as CanvasCtx;
  const gen = createGenCtl(ctx);
  /* 命令面板（B2）：本页一发 —— 停止全部生成（与页内停止钮同一入口；重渲染同 id 替换）。 */
  shortcuts.register([
    { id: "canvas.stop-all", page: "canvas", title: t("停止全部生成"), run: () => gen.stopAll() },
  ]);

  function centerWorld(): Vec {
    const rect = stage.getBoundingClientRect();
    return {
      x: (rect.width / 2 - state.viewport.x) / state.viewport.k,
      y: (rect.height / 2 - state.viewport.y) / state.viewport.k,
    };
  }

  function setViewport(v: Viewport): void {
    state.viewport = v;
    applyViewport();
    // 平移与缩放也是改动：不标脏的话视口-only 的改动不落盘，重开回上一份存点的视口
    // （用户实测「没保存拖动位置和缩放状态」）。滚轮 / 拖曳的高频调用靠 900ms 防抖收成一次落盘。
    markDirty();
  }

  function applyViewport(): void {
    const v = state.viewport;
    world.style.transform = `translate(${v.x}px, ${v.y}px) scale(${v.k})`;
    // 节点上的浮出栏与徽标住在世界层里，按 1/zoom 反缩放才不在缩小时缩成按不中的小点
    // （参考端 applyViewport 同一句：--ns-canvas-inv 由这里落，样式里 scale(var(--ns-canvas-inv, 1))）
    world.style.setProperty("--ns-canvas-inv", String(1 / v.k));
    zoomLabel.textContent = `${Math.round(v.k * 100)}%`;
    const g = gridGeometry(v);
    grid.style.backgroundSize = g.backgroundSize;
    grid.style.backgroundPosition = g.backgroundPosition;
    // 背景三挡走类名（参考端同一族）：点阵 / 网格线 / 空白，格距密一档各加一条 -fine
    grid.className = "ns-canvas-grid"
      + (state.backgroundMode === "lines"
        ? (g.fine ? " ns-canvas-grid-lines-fine" : " ns-canvas-grid-lines")
        : state.backgroundMode === "blank" ? " ns-canvas-grid-blank"
          : (g.fine ? " ns-canvas-grid-fine" : ""));
  }

  function renderNodesLayer(): void {
    // 节点没了（删节点、切画布）先把那台节点的参数胶囊与挂在 body 上的面板一起收掉
    gen.pruneNodes();
    renderNodes(nodeLayer, state.nodes, hooks, selection);
    nodeEls.clear();
    for (const nodeEl of Array.from(nodeLayer.children) as HTMLElement[]) {
      if (nodeEl.dataset.nodeId) nodeEls.set(nodeEl.dataset.nodeId, nodeEl);
    }
    hint.style.display = state.nodes.length ? "none" : "";
  }

  /** 进度每来一格走这一条：只改那一台节点卡上的状态行，不整层重画（胶囊的焦点会被扫掉） */
  function updateGenStatus(nodeId: string): boolean {
    const node = state.nodes.find((n) => n.id === nodeId);
    if (!node) return false;
    return paintGenStatus(nodeEls.get(nodeId), node, hooks);
  }

  function renderConnectionsLayer(): void { renderConnections(ctx, selectedConnection); }

  function renderAll(): void {
    renderNodesLayer();
    renderConnectionsLayer();
    applyViewport();
  }

  function setStatus(text: string): void { status.textContent = text; }

  function selectNodes(ids: string[], additive = false): void {
    const wasLine = Boolean(selectedConnection);
    if (!additive) selection.clear();
    for (const id of ids) selection.add(id);
    selectedConnection = "";
    paintSelection(nodeLayer, selection);
    renderConnectionsLayer();
    if (wasLine) setStatus("");   // 选中位换回节点：连线那句提示不能留在状态行上
  }

  /** 节点与连线换完之后的收尾：重画 + 上限上屏 + 标脏 */
  function commit(): void {
    const issue = limitIssue(state.nodes, state.connections);
    if (issue) { setStatus(issue); toast(issue); }
    renderAll();
    markDirty();
  }

  /* ---------- 落盘：改动防抖 900ms，离页 flush ---------- */
  function markDirty(): void {
    dirty = true;
    saveState.textContent = t("未保存");
    saveState.dataset.tone = "warn";
    if (saveTimer !== null) window.clearTimeout(saveTimer);
    saveTimer = window.setTimeout(() => void flushSave(), SAVE_DEBOUNCE_MS);
  }

  async function flushSave(): Promise<void> {
    if (saveTimer !== null) { window.clearTimeout(saveTimer); saveTimer = null; }
    if (!dirty || saving) return;
    const issue = limitIssue(state.nodes, state.connections);
    if (issue) { saveState.textContent = t("越限未保存"); saveState.dataset.tone = "bad"; return; }
    saving = true;
    try {
      const res = await studio.canvasSave(serializeCanvas(state));
      // 新建那一发后端才给 id：接住它，后续改动才落在同一张文件上
      if (!state.id && res.id) {
        state.id = res.id;
        localStorage.setItem(LAST_KEY, res.id);
        await loadCanvasList(res.id);
      }
      dirty = false;
      saveState.textContent = t("已保存");
      saveState.dataset.tone = "ok";
    } catch (exc) {
      saveState.textContent = t("保存失败");
      saveState.dataset.tone = "bad";
      toast(errNote(exc));
    } finally {
      saving = false;
    }
  }


  /** 故事板行 / 节点级的一格文本面板：与改名面板同口径（Enter / 确定交回，Esc / 遮罩 = 空串取消） */
  function promptText(title: string, seed: string, attrs: Record<string, string> = {}): Promise<string> {
    return new Promise((resolve) => {
      const box = textInput(seed, attrs);
      let done = false;
      const finish = (value: string): void => { if (!done) { done = true; resolve(value); } };
      const win = modal({
        title,
        body: el("div", { class: "ns-canvas-form" }, [
          box,
          el("button", {
            class: "btn btn-primary", text: t("确定"), attrs: { type: "button" },
            on: { click: () => { finish(box.value.trim()); win.close(); } },
          }),
        ]),
      });
      // Esc / 遮罩 / ✕ 走 modal 内部的 close：盯遮罩收起当取消（内部监听不经过返回对象，只能从 DOM 认）
      const obs = new MutationObserver(() => {
        if (win.root.classList.contains("ns-hidden")) { obs.disconnect(); finish(""); }
      });
      obs.observe(win.root, { attributes: true, attributeFilter: ["class"] });
      document.body.appendChild(win.root);
      win.open();
      box.focus();
      box.addEventListener("keydown", (e) => {
        if (e.key === "Enter") { finish(box.value.trim()); win.close(); }
      });
    });
  }

  /* ---------- 故事板 ↔ 配方桥（P2）：坞上那两枚 ---------- */

  /** 存为配方：整份镜头表交后端逐段落段（prompt = 景别 · 运镜。plot），行首帧 / 行参考复制进配方 assets/ */
  async function saveRecipeFromNode(node: CanvasNode): Promise<void> {
    const shots = nodeShots(node);
    if (!shots.length) { ctx.toast(t("空故事板：先拆镜头")); return; }
    const name = (await promptText(t("配方名"), node.title || "storyboard")).trim();
    if (!name) return;
    try {
      const res = await studio.recipesFromStoryboard({ name, title: name, shots });
      ctx.setStatus(tf("已存为配方：{0}（{1} 段）", res.name, res.segments));
    } catch (exc) { ctx.toast(errNote(exc)); }
  }

  /** 载入配方：director_spec 的段表倒回镜头行（prompt 回 plot，ref_input 回 frame，mode 带回） */
  async function loadRecipeIntoNode(node: CanvasNode): Promise<void> {
    const name = (await promptText(t("配方名"), "")).trim();
    if (!name) return;
    try {
      const { spec } = await studio.recipesSpec(name);
      const shots: StoryboardShot[] = (spec.segments ?? []).map((seg) => ({
        plot: String(seg.prompt ?? ""),
        size: "",
        camera: "",
        duration_sec: Number(seg.duration_sec ?? 5) || 5,
        ...(seg.mode ? { mode: String(seg.mode) } : {}),
        ...(seg.ref_input ? { frame: `input/${String(seg.ref_input)}` } : {}),
      }));
      history.push(snapshotCanvas(state));
      node.metadata.shots = shots;
      markDirty();
      renderNodesLayer();
      ctx.setStatus(tf("已载入配方 · {0} 镜", shots.length));
    } catch (exc) { ctx.toast(errNote(exc)); }
  }

  /** 行菜单 [创建生图节点]：提示词文本节点 + 生成节点（图档，家族跟板节点）接在一起 */
  function createShotGenNode(board: CanvasNode, shot: StoryboardShot): void {
    const prompt = shotPrompt(shot).trim();
    const genBox = { width: 330, height: 262 };
    const spot = placeGrid(state.nodes, genBox, { x: board.position.x + board.width + 60, y: board.position.y });
    const textSpot = placeGrid(state.nodes, { width: 340, height: 240 }, { x: spot.x - 400, y: spot.y });
    history.push(snapshotCanvas(state));
    const textNode = createCanvasNode("text", textSpot, { content: prompt });
    state.nodes.push(textNode);
    const family = metaStr(board, "family");
    const meta: CanvasNodeMeta = { kind: "image", ...(family ? { family } : {}) };
    const genNode = createCanvasNode("gen", spot, meta);
    state.nodes.push(genNode);
    state.connections.push({ id: `conn-${textNode.id}-${genNode.id}`, fromNodeId: textNode.id, toNodeId: genNode.id });
    commit();
    selectNodes([genNode.id]);
    ctx.setStatus(t("创建生图节点"));
  }

  /* ---------- 节点卡面上的动作（nodes.ts 交回来的回调） ---------- */
  const hooks: NodeHooks = {
    ...gen,
    resolveAsset,
    // 扩展节点那一发运行：附加栏的运行钮按下去走这一条 —— 运行腿是扩展给的函数（异步照接）。
    // 失败把原因原样上屏；运行态由扩展自己管（v1 不进 GenRunState 那本账）。
    runCustom: (node) => {
      const run = extNodeFor(node.type)?.run;
      if (typeof run !== "function") return;
      try {
        const out = run(node, hooks) as unknown;
        if (out && typeof (out as Promise<unknown>).catch === "function") {
          (out as Promise<unknown>).catch((exc: unknown) => { ctx.toast(errNote(exc)); });
        }
      } catch (exc) {
        ctx.toast(errNote(exc));
      }
    },
    onText: (node, value) => {
      // 正文逐字进 metadata：撤销栈只在第一次改动时压一份，打字过程中不堆栈
      if (node.metadata.content === value) return;
      if (!typingNode) { history.push(snapshotCanvas(state)); typingNode = node.id; }
      node.metadata.content = value;
      markDirty();
    },
    onShotText: (node, index, value) => {
      // 故事板镜头行正文：与 onText 同一打字堆栈口径（第一次改动压一份，打字过程不堆栈）
      const shots = node.metadata.shots;
      const shot = Array.isArray(shots) ? shots[index] : undefined;
      if (!shot || shot.plot === value) return;
      if (!typingNode) { history.push(snapshotCanvas(state)); typingNode = node.id; }
      shot.plot = value;
      markDirty();
    },
    onShotAction: (node, index, action) => {
      // 节点级（index = -1）：坞上存为 / 载入配方两枚走桥
      if (action === "save-recipe" || action === "load-recipe") {
        void (action === "save-recipe" ? saveRecipeFromNode(node) : loadRecipeIntoNode(node));
        return;
      }
      const shots = nodeShots(node);
      const shot = shots[index];
      if (!shot) return;
      if (action === "insert-above" || action === "insert-below") {
        history.push(snapshotCanvas(state));
        shots.splice(action === "insert-above" ? index : index + 1, 0, { plot: "", size: "", camera: "", duration_sec: 5 });
        markDirty();
        renderNodesLayer();
        return;
      }
      if (action === "move-up" || action === "move-down") {
        const other = action === "move-up" ? index - 1 : index + 1;
        if (other < 0 || other >= shots.length) return;
        history.push(snapshotCanvas(state));
        const tmp = shots[index]; shots[index] = shots[other]; shots[other] = tmp;
        markDirty();
        renderNodesLayer();
        return;
      }
      if (action === "delete") {
        history.push(snapshotCanvas(state));
        shots.splice(index, 1);
        markDirty();
        renderNodesLayer();
        return;
      }
      if (action === "duration") {
        void promptText(t("时长（秒，1-3600）"), String(shot.duration_sec), { type: "number", min: "1", max: "3600" }).then((raw) => {
          const num = Number(raw);
          if (!raw || !Number.isFinite(num)) return;
          history.push(snapshotCanvas(state));
          shot.duration_sec = Math.trunc(Math.min(Math.max(num, 1), 3600));
          markDirty();
          renderNodesLayer();
        });
        return;
      }
      if (action === "mode") {
        void promptText(t("模式钉（t2v / i2v / fl2v / r2v，空 = 由素材派生）"), shot.mode ?? "").then((raw) => {
          if (raw === (shot.mode ?? "")) return;
          history.push(snapshotCanvas(state));
          shot.mode = raw === "" || ["t2v", "i2v", "fl2v", "r2v"].includes(raw) ? raw : "";
          markDirty();
          renderNodesLayer();
        });
        return;
      }
      if (action === "cont") {
        history.push(snapshotCanvas(state));
        shot.cont = !shot.cont;
        markDirty();
        renderNodesLayer();
        return;
      }
      if (action === "gen-node") createShotGenNode(node, shot);
    },
    onPick: (node) => {
      const accept = node.type === "video_in" ? "video" : node.type === "audio_in" ? "audio" : "image";
      pickMaterial(accept, (path) => {
        history.push(snapshotCanvas(state));
        node.metadata.path = path;
        if (node.type === "image") { node.metadata.images = [path]; node.metadata.hero = ""; }
        markDirty();
        renderNodesLayer();
      });
    },
    onPickPrompt: (node, anchor) => {
      openPresetPicker({
        kind: "image",
        anchor,
        onPick: (text) => {
          history.push(snapshotCanvas(state));
          node.metadata.content = text;
          markDirty();
          renderNodesLayer();
        },
      });
    },
    onHero: (node) => {
      history.push(snapshotCanvas(state));
      const images = Array.isArray(node.metadata.images) ? node.metadata.images : [];
      node.metadata.hero = node.metadata.hero ? "" : (images[0] || node.metadata.path || "");
      markDirty();
      renderNodesLayer();
    },
    onDelete: (node) => removeIds([node.id]),
    onCopy: (node) => { selectNodes([node.id]); duplicateSelected(); },
    onToggleDisabled: (node) => {
      history.push(snapshotCanvas(state));
      node.metadata.disabled = !isDisabled(node);
      markDirty();
      renderNodesLayer();
    },
    // 出处两枚：查看弹同一份 JSON（与出图 / 出片页结果卡一件）；复用 = 落一台预填的生成节点
    onViewRequest: (node) => {
      const id = provenanceIdOf(node);
      if (id) void showRequestJson(id);
    },
    onReuseRequest: (node) => {
      const id = provenanceIdOf(node);
      if (!id) return;
      writeGate(() => void reuseRequestOnCanvas(node, id));
    },
    onContinue: (node) => {
      void continueFromNode(node);
    },
    onMediaSize: (node, w, h) => {
      // 素材按原图比例落那一格（fitImageSize 永不超出这一类的默认框）：读不出比例就保持默认那一档
      const spec = faceFor(node.type);
      const box = fitImageSize(w, h, { width: spec.w, height: spec.h });
      if (!box || (node.width === box.width && node.height === box.height)) return;
      node.width = box.width;
      node.height = box.height;
      applyNodeGeometry(nodeLayer, node);
      renderConnectionsLayer();
      markDirty();
    },
  };

  /* ---------- 节点与连线的增删（手势层与工具条共用） ---------- */
  /** 画布视频节点「续接此段」：把这一段的 continuation 记录 id 解析出来，落一台接着它的
   *  视频生成节点（就地生成，不跳页）。解析链：节点媒体坐标 → /studio/tasks 历史行（产物名
   *  对上）→ engine.job 全快照的 continuation_record.id；解析不到明说（引擎重启 / 老作业 /
   *  非续接家族），不装带上了。家族 / 尺寸 / 帧率取自历史行的 request —— 就是产出这一段的
   *  那副画布（continuation 校验要求同画布同帧率）。不自动跑：跑不跑烧 GPU 由用户按节点上
   *  的运行钮（与「复用参数」落预填节点同口径）。 */
  async function continueFromNode(node: CanvasNode): Promise<void> {
    const mediaId = provenanceIdOf(node);
    if (!mediaId) { toast(t("这一节点还没落着文件")); return; }
    try {
      // 1) 记录 store：盘上有记录走记录路（接缝质量上限，引擎重启不影响）；查不到
      //    （不是自己生成的 / 已逐出）= 外部视频续接暂不支持（尾帧兜底已撤——衔接性
      //    不足，待参考视频生成方案），明说不落节点。
      let cont = "";
      try {
        const res = await engine.continuationRecord(mediaId.split("/").pop() || mediaId);
        cont = String(res?.record_id ?? "");
      } catch { /* 引擎没起：当没记录，下面明说 */ }
      if (!cont) {
        toast(t("这段视频没有链上记录：外部视频续接暂不支持，只续链上记录"));
        return;
      }
      // 2) 任务行：有行就预填生成节点参数（家族 / 画布 / 帧率 = 产出这一段的作业）。
      const rows = (await studio.tasks(64)).rows ?? [];
      const base = mediaId.split("/").pop() || "";
      const row = rows.find((r) => Array.isArray(r.artifacts)
        && r.artifacts.some((a) => String(a) === mediaId || String(a).split("/").pop() === base));
      const req = (row && row.request && typeof row.request === "object" ? row.request : {}) as Record<string, unknown>;
      const num = (key: string): number => (Number.isFinite(Number(req[key])) ? Number(req[key]) : 0);
      const fam = String(row?.family ?? "");
      const params: Record<string, unknown> = {};
      if (fam) params.family = fam;
      let width = num("width");
      let height = num("height");
      if (width >= 64) params.width = width;
      if (height >= 64) params.height = height;
      if (num("fps") >= 1) params.fps = num("fps");
      // 续接源的人话标签（产出这一段的提示词）：卡面 chip 摆它，记录 id 不上屏
      const contLabel = typeof req.prompt === "string" ? req.prompt.trim() : "";
      const meta: CanvasNodeMeta = { kind: "video", cont, params };
      if (contLabel) meta.contLabel = contLabel;
      if (fam) meta.family = fam;
      if (width >= 64) meta.width = width;
      if (height >= 64) meta.height = height;
      addNode("gen", { x: node.position.x + node.width + 48, y: node.position.y }, meta);
      toast(t("已落一台续接生成节点，按运行钮就地生成这一段"));
    } catch (exc) {
      toast(errText(exc));
    }
  }

  /** 一键链：选中的视频生成节点当链头，串行 N 段。每段走 gen ctl 同一条运行路（跟踪 /
   *  结果写回下游全照旧）+ chain_id / out_prefix 覆写；段成功后取记录 id 写进下一段
   *  节点的 cont；任一段失败 / 无记录 = 停链明说。D8 限制住调用方：≤8 段；<10s 段 ≤4 段。 */
  async function runChain(n: number): Promise<void> {
    if (chaining) { toast(t("已有一条链在跑")); return; }
    const sel = [...selection];
    const head = sel.length === 1 ? state.nodes.find((x) => x.id === sel[0]) : undefined;
    if (!head || head.type !== "gen" || metaStr(head, "kind") !== "video") {
      toast(t("选中一台视频生成节点作链头"));
      return;
    }
    const values = gen.valuesOf(head);
    if (!values) { toast(t("链头生成节点还没出过胶囊参数")); return; }
    const frames = Number(values.frames ?? 0);
    const fps = Number(values.fps ?? 24) || 24;
    const seconds = frames / fps;
    if (!(n >= 1 && n <= 8) || (seconds < 10 && n > 4)) {
      setStatus(t("链限制：≤8 段；<10s 段 ≤4 段（D8）"));
      return;
    }
    chaining = true;
    const chainId = `c${Date.now().toString(36)}`;
    const prompt = gen.promptOf(head);
    let cont = metaStr(head, "cont");
    try {
      let node: CanvasNode | null = head;
      for (let i = 1; i <= n; i += 1) {
        if (i > 1) {
          const prev = node;
          if (!prev) break;
          node = addNode("gen", {
            x: prev.position.x + prev.width + 64, y: prev.position.y,
          }, {
            kind: "video",
            family: String(values.family ?? ""),
            params: { ...values },
            prompt,
            cont,
          });
        }
        if (!node) break;   // 节点到上限 / 建不出来：停链（状态行已说话）
        setStatus(tf("链第 {0}/{1} 段排队…", i, n));
        await gen.runNode(node, { chain_id: chainId, out_prefix: `${chainId}_s${i}` });
        const jobId = gen.jobIdOf(node);
        if (!jobId) {
          setStatus(tf("链第 {0} 段没起来：{1}", i,
            gen.genState(node)?.error ?? t("看节点上的提示")));
          return;
        }
        const job = await waitForSettleCanvas(jobId);
        if (!job || String(job.status ?? "") !== "succeeded") {
          setStatus(tf("链第 {0} 段没成功：{1}", i,
            String(job?.error ?? job?.code ?? t("链停了"))));
          return;
        }
        const rec = ((job.metrics ?? {}) as Record<string, unknown>)
          .continuation_record as { id?: string } | null;
        cont = String(rec?.id ?? "");
        if (i < n && !cont) { toast(tf("链第 {0} 段没有记录，链断", i)); return; }
        setStatus(tf("链第 {0}/{1} 段完成", i, n));
      }
      toast(tf("链完成：{0} 段；全片 = 末段链全片卡", n));
    } finally {
      chaining = false;
    }
  }

  /** 等作业到终态（链编排串行闸）：2s 轮询 engine.job，超一小时回 null。 */
  async function waitForSettleCanvas(jobId: string): Promise<Record<string, unknown> | null> {
    const t0 = Date.now();
    for (;;) {
      if (Date.now() - t0 > 3_600_000) return null;
      try {
        const job = await engine.job(jobId) as unknown as Record<string, unknown>;
        const st = String(job.status ?? "");
        if (st === "succeeded" || st === "failed" || st === "cancelled") return job;
      } catch { /* 引擎忙 / 瞬断：继续等 */ }
      await new Promise((r) => setTimeout(r, 2000));
    }
  }

  function addNode(type: string, at: Vec, meta: CanvasNodeMeta = {}): CanvasNode | null {
    if (state.nodes.length >= MAX_NODES) {
      const note = tf("节点数量到上限 {0}，先删掉一些再加", MAX_NODES);
      toast(note); setStatus(note);
      return null;
    }
    history.push(snapshotCanvas(state));
    const node = createCanvasNode(type, at, meta);
    state.nodes.push(node);
    commit();
    selectNodes([node.id]);
    return node;
  }

  function removeIds(ids: string[]): void {
    if (!ids.length) return;
    history.push(snapshotCanvas(state));
    const cut = removeNodes(state.nodes, state.connections, ids);
    state.nodes = cut.nodes;
    state.connections = cut.connections;
    for (const id of ids) selection.delete(id);
    commit();
  }

  /** 删掉选中那一条连线：选中一条线时 selection 是空的，删除键要认 selectedConnection 这一位，
   *  否则 removeIds([]) 第一行就 return —— 线选中了（描成橙色）却按掉什么都没发生 */
  function removeConnection(id: string): void {
    if (!id) return;
    history.push(snapshotCanvas(state));
    state.connections = state.connections.filter((conn) => conn.id !== id);
    selectedConnection = "";
    commit();
  }

  function duplicateSelected(): void {
    const ids = [...selection];
    if (!ids.length) return;
    history.push(snapshotCanvas(state));
    const cloned = duplicateNodes(state.nodes, state.connections, ids,
      { x: DUPLICATE_OFFSET, y: DUPLICATE_OFFSET });
    state.nodes = [...state.nodes, ...cloned.nodes];
    state.connections = [...state.connections, ...cloned.connections];
    commit();
    selectNodes(cloned.ids);
  }

  function moveSelected(ids: string[], dx: number, dy: number): void {
    state.nodes = moveNodes(state.nodes, ids, dx, dy);
    for (const id of ids) {
      const node = state.nodes.find((n) => n.id === id);
      if (node) applyNodeGeometry(nodeLayer, node);
    }
    renderConnectionsLayer();
  }

  /** 拖动每帧走这一条：只落几何，不重建节点（源 applyNodeGeometry 同口径） */
  function setNodePositions(list: [string, Vec][]): void {
    const byId = new Map(state.nodes.map((n) => [n.id, n]));
    for (const [id, pos] of list) {
      const node = byId.get(id);
      if (!node) continue;
      node.position = pos;
      applyNodeGeometry(nodeLayer, node);
    }
    renderConnectionsLayer();
  }

  function applyResize(id: string, out: { width: number; height: number; x: number; y: number }): void {
    const node = state.nodes.find((n) => n.id === id);
    if (!node) return;
    node.width = out.width;
    node.height = out.height;
    node.position = { x: out.x, y: out.y };
    applyNodeGeometry(nodeLayer, node);
    renderConnectionsLayer();
  }

  function connect(fromNodeId: string, toNodeId: string): void {
    const next = addConnection(state.connections, state.nodes, fromNodeId, toNodeId);
    if (next === state.connections) return;   // 自己连自己 / 同方向已有：不记栈、不标脏
    history.push(snapshotCanvas(state));
    state.connections = next;
    commit();
  }

  function undo(): void {
    const snap = history.undo(snapshotCanvas(state));
    if (!snap) return;
    state.nodes = snap.nodes;
    state.connections = snap.connections;
    typingNode = null;
    for (const id of [...selection]) {
      if (!state.nodes.some((n) => n.id === id)) selection.delete(id);
    }
    renderAll();
    markDirty();
  }

  function redo(): void {
    const snap = history.redo(snapshotCanvas(state));
    if (!snap) return;
    state.nodes = snap.nodes;
    state.connections = snap.connections;
    renderAll();
    markDirty();
  }

  function fitView(): void {
    const rect = stage.getBoundingClientRect();
    setViewport(fitViewport(state.nodes, rect.width, rect.height));
  }

  function setBackground(mode: string): void {
    if (!BACKGROUND_MODES.includes(mode)) return;
    state.backgroundMode = mode;
    applyViewport();   // 背景三挡走类名（.ns-canvas-grid-lines / -lines-fine / -blank），落完立刻上屏
    markDirty();
  }

  /* ---------- 「加节点」菜单与背景三挡 ---------- */
  // 菜单钉在视口固定层（.ns-canvas-add-menu 是 position: fixed）：世界层带 scale、节点裁剪自己的内容，
  // 菜单进那一层会跟着缩放并被节点切掉。落点两条：条上那枚钮开的钉在钮下方，双击画布空白开的钉在指针上
  // （按视口收边 —— 双击常发生在画布右下角那一片，菜单要翻回视口里）。
  let addMenuSpot: Vec | null = null;
  const addOutside = (ev: Event) => {
    const target = ev.target as Node;
    if (!addMenu.contains(target) && !addBtn.contains(target)) closeAddMenu();
  };
  const addEscape = (ev: KeyboardEvent) => { if (ev.key === "Escape") closeAddMenu(); };
  function closeAddMenu(): void {
    addMenuSpot = null;
    addMenu.classList.remove("ns-canvas-add-menu-open");
    addBtn.classList.remove("ns-canvas-tool-on");
    document.removeEventListener("pointerdown", addOutside, true);
    document.removeEventListener("keydown", addEscape, true);
  }
  function openAddMenu(at: { world: Vec; screen?: Vec; anchor?: HTMLElement }): void {
    if (ctx.locked) { toast(t("离线锁住时不能改画布")); return; }
    addMenu.classList.add("ns-canvas-add-menu-open");
    addBtn.classList.add("ns-canvas-tool-on");
    // 菜单的宽高要打开之后才量得到，落点按视口收边
    const box = addMenu.getBoundingClientRect();
    const btnRect = addBtn.getBoundingClientRect();
    const fit = (v: number, size: number, edge: number) => Math.max(8, Math.min(v, edge - size - 8));
    addMenu.style.left = `${fit(at.screen?.x ?? btnRect.left, box.width, window.innerWidth)}px`;
    addMenu.style.top = `${fit(at.screen?.y ?? btnRect.bottom + 6, box.height, window.innerHeight)}px`;
    addMenuSpot = at.world;
    document.addEventListener("pointerdown", addOutside, true);
    document.addEventListener("keydown", addEscape, true);
  }
  /** 菜单里的一行 = 图标 + 名字（.ns-canvas-add-item / -add-label）。
   *  落点先交出去再收菜单：closeAddMenu 会把那一点清掉 */
  function addMenuItem(row: AddRow): HTMLElement {
    const btn = el("button", {
      class: "ns-canvas-tool ns-canvas-add-item",
      attrs: { type: "button", title: row.label, "aria-label": row.label },
    });
    btn.appendChild(icon(row.icon, 14));
    btn.appendChild(el("span", { class: "ns-canvas-add-label", text: row.label }));
    btn.addEventListener("click", () => {
      const spot = addMenuSpot;
      closeAddMenu();
      runAddRow(row, spot);
    });
    return btn;
  }
  function runAddRow(row: AddRow, spot: Vec | null): void {
    const at = spot || centerWorld();
    if (row.act === "material") {
      pickMaterial(row.accept || "image", (path, kind) => {
        const meta: CanvasNodeMeta = { path, kind };
        if (row.type === "image") meta.images = [path];
        addNode(row.type, at, meta);
      });
      return;
    }
    addNode(row.type, at, { ...row.defaults });
  }

  function openBackgroundMenu(anchor: HTMLElement): void {
    menu(anchor, BACKGROUND_MODES.map((mode) => ({
      label: mode === "dots" ? t("点阵") : mode === "lines" ? t("网格线") : t("空白"),
      onClick: () => setBackground(mode),
    })));
  }

  /* ---------- 画布切换面板（参考端 renderProjectPanel 同形态） ----------
   * 一画布一行，行名切过去；改名与删除收在每一行右端（默认收着，指针或键盘落到那一行才亮），
   * 末行是新建画布。条上那枚名字跟着这一张走。
   * 改名 / 删除 / 新建是写侧的，离线锁住时先挡下来（跟「加节点」菜单同一口径），
   * 单看清单与切画布是读侧的，锁着也照走。 */
  const projectOutside = (ev: Event) => {
    const target = ev.target as Node;
    if (!projectPanel.contains(target) && !projectBtn.contains(target)) closeProjectPanel();
  };
  const projectEscape = (ev: KeyboardEvent) => { if (ev.key === "Escape") closeProjectPanel(); };
  function closeProjectPanel(): void {
    projectPanel.classList.remove("ns-canvas-project-panel-open");
    projectBtn.setAttribute("aria-expanded", "false");
    document.removeEventListener("pointerdown", projectOutside, true);
    document.removeEventListener("keydown", projectEscape, true);
  }
  function openProjectPanel(): void {
    renderProjectPanel();
    // 面板是 fixed：落点照那枚钮的视口矩形算，才不被工具条的横向滚动裁掉
    const rect = projectBtn.getBoundingClientRect();
    projectPanel.style.left = `${Math.max(8, rect.left)}px`;
    projectPanel.style.top = `${rect.bottom + 6}px`;
    projectPanel.classList.add("ns-canvas-project-panel-open");
    projectBtn.setAttribute("aria-expanded", "true");
    document.addEventListener("pointerdown", projectOutside, true);
    document.addEventListener("keydown", projectEscape, true);
  }
  /** 面板行右端那两枚钮：样式默认收着，指针或键盘落到那一行才亮（styles.css） */
  function rowAct(label: string, name: string, fn: () => void): HTMLElement {
    const btn = el("button", {
      class: "ns-canvas-tool ns-canvas-project-row-act",
      attrs: { type: "button", title: label, "aria-label": label },
    });
    btn.appendChild(icon(name, 13));
    btn.addEventListener("click", fn);
    return btn;
  }
  const writeGate = (fn: () => void): void => {
    if (ctx.locked) { toast(t("离线锁住时不能改画布")); return; }
    fn();
  };
  function renderProjectPanel(): void {
    const rows = canvasList.map((p) => el("div", {
      class: "ns-canvas-project-row" + (p.id === canvasValue ? " ns-canvas-project-row-on" : ""),
      attrs: { "data-canvas": p.id },
    }, [
      el("button", {
        class: "ns-canvas-project-row-name",
        attrs: { type: "button" }, text: p.title,
        on: { click: () => { closeProjectPanel(); void openCanvas(p.id); } },
      }),
      rowAct(t("重命名画布"), "pencil", () => writeGate(() => renameCanvas(p.id))),
      rowAct(t("删除画布"), "trash", () => writeGate(() => deleteCanvas(p.id))),
    ]));
    const createRow = el("button", {
      class: "ns-canvas-tool ns-canvas-project-new",
      attrs: { type: "button", title: t("新建画布"), "aria-label": t("新建画布") },
    });
    createRow.appendChild(icon("plus", 13));
    createRow.appendChild(el("span", { class: "ns-canvas-add-label", text: t("新建画布") }));
    createRow.addEventListener("click", () => { closeProjectPanel(); writeGate(() => void newCanvas()); });
    projectPanel.replaceChildren(...rows, createRow);
    projectName.textContent = canvasList.find((p) => p.id === canvasValue)?.title || t("未命名画布");
  }

  /* ---------- 素材库与拖放落点 ---------- */
  function pickMaterial(accept: "image" | "video" | "audio", onPick: (path: string, kind: string) => void): void {
    void pickFromLibrary({ kind: accept, label: t("取用到画布上"), max: 1, multiple: false })
      .then((items) => {
        const item = items[0];
        if (!item) return;
        // 画布只存媒体坐标（`input/x.png` 这一族）：素材库交回来的 `path` 是绝对路径，
        // 落盘就是把这台机器的目录写进画布文件 —— 换机器、挪数据目录，画布就全成破图
        onPick(item.id || item.path, accept);
      })
      .catch((exc: unknown) => toast(errNote(exc)));
  }

  async function uploadFile(file: File): Promise<{ filename: string; subfolder: string; path: string }> {
    const res = await studio.canvasUpload(file);
    return { filename: res.filename, subfolder: res.subfolder, path: `input/${res.filename}` };
  }

  /** 换上去的那一张（源 applyDropPick）：正文换正文；素材走取图那一条同一份 patch，
   *  框先收回默认那一档，新素材的宽高读出来再按它自己的比例重落（onMediaSize 那一发接上）——
   *  拉过的尺寸留着的话，换上去的横图会顶着一张竖图的框 */
  function applyDropPick(node: CanvasNode, item: DropItem): void {
    if (node.type === "text" || item.kind === "text") {
      node.metadata.content = item.content || "";
      return;
    }
    const path = item.path || "";
    node.metadata.path = path;
    node.metadata.kind = item.kind;
    if (item.kind === "image") { node.metadata.images = [path]; node.metadata.hero = ""; }
    // 收回默认框只给图与片那两类（源 resetMediaBox）：音频那一张是一条固定高度的播控，没有比例可重落
    if (node.type === "image" || node.type === "video_in") {
      const spec = faceFor(node.type);
      node.width = spec.w;
      node.height = spec.h;
    }
  }

  /** 一批素材铺开（源 placeDropImages + 逐份添加）：图按落点铺成不重叠网格排在前（格心就是落点），
   *  片 / 声音 / 正文一份一张跟在后面；placeGrid 保证不压已有节点。整批一次压栈交给调用方 */
  function placeDropItems(items: DropItem[], at: Vec): CanvasNode[] {
    const ordered = [...items.filter((it) => it.kind === "image"),
      ...items.filter((it) => it.kind !== "image")];
    const pool = [...state.nodes];
    const created: CanvasNode[] = [];
    for (const item of ordered) {
      if (pool.length >= MAX_NODES) {
        toast(tf("节点数量到上限 {0}，先删掉一些再加", MAX_NODES));
        break;
      }
      const type = DROP_NODE[item.kind];
      const spec = faceFor(type);
      // 图那一发格心对落点（一次几十张要围着指针铺开），其余落点就是左上角（与「加节点」同一落法）
      const start = item.kind === "image"
        ? { x: at.x - spec.w / 2, y: at.y - spec.h / 2 }
        : at;
      const meta: CanvasNodeMeta = item.kind === "text"
        ? { content: item.content || "" }
        : {
          path: item.path || "",
          kind: item.kind,
          ...(item.kind === "image" ? { images: [item.path || ""] } : {}),
        };
      const node = createCanvasNode(type, placeGrid(pool, { width: spec.w, height: spec.h }, start), meta);
      pool.push(node);
      created.push(node);
    }
    state.nodes = [...state.nodes, ...created];
    return created;
  }

  /** 拖放落点（源 dropMedia）：落空白是添加，落节点是换那一张，多出来的按添加铺开。
   *  换上去的那一张算一次撤销，一次拖进来的那一批算一次撤销（撤销一次退掉整批）。
   *  离线锁不在这里拦：拖放是文件操作，ComfyUI 在不在跑都落得下 ——
   *  上传走应用自己那条路由（app/neostudio/canvas.py），不吃内核队列 */
  function dropMedia(payload: DropPayload): void {
    const target = payload.nodeId
      ? state.nodes.find((n) => n.id === payload.nodeId) ?? null
      : null;
    void (async () => {
      const items: DropItem[] = [];
      for (const file of payload.files) {
        const kind = dropKindOf(file.name);
        if (!kind) {
          // 画布不收的扩展名（.zip 这类）只说一句，不落一张永远读不出来的节点
          toast(tf("画布不吃这个文件：{0}", file.name));
          continue;
        }
        if (kind === "text") {
          // 正文在这台机器上读，不吃内核；长过一截只留前一段并说一句
          const text = await readDroppedText(file);
          if (text.length > DROP_TEXT_MAX_CHARS) toast(tf("正文太长，已截断到 {0} 字", DROP_TEXT_MAX_CHARS));
          items.push({ kind, name: file.name, content: text.slice(0, DROP_TEXT_MAX_CHARS) });
          continue;
        }
        try {
          const res = await uploadFile(file);
          items.push({ kind, name: file.name, path: res.path });
        } catch (exc) {
          // 一份文件一句：超体积那一张（canvas_upload_too_large）与旁边那一张无关
          toast(errNote(exc));
        }
      }
      if (payload.picked) {
        // 素材卡片的坐标就是媒体坐标，不用上传；认不出扩展名的照旧当图片（与素材库同一口径）
        items.push({
          kind: mediaKindOf(payload.picked.filename, true) || "image",
          name: payload.picked.filename,
          path: payload.picked.filename,
        });
      }
      if (!items.length) return;
      const want = target ? DROP_ACCEPT[target.type] : undefined;
      const swapAt = want ? items.findIndex((it) => it.kind === want) : -1;
      if (target && swapAt >= 0) {
        history.push(snapshotCanvas(state));
        applyDropPick(target, items[swapAt]);
        items.splice(swapAt, 1);
      } else if (target && want && items.length) {
        // 类型对不上的那张节点不动：按类型另建一张输入节点并说一句
        toast(tf("这一张节点吃的是{0} · 已另建一张{1}",
          ACCEPT_LABEL[want], faceFor(DROP_NODE[items[0].kind]).title));
      }
      if (!items.length) { commit(); return; }
      history.push(snapshotCanvas(state));
      const created = placeDropItems(items, payload.at);
      commit();
      if (created.length) selectNodes(created.map((node) => node.id));
    })();
  }

  /** 结果板「摆到画布」的落点（源 canvas/page.js placeItems）：主图排最前，其余按不重叠网格铺在视口中心，
   *  整批一次压栈，摆完画面自己拉回来（一次摆几十张不拉回来就是铺在看不见的地方）。
   *  交过来的是媒体坐标（`output/<日期>/<文件>`）—— 节点里存的就是这一份，预览与出片都认它 */
  function placeHandoff(items: HandoffItem[]): void {
    const list = items.filter((it) => String(it.path || "").trim());
    if (!list.length) { toast(t("没有可摆放的图")); return; }
    if (ctx.locked) { toast(t("离线锁住时不能改画布")); return; }
    const room = MAX_NODES - state.nodes.length;
    if (room <= 0) { toast(tf("节点数量到上限 {0}，先删掉一些再加", MAX_NODES)); return; }
    if (list.length > room) toast(tf("节点数量到上限 {0}，只铺得下 {1} 张", MAX_NODES, room));
    const plan = handoffPositions(list.slice(0, room), state.nodes, centerWorld(), (kind) => {
      const spec = faceFor(kind === "video" ? "video_in" : "image");
      return { width: spec.w, height: spec.h };
    });
    history.push(snapshotCanvas(state));   // 整批一次撤销：撤销一次退掉这一发铺出来的全部节点
    const created: CanvasNode[] = [];
    for (const { item, at } of plan) {
      const type = item.kind === "video" ? "video_in" : "image";
      const meta: CanvasNodeMeta = type === "image"
        ? { path: item.path, kind: "image", images: [item.path], ...(item.hero ? { hero: item.path } : {}) }
        : { path: item.path, kind: "video" };
      const node = createCanvasNode(type, at, meta);
      state.nodes.push(node);
      created.push(node);
    }
    commit();
    selectNodes(created.map((node) => node.id));
    fitView();
    toast(t("已摆到画布"));
  }

  /** 导演台「送到画布」的落点（F14）：一台 director-ref 节点，meta 带镜头存档链。
   *  卡面（扩展 canvas/nodes.js）读 meta.shot 念 label，「在导演台打开」钮走 #/director?shot=… 回导演台。 */
  function placeDirectorNode(path: string, shot: { id?: string; label?: string } | null): void {
    if (ctx.locked) { toast(t("离线锁住时不能改画布")); return; }
    const room = MAX_NODES - state.nodes.length;
    if (room <= 0) { toast(tf("节点数量到上限 {0}，先删掉一些再加", MAX_NODES)); return; }
    const spec = faceFor("director-ref") ?? { w: 340, h: 300 };
    const plan = handoffPositions([{ path, kind: "image", hero: true }], state.nodes, centerWorld(), () => ({ width: spec.w, height: spec.h }));
    history.push(snapshotCanvas(state));
    const meta = { path, kind: "image", images: [path], hero: path, ...(shot && shot.id ? { shot } : {}) } as CanvasNodeMeta;
    const node = createCanvasNode("director-ref", plan[0].at, meta);
    state.nodes.push(node);
    commit();
    selectNodes([node.id]);
    fitView();
    toast(t("已摆到画布"));
  }

  /** 产物节点 → 出处的媒体 id：主图位优先（运行落点的图片节点只有 images），再退 path；
   *  旧画布文件里的绝对路径按根表归一 —— 出处不限根，认不出的给空（钮按了也没得读，不猜）。 */
  function provenanceIdOf(node: CanvasNode): string {
    const raw = heroOf(node) || nodePath(node);
    return raw ? resolveAsset(raw) : "";
  }

  /** 「复用参数」（画布版）：产物内嵌的 request → 一台预填的生成节点 + 一枚带提示词的文本节点，
   *  接在生成节点上游 —— 画布没有全局面板，「接下来就能跑」就是这一发的恢复
   *  （ComfyUI 拖图恢复工作流的画布版；提示词住文本节点是画布自己的口径，gen.ts inputs 认它）。
   *  素材位是复现的另一半：参考素材落回上游素材节点接进生成节点（gen.ts inputs 只吃直接上游，
   *  图节点进 refs / ref_images、video_in / audio_in 各归各桶）；首尾帧锚点画布出片链没接线 ——
   *  不强落（落了会被当参考图，语义就错了），说破。素材已不在盘上的收名字说破，不静默丢。 */
  async function reuseRequestOnCanvas(node: CanvasNode, mediaId: string): Promise<void> {
    try {
      const res = await studio.mediaProvenance(mediaId);
      const request = (res.request && typeof res.request === "object" ? res.request : {}) as Record<string, unknown>;
      const seed = requestToSeed(request);
      const kind = mediaKindOf(mediaId) === "video" ? "video" : "image";
      const rootsRes = await studio.mediaRoots();
      const roots = (rootsRes.roots || []).map((r) => ({ id: r.id, dir: r.path }));
      const plan = planMaterialRestore(request, roots);
      const matKeys: [MaterialKey, string][] = [
        ["refs", "image"], ["ref_images", "image"], ["ref_videos", "video_in"], ["ref_audios", "audio_in"],
      ];
      const mats = matKeys.flatMap(([key, type]) =>
        (plan.byKey[key] ?? []).map((m) => ({ m, type })));
      const prompt = typeof request.prompt === "string" ? request.prompt.trim() : "";
      const need = 1 + (prompt ? 1 : 0) + mats.length;
      if (state.nodes.length + need > MAX_NODES) {
        toast(tf("节点数量到上限 {0}，先删掉一些再加", MAX_NODES));
        return;
      }
      const genBox = { width: 330, height: 262 };
      // 落位分列、每格过 placeGrid（对在场全部节点逐格找空位，谁也不压谁）：生成节点贴
      // 产物左侧一列，素材再往左一列竖排，提示词最左一列。列起点只是「想要的位置」，
      // 压着东西时 placeGrid 自己往空处挪 —— 覆盖是不存在的，列只是让这一摊读得顺。
      const spot = placeGrid(state.nodes, genBox, { x: node.position.x - genBox.width - 60, y: node.position.y });
      const meta: CanvasNodeMeta = { kind, params: { ...seed } };
      if (seed.family) meta.family = seed.family;
      // 尺寸不进散字段：metadata.width/height 是**节点框大小**（createCanvasNode 照单读），
      // 镜像 1024×1024 进去就是建一台千级方框的生成节点（用户实测报的那台大卡）。参数种子
      // 整份在 params 里，卡面摘要与运行侧要的那两位 writeParams 改参后会自己重镜。
      if (kind === "video" && typeof seed.fps === "number") meta.fps = seed.fps;
      history.push(snapshotCanvas(state));   // 一次撤销退掉这一发铺出来的全部节点
      const genNode = createCanvasNode("gen", spot, meta);
      state.nodes.push(genNode);
      // 素材一列竖排（列起点固定，不随 placeGrid 的挪动漂移），提示词列再往左一列
      const matColX = spot.x - 400;   // 生成列左一格：三类输入节点宽都是 340，格步 = 宽 + 60
      let matY = spot.y;
      for (const { m, type } of mats) {
        const spec = faceFor(type);
        const at = placeGrid(state.nodes, { width: spec.w, height: spec.h }, { x: matColX, y: matY });
        matY = at.y + spec.h + 24;
        const matMeta: CanvasNodeMeta = type === "image"
          ? { path: m.mediaId, kind: "image", images: [m.mediaId] }
          : { path: m.mediaId, kind: type === "video_in" ? "video" : "audio" };
        const matNode = createCanvasNode(type, at, matMeta);
        state.nodes.push(matNode);
        state.connections.push({
          id: `conn-${matNode.id}-${genNode.id}`, fromNodeId: matNode.id, toNodeId: genNode.id,
        });
      }
      if (prompt) {
        const textColX = mats.length ? matColX - 400 : matColX;
        const textSpot = placeGrid(state.nodes, { width: 340, height: 240 }, { x: textColX, y: spot.y });
        const textNode = createCanvasNode("text", textSpot, { content: prompt });
        state.nodes.push(textNode);
        state.connections.push({
          id: `conn-${textNode.id}-${genNode.id}`, fromNodeId: textNode.id, toNodeId: genNode.id,
        });
      }
      commit();
      selectNodes([genNode.id]);
      const name = assetBaseName(mediaId);
      const notes: string[] = [];
      if (mats.length) notes.push(tf("已落 {0} 个上游素材节点", mats.length));
      if (plan.byKey.first_frame?.length || plan.byKey.last_frame?.length) {
        notes.push(t("首尾帧锚点画布出片链没接，请用出视频页"));
      }
      if (plan.missing.length) {
        notes.push(tf("未恢复的素材（已不在盘上）：{0}", plan.missing.map((m) => m.name).join("、")));
      }
      toast(notes.length
        ? tf("已落好预填的生成节点 · {0}（{1}）", name, notes.join(" · "))
        : tf("已落好预填的生成节点 · {0}", name));
    } catch (exc) {
      toast(errNote(exc));
    }
  }

  /* ---------- 离线锁：health 抛 service_unreachable 才算离线 ---------- */
  async function refreshLock(): Promise<boolean> {
    try {
      await engine.health();
      ctx.locked = false;
      lockBar.classList.add("ns-hidden");
      stage.classList.remove("ns-canvas-locked");
    } catch (exc) {
      // 只认这一条判据：其它错误（鉴权、超时）不算离线，锁住会把能用的页面锁死
      ctx.locked = !(exc instanceof EngineError) || exc.code === "service_unreachable";
      lockBar.classList.remove("ns-hidden");
      lockBar.replaceChildren(
        el("span", { class: "ns-canvas-lock-text", text: t("服务未连接 · 画布只读：平移与缩放照常，改动与生成已停") }),
        el("button", {
          class: "ns-canvas-lock-retry", text: t("重试"), attrs: { type: "button" },
          on: { click: () => void boot() },
        }),
      );
      stage.classList.add("ns-canvas-locked");
    }
    renderNodesLayer();
    return ctx.locked;
  }



  /* ---------- 画布生命周期：列表 / 打开 / 新建 / 重命名 / 删除 ---------- */
  /** 素材根表：预览（坐标）与运行链（磁盘路径）都要这一份来回换。
   *  读不到不拦页面 —— 坐标照旧认得，只有旧画布里的绝对路径换不出 id，卡面落「读不到这张图」 */
  async function loadRoots(): Promise<void> {
    try {
      const res = await studio.mediaRoots();
      roots = (res.roots || []).map((r) => ({ id: r.id, dir: r.path }));
    } catch {
      roots = [];
    }
  }

  async function loadCanvasList(keepId?: string): Promise<void> {
    try {
      const res = await studio.canvasList();
      const projects = (res.projects || []).slice().sort((a, b) => b.updated - a.updated);
      canvasList = projects.map((p) => ({ id: p.id, title: p.title || t("未命名画布") }));
      const wanted = keepId || localStorage.getItem(LAST_KEY) || projects[0]?.id || "";
      canvasValue = projects.some((p) => p.id === wanted) ? wanted : "";
      paintCanvasBtn();
    } catch (exc) {
      // 列表读不出来就当空：页面照样能铺，保存会把真原因报出来
      canvasList = [];
      canvasValue = "";
      paintCanvasBtn();
      setStatus(errNote(exc));
    }
  }

  /** 条上那枚名字与面板里的行跟着清单走（清单换了 / 打开别的画布之后都要重画）。 */
  function paintCanvasBtn(): void {
    renderProjectPanel();
  }

  async function openCanvas(id: string): Promise<void> {
    if (!id) return;
    gen.stopAll();
    history.clear();
    selection.clear();
    typingNode = null;
    try {
      const res = await studio.canvasGet(id);
      state = readCanvas(res.project);
      localStorage.setItem(LAST_KEY, state.id);
      canvasValue = state.id;
      paintCanvasBtn();
      selectedConnection = "";
      dirty = false;
      saveState.textContent = t("已保存");
      saveState.dataset.tone = "ok";
      setBackground(state.backgroundMode);
      renderAll();
      setStatus(tf("已打开「{0}」 · {1} 张节点", state.title, state.nodes.length));
    } catch (exc) {
      const note = errNote(exc);
      toast(note); setStatus(note);
    }
  }

  async function newCanvas(): Promise<void> {
    if (ctx.locked) { toast(t("离线锁住时不能新建画布")); return; }
    gen.stopAll();
    history.clear();
    selection.clear();
    state = emptyCanvasState();
    dirty = true;
    renderAll();
    await flushSave();
    if (!state.id) return;
    await loadCanvasList(state.id);
    setStatus(t("已新建一张画布"));
  }

  /** 改名面板里那一行的画布：预填那一行自己的名字；改的是别的画布就不动这一张 */
  function renameCanvas(id: string): void {
    if (!id) { toast(t("先保存这张画布再改名")); return; }
    const meta = canvasList.find((p) => p.id === id);
    const box = textInput(meta?.title || state.title);
    box.setAttribute("maxlength", String(TITLE_MAX));
    const win = modal({
      title: t("画布名字"),
      body: el("div", { class: "ns-canvas-form" }, [
        box,
        el("button", {
          class: "btn btn-primary", text: t("改名"), attrs: { type: "button" },
          on: { click: () => {
            const title = box.value.trim();
            win.close();
            if (!title) return;
            void (async () => {
              try {
                await studio.canvasRename(id, title);
                // 面板里那一行也要跟着改名：只改 state.title 的话列表还挂着旧名字
                if (meta) meta.title = title;
                if (id === state.id) {
                  state.title = title;
                  dirty = true;
                  await flushSave();
                }
                await loadCanvasList(id === state.id ? state.id : undefined);
                setStatus(tf("已改名为「{0}」", title));
              } catch (exc) { toast(errNote(exc)); }
            })();
          } },
        }),
      ]),
    });
    // modal() 只把遮罩建出来，挂进文档是调用方的事（assets.ts 那两处都是 appendChild(win.root) 再 open()）。
    // 原先只 win.open() —— 弹窗从来没进过文档，点「重命名」就是没反应。
    document.body.appendChild(win.root);
    win.open();
    box.focus();
  }

  /** 删面板里那一行的画布：删的正是正在画的这一张才换回空画布，删别的画布这一张不动 */
  function deleteCanvas(id: string): void {
    if (!id) { toast(t("这张画布还没存盘，没有可删的")); return; }
    const meta = canvasList.find((p) => p.id === id);
    const title = meta?.title || state.title;
    const win = modal({
      title: t("删除这张画布"),
      body: el("div", { class: "ns-canvas-form" }, [
        el("p", { text: tf("「{0}」的画布文件会一起删掉，删完不能撤销。", title) }),
        el("button", {
          class: "btn btn-danger", text: t("删除"), attrs: { type: "button" },
          on: { click: () => {
            win.close();
            void (async () => {
              try {
                await studio.canvasDelete(id);
                if (id !== state.id) {
                  await loadCanvasList(state.id);
                  setStatus(t("已删除画布"));
                  return;
                }
                gen.stopAll();
                localStorage.removeItem(LAST_KEY);
                state = emptyCanvasState();
                dirty = false;
                history.clear();
                selection.clear();
                renderAll();
                await loadCanvasList();
                setStatus(t("已删除画布"));
              } catch (exc) { toast(errNote(exc)); }
            })();
          } },
        }),
      ]),
    });
    // 同上：删除确认窗也要先挂进文档才看得见
    document.body.appendChild(win.root);
    win.open();
  }

  projectBtn.addEventListener("click", () => (
    projectPanel.classList.contains("ns-canvas-project-panel-open")
      ? closeProjectPanel()
      : openProjectPanel()
  ));


  /* ---------- 手势层交下来的读写面（interactions.ts 只认这一份） ---------- */
  const gestureHost: InteractionHost = {
    state: () => state,
    isPageActive: () => pageActive,
    locked: () => ctx.locked,
    world,
    setViewport,
    selection: () => selection,
    setSelection: (ids, connectionId) => {
      const wasLine = Boolean(selectedConnection);
      selection.clear();
      for (const id of ids) selection.add(id);
      selectedConnection = connectionId || "";
      paintSelection(nodeLayer, selection);
      renderConnectionsLayer();
      // 连线没有浮出栏：选中了要给一句话，不然看不出「选中它能干什么」，删除也找不到入口
      if (selectedConnection) setStatus(t("已选中一条连线 · 按 Delete 删除"));
      else if (wasLine) setStatus("");
    },
    beginEdit: () => { history.push(snapshotCanvas(state)); typingNode = null; },
    setNodePositions,
    applyResize,
    connect,
    markDirty,
    toast,
    paintActive: (connecting) => renderActiveConnection(ctx, connecting),
    openAddMenu: (at) => openAddMenu(at),
    dropMedia,
    centerWorld,
    undo,
    redo,
    duplicateSelection: duplicateSelected,
    copySelection: () => {
      const ids = [...selection];
      if (!ids.length) return;
      clipboard = duplicateNodes(state.nodes, state.connections, ids, { x: 0, y: 0 });
      toast(tf("已复制 {0} 张节点", clipboard.ids.length));
    },
    cutSelection: () => {
      const ids = [...selection];
      if (!ids.length) return;
      clipboard = duplicateNodes(state.nodes, state.connections, ids, { x: 0, y: 0 });
      removeIds(ids);
    },
    pasteClipboard: () => {
      if (!clipboard?.nodes.length) return;
      history.push(snapshotCanvas(state));
      const fresh = clipboard.nodes.map((n) => createCanvasNode(n.type,
        { x: n.position.x + 24, y: n.position.y + 24 }, { ...n.metadata }));
      const idMap = new Map(clipboard.nodes.map((n, i) => [n.id, fresh[i].id]));
      state.nodes = [...state.nodes, ...fresh];
      state.connections = [...state.connections, ...clipboard.connections
        .filter((c) => idMap.has(c.fromNodeId) && idMap.has(c.toNodeId))
        .map((c) => ({
          id: `conn-${idMap.get(c.fromNodeId)}-${idMap.get(c.toNodeId)}`,
          fromNodeId: idMap.get(c.fromNodeId) as string,
          toNodeId: idMap.get(c.toNodeId) as string,
        }))];
      commit();
      selectNodes(fresh.map((n) => n.id));
    },
    selectAll: () => selectNodes(state.nodes.map((n) => n.id)),
    deleteSelection: () => {
      // 选中一条连线时 selection 是空的（点线那一发走 setSelection([], connId)）：
      // 这一发要认 selectedConnection，否则 removeIds([]) 直接 return，线选中了也删不掉
      if (selectedConnection) { removeConnection(selectedConnection); return; }
      removeIds([...selection]);
    },
    moveSelected,
  };

  /* ---------- 上下文装配：把上面这一堆接成 nodes / connections / gen 认的那一份形状 ---------- */
  Object.assign(ctx, {
    stage, world, nodeLayer, svg, hint, status, saveState,
    selection,
    history,
    nodeEls,
    caps: null,
    locked: false,
    setViewport,
    applyViewport,
    pushHistory: () => { history.push(snapshotCanvas(state)); typingNode = null; },
    commit,
    markDirty,
    setStatus,
    select: selectNodes,
    renderAll,
    renderNodes: renderNodesLayer,
    updateGenStatus,
    renderConnections: renderConnectionsLayer,
    addNode,
    openAddMenu,
    removeIds,
    duplicateSelected,
    undo,
    redo,
    fitView,
    setBackground,
    runNode: (node: CanvasNode) => gen.run(node),
    detachRuns: () => gen.stopAll(),
    refreshLock,
    pickMaterial,
    uploadFile,
    resolveAsset,
    resolveDisk,
  } as CanvasCtx);

  // ctx.state 必须是活口（getter），不能按值抄：openCanvas / newCanvas / deleteCanvas 三条路会
  // 整份换掉 state 这个对象（state = readCanvas(...) / emptyCanvasState()），抄进 ctx 的那一份
  // 就永远停在建页那一刻的空表上 —— 连线层与拉线虚线在空表上找端点，一条线也画不出来；
  // 生成链取不到上游，gen 往 ctx.state 里 push 的结果节点也丢。
  Object.defineProperty(ctx, "state", { get: () => state, enumerable: true });

  ensureActivePath(ctx);

  /* ---------- 起手：复探离线锁 → 读 caps → 读素材根表 → 打开上一张画布 → 挂手势 ---------- */
  async function boot(): Promise<void> {
    await refreshLock();
    try {
      ctx.caps = await studio.caps();
    } catch {
      ctx.caps = null;   // caps 读不到：家族档空着，运行侧按闸门说话
    }
    await loadRoots();
    await loadCanvasList();
    const last = localStorage.getItem(LAST_KEY) || canvasValue;
    if (last) await openCanvas(last);
    else renderAll();
    // manifest 到手就把每台生成节点的参数胶囊建起来：点开参数面板就有内容，不等运行那一发
    await gen.warm();
    // 结果板那一发：出图 / 出片页按「摆到画布」切过来时，交接槽里那一批在这里取走（取走即清，过期不取）
    const handed = takeCanvasHandoff();
    if (handed.length) placeHandoff(handed);
    // 导演台「送到画布」：扩展写的 director-canvas 总线槽。摆的是 director-ref 节点（不是内置
    // 图片位）—— meta 带镜头存档链（F14 互链），卡面念 label、「在导演台打开」回导演台。
    const dirCanvas = handoffTake("director-canvas") as { path?: string; shot?: { id?: string; label?: string } | null } | null;
    if (dirCanvas?.path) placeDirectorNode(dirCanvas.path, dirCanvas.shot ?? null);
    if (!unbindGestures) unbindGestures = attachCanvasInteractions(stage, gestureHost);
  }

  onPageLeave(() => {
    pageActive = false;
    // 弹层收干净：面板钉在视口固定层，离开页面之后留着就是一块按不中的浮层
    closeProjectPanel();
    closeAddMenu();
    void flushSave();
    gen.stopAll();
    unbindGestures?.();
    unbindGestures = null;
  });

  await boot();
}
