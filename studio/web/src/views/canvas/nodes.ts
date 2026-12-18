/**
 * nodes.ts — 节点层（源 studio/web/studio/pages/canvas/nodes.js 移植）。
 *
 * 节点 DOM、几何落位与选中描边。节点不铺标题栏 —— 图与正文撑满整张节点，附加操作
 * （停用 / 取素材 / 设主图 / 提示词 / 复制 / 删除）是浮在节点上沿外头那一排，选中该节点才出现。
 * 节点上的动作都从这一层的元素出发，回调交给页面；手势不在这一层（在 interactions.ts）。
 *
 * 与源端的两处口径差：
 *  1) 素材坐标存成媒体 id（`input/xxx.png` / `output/xxx.png`），预览走 engine.assetUrl ——
 *     源端走 /neo_gallery/*，新 app 只有 /studio/media/asset 这一条口。
 *  2) 认不出的 type 与链还没做的四类（车厢 / 增强 / 反推 / 故事板）回落正文面 + 一行说明，
 *     不铺运行钮：M10 只建得出图与出片两条链。
 */
import { el } from "../../ui";
import { setIcon, setIconLabel } from "../../lib/icons";
import { t } from "../../lib/i18n";
import { assetUrl } from "../../engine";
import {
  RUN_LABELS, UNIMPLEMENTED_RUNS, assetBaseName, extNodeFor, faceFor, genStatusText, heroOf,
  isDisabled, metaStr, nodeContent, nodeImages, nodePath, runKind,
} from "../../lib/canvas-store";
import type { CanvasNode } from "../../lib/canvas-store";

/** 运行态（gen.ts 持有一份，按节点 id 记）：卡面照这一份出状态行与忙碌态 */
export interface GenRunState {
  status: "" | "queued" | "running" | "succeeded" | "failed" | "cancelled";
  done: number;
  total: number;
  error?: string;
}

export interface NodeHooks {
  onText(node: CanvasNode, value: string): void;
  onPick(node: CanvasNode): void;
  onPickPrompt(node: CanvasNode, anchor: HTMLElement): void;
  onHero(node: CanvasNode): void;
  onDelete(node: CanvasNode): void;
  onCopy(node: CanvasNode): void;
  onToggleDisabled(node: CanvasNode): void;
  /** 出处两枚（产物节点才有）：看内嵌的 request / 落一台按它预填的生成节点（页面自己接） */
  onViewRequest(node: CanvasNode): void;
  onReuseRequest(node: CanvasNode): void;
  /** 续接（视频类节点才有）：解析这一段的 continuation 记录 id 带进出片页（页面自己接） */
  onContinue(node: CanvasNode): void;
  /** 运行态与控件卡（gen.ts 交下来）：没有运行态的那几类不会用到 */
  genState(node: CanvasNode): GenRunState | null;
  genControls(node: CanvasNode): HTMLElement[];
  genModel(node: CanvasNode): string;
  /** 素材宽高读出来了 → 页面按原图比例落节点那一格（fitImageSize） */
  onMediaSize(node: CanvasNode, w: number, h: number): void;
  /** 素材坐标归一：节点里存的绝对路径 / 裸文件名换成媒体 id（页面拿着根表实现） */
  resolveAsset(raw: string): string;
  /** 扩展节点那一发运行（附加栏的运行钮按下去走它）：没有登记运行腿的节点不铺这一枚 */
  runCustom?: (node: CanvasNode) => void;
}

/** 素材直链：坐标先归一成媒体 id（`input/…` / `output/…` / `d-…/…`），再走后端那一条口。
 *  旧画布文件里存的是绝对路径 —— 直接拼给 `/studio/media/asset` 必是 404 破图，
 *  归一不了就给空串，让卡面落占位而不是甩一张破图给浏览器。 */
export function mediaUrl(raw: string, resolve: (raw: string) => string = (r) => r): string {
  const id = raw ? resolve(raw) : "";
  return id ? assetUrl(id, "file") : "";
}

/** 节点 DOM（上游 canvas-node.tsx 的 vanilla 版）：内容铺满整张，上沿外头是附加操作栏，
 *  上下左右四枚接线点、四个角上的尺寸柄 */
export function nodeElement(node: CanvasNode, hooks: NodeHooks): HTMLElement {
  const desc = faceFor(node.type);
  const st = desc.run ? hooks.genState(node) : null;
  const busy = st?.status === "queued" || st?.status === "running";
  const off = isDisabled(node);
  const nodeEl = el("div", {
    class: `ns-canvas-node ns-canvas-node--${desc.css}`
      + (busy ? " ns-canvas-node-run" : "")
      + (off ? " ns-canvas-node-off" : ""),
    attrs: { "data-node-id": node.id },
  });
  nodeEl.append(
    bodyFor(node, desc, hooks),
    nodeBar(node, desc, hooks),
    // 四枚接线点：左与上收线（入），右与下出线（源）。上下这两枚给上下叠放的节点就近接线用
    handle("target", "left"), handle("target", "top"),
    handle("source", "bottom"), handle("source", "right"),
  );
  if (desc.bar === "hero" && metaStr(node, "hero")) {
    nodeEl.appendChild(el("span", { class: "ns-canvas-node-tag", text: t("主图") }));
  }
  if (off) nodeEl.appendChild(el("span", { class: "ns-canvas-node-tag", text: t("已停用") }));
  for (const corner of ["top-left", "top-right", "bottom-left", "bottom-right"]) {
    nodeEl.appendChild(el("div", {
      class: `ns-canvas-resize ns-canvas-resize-${corner}`, attrs: { "data-corner": corner },
    }));
  }
  return nodeEl;
}

function handle(type: "source" | "target", side: "left" | "top" | "right" | "bottom"): HTMLElement {
  // 类里带 type：入（左/上）青、源（右/下）橙 —— 四枚点长得一样就看不出该从哪一头拖
  return el("div", {
    class: `ns-canvas-handle ns-canvas-handle-${side} ns-canvas-handle-${type}`,
    attrs: { "data-handle": type, "data-side": side },
  });
}

/** 内容面走注册表里那一位：图位 / 视频位 / 音频位 / 正文框 / 出图卡 / 编辑卡；
 *  车厢与三类 LLM 节点的链还没做（M11 / M12），落正文面 + 一行说明 */
function bodyFor(node: CanvasNode, desc: ReturnType<typeof faceFor>, hooks: NodeHooks): HTMLElement {
  if (desc.body === "image") return nodeImage(node, hooks);
  if (desc.body === "video") return nodeVideo(node, hooks);
  if (desc.body === "audio") return nodeAudio(node, hooks);
  if (desc.body === "gen" || desc.body === "edit") {
    // 控件两行由运行侧交下来（家族一行 + 尺寸 / 时长 / 参数 / 运行一行），卡面这里只管落位
    return el("div", { class: "ns-canvas-gen" }, [
      ...hooks.genControls(node),
      statusRow(node, hooks),
      el("div", { class: "ns-canvas-gen-model", text: hooks.genModel(node) }),
    ]);
  }
  if (desc.body === "custom") {
    // 扩展自定义面：登记过 render 的走它；没登记（半本账）回落正文面，不空屏
    const render = desc.render;
    if (typeof render === "function") return render(node, hooks);
    return nodeText(node, hooks);
  }
  if (desc.body === "car" || desc.body === "llm" || desc.body === "storyboard") {
    return el("div", { class: "ns-canvas-gen ns-canvas-gen-fallback" }, [
      nodeText(node, hooks),
      el("div", { class: "ns-canvas-gen-note", text: UNIMPLEMENTED_RUNS[desc.body] || t("这一类节点在本页只读正文") }),
    ]);
  }
  return nodeText(node, hooks);
}

/** 素材读不到（文件不在原处、根被摘掉、坐标认不出）：卡面落一行说明，
 *  不给浏览器甩一张破图 —— 破图会把 alt 里那串路径摊到节点外面 */
function mediaMissing(label: string, raw: string): HTMLElement {
  return el("div", { class: "ns-canvas-node-media-empty", text: label, attrs: { title: raw } });
}

/** 图片节点的内容：整张就是那一张图，读不到落占位。
 *  图读上来了就把宽高交回页面落节点那一格（缩略图与素材卡是同一张图的缩放，比例就是原图比例） */
function nodeImage(node: CanvasNode, hooks: NodeHooks): HTMLElement {
  const images = nodeImages(node);
  const hero = metaStr(node, "hero") || images[0] || nodePath(node);
  const src = mediaUrl(hero, hooks.resolveAsset);
  if (!src) return mediaMissing(t("空图片位"), hero);
  const name = assetBaseName(hero);
  const img = el("img", {
    class: "ns-canvas-node-img",
    attrs: { src, alt: name, draggable: "false", title: name },
    on: {
      load: (e) => {
        const loaded = e.target as HTMLImageElement;
        hooks.onMediaSize(node, loaded.naturalWidth, loaded.naturalHeight);
      },
    },
  });
  img.addEventListener("error", () => img.replaceWith(mediaMissing(t("读不到这张图"), hero)));
  return img;
}

/** 视频类节点的内容：整张就是那一段片。出片落点空着是一张空位 —— 出片时先按连线顺序填这些空位；
 *  视频输入节点空着说「空视频输入」，并且不静音 —— 参考片的声音要在画布上听得到 */
function nodeVideo(node: CanvasNode, hooks: NodeHooks): HTMLElement {
  const path = nodePath(node);
  const input = node.type === "video_in";
  const src = mediaUrl(path, hooks.resolveAsset);
  if (!src) return mediaMissing(input ? t("空视频输入") : t("空视频位"), path);
  const video = el("video", {
    class: "ns-canvas-node-video-el",
    attrs: {
      src, controls: "", preload: "metadata", playsinline: "", draggable: "false", title: assetBaseName(path),
      ...(input ? {} : { muted: "" }),
    },
    on: {
      loadedmetadata: (e) => {
        const v = e.target as HTMLVideoElement;
        hooks.onMediaSize(node, v.videoWidth, v.videoHeight);
      },
    },
  });
  video.addEventListener("error", () => video.replaceWith(
    mediaMissing(input ? t("读不到这段视频") : t("读不到这一片"), path),
  ));
  return video;
}

/** 音频输入节点的内容：浏览器自绘的那一条播控加下面一行出处（只写文件名，不摊整条路径） */
function nodeAudio(node: CanvasNode, hooks: NodeHooks): HTMLElement {
  const path = nodePath(node);
  if (!path) return mediaMissing(t("空音频输入"), path);
  const name = assetBaseName(path);
  return el("div", { class: "ns-canvas-node-audio-body" }, [
    el("audio", {
      class: "ns-canvas-node-audio-el",
      attrs: { controls: "", preload: "metadata", draggable: "false", src: mediaUrl(path, hooks.resolveAsset), title: name },
    }),
    el("span", { class: "ns-canvas-node-audio-name", text: name, attrs: { title: path } }),
  ]);
}

/** 提示词节点的内容：整张就是那块正文。单击不落焦点 —— 浏览器在 mousedown 上默认把焦点交给
 *  textarea，焦点在里面时 Ctrl+C/V/X/A 全归浏览器自己，节点就再也剪不动了。进编辑是双击 */
function nodeText(node: CanvasNode, hooks: NodeHooks): HTMLElement {
  const box = el("textarea", {
    class: "ns-canvas-node-textarea",
    attrs: { placeholder: t("写提示词"), spellcheck: "false" },
    on: {
      mousedown: (e) => { if (document.activeElement !== e.target) e.preventDefault(); },
      input: (e) => hooks.onText(node, (e.target as HTMLTextAreaElement).value),
    },
  }) as HTMLTextAreaElement;
  box.value = nodeContent(node);
  return box;
}

/** 卡上那一行状态（RUN_LABELS 里的取值走 genStatusText）：出图与编辑数的是张数；
 *  失败那一条把后端给的原因留在行上并挂红 */
function statusRow(node: CanvasNode, hooks: NodeHooks): HTMLElement {
  const kind = runKind(node);
  const labels = kind ? RUN_LABELS[kind] : null;
  const st = hooks.genState(node) || { status: "", done: 0, total: 0 };
  const failed = st.status === "failed";
  return el("div", {
    class: "ns-canvas-gen-status" + (failed ? " ns-canvas-gen-fail" : ""),
    text: labels ? genStatusText(labels, st.status, st) : "",
  });
}

/** 状态行的局部更新（进度每来一格走这一条）：整层重画会把节点里的胶囊焦点与滚动位置全扫掉，
 *  参考端 gen-controls.js 钉的就是这一条 —— 节点不在层里（切走了）给 false，调用方去整层重画 */
export function paintGenStatus(
  nodeEl: HTMLElement | null | undefined, node: CanvasNode, hooks: NodeHooks,
): boolean {
  const box = nodeEl?.querySelector(".ns-canvas-gen-status") as HTMLElement | null;
  if (!nodeEl || !box) return false;
  const kind = runKind(node);
  const labels = kind ? RUN_LABELS[kind] : null;
  const st = hooks.genState(node) || { status: "", done: 0, total: 0 };
  const failed = st.status === "failed";
  box.classList.toggle("ns-canvas-gen-fail", failed);
  box.textContent = labels ? genStatusText(labels, st.status, st) : "";
  nodeEl.classList.toggle("ns-canvas-node-run", st.status === "queued" || st.status === "running");
  return true;
}

/** 出处两枚只铺在产物节点上：图片 / 视频落点 / 视频输入 —— request 内嵌在产物自己的
 *  元数据里（sidecar 已退役），读不读得回由宿主路由显式说，不在这一层猜。 */
const PROVENANCE_BAR = new Set(["image", "video", "video_in"]);
// 续接只认视频类节点（图片续不了；音频输入不在链上）
const CONTINUE_BAR = new Set(["video", "video_in"]);

/** 附加操作栏：停用 / 复制 / 删除每类节点都有一枚，图片节点多一枚主图钮（整片只留一枚），
 *  没填上图的多一枚「选图」。这一排默认不出现，该节点被选中时才浮在节点上沿外头。
 *  栏首那一枚是固定抓手：整张铺满播控的视频卡上没有按得中的空白，每一张卡都从这一枚起手拖 */
function nodeBar(node: CanvasNode, desc: ReturnType<typeof faceFor>, hooks: NodeHooks): HTMLElement {
  const off = isDisabled(node);
  const drag = el("span", {
    class: "ns-canvas-node-drag",
    attrs: { title: t("拖动这张节点"), "aria-label": t("拖动这张节点") },
  });
  setIcon(drag, "move");
  const kids: HTMLElement[] = [drag, off
    ? nodeAct("enable", t("启用"), "check", () => hooks.onToggleDisabled(node), t("启用这一张：出片与整列出片都会跑它"))
    : nodeAct("disable", t("停用"), "ban", () => hooks.onToggleDisabled(node), t("停用这一张：出片与整列出片都跳过它"))];
  if (off) kids[1].classList.add("ns-canvas-node-act-on");
  // 栏里多出来的那一枚看注册表里那一行：图片节点是主图 + 取图，视频 / 音频输入节点是取素材，提示词节点是提示词库
  if (desc.bar === "hero") {
    const heroLabel = metaStr(node, "hero") ? t("取消主图") : t("设为主图");
    const hero = nodeAct("hero", heroLabel, "circle-check", () => hooks.onHero(node), heroLabel);
    if (metaStr(node, "hero")) hero.classList.add("ns-canvas-node-act-on");
    kids.push(hero);
    kids.push(nodePick(node, hooks, nodePath(node) || nodeImages(node).length ? t("换图") : t("选图"), "image"));
  }
  if (desc.bar === "media") {
    kids.push(nodePick(node, hooks, nodePath(node) ? t("换素材") : t("取用素材"),
      node.type === "audio_in" ? "volume" : "film"));
  }
  if (desc.bar === "prompt") {
    // 这一枚开的是绘画页同一扇提示词浮层：点一行把整段全文填进正文框
    const prompt = el("button", {
      class: "ns-canvas-node-pick",
      attrs: { type: "button", title: t("从提示词库挑一条填进输入框"), "aria-label": t("提示词"), "data-node-act": "prompt" },
      on: { click: () => hooks.onPickPrompt(node, prompt) },
    });
    setIconLabel(prompt, "list", t("提示词"));
    kids.push(prompt);
  }
  // 出处两枚：有文件落着的产物节点才铺 —— 主图位优先（运行落点的图片节点只有 images），
  // 再退 path。看的是内容不是户口：哪个根里的 png/mp4 都铺，读不读得回由路由显式说
  if (PROVENANCE_BAR.has(node.type) && (heroOf(node) || nodePath(node))) {
    kids.push(nodeAct("view-request", t("查看 request"), "eye",
      () => hooks.onViewRequest(node), t("查看产物内嵌的 request")));
    kids.push(nodeAct("reuse-request", t("复用参数"), "sliders",
      () => hooks.onReuseRequest(node), t("落一台按这份 request 预填的生成节点")));
  }
  // 续接：有文件落着的视频类节点才铺 —— 落一台接着这一段的视频生成节点，画布上就地生成
  if (CONTINUE_BAR.has(node.type) && (heroOf(node) || nodePath(node))) {
    kids.push(nodeAct("continue", t("续接此段"), "plug",
      () => hooks.onContinue(node), t("落一台接着这一段的视频生成节点，在画布上就地生成")));
  }
  kids.push(nodeAct("copy", t("复制"), "copy", () => hooks.onCopy(node), t("复制节点")));
  kids.push(nodeAct("delete", t("删除"), "trash", () => hooks.onDelete(node), t("删除节点")));
  // 扩展节点登记了运行腿的那一枚：文案扩展自己给，缺省落「运行」；按下去走页面的 runCustom
  const extSpec = extNodeFor(node.type);
  if (extSpec?.run) {
    const label = extSpec.runLabel || t("运行");
    kids.push(nodeAct("run-ext", label, "play", () => hooks.runCustom?.(node), label));
  }
  return el("div", { class: "ns-canvas-node-bar" }, kids);
}

/** 栏上那一枚取素材：开素材库（按这一类节点只收图 / 视频 / 音频中的一类），取到的那一份填进这一张节点 */
function nodePick(node: CanvasNode, hooks: NodeHooks, label: string, iconName: string): HTMLElement {
  const pick = el("button", {
    class: "ns-canvas-node-pick",
    attrs: { type: "button", title: label, "aria-label": label, "data-node-act": "pick" },
    on: { click: () => hooks.onPick(node) },
  });
  setIconLabel(pick, iconName, label);
  return pick;
}

function nodeAct(name: string, label: string, iconName: string, onclick: () => void, title = label): HTMLElement {
  const btn = el("button", {
    class: "ns-canvas-node-act",
    attrs: { type: "button", title, "aria-label": label, "data-node-act": name },
    on: { click: () => onclick() },
  });
  setIcon(btn, iconName);
  return btn;
}

/** 整层节点重画：拖动与缩放不走这一条（走 applyNodeGeometry），换画布、增删节点才走 */
export function renderNodes(
  nodeLayer: HTMLElement, nodes: CanvasNode[], hooks: NodeHooks, selected: Set<string>,
): void {
  const els = nodes.map((node) => nodeElement(node, hooks));
  nodeLayer.replaceChildren(...els);
  // 几何要在元素挂上世界层之后再落：nodeElement 里查不到还没挂上的元素
  for (const node of nodes) applyNodeGeometry(nodeLayer, node);
  paintSelection(nodeLayer, selected);
}

/** 一个节点的位置与尺寸落到元素上：拖动与缩放每帧走这一条，不重建节点 */
export function applyNodeGeometry(nodeLayer: HTMLElement, node: CanvasNode): void {
  const nodeEl = nodeLayer.querySelector<HTMLElement>(`[data-node-id="${cssEscape(node.id)}"]`);
  if (!nodeEl) return;
  nodeEl.style.left = `${node.position.x}px`;
  nodeEl.style.top = `${node.position.y}px`;
  nodeEl.style.width = `${node.width}px`;
  nodeEl.style.height = `${node.height}px`;
}

/** 选中描边：节点一层 class（换选中与删完东西之后都要重扫一遍） */
export function paintSelection(nodeLayer: HTMLElement, selected: Set<string>): void {
  for (const nodeEl of Array.from(nodeLayer.children) as HTMLElement[]) {
    nodeEl.classList.toggle("ns-canvas-node-on", selected.has(nodeEl.dataset.nodeId || ""));
  }
}

function cssEscape(value: string): string {
  return window.CSS?.escape ? window.CSS.escape(value) : String(value).replace(/["\\]/g, "\\$&");
}

