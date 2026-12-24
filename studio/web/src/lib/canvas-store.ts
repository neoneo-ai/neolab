/**
 * canvas-store.ts — 画布数据层（源 studio/web/studio/pages/canvas/{store,node-types,history}.js 移植）。
 *
 * 纯逻辑：不碰 DOM、不读 location，判据能在 Node 里跑（test:js 编译清单里就有这一件）。
 * 节点规格表、建节点 / 复制、读写盘归一化、撤销重做、上限判定全从这一层出。
 *
 * 落盘形状与后端 app/neostudio/canvas.py 逐位对齐：`_clean_node` 只认
 * `id / type / title / position / width / height / metadata` 七个键，节点自己的参数
 * 全装在 `metadata` 里整份透传 —— 前端把参数摊平在节点顶层就是落盘即丢。
 * 缺字段回默认、未知键整份忽略；上限 400 节点 / 800 连线（canvas.py:30-31 同一组数）。
 *
 * 一处刻意的偏离：源端 readCanvas 把认不出的 type 改写成 `text`，存回去类型就丢了。
 * 目标端按迁移计划第 183-184 行 —— **type 原样保留**，渲染层按注册表回落正文面。
 * 后端 canvas.py:65-66 的注释要的是同一件事：旧版画布里的 enhance / reverse / storyboard
 * 不能因为新版页面还没实现就被抹平。
 */
import { t, tf } from "./i18n";
import { splitAssetId } from "./gallery-layout";
import { type GenParamSeed } from "./gen-params";
import { MAX_SCALE, MIN_SCALE } from "./canvas-geometry";
import type { ConnectionRow, Vec } from "./canvas-geometry";
import type { StoryboardShot } from "./storyboard";

/** 后端认的节点类型全集（canvas.py 的 _KNOWN_TYPES 同口径）。M10 只实现前七类的面；
 *  enhance / reverse 两类的运行链要等 M11 的 app/neostudio/llm.py，storyboard 的运行链已落地
 *  （走 /studio/llm/stream 散文档档），recipe 的配方弹窗要等 M12 ——
 *  读进来照原样存、页面上回落正文面，不铺只会报错的按钮。 */
export const CANVAS_NODE_TYPES = [
  "text", "image", "gen", "video", "video_in", "audio_in", "recipe", "edit",
  "enhance", "reverse", "storyboard",
] as const;

export type CanvasNodeType = (typeof CANVAS_NODE_TYPES)[number];

/** 节点自己的参数（整份进 metadata、整份落盘）：键名沿用源端 snake_case，
 *  旧版页面写的画布文件直接打得开 */
export interface CanvasNodeMeta {
  /** 节点标题（源端 createCanvasNode 认这一位；节点顶层的 title 才是落盘真值） */
  title?: string;
  /** 正文（提示词节点与回落面的内容） */
  content?: string;
  /** 素材类型：image / video / audio */
  kind?: string;
  /** 素材坐标：输入根相对名（studio.canvasUpload 交回的那一个 filename） */
  path?: string;
  subfolder?: string;
  /** 图片节点已生成的那一批（输入根相对名） */
  images?: string[];
  /** 图片节点当主图的那一张 */
  hero?: string;
  /** 停用：生成链取上游时跳过它 */
  disabled?: boolean;
  /** 生成节点的家族（空 = 该链第一个可用家族） */
  family?: string;
  /** 生成节点自己的提示词（空 = 取连过来的提示词节点） */
  prompt?: string;
  /** 一次出几张 */
  count?: number;
  /** 出片时长（秒） */
  duration?: number;
  width?: number;
  height?: number;
  seed?: number;
  steps?: number;
  cfg?: number;
  /** 出片帧率（帧数按家族帧网格从时长算出来） */
  fps?: number;
  /** 这一发的自定参数整份（与生成页的共用参数胶囊同一形状，键表见 lib/gen-params.ts 的 GenParamSeed）：
   *  空 = 跟家族出厂与全局默认。画布节点改了任何一格参数就写这一份，随画布落盘、复制节点跟着走。
   *  后端 `_clean_node` 把 metadata 整份透传，这一位不需要后端配合。 */
  params?: Record<string, unknown>;
  /** continuation 链源（记录 id）：「续接此段」落出来的生成节点带着它，运行时进
   *  payload 的 continue_from（引擎解析记录、校验几何/身份/链时钟）；空 = 常规作业 */
  cont?: string;
  /** 续接源的人话标签（产出这一段的提示词）：卡面「续接自」chip 摆它，记录 id 不上屏 */
  contLabel?: string;
  /** 图片节点放开比例缩放（源 metadata.freeResize）：默认锁比例 */
  freeResize?: boolean;
  /** 配方名与段序号（0 基，与后端 payload 同一口径） */
  recipe?: string;
  segment?: number;
  /** 故事板节点的镜头表（整份随画布落盘）：行是镜头表契约（lib/storyboard.ts） */
  shots?: StoryboardShot[];
  /** 镜头表的模型原文：解析失败取证 + 原文视图 */
  shotsRaw?: string;
}

/** 节点形状 = 后端 `_clean_node` 认的那七个键，一个不多一个不少 */
export interface CanvasNode {
  id: string;
  type: string;
  title: string;
  position: Vec;
  width: number;
  height: number;
  metadata: CanvasNodeMeta;
}

export interface CanvasState {
  id: string;
  title: string;
  nodes: CanvasNode[];
  connections: ConnectionRow[];
  viewport: { x: number; y: number; k: number };
  backgroundMode: string;
}

/** 背景三挡（canvas.py:38 的 BACKGROUND_MODES 同序） */
export const BACKGROUND_MODES = ["dots", "lines", "blank"];
export const DEFAULT_BACKGROUND = "dots";

/** 画布上限（后端 canvas.py:30-31 同一组数）：后端在写入那一层 [:MAX] 截掉超出部分，
 *  前端在落盘前就说清楚，不留半份在盘上 */
export const MAX_NODES = 400;
export const MAX_CONNECTIONS = 800;
export const TITLE_MAX = 120;
/** 撤销栈深度（源端同值）：只记节点与连线，视口与背景不进栈 */
export const HISTORY_MAX = 60;
/** 复制节点的错位（源端同值）：叠在原节点右下，一眼看出是两份 */
export const DUPLICATE_OFFSET = 36;
/** 图片节点按原图比例落位时短边的下限：比这更窄/更矮的卡就点不动了 */
const IMAGE_FIT_MIN_SIDE = 120;

/* ---- metadata 取值：一律带兜底，旧画布缺键不炸 ---- */
export const metaStr = (node: CanvasNode, key: keyof CanvasNodeMeta, def = ""): string => {
  const v = node.metadata[key];
  return typeof v === "string" ? v : def;
};
export const metaNum = (node: CanvasNode, key: keyof CanvasNodeMeta, def = 0): number => {
  const v = node.metadata[key];
  return typeof v === "number" && Number.isFinite(v) ? v : def;
};
export const metaBool = (node: CanvasNode, key: keyof CanvasNodeMeta, def = false): boolean => {
  const v = node.metadata[key];
  return typeof v === "boolean" ? v : def;
};
export const metaList = (node: CanvasNode, key: keyof CanvasNodeMeta): string[] => {
  const v = node.metadata[key];
  return Array.isArray(v) ? v.filter((item): item is string => typeof item === "string") : [];
};

/** 停用位（源 metadata.disabled）：运行链取上游时跳过它，卡面出「已停用」徽标 */
export const isDisabled = (node: CanvasNode): boolean => metaBool(node, "disabled");
/** 素材坐标（输入根相对名）：图片 / 视频 / 音频输入节点的那一张 */
export const nodePath = (node: CanvasNode): string => metaStr(node, "path");
/** 图片节点已生成的那一批 */
export const nodeImages = (node: CanvasNode): string[] => metaList(node, "images");
/** 主图：钉过用钉的那一张，没钉过用第一批里的第一张 */
export const heroOf = (node: CanvasNode): string => metaStr(node, "hero") || nodeImages(node)[0] || "";
/** 正文：提示词节点与回落面的内容 */
export const nodeContent = (node: CanvasNode): string => metaStr(node, "content");

/* ============ 素材坐标 ↔ 磁盘路径（节点里存坐标，预览与引擎各要一份） ============ */

/** 一棵素材根（`studio.mediaRoots()` 的 `{id, path}` 两键）：坐标换磁盘路径、磁盘路径认根都吃这一份 */
export interface CanvasAssetRoot {
  id: string;
  dir: string;
}

/** 盘上路径统一成小写 posix 再比对：Windows 反斜杠、大小写与结尾斜杠都不算差异 */
function flatPath(raw: string): string {
  return (raw || "").replace(/\\/g, "/").replace(/\/{2,}/g, "/").replace(/\/+$/, "").toLowerCase();
}

/** 坐标的显示名：卡面 alt 与音频那一行只留最后一段，不把整条路径摊在节点上 */
export function assetBaseName(raw: string): string {
  const parts = (raw || "").replace(/\\/g, "/").split("/");
  return parts[parts.length - 1] || "";
}

/** 命中最深的那一棵根（嵌套根认最里面的那一棵：`data/output/2026` 归 output 不归 data） */
function deepestRoot(raw: string, roots: CanvasAssetRoot[]): CanvasAssetRoot | null {
  const flat = flatPath(raw);
  let best: CanvasAssetRoot | null = null;
  for (const root of roots) {
    const dir = flatPath(root.dir);
    if (!dir) continue;
    if (flat !== dir && !flat.startsWith(`${dir}/`)) continue;
    if (!best || dir.length > flatPath(best.dir).length) best = root;
  }
  return best;
}

/**
 * 素材坐标归一（预览用）：节点里存的任何东西换成媒体 id（`<根名>/<相对路径>`）。
 * 三种来路都要认：
 *   1) 新版页面写的坐标（`input/x.png` / `output/2026/x.png` / `d-1a2b3c4d5e/x.png`）原样通过
 *      —— 形状闸就是素材库那一条 `splitAssetId`，与后端 `parse_id` 同口径；
 *   2) 素材库交回来的绝对路径与旧版画布文件里存的绝对路径（`D:\...\data\input\x.png`）
 *      按根目录前缀换回坐标 —— 旧画布不坏、换机器不烂，全在这一条；
 *   3) 只有个裸文件名（`x.png`）：拖放落点落的就是输入根，按输入根算。
 * 认不出的给空串：卡面落「读不到」占位，不给浏览器拼一条必破的直链。
 */
export function resolveAssetId(raw: string, roots: CanvasAssetRoot[]): string {
  const value = (raw || "").trim();
  if (!value) return "";
  const slash = value.replace(/\\/g, "/");
  if (splitAssetId(slash)) return slash;
  const hit = deepestRoot(slash, roots);
  if (hit) return `${hit.id}/${flatPath(slash).slice(flatPath(hit.dir).length + 1)}`;
  if (!slash.includes("/")) return `input/${slash}`;
  return "";
}

/** 磁盘路径（引擎用）：`docs/engine_gaps.md` 第 17 行写明 `refs` / `ref_images` 只吃磁盘路径。
 *  坐标与绝对路径都换成根目录里那一条真文件；认不出根给空串，由运行侧自己拦。 */
export function resolveDiskPath(raw: string, roots: CanvasAssetRoot[]): string {
  const id = resolveAssetId(raw, roots);
  if (!id) return "";
  const root = roots.find((r) => r.id === splitAssetId(id)?.[0]);
  if (!root) return "";
  const rel = id.slice(root.id.length + 1);
  const sep = root.dir.includes("\\") ? "\\" : "/";
  const base = root.dir.replace(/[\\/]+$/, "");
  return rel ? `${base}${sep}${rel.split("/").join(sep)}` : base;
}

/* ============ 节点类型注册表（源 node-types.js：一类型一行，卡面 / 附加栏 / 闸门 / 菜单全读这张表） ============ */

/** 卡面内容走哪一个渲染器（nodes.js 按这一位分派）：
 *  正文框 / 图位 / 视频位 / 音频位 / 出图卡 / 编辑卡 / 车厢 / LLM 卡 / 故事板 / 扩展自定义面 */
export type NodeBody = "text" | "image" | "video" | "audio" | "gen" | "edit" | "car" | "llm" | "storyboard" | "custom";
/** 附加操作栏多出来的那一枚：hero = 设主图；prompt = 选提示词；media = 从素材库取；null = 只有公共那几枚 */
export type NodeBar = "hero" | "prompt" | "media" | null;
/** 菜单里的三大类（源 ADD_GROUPS：音频输入与「添加配方」进的都是出片那一路） */
export type NodeGroup = "text" | "image" | "video";

export interface NodeSpec {
  type: CanvasNodeType;
  /** 建节点与读盘兜底的默认标题 */
  title: string;
  /** 默认框：节点按素材自己的比例落位且永不超出默认框（fitImageSize） */
  w: number;
  h: number;
  /** 卡面 class 的后缀：styles.css 里 .ns-canvas-node--<css> */
  css: string;
  body: NodeBody;
  bar: NodeBar;
  /** 这一发说的话（RUN_LABELS 里的键）：没有这一位 = 卡上没有运行钮 */
  run?: string;
  /** 卡上带一块正文框、双击进编辑：手势层照这一位认，不在页面里写类型名单 */
  bodyText?: boolean;
  /** 出现在「加节点」菜单里吗：recipe 要等 M12 配方页、三类 LLM 链要等 M11 的 llm.py，都不铺按钮 */
  menu: boolean;
}

export const NODE_TYPES: Record<string, NodeSpec> = {
  image: { type: "image", title: t("图片"), w: 340, h: 360, css: "image", body: "image", bar: "hero", menu: true },
  text: { type: "text", title: t("提示词"), w: 340, h: 240, css: "text", body: "text", bar: "prompt", bodyText: true, menu: true },
  // 生成卡两行控件（家族一行 + 尺寸 / 时长 / 参数 / 运行一行）+ 状态行 + 主模型摘要：默认框照这一叠铺
  gen: { type: "gen", title: t("图像生成"), w: 330, h: 262, css: "gen", body: "gen", bar: null, run: "image", menu: true },
  edit: { type: "edit", title: t("图像编辑"), w: 330, h: 262, css: "gen", body: "edit", bar: null, run: "edit", menu: true },
  // 表里 type = "video" 那一类是成片的落点（菜单里没有它，菜单那一行落的是图像生成节点的视频档）
  video: { type: "video", title: t("视频"), w: 340, h: 240, css: "video", body: "video", bar: null, menu: false },
  video_in: { type: "video_in", title: t("视频输入"), w: 340, h: 360, css: "video", body: "video", bar: "media", menu: true },
  audio_in: { type: "audio_in", title: t("音频输入"), w: 340, h: 104, css: "audio", body: "audio", bar: "media", menu: true },
  recipe: { type: "recipe", title: t("车厢"), w: 360, h: 176, css: "recipe", body: "car", bar: null, run: "car", bodyText: true, menu: false },
  enhance: { type: "enhance", title: t("文本增强"), w: 320, h: 168, css: "fallback", body: "llm", bar: null, run: "enhance", menu: false },
  reverse: { type: "reverse", title: t("图片反推"), w: 320, h: 168, css: "fallback", body: "llm", bar: null, run: "reverse", menu: false },
  storyboard: { type: "storyboard", title: t("故事板"), w: 360, h: 480, css: "storyboard", body: "storyboard", bar: null, run: "storyboard", bodyText: true, menu: true },
};

/** 认不出的类型（后端不拦的自定义 type）一律回落正文面：内容看得见、type 存回去不丢。
 *  扩展登记过的那一型走覆盖层那一份（与内置同形，多 render / run 两枚函数位）。 */
export type ResolvedNodeSpec = NodeSpec & {
  render?: (node: CanvasNode, hooks: any) => HTMLElement;
  run?: ((node: CanvasNode, hooks: any) => unknown) | string;
};

export function faceFor(type: string): ResolvedNodeSpec {
  return (NODE_TYPES[type] as ResolvedNodeSpec) || extNodeFor(type) || (NODE_TYPES.text as ResolvedNodeSpec);
}

/* ============ 扩展节点登记（覆盖层，与 registry 的 EXT_CARDS 同一手法） ============
 * 扩展模块默认导出这一叠登记；静态表不动，卡面 / 菜单 / 建节点默认框读合成结果。
 * 撞内置 / 撞别扩展的 type 拒那一条（同工具撞名口径），其余照挂。 */
export interface ExtNodeSpec {
  type: string;
  title: string;
  w: number;
  h: number;
  css: string;
  body: NodeBody;
  bar: NodeBar;
  menu: boolean;
  group: NodeGroup;
  bodyText?: boolean;
  /** 附加栏运行钮的文案（扩展自己给；缺省落 t("运行")） */
  runLabel?: string;
  /** body === "custom" 的卡面渲染器（必填）；签名从松 —— 扩展是 JS，studio 这侧只认有函数 */
  render?: (node: CanvasNode, hooks: any) => HTMLElement;
  /** 可选运行腿：附加操作栏的运行钮按下去走它 */
  run?: (node: CanvasNode, hooks: any) => unknown;
  /** 登记来源（扩展 id）：卸载按它整批摘 */
  extId: string;
}

const EXT_NODE_TYPES: Record<string, ExtNodeSpec> = {};

export function extNodeFor(type: string): ExtNodeSpec | undefined {
  return EXT_NODE_TYPES[type];
}

/** 登记一批扩展节点：返回 { added, rejected } 明账（页面侧 console 上账，不静默）。 */
export function registerExtNodeTypes(rows: unknown[], extId: string): { added: string[]; rejected: string[] } {
  const added: string[] = [];
  const rejected: string[] = [];
  if (!Array.isArray(rows)) {
    rejected.push("module default export is not an array");
    return { added, rejected };
  }
  for (const row of rows) {
    if (row === null || typeof row !== "object" || Array.isArray(row)) {
      rejected.push("entry is not an object");
      continue;
    }
    const r = row as Record<string, unknown>;
    const type = String(r.type ?? "");
    if (!/^[a-z][a-z0-9-]{1,31}$/.test(type)) {
      rejected.push(`bad type: ${type || "(empty)"}`);
      continue;
    }
    if (NODE_TYPES[type]) {
      rejected.push(`type taken by builtin: ${type}`);
      continue;
    }
    if (EXT_NODE_TYPES[type]) {
      rejected.push(`type taken by another extension: ${type}`);
      continue;
    }
    if ((r.body === undefined || r.body === "custom") && typeof r.render !== "function") {
      rejected.push(`${type}: body custom requires render()`);
      continue;
    }
    EXT_NODE_TYPES[type] = {
      type,
      title: String(r.title ?? type),
      w: Number(r.w) > 0 ? Number(r.w) : 340,
      h: Number(r.h) > 0 ? Number(r.h) : 240,
      css: String(r.css ?? "fallback"),
      body: (typeof r.body === "string" ? r.body : "custom") as NodeBody,
      bar: r.bar === "hero" || r.bar === "prompt" || r.bar === "media" ? r.bar : null,
      menu: r.menu === true,
      group: r.group === "text" || r.group === "image" || r.group === "video" ? r.group : "image",
      ...(r.bodyText === true ? { bodyText: true } : {}),
      ...(typeof r.runLabel === "string" ? { runLabel: r.runLabel } : {}),
      ...(typeof r.render === "function" ? { render: r.render as ExtNodeSpec["render"] } : {}),
      ...(typeof r.run === "function" ? { run: r.run as ExtNodeSpec["run"] } : {}),
      extId,
    };
    added.push(type);
  }
  return { added, rejected };
}

/** 卸载 / 重载时整批摘（按扩展 id）：画布里那一型的节点回落正文面，不空屏。 */
export function clearExtNodeTypes(extId?: string): void {
  for (const key of Object.keys(EXT_NODE_TYPES)) {
    if (extId === undefined || EXT_NODE_TYPES[key].extId === extId) delete EXT_NODE_TYPES[key];
  }
}

/** 「加节点」菜单读的那一份：静态表 + 扩展覆盖层 —— page.ts 不写第二张表。 */
export function menuRows(): AddRow[] {
  const ext: AddRow[] = Object.values(EXT_NODE_TYPES)
    .filter((spec) => spec.menu)
    .map((spec) => ({
      key: `ext:${spec.extId}:${spec.type}`,
      label: spec.title,
      type: spec.type as CanvasNodeType,
      group: spec.group,
      icon: "sparkles",
    }));
  return [...ADD_MENU, ...ext];
}

/** store 建节点与读盘兜底用的那一份规格（源 NODE_SPECS 同形状） */
export const NODE_SPECS: Record<string, { width: number; height: number; title: string }> =
  Object.fromEntries(Object.entries(NODE_TYPES)
    .map(([type, d]) => [type, { width: d.w, height: d.h, title: d.title }]));

/** 「加节点」菜单的一行 */
export interface AddRow {
  key: string;
  label: string;
  /** 这一行落哪一类节点：加视频生成节点落的是图像生成节点的视频档 */
  type: CanvasNodeType;
  group: NodeGroup;
  icon: string;
  /** 建节点时写死的默认 metadata */
  defaults?: CanvasNodeMeta;
  /** 菜单里不落一张空节点的那两发：加图片开素材库（配方弹窗要等 M12） */
  act?: "material";
  /** 素材库只收这一类 */
  accept?: "image" | "video" | "audio";
}

export const ADD_GROUPS: { key: NodeGroup; label: string }[] = [
  { key: "text", label: t("文字") },
  { key: "image", label: t("图像") },
  { key: "video", label: t("视频") },
];

export const ADD_MENU: AddRow[] = [
  { key: "text", label: t("加提示词"), type: "text", group: "text", icon: "list" },
  { key: "storyboard", label: t("加故事板节点"), type: "storyboard", group: "text", icon: "list" },
  { key: "image", label: t("加图片"), type: "image", group: "image", icon: "image", act: "material", accept: "image" },
  { key: "gen", label: t("加图像生成节点"), type: "gen", group: "image", icon: "sparkles" },
  { key: "edit", label: t("加图像编辑节点"), type: "edit", group: "image", icon: "pencil" },
  { key: "video_gen", label: t("加视频生成节点"), type: "gen", group: "video", icon: "film", defaults: { kind: "video" } },
  { key: "video_in", label: t("加视频输入"), type: "video_in", group: "video", icon: "film", act: "material", accept: "video" },
  { key: "audio_in", label: t("加音频输入"), type: "audio_in", group: "video", icon: "volume", act: "material", accept: "audio" },
];


/** 卡上那一发说的话（源 RUN_LABELS）：运行钮、悬停提示与状态行的取值。
 *  M10 有出图 / 出片 / 编辑三条链，故事板那条（LLM 镜头表）后补；
 *  enhance / reverse / car 三条要等 M11 与 M12 */
export interface RunLabel {
  btn: string; tip: string; queued: string; running: string; progress: string;
  fail: string; failToast: string; done: string; cancelled: string;
  fell: string; offline: string;
  /** 结果写进哪一类节点（写回读这一位，链模块里不各写一份类型名） */
  out: string;
  /** 这一发要的能力位与缺了要说的话 */
  cap: string;
  gateNote: string;
}

export const RUN_LABELS: Record<string, RunLabel> = {
  image: {
    btn: t("出图"), tip: t("提交这一发生图任务"), queued: t("排队中"), running: t("生成中"),
    progress: t("生成中 {done}/{total}"), fail: t("出图失败"), failToast: t("出图失败"),
    done: t("已出图 {n} 张"), cancelled: t("已取消出图"), fell: t("图已存进 Output 目录"),
    offline: t("出图需要 ComfyUI 执行队列"), out: "image", cap: "image",
    gateNote: t("出图需要 ComfyUI 执行队列：点顶栏 ComfyUI 胶囊启动，好了再按一次"),
  },
  video: {
    btn: t("生成视频"), tip: t("提交这一发生成视频任务"), queued: t("排队中"), running: t("生成中"),
    progress: t("生成中 {done}/{total}"), fail: t("出片失败"), failToast: t("出片失败"),
    done: t("已出片"), cancelled: t("已取消出片"), fell: t("视频已存进 Output 目录"),
    offline: t("生成视频需要 ComfyUI 执行队列"), out: "video", cap: "video",
    gateNote: t("生成视频需要 ComfyUI 执行队列：点顶栏 ComfyUI 胶囊启动，好了再按一次"),
  },
  edit: {
    btn: t("编辑"), tip: t("提交这一发图像编辑任务"), queued: t("排队中"), running: t("生成中"),
    progress: t("生成中 {done}/{total}"), fail: t("编辑失败"), failToast: t("编辑失败"),
    done: t("已出图 {n} 张"), cancelled: t("已取消编辑"), fell: t("图已存进 Output 目录"),
    offline: t("图像编辑需要 ComfyUI 执行队列"), out: "image", cap: "image",
    gateNote: t("图像编辑需要 ComfyUI 执行队列：点顶栏 ComfyUI 胶囊启动，好了再按一次"),
  },
  storyboard: {
    btn: t("故事板"), tip: t("把想法拆成镜头表"), queued: t("排队中"), running: t("拆解中"),
    progress: t("拆解中"), fail: t("镜头表拆解失败"), failToast: t("镜头表拆解失败"),
    done: t("已出 {n} 镜"), cancelled: t("已取消"), fell: t("镜头表已写进节点"),
    out: "storyboard", cap: "llm",
    offline: t("故事板要 LLM 密钥"),
    gateNote: t("故事板要 LLM 密钥：设置 → 模型（LLM）填接口地址与密钥"),
  },
};

/** 链还没做的三条（M11 的 llm.py 与 M12 的配方页）：卡面上说清去哪儿建，不铺运行钮 */
export const UNIMPLEMENTED_RUNS: Record<string, string> = {
  enhance: t("文本增强要等 LLM 链（M11）"),
  reverse: t("图片反推要等 LLM 链（M11）"),
  car: t("车厢要等配方页（M12）"),
};

/** 这一发跑哪条链：生成节点按 metadata.kind 分档（视频档走出片），编辑节点走编辑链，
 *  故事板节点走 storyboard（LLM 镜头表，llmStream 不进生图生片口）；
 *  成片落点（video）、输入节点、车厢与增强 / 反推回 null —— 卡上没有运行钮 */
export function runKind(node: CanvasNode): string | null {
  const spec = NODE_TYPES[node.type];
  if (!spec || !spec.run) return null;
  if (node.type === "gen") return metaStr(node, "kind") === "video" ? "video" : "image";
  if (node.type === "edit") return "edit";
  if (node.type === "storyboard") return "storyboard";
  return null;
}

/** 运行钮该不该出现：链没做的（enhance / reverse / car）一律不铺按钮 */
export function canRun(node: CanvasNode): boolean {
  return runKind(node) !== null;
}

/** 运行钮文案：出图节点按档改口（视频档说「生成视频」） */
export function runLabelFor(node: CanvasNode): string {
  const kind = runKind(node);
  return kind ? RUN_LABELS[kind].btn : "";
}

/** 卡面状态行的那一句话（源 gen-state.js 的取值）：排队 / 生成中带进度 / 已出几张 / 失败原因 / 已取消。
 *  进度每来一格只改这一行文字 —— 整层重画会把节点里的控件焦点全扫掉（参考端 gen-controls.js 同一判据）。
 *  RUN_LABELS 里那两份模板用的是具名占位（{done} / {total} / {n}），tf 只认 {0} 那形，这里自己填。 */
export function genStatusText(
  labels: RunLabel,
  status: string,
  st: { done: number; total: number; error?: string },
): string {
  const fill = (tpl: string): string => tpl
    .replace(/\{n\}/g, String(st.done))
    .replace(/\{done\}/g, String(st.done))
    .replace(/\{total\}/g, String(st.total));
  if (status === "queued") return labels.queued;
  if (status === "running") return st.total > 0 ? fill(labels.progress) : labels.running;
  if (status === "succeeded") return fill(labels.done);
  if (status === "failed") return st.error || labels.fail;
  if (status === "cancelled") return st.error || labels.cancelled;
  return "";
}

/** 生成节点存着的这一发（共用参数胶囊的还原输入）：metadata.params 整份 + 旧的散字段兜底。
 *  旧画布文件里只有 family / width / height / steps / cfg / seed / fps / duration 那几位散字段 ——
 *  认这一份就够，节点第一次改参数时才写整份 params。 */
export function nodeParams(node: CanvasNode): GenParamSeed {
  const video = runKind(node) === "video";
  const raw = (node.metadata.params && typeof node.metadata.params === "object" ? node.metadata.params : {}) as Record<string, unknown>;
  const num = (key: string, def: number): number =>
    (typeof raw[key] === "number" && Number.isFinite(raw[key]) ? raw[key] as number : def);
  const str = (key: string, def: string): string => (typeof raw[key] === "string" ? raw[key] as string : def);
  const bool = (key: string, def: boolean): boolean => (typeof raw[key] === "boolean" ? raw[key] as boolean : def);
  /* 取值口径：节点顶层的散字段优先（卡面摘要、旧版页面与运行侧都读那几位，writeParams 会把
     家族与尺寸镜像回去），params 整份次之。
     没存过的格一律留空：出厂档住在家族声明里（少步蒸馏档 8 步、出片短边 768、shift / 锚点噪声各家
     自己的值），这一件替家族填默认就是把出厂档顶掉 —— 新建的生成节点一上来 25 步 / 1024² 就是这么来的。 */
  const pos = (key: string): number | undefined => {
    const top = metaNum(node, key as keyof CanvasNodeMeta, 0);
    if (top > 0) return top;
    const v = raw[key];
    return (typeof v === "number" && Number.isFinite(v) && v > 0) ? v as number : undefined;
  };
  const out: GenParamSeed = {
    family: metaStr(node, "family") || str("family", ""),
    seed: Math.max(0, metaNum(node, "seed", num("seed", 0))),
    sampler: str("sampler", "euler"),
    scheduler: str("scheduler", "simple"),
    negative: str("negative", ""),
  };
  const w = pos("width");
  if (w) out.width = w;
  const h = pos("height");
  if (h) out.height = h;
  const st = pos("steps");
  if (st) out.steps = st;
  const cf = pos("cfg");
  if (cf) out.cfg = cf;
  const sh = pos("shift");
  if (sh) out.shift = sh;
  const quant = str("quant", "");
  if (quant) out.quant = quant;
  const models = (raw.models && typeof raw.models === "object" ? raw.models : null) as Record<string, string> | null;
  if (models) out.models = models;
  const loras = Array.isArray(raw.loras) ? raw.loras as { path: string; strength: number }[] : null;
  if (loras && loras.length) out.loras = loras;
  // 注意力档出图出片都认（VideoRequest 也有 attn 键）：没存过落契约默认 flex
  out.attn = str("attn", "flex");
  // TeaCache 步间缓存（出图出片请求都带）：档没存过落 off；阈值不发（引擎先落家族默认档）
  const sc = str("step_cache", "");
  if (sc) out.step_cache = sc;
  if (video) {
    const fv = pos("fps");
    if (fv) out.fps = fv;
    out.frames = num("frames", 0);
    const dv = pos("duration");
    if (dv) out.duration = dv;
    out.tae = bool("tae", false);
    out.upscale = num("upscale", 0);
    out.audio = bool("audio", true);
    out.keyframe_noise = num("keyframe_noise", 0.999);
    out.two_pass = bool("two_pass", false);
    // Plato Keys donor 投影（出片专属，能力位门控在 composer/页面）：空 = 生产目标塔，不落盘
    const pk = str("plato_key", "");
    if (pk) out.plato_key = pk;
  }
  return out;
}

/** 故事板节点的镜头表（缺形状回空表；行契约见 lib/storyboard.ts） */
export const nodeShots = (node: CanvasNode): StoryboardShot[] =>
  Array.isArray(node.metadata.shots) ? node.metadata.shots : [];

export interface UpstreamOpts {
  /** 连到停用节点的那一条也带出来（运行链要按顺序点名「已停用」，不能默默跳过） */
  includeDisabled?: boolean;
}

/** 直接上游那一层（源 upstreamNodes）：只看直连这一条边，不顺着链往下走 ——
 *  生成链吃的是「接过来的素材」，串联展开由运行侧写回下游完成 */
export function upstreamNodes(state: CanvasState, nodeId: string, opts: UpstreamOpts = {}): CanvasNode[] {
  const byId = new Map(state.nodes.map((node) => [node.id, node]));
  const out: CanvasNode[] = [];
  for (const conn of state.connections) {
    if (conn.toNodeId !== nodeId) continue;
    const node = byId.get(conn.fromNodeId);
    if (!node) continue;
    if (!opts.includeDisabled && isDisabled(node)) continue;
    out.push(node);
  }
  return out;
}

/** 直接下游那一层（运行结果写回时按这个顺序填空节点） */
export function downstreamNodes(state: CanvasState, nodeId: string): CanvasNode[] {
  const byId = new Map(state.nodes.map((node) => [node.id, node]));
  const out: CanvasNode[] = [];
  for (const conn of state.connections) {
    if (conn.fromNodeId !== nodeId) continue;
    const node = byId.get(conn.toNodeId);
    if (node) out.push(node);
  }
  return out;
}

/* ============ 建节点 / 复制 / 落位尺寸（源 store.js 的 createCanvasNode / duplicateNodes / fitImageSize） ============ */

let idSeq = 0;

/** 节点 id：时间戳 + 自增（源端只有时间戳 + 随机尾，一次铺几十张时随机尾会撞号） */
export function newNodeId(prefix = "node"): string {
  idSeq += 1;
  return `${prefix}-${Date.now().toString(16)}-${idSeq.toString(16)}`;
}

/** 图片 / 视频节点按原图比例落位的那一格：长边贴框、短边按比例缩且不小于下限。
 *  永远不超出默认框 —— placeGrid 的步长、生成结果的落点全按默认框算，超出就会压到一起。
 *  比例读不出（宽高缺一个）返回 null，节点保持默认那一档。 */
export function fitImageSize(
  naturalWidth: number, naturalHeight: number, box: { width: number; height: number } = NODE_SPECS.image,
): { width: number; height: number } | null {
  const w = Number(naturalWidth), h = Number(naturalHeight);
  if (!(w > 0 && h > 0)) return null;
  const { width, height } = box;
  return w >= h
    ? { width, height: Math.min(height, Math.max(IMAGE_FIT_MIN_SIDE, Math.round(width * h / w))) }
    : { height, width: Math.min(width, Math.max(IMAGE_FIT_MIN_SIDE, Math.round(height * w / h))) };
}

/** 建一个节点（源 createCanvasNode）：默认框按类型那一行，metadata 整份带上。
 *  认不出的 type 照原样建（源端改写回 text）—— 后端不拦，页面按注册表回落正文面 */
export function createCanvasNode(
  type: string, position: Vec, metadata: CanvasNodeMeta = {}, id = newNodeId(),
): CanvasNode {
  const spec = faceFor(type);
  const node: CanvasNode = {
    id,
    type,
    title: spec.title,
    position: { ...position },
    width: spec.w,
    height: spec.h,
    metadata: { ...metadata },
  };
  // metadata 里钉过尺寸与标题就用钉的那一份（复制与读盘都从这一路走）
  const meta = node.metadata;
  if (typeof meta.title === "string" && meta.title) node.title = meta.title;
  if (typeof meta.width === "number" && meta.width > 0) node.width = meta.width;
  if (typeof meta.height === "number" && meta.height > 0) node.height = meta.height;
  return node;
}

/** 复制选中的那批：新 id、偏移落位、metadata 整份带上。两端都在选中集里的连线跟着复制，
 *  跨出选中集的连线不跟 —— 复制出去的那一张不该凭空接上原节点 */
export function duplicateNodes(
  nodes: CanvasNode[], connections: ConnectionRow[], ids: string[],
  offset: Vec = { x: DUPLICATE_OFFSET, y: DUPLICATE_OFFSET },
): { nodes: CanvasNode[]; connections: ConnectionRow[]; ids: string[] } {
  const picked = nodes.filter((node) => ids.includes(node.id));
  const clones = picked.map((node) => ({
    ...createCanvasNode(node.type, { x: node.position.x + offset.x, y: node.position.y + offset.y }, { ...node.metadata }),
    title: node.title, width: node.width, height: node.height,
  }));
  const copyId = new Map(picked.map((node, at) => [node.id, clones[at].id]));
  return {
    nodes: clones,
    connections: connections.filter((conn) => copyId.has(conn.fromNodeId) && copyId.has(conn.toNodeId))
      .map((conn) => ({
        id: `conn-${copyId.get(conn.fromNodeId)}-${copyId.get(conn.toNodeId)}`,
        fromNodeId: copyId.get(conn.fromNodeId) as string,
        toNodeId: copyId.get(conn.toNodeId) as string,
      })),
    ids: clones.map((node) => node.id),
  };
}

/** 越限判定（后端 canvas.py 整份拒收，前端在落盘前就说清楚，不留半份） */
export function limitIssue(nodes: CanvasNode[], connections: ConnectionRow[]): string {
  if (nodes.length > MAX_NODES) return tf("节点数量超过上限 {0}，先删掉一些再保存", MAX_NODES);
  if (connections.length > MAX_CONNECTIONS) return tf("连线数量超过上限 {0}，先删掉一些再保存", MAX_CONNECTIONS);
  return "";
}

/* ============ 读写盘形状（页面与 app/neostudio/canvas.py 之间唯一的契约） ============ */

/** 存盘形状：字段名与后端 `_clean_project` 同名（`background_mode` 是 snake_case） */
export function serializeCanvas(state: CanvasState) {
  return {
    id: state.id,
    title: state.title,
    nodes: state.nodes.map((node) => ({
      id: node.id,
      type: node.type,
      title: node.title,
      position: { x: node.position.x, y: node.position.y },
      width: node.width,
      height: node.height,
      metadata: { ...node.metadata },
    })),
    connections: state.connections.map((conn) => ({ ...conn })),
    viewport: { ...state.viewport },
    background_mode: state.backgroundMode,
  };
}

/** 读盘形状：缺字段回默认值、未知键整份忽略 —— 旧版页面写的文件与新版页面写的文件都要打得开。
 *  type 原样保留（源端把认不出的改写回 text，存回去就丢了）：渲染层按注册表回落正文面 */
export function readCanvas(data: unknown): CanvasState {
  const payload = (data && typeof data === "object" ? data : {}) as Record<string, unknown>;
  const rawNodes = Array.isArray(payload.nodes) ? payload.nodes as Record<string, unknown>[] : [];
  const nodes: CanvasNode[] = [];
  for (const raw of rawNodes) {
    if (!raw || typeof raw !== "object" || !raw.id) continue;
    const type = typeof raw.type === "string" && raw.type ? raw.type : "text";
    const spec = faceFor(type);
    const position = (raw.position && typeof raw.position === "object" ? raw.position : {}) as Record<string, unknown>;
    const width = Number(raw.width) > 0 ? Number(raw.width) : spec.w;
    const height = Number(raw.height) > 0 ? Number(raw.height) : spec.h;
    nodes.push({
      id: String(raw.id),
      type,
      title: raw.title ? String(raw.title) : spec.title,
      position: { x: Number(position.x) || 0, y: Number(position.y) || 0 },
      width,
      height,
      metadata: (raw.metadata && typeof raw.metadata === "object" ? raw.metadata : {}) as CanvasNodeMeta,
    });
  }
  const ids = new Set(nodes.map((node) => node.id));
  // 端点不在表上、以及自己连自己的连线都画不出路径，读进来就丢（后端 _clean_connection 同一判据）
  const rawConns = Array.isArray(payload.connections) ? payload.connections as Record<string, unknown>[] : [];
  const connections: ConnectionRow[] = rawConns
    .filter((conn) => conn && conn.fromNodeId !== conn.toNodeId
      && ids.has(conn.fromNodeId as string) && ids.has(conn.toNodeId as string))
    .map((conn) => ({
      id: String(conn.id || `conn-${conn.fromNodeId}-${conn.toNodeId}`),
      fromNodeId: conn.fromNodeId as string,
      toNodeId: conn.toNodeId as string,
    }));
  const viewport = (payload.viewport && typeof payload.viewport === "object" ? payload.viewport : {}) as Record<string, unknown>;
  const k = Number(viewport.k) > 0 ? Number(viewport.k) : 1;
  const background = typeof payload.background_mode === "string" ? payload.background_mode : "";
  return {
    id: payload.id ? String(payload.id) : "",
    title: payload.title ? String(payload.title) : t("未命名画布"),
    nodes,
    connections,
    viewport: { x: Number(viewport.x) || 0, y: Number(viewport.y) || 0, k: Math.min(Math.max(k, MIN_SCALE), MAX_SCALE) },
    backgroundMode: BACKGROUND_MODES.includes(background) ? background : DEFAULT_BACKGROUND,
  };
}

/** 新建一张空画布 */
export function emptyCanvasState(id = "", title = t("未命名画布")): CanvasState {
  return { id, title, nodes: [], connections: [], viewport: { x: 0, y: 0, k: 1 }, backgroundMode: DEFAULT_BACKGROUND };
}

/* ============ 撤销 / 重做（源 history.js）：两条栈，只记节点与连线 ============ */

/** 栈里的一份快照：节点与连线深拷出来，栈里的快照不会跟着后续改动一起变 */
export interface CanvasSnapshot {
  nodes: CanvasNode[];
  connections: ConnectionRow[];
}

export function snapshotCanvas(state: CanvasState): CanvasSnapshot {
  return {
    nodes: state.nodes.map((node) => ({
      ...node,
      position: { ...node.position },
      metadata: { ...node.metadata },
    })),
    connections: state.connections.map((conn) => ({ ...conn })),
  };
}

export interface History {
  push(before: CanvasSnapshot): void;
  canUndo(): boolean;
  canRedo(): boolean;
  undo(current: CanvasSnapshot): CanvasSnapshot | null;
  redo(current: CanvasSnapshot): CanvasSnapshot | null;
  clear(): void;
  depth(): { undo: number; redo: number };
}

/** 画布编辑的撤销 / 重做：栈由页面持有一份。视口与背景不进栈 ——
 *  撤销不该把用户脚下的那片画面一起拽走。换画布与新建画布要清栈 */
export function createHistory(limit = HISTORY_MAX): History {
  const undoStack: CanvasSnapshot[] = [], redoStack: CanvasSnapshot[] = [];
  const cap = (stack: CanvasSnapshot[]) => { while (stack.length > limit) stack.shift(); };
  return {
    /** 落笔之前记一份：新改动同时清掉重做栈（撤销过之后再改，重做那条链就断了） */
    push(before) {
      undoStack.push(before);
      redoStack.length = 0;
      cap(undoStack);
    },
    canUndo: () => undoStack.length > 0,
    canRedo: () => redoStack.length > 0,
    undo(current) {
      if (!undoStack.length) return null;
      redoStack.push(current);
      cap(redoStack);
      return undoStack.pop() ?? null;
    },
    redo(current) {
      if (!redoStack.length) return null;
      undoStack.push(current);
      cap(undoStack);
      return redoStack.pop() ?? null;
    },
    clear() {
      undoStack.length = 0;
      redoStack.length = 0;
    },
    depth: () => ({ undo: undoStack.length, redo: redoStack.length }),
  };
}

