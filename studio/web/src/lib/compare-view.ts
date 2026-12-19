/**
 * compare-view.ts — 结果 A/B 对比（B4，ref: FreeVideo web/studio_compare.js，Apache-2.0）。
 *
 * 选两张产物 → 并排 viewer（左右同步缩放平移）+ 下方参数差异表（**只列不同的键**）。
 * 参数从各自内嵌的 request 读（`GET /studio/media/provenance` —— 与「查看 request」/「复用参数」
 * 同源）；没内嵌的产物（老产物 / 载体读不回）参数为空：viewer 照看，差异区明说「没法比参数」，
 * 不装比了。其余读取失败 = 显式失败码上屏，不静默换空参数。
 *
 * 入口（选择态住本模块，pending 至多一份）：出图页结果卡的「加入对比」与素材库灯箱的同一枚 ——
 * 两条腿都叫 `pickForCompare`：第一张进 pending，点同一张取消，第二张即开对比。
 *
 * 纯逻辑（深相等 / 差异表 / 值格式化）在文件前半，Node 可直测（compare-diff.test.mjs）；
 * engine（studio 客户端）走动态 import：纯判据不碰 location。
 */
import { el, toast } from "../ui";
import { icon } from "./icons";
import { t, tf } from "./i18n";
import { mediaKindOf } from "./media-kind";
import { errText } from "./engine-error";

/* ---------------- 纯逻辑（Node 直测） ---------------- */

export interface DiffRow {
  key: string;
  /** 值格式化成一行（对象 / 数组 = 紧凑 JSON；缺 = 空串，UI 层落「—」）。 */
  a: string;
  b: string;
}

/** 深相等：对象键序无关（键集合 + 逐键递归），数组有序（refs / 步表顺序是语义）。 */
export function deepEq(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  if (a === null || b === null || typeof a !== typeof b) return false;
  if (Array.isArray(a) || Array.isArray(b)) {
    if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false;
    return a.every((v, i) => deepEq(v, b[i]));
  }
  if (typeof a === "object") {
    const ra = a as Record<string, unknown>;
    const rb = b as Record<string, unknown>;
    const ka = Object.keys(ra);
    const kb = Object.keys(rb);
    if (ka.length !== kb.length) return false;
    return ka.every((k) => Object.prototype.hasOwnProperty.call(rb, k) && deepEq(ra[k], rb[k]));
  }
  return false;
}

/** 参数值 → 一行文案：缺（undefined）= 空串；null / 原始值照写；对象 / 数组 = 紧凑 JSON。 */
export function fmtParam(v: unknown): string {
  if (v === undefined) return "";
  if (v === null) return "null";
  if (typeof v === "object") {
    try {
      return JSON.stringify(v);
    } catch {
      return String(v);
    }
  }
  return String(v);
}

/** 参数差异：只列值不同的键（含「一边有一边没有」）。键序：a 的键在前、b 独有的键接后
 *  （首次出现序 —— 表不跳来跳去）。两份全同 = 空表。 */
export function diffParams(a: Record<string, unknown>, b: Record<string, unknown>): DiffRow[] {
  const ra = (a ?? {}) as Record<string, unknown>;
  const rb = (b ?? {}) as Record<string, unknown>;
  const keys = [
    ...Object.keys(ra),
    ...Object.keys(rb).filter((k) => !Object.prototype.hasOwnProperty.call(ra, k)),
  ];
  const rows: DiffRow[] = [];
  for (const key of keys) {
    const va = ra[key];
    const vb = rb[key];
    if (deepEq(va, vb)) continue;
    rows.push({ key, a: fmtParam(va), b: fmtParam(vb) });
  }
  return rows;
}

/* ---------------- 选择态 + 开对比 ---------------- */

export interface ComparePick {
  /** 媒体 id（`<根>/<相对名>`）：出处那一发吃它。 */
  mediaId: string;
  /** 直链（调用方拼好：结果卡 artifactUrl / 素材库 item.src 同一套）。
   *  注意素材直链是查询串坐标（`/studio/media/asset?id=…`），路径上没有扩展名 ——
   *  kind 由调用方给（结果卡 / 素材库都知道自己那张是什么），别拿 url 猜。 */
  url: string;
  /** 显示题（文件名）。 */
  title: string;
  /** 媒体类型（image / video）：并排那格铺 <img> 还是 <video> 认这一位。 */
  kind?: "image" | "video";
}

export interface CompareSide extends ComparePick {
  params: Record<string, unknown>;
  /** 这一份没内嵌 request（404 / 载体不支持）：差异区明说，不装比了。 */
  noRequest: boolean;
}

/** pending 至多一份：第一张进pending、第二张开对比、点同一张取消。 */
let pending: ComparePick | null = null;

async function loadSide(pick: ComparePick): Promise<CompareSide> {
  const { studio } = await import("../engine");
  try {
    const res = await studio.mediaProvenance(pick.mediaId);
    const params = (res.request && typeof res.request === "object"
      ? res.request : {}) as Record<string, unknown>;
    return { ...pick, params, noRequest: false };
  } catch (exc) {
    const code = String((exc as { code?: unknown }).code ?? "");
    if (code === "provenance_unavailable" || code === "media_provenance_type_unsupported") {
      // 没内嵌是事实不是故障：viewer 照开，差异区明说「没法比参数」
      return { ...pick, params: {}, noRequest: true };
    }
    throw exc;
  }
}

/** 对比入口（结果卡 / 素材库灯箱共用）：第一张进 pending，第二张拉两份出处即开对比。
 *  出处读取失败 = 错误码原样上屏并清掉 pending（显式失败，不静默换空参数开半扇窗）。 */
export async function pickForCompare(pick: ComparePick): Promise<void> {
  if (pending && pending.mediaId === pick.mediaId) {
    pending = null;
    toast(t("已从对比移除"));
    return;
  }
  if (!pending) {
    pending = pick;
    toast(t("已加入对比：再点一张就开对比"));
    return;
  }
  const first = pending;
  pending = null;
  try {
    const [a, b] = await Promise.all([loadSide(first), loadSide(pick)]);
    openCompare(a, b);
  } catch (exc) {
    toast(errText(exc));
  }
}

/* ---------------- 并排 viewer（同步缩放平移）+ 差异表 ---------------- */

const ZOOM_MIN = 0.5;
const ZOOM_MAX = 5;

/** 在飞的那一份对比窗（单例，与 Lightbox 同一纪律：再开一发先把上一发收干净）。
 *  没有这道闸：两对选择接连落账（出处读取是在飞的异步），两扇整屏遮罩叠上去 ——
 *  Esc 一份收全部（keydown 挂在 document 上，stopPropagation 拦不住同节点的姊妹监听）。 */
let activeOverlay: HTMLElement | null = null;
let activeTeardown: (() => void) | null = null;

function closeActiveCompare(): void {
  activeTeardown?.();
  activeTeardown = null;
  activeOverlay = null;
}

function openCompare(a: CompareSide, b: CompareSide): void {
  closeActiveCompare();   // 单例：旧窗先收，body 上不叠第二层遮罩
  const view = { scale: 1, x: 0, y: 0 };
  const medias: HTMLElement[] = [];

  const applyView = (): void => {
    for (const m of medias) {
      m.style.transform = `translate(${view.x}px, ${view.y}px) scale(${view.scale})`;
    }
  };

  const pane = (side: CompareSide, tag: string): HTMLElement => {
    // 类型认调用方给的 kind（素材直链是查询串坐标，路径上没有扩展名可猜）；没给才退回按 url 猜
    const kind = side.kind ?? mediaKindOf(side.url, true) ?? "image";
    const media = kind === "video"
      ? el("video", { attrs: { src: side.url, controls: "true", playsinline: "true" } })
      : el("img", { attrs: { src: side.url, alt: side.title, draggable: "false" } });
    media.style.transformOrigin = "center center";
    medias.push(media);
    // 滚轮缩放两侧同步；拖拽平移两侧同步（指针捕获：拖出格也收得回 up）
    media.addEventListener("wheel", (e) => {
      e.preventDefault();
      const next = view.scale * (e.deltaY > 0 ? 0.9 : 1.1);
      view.scale = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, next));
      applyView();
    }, { passive: false });
    let drag: { x: number; y: number; ox: number; oy: number } | null = null;
    media.addEventListener("pointerdown", (e) => {
      drag = { x: e.clientX, y: e.clientY, ox: view.x, oy: view.y };
      try { media.setPointerCapture(e.pointerId); } catch { /* 捕获不上照拖 */ }
    });
    media.addEventListener("pointermove", (e) => {
      if (!drag) return;
      view.x = drag.ox + (e.clientX - drag.x);
      view.y = drag.oy + (e.clientY - drag.y);
      applyView();
    });
    const drop = (): void => { drag = null; };
    media.addEventListener("pointerup", drop);
    media.addEventListener("pointercancel", drop);
    return el("div", { class: "ns-compare-pane" }, [
      el("div", { class: "ns-compare-pane-tag", text: tag }),
      el("div", { class: "ns-compare-pane-name", attrs: { title: side.title }, text: side.title }),
      el("div", { class: "ns-compare-stage" }, [media]),
    ]);
  };

  const rows = diffParams(a.params, b.params);
  const noReq = a.noRequest || b.noRequest;
  const diffBody: HTMLElement[] = [];
  if (noReq) {
    diffBody.push(el("div", {
      class: "ns-compare-note",
      text: t("有一张产物没内嵌 request：参数没法比（并排看照旧）"),
    }));
  } else if (rows.length === 0) {
    diffBody.push(el("div", { class: "ns-compare-note", text: t("两份参数完全相同") }));
  } else {
    diffBody.push(el("table", { class: "ns-compare-table" }, [
      el("tr", {}, [
        el("th", { text: t("键") }), el("th", { text: "A" }), el("th", { text: "B" }),
      ]),
      ...rows.map((r) => el("tr", {}, [
        el("td", { class: "mono", text: r.key }),
        el("td", { class: "mono", text: r.a || "—" }),
        el("td", { class: "mono", text: r.b || "—" }),
      ])),
    ]));
  }

  const closeBtn = el("button", {
    class: "ns-compare-close", attrs: { type: "button", title: t("关闭（Esc）") },
  }, [icon("cross", 14)]);
  const overlay = el("div", { class: "ns-compare", attrs: { role: "dialog", "aria-modal": "true" } }, [
    el("div", { class: "ns-compare-head" }, [
      el("span", { class: "ns-compare-title", text: t("A/B 对比") }),
      el("span", { class: "ns-compare-sub", text: t("滚轮缩放 · 拖拽平移 · 两侧同步") }),
      closeBtn,
    ]),
    el("div", { class: "ns-compare-panes" }, [pane(a, "A"), pane(b, "B")]),
    el("div", { class: "ns-compare-diff" }, [
      el("div", { class: "ns-compare-diff-head" }, [
        el("span", { text: t("参数差异 · 只列不同的键") }),
        el("span", { class: "ns-compare-count", text: tf("{0} 项", rows.length) }),
      ]),
      ...diffBody,
    ]),
  ]);

  const close = (): void => {
    overlay.remove();
    document.removeEventListener("keydown", onKey, true);
    if (activeOverlay === overlay) {
      activeOverlay = null;
      activeTeardown = null;
    }
  };
  const onKey = (e: KeyboardEvent): void => {
    if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      close();
    }
  };
  closeBtn.addEventListener("click", close);
  document.addEventListener("keydown", onKey, true);
  document.body.appendChild(overlay);
  activeOverlay = overlay;
  activeTeardown = close;
}