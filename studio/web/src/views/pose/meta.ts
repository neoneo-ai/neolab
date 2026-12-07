/**
 * meta.ts — 页面 meta/list 那一份清单落到面板上：一次给全，面板不逐样问页面。
 *
 * 面板每个下拉与勾选组都从这份清单来（素体 / 外观 / 视角 / 尺寸 / 导出格式），宿主不复刻定义。
 * 画布状态（pose:state 与动作结果带回来的那份）镜像到状态栏：页面侧自己改了控件（点画布、按快捷键），
 * 面板跟着对账 —— 素体换了，素体下拉与库的基座筛选一起跟上。
 */
import { t } from "../../lib/i18n";
import { el } from "../../ui";
import {
  DEFAULT_CHAR_KEY, DEFAULT_LOOK_KEY, DEFAULT_VIEW_KEY, EXPORT_FORMATS, STATE_ROWS,
  defaultExportFormats, standardCharOptions, type PropChoice,
} from "../../lib/pose-bridge";
import { FALLBACK_SIZES, type PoseCtx } from "./context";
import { fill, metaRows, stateRow } from "./widgets";

/** 导出格式的一行：页面 meta/list 给 def 位就照页面，没报才落面板自己那份默认勾选 */
type FormatRow = { key: string; label: string; hint?: string; def?: boolean };

/** meta/list 一次给全：面板每个下拉与勾选组都从这份清单来，不再逐样问页面 */
export function paintMeta(ctx: PoseCtx, m: Record<string, unknown>): void {
  const { dom, state } = ctx;
  state.metaModels = standardCharOptions(metaRows(m.models));
  fill(dom.modelSel, state.metaModels, t("选择素体…"));
  applyDefaultChar(ctx);

  fill(dom.lookSel, metaRows(m.looks), t("外观"));
  state.propChoices = ((m.props as PropChoice[]) || []).map((p) => ({
    key: String(p.key ?? p.propKey ?? ""),
    label: p.label || String(p.key ?? p.propKey ?? ""),
    source: String(p.source || ""),
    preview: String(p.preview || ""),
  }));
  ctx.paintPropGrid();
  fill(dom.viewSel, metaRows(m.views), t("视角"));
  applyDefaultView(ctx);
  const sizes = ((m.sizes as number[]) || []).length ? (m.sizes as number[]) : FALLBACK_SIZES;
  fill(dom.sizeSel, sizes.map((n) => ({ key: String(n), label: `${n}px` })), t("尺寸"));

  const raw = (m.formats as FormatRow[]) || [];
  const formats: FormatRow[] = raw.length
    ? raw
    : EXPORT_FORMATS.map((f) => ({ key: f.key, label: f.label, def: f.def }));
  const defaults = defaultExportFormats();
  dom.formatBox.replaceChildren(...formats.map((f) => {
    // 页面报了 def 位就照页面，没报才落面板自己那份默认勾选
    const on = f.def === undefined ? defaults.includes(f.key) : f.def === true;
    const box = el("input", {
      class: "ns-pose-check",
      attrs: { type: "checkbox", value: f.key, ...(on ? { checked: "checked" } : {}) },
    });
    return el("label", {
      class: "ns-pose-format",
      attrs: { title: f.hint || f.label },
    }, [box, el("span", { text: f.label })]);
  }));
  ctx.panelGate.push(...dom.formatBox.querySelectorAll("input"));
}

/** 外观定在暗色档：姿势页的 LOOKS 只有摄影棚灰与暗色两档，旧包没有暗色档就不动 */
export async function applyDefaultLook(ctx: PoseCtx, m: Record<string, unknown>): Promise<void> {
  const hit = metaRows(m.looks).find((l) => l.key === DEFAULT_LOOK_KEY);
  if (!hit) return;
  ctx.dom.lookSel.value = hit.key;
  await ctx.action("look/set", { key: hit.key }).catch(() => {});
}
/** 素体下拉落在标准男基座上：页面开局挂的就是它，旧姿势包没这一档就停在「选择素体…」——
 *  下拉里那一项就是「加素体」将拿到的那具身，不能写一个没有的 */
export function applyDefaultChar(ctx: PoseCtx): void {
  const { dom, state } = ctx;
  if (dom.modelSel.value) return;
  if (!state.metaModels.some((m) => m.key === DEFAULT_CHAR_KEY)) return;
  dom.modelSel.value = DEFAULT_CHAR_KEY;
  // 首个 pose:state 之前也要让基座筛选有个落点
  if (!state.canvas.model) state.canvas.model = DEFAULT_CHAR_KEY;
}
/** 导出视角定在「当前视角」：面板不动用户调好的机位就能出图（页面 view=current 沿用现场相机）。
 *  旧姿势包的 views 里没有这一档就不动 —— 下拉停在「视角」上，页面自己落它那份默认 */
export function applyDefaultView(ctx: PoseCtx): void {
  if ([...ctx.dom.viewSel.options].some((o) => o.value === DEFAULT_VIEW_KEY)) {
    ctx.dom.viewSel.value = DEFAULT_VIEW_KEY;
  }
}

/** 画布状态镜像到状态栏：页面侧自己改了控件（点画布、按快捷键），面板跟着对账 */
export function paintState(ctx: PoseCtx, s: Record<string, unknown>): void {
  const { dom, state } = ctx;
  Object.assign(state.canvas, s || {});
  const model = String(state.canvas.model || "");
  if (model) {
    // 页面自己换了素体：素体下拉与库的基座筛选跟着对账。下拉里没有这一档（画布挂的是用户在
    // 姿势页自己那侧导入的基座）就两条都不动 —— 把 select.value 写空等于丢掉用户的筛选
    if ([...dom.modelSel.options].some((o) => o.value === model)) {
      dom.modelSel.value = model;
      if (ctx.libCharRows().some((r) => r.key === model)) {
        state.libCharKey = model;
        ctx.paintLibGrid();   // 弹窗的基座筛选跟着对账
      }
    }
  }
  dom.stateBox.replaceChildren(...STATE_ROWS.map(({ key, label }) => {
    const v = state.canvas[key];
    return stateRow(key, label, v === undefined || v === null || v === "" ? "—" : String(v));
  }));
}
