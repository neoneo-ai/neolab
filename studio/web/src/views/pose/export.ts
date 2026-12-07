/**
 * export.ts — ControlNet 图组导出与「送进图片编辑」：画布出图 → 素材库 Pose 目录 → 编辑页锁形。
 *
 * 页面交回 {name, data} 列表，后端落进素材库的 Pose 目录（output/Pose），落盘顺序就是请求里文件的
 * 顺序（后端逐张写，重名才追加序号），控制图按同下标取。
 * 「送进图片编辑」按 CONTROL_FORMAT_ORDER 的优先级挑第一张能用的：骨架锁姿势、深度锁空间、
 * 法线锁表面、线稿锁轮廓、剪影锁外形；只有带光影的渲染图（shaded）那一批送过去必败，钮灰着。
 * 出图尺寸照导出的边长：方形控制图配长方形出图最稳，长方形会把控制图拉变形。
 */
import { engine, type PoseExportSet } from "../../engine";
import { t, tf } from "../../lib/i18n";
import { toast } from "../../ui";
import {
  CONTROL_LOCK_PROMPT, MAX_SET_FILES, controlFileFor, controlFormatFor, exportLabel, isShadedOnly,
} from "../../lib/pose-bridge";
import { poseAssetId, setPoseHandoff } from "../../lib/pose-handoff";
import type { PoseCtx } from "./context";

export interface ExportCtl {
  /** 返回值 = 这一批有没有落盘成功：「送进图片编辑」也吃这一条路，不另写一份导出 */
  exportSet(): Promise<boolean>;
  /** 灰态只有一种：这批只有渲染图（送过去那一发必败）。盘上还没有这一批时钮是亮的，点一次自己导 */
  paintSendEdit(): void;
}

export function createExportCtl(ctx: PoseCtx): ExportCtl {
  const { dom, state } = ctx;

  async function exportSet(): Promise<boolean> {
    const formats = [...dom.formatBox.querySelectorAll("input:checked")].map((b) => (b as HTMLInputElement).value);
    if (!formats.length) { toast(t("先勾要导出的格式")); return false; }
    if (formats.length > MAX_SET_FILES) { toast(tf("一次最多导出 {0} 张", MAX_SET_FILES)); return false; }
    const size = Number(dom.sizeSel.value) || 512;
    const typed = dom.exportLabelInput.value.trim();
    const r = await ctx.action("export/images", {
      view: dom.viewSel.value,
      size,
      formats,
      label: typed ? exportLabel(typed) : null,
    });
    const files = (r.files as { name: string; data: string }[]) || [];
    if (!files.length) throw new Error(t("页面没有交回图片"));
    const saved = await engine.poseExportSet(files);
    toast(tf("已导出 {0} 张到素材库的 Pose 目录", saved.count ?? (saved.saved || []).length));
    state.lastExport = { formats, saved, size };
    ctl.paintSendEdit();
    return true;
  }

  /** 把这批导出里的一张控制图带进图片编辑的姿势锁形模式。落盘名与导出请求同序（后端逐张写，
   *  重名才追加序号），控制图就取 saved 的同下标。出图尺寸照导出的边长：方形控制图配长方形出图最稳，
   *  长方形会把控制图拉变形 */
  function handoffControl(formats: string[], saved: PoseExportSet, size: number): void {
    const fmt = controlFormatFor(formats);
    const filename = controlFileFor(formats, saved.saved || []);
    if (!fmt || !filename) {
      toast(isShadedOnly(formats)
        ? t("这批只有带光影的渲染图，不是控制图：勾上深度 / 法线 / 骨架任一档再送")
        : t("这批落盘没回报那张控制图：重新导出一次再送"));
      return;
    }
    setPoseHandoff({
      mode: "pose",
      id: poseAssetId(saved.subfolder || "Pose", filename),
      width: size,
      height: size,
      prompt: CONTROL_LOCK_PROMPT[fmt] || "",
    });
    toast(t("控制图已进图片编辑面板：补一张原图就能锁形出图"));
    location.hash = "/edit";
  }

  function paintSendEdit(): void {
    dom.btnSendEdit.disabled = state.panelOn === false
      || (state.lastExport !== null && isShadedOnly(state.lastExport.formats));
  }

  /* 「送进图片编辑」点一次干完整件事：盘上还没有这一批就自己导一次再送，不把人卡在「先点导出」那一步；
     已导出过且能用的那一批直接送，不吃一次多余的渲染 */
  dom.btnExportSet.onclick = () => void ctx.run(async () => { await ctl.exportSet(); });
  dom.btnSendEdit.onclick = () => void ctx.run(async () => {
    if (!state.lastExport && !await ctl.exportSet()) return;
    if (state.lastExport) {
      const { formats, saved, size } = state.lastExport;
      handoffControl(formats, saved, size);
    }
  });
  dom.btnShot.onclick = () => void ctx.run(async () => {
    const { data } = await ctx.action("snapshot");
    const saved = await engine.poseExportImage(String(data || ""));
    toast(tf("画布截图已进素材库的 Pose 目录：{0}", saved.filename));
  });

  const ctl: ExportCtl = { exportSet, paintSendEdit };
  return ctl;
}

