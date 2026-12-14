/**
 * result-actions.ts — 结果卡上的小动作（M16 两枚 + 出处两枚）：
 * 打开所在目录 / 删掉这张成片 / 复用参数 / 查看 request。
 *
 * 出图、出片、改图三页的结果板共用这一条，不在三页里写三份。
 * 落点口径：成片固定落产物根（out_root），「打开」开的是这一级目录（参考端 `open_gen_output`：
 * 不传路径 —— 传路径就要认是哪张卡，而三页里名字形状不同）。
 * 删除走素材库那一条真删（`app/neostudio/media.py:304`）：文件出根、索引与画布引用一起摘；
 * 被画布引用挡下时错误码原样回执，不改口说「已删除」。
 *
 * 「复用参数 / 查看 request」是出处那两枚（sidecar `.json` 退役后的读侧）：request 就嵌在
 * 产物自己的元数据里（引擎 `core/provenance.py` 写、宿主 `core/provenance.ts` 读），
 * 走 `GET /studio/media/provenance`。「复用参数」= ComfyUI「拖图恢复工作流」的平面参数表版。
 */
import { artifactMediaId, openDir, sharePackageDownload, studio } from "../engine";
import { applyStoredValues, errText, type GenParamChips } from "../composer";
import { el, modal, toast } from "../ui";
import { t, tf } from "./i18n";
import { flushGenMemory, requestToSeed } from "./gen-memory";
import { seedSummary } from "./gen-params";

/** 「打开」：把产物所在那一级目录开在资源管理器里（桌面/网页同源：`/studio/open_dir`）。 */
export async function openOutputDir(): Promise<void> {
  try {
    toast(tf("已在资源管理器打开：{0}", await openDir("output")));
  } catch (exc) {
    toast(errText(exc));
  }
}

/** 素材坐标 = `根 / 根内相对名`：引擎交回的产物名是绝对路径，归一住在 `engine.ts:artifactMediaId`
 *  （整条塞进去后端一句 `path_forbidden`「文件名不允许是绝对路径」，真机实测踩到）。 */
export async function deleteOutputFile(name: string): Promise<boolean> {
  try {
    await studio.mediaDelete(artifactMediaId(name));
    toast(tf("已删除 {0}", name));
    return true;
  } catch (exc) {
    toast(errText(exc));
    return false;
  }
}

/** 出处的载体闸：这几族扩展名才嵌得住 request（与引擎侧写侧的载体一一对应）。
 *  只决定钮铺不铺；读不读得回由路由按内容说了算 —— 页面侧不预筛、不限根。 */
export const PROVENANCE_EXTS = new Set([".png", ".mp4", ".mov", ".m4v"]);

/** 请求里的素材位（参考图 / 首尾帧锚点）：参数表钉不回它们 —— 有就说破，不静默丢。
 *  画布那发「复用参数」（落预填生成节点）同吃这一位：素材位在那边同样重连不了。 */
const MATERIAL_KEYS = ["refs", "ref_images", "ref_videos", "ref_audios", "first_frame", "last_frame"];

export function requestHasMaterial(request: Record<string, unknown>): boolean {
  return MATERIAL_KEYS.some((k) => {
    const v = request[k];
    return Array.isArray(v) ? v.length > 0 : typeof v === "string" && v !== "";
  });
}

/** 「复用参数」：把产物内嵌的 request 读回生成面板。应用顺序照既有预设/记忆链：
 *  家族（认不出就不换，说破）→ 模型面板（角色权重 / LoRA / 投影 key）→ 面板格钉回
 *  （applyStoredValues）→ 提示词进框 → 落档（这一发就是面板现值）。
 *  读不出的码原样上屏（未内嵌 = 404，老产物没有出处是事实，不编）。
 *
 *  入参是**媒体 id**（`<根名>/<相对名>`）——出处不限产物根：素材库 / 输入根 / 自定义根里
 *  的任何 png/mp4 都一样读，认不认得出内嵌块由内容说了算。归一由调用方做：
 *  结果页交 `artifactMediaId(产物名)`，画布交 `resolveAssetId(节点坐标)`。 */
export async function reuseParams(
  mediaId: string,
  o: {
    chips: GenParamChips; promptField: HTMLTextAreaElement; fams: string[]; kind: "image" | "video";
    /** 素材位回填器（出视频页才有）：把请求里的 refs / 首尾帧锚点填回格子，交回回填了几件、
     *  哪几件回不了（坐标认不出 = 素材已不在这台机器的地图上）与一句补充说明。
     *  不给的页（出图页没有参考格）素材位照旧「需重选」说破。 */
    applyMaterials?: (request: Record<string, unknown>) => Promise<{ restored: number; missing: string[]; note: string }>;
  },
): Promise<void> {
  const res = await studio.mediaProvenance(mediaId);
  const request = (res.request && typeof res.request === "object" ? res.request : {}) as Record<string, unknown>;
  const seed = requestToSeed(request);
  if (seed.family && !o.fams.includes(seed.family)) {
    toast(tf("这一发是 {0} 出的：本页出不了，其余参数照钉", seed.family));
  } else if (seed.family && seed.family !== o.chips.model.family()) {
    o.chips.model.setFamily(seed.family);
  }
  o.chips.model.applySeed({ models: seed.models, loras: seed.loras, platoKey: seed.plato_key });
  applyStoredValues({ chips: o.chips, seed });
  const prompt = typeof request.prompt === "string" ? request.prompt : "";
  if (prompt.trim()) o.promptField.value = prompt;
  flushGenMemory(o.kind, o.chips.values());
  const summary = seedSummary(seed) || o.chips.model.family();
  const short = baseNameOf(mediaId);
  // 素材位是「复现」的另一半：页面回填得动（出视频页填格）就回填并数结果；
  // 回填不动的页照旧说破。参数全同、素材缺一发 = 另一段片，这一行不许含糊。
  let tail = "";
  if (requestHasMaterial(request)) {
    if (o.applyMaterials) {
      const rep = await o.applyMaterials(request);
      const bits: string[] = [];
      if (rep.restored) bits.push(tf("回填参考素材 {0} 件", rep.restored));
      if (rep.missing.length) bits.push(tf("{0} 恢复不了（已不在盘上），需重选", rep.missing.join("、")));
      if (rep.note) bits.push(rep.note);
      tail = bits.join(" · ");
    } else {
      tail = t("参考素材不在参数表里，需重选");
    }
  }
  toast(tail
    ? tf("已复用 {0} 的参数 · {1}（{2}）", short, summary, tail)
    : tf("已复用 {0} 的参数 · {1}", short, summary));
}

/** id 末段：toast 与窗题里只报文件名，不把整条坐标摊出来 */
function baseNameOf(mediaId: string): string {
  const parts = String(mediaId || "").split(/[\\/]+/).filter(Boolean);
  return parts[parts.length - 1] || String(mediaId || "");
}

/** 「分享打包」：产物 + 参考素材 + 清单一个 zip（neolab 导入包）—— 对面机器解包后
 *  「复用参数」连素材一起回来。打包时不在盘上的素材宿主点名（x-package-missing 头），
 *  这里 toast 说破，不装都收进去了。入参同 `reuseParams`：媒体 id，不限根。 */
export async function sharePackage(mediaId: string): Promise<void> {
  try {
    const { blob, filename, missing } = await sharePackageDownload(mediaId);
    const url = URL.createObjectURL(blob);
    const a = el("a", { attrs: { href: url, download: filename } }) as HTMLAnchorElement;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
    toast(missing.length
      ? tf("分享包已下载：{0}（没在盘上、没收到：{1}）", filename, missing.join("、"))
      : tf("分享包已下载：{0}", filename));
  } catch (exc) {
    toast(errText(exc));
  }
}

/** 「查看 request」：弹内嵌 request 的完整 JSON（产物就是契约，看得见才对得上号）。
 *  入参同 `reuseParams`：媒体 id，不限根。 */
export async function showRequestJson(mediaId: string): Promise<void> {
  try {
    const res = await studio.mediaProvenance(mediaId);
    const body = el("pre", { class: "ns-request-json mono", text: JSON.stringify(res.request, null, 2) });
    const win = modal({
      title: tf("内嵌 request · {0}", baseNameOf(mediaId)), body, width: 640,
      storageKey: "neo_studio_request_json",
    });
    document.body.appendChild(win.root);
    win.open();
    /** 一次开一份、关一份就摘掉（提示词库那一发同口径）：只 close() 会把隐藏层堆在 body 上。 */
    const reaper = new MutationObserver(() => {
      if (!win.root.classList.contains("ns-hidden")) return;
      reaper.disconnect();
      win.root.remove();
    });
    reaper.observe(win.root, { attributes: true, attributeFilter: ["class"] });
  } catch (exc) {
    toast(errText(exc));
  }
}