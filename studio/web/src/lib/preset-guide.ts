/**
 * preset-guide.ts — 生成预设：独立引导页（#/preset-guide，单页一次展开）+「我的预设」chip。
 *
 * 用户口径（2026-12-19）：引导做成**独立页**、**无弹窗**（命令行式口径）、**一步一个动作**
 * （颗粒度对齐 LLM 装机向导那类九步 setup）：1 家族（候选表：缺 / 需 / 判 + 明细行）→
 * 2 权重 → 3 LoRA → 4 加速方式 → 5 尺寸 → 6 采样 → 7 进阶 → 8 附加 → 9 验证（试装载 /
 * 试跑出图）→ 10 保存。**缺口不是单独一步**：权重 / LoRA / 加速三步各自报自己的缺
 * （逐条列 + 一键补缺 + 取件进度；加速依赖 = adapter / vdn_stage 也在加速步自报）。
 * 出片在家族步后摆**引擎**（12-20 口径：外部引擎纳入引导；先家族再引擎 —— 目前只有
 * MiniMax H3 一个家族支持多引擎；步名用户口径叫引擎不叫提供方）：显式选 neolab / tela /
 * ComfyUI（永不自动路由），选中外部家摆引擎设置（与设置页同一份共用件
 * lib/provider-settings.ts，按引擎拆格：只摆那家的格、保存只写那家的键）；neolab
 * 专属的步（模型权重 / LoRA / 加速 / 高级）跟着收掉 —— 外部作业只吃提示词 / 尺寸 /
 * 时长 / 步数 / 种子，摆着就是误导。
 * 步数整合（12-20 二次口径：十步太多）；模型配置不拆步（三次口径：不管什么引擎就这个界面）：
 * 家族 → 引擎（出片）→ **模型**（模型根格 + 角色逐行挑 —— neolab 写预设 seed、外部家同一
 * 界面写覆盖设置 tela_* / comfyui_*（热生效）；LoRA 段外部家收掉；步名口径：叫模型不叫权重）
 * → 参数（步内 tab：出片三 tab 加速 / 采样（含高级）/ 尺寸；出图两 tab 采样（含
 * 高级）/ 尺寸）→ LLM（步名口径：就叫 LLM）→ 保存。
 * 步内 tab 切换（12-20 口径）：参数步（出片三 tab / 出图两 tab）、保存步（总结 / 验证 /
 * 管理，名字 / 提示词 / 保存行恒摆不藏 tab 后）与权重步角色 tab 用 tab 切区域；
 * Tab 键循环的是这些步的 tab，↑↓ 照旧行光标。
 * 生成页输入框下面本来就选了各种参数，「我的预设」浮层顶部内联保存行直接存当前这一发。
 * 同日原「开机向导」页并入本页。复用现成件，不写第二份：
 *  - 落点切换钮样式 = ns-wizard-step（原向导页那套 CSS）；
 *  - 参数控件 = composer.genParamChips 的同一副控件（值 / 词表 / 显隐一份实现），
 *    但引导页**直接展开铺成面**（模型面板内联 + 控件网格），不是点开才见的浮层；
 *  - 补缺 / 进度 = model-hub 队列（batchItems 判据 / shouldPollHub 轮询）；
 *  - 试装载 = engine.sessionLoad（家族出厂默认角色权重）+ openJobEvents SSE 收口。
 *
 * 「跑得动」引导：host 的 /studio/models/fit（预估 × 读数 → fits / may_run_slower / won't_fit /
 * unknown 四态，source 明账）；quant / dit / lora（逗号分隔路径）点名了就按所选模型精算
 * （2026-12-20 用户口径：跑得动要按所选模型算，不吃默认配置的峰预算）。
 * fit 只是引导参考，执行权在引擎（真不够运行期 vram_oom 显式拒）。
 *
 * 试跑 + 自动调优（可选档，仅出图页）：探针尺寸真发一发出图；仅 vram_oom 触发有界降档（≤2 次：
 * 先降 DiT 码制档 —— 家族 quant_formats 里更省的一档，int8 优先 —— 再减半画布，32 对齐、下限 512），
 * 每笔明账上屏；降档值写回面板，用户可见后才决定存不存。其他错误码 = 硬失败原码上屏，不动参数。
 */
import {
  engine, openJobEvents, studio,
  type FitVerdict, type GenPresetRow, type GenPresetVerify, type HubState,
  type JobSnapshot, type Manifest, type ModelGaps, type ModelLibraryRow,
} from "../engine";
import {
  applyStoredValues, chipPanel, errText, genParamChips, paramRow, type GenParamChips,
} from "../composer";
import { button, clear, el, numberInput, panel, textInput, textarea, toast } from "../ui";
import { t, tf } from "./i18n";
import { invalidateModelLibrary, libraryRows } from "./model-cache";
import { POLL_MS, downloadOf, isBrowseOnly } from "./model-hub";
import { gapItemsOf, missingItems } from "./model-gaps";
import { familyMatch, loraCandidates, quantOf, ROLE_LABEL, sizeText } from "./models-view";
import { icon } from "./icons";
import { probeSizeOf, shouldPollHub } from "./wizard";
import {
  familyShortName, frameGridOf, framesForSeconds, IMAGE_SIZE_CHOICES, SECOND_CHOICES, secondsOfFrames,
  VIDEO_SIZE_CHOICES, type GenParamSeed,
} from "./gen-params";
import { GEN_PRESETS, presetOptionOf, resolveRoleModel, type PresetFamilyInfo } from "./gen-presets";
import { getPreloadGate, warmPreload } from "./preload-gate";
import {
  deleteGenPreset, genPresetFits, presetRowOf, presetsOfPage, readGenPresets, saveGenPreset,
} from "./preset-store";
import { providerSettingsForm } from "./provider-settings";
import { llmSettingsForm } from "./llm-settings";
import type { PageContext } from "./registry";

/** 试跑的固定种子：对账用（每一发探针同一发，变了就说不清是参数还是种子的事）。 */
const TRIAL_SEED = 20261219;
/** 加速角色：不选对应加速方式就不算缺口（模型步不报、家族表不计），加速步按选中预设报。 */
const ACCEL_ROLES = ["adapter", "vdn_stage", "tae", "upscaler"];
function isAccelRole(role: string): boolean {
  return ACCEL_ROLES.includes(role);
}

/** 引擎提供方三档（出片专属）：标签与出片页模型面板那颗下拉同一份口径（显式选、永不自动路由）。 */
const PROVIDER_CHOICES: { value: string; label: string; title: string }[] = [
  { value: "neolab", label: t("neolab · 默认引擎"), title: t("自研引擎（缺省）：家族 / 权重 / LoRA / 加速都走后面的步") },
  { value: "tela", label: "tela", title: t("用户自装的外部引擎（BUSL-1.1）：cli / serve 两形态，模型由外部进程从模型根解析") },
  { value: "comfyui", label: "ComfyUI", title: t("用户自装的外部引擎（GPL-3.0）：只作客户端连接用户实例，件名喂实例的 extra_model_paths") },
];
/** 外部两家的逐角色覆盖设置键（2026-12-20 用户口径：不管什么引擎，模型配置就模型步
 *  这个界面 —— 同一份挑选也配 tela / ComfyUI）：tela 给模型根下相对路径；comfyui 给
 *  实例平面下相对件名（存前剥掉首段目录）。留空 = 台架基线 / 台架目录解析。 */
const PROVIDER_ROLE_SETTING: Record<string, { tela: string; comfyui: string }> = {
  dit: { tela: "tela_dit", comfyui: "comfyui_unet" },
  te: { tela: "tela_text_encoder", comfyui: "comfyui_clip" },
  video_vae: { tela: "tela_video_vae", comfyui: "comfyui_vae" },
  audio_vae: { tela: "tela_audio_vae", comfyui: "comfyui_audio_vae" },
  vae: { tela: "tela_video_vae", comfyui: "comfyui_vae" },
};

/** 角色对候选行的匹配：目录把视频 VAE 归在 `vae` 角色下、家族声明用 `video_vae` ——
 *  跨角色按名字认（video…vae），其余照原角色等。 */
function roleMatches(rowRole: string, role: string, name: string): boolean {
  if (rowRole === role) return true;
  return role === "video_vae" && rowRole === "vae" && /video[_-]?vae/i.test(name);
}

/** 生成页 → 引导页交棒：跳转前把面板当前值 stash 进来，引导页起手就拿它当起点
 *  （引导页控件是独立实例，不交棒就从出厂档起，页面上选好的加速/参数全丢）。 */
let guideSeed: GenParamSeed | null = null;
export function stashGuideSeed(seed: GenParamSeed): void {
  guideSeed = seed;
}
function takeGuideSeed(): GenParamSeed | null {
  const s = guideSeed;
  guideSeed = null;
  return s;
}
/** 自动降档上限（用户口径：≤2 次，每笔明账上屏）。 */
const TUNE_MAX = 2;
/** DiT 码制的「更省」优先序：int8 最省 —— 词表仍在家族 quant_formats 里，这里只排先后。 */
const QUANT_CHEAP_FIRST = ["int8", "fp8", "nvfp4", "bf16"];

/* ---------- fit 徽标（家族去重缓存） ---------- */
const fitCache = new Map<string, FitVerdict>();

/** 选中的 LoRA 件路径（逗号分隔，host 同口径拆开加驻留）：跑得动按所选模型算（2026-12-20 口径）。 */
function loraPathsOf(built: GenParamChips): string {
  return built.model.loras().map((l) => String(l.path ?? "")).filter(Boolean).join(",");
}

function fetchFit(family: string, quant = "", dit = "", lora = ""): Promise<FitVerdict | null> {
  const fam = String(family ?? "").trim();
  if (!fam) return Promise.resolve(null);
  const key = `${fam}|${quant}|${dit}|${lora}`;
  const hit = fitCache.get(key);
  if (hit) return Promise.resolve(hit);
  return studio.modelsFit({ family: fam, quant: quant || undefined, dit: dit || undefined, lora: lora || undefined })
    .then((v) => { fitCache.set(key, v); return v; })
    .catch(() => null);
}

function fitBadge(v: FitVerdict | null): HTMLElement {
  if (!v) return el("span", { class: "ns-wizard-note", text: t("判中…") });
  const cls = v.verdict === "fits" ? "ns-wizard-ok"
    : v.verdict === "won't_fit" ? "ns-wizard-bad" : "ns-wizard-note";
  const label = v.verdict === "fits" ? t("跑得动")
    : v.verdict === "may_run_slower" ? t("可能跑得慢（要卸内存/分页）")
      : v.verdict === "won't_fit" ? t("跑不动（显存 + 内存空闲都不够）") : t("判不出");
  const bits = [v.basis, `source=${v.source}`];
  if (v.need_mib !== null) bits.push(tf("需 {0} MiB", v.need_mib));
  if (v.vram_free_mib !== null) bits.push(tf("显存空闲 {0} MiB", v.vram_free_mib));
  if (v.host_free_mib !== null) bits.push(tf("内存空闲 {0} MiB", v.host_free_mib));
  return el("span", { class: cls, text: t("本机：") + label, attrs: { title: bits.join(" · ") } });
}

/** DiT 档降档阶梯：家族 quant_formats 里更省的一档（int8 优先），没有更省档给空串。 */
function cheaperQuantOf(current: string, quants: string[]): string {
  for (const q of QUANT_CHEAP_FIRST) {
    if (q !== current && quants.includes(q)) return q;
  }
  return "";
}

/** 画布减半：32 对齐、下限 512（用户口径）；已到下限给 0 = 无可再减。 */
function halvedSide(v: number): number {
  const next = Math.max(512, Math.max(32, Math.round(v / 2 / 32) * 32));
  return next < v ? next : 0;
}

/** 作业跑到终态：SSE 收口（与预装载探针同一口径），流断按失败算（码原样上屏）。 */
function awaitJob(jobId: string): Promise<{ status: string; code: string; error: string }> {
  return new Promise((resolve) => {
    const stop = openJobEvents(jobId, (_kind, snap) => {
      const status = String(snap.status ?? "");
      if (status === "succeeded" || status === "failed" || status === "cancelled") {
        stop();
        resolve({ status, code: String(snap.code ?? ""), error: String(snap.error ?? "") });
      }
    }, () => {
      stop();
      resolve({ status: "failed", code: "events_stream_dropped", error: t("进度流断开") });
    });
  });
}

/* ============ 引导页（#/preset-guide?kind=image|video） ============ */

export async function renderPresetGuide(hostEl: HTMLElement, ctx: PageContext = { query: {} }): Promise<void> {
  clear(hostEl);
  let kind: "image" | "video" = ctx.query.kind === "video" ? "video" : "image";
  const page = panel(t("新建预设（引导）"), t("选模型 → 挑参数 → 存成一发预设；存下即把缺的排进下载，留在本页看进度"));
  hostEl.appendChild(page.root);

  let manifest: Manifest | null = null;
  let manifestErr = "";
  let fams: string[] = [];
  let gaps: ModelGaps | null = null;
  let gapsErr = "";
  /** 模型清单（实扫）读失败的明账：软注记一行 + title 全文，不把引擎原样 dump 摆成行 */
  let rowsErr = "";
  /** 实扫唯一入口：失败把明账记进 rowsErr（软注记上屏），候选回空不炸步 */
  function freshRows(): Promise<ModelLibraryRow[]> {
    return libraryRows(true).catch((exc) => { rowsErr = errText(exc); return [] as ModelLibraryRow[]; });
  }
  let hubState: HubState | null = null;
  /** 已看过的「已补几条」：变大 = 这一轮落位了一发 —— 缺口清单与实扫候选都要重读，
   *  不重读这一步就停在旧缺口上（下完的件还摆「缺 · 必需」）。 */
  let hubDoneSeen = 0;
  let family = "";
  let chips: GenParamChips | null = null;
  let rowsPromise: Promise<ModelLibraryRow[]> | null = null;
  let fit: FitVerdict | null = null;
  let busy = false;
  let nameTouched = false;
  let promptTouched = false;
  let loadRun: { status: string; verify: GenPresetVerify | null; code: string } = { status: "idle", verify: null, code: "" };
  let runRun: { status: string; verify: GenPresetVerify | null; code: string; notes: string[] } =
    { status: "idle", verify: null, code: "", notes: [] };
  let hubTimer: ReturnType<typeof setInterval> | null = null;
  /* 提供方步（出片专属）：注册表探测态与设置现值都是懒读（探测有 HTTP 超时，不摆在别的步上白等）。 */
  let providersState: Array<{
    id: string; available: boolean; mode: string;
    proc?: { running: boolean; ready: boolean | null; port: number; started_at: number; exe_set: boolean };
  }> | null = null;
  let providersErr = "";
  let settingsCur: Record<string, unknown> | null = null;
  let settingsErr = "";
  /* 引擎设置 / LLM 设置的表单壳建一回就用同一枚：draw() 重画（异步探测落定 / 换步）不把
   * 用户填了一半的输入顶掉 —— 值住在元素上，重 append 不丢。 */
  let providerFormEl: HTMLElement | null = null;
  let providerFormSettings: Record<string, unknown> | null = null;
  /** 表单壳按选中引擎拆格（2026-12-20 口径）：换引擎要重拆，壳跟着换 */
  let providerFormProvider = "";
  let llmFormEl: HTMLElement | null = null;

  const stepsBar = el("div", { class: "ns-wizard-steps" });
  const body = el("div", { class: "ns-preset-guide-body" });
  // 顶行：落点 + 上一步/退出；步骤条在其下 —— 步骤只作键盘定位/滚动锚点，
  // 鼠标点击不受步骤限制：全部段落一次展开在页上
  const topBar = el("div", { class: "ns-wizard-row ns-preset-kind-bar" });
  /** 键盘操作提示（顶栏一行与页底提示同一口径）：↑↓ 行光标 / Tab 步内 tab /
   *  Enter 确认 / ←→ 换步 / Esc 退出 —— 滚到底顶栏提示看不见，页底补同一句。 */
  const KBD_HINT = t("↑↓ 选行 · Tab 切换步内 tab · Enter 确认 / 下一步 · ←→ 换步 · Esc 退出");
  page.body.appendChild(topBar);
  page.body.appendChild(stepsBar);
  page.body.appendChild(body);
  let stepId = "";

  function paintTopBar(): void {
    topBar.replaceChildren(
      el("span", { class: "ns-wizard-label", text: t("落点") }),
      el("span", { text: kind === "image" ? t("出图") : t("出片") }),
      el("span", { class: "ns-wizard-note ns-guide-kbd-hint", text: KBD_HINT }),
      el("div", { class: "ns-wizard-nav-gap" }),
      el("button", {
        class: "btn btn-ghost",
        text: t("恢复默认"),
        attrs: {
          type: "button",
          title: t("只读：点一下重新初始化回家族出厂默认（模型自动 / LoRA 出厂 / 加速默认 / 参数出厂）"),
        },
        on: { click: () => reinitFactory() },
      }),
      button(t("退出引导"), () => leave()),
    );
  }

  /* ---------- 键盘（命令行式操作）：↑↓ 选行 / Enter 确认 / ←→ 移段 / Esc 退出 ----------
   *  高亮只有一处：光标行（底色 + 加粗）；光标按段登记（rowSets），键盘作用于当前段。
   *  鼠标点击不受步骤限制：段落全展开在页上，步骤条只作锚点。 */
  let rowEls: HTMLElement[] = [];
  let rowIdx = -1;
  /** 点过的那一行（角色 + 文件名）：重画后光标跟到它，选中位置不丢 */
  let touchedRow: { role: string; name: string } | null = null;
  /** LoRA 步点过的那一行下标：重画后光标跟到它（多选没有单一「选中行」） */
  let touchedLoraIdx = -1;
  /** 模型步 tab 选中位（组 id）：默认主模型，换家族回默认 */
  let weightsRole = "";
  /** 每段的键盘行集合（stepId → rows + 光标初位）：一步一注册（LoRA 已是权重段的角色 tab，
   *  不再有两段）。 */
  const rowSets = new Map<string, { rows: HTMLElement[]; idx: number }>();
  function registerRows(id: string, rows: HTMLElement[], idx: number): void {
    rowSets.set(id, { rows, idx: idx >= 0 ? idx : (rows.length ? 0 : -1) });
    if (id === stepId) applyCursor();
  }
  function applyCursor(): void {
    const set = rowSets.get(stepId);
    rowEls = set?.rows ?? [];
    rowIdx = set?.idx ?? -1;
    markRows();
  }
  function gotoStep(id: string): void {
    stepId = id;
    draw();
  }
  function markRows(): void {
    rowEls.forEach((r, i) => r.classList.toggle("is-kb", i === rowIdx));
    if (rowIdx >= 0 && rowEls[rowIdx]) rowEls[rowIdx].scrollIntoView({ block: "nearest" });
  }

  /** 名字过滤框：模型/LoRA 候选多，按子串筛（不重画列表，只藏不匹配行，焦点不丢）；
   *  整组行都藏了连组标题一起藏。 */
  function makeFilter(placeholder: string, entries: { row: HTMLElement; box?: HTMLElement; text: string }[]): HTMLElement {
    const input = textInput("");
    input.setAttribute("placeholder", placeholder);
    input.addEventListener("input", () => {
      const q = input.value.trim().toLowerCase();
      const boxHidden = new Map<HTMLElement, boolean>();
      for (const e of entries) {
        const hit = !q || e.text.toLowerCase().includes(q);
        e.row.style.display = hit ? "" : "none";
        if (e.box) boxHidden.set(e.box, (boxHidden.get(e.box) ?? true) && !hit);
      }
      for (const [box, hidden] of boxHidden) box.style.display = hidden ? "none" : "";
    });
    return input;
  }
  function onKey(e: KeyboardEvent): void {
    const tag = e.target instanceof HTMLElement ? e.target.tagName : "";
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return; // 不抢输入框的键
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      if (!rowEls.length) return;
      rowIdx = e.key === "ArrowDown"
        ? Math.min(rowEls.length - 1, rowIdx + 1)
        : Math.max(0, rowIdx - 1);
      markRows();
      e.preventDefault();
    } else if (e.key === "Enter") {
      if (rowEls.length && rowIdx >= 0) rowEls[rowIdx].click();
      else if (stepId !== "save") { const ids = stepIds(); gotoStep(ids[ids.indexOf(stepId) + 1] ?? stepId); }
      else void doSave();
      e.preventDefault();
    } else if (e.key === "Tab") {
      // 步内 tab 切换（2026-12-20 口径）：Tab 循环当前步的 tab（权重角色 tab / 参数 /
      // 保存 / 提供方外部段），Shift+Tab 反向；↑↓ 照旧是行光标，两套键各管各的。
      // 没 tab 的步不 preventDefault：Tab 留给浏览器焦点导航。
      const list = subTabLists.get(stepId);
      if (list && list.length > 1) {
        const i = list.findIndex((x) => x.id === subTabCurrent(stepId));
        const next = list[(i + (e.shiftKey ? -1 : 1) + list.length) % list.length];
        setSubTab(stepId, next.id);
        draw();
        e.preventDefault();
      }
    } else if (e.key === "ArrowRight") {
      if (stepId !== "save") { const ids = stepIds(); gotoStep(ids[ids.indexOf(stepId) + 1] ?? stepId); }
      e.preventDefault();
    } else if (e.key === "ArrowLeft") {
      const ids = stepIds();
      const i = ids.indexOf(stepId);
      if (i > 0) gotoStep(ids[i - 1]);
      e.preventDefault();
    } else if (e.key === "Escape") {
      leave();
    }
  }
  window.addEventListener("keydown", onKey);

  /** 选家族 = 选落点：家族表里出图出片并排列，点中谁落点跟谁走（chips 按落点重建）。 */
  function selectFamily(id: string): void {
    const nextKind = manifest?.media[id] === "video" ? "video" : "image";
    family = id;
    weightsRole = "";
    if (nextKind !== kind) {
      kind = nextKind;
      chips?.dispose();
      chips = null;
      stepId = "family";
      loadRun = { status: "idle", verify: null, code: "" };
      runRun = { status: "idle", verify: null, code: "", notes: [] };
      nameTouched = false;
    }
    // 同落点换家族：控件还在，直接换（换落点重建那条路靠 seed 落家族）
    if (chips) chips.model.setFamily(id);
    history.replaceState(null, "", `#/preset-guide?kind=${kind}`);
    paintTopBar();
    draw();
  }

  function cleanup(): void {
    if (hubTimer !== null) { clearInterval(hubTimer); hubTimer = null; }
    window.removeEventListener("keydown", onKey);
  }
  /** 离开引导页：回这一 kind 的生成页（预设已落库，钉回走「我的预设」chip 或 ?use= 深链）。 */
  function leave(query = ""): void {
    cleanup();
    location.hash = `#/${kind}${query}`;
  }
  window.addEventListener("neo:page-leave", cleanup, { once: true });

  async function loadSide(): Promise<void> {
    try { gaps = await engine.modelGaps(); gapsErr = ""; } catch (exc) { gaps = null; gapsErr = errText(exc); }
    try { hubState = await engine.modelHubState(); } catch { hubState = null; }
    hubDoneSeen = Number(hubState?.done_count ?? 0);
    draw();
  }

  function refreshFit(fam: string, quant = "", dit = "", lora = ""): void {
    fit = null;
    drawFitOnly();
    void fetchFit(fam, quant, dit, lora).then((v) => { fit = v; drawFitOnly(); });
  }
  /** fit 徽标那一格单独重画（不整面重画：面板开着时重画会把输入焦点顶掉）。 */
  let fitSlot: HTMLElement | null = null;
  function drawFitOnly(): void {
    if (!fitSlot || !fitSlot.isConnected) return;
    fitSlot.replaceChildren(fitBadge(fit));
  }

  /* ---------- 提供方步（出片专属）：显式选家 + 外部两家的引擎设置与模型路径 ---------- */
  /** 外部引擎选中没有（tela / comfyui）：选中时 neolab 专属的步（模型 / LoRA / 加速 / 高级）不摆。 */
  function externalSelected(): boolean {
    const p = chips?.model.provider() ?? "";
    return kind === "video" && (p === "tela" || p === "comfyui");
  }

  /** 注册表探测懒读（探测有 HTTP 超时，不在别的步上白等）：读一回缓存住，失败说破不装绿。 */
  function ensureProviders(): void {
    if (providersState !== null || providersErr) return;
    void engine.providers().then((res) => {
      providersState = res.providers.map((p) => ({
        id: p.id, available: p.available, mode: p.mode, proc: p.proc,
      }));
      if (stepId === "provider") draw();
    }).catch((exc) => {
      providersErr = errText(exc);
      if (stepId === "provider") draw();
    });
  }
  /** 设置现值懒读（提供方步的引擎设置表单与模型步的模型根格都要现值打底）。 */
  function ensureSettings(): void {
    if (settingsCur !== null || settingsErr) return;
    void engine.settings().then((s) => {
      settingsCur = s;
      if (stepId === "provider" || stepId === "weights") draw();
    }).catch((exc) => {
      settingsErr = errText(exc);
      if (stepId === "provider" || stepId === "weights") draw();
    });
  }

  /** 模型根格（模型步最前，2026-12-20 用户口径：模型配置统一摆模型步、根是第一格）：根是唯一真源（R6）——
   *  模型清单、模型路径、缺口判定都从它解析；新机器自动探测认不出就在这钉值。根错了下面
   *  缺 / 需 / 判全错，先配根再挑件。改要重启才生效（RESTART_KEYS），注记说破不假装当场；
   *  存后模型清单与 fit 徽标跟新根重解析。写侧显式拒（ROOT_KEYS：填了要真实存在）。
   *  一行摆完（2026-12-20 用户口径：精简，一行足够）：R6 那段进 title，不占行。 */
  function paintModelRootBox(built: GenParamChips): HTMLElement {
    ensureSettings();
    const box = el("div", {});
    if (settingsErr) {
      box.appendChild(el("div", { class: "ns-wizard-bad", text: `${t("设置读不到")}：${settingsErr}` }));
      return box;
    }
    if (settingsCur === null) {
      box.appendChild(el("div", { class: "ns-wizard-note", text: t("读取设置中…") }));
      return box;
    }
    const input = textInput(String(settingsCur.model_root ?? ""));
    input.classList.add("ns-guide-quiet");
    const saveBtn = button(t("保存"), async () => {
      const value = input.value.trim();
      if (!value) { toast(t("模型根不能为空")); return; }
      try {
        await engine.saveSettings({ model_root: value });
        toast(t("已保存 · 重启后生效（模型清单与模型路径按新根重解析）"));
        // 模型清单与 fit 徽标跟新根重解析：清单重读、徽标重评
        rowsErr = "";
        rowsPromise = freshRows();
        const quant = built.rows.quant.hidden ? "" : built.controls.quant.value;
        const dit = built.model.dit().split(/[\\/]/).pop() ?? "";
        refreshFit(built.family(), quant, dit, loraPathsOf(built));
        draw();
      } catch (exc) {
        toast(errText(exc));
      }
    }, "primary");
    box.appendChild(el("div", {
      class: "ns-wizard-row",
      attrs: { title: t("模型权重唯一真源（R6）：模型清单、模型路径、缺口判定都从它解析；新机器自动探测认不出就在这钉值。改要重启才生效。") },
    }, [
      el("span", { class: "ns-wizard-label", text: t("模型根") }),
      input,
      saveBtn,
      el("span", { class: "ns-wizard-note", text: tf("当前来源：{0}", String(settingsCur.model_root_source ?? "-")) }),
    ]));
    return box;
  }

  /** 提供方步：三行显式选（永不自动路由）；选中外部家时摆引擎设置（共用件）与模型路径
   *  （外部进程实际吃哪几枚件，host 同一判据解析）。neolab 不摆设置与外部路径 —— 它吃的是
   *  后面几步钉的权重。 */
  function paintProvider(sec: HTMLElement, built: GenParamChips): void {
    ensureProviders();
    ensureSettings();
    sec.appendChild(el("div", { class: "ns-guide-sec-title" }, [el("span", { text: t("引擎提供方") })]));
    sec.appendChild(el("div", {
      class: "ns-wizard-note",
      text: t("外部提供方目前只支持 MiniMax H3 家族（先定家族、再选提供方）；只作出片。显式选、永不自动路由：不可用的家生成时后端按显式失败码拒（不静默换家）。"),
    }));
    const cur = built.model.provider() || "neolab";
    const kbRows: HTMLElement[] = [];
    for (const opt of PROVIDER_CHOICES) {
      const st = providersState?.find((p) => p.id === opt.value);
      const on = cur === opt.value;
      const rowEl = el("button", {
        class: "ns-chip-list-row",
        attrs: { type: "button", title: opt.title },
      }, [
        el("span", {
          class: on ? "ns-chip-list-row-text ns-wizard-ok" : "ns-chip-list-row-text",
          text: opt.label,
        }),
        el("span", {
          class: on ? "ns-wizard-ok" : "ns-wizard-note",
          // 只说可用 / 不可用，不摆 cli / serve 形态徽标（2026-12-20 用户口径：
          // 摆 cli 看着像只能用 cli；两形态的口径在行 title 里说破）
          text: providersErr ? t("探测失败")
            : st === undefined ? t("探测中…")
              : st.available ? t("可用")
                // comfyui 连不上 = 未启动（只是没起，可主动起），不叫不可用
                : st.proc && !st.proc.running ? t("未启动")
                  : st.proc?.running ? t("启动中…")
                    : t("不可用"),
        }),
      ]);
      rowEl.addEventListener("click", () => {
        if (built.model.provider() === opt.value) return;
        built.model.setProvider(opt.value);
        // 换家要重收步数（外部家收掉 neolab 专属步）与设置 / 路径段：整面重画
        draw();
      });
      kbRows.push(rowEl);
      sec.appendChild(rowEl);
    }
    registerRows("provider", kbRows, PROVIDER_CHOICES.findIndex((o) => o.value === cur));
    if (cur === "neolab") {
      // neolab 不摆引擎设置 / 模型路径（它吃的是后面几步钉的权重）：设置段整块不摆
      return;
    }

    sec.appendChild(el("div", {
      class: "ns-guide-detail",
      text: t("外部作业只吃提示词 / 尺寸 / 时长 / 步数 / 种子：家族 / 权重 / LoRA / 加速不随外部作业发（生成页也显式拒加速 adapter）。"),
    }));

    // 引擎设置（设置页同一份共用件，按选中引擎拆格：只摆那家的格 + 那家的模型路径 + 保存 +
    // 状态行；热生效，存完 provider 缝下一发就认）。模型路径并进设置里统一摆（2026-12-20
    // 用户口径），不再单独一枚 tab
    const settingsBox = el("div", {});
    sec.appendChild(settingsBox);
    if (settingsErr) {
      settingsBox.appendChild(el("div", { class: "ns-wizard-bad", text: `${t("设置读不到")}：${settingsErr}` }));
    } else if (settingsCur === null) {
      settingsBox.appendChild(el("div", { class: "ns-wizard-note", text: t("读取设置中…") }));
    } else {
      // 表单壳建一回就用同一枚（settingsCur 只赋值一次）：重画不重建，填了一半的输入不丢；
      // 换引擎重拆格（providerFormProvider 跟着换）
      if (providerFormEl === null || providerFormSettings !== settingsCur
        || providerFormProvider !== cur) {
        providerFormEl = providerSettingsForm(
          settingsCur, cur === "tela" || cur === "comfyui" ? cur : undefined,
        ).el;
        providerFormSettings = settingsCur;
        providerFormProvider = cur;
      }
      settingsBox.appendChild(providerFormEl);
    }
  }

  /* ---------- 一步一个动作：家族表 / 权重表 / 缺口 / 尺寸 / 采样 / 验证 / 保存 ---------- */
  /** 家族步行上徽标的判（出厂档）：明细行跟它同源，省得行与明细打自己脸 */
  const rowFit = new Map<string, FitVerdict>();
  /** 家族步：候选表（家族 | 缺 | 需 | 判），点一行换家族；底部明细行说破选中那一家的口径。
   *  顶部「现有预设」入口（STRATA 式 Start from a saved preset）：点一行载进流程跳验证步。
   *  模型根格不在这里（2026-12-20 用户口径：模型配置统一摆模型步，根摆最前）。 */
  function paintFamily(sec: HTMLElement, built: GenParamChips): void {
    clear(sec);
    sec.appendChild(el("div", { class: "ns-guide-sec-title" }, [el("span", { text: t("家族") })]));
    const entry = el("div", {});
    sec.appendChild(entry);
    void readGenPresets(studio).then((rows) => {
      if (!sec.isConnected) return;
      clear(entry);
      entry.appendChild(el("div", { class: "ns-guide-sec-title" }, [el("span", { text: t("现有预设") })]));
      // STRATA 式入口：不分落点全列（同落点的排前），行上带落点徽标；载入时落点跟着换
      const mine = [...rows].sort((a, b) => (a.page === kind ? 0 : 1) - (b.page === kind ? 0 : 1));
      if (!mine.length) {
        // 空也摆一段说破位置：没存过就去末步存，存完这里就有入口（STRATA 式入口不藏）
        entry.appendChild(el("div", { class: "ns-wizard-note", text: t("还没有存过：末步保存后这里列出来，点一行载入进流程") }));
        return;
      }
      const vlist = el("div", { class: "ns-guide-vlist" });
      for (const row of mine.slice(0, 8)) {
        const rowEl = el("button", {
          class: "ns-chip-list-row",
          attrs: { type: "button", title: t("载入这一发进流程") },
        }, [
          el("span", { class: "ns-chip-list-row-text", text: presetRowOf(row) }),
          row.page === kind ? null : el("span", {
            class: "ns-wizard-note",
            text: row.page === "video" ? t("出片") : t("出图"),
          }),
          el("span", {
            class: "ns-wizard-note",
            text: row.verify ? (row.verify.ok ? t("验证过") : t("验证未过")) : t("没验过"),
          }),
        ]);
        rowEl.addEventListener("click", () => {
          // 落点跟预设走：出图↔出片换落点 = 控件整套重建（families / 词表不同）
          if (row.page !== kind) {
            kind = row.page;
            chips?.dispose();
            chips = null;
            fams = Object.keys(manifest?.families ?? {});
            history.replaceState(null, "", `#/preset-guide?kind=${kind}`);
            paintTopBar();
          }
          const fresh = ensureChips();
          const fam = String(row.seed.family ?? "");
          if (fam && fam !== fresh.family()) fresh.model.setFamily(fam);
          applyStoredValues({ chips: fresh, seed: row.seed });
          // 保存步没铺过就没有 promptBox（let 声明未赋值）：别往 undefined 上写 value
          promptVal = String(row.prompt ?? "");
          if (promptBox) promptBox.value = promptVal;
          toast(tf("已载入预设「{0}」", row.name));
          // 不自动跳步：载入后停在本步，用户自己决定往哪走（步骤条可点回）
          draw();
        });
        vlist.appendChild(rowEl);
      }
      entry.appendChild(vlist);
    });
    const cur = built.family();
    const detail = el("div", { class: "ns-guide-detail" });
    const kbRows: HTMLElement[] = [];
    sec.appendChild(el("div", { class: "ns-guide-table-head" }, [
      el("span", { text: t("家族") }), el("span", { text: t("落点") }), el("span", { text: t("缺") }),
      el("span", { text: t("需（RAM + VRAM）") }), el("span", { text: t("判") }),
    ]));
    for (const id of fams) {
      const missCell = el("span", { class: "ns-guide-cell" });
      const needCell = el("span", { class: "ns-guide-cell" });
      const verdictCell = el("span", { class: "ns-guide-cell" });
      const miss = gaps ? missingItems(gapItemsOf(gaps, id))
        .filter((item) => item.role !== "lora" && !isAccelRole(item.role)) : null;
      missCell.textContent = miss
        ? tf("缺 {0} 项 · {1} GB", miss.length, miss.reduce((s, i) => s + Number(i.size_gb ?? 0), 0).toFixed(1))
        : t("缺口还没读到…");
      const row = el("button", {
        class: "ns-guide-table-row",
        attrs: { type: "button" },
      }, [
        el("span", { class: "ns-guide-cell ns-guide-cell-name", text: familyShortName(manifest?.families[id]?.display) || id }),
        el("span", { class: "ns-guide-cell", text: manifest?.media[id] === "video" ? t("出片") : t("出图") }),
        missCell, needCell, verdictCell,
      ]);
      row.addEventListener("click", () => {
        if (id === cur) return;
        selectFamily(id);
      });
      kbRows.push(row);
      sec.appendChild(row);
      void fetchFit(id).then((v) => {
        if (v) rowFit.set(id, v);
        if (!needCell.isConnected) return;
        needCell.textContent = v?.need_mib !== null && v?.need_mib !== undefined
          ? `${(v.need_mib / 1024).toFixed(1)} GB` : "—";
        const verdict = v?.verdict === "fits" ? t("跑得动")
          : v?.verdict === "may_run_slower" ? t("可能慢")
            : v?.verdict === "won't_fit" ? t("跑不动") : t("判不出");
        const rec = miss !== null && miss.length === 0 && v?.verdict === "fits";
        verdictCell.textContent = rec ? `${verdict}（${t("推荐")}）` : verdict;
      });
    }
    const spec = manifest?.families[cur];
    // 明细行与行上徽标同源（出厂档判）：别行上说跑得动、明细说 may_run_slower 打自己脸
    const dv = rowFit.get(cur) ?? fit;
    detail.textContent = [
      familyShortName(spec?.display) || cur,
      tf("{0} 个角色权重", (spec?.roles ?? []).length),
      dv ? `${t("本机：")}${dv.verdict} · ${dv.basis} · source=${dv.source}` : "",
    ].filter(Boolean).join(" · ");
    sec.appendChild(detail);
    registerRows("family", kbRows, fams.indexOf(cur));
  }

  /** 参数步（2026-12-20 口径收敛：还是 tab 形式）：出片三 tab = 加速 / 采样（含高级）/
   *  尺寸；出图两 tab = 采样（含高级）/ 尺寸。高级参数跟采样同块（灰组标题当子标签）；
   *  外部家选中时加速 tab 与高级收掉（外部作业不吃这套）。 */
  function paintParamsStep(sec: HTMLElement, built: GenParamChips): void {
    const tabs: { id: string; label: string }[] = [];
    if (kind === "video" && !externalSelected() && accelApplicable()) tabs.push({ id: "accel", label: t("加速方式") });
    tabs.push({ id: "sampling", label: t("采样") });
    tabs.push({ id: "size", label: t("尺寸") });
    sec.appendChild(subTabBar("params", tabs));
    const active = subTabActive("params", tabs);
    if (active === "accel") {
      paintAccel(sec, built);
      return;
    }
    if (active === "size") {
      paintSize(sec, built);
      return;
    }
    // 采样 tab：采样行 + 高级参数同块（采样相关 / 出片专属 / 负向折叠当子标签）
    paintSampling(sec, built);
    if (!externalSelected()) paintAdvanced(sec, built);
  }

  /** 模型步（基座权重 + LoRA 角色 tab；步名用户口径 2026-12-20 叫模型，大家更熟悉）：
   *  角色 tab 一面摆 —— 基座角色逐行挑钉、LoRA tab 多选；各自报自己的缺；
   *  选中区统一摆基座当前钉 + 选中的 LoRA（切不切 tab 都看得见选了什么）。 */
  /** 模型步（2026-12-20 用户口径：不管什么引擎，模型配置就这个界面）：根格最前 + 角色
   *  逐行挑；neolab 的挑选写预设 seed，外部家同一界面写覆盖设置（tela_* / comfyui_*，
   *  热生效）；LoRA 段外部家收掉（作业不吃 LoRA）。 */
  function paintWeights(sec: HTMLElement, built: GenParamChips): void {
    // 模型根格摆最前（根错了下面缺 / 需 / 判全错，先配根再挑件）
    sec.appendChild(paintModelRootBox(built));
    // tela 的兼容边界说破（台架实测口径，Studio 没有逐件检测）：选了不认的件提交显式失败
    if (built.model.provider() === "tela") {
      sec.appendChild(el("div", {
        class: "ns-wizard-note",
        text: t("tela 兼容受台架实测规则约束：DiT 认 pruned int8 convrot（全件缺 fused qkv key 必炸）；quant 参数钉死 dit / text = int8（音频 VAE 缺省 fp32）；serve 首版只吃 t2va。选了不认的件或码制提交时显式失败，不静默换件。"),
      }));
    }
    const ext = externalSelected();
    // 这段自有壳：读取 placeholder 换掉时只清这壳 —— 合并步里清共享 sec 会把邻段擦掉
    const wrap = el("div", {});
    sec.appendChild(wrap);
    wrap.appendChild(el("div", { class: "ns-wizard-note", text: t("读取模型清单…") }));
    const rowsP: Promise<ModelLibraryRow[]> = rowsPromise ?? Promise.resolve([] as ModelLibraryRow[]);
    void rowsP.then((rows) => {
      if (!wrap.isConnected) return;
      clear(wrap);
      const fam = built.family();
      const spec = manifest?.families[fam];
      const current = built.model.models();
      const providerOf = built.model.provider();
      /** 当前选中：neolab 读面板（预设 seed）；外部读覆盖设置（同一界面、不同存储）。 */
      const curOf = (role: string): string => {
        if (!ext) return current[role] ?? "";
        const m = PROVIDER_ROLE_SETTING[role];
        return m ? String(settingsCur?.[providerOf === "tela" ? m.tela : m.comfyui] ?? "") : "";
      };
      /** 写选中：neolab 写面板；外部写覆盖设置（热生效；comfyui 剥首段目录给相对件名）。 */
      const setCur = (role: string, name: string, rel: string): void => {
        if (!ext) {
          built.model.setRole(role, name);
          touchedRow = { role, name };
          draw();
          return;
        }
        const m = PROVIDER_ROLE_SETTING[role];
        const key = m ? (providerOf === "tela" ? m.tela : m.comfyui) : "";
        if (!key) return;
        const value = rel ? (providerOf === "comfyui" ? rel.replace(/^[^/\\]+[\\/]/, "") : rel) : "";
        void engine.saveSettings({ [key]: value }).then((res) => {
          settingsCur = res.settings;
          draw();
        }).catch((exc) => toast(errText(exc)));
      };
      // 基座角色：LoRA 是权重段里的一枚角色 tab（用户口径 2026-12-20：LoRA 也是「挑哪几枚件」，
      // 挂在基座角色旁边当 tab）；加速角色（adapter / vdn_stage / tae / upscaler）归加速步
      const baseRoles = (spec?.roles ?? []).filter((r) => r.role !== "lora" && !isAccelRole(r.role));
      // tab 分组：两个解码器并成一枚「解码器」tab（各自一枚又多空一行），其余角色各一枚
      const groups: { id: string; label: string; members: string[] }[] = [];
      for (const r of baseRoles) {
        const id = r.role === "video_vae" || r.role === "audio_vae" || r.role === "vae"
          ? "vae" : r.role;
        let g = groups.find((x) => x.id === id);
        if (!g) {
          g = { id, label: id === "vae" ? t("解码器") : plainRole(r.role), members: [] };
          groups.push(g);
        }
        g.members.push(r.role);
      }
      // LoRA tab 恒在尾上（仅 neolab：外部作业不吃 LoRA，tab 收掉）
      if (!ext) groups.push({ id: "lora", label: t("LoRA"), members: ["lora"] });
      // Tab 循环的账本：角色 tab 清单登记（画不画条都登记，单组时循环自然 no-op）
      subTabLists.set("weights", groups.map((g) => ({ id: g.id, label: g.label })));
      // 默认主模型；这发家族没声明 dit 就退第一组
      const active = groups.find((g) => g.id === weightsRole)
        ?? groups.find((g) => g.id === "dit") ?? groups[0];
      const kbRows: HTMLElement[] = [];
      const onFlags: boolean[] = [];
      const filterEntries: { row: HTMLElement; box?: HTMLElement; text: string }[] = [];
      const filterEl = makeFilter(t("按名字过滤"), filterEntries);
      filterEl.classList.add("ns-guide-sec-filter");
      wrap.appendChild(el("div", { class: "ns-guide-sec-title" }, [
        el("span", { text: t("模型（逐行挑）") }), filterEl,
      ]));
      // 角色小 tab：一次只摆一组的候选（全角色竖着叠一堵墙太高）
      if (groups.length > 1) {
        const tabs = el("div", { class: "ns-guide-tabs" });
        for (const g of groups) {
          const tab = el("button", {
            class: active && g.id === active.id ? "ns-guide-tab on" : "ns-guide-tab",
            attrs: { type: "button" },
            text: g.label,
          });
          tab.addEventListener("click", () => {
            if (weightsRole === g.id) return;
            weightsRole = g.id;
            draw();
          });
          tabs.appendChild(tab);
        }
        wrap.appendChild(tabs);
      }
      // LoRA tab：候选多选 toggles（新勾上的发默认强度 1），lora 的缺自报；
      // 选中区是统一的（基座 + LoRA 一面摆，见下面 selBox）—— 切不切 tab 都看得见选了什么
      if (active && active.id === "lora") {
        const on = new Set(built.model.loras().map((l) => String(l.path ?? "")));
        const list = loraCandidates(rows, fam);
        if (!list.length) {
          wrap.appendChild(el("div", { class: "ns-wizard-note", text: t("这一家在本机还没有 LoRA：到模型库补") }));
        }
        const vlist = el("div", { class: "ns-guide-vlist" });
        for (const r of list.slice(0, 40)) {
          const path = String(r.path ?? "");
          const idx = kbRows.length;
          const row = modelRow(
            String(r.name ?? ""), path, on.has(path),
            [quantOf(r), sizeText(r.size_gb)].filter(Boolean).join(" · "),
            () => {
              touchedLoraIdx = idx;
              // applySeed 只加不删：取消 = 先算好剩下那几发，清行后钉回剩下（只取消点中的这行）
              if (on.has(path)) {
                const next = built.model.loras().filter((l) => String(l.path ?? "") !== path);
                built.model.clearLoras();
                built.model.applySeed({ models: built.model.models(), loras: next, platoKey: built.model.platoKey() });
              } else {
                built.model.applySeed({
                  models: built.model.models(),
                  loras: [{ path, strength: 1 }],
                  platoKey: built.model.platoKey(),
                });
              }
              draw();
            },
          );
          kbRows.push(row);
          onFlags.push(on.has(path));
          filterEntries.push({ row, box: vlist, text: String(r.name ?? "") });
          vlist.appendChild(row);
        }
        wrap.appendChild(vlist);
        // 这一段自己报缺：LoRA 的缺项逐条列 + 一键补缺
        const missBox = el("div", {});
        wrap.appendChild(missBox);
        paintMissingInto(missBox, (item) => item.role === "lora");
        registerRows(stepId, kbRows, touchedLoraIdx >= 0 ? touchedLoraIdx : onFlags.indexOf(true));
      } else if (active) {
        // 角色组照 catalog 摆（2026-12-20 用户口径：引导在新机没模型时也要能用）——
        // 不依赖实扫：catalog 每个角色一组、自动档（家族出厂件）恒在；扫描只是
        // 「可钉候选」的增强层，扫不动 / 还没下载 = 候选空，组照摆，缺的由缺口段按 catalog 自报
        if (rowsErr) {
          const note = el("div", {
            class: "ns-wizard-note",
            text: t("模型清单没读到（新机或扫描不可用）：按 catalog 摆需求，缺什么看下方缺口段"),
          });
          note.setAttribute("title", rowsErr);
          wrap.appendChild(note);
        }
        const catItems = gaps ? gapItemsOf(gaps, fam).filter((i) => !isAccelRole(i.role)) : [];
        // tela 选中时候选按码制过滤（台架实测口径：DiT = pruned+int8，TE / 视频 VAE =
        // int8，音频 VAE 不限）—— 摆着跑不了的 fp8 / int4 就是误导；neolab / comfyui 不收
        const telaQuantOk = (role: string, name: string): boolean => {
          if (!ext || providerOf !== "tela") return true;
          const n = name.toLowerCase();
          if (role === "dit") return n.includes("pruned") && n.includes("int8");
          if (role === "te" || role === "text_encoder" || role === "video_vae" || role === "vae") {
            return n.includes("int8");
          }
          return true;
        };
        for (const role of active.members) {
          const list = rows.filter((r) => roleMatches(r.role ?? "", role, String(r.name ?? ""))
            && familyMatch(r, fam)
            && telaQuantOk(role, String(r.name ?? "")));
          // STRATA 式逐件明账（2026-12-20 用户口径）：catalog 每条摆「本机有 / 缺」，
          // 缺的行给取件（选择后下载）—— 新机一发没下也看得到整份需求清单；
          // 缺口清单读不到才回落实扫候选
          const items = catItems.filter((i) => roleMatches(i.role ?? "", role, i.files[0] ?? "")
            && telaQuantOk(role, (i.found?.name || i.files[0]) ?? ""));
          const box = el("div", { class: "ns-guide-modellist" });
          box.appendChild(el("div", { class: "ns-guide-modellist-role", text: plainRole(role) }));
          // 出厂档把家族声明的那一发文件名也摆出来（不用点开猜出厂是哪颗），体积照带
          const defName = String((spec?.roles ?? []).find((r) => r.role === role)?.default ?? "");
          const defHit = rows.find((r) => String(r.name ?? "") === defName);
          // 出厂档那一发自己的缺口件：缺时由自动档行带「缺 + 下载」——同一条不再另摆一行
          // （候选与缺行都跳过 defName，2026-12-21 用户口径：未下载也合并）。
          const defItem = defName ? items.find((i) => i.files[0] === defName) : undefined;
          const defMissing = defItem !== undefined && !defItem.present;
          const autoRow = modelRow(
            `${t("自动")}${defName ? ` · ${defName}` : ""}${defHit ? ` · ${sizeText(defHit.size_gb)}` : ""}`,
            "", curOf(role) === "", "", () => {
              // 默认档取消不了：它已经是基态，再点不做事
              if (curOf(role) === "") return;
              setCur(role, "", "");
            }, { role, name: "" });
          if (defMissing && defItem !== undefined) {
            const dl = downloadOf(hubState, defItem.id);
            const running = dl !== null && ["queued", "running", "verifying"].includes(dl.state);
            autoRow.appendChild(el("span", {
              class: "ns-wizard-bad", text: defItem.required ? t("缺 · 必需") : t("缺"),
            }));
            if (running) {
              autoRow.appendChild(el("span", { class: "ns-wizard-note", text: t("下载中") }));
            } else if (!defItem.local_only && defItem.sources.length) {
              const dlBtn = button(t("下载"), () => {
                void engine.modelHubStart({ item_id: defItem.id })
                  .then((st) => { hubState = st; draw(); })
                  .catch((exc) => toast(errText(exc)));
              });
              // 钮内点不触发整行选中（选自动是行本身的活）
              dlBtn.addEventListener("click", (ev) => ev.stopPropagation());
              autoRow.appendChild(dlBtn);
            }
          }
          kbRows.push(autoRow);
          onFlags.push(curOf(role) === "");
          filterEntries.push({ row: autoRow, box, text: `${t("自动")}${defName}` });
          box.appendChild(autoRow);
          // 候选 = catalog 命中 + 本机实扫（按件名去重，截 16）：盘上其他码制 / 变体都
          // 能钉 —— 外部引擎同一界面写覆盖，不挑着给（2026-12-20 用户口径：不管什么
          // 引擎，模型配置就这个界面）；catalog 缺的另摆行带取件（选择后下载）。
          // 出厂档那一发不重复当候选摆：自动档行已经代表它（自动与可选同一条仅摆一条，
          // 2026-12-21 用户口径）—— seen 拿 defName 打底，两条候选分支都跳过同名件。
          const seen = new Set<string>(defName ? [defName] : []);
          const cands: { name: string; rel: string; meta: string }[] = [];
          if (gaps) {
            for (const item of items) {
              if (!item.present) continue;
              const name = item.found?.name || item.files[0];
              if (seen.has(name)) continue;
              seen.add(name);
              cands.push({
                name,
                rel: item.found?.rel ?? "",
                meta: [item.found?.quant_form ?? "", sizeText(item.found?.size_gb ?? item.size_gb), t("本机有")]
                  .filter(Boolean).join(" · "),
              });
            }
          }
          for (const r of list) {
            const name = String(r.name ?? "");
            if (seen.has(name)) continue;
            seen.add(name);
            cands.push({
              name,
              rel: String(r.rel ?? ""),
              meta: [quantOf(r), sizeText(r.size_gb)].filter(Boolean).join(" · "),
            });
          }
          for (const c of cands.slice(0, 16)) {
            const on = curOf(role) === c.rel;
            // 再点一次选中行 = 取消恢复默认（回自动档）；默认档取消不了（见上）
            const fileRow = modelRow(c.name, c.name, on, c.meta,
              () => setCur(role, on ? "" : c.name, on ? "" : c.rel), { role, name: c.name });
            kbRows.push(fileRow);
            onFlags.push(on);
            filterEntries.push({ row: fileRow, box, text: c.name });
            box.appendChild(fileRow);
          }
          if (gaps) {
            for (const item of items.slice(0, 16)) {
              if (item.present) continue;
              // 出厂档那一发由自动档行带「缺 + 下载」（未下载也合并）——不再另摆一行
              if (defName && item.files[0] === defName) continue;
              const dl = downloadOf(hubState, item.id);
              const running = dl !== null && ["queued", "running", "verifying"].includes(dl.state);
              const row = el("div", { class: "ns-chip-list-row" }, [
                el("span", { class: "ns-chip-list-row-text", text: item.files[0] }),
                el("span", { class: "ns-wizard-note", text: sizeText(item.size_gb) }),
                el("span", { class: "ns-wizard-bad", text: item.required ? t("缺 · 必需") : t("缺") }),
              ]);
              if (running) {
                row.appendChild(el("span", { class: "ns-wizard-note", text: t("下载中") }));
              } else if (!item.local_only && item.sources.length) {
                row.appendChild(button(t("下载"), () => {
                  void engine.modelHubStart({ item_id: item.id })
                    .then((st) => { hubState = st; draw(); })
                    .catch((exc) => toast(errText(exc)));
                }));
              }
              kbRows.push(row);
              onFlags.push(false);
              filterEntries.push({ row, box, text: item.files[0] });
              box.appendChild(row);
            }
          }
          wrap.appendChild(box);
        }
        // 这一段自己报缺：只报基座角色的缺，且本机已有候选就不算缺
        //（引擎缺口清单的在场判据跟本机候选判据不同源，以候选为准）
        const missBox = el("div", {});
        wrap.appendChild(missBox);
        paintMissingInto(missBox, (item) => item.role !== "lora" && !isAccelRole(item.role)
          && !rows.some((r) => roleMatches(r.role ?? "", item.role, String(r.name ?? ""))
            && familyMatch(r, fam)));
        // 光标跟到点过的那行；没点过跟到选中行（高亮 = 光标 = 选中位置）
        const tr = touchedRow;
        const ti = tr
          ? kbRows.findIndex((r) => r.getAttribute("data-role") === tr.role
            && r.getAttribute("data-name") === tr.name)
          : onFlags.indexOf(true);
        registerRows(stepId, kbRows, ti);
      }
      // 统一选中区（用户口径 2026-12-20：选中要把 LoRA 加上）：基座角色当前钉的那发（或自动，
      // 行尾 × 回自动）+ 选中的 LoRA（逐行强度格）一面摆 —— 切不切 tab 都看得见选了什么；
      // toggle 增减只往下撑，候选行不上下跳
      const selBox = el("div", { class: "ns-guide-selarea" });
      selBox.appendChild(el("div", { class: "ns-guide-selarea-title", text: t("选中") }));
      let selAny = false;
      for (const role of spec?.roles ?? []) {
        if (role.role === "lora" || isAccelRole(role.role)) continue;
        const curVal = curOf(role.role);
        // 结果区摆具体值：自动 = 家族声明的那发出厂文件（谁都知道「自动」指啥才怪）；
        // 外部的覆盖存相对路径，显示取文件名
        const defName = String((spec?.roles ?? []).find((r) => r.role === role.role)?.default ?? "");
        const shown = curVal ? (curVal.split(/[\\/]/).pop() ?? curVal) : defName;
        const hitRow = rows.find((r) => String(r.name ?? "") === shown);
        selAny = true;
        const row = el("div", { class: "ns-chip-list-row" }, [
          el("span", { class: "ns-guide-modellist-role", text: plainRole(role.role) }),
          el("span", { class: "ns-chip-list-row-text", text: shown || t("未声明") }),
          el("span", { class: "ns-wizard-note", text: hitRow ? sizeText(hitRow.size_gb) : "" }),
          curVal
            ? el("button", {
              class: "ns-chip-list-del", attrs: { type: "button", title: t("回自动") }, text: "×",
            })
            : null,
        ]);
        const delBtn = row.lastElementChild as HTMLElement | null;
        if (delBtn && curVal) {
          delBtn.addEventListener("click", () => setCur(role.role, "", ""));
        }
        selBox.appendChild(row);
      }
      for (const l of built.model.loras()) {
        const path = String(l.path ?? "");
        const hitRow = rows.find((r) => String(r.path ?? "") === path);
        // 强度格：change 时写回面板 LoRA 行（clear + applySeed，与取消同一道），
        // 输入框自持值 —— 不 draw() 重画（免得丢焦点 / 候选列表跳位）
        const strengthInput = numberInput(Number(l.strength) || 1, { min: "-2", max: "2", step: "0.05" });
        strengthInput.className = "input ns-lora-strength";
        strengthInput.title = t("强度（-2 ~ 2，默认 1）");
        strengthInput.addEventListener("change", () => {
          const raw = Number(strengthInput.value);
          const v = Number.isFinite(raw) ? Math.max(-2, Math.min(2, raw)) : 1;
          strengthInput.value = String(v);
          const next = built.model.loras().map((x) =>
            (String(x.path ?? "") === path ? { path, strength: v } : x));
          built.model.clearLoras();
          built.model.applySeed({ models: built.model.models(), loras: next, platoKey: built.model.platoKey() });
        });
        const row = el("div", { class: "ns-chip-list-row" }, [
          el("span", { class: "ns-guide-modellist-role", text: t("LoRA") }),
          el("span", { class: "ns-chip-list-row-text", text: path.replace(/^.*[\\/]/, "") }),
          hitRow ? el("span", { class: "ns-wizard-note", text: sizeText(hitRow.size_gb) }) : null,
          strengthInput,
          el("button", {
            class: "ns-chip-list-del", attrs: { type: "button", title: t("取消这发") }, text: "×",
          }),
        ]);
        (row.lastElementChild as HTMLElement).addEventListener("click", () => {
          touchedLoraIdx = -1;
          const next = built.model.loras().filter((x) => String(x.path ?? "") !== path);
          built.model.clearLoras();
          built.model.applySeed({ models: built.model.models(), loras: next, platoKey: built.model.platoKey() });
          draw();
        });
        selAny = true;
        selBox.appendChild(row);
      }
      if (!selAny) selBox.appendChild(el("div", { class: "ns-wizard-note", text: t("没选权重或 LoRA") }));
      wrap.appendChild(selBox);
    });
  }

  function modelRow(label: string, _name: string, on: boolean, meta: string, run: () => void, key?: { role: string; name: string }): HTMLElement {
    // 选中只走 meta 文字「选中」，不上底色 class：底色高亮全页只留光标一处
    const row = el("button", {
      class: "ns-chip-list-row",
      attrs: { type: "button", ...(key ? { "data-role": key.role, "data-name": key.name } : {}) },
    }, [
      el("span", { class: on ? "ns-chip-list-row-text ns-wizard-ok" : "ns-chip-list-row-text", text: label }),
      // 选中不写字样：名字与元信息整行变绿——颜色比「选中」二字更扫一眼可得
      el("span", { class: on ? "ns-wizard-ok" : "ns-wizard-note", text: meta }),
    ]);
    row.addEventListener("click", run);
    return row;
  }

  /** 缺口自报：这一步只报自己关心的缺（pred 筛），带一键补缺与取件进度 —— 缺口不是单独一步。 */
  function paintMissingInto(sec: HTMLElement, pred: (item: ModelGaps["items"][number]) => boolean): void {
    clear(sec);
    sec.appendChild(el("div", { class: "ns-guide-sec-title" }, [el("span", { text: t("缺口") })]));
    if (gapsErr) {
      const note = el("div", {
        class: "ns-wizard-note",
        text: t("缺口清单读不到：缺什么先按 catalog 说破，下载等清单恢复"),
      });
      note.setAttribute("title", gapsErr);
      sec.appendChild(note);
      return;
    }
    if (!gaps) {
      sec.appendChild(el("div", { class: "ns-wizard-note", text: t("缺口清单还没读到…") }));
      return;
    }
    const missing = missingItems(gapItemsOf(gaps, family)).filter(pred);
    if (!missing.length) {
      sec.appendChild(el("div", { class: "ns-wizard-ok", text: t("这一家没有缺口：权重都在盘上") }));
      return;
    }
    sec.appendChild(el("div", {
      class: "ns-wizard-summary",
      text: tf("缺 {0} 项 · 约 {1} GB", missing.length,
        (missing.reduce((sum, item) => sum + Number(item.size_gb ?? 0), 0)).toFixed(1)),
    }));
    const list = el("div", { class: "ns-wizard-list" });
    for (const item of missing.slice(0, 40)) {
      // 逐件下载口（与模型步缺行同一枚钮）：选中的加速预设要的角色 / 出厂 LoRA / 基座角色
      // 缺哪件就能直接点哪件下 —— 不只靠底下那枚「一键补缺」。local_only（plato 标定产物）
      // 无下载源不摆钮；在跑 / 在队的摆「下载中」。
      const dl = downloadOf(hubState, item.id);
      const running = dl !== null && ["queued", "running", "verifying"].includes(dl.state);
      const row = el("div", { class: "ns-wizard-gap-row" }, [
        el("span", { class: "ns-wizard-gap-id mono", text: item.id }),
        el("span", { class: "ns-wizard-gap-role", text: item.role }),
        el("span", { class: "ns-wizard-gap-size", text: sizeText(item.size_gb) }),
        el("span", {
          class: `ns-wizard-gap-flag is-${item.required ? "required" : "optional"}`,
          text: item.required ? t("必需") : t("可选"),
        }),
      ]);
      if (running) {
        row.appendChild(el("span", { class: "ns-wizard-note", text: t("下载中") }));
      } else if (!item.local_only && item.sources.length) {
        row.appendChild(button(t("下载"), () => {
          void engine.modelHubStart({ item_id: item.id })
            .then((st) => { hubState = st; draw(); })
            .catch((exc) => toast(errText(exc)));
        }));
      }
      list.appendChild(row);
    }
    sec.appendChild(list);
    const batchable = missing.filter((item) => {
      if (isBrowseOnly(item)) return false;
      const d = downloadOf(hubState, item.id);
      return !(d && ["queued", "running", "verifying"].includes(d.state));
    });
    if (batchable.length) {
      const btn = button(tf("一键补缺 {0} 条", batchable.length), () => {
        busy = true;
        draw();
        void engine.modelHubStartBatch(batchable.map((item) => item.id)).then((st) => {
          hubState = st;
          toast(t("已排进队列"));
        }).catch((exc) => toast(errText(exc))).finally(() => { busy = false; draw(); });
      }, "primary") as HTMLButtonElement;
      const active = hubState?.active;
      if (active && ["queued", "running", "verifying"].includes(active.state)) {
        btn.disabled = true;
        btn.title = t("有下载在跑 / 在队：这一批排不进第二条队列");
      }
      sec.appendChild(el("div", { class: "ns-wizard-row" }, [
        btn,
        el("span", { class: "ns-wizard-note", text: t("一次一条接力下；有断点的从断点续") }),
      ]));
    } else {
      sec.appendChild(el("div", { class: "ns-wizard-note", text: t("没有可批量的缺口：整仓浏览的条目要先进仓库挑文件") }));
    }
    const active = hubState?.active;
    if (active) {
      const pct = Math.max(0, Math.min(100, Number(active.pct ?? 0) || 0));
      const fill = el("div", { class: "ns-wizard-bar-fill" });
      fill.style.width = `${pct.toFixed(1)}%`;
      sec.appendChild(el("div", { class: "ns-wizard-row" }, [
        el("span", { class: `ns-wizard-hub-state is-${active.state}`, text: active.state }),
        el("span", { class: "mono", text: active.filename }),
        el("span", { class: "ns-wizard-note mono", text: `${pct.toFixed(pct >= 10 ? 0 : 1)}%` }),
      ]));
      sec.appendChild(el("div", { class: "ns-wizard-bar" }, [fill]));
    }
  }

  /* ---------- 第 2 步：参数（直接展开：与生成页同一词表的控件铺成面） ---------- */
  function ensureChips(): GenParamChips {
    if (chips) return chips;
    if (!rowsPromise) rowsPromise = freshRows();
    // 起点 = 生成页交棒过来的当前值；换落点重建时没交棒了，落回选中那家
    const seedIn = takeGuideSeed() ?? (family ? { family } : undefined);
    chips = genParamChips({
      kind,
      families: fams,
      manifest: manifest as Manifest,
      modelRows: rowsPromise,
      seed: seedIn,
      // 出片才有提供方档（外部引擎只作出片）：seed.provider 随这一档落（存预设 / 钉回都认它）；
      // 出图不铺（模型面板那颗下拉引导页不摆，提供方步才是入口）。
      provider: kind === "video" ? {
        options: PROVIDER_CHOICES.map(({ value, label }) => ({ value, label })),
        value: String(seedIn?.provider ?? "neolab"),
        defaultValue: "neolab",
      } : undefined,
      title: t("生成家族 + 各角色权重 + LoRA（这一发存进预设的就是你钉过的那几格）"),
      onChanged: () => {
        if (!chips) return;
        family = chips.family();
        const quant = chips.rows.quant.hidden ? "" : chips.controls.quant.value;
        const dit = chips.model.dit().split(/[\\/]/).pop() ?? "";
        refreshFit(family, quant, dit, loraPathsOf(chips));
        // 家族换了：报缺的步跟着重画（权重 / 参数两步里都有报缺段）
        if (stepId === "weights" || stepId === "params") draw();
      },
    });
    // seed 里的加速档建控件时不自动钉（applyStoredValues 才钉）：起手补一发。
    // 默认加速（用户口径 2026-12-21「默认就是 vdn」）：出片家声明 vdn_stage 就 VDN，
    // 否则跟 seed 的出厂 LoRA（pika 那套）。名字与加速步都该说破
    const pid = String(seedIn?.preset ?? "") || wizardDefaultAccel(seedIn);
    if (pid) {
      const tryApply = (): void => {
        if (!chips) return;
        if (chips.applyPreset(pid, true) && stepId === "save") draw();
      };
      tryApply();
      void rowsPromise.then(tryApply);
    }
    return chips;
  }

  /** 只读默认档（顶栏「恢复默认」）：用户把选择改乱了点它重新初始化 —— 控件整套重铺出厂档，
   *  引导侧的钉扎记忆（手选行 / LoRA 位 / 名字 / 提示词 / 试装试跑明账）跟着清。 */
  function reinitFactory(): void {
    chips?.dispose();
    chips = null;
    touchedRow = null;
    touchedLoraIdx = -1;
    nameTouched = false;
    promptVal = "";
    promptTouched = false;
    if (promptBox) promptBox.value = "";
    loadRun = { status: "idle", verify: null, code: "" };
    runRun = { status: "idle", verify: null, code: "", notes: [] };
    ensureChips();
    toast(t("已重新初始化回家族出厂默认"));
    draw();
  }

  /** 角色名说人话：DiT / TE / VAE 这种行话谁看着都懵 —— 引导页摆面用大白话，
 *  词表里没有的角色照 ROLE_LABEL 落。 */
function plainRole(role: string): string {
  const plain: Record<string, string> = {
    dit: t("主模型"), te: t("文本编码器"), video_vae: t("视频解码器"), audio_vae: t("音频解码器"),
  };
  return plain[role] ?? ROLE_LABEL[role] ?? role;
}

/** 家族出厂默认 LoRA 在场（seed.loras 命中 sampling.default_lora）→ 对应 pika 那档 id。 */
  function factoryPresetIdOf(seed: GenParamSeed | null | undefined): string {
    const s = seed || {};
    const dl = String(((manifest?.families[String(s.family ?? "")]?.sampling) as Record<string, unknown> | undefined)?.default_lora ?? "");
    if (!dl) return "";
    const want = dl.replace(/\\/g, "/").toLowerCase();
    const hit = (s.loras ?? []).some((l) =>
      String((l as { path?: string })?.path ?? "").replace(/\\/g, "/").toLowerCase().endsWith("/" + want));
    return hit ? (GEN_PRESETS.find((d) => d.defaultLora)?.id ?? "") : "";
  }

  /** 默认加速（引导侧）：用户口径 2026-12-21「默认就是 vdn」——出片家声明了 vdn_stage 就用 VDN；
   *  否则跟 seed 的出厂 LoRA（pika 那套）。VDN 的完整可用性（调度器 / 采样核 / 候选权重）由
   *  applyPreset 执法；这里只看结构声明——建控件那一刻清单未必到手，且候选权重没落盘不禁用
   *  （缺口流取来后再钉，见 applyPreset 与轮询里的再适用）。 */
  function wizardDefaultAccel(seed: GenParamSeed | null | undefined): string {
    const famId = String(seed?.family ?? family ?? "");
    const fam = manifest?.families[famId];
    if (kind === "video" && (fam?.roles ?? []).some((r) => r.role === "vdn_stage")) return "vdn";
    return factoryPresetIdOf(seed);
  }

  /** 常用档数（2026-12-20 口径：一下看到太多）：尺寸前 6 档、时长前 3 秒直接摆，
   *  其余收进「更多」默认收起。 */
  const COMMON_SIZE_COUNT = 6;
  const COMMON_SECOND_COUNT = 3;

  /** 「更多」折叠：默认收起；summary 带枚数，不点开也知道里面收着什么。 */
  function moreFold(label: string, children: HTMLElement[]): HTMLElement {
    return el("details", { class: "ns-guide-more" }, [
      el("summary", { text: label }),
      ...children,
    ]);
  }

  /** 步内 tab 态（stepKey → 活跃 tab id）：同步内重画保住，内容没摆时落回头一枚。 */
  const subTabState = new Map<string, string>();
  /** 步内 tab 清单（stepKey → 当前摆出来的 tab）：画 tab 条时登记 —— Tab 键循环靠它，
   *  权重步的角色 tab 在 .then 里画，也走这一本账。 */
  const subTabLists = new Map<string, { id: string; label: string }[]>();
  /** 当前活跃 tab id（Tab 循环的起点）：权重步跟 weightsRole（认不出落主模型 / 第一组，
   *  跟画时同口径）；其余步跟 subTabState。 */
  function subTabCurrent(stepKey: string): string {
    const list = subTabLists.get(stepKey) ?? [];
    if (!list.length) return "";
    if (stepKey === "weights") {
      return list.find((g) => g.id === weightsRole)?.id
        ?? list.find((g) => g.id === "dit")?.id ?? list[0].id;
    }
    return subTabState.get(stepKey) ?? list[0].id;
  }
  function setSubTab(stepKey: string, id: string): void {
    if (stepKey === "weights") weightsRole = id;
    else subTabState.set(stepKey, id);
  }
  function subTabActive(stepKey: string, tabs: { id: string; label: string }[]): string {
    const saved = subTabState.get(stepKey);
    return tabs.find((x) => x.id === saved)?.id ?? tabs[0]?.id ?? "";
  }
  /** 步内 tab 条（2026-12-20 口径：步内多段不再竖着叠一长页，tab 切换、只摆活跃段；
   *  跟权重步角色 tab 同一套口径（ns-guide-tabs））。Tab / Shift+Tab 循环（onKey），
   *  ↑↓ 照旧是行光标 —— 两套键各管各的。 */
  function subTabBar(stepKey: string, tabs: { id: string; label: string }[]): HTMLElement {
    subTabLists.set(stepKey, tabs);
    const active = subTabActive(stepKey, tabs);
    const bar = el("div", { class: "ns-guide-tabs" });
    for (const tab of tabs) {
      const btn = el("button", {
        class: tab.id === active ? "ns-guide-tab on" : "ns-guide-tab",
        attrs: { type: "button" },
        text: tab.label,
      });
      btn.addEventListener("click", () => {
        if (subTabState.get(stepKey) === tab.id) return;
        subTabState.set(stepKey, tab.id);
        draw();
      });
      bar.appendChild(btn);
    }
    return bar;
  }

  /** 尺寸步：常用档直接展开铺在面上（行按钮 + 朝向记号，选中行变绿）；其余档收进
   *  「更多尺寸」默认收起（2026-12-20 口径：一下看到太多）。当前宽高不在常用档里时
   *  常用区补一行「自定义」说破现状 —— 选中的永远看得见，其余点开才见。 */
  function paintSize(sec: HTMLElement, built: GenParamChips): void {
    const choices = kind === "video" ? VIDEO_SIZE_CHOICES : IMAGE_SIZE_CHOICES;
    const cur = `${built.controls.width.value},${built.controls.height.value}`;
    // 选中的档若落在「更多」里就提出来排常用区头一位（选中的永远看得见，不藏折叠里；
    // 合法档不摆「自定义」行）；真不在档表里的才补「自定义」行说破现状
    const curHit = choices.find(([w, h]) => `${w},${h}` === cur) ?? null;
    const shown0 = choices.slice(0, COMMON_SIZE_COUNT);
    const shown = curHit && !shown0.includes(curHit) ? [curHit, ...shown0] : shown0;
    const rest = choices.filter(([w, h]) => !shown.some(([w2, h2]) => `${w2},${h2}` === `${w},${h}`));
    const grid = el("div", { class: "ns-guide-sizelist" });
    for (const [w, h, label] of shown) {
      grid.appendChild(sizeRow(w, h, label, `${w},${h}` === cur, built));
    }
    if (!curHit) {
      grid.appendChild(el("div", {
        class: "ns-chip-list-row",
        attrs: {},
      }, [
        el("span", { class: "ns-chip-list-row-text ns-wizard-ok", text: t("自定义") }),
        el("span", { class: "ns-wizard-note", text: cur.replace(",", "×") }),
      ]));
    }
    const sizeCol = el("div", {}, [grid]);
    if (rest.length) {
      const restGrid = el("div", { class: "ns-guide-sizelist" });
      for (const [w, h, label] of rest) {
        restGrid.appendChild(sizeRow(w, h, label, `${w},${h}` === cur, built));
      }
      sizeCol.appendChild(moreFold(tf("更多尺寸（{0}）", rest.length), [restGrid]));
    }
    // 时长单独一列摆右侧（跟尺寸列表分家），同样常用档铺开 + 其余收起
    const side = kind === "video"
      ? el("div", { class: "ns-guide-size-side" }, [
        el("div", { class: "ns-param-group-title", text: t("时长") }),
        durationList(built),
      ])
      : null;
    sec.appendChild(side
      ? el("div", { class: "ns-guide-sizewrap" }, [sizeCol, side])
      : sizeCol);
  }

  /** 尺寸档行按钮（常用区与「更多」区同一行，选中高亮跟当前值）。 */
  function sizeRow(w: number, h: number, label: string, on: boolean, built: GenParamChips): HTMLElement {
    return el("button", {
      class: "ns-chip-list-row",
      attrs: { type: "button", title: tf("{0} · 比例 {1}", `${w}×${h}`, label) },
      on: {
        click: () => {
          built.controls.width.value = String(w);
          built.controls.height.value = String(h);
          draw();
        },
      },
    }, [
      el("span", {
        class: on ? "ns-chip-list-row-text ns-wizard-ok" : "ns-chip-list-row-text",
        text: `${w}×${h}`,
      }),
      // 朝向用图标记号（横 / 竖 / 方），比例字不进行 —— 进悬浮
      icon(w > h ? "orient-land" : w < h ? "orient-port" : "orient-sq"),
    ]);
  }

  /** 时长档（出片）：常用秒数直接展开（帧数按家族 frames_rule 网格取最近合法值），
   *  选中行变绿；其余秒数收进「更多时长」默认收起；当前秒数不在常用档里时常用区
   *  补一行「自定义」说破。 */
  function durationList(built: GenParamChips): HTMLElement {
    const spec = manifest?.families[built.family()];
    const grid = frameGridOf(spec?.video_sampling).values;
    const cur = built.controls.duration.value || "";
    const fps = Number(built.controls.fps.value);
    const shown0 = SECOND_CHOICES.slice(0, COMMON_SECOND_COUNT);
    const rest0 = SECOND_CHOICES.slice(COMMON_SECOND_COUNT);
    // 选中的秒数档若落在「更多」里就提出来排常用区头一位（跟尺寸同口径）
    const curInRest = rest0.find((sec) => String(framesForSeconds(sec, fps, grid)) === cur) ?? null;
    const shown = curInRest !== null ? [curInRest, ...shown0] : shown0;
    const rest = curInRest !== null ? rest0.filter((sec) => sec !== curInRest) : rest0;
    const row = (sec: number): HTMLElement => {
      const frames = framesForSeconds(sec, fps, grid);
      const on = String(frames) === cur;
      return el("button", {
        class: "ns-chip-list-row",
        attrs: {
          type: "button",
          title: tf("{0} 秒 × {1} fps → 网格取 {2} 帧（{3}s）", String(sec), built.controls.fps.value, String(frames), secondsOfFrames(frames, fps)),
        },
        on: { click: () => { built.controls.duration.value = String(frames); draw(); } },
      }, [
        el("span", {
          class: on ? "ns-chip-list-row-text ns-wizard-ok" : "ns-chip-list-row-text",
          text: tf("{0} 秒", sec),
        }),
        el("span", { class: "ns-wizard-note", text: tf("{0} 帧", frames) }),
      ]);
    };
    const box = el("div", { class: "ns-guide-sizelist" });
    for (const sec of shown) box.appendChild(row(sec));
    if (!SECOND_CHOICES.some((sec) => String(framesForSeconds(sec, fps, grid)) === cur)) {
      box.appendChild(el("div", { class: "ns-chip-list-row", attrs: {} }, [
        el("span", { class: "ns-chip-list-row-text ns-wizard-ok", text: t("自定义") }),
        el("span", { class: "ns-wizard-note", text: secondsOfFrames(Number(cur) || 0, fps) }),
      ]));
    }
    const wrap = el("div", {}, [box]);
    if (rest.length) {
      const restGrid = el("div", { class: "ns-guide-sizelist" });
      for (const sec of rest) restGrid.appendChild(row(sec));
      wrap.appendChild(moreFold(tf("更多时长（{0}）", rest.length), [restGrid]));
    }
    return wrap;
  }

  /** 采样段：生成页参数面板那套行式（灰组标题 + 标签左 / 控件右）；
   *  常用行（步数 / 种子）两列格摆，次级旋钮（采样核 / 调度器）收进「更多参数」默认收起。 */
  function paintSampling(sec: HTMLElement, built: GenParamChips): void {
    const box = el("div", { class: "ns-param-group" });
    const grid = el("div", { class: "ns-guide-paramgrid" });
    grid.appendChild(paramRow(t("步数"), built.controls.steps));
    grid.appendChild(paramRow(t("种子"), built.controls.seed));
    box.appendChild(grid);
    const moreGrid = el("div", { class: "ns-guide-paramgrid" });
    moreGrid.appendChild(paramRow(t("采样核"), built.controls.sampler));
    moreGrid.appendChild(paramRow(t("调度器"), built.controls.scheduler));
    box.appendChild(moreFold(t("更多参数"), [moreGrid]));
    sec.appendChild(box);
  }

  /** 进阶步：分类摆（采样相关 / 出片专属两组 + 负向提示），家族词表收掉的格不摆；行式同生成页面板。 */
  function paintAdvanced(sec: HTMLElement, built: GenParamChips): void {
    const c = built.controls;
    const sampBox = el("div", { class: "ns-param-group" });
    sampBox.appendChild(el("div", { class: "ns-param-group-title", text: t("采样相关") }));
    const sampGrid = el("div", { class: "ns-guide-paramgrid" });
    sampGrid.appendChild(paramRow("CFG", c.cfg));
    sampGrid.appendChild(paramRow("shift", c.shift));
    sampBox.appendChild(sampGrid);
    // 注意力 / DiT 档是次级旋钮：收进「更多参数」默认收起（家族词表收掉的格不进折叠）
    const sampMore = el("div", { class: "ns-guide-paramgrid" });
    if (!built.rows.attn.hidden) sampMore.appendChild(paramRow(t("注意力"), c.attn));
    if (!built.rows.quant.hidden) sampMore.appendChild(paramRow(t("DiT 档"), c.quant));
    if (sampMore.childElementCount) sampBox.appendChild(moreFold(t("更多参数"), [sampMore]));
    sec.appendChild(sampBox);
    if (kind === "video") {
      /* 步间缓存归出片专属：只有 H3 声明 off/tea（出图家族保持 ("off",) 收掉） */
      const vidBox = el("div", { class: "ns-param-group" });
      vidBox.appendChild(el("div", { class: "ns-param-group-title", text: t("出片专属") }));
      const vidGrid = el("div", { class: "ns-guide-paramgrid" });
      vidGrid.appendChild(paramRow("fps", c.fps));
      vidBox.appendChild(vidGrid);
      const vidMore = el("div", { class: "ns-guide-paramgrid" });
      if (!built.rows.audio.hidden) vidMore.appendChild(paramRow(t("音轨"), c.audio));
      if (!built.rows.keyframeNoise.hidden) vidMore.appendChild(paramRow(t("锚点噪声"), c.keyframeNoise));
      if (!built.rows.twoPass.hidden) vidMore.appendChild(paramRow("Two Pass", c.twoPass));
      if (!built.rows.stepCache.hidden) vidMore.appendChild(paramRow(t("步间缓存"), c.stepCache));
      if (vidMore.childElementCount) vidBox.appendChild(moreFold(t("更多参数"), [vidMore]));
      sec.appendChild(vidBox);
    }
    // 负向提示是长 textarea：收进折叠默认收起，summary 就是它的名
    if (!built.rows.negative.hidden) {
      sec.appendChild(el("details", { class: "ns-guide-more" }, [
        el("summary", { text: t("负向提示") }),
        paramRow(t("负向提示"), c.negative),
      ]));
    }
    const quant = built.rows.quant.hidden ? "" : built.controls.quant.value;
    const dit = built.model.dit().split(/[\\/]/).pop() ?? "";
    refreshFit(built.family(), quant, dit, loraPathsOf(built));
  }

  /* ---------- 第 3 步：保存（名字 / 提示词 / 试装载 / 试跑 / 存） ---------- */
  /** 默认提示词（没碰过才预填）：一句有意义的测试场景（不只是风格词），家族中立、用户可改。 */
  const DEFAULT_PROMPT: Record<"image" | "video", string> = {
    image: "A red fox sitting in fresh snow, soft morning light, shallow depth of field",
    video: "A red fox walking through fresh snow, soft morning light, slow camera pan",
  };
  function seedNow(): GenParamSeed {
    return chips ? chips.values() : {};
  }
  function defaultName(): string {
    const s = seedNow();
    const fam = familyShortName(manifest?.families[String(s.family ?? "")]?.display) || String(s.family ?? "");
    // 关键信息按重要性逐段加，加不下整段就不加（不在词中间砍：「1 颗 L」这种残句不要）
    const bits: string[] = [];
    // 外部引擎进名字（名字是用户记忆里那一格：看见 tela / ComfyUI 就知道这一发是外部家）
    const prov = String(s.provider ?? "");
    if (prov && prov !== "neolab") bits.push(prov);
    if (s.quant) bits.push(String(s.quant));
    if (s.width && s.height) bits.push(`${s.width}×${s.height}`);
    if (s.frames && s.fps) bits.push(`${secondsOfFrames(Number(s.frames), Number(s.fps))}s`);
    if (s.steps) bits.push(tf("{0} 步", s.steps));
    const loras = (s.loras || []).filter((l) => l && l.path).length;
    if (loras) bits.push(tf("{0} 颗 LoRA", loras));
    // 加速 id 以 seed 里钉的那颗为准（载入预设后 presetCur 不跟手），其次才是面板当前档
    const accId = String(s.preset ?? "") || String(chips?.preset() ?? "");
    const acc = GEN_PRESETS.find((d) => d.id === accId)?.label ?? "";
    // 加速档紧跟家族名（用户口径：名字必须带加速方式），其余按重要性往后排；
    // 40 字上限会把 acc 顶掉过 —— 放到 60，名字格宽吃得起
    let out = fam;
    for (const part of [acc, ...bits]) {
      if (!part) continue;
      const next = `${out} · ${part}`;
      if (next.length > 60) continue;
      out = next;
    }
    return out;
  }

  async function tryLoad(): Promise<GenPresetVerify> {
    const built = ensureChips();
    const fam = built.family();
    const spec = manifest?.families[fam];
    const models: Record<string, string> = {};
    for (const r of spec?.roles ?? []) {
      if (r.default) models[r.role] = r.default;
    }
    const t0 = Date.now();
    const job = await engine.sessionLoad({ family: fam, models });
    const end = await awaitJob(job.id);
    return { mode: "load", ok: end.status === "succeeded", ms: Date.now() - t0, tuned: [] };
  }

  /** 试跑一发（出图出片都可开，默认关）：探针尺寸 + 固定 seed；仅 vram_oom 触发有界降档（≤2 次），每笔明账。 */
  async function tryRun(): Promise<{ verify: GenPresetVerify | null; code: string; notes: string[] }> {
    const built = ensureChips();
    const spec = manifest?.families[built.family()];
    const probe = probeSizeOf(spec);
    const quants = spec?.quant_formats ?? [];
    const notes: string[] = [];
    const tuned: GenPresetVerify["tuned"] = [];
    let w = Number(built.controls.width.value) || probe.width;
    let h = Number(built.controls.height.value) || probe.height;
    let quant = built.rows.quant.hidden ? "" : built.controls.quant.value;
    let quantTuned = false;
    const t0 = Date.now();
    for (let attempt = 0; attempt <= TUNE_MAX; attempt += 1) {
      const payload: Record<string, unknown> = {
        ...built.payload(),
        // payload() 不含 prompt（页面那层才拼）；引擎 prompt 必填空 = request_invalid
        prompt: promptVal.trim() || "trial probe",
        width: probe.width, height: probe.height, seed: TRIAL_SEED,
      };
      if (attempt > 0) {
        payload.width = w;
        payload.height = h;
        if (quantTuned) payload.quant = quant;
      }
      let job: JobSnapshot;
      try {
        job = kind === "video"
          ? await engine.submitVideo(payload, kind)
          : await engine.submitImage(payload, kind);
      } catch (exc) {
        // 撞在飞作业 / 参数越界一类：引擎显式拒（409 一族），码原样上屏，不调优
        return { verify: null, code: exc instanceof Error && "code" in exc ? String((exc as { code: string }).code) : "unknown", notes };
      }
      const end = await awaitJob(job.id);
      if (end.status === "succeeded") {
        // 降档值写回面板（用户可见后才决定存不存）
        built.controls.width.value = String(probe.width);
        built.controls.height.value = String(probe.height);
        if (quantTuned && !built.rows.quant.hidden) {
          built.controls.quant.value = quant;
          built.markQuantManual();
        }
        built.sync();
        return { verify: { mode: "run", ok: true, ms: Date.now() - t0, tuned }, code: "", notes };
      }
      if (end.code === "vram_oom" && tuned.length < TUNE_MAX) {
        if (!quantTuned) {
          const next = cheaperQuantOf(quant, quants);
          if (next) {
            notes.push(tf("已自动降档 {0}→{1}：首发 vram_oom", quant, next));
            tuned.push({ key: "quant", from: quant, to: next, reason: "vram_oom" });
            quant = next;
            quantTuned = true;
            continue;
          }
        }
        const nw = halvedSide(w);
        const nh = halvedSide(h);
        if (nw || nh) {
          notes.push(tf("已自动减半画布 {0}×{1}→{2}×{3}：vram_oom", w, h, nw || w, nh || h));
          if (nw) tuned.push({ key: "width", from: String(w), to: String(nw), reason: "vram_oom" });
          if (nh) tuned.push({ key: "height", from: String(h), to: String(nh), reason: "vram_oom" });
          w = nw || w;
          h = nh || h;
          continue;
        }
        // 阶梯跑完仍 vram_oom：原始值 + verify.ok=false 明账，用户定夺存不存
        return { verify: { mode: "run", ok: false, ms: Date.now() - t0, tuned }, code: "vram_oom", notes };
      }
      // 其他错误码 = 硬失败：原码上屏，不调优不粉饰
      return { verify: null, code: end.code || end.status, notes };
    }
    return { verify: { mode: "run", ok: false, ms: Date.now() - t0, tuned }, code: "vram_oom", notes };
  }

  async function doSave(): Promise<void> {
    if (busy) return;
    const seed = seedNow();
    const name = nameBox.value.trim() || defaultName();
    const prompt = promptBox.value.trim();
    const verify = loadRun.verify ?? runRun.verify ?? undefined;
    busy = true;
    draw();
    try {
      const row = await saveGenPreset(studio, { name, page: kind, seed, prompt, ...(verify ? { verify } : {}) });
      toast(tf("已存预设「{0}」", row.name));
      // 存完就把缺的排进下载队列；不跳走（用户口径 2026-12-21）——留在保存步，
      // 下载进度在队列面板与缺口段看得见，不再一存就回生成页。
      const queued = await autoFetchAfterSave();
      // 预设后预热也是好时机（用户口径，保存步的勾默认开）：缺件排队中预了也是白预
      // 还白占门闸键位，权重都在盘上才预；门闸会话级共用，生成页起手同参数不会重发
      if (!queued && preloadToggle.checked) await warmPreloadAfterSave(seed);
    } catch (exc) {
      toast(errText(exc));
    } finally {
      busy = false;
      draw();
    }
  }

  /** 保存时会自动排进下载的那些件（缺的才取）：基座权重 + LoRA + 选中加速预设要的角色，
   *  跟「一键补缺」同批同口径；本机已有候选的不取（与缺口自报同一判据）；在跑 / 在队的不
   *  重复排；local_only / 整仓浏览不碰。保存动作与总结行共用这一份，不各算各的。 */
  function autoFetchIds(rows: ModelLibraryRow[]): string[] {
    if (!gaps) return [];
    const presetId = chips?.preset() ?? "";
    const accelDef = GEN_PRESETS.find((d) => d.id === presetId);
    const ids: string[] = [];
    for (const item of missingItems(gapItemsOf(gaps, family))) {
      // 本地/标定产物（Plato donor key）没有下载源：取件面不碰，也进不了批量
      if (item.local_only) continue;
      if (isAccelRole(item.role)) {
        // 加速角色权重：只取选中加速预设要的那枚（adapter / vdn_stage），别家的不囤
        if (!accelDef?.roles.includes(item.role)) continue;
        if (resolveRoleModel(item.role, family, rows)) continue;
      } else if (item.role === "lora") {
        // 出厂 LoRA 跟选中的加速方式走（用户口径 2026-12-21「根据选择的加速方式所需要的下载」）：
        // 清 LoRA 又不钉回来的（VDN / Pi）不取；其余（Pika / Two Pass 的 defaultLora、Tea、
        // 不加速基线）只取出厂那一发（sampling.default_lora 对名），别的变体不替用户囤。
        if (accelDef && !accelDef.defaultLora && accelDef.clears.includes("lora")) continue;
        const dl = String(((manifest?.families[family]?.sampling ?? {}) as Record<string, unknown>).default_lora ?? "").trim();
        const dlBase = dl.replace(/\\/g, "/").split("/").pop()?.toLowerCase() ?? "";
        if (!dlBase) continue;
        if (!item.files.concat(item.alt_files).some((f) => f.toLowerCase() === dlBase)) continue;
      } else if (rows.some((r) => roleMatches(r.role ?? "", item.role, String(r.name ?? ""))
        && familyMatch(r, family))) {
        continue;
      }
      if (isBrowseOnly(item)) continue;
      const d = downloadOf(hubState, item.id);
      if (d && ["queued", "running", "verifying"].includes(d.state)) continue;
      ids.push(item.id);
    }
    return ids;
  }

  /** 保存后即开取（缺的才取）：与 autoFetchIds 同批同口径排进 hub 队列；清单读不到
   *  不挡保存 —— 缺口段自会说破。 */
  async function autoFetchAfterSave(): Promise<number> {
    const rows = await (rowsPromise ?? Promise.resolve([] as ModelLibraryRow[]));
    const ids = autoFetchIds(rows);
    if (!ids.length) return 0;
    try {
      hubState = await engine.modelHubStartBatch(ids);
      toast(tf("已存预设 · 缺的 {0} 项已排进下载", ids.length));
    } catch (exc) {
      toast(tf("已存预设 · 下载没排上：{0}", errText(exc)));
    }
    return ids.length;
  }

  /** 存预设后顺手预热门闸一发（用户口径：预设后是预加载的好时机）：会话级门闸同款
   *  节流 / 去重 / 容量预判 / 静默纪律；预热炸了不挡保存也不弹错。 */
  async function warmPreloadAfterSave(seed: GenParamSeed): Promise<void> {
    try {
      await warmPreload(getPreloadGate(), {
        payload: () => seed as unknown as Record<string, unknown>,
      });
    } catch { /* 静默是口径 */ }
  }

  let nameBox: HTMLInputElement;
  let promptBox: HTMLTextAreaElement;
  /** 提示词值走变量：重画（轮询/换步）重建 textarea 也不丢输入 */
  let promptVal = "";
  const loadToggle = el("input", { attrs: { type: "checkbox" } }) as HTMLInputElement;
  const runToggle = el("input", { attrs: { type: "checkbox" } }) as HTMLInputElement;
  /** 存后预热默认勾（用户口径 2026-12-19）：存完顺手把权重预进常驻会话 */
  const preloadToggle = el("input", { attrs: { type: "checkbox" } }) as HTMLInputElement;
  preloadToggle.checked = true;

  /** 加速方式步：出厂加速预设逐行（可用性 presetOptionOf 判：没声明 / 没候选不装绿），点一行钉整套。 */
  function paintAccel(sec: HTMLElement, built: GenParamChips): void {
    // 这段自有壳：读取 placeholder 换掉时只清这壳 —— 合并步里清共享 sec 会把前一段擦掉
    const wrap = el("div", {});
    sec.appendChild(wrap);
    wrap.appendChild(el("div", { class: "ns-wizard-note", text: t("读取模型清单…") }));
    const famId = built.family();
    const fam = manifest?.families[famId] as PresetFamilyInfo | undefined;
    const rowsP: Promise<ModelLibraryRow[]> = rowsPromise ?? Promise.resolve([] as ModelLibraryRow[]);
    void rowsP.then((rows) => {
      if (!wrap.isConnected) return;
      clear(wrap);
      const cur = built.preset();
      const kbRows: HTMLElement[] = [];
      const vlist = el("div", { class: "ns-guide-vlist" });
      for (const def of GEN_PRESETS) {
        if (kind === "image" && (def.videoOnly || def.t2vaOnly)) continue;
        const opt = presetOptionOf(def, fam, rows, true, famId);
        const on = cur === def.id;
        const row = el("button", {
          class: `ns-chip-list-row${opt.disabled ? " is-disabled" : ""}`,
          attrs: { type: "button", title: opt.disabled ? opt.reason : def.title },
        }, [
          el("span", { class: "ns-chip-list-row-text", text: def.label }),
          el("span", {
            class: on && !opt.disabled ? "ns-wizard-ok" : "ns-wizard-note",
            text: opt.disabled ? opt.reason : on ? t("选中") : "",
          }),
        ]);
        if (!opt.disabled) {
          // 再点一次选中档 = 取消恢复默认（回「不加速」基态）；默认态没有行可点取消
          row.addEventListener("click", () => {
            built.applyPreset(on ? "" : def.id);
            draw();
          });
          // 键盘只落在可用的档上（禁用档 ↑↓ 跳过、Enter 不空转）
          kbRows.push(row);
        }
        vlist.appendChild(row);
      }
      wrap.appendChild(vlist);
      // 选中之后的明账：这套加速动了哪几格（角色 / 采样核 / 调度器 / 步数 / 步间缓存），
      // 以及受影响的是哪几步 —— 不用翻步猜「我刚钉了什么」
      const curDef = GEN_PRESETS.find((d) => d.id === cur);
      if (curDef) {
        const models = built.model.models();
        const bits: string[] = [];
        for (const role of curDef.roles) {
          bits.push(`${ROLE_LABEL[role] ?? role}=${models[role] || resolveRoleModel(role, famId, rows) || "-"}`);
        }
        for (const c of curDef.clears) bits.push(`${c} ${t("清掉")}`);
        if (curDef.sampler) bits.push(`sampler=${curDef.sampler}`);
        if (curDef.scheduler) bits.push(`scheduler=${curDef.scheduler}`);
        bits.push(`${t("步数")}=${built.controls.steps.value}`);
        if (curDef.stepCache) bits.push(`${t("步间缓存")}=${curDef.stepCache}`);
        wrap.appendChild(el("div", {
          class: "ns-guide-detail",
          text: `${t("受影响参数")}：${bits.join(" · ")} · ${t("受影响步：模型 / 采样 / 高级")}`,
        }));
        // 选中之后还能换：这套要的角色（adapter / vdn_stage 等）本机有几发候选就摆几行，
        // 点一行换钉（预设只保证「有得钉」，钉哪发由用户定）。默认收起：换钉格是次级修正
        // （主选择在上面那行明账里），展开摆参数页太长（2026-12-20 口径）
        const swapBox = el("div", {});
        let swapAny = false;
        for (const role of curDef.roles) {
          const list = rows.filter((r) => (r.role ?? "") === role && familyMatch(r, famId));
          if (!list.length) continue;
          swapAny = true;
          const box = el("div", { class: "ns-guide-modellist" });
          box.appendChild(el("div", { class: "ns-guide-modellist-role", text: `${ROLE_LABEL[role] ?? role}（${t("可换")}）` }));
          for (const r of list.slice(0, 12)) {
            const name = String(r.name ?? "");
            const on = models[role] === name;
            box.appendChild(modelRow(name, name, on, [quantOf(r), sizeText(r.size_gb)].filter(Boolean).join(" · "), () => {
              built.model.setRole(role, name);
              draw();
            }));
          }
          swapBox.appendChild(box);
        }
        if (swapAny) {
          wrap.appendChild(el("details", {}, [
            el("summary", { text: t("换模型件") }),
            swapBox,
          ]));
        }
      }
      // 加速缺口自报：选中那套加速预设要的权重——角色（adapter / vdn_stage 等）+ 出厂默认
      // LoRA（pika / two_pass 的 defaultLora）——缺的都给下载口（用户口径 2026-12-21「其他
      // 加速方式也要提供下载方式」）。本机已有候选就不算缺；plato 的 plato_key 是 local_only
      // （标定产物、无下载源），下载面不碰。没选就不报。
      if (curDef) {
        const missBox = el("div", {});
        wrap.appendChild(missBox);
        const dlNeed = curDef.defaultLora
          ? String(((fam?.sampling ?? {}) as Record<string, unknown>).default_lora ?? "").trim().replace(/\\/g, "/")
          : "";
        const dlBase = dlNeed.split("/").pop()?.toLowerCase() ?? "";
        paintMissingInto(missBox, (item) => {
          if (item.local_only) return false;
          if (curDef.roles.includes(item.role) && !resolveRoleModel(item.role, famId, rows)) return true;
          // 出厂 LoRA（pika / two_pass）：按 default_lora 对名 —— files 与 alt_files 都认
          // （上游发布名 *_comfy 与本机 v1 名是同一发 release）；不在盘上（item.present）才报。
          if (dlBase && item.role === "lora" && !item.present
            && item.files.concat(item.alt_files).some((f) => f.toLowerCase() === dlBase)) {
            return true;
          }
          return false;
        });
      }
      registerRows(stepId, kbRows, -1);
    });
  }

  /** 验证步（可选档两项独立，默认关）：试装载 / 试跑一发（出图出片都可开）；结果明账上屏并落进预设。 */
  /** 验证前先对账：已选参数逐行摆（家族 / 权重 / LoRA / 加速 / 尺寸 / 采样 / 按落点格）。 */
  function summaryRow(built: GenParamChips): HTMLElement {
    const c = built.controls;
    const spec = manifest?.families[built.family()];
    const s = built.values();
    const box = el("div", { class: "ns-param-group" });
    box.appendChild(el("div", { class: "ns-param-group-title", text: t("已选参数总结") }));
    const line = (label: string, value: string): void => {
      box.appendChild(el("div", { class: "ns-wizard-row" }, [
        el("span", { class: "ns-wizard-label", text: label }),
        el("span", { class: "ns-wizard-summary", text: value }),
      ]));
    };
    line(t("家族"), familyShortName(spec?.display) || built.family());
    // 提供方档：neolab 缺省不占行；外部家选中时这是总结里最关键的一格 ——
    // 外部作业不吃权重 / LoRA / 加速那套，摆它们就是谎报这一发真会发什么
    const prov = String(s.provider ?? "");
    const external = kind === "video" && (prov === "tela" || prov === "comfyui");
    if (external) {
      line(t("引擎"), prov);
    } else {
      line(t("模型"), built.model.dit() || t("自动"));
      const others = Object.entries(built.model.models()).filter(([, v]) => v);
      if (others.length) line(t("权重"), others.map(([k, v]) => `${ROLE_LABEL[k] ?? k} ${v}`).join(" · "));
      const loras = built.model.loras();
      if (loras.length) {
        line(t("LoRA"), loras.map((l) => `${l.path.split(/[\\/]/).pop() ?? l.path} ${l.strength}`).join(" · "));
      }
      // 没有加速方式就不摆这行（出图没可用预设时「无」只是噪声）
      const acc = GEN_PRESETS.find((d) => d.id === (String(s.preset ?? "") || built.preset()))?.label;
      if (acc) line(t("加速方式"), acc);
    }
    line(t("尺寸"), s.width && s.height ? `${s.width}×${s.height}` : "—");
    if (kind === "video" && s.frames && s.fps) line(t("时长"), `${secondsOfFrames(Number(s.frames), Number(s.fps))}s`);
    line(t("采样"), [
      tf("{0} 步", Number(c.steps.value)),
      `${t("种子")} ${c.seed.value}`,
      `${c.sampler.value} / ${c.scheduler.value}`,
    ].join(" · "));
    if (!external) {
      if (!built.rows.quant.hidden) line(t("量化"), c.quant.value);
      if (!built.rows.attn.hidden) line(t("注意力"), c.attn.value);
      if (!built.rows.stepCache.hidden) line(t("步间缓存"), c.stepCache.value);
    }
    // 未下载行：缺哪几件（与保存自动开取 autoFetchIds 同一份）——判据要实扫行，异步算，
    // 落定补上；不缺一件就不摆（总结只说有，没缺是常态）。外部家不摆：外部作业不吃权重那套。
    if (!external) {
      const missSlot = el("div", {});
      box.appendChild(missSlot);
      const rowsP: Promise<ModelLibraryRow[]> = rowsPromise ?? Promise.resolve([] as ModelLibraryRow[]);
      void rowsP.then((rows) => {
        if (!missSlot.isConnected) return;
        const ids = autoFetchIds(rows);
        if (!ids.length) return;
        missSlot.appendChild(el("div", { class: "ns-wizard-row" }, [
          el("span", { class: "ns-wizard-label", text: t("未下载") }),
          el("span", {
            class: "ns-wizard-bad",
            text: tf("{0} 项 · 保存时自动下载：{1}", ids.length, ids.join(" · ")),
          }),
        ]));
      });
    }
    return box;
  }

  /** 验证块（并进保存步，跟总结分家）：试装载 / 试跑两个可选开关，明账上屏。
   *  外部引擎不摆验证：试装载 / 试跑都走 neolab 引擎轨，拿它验外部家就是验错了对象 ——
   *  外部作业在外部进程的轮询轨上（没有 SSE），存好后用、到出片页真发一发。 */
  function verifyBlock(): HTMLElement {
    const box = el("div", { class: "ns-guide-verify" }, [
      el("div", { class: "ns-param-group-title", text: t("验证（可选）") }),
    ]);
    const external = externalSelected();
    if (external) {
      box.appendChild(el("div", {
        class: "ns-wizard-note",
        text: t("外部提供方的验证不在引导页里（作业走外部进程的轮询轨）：存好后用，到出片页真发一发。"),
      }));
    }
    loadToggle.disabled = external;
    runToggle.disabled = external;
    const loadLine = el("div", { class: "ns-wizard-row" }, [
      loadToggle,
      el("span", { text: t("试装载（把家族权重装进常驻会话验一发；向导同款口径）") }),
    ]);
    box.appendChild(loadLine);
    const loadOut = el("div", {});
    box.appendChild(loadOut);
    const paintLoad = (): void => {
      clear(loadOut);
      if (loadRun.status === "running") loadOut.appendChild(el("div", { class: "ns-wizard-note", text: t("装载中…") }));
      else if (loadRun.verify) {
        loadOut.appendChild(el("div", {
          class: loadRun.verify.ok ? "ns-wizard-ok" : "ns-wizard-bad",
          text: loadRun.verify.ok
            ? tf("试装载成功 · {0} ms", loadRun.verify.ms)
            : tf("试装载失败 · {0} ms（错误码原样上屏，不拦保存）", loadRun.verify.ms),
        }));
      }
      if (loadRun.code) loadOut.appendChild(el("div", { class: "ns-wizard-bad", text: loadRun.code }));
    };
    loadToggle.addEventListener("change", () => {
      if (!loadToggle.checked) { loadRun = { status: "idle", verify: null, code: "" }; paintLoad(); return; }
      loadRun = { status: "running", verify: null, code: "" };
      paintLoad();
      tryLoad().then((verify) => {
        loadRun = { status: "done", verify, code: verify.ok ? "" : t("装载失败（码见上方）") };
        paintLoad();
      }).catch((exc) => {
        loadRun = { status: "done", verify: null, code: errText(exc) };
        paintLoad();
      });
    });
    paintLoad();

    {
      const vid = kind === "video";
      const runLine = el("div", { class: "ns-wizard-row" }, [
        runToggle,
        el("span", {
          text: vid
            ? t("试跑出片（探针尺寸真发一发；仅 vram_oom 自动降档 ≤2 次）")
            : t("试跑出图（探针尺寸真发一发；仅 vram_oom 自动降档 ≤2 次）"),
        }),
      ]);
      box.appendChild(runLine);
      const runOut = el("div", {});
      box.appendChild(runOut);
      const paintRun = (): void => {
        clear(runOut);
        if (runRun.status === "running") runOut.appendChild(el("div", { class: "ns-wizard-note", text: vid ? t("出片中…") : t("出图中…") }));
        for (const note of runRun.notes) runOut.appendChild(el("div", { class: "ns-wizard-note", text: note }));
        if (runRun.verify) {
          runOut.appendChild(el("div", {
            class: runRun.verify.ok ? "ns-wizard-ok" : "ns-wizard-bad",
            text: runRun.verify.ok
              ? (vid ? tf("试跑出片成功 · {0} ms", runRun.verify.ms) : tf("试跑出图成功 · {0} ms", runRun.verify.ms))
              : (vid ? t("试跑出片未过（原始值 + 明账落进预设，用户定夺存不存）")
                : t("试跑出图未过（原始值 + 明账落进预设，用户定夺存不存）")),
          }));
        }
        if (runRun.code && runRun.code !== "vram_oom") {
          runOut.appendChild(el("div", { class: "ns-wizard-bad", text: runRun.code }));
        }
      };
      runToggle.addEventListener("change", () => {
        if (!runToggle.checked) { runRun = { status: "idle", verify: null, code: "", notes: [] }; paintRun(); return; }
        runRun = { status: "running", verify: null, code: "", notes: [] };
        paintRun();
        tryRun().then((res) => {
          runRun = { status: "done", verify: res.verify, code: res.code, notes: res.notes };
          paintRun();
        }).catch((exc) => {
          runRun = { status: "done", verify: null, code: errText(exc), notes: [] };
          paintRun();
        });
      });
      paintRun();
    }
    return box;
  }

  /** LLM 步（可选档，2026-12-20 口径）：不配不影响出图出片；Agent 与提示词增强 / 反推
   *  这些功能才必须配这条链。生成页的增强 / 反推吃这条链，本机 LLM 与生成同卡时显存窗口
   *  在生成前自动腾让、终态后自动恢复 —— 装机 / 换机时常要补，摆在保存步前头一次配齐。表单是设置页同一份
   *  共用件（lib/llm-settings.ts），壳建一回就用同一枚（重画不重建，填了一半的输入不丢）。
   *  步名就叫 LLM（2026-12-20 口径：这里都是设置，加「设置」二字多余）。 */
  function paintLlm(sec: HTMLElement): void {
    sec.appendChild(el("div", { class: "ns-guide-sec-title" }, [el("span", { text: "LLM" })]));
    sec.appendChild(el("div", {
      class: "ns-wizard-note",
      text: t("LLM 可选：不配不影响出图出片；但 Agent 与提示词增强 / 反推这些功能必须配这条链。配置与设置页「模型（LLM）」是同一份；本机 LLM 与生成同卡时，显存窗口在生成前自动腾让、终态后自动恢复。"),
    }));
    if (llmFormEl === null) llmFormEl = llmSettingsForm();
    sec.appendChild(llmFormEl);
  }

  /** 保存步（验证并入）：步内 tab（总结 / 验证 / 管理）+ 名字 / 预填提示词 / 保存行恒摆。
   *  步内 tab 口径（2026-12-20）：总结 / 验证 / 管理不再竖着叠；保存动作不藏 tab 后 ——
   *  名字 / 提示词 / 保存行恒摆，切 tab 看段。 */
  function paintSave(sec: HTMLElement, built: GenParamChips): void {
    const tabs = [
      { id: "summary", label: t("总结") },
      { id: "verify", label: t("验证") },
      { id: "manage", label: t("管理") },
    ];
    sec.appendChild(subTabBar("save", tabs));
    const active = subTabActive("save", tabs);
    if (active === "summary") sec.appendChild(summaryRow(built));
    else if (active === "verify") sec.appendChild(verifyBlock());
    else paintManage(sec);
    nameBox = textInput(nameTouched ? nameBox?.value ?? "" : defaultName(), { maxlength: "40" });
    nameBox.classList.add("ns-guide-quiet");
    nameBox.addEventListener("input", () => { nameTouched = true; });
    sec.appendChild(el("div", { class: "ns-wizard-row" }, [
      el("span", { class: "ns-wizard-label", text: t("名字") }), nameBox,
    ]));
    // 没碰过就把默认提示词落进变量（试跑 payload 读的是变量，不是壳上的值）
    if (!promptTouched && !promptVal) promptVal = DEFAULT_PROMPT[kind];
    promptBox = textarea(promptVal, 1);
    promptBox.classList.add("ns-guide-quiet", "ns-guide-prompt");
    promptBox.addEventListener("input", () => { promptVal = promptBox.value; promptTouched = true; });
    sec.appendChild(el("div", { class: "ns-wizard-row" }, [
      el("span", { class: "ns-wizard-label", text: t("预填提示词（可选）") }), promptBox,
    ]));
    // 存后预热摆出来、默认勾：静默纪律照旧（失败不弹错不挡保存），勾不勾用户看得见
    const preloadRow = el("div", { class: "ns-wizard-row" }, [
      preloadToggle,
      el("span", {
        text: t("存后预热"),
        attrs: { title: t("静默把权重装进常驻会话（生成页预热同款纪律：失败不弹错、不挡保存；缺件排队中不发）") },
      }),
    ]);
    sec.appendChild(preloadRow);
    // 只剩「保存」一枚（用户口径 2026-12-21 去「存好并用」）：存 + 把缺的排进下载 +
    // 留在本页看进度。busy 时禁用，防连点。
    const saveRow = el("div", { class: "ns-wizard-row" });
    const saveBtn = button(t("保存"), () => void doSave(), "primary") as HTMLButtonElement;
    saveBtn.disabled = busy;
    saveRow.appendChild(saveBtn);
    sec.appendChild(saveRow);
  }

  /** 管理段（保存步的步内 tab）：本落点已存的列出来（删除 / 改名都在这，别处只管用）。 */
  function paintManage(sec: HTMLElement): void {
    const manageSec = el("div", {});
    sec.appendChild(manageSec);
    void readGenPresets(studio).then((rows) => {
      if (!manageSec.isConnected) return;
      clear(manageSec);
      manageSec.appendChild(el("div", { class: "ns-guide-sec-title" }, [el("span", { text: t("已存预设") })]));
      const mine = presetsOfPage(rows, kind);
      if (!mine.length) {
        manageSec.appendChild(el("div", { class: "ns-wizard-note", text: t("还没有存过") }));
        return;
      }
      const vlist = el("div", { class: "ns-guide-vlist" });
      for (const row of mine) {
        const del = el("button", {
          class: "ns-chip-list-del", attrs: { type: "button", title: t("删除这条预设") }, text: "×",
        }) as HTMLButtonElement;
        del.addEventListener("click", () => {
          void deleteGenPreset(studio, row.id).then(() => draw()).catch((exc) => toast(errText(exc)));
        });
        vlist.appendChild(el("div", { class: "ns-chip-list-row" }, [
          el("span", { class: "ns-chip-list-row-text", text: presetRowOf(row) }),
          del,
        ]));
      }
      manageSec.appendChild(vlist);
    });
  }

  /** 出图没有可用加速就不摆加速步（不硬加一步空流程）。 */
  function accelApplicable(): boolean {
    const fam = manifest?.families[family];
    if (!fam) return kind === "video";
    return GEN_PRESETS.some((d) => {
      if (kind === "image" && (d.videoOnly || d.t2vaOnly)) return false;
      return !presetOptionOf(d, fam as PresetFamilyInfo, [], false, family).disabled;
    });
  }

  /** 步数按内容定（2026-12-20 二次口径整合；模型配置统一摆模型步、不拆步）：
   *  家族 → 引擎（出片才有）→ 模型（根格 + 两家解析路径 + 权重 / LoRA；外部家收掉权重段）
   *  → 参数 → LLM → 保存。参数步里加速 / 进阶外部家也收掉（不吃这套）。 */
  function stepIds(): string[] {
    const ids: string[] = [];
    ids.push("family");
    if (kind === "video") ids.push("provider");
    ids.push("weights");
    ids.push("params");
    // LLM 步排在保存步前：装机 / 换机时常要补的一格，配完就存
    ids.push("llm", "save");
    return ids;
  }

  const STEP_LABEL_BY_ID: Record<string, string> = {
    provider: t("引擎"), family: t("家族"), weights: t("模型"), params: t("参数"),
    llm: "LLM", save: t("保存"),
  };

  function draw(): void {
    if (!manifest) {
      clear(stepsBar);
      clear(body);
      body.appendChild(el("div", {
        class: manifestErr ? "ns-wizard-bad" : "ns-wizard-note",
        text: manifestErr
          ? `${t("引擎没起来：读不到模型家族，挑不出一发参数")}（${manifestErr}）`
          : t("读取模型家族中…"),
      }));
      return;
    }
    const built = ensureChips();
    family = built.family();
    // 步数先收（提供方步要看 chips 里的 provider 档）：chips 没建就谈不了外部家选没选
    const ids = stepIds();
    if (!ids.includes(stepId)) stepId = ids[0];
    const curIdx = ids.indexOf(stepId);
    // 步骤条：走过 = ✓ 绿圈 + 连线，当前 = 编号蓝圈，未到 = 编号灰圈；随便跳
    clear(stepsBar);
    stepsBar.classList.add("ns-steps");
    ids.forEach((id, i) => {
      if (i > 0) stepsBar.appendChild(el("span", { class: "ns-step-link" }));
      const done = i < curIdx;
      const on = i === curIdx;
      stepsBar.appendChild(el("button", {
        class: `ns-step-item${done ? " is-done" : ""}${on ? " is-on" : ""}`,
        attrs: { type: "button" },
        on: { click: () => gotoStep(id) },
      }, [
        el("span", { class: "ns-step-dot", text: done ? "✓" : String(i + 1) }),
        el("span", { class: "ns-step-label", text: STEP_LABEL_BY_ID[id] }),
      ]));
    });
    clear(body);
    rowSets.clear();
    const quant = built.rows.quant.hidden ? "" : built.controls.quant.value;
    const dit = built.model.dit().split(/[\\/]/).pop() ?? "";
    fitSlot = el("div", { class: "ns-wizard-row" });
    body.appendChild(fitSlot);
    drawFitOnly();
    // 一步一屏；步骤条随便跳（点击不受「已走过」限制），步内直接展开
    const sec = el("section", { class: "ns-guide-sec" });
    if (stepId === "provider") paintProvider(sec, built);
    else if (stepId === "family") paintFamily(sec, built);
    else if (stepId === "weights") paintWeights(sec, built);
    else if (stepId === "params") paintParamsStep(sec, built);
    else if (stepId === "llm") paintLlm(sec);
    else paintSave(sec, built);
    body.appendChild(sec);
    // 每步右下角摆上一步 / 下一步（ghost 档，不强化）：鼠标流不用回顶部步骤条
    body.appendChild(el("div", { class: "ns-wizard-row" }, [
      el("span", { class: "ns-wizard-nav-gap" }),
      button(t("上一步"), () => {
        const i = ids.indexOf(stepId);
        if (i > 0) { stepId = ids[i - 1]; draw(); }
      }),
      button(t("下一步"), () => {
        const i = ids.indexOf(stepId);
        if (i < ids.length - 1) { stepId = ids[i + 1]; draw(); }
      }),
    ]));
    // 最下面键盘操作提示（2026-12-20 口径）：滚到底顶栏提示看不见，页底补同一句
    body.appendChild(el("div", {
      class: "ns-wizard-note ns-guide-kbd-hint ns-guide-kbd-bottom",
      text: KBD_HINT,
    }));
    refreshFit(family, quant, dit, loraPathsOf(built));
    applyCursor();
    // 取件在跑 / 在队：轮询重画当前步（名字/提示词值走变量保住，不丢输入）
    if (hubTimer !== null) { clearInterval(hubTimer); hubTimer = null; }
    if (shouldPollHub(hubState)) {
      hubTimer = setInterval(() => {
        void engine.modelHubState().then((st) => {
          // done_count 变大 = 这一轮落位了一发：缺口清单重扫 + 共用模型库作废重扫 ——
          // 落位的件要从「缺」翻成「本机有」，不重读这一步就停在旧缺口上。
          const done = Number(st.done_count ?? 0);
          if (done > hubDoneSeen) {
            hubDoneSeen = done;
            invalidateModelLibrary();
            rowsPromise = freshRows();
            void engine.modelGaps().then((g) => { gaps = g; gapsErr = ""; draw(); }).catch(() => {});
            // 权重落位：用向导新清单把选中加速预设缺的角色 / 出厂 LoRA 直接钉回 ——
            // VDN 默认加速的 vdn_stage、Pi 的 adapter、pika 那套的出厂 LoRA 都在这一发钉上。
            // 走向导新清单（生成面板的 ditRows 是建控件那一刻的旧份，认不到刚落位的件）；
            // setRole / applySeed 是程序侧钉扎，不触发 change 与冲突对账。
            const pid = chips?.preset() ?? "";
            const def = GEN_PRESETS.find((d) => d.id === pid);
            if (def) {
              void rowsPromise.then((rows) => {
                if (!chips) return;
                const models = chips.model.models();
                for (const role of def.roles) {
                  if (models[role]) continue;
                  const name = resolveRoleModel(role, family, rows);
                  if (name) chips.model.setRole(role, name);
                }
                if (def.defaultLora) {
                  const dl = String(((manifest?.families[family]?.sampling ?? {}) as Record<string, unknown>).default_lora ?? "").trim();
                  if (dl) {
                    const want = dl.replace(/\\/g, "/").toLowerCase();
                    const hit = loraCandidates(rows, family).find((r) =>
                      String(r.path ?? "").replace(/\\/g, "/").toLowerCase().endsWith("/" + want));
                    if (hit && !chips.model.loras().some((l) => String(l.path ?? "") === hit.path)) {
                      chips.model.applySeed({ loras: [{ path: hit.path, strength: 1 }] });
                    }
                  }
                }
              });
            }
          }
          hubState = st;
          draw();
        }).catch(() => { hubState = null; });
      }, POLL_MS);
    }
  }

  paintTopBar();
  draw();
  void loadSide();
  try {
    const m = await engine.manifest();
    manifest = m;
    // 家族表出图出片并排：落点不用先选，点中谁跟谁走
    fams = Object.keys(m.families);
    family = fams.find((id) => (kind === "image" ? m.media[id] === "image" : m.media[id] === "video"))
      ?? fams[0] ?? "";
    manifestErr = "";
  } catch (exc) {
    manifest = null;
    manifestErr = errText(exc);
  }
  draw();
}

/* ---------- 「我的预设」chip（生成页 chip 行，排在参数 chip 后） ----------
 *  这一枚只管「用」：点行钉回 / 行尾 × 删 / 引导入口。存预设不在这里 ——
 *  生成页 dock 的「存预设」钮直存当前这一发（默认名 = 家族名片 + 摘要）。
 *  出图页 / 出片页 / 画布生成节点共用这一枚：点行 = apply（家族先换、
 *  再钉存过的那几格、预填提示词），调用方自己落盘（画布 writeParams、页面 flush）。 */
export function myPresetsChip(o: {
  kind: "image" | "video";
  families: string[];
  chips: GenParamChips;
  /** 提示词落点（画布生成节点没有提示词框：不交就不预填） */
  promptField: HTMLTextAreaElement | null;
  /** 点行钉回成功之后交回这一行（画布写回节点存档；页面不用就忽略） */
  onApplied?: (row: GenPresetRow) => void;
  /** 引导入口（独立页 #/preset-guide）；不交就不摆这行 */
  onNewPreset?: () => void;
}): HTMLElement {
  const listBody = el("div", { class: "ns-chip-list-wrap" }, [el("div", { class: "ns-chip-list" })]);
  const chip = chipPanel({
    label: t("我的预设"),
    // chipPanel 壳上只显 value（label 只进 title）：不给值这颗 chip 就是一枚空 ▾，人认不出它是什么
    value: t("我的预设"),
    title: t("引导存好的一发参数：点一行钉回本页（家族对不上的行禁用并说破）；管理在预设引导页"),
    panelClass: "ns-chip-list-panel-auto",
    body: listBody,
    onPanelOpen: () => fillList(),
  });
  // 有预设才显示（用户口径 2026-12-25「krea2 没有预设，显示是干扰」）：库是异步读的
  // （一次一发缓存），读到之前先藏着；这一 kind 一条都没有就整枚不摆 —— 空库不占一颗空
  // chip。显隐与浮层内容同一判据（presetsOfPage 按 page 筛）；家族对不上的行在浮层里
  // 禁用并说破（presetRow），显隐不绑节点现选家族 —— image / video 页的 chip 建一次不
  // 重建，绑了家族会在换家族后停在旧判据上。
  chip.el.hidden = true;
  void readGenPresets(studio).then((rows) => {
    if (presetsOfPage(rows, o.kind).length) chip.el.hidden = false;
  });

  function fillList(): void {
    const list = listBody.querySelector(".ns-chip-list") as HTMLElement;
    list.replaceChildren(el("div", { class: "ns-wizard-note", text: t("读取中…") }));
    // 列表是异步铺的：place() 那一下 reposition 量到的是「读取中…」一行的高度，
    // 铺完得重新锚一次（与 chipList 的 onFilter 重锚同一条规矩）—— 否则浮层停在
    // 占位行的高度上，行多了就垂到 chip 底下 / 出视口，看着就是「列表被裁了」。
    void readGenPresets(studio).then((rows) => {
      const mine = presetsOfPage(rows, o.kind);
      const head: HTMLElement[] = [];
      if (o.onNewPreset) {
        head.push(actionRow(t("＋ 新建预设…（引导）"), t("引导一遍：选模型 → 挑参数 → 存预设"), o.onNewPreset));
      }
      if (!mine.length && head.length === 1) {
        list.replaceChildren(...head, el("div", {
          class: "ns-wizard-note",
          text: t("还没有预设：点「＋ 新建预设…」走一遍引导"),
        }));
        if (!chip.panel.hidden) chip.reposition();
        return;
      }
      list.replaceChildren(...head, ...mine.map((row) => presetRow(row)));
      if (!chip.panel.hidden) chip.reposition();
    });
  }

  function actionRow(label: string, title: string, run: () => void): HTMLElement {
    return el("button", {
      class: "ns-chip-list-row ns-preset-action-row",
      attrs: { type: "button", title },
      text: label,
      on: { click: () => { chip.close(); run(); } },
    });
  }

  function presetRow(row: GenPresetRow): HTMLElement {
    const fits = genPresetFits(row, o.families);
    const text = el("span", { class: "ns-chip-list-row-text", text: presetRowOf(row) });
    const verify = row.verify
      ? el("span", {
        class: "ns-wizard-gap-flag is-optional",
        text: row.verify.mode === "load" ? t("试装过") : t("试跑出过"),
        attrs: {
          title: row.verify.ok
            ? tf("验证通过 · {0} ms", row.verify.ms)
            : tf("验证未过 · {0} ms（明账落进预设）", row.verify.ms),
        },
      })
      : null;
    const fitSlot = el("span", { class: "ns-wizard-note" });
    const rowEl = el("div", {
      class: `ns-chip-list-row${fits ? "" : " is-disabled"}`,
      attrs: {
        role: "button", tabindex: fits ? "0" : "-1",
        title: fits ? t("钉回本页") : t("这张预设钉的家族不在本页可吃叠：钉了引擎也显式拒"),
      },
    }, [text, verify, fitSlot]);
    rowEl.addEventListener("click", () => {
      if (!fits) return;
      applyGenPresetSeed(o, row);
      toast(tf("已应用预设「{0}」", row.name));
      chip.close();
      o.onApplied?.(row);
    });
    // fit 徽标按家族去重异步补（缓存命中就不多打请求）；seed 钉了 LoRA 就按钉的算
    if (row.seed.family) {
      const seedLora = (row.seed.loras ?? []).map((l) => String(l.path ?? "")).filter(Boolean).join(",");
      void fetchFit(String(row.seed.family), String(row.seed.quant ?? ""), "", seedLora).then((v) => {
        if (!v || !fitSlot.isConnected) return;
        fitSlot.textContent = v.verdict === "fits" ? t("跑得动")
          : v.verdict === "may_run_slower" ? t("可能慢")
            : v.verdict === "won't_fit" ? t("跑不动") : t("判不出");
        fitSlot.title = fitBadge(v).getAttribute("title") ?? "";
      });
    }
    return rowEl;
  }

  return chip.el;
}

/** 预设钉回生成页：家族换了先重铺家族面，再钉存过的那几格 + 预填提示词。
 *  promptField 可空（画布生成节点没有提示词框：提示词不预填，参数照钉）。 */
function applyGenPresetSeed(o: { chips: GenParamChips; promptField: HTMLTextAreaElement | null }, row: GenPresetRow): void {
  const fam = String(row.seed.family ?? "");
  if (fam && fam !== o.chips.family()) o.chips.model.setFamily(fam);
  applyStoredValues({ chips: o.chips, seed: row.seed });
  if (o.promptField && String(row.prompt ?? "").trim()) o.promptField.value = row.prompt;
}