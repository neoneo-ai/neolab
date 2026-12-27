/** 生视频页：整页舞台 + 钉在页底的聊天框输入卡（版式照原桌面端出视频页）。
 *  一句话 + 首帧（可选尾帧 / 参考素材）直接出一段视频；帧数只列 17n+5 网格上的合法值。 */
import {
  artifactMediaId, artifactName, artifactUrl, assetUrl, EngineError, engine, openJobEvents,
  studio, uploadReference,
  type Manifest, type MediaAsset, type StudioTaskRow,
} from "../engine";
import {
  applyGenPreset, applyStoredValues, chipGroup, chipPanel, errText, genPage, genParamChips, mediaSlot, resultCard, turboOf, variantOf,
  type GenParamChips, type GenParamHost, type SlotItem,
} from "../composer";
import { clear, el, toast } from "../ui";
import { icon } from "../lib/icons";
import { openPresetPicker, randomPromptText } from "../lib/preset-picker";
import { getPreloadGate, warmPreload } from "../lib/preload-gate";
import { shortcuts } from "../lib/shortcuts";
import { myPresetsChip, stashGuideSeed } from "../lib/preset-guide";
import { genPresetFits, readGenPresets } from "../lib/preset-store";
import { promptDisplayName, takePromptHandoff } from "../lib/prompts-view";
import { takeVideoReverseHandoff } from "../lib/reverse-view";
import { takeDirectorHandoff } from "../lib/director-handoff";
import { setCanvasHandoff } from "../lib/canvas-handoff";
import { type CanvasAssetRoot } from "../lib/canvas-store";
import { presetSeedFits, readPreset } from "../lib/home-preset";
import { GEN_PRESETS } from "../lib/gen-presets";
import { flushGenMemory, readGenMemory, rememberGenMemory } from "../lib/gen-memory";
import { takeGenReuseHandoff } from "../lib/gen-reuse-handoff";
import { planMaterialRestore, type MaterialItem } from "../lib/reuse-materials";
import { seedSummary } from "../lib/gen-params";
import { queueTrack } from "../lib/queue-panel";
import { deleteOutputFile, reuseParams, sharePackage, showRequestJson } from "../lib/result-actions";
import {
  RESULT_BATCH_LIMIT, dropFromBatches, flattenBatches, mediaNamesOf, pushBatch,
  restoreBatches, runOutcome, stageStatus, type ResultBatch,
} from "../lib/job-stream";
import type { HandoffItem } from "../lib/canvas-handoff";
import type { PageContext } from "../lib/registry";
import { t, tf } from "../lib/i18n";

/** 尺寸档、秒数档与家族帧网格的换算全在 lib/gen-params.ts：出片页、生图页与画布上的生成节点
 *  吃同一份档位，改一处三处一起跟上（帧数是算出来的，谁都不该在这一行算 17n+5）。 */

function codeOf(exc: unknown): string {
  return exc instanceof EngineError ? exc.code : "unknown";
}

export async function renderVideo(host: HTMLElement, ctx?: PageContext): Promise<void> {
  clear(host);
  host.classList.add("ns-gen-page");
  const page = genPage({
    title: t("创建视频"),
    sub: t("选一张图，写一句话，然后生成"),
    placeholder: t("描述这段视频要拍成什么样…（Ctrl+Enter 直接生成）"),
    runLabel: t("生成视频"),
  });
  host.appendChild(page.root);

  // 提示词库那一发：点「拿去生视频」带过来的正文先落进框里（词库不依赖引擎，引擎没起来也照填）。
  const handed = takePromptHandoff("video");
  if (handed) {
    page.prompt.value = handed.text;
    page.prompt.focus();
    toast(tf("已填入提示词库的「{0}」", promptDisplayName(handed.name) || t("未命名")));
  }
  // 视频反推页那一发：「填到生视频页」递过来的正文（与词库同一套交接位，后写的赢）
  const reversed = takeVideoReverseHandoff();
  if (reversed) {
    page.prompt.value = reversed.text;
    page.prompt.focus();
    toast(tf("已填入视频反推的「{0}」", reversed.name || t("未命名")));
  }

  let manifest: Manifest;
  try {
    manifest = await engine.manifest();
  } catch (exc) {
    page.run.disabled = true;
    page.showErr(codeOf(exc), exc instanceof Error ? exc.message : String(exc));
    return;
  }

  const fams = Object.keys(manifest.families).filter((id) => manifest.media[id] === "video");
  if (!fams.length) {
    page.run.disabled = true;
    page.showErr("capability_unsupported", t("manifest 里没有视频家族"));
    return;
  }

  const limits = manifest.ref_limits;
  const pick = (kind: "image" | "video" | "audio") => async (file: File): Promise<SlotItem> => {
    const saved = await uploadReference(file);
    return { path: saved.path, name: saved.name, kind, url: URL.createObjectURL(file) };
  };

  const firstSlot = mediaSlot({ label: t("首帧"), max: 1, accept: "image/*", kind: "image", library: true, onPick: pick("image") });
  const lastSlot = mediaSlot({ label: t("尾帧"), max: 1, accept: "image/*", kind: "image", library: true, onPick: pick("image") });
  const refImages = mediaSlot({
    label: t("参考图"), multiple: true, max: limits.ref_images ?? 9, accept: "image/*", library: true, onPick: pick("image"),
  });
  const refVideos = mediaSlot({
    label: t("参考视频"), multiple: true, max: limits.ref_videos ?? 3, accept: "video/*", library: true, onPick: pick("video"),
  });
  const refAudios = mediaSlot({
    label: t("参考音频"), multiple: true, max: limits.ref_audios ?? 3, accept: "audio/*", library: true, onPick: pick("audio"),
  });
  page.deck.append(firstSlot.el, lastSlot.el, refImages.el, refVideos.el, refAudios.el);
  // 参考音频单独一发没有视觉锚：契约要求它伴随图 / 视频（引擎按布局显式拒），方块 title 先说清
  refAudios.el.title = t("参考音频必须伴随图 / 视频（单独一发没有视觉条件行）");

  /* continuation 链源（能力位 capabilities.continuation 门控；host 通用透传，零改动）：
     入口 = 结果卡「续接此段」（钮把记录 id 带进来）与画布视频节点（媒体坐标 / 记录 id）——
     前端不放手填格（输入框已经够复杂，用户定案 2026-12-15）。带入后亮一枚「续接自」
     chip（带清除），提交时有值才进 continue_from。
     chip 上摆的是人话标签（这一段的提示词前缀，拿不到就「上一段」）——记录 id 是
     内部账（2026-12-15 用户定案：用户不认 id），只进 continue_from，不上屏。 */
  let contSource = "";
  const contChip = el("div", { class: "ns-cont-chip" });
  const contChipLabel = el("span", { class: "ns-cont-chip-label" });
  const contChipClear = el("button", {
    class: "ns-cont-chip-x",
    attrs: { type: "button", title: t("清除续接") },
    on: { click: () => setContSource("") },
  }, [icon("cross", 10)]);
  contChip.appendChild(contChipLabel);
  contChip.appendChild(contChipClear);
  page.deck.append(contChip);
  function setContSource(value: string, label = ""): void {
    contSource = String(value ?? "").trim();
    const shown = String(label ?? "").trim();
    contChipLabel.textContent = contSource
      ? tf("续接自：{0}", shown || t("上一段"))
      : "";
    contChip.title = contSource
      ? t("接着这一段的记录生成下一段；清除后回到常规作业")
      : "";
    contChip.hidden = !contSource;
  }
  setContSource("");

  /** 结果卡「续接此段」：把这一段的记录 id 自动带进续接源。现拿的 id 优先；恢复卡
   *  只有作业 id —— 补查一发全快照（引擎重启作业没了 = 明说不可得，不装带上了）。
   *  当前家族没续接能力位先说破（引擎侧也会显式拒，界面不替它装成功）。
   *  cont.label = 这一段的提示词（chip 上人话标签的来源，可空）。 */
  /** 链全片 = 一等产物（独立结果卡，`.chain.mp4` 按文件名认）；段卡上不再做切换钮。 */

  async function fillContFrom(cont: { id?: string; jobId?: string; label?: string }): Promise<void> {
    const caps = manifest.families[model.family()]?.capabilities || {};
    if (caps.continuation !== true) {
      toast(t("当前家族不支持续接链（能力位 capabilities.continuation）"));
      return;
    }
    // id 铺卡时已预解析（活卡 = 完成快照；恢复卡 = 问记录 store）。点按仍没有 =
    // 记录中途被逐出之类 —— 说破；不再回查作业快照（快照在内存里，引擎重启就没了）。
    const source = String(cont.id ?? "");
    if (!source) {
      toast(t("记录 id 已不可得（引擎重启或记录被逐出），续不上这一段"));
      return;
    }
    setContSource(source, String(cont.label ?? ""));
    toast(t("已带上这一段的续接源，接着生成下一段"));
  }

  /* 参数四枚（模型家族 / 尺寸 / 时长 / 参数）与参数面板是生图页与画布生成节点同一件
     （composer.genParamChips）：CFG 区间、采样核 / 调度器档、DiT 档、锚点噪声 / TAE / 放大 / 音轨
     与帧网格上的时长档全在那一件里按家族铺。这一页只管生成模式档与素材落点（模式决定要哪些素材）。
     首页那张参数预设卡点进来的这一发（`#/video?preset=<卡 id>`）：预设本体在版式里（首页卡的配置，
     不是一枚应用），这里现读一份。家族 / 权重 / LoRA / 尺寸 / 时长由共用胶囊按 seed 铺，
     DiT 档与预填提示词在 chips 建完之后补（家族对不上就不铺，宁落出厂档）。 */
  const preset = await readPreset(studio, String(ctx?.query?.preset ?? ""), "video");
  const presetSeed = preset && presetSeedFits(preset.seed, fams) ? preset.seed : undefined;
  /* 没有预设深链才接「这一页最近用过的那一发」（lib/gen-memory）：出片一段要十几分钟，
     家族 / 变体 / 时长 / 锚点噪声这些格重开页面落回出厂档 = 每次重挑。预设深链是显式意图，优先。 */
  const memorySeed = presetSeed ? null : readGenMemory("video", fams);
  let built: GenParamChips | null = null;
  /* adapter 那一格动了要重铺模式档（全参考在蒸馏 adapter 下是引擎显式拒的）：
      上一次见过的 adapter 选择记在这里，变了才重铺，不给每格参数改动都陪跑一遍。 */
  let lastAdapter = "";
  let lastDit = "";
  /* 引擎提供方（P2 双家）：显式选、永不自动路由（neolab 缺省）。档位住模型家族弹窗底部
     （「引擎提供方」一格），chip 壳上带非缺省后缀；外部家不可用 = 弹窗内提示 + 状态行明说，
     生成时后端按显式失败码拒（provider_unavailable / provider_busy），界面不装成功。 */
  let providersState: { id: string; available: boolean; mode: string }[] = [];
  const providerNote = el("p", { class: "ns-panel-hint", text: "", attrs: { hidden: "" } });
  /* 提示只在「选了不可用那家」之后才摆（没选它就说不可用是噪音）：选中值与探测态
     两头都重 paint 一次 */
  const paintProviderNote = (): void => {
    const sel = built?.model.provider() ?? "neolab";
    const hit = providersState.find((p) => p.id === sel);
    providerNote.textContent = hit && !hit.available
      ? tf("「{0}」当前不可用：{1}", sel, t("看设置「外部提供方」一栏的探测明细"))
      : "";
    providerNote.hidden = providerNote.textContent === "";
  };
  const chips = genParamChips({
    kind: "video",
    families: fams,
    manifest,
    seed: presetSeed ?? memorySeed ?? undefined,
    title: t("内核自定义：生成家族 + 各角色权重 + LoRA（只发你改过的那几格）"),
    provider: {
      options: [
        { value: "neolab", label: t("neolab · 默认引擎") },
        { value: "tela", label: "tela" },
        { value: "comfyui", label: "ComfyUI" },
      ],
      value: "neolab",
      note: providerNote,
      onChange: (sel) => {
        const hit = providersState.find((p) => p.id === sel);
        if (hit && !hit.available) {
          page.setStatus(tf("「{0}」当前不可用：{1}", sel, t("看设置「外部提供方」一栏的探测明细")));
        }
        paintProviderNote();
      },
    },
    // 面板里任何一格动了就进档（攒一档再落盘）；adapter 进出还要重铺模式档；
    // 顺路静默预热（B5）：家族 / DiT 档 / 点名权重一动就把权重先装进常驻会话（门闸节流去重）
    onChanged: () => {
      if (built) {
        rememberGenMemory("video", built.values());
        void warmPreload(getPreloadGate(), built);
      }
      const sel = model.models().adapter ?? "";
      const dit = model.dit();
      if (sel !== lastAdapter) {
        lastAdapter = sel;
        // 取消那一发当场说清候选回全表；选中那头的「候选为甚变少」由 applyMode 尾说
        if (!sel) page.setStatus(t("加速 adapter 已取消：DiT 候选恢复全表"));
        queueMicrotask(() => applyMode());
      }
      // 手切 DiT 到没验过的档而 adapter 在场：当场给警告（不等下一次模式重铺）
      if (dit !== lastDit) {
        lastDit = dit;
        if (sel && dit && (variantOf(dit) !== "fl2va" || turboOf(dit))) {
          page.setStatus(t("这一发 DiT 档与加速 adapter 的兼容性未验过；出问题换回出厂 pruned fl2va"));
        }
      }
    },
    /* 共用件在家族落定那一下会回灌一次（构造末尾就铺家族出厂档）。那一会儿这一发的工厂还没建完
       —— chips / modeChip 都还没落位，直接铺就是摸未初始化的位。挪到微任务里，工厂建完再铺。 */
    onFamily: (host) => { queueMicrotask(() => applyMode(host)); },
    onLoaded: () => {
      queueMicrotask(() => {
        // 记忆 / 预设带着加速预设而清单那时没到手（候选判不出）：到手补钉一发
        if (memorySeed?.preset) chips.applyPreset(memorySeed.preset, true);
        applyMode(chips);
      });
    },
    /* 加速预设落定：t2va 风格那一套（VDN）的验收面只覆盖文生视频 —— 锚点 / 参考是
       引擎显式拒的（vdn_pairing_violation），模式切回文生视频并把没进验收面的素材清掉。 */
    onPreset: (id) => {
      const def = GEN_PRESETS.find((x) => x.id === id);
      if (!def?.t2vaOnly) return;
      if (modeCur === "t2va") return;
      if (!modeOpts.some((op) => op.value === "t2va")) return;
      modeCur = "t2va";
      firstSlot.clear();
      lastSlot.clear();
      refImages.clear();
      refVideos.clear();
      refAudios.clear();
      applyMode();
      toast(t("VDN 加速只走文生视频：锚点与参考素材已清掉"));
    },
  });
  built = chips;
  const model = chips.model;
  const { width, height, steps, seed } = chips.controls;
  const rows = chips.rows;

  // 静默预热（B5）：页面一开就把恢复出来的家族先装进常驻会话 —— 首发生成的装载空窗
  // 挪到用户挑参数的时候；模式 / 家族 / 参数变化由 applyMode 与 onChanged 接（门闸节流去重）
  void warmPreload(getPreloadGate(), chips);

  /* 模式 chip 也走 chipPanel 浮层（Kilo 式悬浮切换要整行都是浮层：原生 select 程序化
     开不了）。档表由 applyMode 按家族能力位派生（t2va / fl2va / ref2va 三档），开层时
     铺行；现值与档表住下面两枚，applyMode 与素材回填都读写它们。 */
  const modeListBody = el("div", { class: "ns-chip-list-wrap" }, [el("div", { class: "ns-chip-list" })]);
  let modeOpts: { value: string; label: string; title: string }[] =
    [{ value: "t2va", label: t("文生视频"), title: t("纯文本出视频：不填素材，吃家族出厂权重") }];
  let modeCur = "t2va";
  const modeChip = chipPanel({
    label: t("模式"),
    title: t("模式决定要哪些素材、铺哪些参数、吃哪个变体的 DiT 权重"),
    panelClass: "ns-chip-list-panel-auto",
    body: modeListBody,
    onPanelOpen: () => fillModeList(),
  });
  /** 浮层铺行：当前档 is-on；点击落档并 applyMode（素材位 / 参数面 / DiT 变体跟着换） */
  function fillModeList(): void {
    const list = modeListBody.querySelector(".ns-chip-list") as HTMLElement;
    list.replaceChildren(...modeOpts.map((op) => {
      const row = el("button", {
        class: `ns-chip-list-row${op.value === modeCur ? " is-on" : ""}`,
        attrs: { type: "button", title: op.title },
        text: op.label,
      }) as HTMLButtonElement;
      row.addEventListener("click", () => {
        modeChip.close();
        modeCur = op.value;
        fillModeList();
        applyMode();
      });
      return row;
    }));
    modeChip.setValue(modeOpts.find((x) => x.value === modeCur)?.label ?? "");
  }

  /* 探测一拍：弹窗内提示位与状态行同源（不可用的家点名说清，不装绿） */
  void engine.providers().then((res) => {
    providersState = res.providers.map((p) => ({ id: p.id, available: p.available, mode: p.mode }));
    paintProviderNote();
  }).catch(() => {
    /* 探测失败不拦页面；选了外部家才说破（neolab 缺省照旧能跑） */
    if (built?.model.provider() !== "neolab") {
      providerNote.textContent = t("探测失败：生成时后端按显式失败码拒");
      providerNote.hidden = false;
    }
  });

  page.chips.append(
    chips.chips.model, chips.chips.preset, modeChip.el, chips.chips.size,
    ...[chips.chips.duration, chips.chips.param].filter((c): c is HTMLElement => c !== null),
  );
  /* 「我的预设」：只管用（引导入口 / 点行钉回）；存与删都在预设引导页。
     引导页出片只到试装载（试跑出片成本高，分钟级起步）。 */
  page.chips.append(myPresetsChip({
    kind: "video",
    families: fams,
    chips,
    promptField: page.prompt,
    onNewPreset: () => {
      stashGuideSeed(built?.values() ?? {});
      location.hash = "#/preset-guide?kind=video";
    },
  }));

  /* ?use= 深链（#/video?use=<预设 id>）：现读库把这一发钉回本页 */
  const useId = String(ctx?.query?.use ?? "");
  if (useId) {
    void readGenPresets(studio).then((rows) => {
      const row = rows.find((r) => r.id === useId && r.page === "video");
      if (!row) { toast(t("这条预设不在了")); return; }
      if (!genPresetFits(row, fams)) { toast(t("这张预设钉的家族在本机出不了片：参数照出厂档")); return; }
      const fam = String(row.seed.family ?? "");
      if (fam && fam !== chips.family()) chips.model.setFamily(fam);
      applyStoredValues({ chips, seed: row.seed });
      // 预设钉回的家族 / 权重就是一发意图：预热跟着钉（门闸同参数不重发）
      void warmPreload(getPreloadGate(), chips);
      if (String(row.prompt ?? "").trim()) page.prompt.value = row.prompt;
      toast(tf("已应用预设「{0}」", row.name));
    });
  }

  if (preset && !presetSeed) {
    toast(t("这张卡钉的家族在本机出不了片：参数照出厂档"));
  } else if (preset) {
    applyGenPreset({
      chips, seed: presetSeed, prompt: preset.prompt,
      promptField: page.prompt, label: preset.title, kindLabel: t("出片"),
    });
  } else if (memorySeed) {
    /* 家族出厂档在共用件里铺完面板（fps / shift / 锚点噪声 / DiT 档全按家族重铺），
       存过的那几格要在它之后钉回去才钉得住（composer.applyStoredValues）。模式档不吃这一份：
       模式由家族的 capability 推，落在第一项就够（DiT 变体跟着模式走，见 applyMode）。 */
    applyStoredValues({ chips, seed: memorySeed });
    toast(tf("已接上次的出片参数 · {0}", seedSummary(memorySeed) || chips.family()));
  }
  // provider 可能由预设 / 记忆钉回：提示位按现值重 paint 一次（探测态到手时再 paint 一次）
  paintProviderNote();
  // 素材库灯箱那发「复用参数」：显式意图压过记忆种子 —— 坐标进槽、跳页，这里自己拉出处填
  const reuseHandoff = takeGenReuseHandoff("video");
  if (reuseHandoff) {
    void reuseParams(reuseHandoff.id, { chips, promptField: page.prompt, fams, kind: "video", applyMaterials })
      .catch((exc) => toast(errText(exc)));
  }

  /** 素材位回填器（「复用参数」的复现另一半）：请求里的磁盘路径按根表换回坐标、
   *  缩略图走直链，五格整份换上 —— 请求带了素材位就是整份复现，没带的那几格清空：
   *  不清的话用户上一发的锚点会漏进这一发，复现出来的是「这一发 + 多了点素材」，
   *  比缺素材还难查。模式档跟着回来的素材走（submit 只读看得见的格 —— 模式搬不动
   *  就说破，素材在格里也不进这一发请求）。 */
  async function applyMaterials(request: Record<string, unknown>): Promise<{ restored: number; missing: string[]; note: string }> {
    const res = await studio.mediaRoots();
    const roots = (res.roots || []).map((r) => ({ id: r.id, dir: r.path }));
    const plan = planMaterialRestore(request, roots);
    const item = (m: MaterialItem): SlotItem =>
      ({ path: m.path, name: m.name, url: assetUrl(m.mediaId, "thumb"), kind: m.kind, id: m.mediaId });
    firstSlot.set((plan.byKey.first_frame ?? []).map(item));
    lastSlot.set((plan.byKey.last_frame ?? []).map(item));
    refImages.set((plan.byKey.ref_images ?? []).map(item));
    refVideos.set((plan.byKey.ref_videos ?? []).map(item));
    refAudios.set((plan.byKey.ref_audios ?? []).map(item));
    const hasAnchors = Boolean(plan.byKey.first_frame?.length || plan.byKey.last_frame?.length);
    const hasRefs = Boolean(plan.byKey.ref_images?.length || plan.byKey.ref_videos?.length || plan.byKey.ref_audios?.length);
    const want = hasAnchors ? "fl2va" : hasRefs ? "ref2va" : "";
    let note = "";
    if (want && !modeOpts.some((op) => op.value === want)) {
      note = t("这一族没有这些素材的模式档：素材在格里但不会进这一发请求");
    } else if (want) {
      modeCur = want;
      applyMode();
    }
    const restored = firstSlot.items.length + lastSlot.items.length
      + refImages.items.length + refVideos.items.length + refAudios.items.length;
    return { restored, missing: plan.missing.map((m) => m.name), note };
  }

  /* 导演台交接（E12）：截图进**全参考**（ref2va），不是首帧 —— 导演台那一帧是 previz 的
     构图 / 主体锚点，当首帧会把 3D  clay 渲染的开场直接锁进成片。模式档跟着素材走（同 applyMaterials）。
     总线口径不变：取一次就没、五分钟过期、落输入根才有 path。放在模式就绪之后（modeCur 已初始化）。
     frames 载荷（动画参考帧导出闭环）：整批 mediaTake 进参考图槽；单 id 是旧路（E12 截图）。 */
  const directorHandoff = takeDirectorHandoff();
  if (directorHandoff) {
    try {
      const toItem = (id: string, asset: MediaAsset): SlotItem => ({
        path: asset.path || "",
        name: asset.name || id,
        url: asset.url || asset.src || "",
        kind: "image",
        id,
        w: asset.w, h: asset.h,
      });
      const frameIds = directorHandoff.frames ?? [];
      const items = frameIds.length
        ? await Promise.all(frameIds.map(async (id) => toItem(id, await studio.mediaTake(id))))
        : [toItem(directorHandoff.id ?? "", await studio.mediaTake(directorHandoff.id ?? ""))];
      refImages.set(items);
      modeCur = "ref2va";
      applyMode();   // 家族有全参考档就保留，没有 applyMode 自会回落
      page.setStatus(modeCur === "ref2va"
        ? (frameIds.length
          ? tf("导演台动画 {0} 帧参考已进全参考：{1}", frameIds.length, directorHandoff.label)
          : tf("导演台镜头已进全参考：{0}", directorHandoff.label))
        : t("这一族没有全参考模式档：参考图在格里但不会进这一发请求"));
      if (directorHandoff.note) page.prompt.value = directorHandoff.note;
    } catch (exc) {
      page.setStatus(tf("导演台镜头没取到：{0}", errText(exc)));
    }
  }

  /** 模式 = 素材落点 + 参数面 + DiT 变体一起换（内核按资产推模式，UI 先把它不吃的控件收掉）。
   *  锚点与全参考是两条独立机制：首尾帧要 fl2va / hybrid 权重，全参考要 ref2va / hybrid 权重。
   *  音轨不在这里给开关：H3 是双流家族，静音是内核显式拒的（capability_unsupported）。
   *  蒸馏 adapter 只训了文本/首尾帧条件面：全参考模式与 ref2va 变体权重都是引擎显式拒的
   *  （validate_request），选了 adapter 就不摆这两格 —— 换家族那一下也要重铺（共用胶囊在
   *  家族落定时把这一发交回来），那时工厂还没建完 —— 现值从 host 读。
   *  TAE / 潜空间放大的显隐住在共用件里（composer.syncAdapterPairing：能力位 + D7 的
   *  adapter 形态档两枚判据都在那一处），这里不铺第二份。 */
  function applyMode(host: GenParamHost = chips): void {
    const caps = manifest.families[model.family()].capabilities || {};
    const withAdapter = !!model.models().adapter;
    const opts: { value: string; label: string; title: string }[] = [];
    if (caps.t2va) opts.push({ value: "t2va", label: t("文生视频"), title: t("纯文本出视频：不填素材，吃家族出厂权重") });
    if (caps.keyframe_anchors) opts.push({ value: "fl2va", label: t("首尾帧"), title: t("首帧 / 尾帧锚点：要 fl2va 或 hybrid 变体的 DiT 权重") });
    if (caps.references && !withAdapter) opts.push({ value: "ref2va", label: t("全参考"), title: t("图 / 视频 / 音频参考：要 ref2va 或 hybrid 变体的 DiT 权重") });

    const keep = modeCur;
    modeOpts = opts;
    const mode = opts.some((o) => o.value === keep) ? keep : (opts[0]?.value ?? "");
    modeCur = mode;
    fillModeList();
    if (withAdapter && keep && keep !== mode) {
      page.setStatus(t("加速 adapter 不支持全参考模式：已切回可用模式"));
    }

    const need = mode === "fl2va" ? ["fl2va", "hybrid"] : mode === "ref2va" ? ["ref2va", "hybrid"] : null;
    const before = model.dit();
    // 加速 adapter 只配 pruned 基座：引擎 validate_request 按 header 执法 pruned
    // （文件名是 hint）、ref2va 显式拒 —— 这两类不上架；其余 pruned 档（omniref /
    // turbo 合并档一类）兼容性没验过但仍可选：选中时摆未验警告（applyMode 尾与
    // onChanged），不拿过滤器替用户藏选项。
    model.setRoleFilter("dit", need || withAdapter
      ? ((r) => {
        const v = variantOf(r.name);
        if (need && !need.includes(v)) return false;
        if (withAdapter && (v === "ref2va" || !/pruned/i.test(r.name))) return false;
        return true;
      })
      : null);
    // 全参考默认 = 引擎验过的官方 pruned（minimax_h3_ref2va_pruned_int8_convrot 19.5G）：
    // 整档 31.7G 上不了 24G 卡；社区合并档（Singularity 一类）不作默认。切模式/换家族
    // 那一拍落默认；用户手选档在模式不动时不受影响
    if (mode === "ref2va" && !withAdapter) {
      const names = model.roleNames("dit").filter((n) => variantOf(n) === "ref2va");
      const canonical = names.find((n) => /minimax_h3_ref2va_pruned_int8_convrot/i.test(n));
      if (canonical && model.dit() !== canonical) model.setRole("dit", canonical);
    }
    const after = model.dit();
    const variant = variantOf(after);
    /* 状态下优先级：adapter 在场先说「候选为甚变少」（下拉里 ref2va / 非 pruned 那几发
       没了不是故障，是引擎显式拒的组合不摆）；再是没验过的组合警告。 */
    if (withAdapter) {
      page.setStatus(t("已选加速 adapter：DiT 只摆 pruned 基座（ref2va / 非 pruned 档引擎显式拒，暂撤出下拉）"));
    } else if (after !== before) {
      page.setStatus(tf("{0} 吃 {1} 变体，DiT 已切到 {2}", mode, variant, after));
    } else if (need && variant !== "unknown" && !need.includes(variant)) {
      page.setStatus(tf("DiT 是 {0} 变体，{1} 吃 {2}：在「模型家族」里换一发", variant, mode, need.join(" / ")));
    }
    // adapter + 非 fl2va 的 pruned 档 / turbo 档 = 没验过的组合：说破，不静默放行
    if (withAdapter && after && (variantOf(after) !== "fl2va" || turboOf(after))) {
      page.setStatus(t("这一发 DiT 档与加速 adapter 的兼容性未验过；出问题换回出厂 pruned fl2va"));
    }

    const anchors = mode === "fl2va";
    const refs = mode === "ref2va";
    firstSlot.el.hidden = !anchors;
    lastSlot.el.hidden = !anchors;
    refImages.el.hidden = !(refs && caps.ref_images !== false);
    refVideos.el.hidden = !(refs && caps.ref_videos !== false);
    refAudios.el.hidden = !(refs && caps.ref_audios !== false);
    rows.keyframeNoise.hidden = !anchors;
    rows.audio.hidden = !caps.audio;
    host.controls.audio.value = caps.audio ? "true" : "false";   // dual-stream families always produce an audio track; families that don't produce audio tracks default to muted
    rows.negative.hidden = !caps.negative_cfg;
    // After collapsing rows per mode (anchor noise / audio track / negative prompt): group title show/hide follows along once
    // (donor projection already follows the model panel extension slot, capability bit gating is inside modelPanel, not in this piece)
    host.syncGroups();
    // Silent prewarm (B5): mode switch = DiT variant swap (fl2va / ref2va / hybrid weights differ),
    // family switch (onFamily re-flows) and initial display (onLoaded microtask) all pass through here — warm up one shot,
    // the gate handles throttling and dedup for same-params
    void warmPreload(getPreloadGate(), chips);
  }

  let jobId: string | null = null;
  let stop: (() => void) | null = null;
  /** 这一发提交时的提示词：活卡「续接此段」的人话标签来源（记录 id 不上屏）。 */
  let lastSubmitPrompt = "";
  /** 结果区现在的档（新在前）+ 名字 → 卡节点：滚动档收卡、删掉这段收卡都认这一张表 */
  let batches: ResultBatch[] = [];
  const nodes = new Map<string, HTMLElement>();
  /** 本次会话跑过一发了就没再恢复历史：恢复铺的卡不能压在正在跑的这一发底下 */
  let liveStarted = false;

  /* 结果板 → 画布（出片那一发照出图页同一口径）：成片落视频输入节点，抽出来的帧落图片节点。
   *  交的是媒体坐标（`output/<日期>/<文件>`），不是 artifactUrl 那条直链。
   *  交的是「结果区最上沿那一发」（最新一发）。 */
  const sendToCanvas = (items: HandoffItem[]): void => {
    if (!setCanvasHandoff(items).length) { toast(t("没有可摆放的图")); return; }
    location.hash = "/canvas";
  };
  const handoffKindOf = (name: string): "image" | "video" =>
    (/\.(mp4|mov|webm|mkv|avi)$/i.test(name) ? "video" : "image");
  const placeBtn = el("button", {
    class: "ns-chip ns-chip-btn",
    attrs: { type: "button", title: t("把这一发的成片连同它用过的素材（出处 request 里的首尾帧 / 参考图 / 参考视频）一次铺进画布（主图排最前）"), disabled: "true" },
  }, [el("span", { class: "ns-chip-label", text: t("摆到画布") })]) as HTMLButtonElement;
  /* 摆到画布 = 成片 + 它**生成时记下的素材**：产物内嵌 request 的素材位（提前记的那一份）——
   *  不是插槽现值：插槽会被下一发挪走，历史发的素材是当时的（历史卡与批量钮同一条腿）。
   *  出处没有（链全片没内嵌 request）= 只落成片，不编素材。坐标归一与「复用参数」同源
   *  （planMaterialRestore 按根表换回媒体 id）。交接只有 image / video 两枚 kind，
   *  音频素材没有对应节点，落不进去。 */
  placeBtn.addEventListener("click", () => { void placeToCanvas(batches[0]?.names ?? []); });
  const placeToCanvas = async (names: string[]): Promise<void> => {
    const out: HandoffItem[] = names.map((name, i) => ({ path: artifactMediaId(name), kind: handoffKindOf(name), hero: i === 0 }));
    const seen = new Set(out.map((it) => it.path));
    for (const it of await materialHandoff(names)) {
      if (seen.has(it.path)) continue;
      seen.add(it.path);
      out.push(it);
    }
    sendToCanvas(out);
  };
  const materialHandoff = async (names: string[]): Promise<HandoffItem[]> => {
    let request: Record<string, unknown> | null = null;
    for (const name of names) {
      try {
        const res = await studio.mediaProvenance(artifactMediaId(name));
        if (res.request && typeof res.request === "object") { request = res.request as Record<string, unknown>; break; }
      } catch { /* 这一件没内嵌出处（链全片）：问下一件 */ }
    }
    if (!request) return [];
    let roots: CanvasAssetRoot[] = [];
    try {
      const res = await studio.mediaRoots();
      roots = (res.roots || []).map((r) => ({ id: r.id, dir: r.path }));
    } catch { return []; }   // 根表拿不到：素材归不回坐标，只落成片
    const plan = planMaterialRestore(request, roots);
    if (plan.missing.length) toast(tf("{0} 件素材已不在盘上，没跟着进画布", plan.missing.length));
    const out: HandoffItem[] = [];
    for (const key of ["first_frame", "last_frame", "ref_images", "ref_videos"] as const) {
      for (const m of plan.byKey[key] ?? []) out.push({ path: m.mediaId, kind: m.kind === "video" ? "video" : "image" });
    }
    return out;
  };
  page.resultsBar.append(placeBtn);

  const syncPlace = (): void => { placeBtn.disabled = !(batches[0]?.names.length); };

  /** 一段成片卡（出片也会交回抽出来的帧图，卡种按名字认）：动作 + 档的收口在这一处。
    *  出处两枚只铺在成片卡上 —— 抽出来的帧图是引擎中间产物，没内嵌过 request。
    *  cont：续接源（现拿的记录 id，或恢复卡只有作业 id 待点按补查；label = 这一段的
    *  提示词，chip 上人话标签的来源）——只给成片卡铺「续接此段」。 */
  const clipNode = (name: string, meta: string, cont?: { id?: string; jobId?: string; label?: string }): HTMLElement => {
    const isVideo = handoffKindOf(name) === "video";
    // 链全片卡：续接作业写侧按链序拼的 <stem>.chain.mp4 是一等产物（独立结果卡，
    // 不在段卡上切换播放——用户定案：新生成一个结果更直观）；文件没内嵌 request，
    // 出处两枚不铺。
    const isChain = /\.chain\.mp4$/i.test(name);
    const node = resultCard({
      kind: isVideo ? "video" : "image",
      name: artifactName(name), url: artifactUrl(name), meta: isChain ? t("拼接全片") : meta,
      onPlace: () => void placeToCanvas([name]),
      // 复用参数：这一段内嵌的 request 钉回面板（素材位/锚点回填得动，回不了的 toast 说破）
      ...(isVideo ? {
        ...(isChain ? {} : {
          onReuse: () => void reuseParams(artifactMediaId(name), { chips, promptField: page.prompt, fams, kind: "video", applyMaterials })
            .catch((exc) => toast(errText(exc))),
          onViewRequest: () => void showRequestJson(artifactMediaId(name)),
        }),
        onShare: () => void sharePackage(artifactMediaId(name)),
        ...(cont?.id || cont?.jobId ? { onContinue: () => void fillContFrom(cont) } : {}),
      } : {}),
      // 删掉这一段：产物根里真删（后端连画布引用一起摘），卡与档里那一发随文件一起收
      onDelete: () => void deleteOutputFile(name).then((ok) => {
        if (!ok) return;
        nodes.get(name)?.remove();
        nodes.delete(name);
        batches = dropFromBatches(batches, name);
        syncPlace();
      }),
    });
    // 成片卡面真实时长（0.1s 精度）：恢复卡的历史行没有 metrics、续接段又短（纯新帧），
    // 播放器 0:00/0:01 分不出高下 —— 元数据一到就从视频元素上读一次钉在卡面上。
    if (isVideo) {
      const player = node.querySelector("video.ns-gen-player") as HTMLVideoElement | null;
      player?.addEventListener("loadedmetadata", () => {
        const dur = Number(player.duration);
        if (!Number.isFinite(dur) || dur <= 0) return;
        const metaRow = node.querySelector(".ns-gen-clip-meta");
        if (!metaRow || metaRow.querySelector(".ns-gen-clip-dur")) return;
        metaRow.insertBefore(
          el("span", { class: "ns-gen-clip-dur", text: tf("{0}s", dur.toFixed(1)) }),
          metaRow.querySelector(".ns-gen-clip-actions"),
        );
      }, { once: true });
    }
    nodes.set(name, node);
    return node;
  };

  /** 铺一发进结果区：先进档（过档交回被摘掉的最旧那一发），再补卡、收卡。
   *  产物名一律归一到素材坐标（`output/<相对名>`，幂等）：活快照的绝对路径与
   *  任务行的相对名曾各摆一张卡（同一发成片双卡、标题还是绝对路径）——归一后
   *  两条入口同键去重，标题另取 basename 保持干净。 */
  const showBatch = (namesIn: string[], meta: string, cont?: { id?: string; jobId?: string; label?: string }): void => {
    const names = namesIn.map(artifactMediaId);
    const batch: ResultBatch = { meta, names };
    if (cont?.jobId) batch.jobId = cont.jobId;
    const res = pushBatch(batches, batch);
    batches = res.batches;
    for (const name of res.dropped) {
      nodes.get(name)?.remove();
      nodes.delete(name);
    }
    for (const name of names) {
      if (nodes.has(name)) continue;
      page.addResult(clipNode(name, meta, cont));
    }
    syncPlace();
  };

  /* 打开这一页先把上次的成片铺进结果区（`/studio/tasks?page=video` 的落点行，最近 RESULT_BATCH_LIMIT 发）：
     出片是分钟级到十几分钟的事，回来看见空舞台 + 一句「选一张图，写一句话」等于没说。
     读不到就安静空着——服务不在 / 历史为空都不编话。 */
  /** 恢复 / 补卡的「续接此段」预解析：历史行只有 job_id 与产物名 —— 拿产物名去问引擎
   *  记录 store（`/engine/continuation/record`）：查得到记录 id 才铺按钮；查不到
   *  （记录没写过 / 已逐出 / 引擎没起）不摆死按钮让用户去点一次（2026-12-15 定案）。
   *  不问作业快照：引擎重启快照就没了，记录却还在盘上 —— 问 store 才问得对。 */
  /** 历史行 → job_id → 提示词（恢复卡「续接此段」chip 上人话标签的来源；
   *  记录 id 照旧问 store —— 提示词只是标签，问不到就回落「上一段」）。 */
  function promptMapOf(rows: StudioTaskRow[]): Map<string, string> {
    const map = new Map<string, string>();
    for (const r of rows) {
      const req = (r.request ?? {}) as Record<string, unknown>;
      const p = typeof req.prompt === "string" ? req.prompt.trim() : "";
      if (p) map.set(String(r.job_id ?? ""), p);
    }
    return map;
  }

  /** 恢复 / 补卡的「续接此段」预解析：逐批发问引擎记录 store
   *  （`/engine/continuation/record`）：查得到记录 id 才铺按钮；查不到
   *  （记录没写过 / 已逐出 / 引擎没起）不摆死按钮让用户去点一次（2026-12-15 定案）。
   *  不问作业快照：引擎重启快照就没了，记录却还在盘上 —— 问 store 才问得对。
   *  两条口径（2026-12-15 用户指正）：问的是**根内相对名**（`artifactName` 去根前缀——
   *  媒体坐标 `output/<名>` 直接塞进去引擎会拼成 `out_root/output/<名>` 查不到，按钮全丢）；
   *  回执按批发（下标对位），**不依赖 jobId**（历史行缺 job_id 也照问照铺）。 */
  async function resolveContIds(batches: ResultBatch[]): Promise<(string | undefined)[]> {
    return Promise.all(batches.map(async (b) => {
      const name = b.names.find((n) => /\.mp4$/i.test(n));
      if (!name) return undefined;
      try {
        const res = await engine.continuationRecord(artifactName(name));
        const id = String(res?.record_id ?? "");
        return id || undefined;
      } catch { /* 引擎没起 / 名字越界：这一批不铺续接钮 */ }
    }));
  }

  async function restoreResults(): Promise<void> {
    let rows: StudioTaskRow[] = [];
    try {
      rows = (await studio.tasks(24, "video")).rows ?? [];
    } catch {
      return;
    }
    if (liveStarted) return;
    const restored = restoreBatches(rows, "video", RESULT_BATCH_LIMIT)
      .map((b) => ({ ...b, names: b.names.map(artifactMediaId) }));
    if (!restored.length) return;
    batches = restored;
    const contIds = await resolveContIds(restored);
    const prompts = promptMapOf(rows);
    // 卡永远插在最上沿：从最旧那一发铺起，最新那一发才停在结果条底下
    for (let i = restored.length - 1; i >= 0; i -= 1) {
      const batch = restored[i];
      const contId = contIds[i];
      const label = batch.jobId ? prompts.get(batch.jobId) ?? "" : "";
      for (const name of batch.names) {
        if (nodes.has(name)) continue;
        page.addResult(clipNode(name, batch.meta,
          contId ? { id: contId, jobId: batch.jobId, label } : undefined));
      }
    }
    syncPlace();
    if (!liveStarted) {
      page.setStatus(tf("结果区载入最近 {0} 发 · {1} 段", batches.length, flattenBatches(batches).length));
    }
  }

  /* 页面开着时补新成片进结果区：别处跑完的作业（队列面板 / 别的标签 / CLI）不走本页提交轮询，
     不补这一发就得关页重开才看得见（2026-12-14 用户追问：测试结果不显示在最近列表）。
     生命周期照 monitor 同口径：页面不可见不采、neo:page-leave 立刻停表。只读 /studio/tasks，
     只加卡不动旧卡与在跑状态行。 */
  let mergeTimer: ReturnType<typeof setInterval> | null = null;
  async function mergeNewResults(): Promise<void> {
    let rows: StudioTaskRow[] = [];
    try {
      rows = (await studio.tasks(24, "video")).rows ?? [];
    } catch {
      return;
    }
    let added = 0;
    const fresh = restoreBatches(rows, "video", RESULT_BATCH_LIMIT)
      .map((b) => ({ ...b, names: b.names.map(artifactMediaId) }));
    // 只对「还有没铺过的新名字」的批查续接记录：10 秒心跳不重问已铺过的旧名
    // （此前每 tick 整批重问 /engine/continuation/record，每拍白烧 4+ 发请求，引擎日志全是轮询流水）。
    const pendingAt = fresh
      .map((_b, i) => i)
      .filter((i) => fresh[i].names.some((n) => !nodes.has(n)));
    const contPending = await resolveContIds(pendingAt.map((i) => fresh[i]));
    const contAt = new Map(pendingAt.map((i, j) => [i, contPending[j]]));
    const prompts = promptMapOf(rows);
    for (let i = fresh.length - 1; i >= 0; i -= 1) {
      const batch = fresh[i];
      const contId = contAt.get(i);
      const label = batch.jobId ? prompts.get(batch.jobId) ?? "" : "";
      for (const name of batch.names) {
        if (nodes.has(name)) continue;
        page.addResult(clipNode(name, batch.meta,
          contId ? { id: contId, jobId: batch.jobId, label } : undefined));
        added += 1;
      }
    }
    if (added) syncPlace();
  }
  function startMergeTick(): void {
    if (mergeTimer) return;
    mergeTimer = setInterval(() => {
      if (document.visibilityState !== "hidden") void mergeNewResults();
    }, 10_000);
  }
  function stopMergeTick(): void {
    if (mergeTimer) clearInterval(mergeTimer);
    mergeTimer = null;
  }
  window.addEventListener("neo:page-leave", stopMergeTick, { once: true });
  startMergeTick();

  /* 提示词一体胶囊（照生图页同一副壳）：文字入口挑一条、骰子抽一条、存为一枚图标小钮。
     「增强 / 反推」不在这一行：写细归提示词库那几页，视频反推有自己的一页（逐帧上屏那一条）。
     三条全是本地动作，不吃 LLM 闸门；两条填词都落进这一页现成的提示词框。 */
  const promptGroup = chipGroup({
    label: t("提示词"),
    title: t("从视频提示词列表里挑一条填进提示词"),
    onLabel: () => void openPresetPicker({
      kind: "video",
      anchor: promptGroup,
      onPick: (text) => { page.prompt.value = text; page.prompt.focus(); },
    }),
    parts: [
      {
        icon: "dice",
        title: t("随机填入一条视频提示词"),
        run: async () => {
          const text = await randomPromptText("video");
          if (!text.trim()) { toast(t("提示词库为空，抽不到视频提示词")); return; }
          page.prompt.value = text;
          page.prompt.focus();
        },
      },
      {
        icon: "save",
        title: t("把提示词框里这一段存进自定义池（名字取前 24 字）"),
        run: async () => {
          const text = page.prompt.value.trim();
          if (!text) { toast(t("提示词是空的：没什么可存")); return; }
          const res = await studio.promptsSave("", text, "video");
          toast(res.renamed
            ? tf("已存为「{0}」（同名追加了序号）", res.name)
            : tf("已存为「{0}」", res.name));
        },
      },
    ],
  });
  page.chips.append(promptGroup);
  const metaText = (): string => `${chips.family()} · ${modeCur} · ${width.value}×${height.value}`
    + tf(" × {0} 秒（{1} 帧）· {2} 步 · 种子 {3}", String(chips.seconds()), String(chips.frames()), steps.value,
      Number(seed.value) > 0 ? String(seed.value) : t("随机（不固定）"));

  /** 一发作业：状态行 + 进度条在输入卡里，成片进结果区最上沿；终态之后取消钮收起、生成钮放开。
   *  收口口径与出图页同一处（`lib/job-stream.runOutcome`）：壳的 `progress` 与 `final` 都会报终态，
   *  认的是带产物的那一份——出片一段 mp4 要十几分钟，闭流闭早了就是「已完成 · 0 段」+ 空舞台。 */
  function track(id: string, meta: string): void {
    jobId = id;
    liveStarted = true;
    queueTrack(id, "video");   // 顶栏「队列」的落点：面板里点「到该页」回到这一页
    page.beginRun(t("排队中…"));
    stop = openJobEvents(id, (kind, snap) => {
      const status = String(snap.status ?? "");
      const step = Number(snap.step ?? 0);
      const total = Number(snap.steps ?? 0);
      if (status === "queued") page.setStatus(t("排队中…"));
      if (status === "running") {
        page.setStatus(stageStatus(snap.stage, step, total));
        page.setProgress(total ? step / total : null);
      }
      const outcome = runOutcome(kind, status, mediaNamesOf(snap.artifacts));
      if (outcome !== "close") return;
      if (stop) stop();
      stop = null;
      page.endRun();
      if (status === "succeeded" || kind === "timeout") {
        void finishRun(id, meta, status, snap);
        return;
      }
      page.setStatus(status === "failed" ? t("失败") : t("已取消"));
      if (status === "failed") {
        page.showErr(String(snap.code ?? "unknown"), String(snap.error ?? ""));
      }
    }, (msg) => {
      page.setStatus(msg);
      page.endRun();
    }, {
      // 断线退避重连（engine.openJobEvents 兜底）：状态行显式标「重连中」，不静默装没事
      onReconnecting: (n) => page.setStatus(tf("进度流断开 · 重连中（第 {0} 次）", n)),
    });
  }

  /** 收口这一发的产物出处：事件带的优先，空了补一发 `engine.job` 全快照（老壳 / 丢事件不空手）。
   *  成功却一段都没有要明说——那是引擎侧的异常，不能空着舞台不吭声。 */
  async function finishRun(
    id: string, meta: string, status: string, snap: Record<string, unknown>,
  ): Promise<void> {
    let names = mediaNamesOf(snap.artifacts);
    if (!names.length) {
      try {
        const job = await engine.job(id) as unknown as { artifacts?: unknown };
        names = mediaNamesOf(job.artifacts);
      } catch {
        names = [];
      }
    }
    if (!names.length) {
      page.setStatus(status === "succeeded"
        ? tf("已完成 · {0} 段", 0)
        : t("进度流断了：这一发没交回产物"));
      return;
    }
    // continuation 记录 id（有才有）：结果卡铺「续接此段」钮，一键把记录 id 带进「续接自」
    // （chip 上人话标签 = 这一发提交时的提示词；记录 id 只进 continue_from，不上屏）。
    const snapMetrics = (snap.metrics ?? null) as Record<string, unknown> | null;
    const rec = snapMetrics?.continuation_record as { id?: string } | null | undefined;
    const cont = rec?.id ? { id: String(rec.id), jobId: id, label: lastSubmitPrompt } : undefined;
    // 卡面链标记：续接段号 + 走的路（record / tail）——恢复卡没 metrics，链标记由
    // job-stream 的 batchOfRow 从历史行 request 补（只有「续接 ←源」一枚）。
    const contDec = (((snapMetrics?.decode_meta ?? {}) as Record<string, unknown>).continuation) as
      { source?: string; chain?: { segment?: number } } | undefined;
    let cardMeta = meta;
    if (contDec) {
      cardMeta += " · " + tf("续接段 {0}", contDec.chain?.segment ?? 0)
        + " · " + (contDec.source === "tail" ? t("尾路") : t("记录路"));
    }
    page.setStatus(tf("已完成 · {0} 段", names.length));
    showBatch(names, cardMeta, cont);
  }

  /** 外部 provider 作业轨（P2 双家）：外部作业没有 SSE（/engine/jobs/{id}/events 是引擎口），
   *  走 /studio/providers/jobs/{id} 轮询 —— 状态行同口径（queued/running/completed/failed），
   *  产物落 <数据根>/output 后经 /engine/files 直链铺结果区。终态即停轮、收口铺图。 */
  let providerTimer: ReturnType<typeof setInterval> | null = null;
  let providerJobId = "";

  function stopProviderPoll(): void {
    if (providerTimer) clearInterval(providerTimer);
    providerTimer = null;
  }

  function pollExternalJob(id: string, meta: string): void {
    providerJobId = id;
    stopProviderPoll();
    const tick = async (): Promise<void> => {
      try {
        const job = await engine.providerJob(id);
        const status = String(job.status ?? "");
        // 排队态带阶段文案：comfyui 的实例队列余数走 ws 推、适配器接住放在 stage 里 ——
        // 有就说破前面几发，没有才回缺省那句。
        if (status === "queued") page.setStatus(job.stage ? String(job.stage) : t("排队中…"));
        if (status === "running") {
          page.setStatus(stageStatus(job.stage, job.step, job.steps));
          page.setProgress(job.steps > 0 ? job.step / job.steps : null);
        }
        if (status === "completed" || status === "failed" || status === "cancelled") {
          stopProviderPoll();
          page.endRun();
          if (status === "completed") {
            await finishExternalRun(job, meta);
          } else {
            page.setStatus(status === "failed" ? t("失败") : t("已取消"));
            if (status === "failed") page.showErr("provider_job_failed", job.error || t("外部作业失败"));
          }
          return;
        }
      } catch (exc) {
        stopProviderPoll();
        page.endRun();
        page.setStatus(t("进度流断了"));
        page.showErr(codeOf(exc), exc instanceof Error ? exc.message : String(exc));
      }
    };
    void tick();
    providerTimer = setInterval(() => void tick(), 2000);
  }

  async function finishExternalRun(
    job: { artifacts: string[] }, meta: string,
  ): Promise<void> {
    const names = mediaNamesOf(job.artifacts);
    if (!names.length) {
      page.setStatus(tf("已完成 · {0} 段", 0));
      return;
    }
    page.setStatus(tf("已完成 · {0} 段", names.length));
    showBatch(names, meta);
  }

  function slotState() {
    return {
      mode: modeCur,
      first: firstSlot.el.hidden ? "" : (firstSlot.items[0]?.path ?? ""),
      last: lastSlot.el.hidden ? "" : (lastSlot.items[0]?.path ?? ""),
      imgs: refImages.el.hidden ? [] : refImages.items.map((it) => it.path),
      vids: refVideos.el.hidden ? [] : refVideos.items.map((it) => it.path),
      auds: refAudios.el.hidden ? [] : refAudios.items.map((it) => it.path),
    };
  }

  /** 拼 neolab payload（模式必填素材校验在内；null = 已显式拒拦）。单发与链编排共用。 */
  function buildNeolabPayload(slots: ReturnType<typeof slotState>):
    { payload: Record<string, unknown>; meta: string } | null {
    const { mode, first, last, imgs, vids, auds } = slots;
    // 模式必填的素材先在前端拦住：内核按资产推模式，缺锚点会推成 t2va、纯音频参考是显式拒的
    if (mode === "fl2va" && !first && !last) {
      page.setStatus(t("首尾帧模式至少要填首帧或尾帧"));
      return null;
    }
    if (mode === "ref2va" && !imgs.length && !vids.length && !auds.length) {
      page.setStatus(t("全参考模式至少要有一发图 / 视频参考"));
      return null;
    }
    if (auds.length && !imgs.length && !vids.length) {
      page.setStatus(t("参考音频必须与图 / 视频同发（内核拒纯音频参考）"));
      return null;
    }
    // 蒸馏 adapter 只训了文本/首尾帧条件面：全参考是引擎显式拒的（validate_request），
    // 模式档已把 ref2va 收掉，这里再拦一道（竞态下模式档可能还停在 ref2va）
    if (model.models().adapter && mode === "ref2va") {
      page.setStatus(t("加速 adapter 不支持全参考模式：去掉 adapter 或换文生视频 / 首尾帧"));
      return null;
    }
    // 参数那几键由共用胶囊出（composer.genParamChips）：帧数取时长 chip 的现值，隐藏的落点不进请求
    const payload: Record<string, unknown> = {
      prompt: page.prompt.value,
      ...chips.payload(),
      first_frame: first,
      last_frame: last,
      ref_images: imgs,
      ref_videos: vids,
      ref_audios: auds,
    };
    // continuation 链源：结果卡「续接此段」带进来的记录 id；没有就不进请求（= 常规作业）
    if (contSource) payload.continue_from = contSource;
    return { payload, meta: metaText() };
  }

  /** neolab 提交收口：提交 + 订进度（单发与链编排同一条路），返回作业 id。 */
  async function launchNeolab(payload: Record<string, unknown>, meta: string): Promise<string> {
    lastSubmitPrompt = String(payload.prompt ?? "").trim();
    const job = await engine.submitVideo(payload, "video");
    track(String(job.id ?? ""), meta);
    return String(job.id ?? "");
  }

  async function submit(): Promise<void> {
    const slots = slotState();
    const { first, last, imgs, vids, auds } = slots;
    const built = buildNeolabPayload(slots);
    if (!built) return;   // 模式必填素材校验已在 buildNeolabPayload 里显式拒拦
    const provider = chips.model.provider();
    const meta = provider === "neolab"
      ? built.meta
      : tf("外部 · {0} · {1}", provider, modeCur);
    if (provider === "neolab") {
      // 这一发用的就是这一份参数：立刻落档（面板里改一格的攒档不等这一发）
      flushGenMemory("video", chips.values());
      try {
        await launchNeolab(built.payload, built.meta);
      } catch (exc) {
        // 引擎错误码原样上屏，不翻译成「生成失败」。
        page.showErr(codeOf(exc), exc instanceof Error ? exc.message : String(exc));
      }
      return;
    }
    // 外部家：显式选（后端同卡不并发闸在途时 409 显式拒）；无 SSE，走轮询轨。
    // 素材面按家给口径：comfyui 首版只吃 t2v（素材图没搬，显式拒）；tela 的首尾帧 /
    // 全参考走 CLI 素材位（素材缺不缺由适配器点名拒）；音频参考 tela 不认。
    if (provider === "comfyui" && (first || last || imgs.length || vids.length || auds.length)) {
      page.setStatus(t("外部提供方首版只吃纯文本出片：去掉素材或换 neolab"));
      return;
    }
    if (provider === "tela" && auds.length) {
      page.setStatus(t("tela 参考位不认音频参考：去掉音频参考或换 neolab"));
      return;
    }
    if (model.models().adapter) {
      page.setStatus(t("外部提供方首版不吃加速 adapter：去掉 adapter 或换 neolab"));
      return;
    }
    // 这一发的参数（含 provider 档）立刻落档：重开页面不重选提供方（2026-12-14 用户追问）
    flushGenMemory("video", chips.values());
    try {
      const job = await engine.submitProviderVideo({
        provider,
        prompt: page.prompt.value,
        mode: modeCur,
        first_frame: first,
        last_frame: last,
        ref_images: imgs,
        ref_videos: vids,
        ref_audios: auds,
        width: Number(width.value) || 864,
        height: Number(height.value) || 480,
        frames: Number(chips.frames()) || 73,
        steps: Number(steps.value) || 20,
        seed: Number(seed.value) || 0,
        cfg: 1.0,
      });
      page.beginRun(t("排队中…"));
      queueTrack(job.id, "video");
      pollExternalJob(job.id, meta);
    } catch (exc) {
      // provider 错误码原样上屏（provider_unavailable / provider_busy / provider_asset_missing …）
      page.showErr(codeOf(exc), exc instanceof Error ? exc.message : String(exc));
    }
  }

  page.run.addEventListener("click", () => void submit());
  page.cancel.addEventListener("click", () => {
    if (providerJobId) {
      const id = providerJobId;
      providerJobId = "";
      stopProviderPoll();
      engine.providerCancel(id).catch((exc) => { page.setStatus(errText(exc)); });
      page.endRun();
      return;
    }
    if (!jobId) return;
    engine.cancel(jobId).catch((exc) => { page.setStatus(errText(exc)); });
  });
  page.prompt.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      if (!page.run.disabled) void submit();
    }
  });
  /* 命令面板（B2）：本页两发 —— 提交 / 取消（重渲染同 id 替换，不叠）。
     走钮的 .click()：取消钮自己分得出外部 provider 轨与引擎轨，disabled 点不动。 */
  shortcuts.register([
    { id: "video.submit", page: "video", title: t("生成"), run: () => page.run.click() },
    { id: "video.cancel", page: "video", title: t("取消生成"), run: () => page.cancel.click() },
  ]);

  void restoreResults();
  page.prompt.focus();
}
