/** 编辑页：一张原图 + 九发编辑模式（多图编辑 / 融合 / 机位 / 局部重绘 / 姿势 / 删除 / 扩图 / 换头 / 换身）。
 *  模式表、refs 位序、目标尺寸、扩图几何与自动触发词全在 lib/edit-modes.ts（纯逻辑，判据钉在那儿）；
 *  这一页只管 DOM：预览区铺原图、局部重绘与删除在原图上涂遮罩、扩图在原图上拖框、机位球改三档、成片进舞台。
 *  能力位为假的模式不出控件，页面写明原因（扩图 / 换头 / 换身要 LoRA 文件与注入能力）。 */
import {
  artifactUrl, EngineError, engine, openJobEvents, studio, uploadReference,
  type Caps, type Manifest,
} from "../engine";
import {
  chipPanel, errText, genPage, mediaSlot, modelPanel, paramRow, pickFromLibrary,
  resultCard, type ModelPanelHandle,
} from "../composer";
import { clear, el, numberInput, select, textarea, toast } from "../ui";
import { icon, setIconLabel } from "../lib/icons";
import { angleLabel, createAngleOrb } from "../lib/angle-orb";
import { createMaskCanvas, type MaskHandle } from "../lib/mask-canvas";
import { queueTrack } from "../lib/queue-panel";
import { deleteOutputFile } from "../lib/result-actions";
import { mediaArtifacts } from "../lib/media-kind";
import { poseTargetMp, takePoseHandoff } from "../lib/pose-handoff";
import {
  autoPromptFor, buildEditPayload, DEFAULT_TARGET_MP, EDIT_MODES, editModesFor, editTargetSize, familyCaps,
  familyForMode, gatedModes, hasPads, loraFamilyFor, modeGateIssue, OUTPAINT_RATIOS, ratioValueOf, refLimitFor,
  type EditMode, type EditModeSpec, type OutpaintPads,
} from "../lib/edit-modes";
import { createOutpaintCanvas, type OutpaintHandle } from "../lib/outpaint-canvas";
import type { PageContext } from "../lib/registry";
import { familyDisplay, presetSeedFits, readPreset } from "../lib/home-preset";
import { t, tf } from "../lib/i18n";

const TERMINAL = ["succeeded", "failed", "cancelled"];

function codeOf(exc: unknown): string {
  return exc instanceof EngineError ? exc.code : "unknown";
}

interface SourceImage { path: string; name: string; url: string; w: number; h: number; }

/** 原图自然尺寸：本地文件与服务端直链同一条路（读不到就是 0，提交时不发凭空的尺寸）。 */
function naturalSize(url: string): Promise<{ w: number; h: number }> {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => resolve({ w: img.naturalWidth || 0, h: img.naturalHeight || 0 });
    img.onerror = () => resolve({ w: 0, h: 0 });
    img.src = url;
  });
}

export async function renderEdit(host: HTMLElement, ctx: PageContext): Promise<void> {
  clear(host);
  host.classList.add("ns-gen-page");
  const page = genPage({
    title: t("编辑"),
    sub: t("挑一张原图，选一发要做什么，然后生成"),
    placeholder: t("描述你想对这张图做的修改，例如：把背景换成海边日落、给角色加一顶帽子…（Ctrl+Enter 直接生成）"),
    runLabel: t("生成"),
  });
  host.appendChild(page.root);

  let manifest: Manifest;
  let caps: Caps;
  try {
    [manifest, caps] = await Promise.all([engine.manifest(), studio.caps()]);
  } catch (exc) {
    page.run.disabled = true;
    page.showErr(codeOf(exc), exc instanceof Error ? exc.message : String(exc));
    return;
  }
  const fams = Object.keys(manifest.families).filter((id) => manifest.media[id] === "image");
  if (!fams.length) {
    page.run.disabled = true;
    page.showErr("capability_unsupported", t("manifest 里没有出图家族"));
    return;
  }
  /* ---------------- 编辑页默认那一家（参考端 image-edit-panel.js:150 的口径） ----------------
   *  参考端编辑面板开局就把技能钉在 `qwen_image_21`（`QWEN_IMAGE_SKILL_ID`，`opt.selected = true`）：
   *  编辑这一页全靠「多图编辑」那条腿，LoRA 三发再全靠「验收 LoRA 注入」那一格 —— 两枚都真的那一家
   *  就是编辑页的出厂档。目标端照这条线：优先 LoRA 那一发钉死的家族，其次吃多图编辑的家族，
   *  都没有才落 fams[0]（旧写法直接落 fams[0] = 本机 krea2，编辑页开局九发里六发被闸掉）。 */
  const editFam = loraFamilyFor(caps)
    || fams.find((f) => !!familyCaps(caps, f).edit_multi_ref)
    || fams[0];

  /* ---------------- 预览区：原图 + 遮罩层 ---------------- */
  const sourceImg = el("img", { class: "ns-edit-source", attrs: { alt: t("原图") } }) as HTMLImageElement;
  const empty = el("div", { class: "ns-edit-empty" }, [
    el("div", { class: "ns-edit-empty-title", text: t("先挑一张原图") }),
    el("div", { class: "ns-edit-empty-sub", text: t("本地文件、输入目录两条路都行（素材库随 M9b 落地）") }),
  ]);
  const maskHost = el("div", { class: "ns-edit-maskhost", attrs: { hidden: "true" } });
  const stageBox = el("div", { class: "ns-edit-stagebox" }, [sourceImg, maskHost, empty]);

  const fileInput = el("input", { class: "ns-edit-file", attrs: { type: "file", accept: "image/*" } }) as HTMLInputElement;
  const pickBtn = el("button", { class: "ns-btn ns-edit-pick", attrs: { type: "button" } });
  setIconLabel(pickBtn, "plus-square", t("挑一张"));
  const libBtn = el("button", { class: "ns-btn ns-edit-lib", attrs: { type: "button", title: t("从输入目录挑现成文件（不上传）") } });
  setIconLabel(libBtn, "folder", t("从目录挑"));
  const sizeNote = el("span", { class: "ns-edit-size" });
  const maskNote = el("span", { class: "ns-edit-masknote", attrs: { hidden: "true" } });
  const previewBar = el("div", { class: "ns-edit-bar" }, [pickBtn, libBtn, fileInput, sizeNote, maskNote]);
  const preview = el("div", { class: "ns-edit-preview" }, [stageBox, previewBar]);
  page.root.insertBefore(preview, page.root.lastElementChild);
  let source: SourceImage | null = null;
  let mask: MaskHandle | null = null;
  let mode: EditMode = "normal";

  const mpInput = numberInput(DEFAULT_TARGET_MP, { min: "0.1", max: "8", step: "0.1" });
  mpInput.title = t("目标像素数（MP）：原图超过这个像素数就等比封顶，只封顶不放大");

  function syncSizeNote(): void {
    if (!source) { sizeNote.textContent = ""; return; }
    if (!source.w || !source.h) { sizeNote.textContent = t("原图尺寸读不到：出图尺寸交给内核"); return; }
    sizeNote.textContent = tf("原图 {0}×{1} · 目标 {2}", source.w, source.h, targetLabel(source.w, source.h, mpOf()));
  }

  function mpOf(): number {
    const mp = Number(mpInput.value);
    return Number.isFinite(mp) && mp > 0 ? mp : DEFAULT_TARGET_MP;
  }

  async function setSource(next: SourceImage | null): Promise<void> {
    teardownOutpaint();
    if (mask) {
      mask = null;
      maskHost.replaceChildren();
      maskHost.hidden = true;
      maskNote.hidden = true;
    }
    source = next;
    if (!next) {
      sourceImg.removeAttribute("src");
      sourceImg.hidden = true;
      empty.hidden = false;
      syncSizeNote();
      return;
    }
    sourceImg.src = next.url;
    sourceImg.hidden = false;
    empty.hidden = true;
    const nat = await naturalSize(next.url);
    if (source !== next) return;   // 中途又换了一张：这一发的读数不覆盖新的那张
    source = { ...next, w: nat.w, h: nat.h };
    syncSizeNote();
    // 原图落定才铺「在原图上动手」的那两层：遮罩要原图自然尺寸，拖框要原图显示尺寸（源端 :746-752）
    if (mode === "local" || mode === "remove") mountMask();
    if (mode === "outpaint") setupOutpaint();
  }

  async function pickLib(): Promise<void> {
    const rows = await pickFromLibrary({ kind: "image", label: t("原图") });
    if (!rows.length) return;
    const item = rows[0];
    // 直链与像素都吃后端下发的：素材库里的文件 take 进输入根后才有 path
    await setSource({
      path: item.path,
      name: item.name,
      url: item.url,
      w: item.w ?? 0,
      h: item.h ?? 0,
    });
  }

  pickBtn.addEventListener("click", () => fileInput.click());
  libBtn.addEventListener("click", () => void pickLib());
  fileInput.addEventListener("change", async () => {
    const file = fileInput.files?.[0];
    fileInput.value = "";
    if (!file) return;
    try {
      const saved = await uploadReference(file);
      await setSource({ path: saved.path, name: saved.name, url: URL.createObjectURL(file), w: 0, h: 0 });
    } catch (exc) {
      page.showErr(codeOf(exc), exc instanceof Error ? exc.message : String(exc));
    }
  });

  /* ---------------- 参考位：额外参考（多图编辑 / 融合）与控制图（姿势） ---------------- */
  const refLimit = refLimitFor(caps);
  const uploadPick = async (file: File) => {
    const saved = await uploadReference(file);
    return { path: saved.path, name: saved.name, kind: "image" as const, url: URL.createObjectURL(file) };
  };
  const refsSlot = mediaSlot({
    label: t("参考图"), multiple: true, max: Math.max(1, refLimit - 1), accept: "image/*",
    kind: "image", library: true, onPick: uploadPick,
  });
  const controlSlot = mediaSlot({
    label: t("控制图"), multiple: false, max: 1, accept: "image/*",
    kind: "image", library: true, onPick: uploadPick,
  });
  controlSlot.el.title = t("骨架 / 深度 / 法线 / 线稿 / 剪影都行：控制图进 refs 第 1 位（与源端逐位一致）");
  page.deck.append(refsSlot.el, controlSlot.el);

  /* ---------------- 模式 chip：出控件的那几发 + 不出控件的自述 ---------------- */
  const modeBody = el("div", { class: "ns-edit-modes" });
  const modeChip = chipPanel({ label: t("模式"), title: t("这一发要做什么（能力位没有的不出控件）"), body: modeBody });
  let modes: EditModeSpec[] = editModesFor(caps, editFam);

  function renderModeList(): void {
    clear(modeBody);
    modeBody.appendChild(el("div", { class: "ns-panel-title", text: t("这一发要做什么") }));
    for (const spec of modes) {
      modeBody.appendChild(el("button", {
        class: `ns-edit-mode${spec.id === mode ? " is-on" : ""}`,
        attrs: { type: "button", title: spec.sub },
        on: { click: () => { setMode(spec.id); modeChip.close(); } },
      }, [
        el("i", { class: "ns-edit-mode-icon" }, [icon(spec.id === mode ? "check" : spec.icon)]),
        el("span", { class: "ns-edit-mode-label", text: spec.label }),
        el("span", { class: "ns-edit-mode-sub", text: spec.sub }),
      ]));
    }
    const gated = gatedModes(caps, model.family());
    if (gated.length) {
      modeBody.appendChild(el("div", { class: "ns-panel-title", text: t("本机不出控件的那几发") }));
      for (const g of gated) {
        modeBody.appendChild(el("div", { class: "ns-edit-gated" }, [
          el("span", { class: "ns-edit-gated-label", text: g.label }),
          el("span", { class: "ns-edit-gated-note", text: g.note }),
        ]));
      }
    }
    modeChip.el.querySelector(".ns-chip-value")?.remove();
    const badge = el("span", { class: "ns-chip-value", text: modes.find((m) => m.id === mode)?.label ?? t("模式") });
    modeChip.el.querySelector(".ns-chip-btn")?.insertBefore(badge, modeChip.el.querySelector(".ns-chip-caret"));
  }

  /* ---------------- 机位行块：三档改写 prompt（引擎没有 angle 字段，档位只进句子） ----------------
   *  形态照参考端 image-edit-panel.js:679-696：模式行块（outpaintRow / localRow / removeRow / poseRow /
   *  angleBox）一排排在状态行与输入卡之上，只在对应那一档出现——参考端从来没有「机位 chip」。
   *  行块本体 = 线框球 + 四方位键 + 转角 / 俯仰 / 镜头三条档位滑杆（lib/angle-orb.ts 造好，类名不改名）。 */
  const angle = createAngleOrb({
    cfg: { rotation: 0, tilt: 0, zoom: 5 },
    onChange: (a) => { if (mode === "angle" && isAuto()) fillAuto(autoPromptFor("angle", a)); },
  });
  const angleBox = el("div", { class: "neo-gallery-edit-angle", attrs: { hidden: "true" } }, [angle.el]);
  page.head.parentElement?.insertBefore(angleBox, page.head);

  /* ---------------- M14 行块：扩图控件 / LoRA 那一发的说明 / 删除的涂抹提示 ----------------
   *  形态照参考端 `.neo-gallery-edit-outpaint-row`（gallery.css:3084-3099：一行 flex + 8px 间距 +
   *  比例下拉 90px + 青色尺寸读数），挂载位与机位行块同一处（输入卡之上），只在对应那一档出现。
   *  参考端这三行都在输入卡里（outpaintRow / localRow / removeRow / poseRow 一排排），目标端与机位
   *  同一套挂载口径：行块在卡上，控件在原图上。 */
  const ratioSel = select(OUTPAINT_RATIOS.map((r) => ({ value: r.value, label: r.label })), "free");
  ratioSel.className = "ns-edit-ratio";
  ratioSel.title = t("拖框的长宽比锁在这一档（自由 = 只向外扩，不锁比例）");
  const opMp = numberInput(DEFAULT_TARGET_MP, { min: "0.5", max: "8", step: "0.5" });
  opMp.className = "ns-edit-mp";
  opMp.title = t("补边画布整幅缩到多少像素数后出图（出厂 1.5，与「参数 → 目标 MP」各管各的）");
  const opSize = el("span", { class: "neo-gallery-edit-size-label" });
  const outpaintRow = el("div", { class: "neo-gallery-edit-outpaint-row", attrs: { hidden: "true" } }, [
    el("span", { class: "ns-edit-row-label", text: t("目标比例") }),
    ratioSel,
    el("span", { class: "ns-edit-row-label", text: t("目标像素") }),
    opMp,
    el("span", { class: "ns-edit-row-label", text: "MP" }),
    opSize,
  ]);
  const loraName = el("span", { class: "neo-gallery-edit-size-label" });
  const loraRow = el("div", { class: "neo-gallery-edit-outpaint-row", attrs: { hidden: "true" } }, [
    el("span", { class: "ns-edit-row-label", text: t("这一发挂的 LoRA") }),
    loraName,
    el("span", { class: "ns-edit-row-label", text: t("强度吃 preset 出厂值") }),
  ]);
  const maskClearBtn = el("button", {
    class: "ns-btn ns-edit-maskclear",
    text: t("清空涂抹"),
    attrs: { type: "button", title: t("擦掉全部涂抹，重新涂") },
  });
  const removeRow = el("div", { class: "neo-gallery-edit-outpaint-row", attrs: { hidden: "true" } }, [
    el("span", { class: "ns-edit-row-label", text: t("涂抹要删除的区域：遮罩当第二张参考图") }),
    maskClearBtn,
  ]);
  for (const rowEl of [outpaintRow, loraRow, removeRow]) page.head.parentElement?.insertBefore(rowEl, page.head);

  /* ---------------- 参数 chip ---------------- */
  const steps = numberInput(25, { min: "1", max: "150" });
  /* 出厂步数跟着家族声明走（sampling.default_steps：Krea2 Turbo 8 步 / Q21 25 步）；
     编辑页的家族会被 LoRA 三发钉走，钉到哪一家步数就落哪一家的出厂档。手改过就不顶。 */
  let stepsTouched = false;
  steps.addEventListener("input", () => { stepsTouched = true; });
  const cfg = numberInput(1, { min: "1", max: "1" });
  const seed = numberInput(0);
  const sampler = select([{ value: "euler", label: "euler" }]);
  const scheduler = select([{ value: "simple", label: "simple" }]);
  const shift = numberInput(1, { step: "0.1" });
  const attn = select([
    { value: "flex", label: t("flex（全分辨率防注意力矩阵爆显存）") },
    { value: "segmented", label: "segmented" },
  ]);
  const negative = textarea("", 2);
  const negativeRow = paramRow(t("负向提示"), negative);
  const paramBody = el("div", { class: "ns-param-body" }, [
    el("div", { class: "ns-param-pair" }, [paramRow(t("目标 MP"), mpInput), paramRow(t("步数"), steps)]),
    el("div", { class: "ns-param-pair" }, [paramRow("CFG", cfg), paramRow(t("种子"), seed)]),
    paramRow(t("采样核"), sampler),
    paramRow(t("调度器"), scheduler),
    el("div", { class: "ns-param-pair" }, [paramRow("shift", shift), paramRow(t("注意力"), attn)]),
    negativeRow,
    el("div", { class: "ns-param-foot", text: t("目标尺寸按原图算：32 对齐、超过目标 MP 等比封顶") }),
  ]);
  /* 壳上只铺步数（这一排的关键值一格）：面板里输入一动、换家族重铺出厂步数，壳都跟着回填 */
  const paramChipText = (): string => tf("{0} 步", steps.value);
  const paramChip = chipPanel({
    label: t("参数"),
    title: t("目标 MP / 步数 / CFG / 种子 / 采样核 / 调度器 / shift / 注意力 / 负向提示"),
    value: paramChipText(),
    body: paramBody,
    onPanelOpen: () => paramChip.setValue(paramChipText()),
  });
  const onEditParam = (): void => { paramChip.setValue(paramChipText()); };
  for (const ctl of Array.from(paramBody.querySelectorAll("input, select, textarea"))) {
    ctl.addEventListener("input", onEditParam);
  }

  const model: ModelPanelHandle = modelPanel({
    label: t("模型家族"),
    families: fams,
    manifest,
    value: editFam,
    title: t("生成家族 + 各角色权重 + LoRA（只发你改过的那几格）"),
    onFamily: () => applyFamily(),
  });

  page.chips.append(model.el, modeChip.el, paramChip.el);

  /* ---------------- LoRA 三发钉死的家族（参考端「模式钉技能、技能钉模型」那条线） ----------------
   *  参考端切模式就把技能选中（image-edit-panel.js:1107 `skillSel.value = EDIT_MODE_SKILLS[mode]`），
   *  技能 config.json 里钉着 model 与 loras，切完重放那一发的模型配置（:1109）。目标端没有技能层，
   *  钉的东西落在家族上：进扩图 / 换头 / 换身就把模型面板切到验收 LoRA 注入的那一家（本机 qwen21），
   *  离开那一档切回用户进档前挑的那一家 —— 用户不用自己去模型面板里挑家族。 */
  let familyBeforePin = "";
  let pinGuard = false;

  function pinFamilyForMode(next: EditMode): void {
    if (pinGuard) return;   // setFamily → onFamily → applyFamily → setMode 会绕回这里，挡掉这一层递归
    const want = familyForMode(caps, next, model.family());
    if (next === "outpaint" || next === "head_swap" || next === "body_swap") {
      if (!want || want === model.family()) return;
      if (!familyBeforePin) familyBeforePin = model.family();
      pinGuard = true;
      model.setFamily(want);
      pinGuard = false;
      toast(tf("{0}固定走 {1}：这一发的 LoRA 钉在这一家",
        modes.find((m) => m.id === next)?.label ?? next, manifest.families[want]?.display ?? want));
      return;
    }
    if (familyBeforePin && familyBeforePin !== model.family()) {
      const back = familyBeforePin;
      familyBeforePin = "";
      pinGuard = true;
      model.setFamily(back);
      pinGuard = false;
    }
  }

  function mountMask(): void {
    if (!source || !source.w || !source.h) {
      maskHost.hidden = true;
      maskNote.hidden = true;
      toast(t("原图尺寸读不到，涂不了遮罩"));
      return;
    }
    if (mask) return;
    mask = createMaskCanvas({
      width: source.w,
      height: source.h,
      onPaint: () => {
        const pct = Math.round((mask?.coverage() ?? 0) * 100);
        maskNote.textContent = pct ? tf("遮罩 {0}%", pct) : t("遮罩空的：涂抹要重绘的区域");
      },
    });
    maskHost.replaceChildren(mask.el);
    maskHost.hidden = false;
    maskNote.hidden = false;
    maskNote.textContent = t("在原图上涂抹要重绘的区域");
  }

  /* ---------------- 扩图拖框层（M14）：补边由前端画出来，补好的整图当 refs[0] ----------------
   *  引擎不感知扩图模式（engine/src/neolab/core/image_prep.py:8-12：补白后的底图当第 1 张
   *  参考图、目标画布走空潜变量、再挂扩图 LoRA）。源端把留白量交后端补，目标端自己画：拖框 →
   *  算四边留白 → 把原图连中灰边画成一张整图 → 上传 → 进 refs[0]，宽高给补边画布整幅缩到目标 MP。 */
  let outpaint: OutpaintHandle | null = null;

  const opMpOf = (): number => {
    const v = Number(opMp.value);
    return Number.isFinite(v) && v > 0 ? v : DEFAULT_TARGET_MP;
  };

  function syncOutpaintSize(): void {
    opSize.textContent = outpaint ? tf("目标 {0}", outpaint.sizeLabel(opMpOf())) : "";
  }

  const teardownOutpaint = (): void => {
    if (!outpaint) return;
    outpaint.destroy();
    outpaint = null;
    opSize.textContent = "";
  };

  function setupOutpaint(): void {
    teardownOutpaint();
    if (mode !== "outpaint" || !source || !sourceImg.src) return;
    outpaint = createOutpaintCanvas({
      img: sourceImg,
      stage: stageBox,
      ratio: () => ratioValueOf(ratioSel.value),
      onChange: syncOutpaintSize,
    });
    outpaint.setRatio(ratioValueOf(ratioSel.value));
    syncOutpaintSize();
  }

  /* ---------------- 自动触发词：只有「空框 / 就是上一发那句」才换（源端 :105-110） ---------------- */
  let autoPrompt = "";
  const fillAuto = (text: string): void => {
    autoPrompt = String(text ?? "").trim();
    page.prompt.value = autoPrompt;
  };
  const isAuto = (): boolean => {
    const cur = page.prompt.value.trim();
    return !cur || cur === autoPrompt;
  };

  /* ---------------- 模式切换：行块显隐、遮罩层去留、拖框层去留、触发词换档 ---------------- */
  function setMode(next: EditMode): void {
    const prev = mode;
    pinFamilyForMode(next);
    mode = next;
    if (prev === "outpaint" && next !== "outpaint") teardownOutpaint();
    if (isAuto()) fillAuto(autoPromptFor(mode, angle.get()));
    const needsMask = mode === "local" || mode === "remove";
    if (needsMask) {
      mountMask();
      if (mask) maskNote.textContent = mode === "remove"
        ? t("在原图上涂抹要删除的区域")
        : t("在原图上涂抹要重绘的区域");
    } else {
      mask = null;
      maskHost.replaceChildren();
      maskHost.hidden = true;
      maskNote.hidden = true;
    }
    // 参考位：多图编辑 / 融合吃多张，换头 / 换身吃第 1 张（refs 位序见 lib/edit-modes.ts 的 editRefs）
    refsSlot.el.hidden = !(mode === "normal" || mode === "blend" || mode === "head_swap" || mode === "body_swap");
    refsSlot.el.title = mode === "head_swap" || mode === "body_swap"
      ? t("要换上来的那张头 / 身子放这里：进 refs 第 1 位（与源端 <image2> 同位）")
      : "";
    controlSlot.el.hidden = mode !== "pose";
    angleBox.hidden = mode !== "angle";
    outpaintRow.hidden = mode !== "outpaint";
    removeRow.hidden = mode !== "remove";
    const loraMode = mode === "head_swap" || mode === "body_swap";
    loraRow.hidden = !loraMode;
    if (loraMode) {
      const row = caps.loras?.[mode];
      loraName.textContent = row ? tf("{0} · 强度 {1}", row.path, row.strength) : t("未探到 LoRA 文件");
    }
    // 参考端 :1037-1040 在机位档把提示词框一并收起：句子由球当前档位现写，收起后行块不挡版面
    const promptRow = page.prompt.parentElement;
    if (promptRow) promptRow.hidden = mode === "angle";
    if (mode === "outpaint") setupOutpaint();
    renderModeList();
  }

  /** 换家族 = 重铺这一发能吃的那一套：CFG 区间、采样核/调度器档、shift、负向提示、出控件的模式表。 */
  function applyFamily(): void {
    const fam = model.family();
    const fc = familyCaps(caps, fam);
    const s = (manifest.families[fam]?.sampling ?? {}) as Record<string, unknown>;
    const cfgMin = Number(s.cfg_min ?? 1);
    const cfgMax = Number(s.cfg_max ?? 1);
    cfg.min = String(cfgMin);
    cfg.max = String(cfgMax);
    const cur = Number(cfg.value);
    cfg.value = String(Math.min(Math.max(Number.isFinite(cur) ? cur : cfgMax, cfgMin), cfgMax));
    cfg.disabled = cfgMax <= cfgMin;
    sampler.replaceChildren(...((s.kernels as string[] | undefined) ?? ["euler"])
      .map((k) => el("option", { text: k, attrs: { value: k } })));
    scheduler.replaceChildren(...((s.schedulers as string[] | undefined) ?? ["simple"])
      .map((k) => el("option", { text: k, attrs: { value: k } })));
    shift.value = String(s.shift ?? 1);

    /* 出厂步数 = 这一家的声明（Krea2 Turbo 8 步、Q21 25 步）：这一页的家族会被 LoRA 三发钉走，
       钉到谁就落谁的出厂档。用户手改过就不顶。 */
    const defSteps = Number(s.default_steps ?? 0);
    if (defSteps >= 1) {
      steps.title = tf("默认 {0} 步", defSteps);
      if (!stepsTouched) steps.value = String(defSteps);
    }
    // 程序侧写值不吃事件：壳上的步数自己回填（换家族落出厂档那一下）
    paramChip.setValue(paramChipText());
    negativeRow.hidden = !fc.negative_cfg;

    modes = editModesFor(caps, fam);
    if (!modes.some((m) => m.id === mode)) {
      const first = modes[0];
      if (first) {
        toast(tf("家族 {0} 没有当前那一发：落到 {1}", fam, first.label));
        mode = first.id;
      }
    }
    if (!modes.length) {
      page.run.disabled = true;
      page.showErr("capability_unsupported", tf("出图家族 {0} 未验收多图编辑：编辑页全部模式不出控件", fam));
    } else {
      page.run.disabled = false;
    }
    setMode(mode);
  }

  /* ---------------- 一发作业：状态行在输入卡里，成片进舞台最前 ---------------- */
  let jobId: string | null = null;
  let stop: (() => void) | null = null;
  const shown = new Set<string>();

  function metaText(): string {
    const label = modes.find((m) => m.id === mode)?.label ?? mode;
    const bits = [model.family(), label];
    if (source) bits.push(source.name);
    if (mode === "angle") bits.push(angleLabel(angle.get()));
    if (mode === "outpaint" && outpaint) bits.push(outpaint.sizeLabel(opMpOf()));
    return bits.join(" · ");
  }

  function track(id: string, meta: string): void {
    jobId = id;
    queueTrack(id, "edit");   // 顶栏「队列」的落点：面板里点「到该页」回到这一页
    page.beginRun(t("排队中…"));
    stop = openJobEvents(id, (_kind, snap) => {
      const status = String(snap.status ?? "");
      const step = Number(snap.step ?? 0);
      const total = Number(snap.steps ?? 0);
      if (status === "queued") page.setStatus(t("排队中…"));
      if (status === "running") {
        page.setStatus(`${String(snap.stage ?? t("采样"))} · ${step}/${total}`);
        page.setProgress(total ? step / total : null);
      }
      if (!TERMINAL.includes(status)) return;
      if (stop) stop();
      stop = null;
      page.endRun();
      if (status === "succeeded") {
        // 只认媒体产物：改图链交回的也是 `[png, sidecar.json]` 一对（api.py:103）
        const names = mediaArtifacts(snap.artifacts);
        page.setStatus(tf("已完成 · {0} 张", names.length));
        for (const name of names) {
          if (shown.has(name)) continue;
          shown.add(name);
          const node = resultCard({
            kind: "image", name, url: artifactUrl(name), meta,
            // 删掉这张：产物根里真删（后端连画布引用一起摘），卡随文件一起收
            onDelete: () => void deleteOutputFile(name).then((ok) => {
              if (!ok) return;
              node.remove();
              shown.delete(name);
            }),
          });
          page.addResult(node);
        }
        return;
      }
      page.setStatus(status === "failed" ? t("失败") : t("已取消"));
      if (status === "failed") page.showErr(String(snap.code ?? "unknown"), String(snap.error ?? ""));
    }, (msg) => {
      page.setStatus(msg);
      page.endRun();
    }, {
      // 断线退避重连（engine.openJobEvents 兜底）：状态行显式标「重连中」，不静默装没事
      onReconnecting: (n) => page.setStatus(tf("进度流断开 · 重连中（第 {0} 次）", n)),
    });
  }

  async function submit(): Promise<void> {
    const spec = modes.find((m) => m.id === mode);
    if (!spec) {
      page.showErr("capability_unsupported", t("这一发在当前家族不出控件"));
      return;
    }
    const extraPaths = mode === "pose" ? controlSlot.items.map((i) => i.path) : refsSlot.items.map((i) => i.path);
    const needsMask = mode === "local" || mode === "remove";
    const painted = needsMask && !!mask && !mask.isEmpty();
    const gate = modeGateIssue(spec, { source: !!source, painted, extraCount: extraPaths.length });
    if (gate) { page.setStatus(gate); return; }   // 门先过：不发一发必拒的请求

    let maskPath = "";
    if (needsMask && mask) {
      page.beginRun(t("上传遮罩…"));
      try {
        const blob = await mask.exportBlob();
        if (!blob) { page.endRun(); page.setStatus(t("遮罩是空的：先涂抹要重绘的区域")); return; }
        const saved = await uploadReference(new File([blob], `mask_${Date.now()}.png`, { type: "image/png" }));
        maskPath = saved.path;
      } catch (exc) {
        page.endRun();
        page.showErr(codeOf(exc), exc instanceof Error ? exc.message : String(exc));
        return;
      }
    }

    /* 扩图：补边整图先落盘，当 refs[0]（引擎不感知扩图，见 lib/outpaint-canvas.ts 顶注）。
       一格没拖就是「原图 + 扩图触发词」那一发（源端 :276 同口径），不发一发凭空的补边图。 */
    let sourcePath = source?.path ?? "";
    let pads: OutpaintPads | null = null;
    if (mode === "outpaint" && outpaint) {
      pads = outpaint.paddings();
      if (hasPads(pads)) {
        page.beginRun(t("补边整图上传…"));
        try {
          const blob = await outpaint.exportBlob(opMpOf());
          if (!blob) { page.endRun(); page.setStatus(t("补边图导出失败：原图还没解码完成")); return; }
          const saved = await uploadReference(new File([blob], `outpaint_${Date.now()}.png`, { type: "image/png" }));
          sourcePath = saved.path;
        } catch (exc) {
          page.endRun();
          page.showErr(codeOf(exc), exc instanceof Error ? exc.message : String(exc));
          return;
        }
      } else {
        pads = null;
      }
    }

    const { payload, issue } = buildEditPayload({
      mode,
      prompt: page.prompt.value,
      family: model.family(),
      models: model.models(),
      loras: model.loras(),
      sourcePath,
      extraPaths,
      maskPath,
      natural: source && source.w && source.h ? { w: source.w, h: source.h } : null,
      targetMp: mode === "outpaint" ? opMpOf() : mpOf(),
      angle: angle.get(),
      caps,
      outpaint: pads,
      params: {
        steps: Number(steps.value), cfg: Number(cfg.value), seed: Number(seed.value),
        sampler: sampler.value, scheduler: scheduler.value,
        shift: Number(shift.value), attn: attn.value,
        negative: negativeRow.hidden ? "" : negative.value,
      },
    });
    if (issue) { page.endRun(); page.setStatus(issue); return; }
    const meta = metaText();
    try {
      const job = await engine.submitImage(payload, "edit");
      track(job.id, meta);
    } catch (exc) {
      // 引擎错误码原样上屏，不翻译成「生成失败」
      page.showErr(codeOf(exc), exc instanceof Error ? exc.message : String(exc));
    }
  }

  page.run.addEventListener("click", () => void submit());
  page.cancel.addEventListener("click", () => {
    if (!jobId) return;
    engine.cancel(jobId).catch((exc) => { page.setStatus(errText(exc)); });
  });
  page.prompt.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      if (!page.run.disabled) void submit();
    }
  });
  mpInput.addEventListener("change", syncSizeNote);
  // 扩图行块：换比例档重铺框（保住拖出来的留白分布），换目标像素只改读数
  ratioSel.addEventListener("change", () => { if (outpaint) outpaint.setRatio(ratioValueOf(ratioSel.value)); });
  opMp.addEventListener("change", syncOutpaintSize);
  maskClearBtn.addEventListener("click", () => {
    if (!mask) { toast(t("还没有遮罩可清空：先在原图上涂抹")); return; }
    mask.clear();
    maskNote.textContent = mode === "remove" ? t("在原图上涂抹要删除的区域") : t("在原图上涂抹要重绘的区域");
  });

  applyFamily();

  /* ---------------- 首页那叠编辑模式卡的落点（#/edit?mode=<id>，注册表里 edit 的 deep="mode"） -------
   *  认得出这一发才切：模式表里没有的名字（旧版式里存的、手打的地址）不动默认档；
   *  被能力闸掉的那一发（LoRA 三发在盘上没有那颗 LoRA 的机器上）不硬切——模式面板里已经写着
   *  「本机不出控件的那几发」缺什么，这里只说一句，不把人丢给一张空面板。 */
  const deepMode = String(ctx.query.mode ?? "");
  if (deepMode && deepMode !== mode) {
    const spec = EDIT_MODES.find((m) => m.id === deepMode);
    if (!spec) {
      page.setStatus(tf("编辑模式表里没有「{0}」这一发：先落回默认那一发", deepMode));
    } else if (!modes.some((m) => m.id === spec.id)) {
      page.setStatus(tf("{0}在当前出图家族不出控件：模式面板里写着它缺什么", spec.label));
    } else {
      setMode(spec.id);
    }
  }

  /* ---------------- 首页编辑卡上钉的那一枚 DiT（#/edit?mode=<id>&preset=<卡 id>） ----------------
   *  参数本体在版式里（data/configs/home_layout.json 的 custom[].preset），这里现读（lib/home-preset.ts）：
   *  深链只带卡 id，不把一发参数抄进地址栏（与预设卡同一条路）。
   *  只认家族这一格——编辑页的模型面板吃得下它，别的那些格这一页没有对应的控件。
   *  钉的这一家要在本机吃得下的那一叠里才切；LoRA 三发钉走别家时不硬顶（那一发的 LoRA 只认它自己那一家，
   *  顶过去就是内核显式拒的 lora_family_*）。卡被删了、后端那道门丢下了 → 读不到，家族照页上现挑的。 */
  const deepPreset = String(ctx.query.preset ?? "");
  if (deepPreset) {
    void readPreset(studio, deepPreset, "image").then((hit) => {
      if (!hit) {
        page.setStatus(t("这张卡钉的那一发没读到（卡被删了，或后端没收下这一发）：家族照页上现挑的"));
        return;
      }
      const want = String(hit.seed?.family || "");
      if (!want) return;
      if (!presetSeedFits(hit.seed, fams)) {
        page.setStatus(tf("{0}不在本机吃得下的家族里：家族照页上现挑的", familyDisplay(want)));
        return;
      }
      const pinned = familyForMode(caps, mode, want);
      if (pinned && pinned !== want) {
        page.setStatus(tf("这一发固定走 {0}：卡上钉的 {1} 让给它",
          familyDisplay(pinned), familyDisplay(want)));
        return;
      }
      if (want === model.family()) return;
      pinGuard = true;
      model.setFamily(want);
      pinGuard = false;
      toast(tf("这张卡钉着 {0}", familyDisplay(want)));
    });
  }

  /* ---------------- 姿势页的交接（M13）：控制图进方块、模式落姿势、触发词换档 ----------------

   *  交接只交素材库坐标（gallery/Pose/<文件>），take 进输入根才有 path —— 与「从目录挑」同一条路。
   *  出图尺寸照导出的边长：方形控制图配长方形出图最稳。触发词按导出口档换（骨架档由这里自己认）。 */
  const poseHandoff = takePoseHandoff();
  if (poseHandoff) {
    if (!modes.some((m) => m.id === "pose")) {
      page.setStatus(t("当前出图家族不出姿势模式：姿势页带来的控制图没进方块"));
    } else {
      setMode("pose");
      const mp = poseTargetMp(poseHandoff.width, poseHandoff.height);
      if (mp > 0) {
        mpInput.value = String(mp);
        syncSizeNote();
      }
      fillAuto(poseHandoff.prompt.trim() || autoPromptFor("pose", angle.get()));
      try {
        const asset = await studio.mediaTake(poseHandoff.id);
        controlSlot.items.push({
          path: asset.path || "",
          name: asset.name || poseHandoff.id,
          url: asset.url || asset.src || "",
          kind: "image",
          id: poseHandoff.id,
          w: asset.w, h: asset.h,
        });
        page.setStatus(t("控制图已进方块：补一张原图就能锁形出图"));
      } catch (exc) {
        page.showErr(codeOf(exc), exc instanceof Error ? exc.message : String(exc));
      }
    }
  }

  page.prompt.focus();
}

/** 目标尺寸读数：与请求体里那一对宽高同一个算法（读数与请求不打架）。 */
function targetLabel(w: number, h: number, mp: number): string {
  const s = editTargetSize(w, h, mp);
  return `${s.w}×${s.h}`;
}



