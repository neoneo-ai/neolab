/**
 * edit-modes.ts — 编辑页的模式表、能力门与请求组装（纯逻辑，零 DOM，Node 判据直连）。
 *
 * 模式表与触发词逐字照源端读实（`image-edit-panel.js:44-53` + `gen-utils.js:23-28` + 三张 preset
 * 技能 config.json 的 `gen_config.default_prompt`）：源端每一发编辑模式固定一张技能，技能 config 里
 * 带的就是那句触发词模板；目标端没有技能层，触发词与「遮罩 / 控制图进 refs 第 1 位」这条语义
 * 直接落进引擎请求体（docs/migration-plan.md 的 M9 一节）。
 *
 * 四条铁律：
 * 1. 闸门只读 `/studio/caps` 那一张表：能力位为假的模式**不出控件**，自述文案由本模块给
 *    （不给用户一个只会报错的按钮 —— 源端 AGENTS.md 产品不变量）。
 * 2. 引擎 request_fields 里没有 `angle` / `local_edit` / `remove_points` / `outpaint`：源端那些字段
 *    一律翻成「prompt 里的句子 + refs 里的位序」，不发引擎不认的字段（发了就是显式拒）。
 * 3. 尺寸口径与引擎 `ImageScaleToTotalPixels(resolution_steps=32)` 同算法：`pyRound` 是四舍六入五取偶，
 *    JS 的 `Math.round` 会把 .5 进位，碰上尺寸正好差半格就出差 32px 的目标，出图尺寸与内容一起偏。
 * 4. 用户自己写的句子永远不被自动句覆盖：只有「空框 / 就是上一发那句自动句」才换成本模式的触发词
 *    （源端 autoPrompt / isAutoPrompt 那一条线，:105-110）。
 *
 * M14 多模式（扩图 / 换头 / 换身 / 删除）三条新读实：
 * · 源端把 LoRA 钉在技能 config 里，目标端没有技能层 —— LoRA 由 `caps.loras[mode]` 给（后端探测
 *   磁盘），触发词逐字照那三张 config 的 `default_prompt`。源端 `face_swap` 预设吃的就是换头那颗
 *   LoRA，盘上没有独立换脸 LoRA：这里只有 换头 / 换身，不自创第三发。
 * · 扩图在源端是后端补边（`ImagePadForOutpaint`，`feathering=0`、默认 `pixel_value=127` 灰）补在
 *   「原图归一化到 1MP 那一层」，再整幅缩到目标 MP。引擎没有这一层：前端自己把灰边画进图里，
 *   补好的整图当 `refs[0]` 交上去 —— 触发词本来就是「把纯灰区域补成场景的延续」。
 * · 删除在源端靠 SAM3 点选分割，本机没有那条服务：走局部重绘同一条腿（涂抹遮罩当 `refs[1]`）。
 */
import type { Caps } from "../engine";
import { anglePrompt, DEFAULT_ANGLE, type AngleState } from "./angle-orb";
import { t, tf } from "./i18n";
import { rollSeed } from "./gen-params";

export type EditMode =
  | "normal" | "blend" | "angle" | "local" | "pose" | "remove" | "outpaint" | "head_swap" | "body_swap";

/** 触发词逐字取自源端：BLEND 是 image-edit-panel.js:51-53，POSE 是 qwen_image_21_controlnet 的
 *  default_prompt，ANGLE_TEMPLATE 是 qwen_image_21_camera_angle 的 default_prompt
 *  （三个方括号就是转角 / 俯仰 / 镜头，anglePrompt 按档位填死）。 */
export const BLEND_DEFAULT_PROMPT = "Using the first image as the base scene, naturally insert the subjects "
  + "from the additional reference images into the scene. Match their scale, lighting direction, color "
  + "temperature, and perspective to the environment. The result reads as a single photograph where all "
  + "subjects belong to the same moment.";
export const POSE_BASE_PROMPT = "Adopt the pose and composition of the ControlNet pose reference, keeping "
  + "the face, hair, clothing, lighting and background of <image1>, high quality, sharp details, 4k";
export const ANGLE_TEMPLATE = "Move the camera of <image1> to [front view], [eye-level shot], [medium shot] "
  + "relative to the main subject, keeping the face, hair, clothing, lighting, background, framing size "
  + "and image identity of <image1> unchanged, high quality, sharp details, 4k";
/** 删除与扩图的触发词：逐字照源端（`image-edit-panel.js:44-49` 与后端 `image_gen.py:59` 同一句）。
 *  删除这条腿是「涂抹遮罩当第二张参考图」，句子说的是「红色高亮区域」—— 源端那一片是 SAM3 叠的
 *  红色预览，目标端涂抹出来的就是那一片要动的区域，句子照用不改写（改了模型就不认）。 */
export const REMOVE_DEFAULT_PROMPT = "Remove the object in the red highlighted area and fill it with the "
  + "surrounding background. The filled area seamlessly continues the scene's lighting, perspective, and "
  + "surface textures. All other parts of the image remain exactly unchanged.";
export const OUTPAINT_DEFAULT_PROMPT = "Outpaint the image: replace the solid gray areas with a seamless "
  + "continuation of the scene, keeping the existing picture unchanged.";
/** 换头 / 换身的触发词：逐字照源端两张 preset config 的 `default_prompt`
 *  （`qwen_image_21_face_swap` 吃换头 LoRA、`qwen_image_21_body_swap` 吃换身 LoRA）。
 *  句里的 `<image1>` / `<image2>` 就是 refs 的位序：原图第 0 位、要换上来的那张第 1 位。 */
export const HEAD_SWAP_DEFAULT_PROMPT = "start with <image1> as the base image, keeping its lighting, "
  + "environment, and background. remove the head from <image1> completely and replace it with the head "
  + "from <image2>, strictly preserving the hair, eye color, nose structure from <image2>. copy the "
  + "direction of the eye, head rotation, micro expressions from <image1>, high quality, sharp details, 4k";
export const BODY_SWAP_DEFAULT_PROMPT = "start with <image1> as the base image, keeping its lighting, "
  + "environment, and background. remove the body from <image1> completely and replace it with the body "
  + "from <image2>, strictly preserving the clothing, body shape, pose structure from <image2>. copy the "
  + "face, head angle, micro expressions from <image1>, high quality, sharp details, 4k";

/** 常规编辑的目标像素数出厂默认（源端 DEFAULT_TARGET_MP：模型在 ~1.5MP 以内最稳）。 */
export const DEFAULT_TARGET_MP = 1.5;

export interface EditModeSpec {
  id: EditMode;
  label: string;
  icon: string;
  sub: string;
  /** 这一发要什么才发得出去：source=原图，mask=涂抹遮罩，control=控制图，extra=额外参考 */
  needs: ("source" | "mask" | "control" | "extra")[];
  /** 额外参考上限（姿势只吃一张控制图，源端 POSE_MAX_REFS=1；换头/换身只吃一张源图） */
  maxExtra: number;
  /** 这一发要的能力位：闸门据此决定出不出控件 */
  requires?: "outpaint_lora" | "head_swap_lora" | "body_swap_lora";
  /** 这一发要注入的 LoRA 预设键（= caps.loras 的键 = 后端 LORA_PRESETS 的 mode） */
  lora?: string;
}

export const EDIT_MODES: EditModeSpec[] = [
  { id: "normal", label: t("多图编辑"), icon: "image", sub: t("原图加参考图，按指令重出这一张"), needs: ["source"], maxExtra: 8 },
  { id: "blend", label: t("融合"), icon: "wand", sub: t("把额外参考里的人物物体融进原图场景"), needs: ["source", "extra"], maxExtra: 8 },
  { id: "angle", label: t("机位"), icon: "camera", sub: t("按转角 / 俯仰 / 镜头三档改写机位重出"), needs: ["source"], maxExtra: 0 },
  { id: "local", label: t("局部重绘"), icon: "pencil", sub: t("涂抹要重绘的区域，遮罩当第二张参考图"), needs: ["source", "mask"], maxExtra: 0 },
  { id: "pose", label: t("姿势"), icon: "pose", sub: t("控制图当第二张参考图，锁姿势构图重出"), needs: ["source", "control"], maxExtra: 1 },
  { id: "remove", label: t("删除"), icon: "circle-x", sub: t("涂抹要删除的区域，遮罩当第二张参考图"), needs: ["source", "mask"], maxExtra: 0 },
  { id: "outpaint", label: t("扩图"), icon: "maximize", sub: t("在原图上拖框定四边留白，补好的整图交模型补全周边"), needs: ["source"], maxExtra: 0, requires: "outpaint_lora", lora: "outpaint" },
  { id: "head_swap", label: t("换头"), icon: "user", sub: t("参考位放要换上来的那张头，锁原图光线背景重出"), needs: ["source", "extra"], maxExtra: 1, requires: "head_swap_lora", lora: "head_swap" },
  { id: "body_swap", label: t("换身"), icon: "pose", sub: t("参考位放要换上来的那张身子，锁原图光线背景重出"), needs: ["source", "extra"], maxExtra: 1, requires: "body_swap_lora", lora: "body_swap" },
];

/** 出图家族的能力位（家族不认识就给全 False —— 闸门宁可不出控件，不给引擎送一发必拒的请求）。 */
export function familyCaps(caps: Caps, family: string): Record<string, boolean> {
  return caps.image_families?.[family]?.caps ?? {};
}

/** 参考位上限：后端 caps.ref_limits.images（缺项按 9，与 caps.py 的 DEFAULT_REF_LIMITS 同口径）。 */
export function refLimitFor(caps: Caps): number {
  const n = Number(caps.ref_limits?.images ?? 9);
  return Number.isFinite(n) && n > 0 ? Math.round(n) : 9;
}

/** 一颗 LoRA 在不在盘上（M14）：后端探测过、`abs_path` 给了，才算这一发发得出去。
 *  旧版后端没有 `caps.loras` 这一键 —— 按「没有」处理：闸门宁可不出控件。 */
export function loraReady(caps: Caps, id: string): boolean {
  const row = caps.loras?.[id];
  return !!row?.available && !!row?.abs_path;
}

/** LoRA 三发钉死的那一家（M14 的口径修正）。
 *
 *  参考端每一发编辑固定那一张技能（`gen-utils.js:21-28` 的 `EDIT_MODE_SKILLS`），技能 config.json 里
 *  钉着 `model` 与 `loras`（`qwen_image_21_outpaint/config.json` 就是 Qwen Image 2.1 + 扩图那颗 LoRA），
 *  切模式时面板直接把技能选中并重放它的模型配置（`image-edit-panel.js:1107-1109`）—— 用户从来不用
 *  自己挑模型。目标端没有技能层，钉的东西落在**家族**上：LoRA 三发只吃「这颗 LoRA 真正属于的那一家」。
 *
 *  谁是那一家的权威 = 引擎的 LoRA header 键签名（`registry.lora_family`，后端 `caps.loras[].family`
 *  透出来，与模型面板筛 LoRA 用的是同一发签名）。旧写法只按能力位挑第一家 `lora && edit_multi_ref`
 *  都真的族：本机 krea2 两位都真（Krea2 的 LoRA 注入 M14-P3 已验收），于是这一发钉到 krea2，
 *  而那三发文件是 Qwen Image 2.1 的 LoRA —— 内核按签名显式拒（lora_family_*），扩图 / 换头 / 换身
 *  在编辑页全发不出去。签名认不出（引擎没起、零命中、多命中）才落回按能力位挑第一家。
 *  没有这样一家给空串（闸门照旧不出控件，自述点名 capability_unsupported）。 */
export function loraFamilyFor(caps: Caps, mode?: EditMode): string {
  const fams = Object.entries(caps.image_families ?? {});
  /** 这一族接不接受 LoRA 注入 + 吃不吃多图编辑（引擎两位都真才算一家候选） */
  const fits = (id: string): boolean => {
    const capsOf = fams.find(([fid]) => fid === id)?.[1]?.caps;
    return !!capsOf?.lora && !!capsOf?.edit_multi_ref;
  };
  const ids = (mode ? EDIT_MODES.filter((s) => s.id === mode) : EDIT_MODES)
    .map((s) => s.lora).filter((id): id is string => !!id);
  const declared = Array.from(new Set(ids
    .map((id) => (caps.loras?.[id]?.family ?? "").trim())
    .filter((f) => f && fits(f))));
  // 一颗 LoRA 只有一个家：签名给出唯一一家就是它。两家都有 = 这一发本就发不出去，不猜，落回能力位
  if (declared.length === 1) return declared[0];
  const hit = fams.find(([, entry]) => !!entry?.caps?.lora && !!entry?.caps?.edit_multi_ref);
  return hit?.[0] ?? "";
}

/** 这一发跑在哪一家：LoRA 三发钉在它那颗 LoRA 真正属于的那一家（参考端「技能钉模型」同一条线），
 *  其余跟着用户在模型面板挑的那一家走。 */
export function familyForMode(caps: Caps, mode: EditMode, current = ""): string {
  const spec = EDIT_MODES.find((s) => s.id === mode);
  if (!spec?.requires) return current;
  return loraFamilyFor(caps, spec.id) || current;
}

/** 这一发在当前能力表下出不出控件（LoRA 三发按它钉死的那一家判，不按当前选中家族）。 */
export function modeAvailable(spec: EditModeSpec, caps: Caps, family: string): boolean {
  const fam = familyCaps(caps, familyForMode(caps, spec.id, family));
  // 源端每一发编辑都靠多参考图这条腿（连「机位」也要原图进 refs）：家族不吃 refs，编辑页整页没有腿
  if (!fam.edit_multi_ref) return false;
  // LoRA 三发要两枚都真：那一发钉死的家族验收了注入能力（引擎 capability_unsupported 那一关）+ 文件在盘上
  if (spec.requires === "outpaint_lora") {
    return !!caps.features?.outpaint && !!fam.lora && loraReady(caps, "outpaint");
  }
  if (spec.requires === "head_swap_lora") return !!fam.lora && loraReady(caps, "head_swap");
  if (spec.requires === "body_swap_lora") return !!fam.lora && loraReady(caps, "body_swap");
  return true;
}

/** 出控件的那几发（顺序就是模式 chip 上的顺序）。 */
export function editModesFor(caps: Caps, family: string): EditModeSpec[] {
  return EDIT_MODES.filter((s) => modeAvailable(s, caps, family));
}

/** 这一发要注入的 LoRA（`{path, strength}`，引擎 `lora` 字段的形状）：闸门没过就不给。
 *  家族按那一发钉死的那一家判（`familyForMode`）—— 用户在面板上挑的家族不是 LoRA 家族时，
 *  扩图照样要挂扩图那颗 LoRA，因为这一发跑的就是钉死的那一家。 */
export function loraForMode(caps: Caps, mode: EditMode, family = ""): { path: string; strength: number }[] {
  const spec = EDIT_MODES.find((s) => s.id === mode);
  if (!spec?.lora) return [];
  if (!familyCaps(caps, familyForMode(caps, mode, family)).lora) return [];
  const row = caps.loras?.[spec.lora];
  if (!row?.available || !row.abs_path) return [];
  return [{ path: row.abs_path, strength: Number(row.strength) || 1 }];
}

/** 不出控件的那几发与自述：页面原样显示，写清「哪一发没了」与「为什么」。 */
export function gatedModes(caps: Caps, family: string): { id: EditMode; label: string; note: string }[] {
  const out: { id: EditMode; label: string; note: string }[] = [];
  for (const s of EDIT_MODES) {
    if (modeAvailable(s, caps, family)) continue;
    const fam = familyCaps(caps, familyForMode(caps, s.id, family));
    if (!fam.edit_multi_ref) {
      out.push({ id: s.id, label: s.label, note: tf("出图家族 {0} 未验收多图编辑：编辑页没有这条腿", family) });
      continue;
    }
    const preset = s.lora ? caps.loras?.[s.lora] : undefined;
    const missingFile = !!s.lora && !loraReady(caps, s.lora);
    const missingCap = !fam.lora;
    if (s.requires === "outpaint_lora") {
      out.push({
        id: s.id, label: s.label,
        note: missingCap
          ? t("本机内核未验收 LoRA 注入能力（capability_unsupported）：扩图不出控件")
          : missingFile
            ? tf("扩图要 LoRA 文件 {0}（放进模型根的 loras 里）：扩图不出控件", preset?.path ?? "outpaint")
            : t("扩图这条腿没开（features.outpaint）：扩图不出控件"),
      });
    } else if (s.requires) {
      out.push({
        id: s.id, label: s.label,
        note: missingCap
          ? tf("{0}要 LoRA 注入能力（capability_unsupported）：不出控件", s.label)
          : tf("{0}要 LoRA 文件 {1}（放进模型根的 loras 里）：不出控件", s.label, preset?.path ?? s.lora ?? ""),
      });
    }
  }
  return out;
}

/** 提交前的门：缺什么就说缺什么（源端 start() 那几条 renderError 同口径，:251-253）。 */
export function modeGateIssue(spec: EditModeSpec, st: { source: boolean; painted: boolean; extraCount: number }): string {
  if (spec.needs.includes("source") && !st.source) return t("先选一张原图：点原图方块，或从素材库挑一张");
  if (spec.needs.includes("mask") && !st.painted) {
    return spec.id === "remove" ? t("请先涂抹要删除的区域") : t("请先涂抹要编辑的区域");
  }
  if (spec.needs.includes("control") && st.extraCount < 1) return t("姿势锁形要一张控制图（骨架 / 深度 / 法线 / 线稿 / 剪影都行）");
  if (spec.needs.includes("extra") && st.extraCount < 1) {
    if (spec.id === "head_swap") return t("换头要第二张参考图：把要换上来的那张头放进参考位");
    if (spec.id === "body_swap") return t("换身要第二张参考图：把要换上来的那张身子放进参考位");
    return t("融合要至少一张额外参考图（要融进场景的人物 / 物体）");
  }
  return "";
}

/** 这一发的自动触发词：机位按当前三档改写，融合 / 姿势 / 删除 / 扩图 / 换头 / 换身落固定句，
 *  局部重绘与多图编辑要用户自己写（源端 MODE_DEFAULT_PROMPT 那张表，:1079-1084）。 */
export function autoPromptFor(mode: EditMode, angle: AngleState = DEFAULT_ANGLE, template = ANGLE_TEMPLATE): string {
  if (mode === "blend") return BLEND_DEFAULT_PROMPT;
  if (mode === "pose") return POSE_BASE_PROMPT;
  if (mode === "angle") return anglePrompt(angle, template);
  if (mode === "remove") return REMOVE_DEFAULT_PROMPT;
  if (mode === "outpaint") return OUTPAINT_DEFAULT_PROMPT;
  if (mode === "head_swap") return HEAD_SWAP_DEFAULT_PROMPT;
  if (mode === "body_swap") return BODY_SWAP_DEFAULT_PROMPT;
  return "";
}


/* ---------------- 目标尺寸（与引擎 ImageScaleToTotalPixels(resolution_steps=32) 同算法） ---------------- */

/** Python round()：四舍六入五取偶。后端用的就是它，而 JS Math.round 会把 .5 进位（源端 pyRound 同注释）。 */
export function pyRound(v: number): number {
  const f = Math.floor(v), d = v - f;
  return d > 0.5 ? f + 1 : d < 0.5 ? f : (f % 2 ? f + 1 : f);
}

/** Qwen Image 2.1 的目标尺寸必须 32 对齐（latent 一格 = 32px），否则模型自己补/裁一格 → 尺寸和内容一起偏。 */
export function round32(v: number): number {
  return Math.max(32, Math.round(Number(v) / 32) * 32);
}

/** 整幅等比缩放到目标像素数后 32 对齐（源端 scaleToMp）。 */
export function scaleToMp(w: number, h: number, mp: number): { w: number; h: number } {
  if (w <= 0 || h <= 0 || mp <= 0) return { w: round32(w), h: round32(h) };
  const k = Math.sqrt(mp * 1024 * 1024 / (w * h));
  return { w: pyRound(w * k / 32) * 32, h: pyRound(h * k / 32) * 32 };
}

/**
 * 常规编辑的目标尺寸：原图尺寸对齐到 32；原图太大时按目标像素数等比封顶
 * （超大原图直接按原尺寸跑会拖慢 / 爆显存；只封顶不放大，小图保持原尺寸）。
 */
export function editTargetSize(w: number, h: number, mp = DEFAULT_TARGET_MP): { w: number; h: number } {
  const cap = Number(mp) > 0 ? Number(mp) : DEFAULT_TARGET_MP;
  const capped = w * h > cap * 1024 * 1024 ? scaleToMp(w, h, cap) : { w, h };
  return { w: round32(capped.w), h: round32(capped.h) };
}

/**
 * refs 的位序（逐位照源端 :284-291）：原图恒在第 0 位；局部重绘的遮罩、删除的遮罩与姿势的控制图
 * 都落在第 1 位；多图编辑 / 融合把额外参考接在后面；换头 / 换身只吃第 1 张额外参考（源端技能
 * max_refs=2 的那一发）。机位只吃原图 —— 三档全在 prompt 里。扩图同样只吃原图：那张原图
 * 已经是补好灰边的整图（前端画出来的，见 outpaint-canvas.ts）。
 */
export function editRefs(mode: EditMode, sourcePath: string, extraPaths: string[] = [], maskPath = ""): string[] {
  const src = String(sourcePath ?? "").trim();
  const extra = (extraPaths ?? []).map((p) => String(p ?? "").trim()).filter(Boolean);
  const mask = String(maskPath ?? "").trim();
  if (!src) return [];
  if (mode === "local" || mode === "remove") return mask ? [src, mask] : [src];
  if (mode === "pose" || mode === "head_swap" || mode === "body_swap") return extra.length ? [src, extra[0]] : [src];
  if (mode === "normal" || mode === "blend") return [src, ...extra];
  return [src];
}

/* ---------------- 扩图（源端 image-edit-panel.js:33-81 常量 + :819-846 换算 + :847-893 拖框） ---------------- */

/** 目标比例预设（源端 OUTPAINT_RATIOS，逐字照搬）：free = 自由拖框，其余按 w:h 锁死拖框长宽比。 */
export const OUTPAINT_RATIOS: { value: string; label: string }[] = [
  { value: "free", label: t("自由") },
  { value: "1:1", label: "1:1" },
  { value: "4:3", label: "4:3" },
  { value: "3:4", label: "3:4" },
  { value: "16:9", label: "16:9" },
  { value: "9:16", label: "9:16" },
  { value: "21:9", label: "21:9" },
  { value: "2.35:1", label: "2.35:1" },
];

/** 扩图链第一次缩放的目标：原图先归一化到 1MP，补灰边补在这一层（源端 OUTPAINT_REF_MP，
 *  与后端 workflow 的 `ImageScaleToTotalPixels(megapixels={{OUTPAINT_REF_MP}}, resolution_steps=32)` 一致）。 */
export const OUTPAINT_REF_MP = 1.0;
/** 拖框边长上限（×原图显示尺寸）：换算随缩放指数增长，封顶防失控与显存爆炸（源端同值）。 */
export const OUTPAINT_MAX_EXTEND = 4;
/** 补边填充色：`ImagePadForOutpaint(feathering=0)` 补的是 **0.5 中灰**（引擎侧读实见
 *  `neo-engine-lab/src/neolab/engine/image_prep.py:18` —— `torch.ones*0.5` 在 uint8 上是 128）。
 *  触发词说的「solid gray areas」就是这一片：颜色换了，模型就不认那句，补出来的边也不接。 */
export const OUTPAINT_PAD_RGB = 128;

/** 拖框（画布坐标，基准像素）：原点为原图显示盒左上角，框必须包住原图（x≤0 且 x+w≥dw）。 */
export interface OutpaintBox { x: number; y: number; w: number; h: number }
/** 四边留白量：以「原图按 1MP 归一化后那一层」的像素计（源端 paddings() 的口径）。 */
export interface OutpaintPads { left: number; top: number; right: number; bottom: number }

/** 比例档 → 数值：free 给 null（不锁比例）。 */
export function ratioValueOf(ratio: string): number | null {
  if (!ratio || ratio === "free") return null;
  const [a, b] = String(ratio).split(":").map(Number);
  return a > 0 && b > 0 ? a / b : null;
}

/** 原图 contain 进舞台后的可见尺寸：`<img>` 带 object-fit:contain 时元素盒含左右留黑，
 *  量元素盒会把留黑算进画布，所以按「自然尺寸 + 舞台盒」算 contain 结果（源端 fitSize）。 */
export function fitContain(nw: number, nh: number, bw: number, bh: number): { dw: number; dh: number } {
  if (!nw || !nh || !bw || !bh) return { dw: nw, dh: nh };
  const k = Math.min(bw / nw, bh / nh);
  return { dw: nw * k, dh: nh * k };
}

/** 画布超出舞台时的显示缩放（等比缩小整幅画布，源端 viewScale）。 */
export function outpaintViewScale(box: OutpaintBox, aw: number, ah: number): number {
  if (!box || box.w <= 0 || box.h <= 0) return 1;
  return Math.min(1, (aw || box.w) / box.w, (ah || box.h) / box.h);
}

/** 四边留白量：显示像素 → 原图自然像素 → 1MP 归一化层（后端补边就补在这一层）。 */
export function outpaintPaddings(box: OutpaintBox, dw: number, dh: number, nw: number, nh: number): OutpaintPads {
  const w0 = dw > 0 ? dw : nw, h0 = dh > 0 ? dh : nh;
  const ref = scaleToMp(nw || w0, nh || h0, OUTPAINT_REF_MP);
  const s = w0 > 0 ? nw / w0 : 1;
  const kx = (ref.w / (nw || w0)) * s, ky = (nh || h0) > 0 ? (ref.h / (nh || h0)) * s : 1;
  return {
    left: Math.max(0, Math.round(-box.x * kx)),
    top: Math.max(0, Math.round(-box.y * ky)),
    right: Math.max(0, Math.round((box.x + box.w - w0) * kx)),
    bottom: Math.max(0, Math.round((box.y + box.h - h0) * ky)),
  };
}

/** 出图尺寸 = 补边画布（1MP 层 + 留白）整幅缩放到目标像素（32 对齐）——与后端同算法。 */
export function outpaintOutputSize(nw: number, nh: number, pads: OutpaintPads, mp: number): { w: number; h: number } {
  const ref = scaleToMp(nw, nh, OUTPAINT_REF_MP);
  return scaleToMp(ref.w + pads.left + pads.right, ref.h + pads.top + pads.bottom, targetMp(mp));
}

/** 拖过框才算扩图：一格没拖就是「原图 + 扩图触发词」那一发（源端 :276 同口径）。 */
export function hasPads(pads: OutpaintPads): boolean {
  return !!(pads.left || pads.top || pads.right || pads.bottom);
}

/**
 * 拖框：`move` = 平移（只挪留白分布，框仍包住原图）；八把手按 `n/s/e/w` 组合。
 * 自由档只向外扩；比例档等比缩放、锚定对边/对角，把手拖过对边时缩放下限锁在「仍盖住原图」上
 * （源端 dragResize 逐行照搬，:847-893 —— 旧写法补宽不补高会把 1:1 拉成矩形）。
 */
export function dragResizeBox(
  mode: string, dx: number, dy: number, b0: OutpaintBox, dw: number, dh: number, R: number | null,
): OutpaintBox {
  const b: OutpaintBox = { ...b0 };
  if (mode === "move") {
    b.x = Math.min(0, Math.max(dw - b0.w, b0.x + dx));
    b.y = Math.min(0, Math.max(dh - b0.h, b0.y + dy));
    return b;
  }
  if (!R) {
    if (mode.includes("e")) b.w = Math.max(dw, b0.x + b0.w + dx);
    if (mode.includes("w")) { const nx = Math.min(0, b0.x + dx); b.x = nx; b.w = b0.x + b0.w - nx; }
    if (mode.includes("s")) b.h = Math.max(dh, b0.y + b0.h + dy);
    if (mode.includes("n")) { const ny = Math.min(0, b0.y + dy); b.y = ny; b.h = b0.y + b0.h - ny; }
    b.w = Math.min(b.w, dw * OUTPAINT_MAX_EXTEND);
    b.h = Math.min(b.h, dh * OUTPAINT_MAX_EXTEND);
    // 封顶之后补一次归位（源端 :861-862 只夹尺寸不挪位置）：往北 / 西拖过封顶线时，源端会把原图
    // 留在框外 —— 导出的补边图就裁掉一截原图。「框必须包住原图」是源端自己写在注释里的硬规矩，
    // 这里把它补全：夹完尺寸再把框贴回能盖住原图的那一侧。
    b.x = Math.min(0, Math.max(dw - b.w, b.x));
    b.y = Math.min(0, Math.max(dh - b.h, b.y));
    return b;
  }
  let s: number;
  if (mode === "n" || mode === "s") s = (b0.h + (mode === "s" ? dy : -dy)) / b0.h;
  else if (mode === "e" || mode === "w") s = (b0.w + (mode === "e" ? dx : -dx)) / b0.w;
  else s = Math.max((b0.w + (mode.includes("e") ? dx : -dx)) / b0.w,
                    (b0.h + (mode.includes("s") ? dy : -dy)) / b0.h);
  s = Math.max(s, dw / b0.w, dh / b0.h);
  let w = b0.w * s, h = b0.h * s;
  if (w > dw * OUTPAINT_MAX_EXTEND || h > dh * OUTPAINT_MAX_EXTEND) {
    const cap = Math.min(dw * OUTPAINT_MAX_EXTEND / w, dh * OUTPAINT_MAX_EXTEND / h);
    const k = Math.max(cap, Math.max(dw / w, dh / h));
    w *= k; h *= k;
  }
  const left0 = b0.x, right0 = b0.x + b0.w, top0 = b0.y, bottom0 = b0.y + b0.h;
  if (mode.includes("e")) b.x = left0;
  else if (mode.includes("w")) b.x = right0 - w;
  else b.x = (left0 + right0) / 2 - w / 2;
  if (mode.includes("s")) b.y = top0;
  else if (mode.includes("n")) b.y = bottom0 - h;
  else b.y = (top0 + bottom0) / 2 - h / 2;
  b.x = Math.min(0, Math.max(dw - w, b.x));
  b.y = Math.min(0, Math.max(dh - h, b.y));
  b.w = w; b.h = h;
  return b;
}

/** 换比例档：框尺寸只由「原图显示尺寸 + 目标比例」定（包住原图的最小框），中心尽量沿用现框中心
 *  以保住用户拖出来的留白分布，越界贴回能包住原图的边界（源端 snapBoxToRatio，:969-983）。 */
export function snapBoxToRatio(box: OutpaintBox, dw: number, dh: number, R: number | null): OutpaintBox {
  if (!R) return box;
  const w = Math.max(dw, dh * R), h = w / R;
  const cx = Math.min(w / 2, Math.max(dw - w / 2, box.x + box.w / 2));
  const cy = Math.min(h / 2, Math.max(dh - h / 2, box.y + box.h / 2));
  return { x: cx - w / 2, y: cy - h / 2, w, h };
}

/** 目标像素数（MP）：补边画布整幅缩放到该像素数后出图（0/空 = 出厂默认，源端 targetMp）。 */
export function targetMp(mp: number): number {
  return Number(mp) > 0 ? Number(mp) : DEFAULT_TARGET_MP;
}

export interface EditParams {
  steps: number; cfg: number; seed: number;
  sampler: string; scheduler: string; shift: number; attn: string; negative: string;
}

export interface EditSubmitInput {
  mode: EditMode;
  prompt: string;
  family: string;
  models: Record<string, string>;
  loras: { path: string; strength: number }[];
  sourcePath: string;
  extraPaths: string[];
  maskPath: string;
  /** 原图自然尺寸：拿不到就不发宽高（引擎按家族默认档出图），不发一个凭空的尺寸 */
  natural: { w: number; h: number } | null;
  targetMp: number;
  angle: AngleState;
  caps: Caps;
  params: EditParams;
  /** 扩图的四边留白（1MP 层像素，outpaintPaddings 算出来的那份）：没拖框给 null */
  outpaint?: OutpaintPads | null;
}

/**
 * 组装一发编辑请求：门先过（缺原图 / 没涂遮罩 / 没控制图 / 没写句子都在这一处收口），
 * 再按能力位收窄 payload —— 家族没验收的那几格（negative / lora）根本不发，
 * 引擎的 capability_unsupported 只留给「用户显式要那一发」的那条路（判据 4）。
 *
 * M14 两处：LoRA 由 `caps.loras` 现取（源端钉在技能 config 里的那一发，目标端没有技能层）；
 * 扩图的宽高不吃「原图封顶」那条线，吃补边画布整幅缩到目标 MP 的那一份（与后端同算法）。
 */
export function buildEditPayload(i: EditSubmitInput): { payload: Record<string, unknown>; issue: string } {
  const spec = EDIT_MODES.find((s) => s.id === i.mode);
  if (!spec) return { payload: {}, issue: tf("模式不认识：{0}", i.mode) };
  // 这一发跑的那一家：LoRA 三发钉在验收注入的那一家（参考端「技能钉模型」同一条线），其余跟着面板挑的走
  const famName = familyForMode(i.caps, i.mode, i.family);
  const fam = familyCaps(i.caps, famName);
  // 闸门在组装这一层同样收口：页面出的模式列表已经筛过，这里再挡一次越权（扩图 / 换头这类
  // 需要额外能力的模式，凑出一份引擎必拒的请求是最难查的）
  if (!modeAvailable(spec, i.caps, i.family)) {
    const why = gatedModes(i.caps, i.family).find((g) => g.id === i.mode)?.note ?? t("这一发在当前家族不出控件");
    return { payload: {}, issue: why };
  }
  const issue = modeGateIssue(spec, {
    source: !!String(i.sourcePath ?? "").trim(),
    painted: !!String(i.maskPath ?? "").trim(),
    extraCount: (i.extraPaths ?? []).filter((p) => String(p ?? "").trim()).length,
  });
  if (issue) return { payload: {}, issue };

  const prompt = String(i.prompt ?? "").trim() || autoPromptFor(i.mode, i.angle);
  if (!prompt) return { payload: {}, issue: t("先写一句要做什么") };

  const refs = editRefs(i.mode, i.sourcePath, i.extraPaths, i.maskPath);
  if (!refs.length) return { payload: {}, issue: t("先选一张原图：点原图方块，或从素材库挑一张") };

  // LoRA：调用方显式给了就用它的（模型页挑的那几颗），没给就用这一发模式自带的那颗
  // 这一发被钉到别家时，面板上那几格权重与 LoRA 是上一家的文件名：一格都不发（发了内核按权重签名
  // 显式拒），落那一发钉死那一家自己的 preset LoRA
  const pinned = famName !== i.family;
  const panelLoras = pinned ? [] : (i.loras ?? []);
  const loras = panelLoras.length ? panelLoras : loraForMode(i.caps, i.mode, i.family);

  const payload: Record<string, unknown> = {
    prompt,
    family: famName,
    models: pinned ? {} : (i.models ?? {}),
    // 家族没验收 LoRA 注入就不发这一格：发了必吃 capability_unsupported（判据 4 要的是显式那一发）
    lora: fam.lora ? loras : [],
    negative: fam.negative_cfg ? String(i.params?.negative ?? "") : "",
    steps: Number(i.params?.steps ?? 25),
    cfg: Number(i.params?.cfg ?? 1),
    // 种子 0 = 「不固定」：与出图页同一口径掷一颗（产物名带 seed，0 直发必撞名互相覆盖）
    seed: rollSeed(i.params?.seed),
    sampler: i.params?.sampler || "euler",
    scheduler: i.params?.scheduler || "simple",
    shift: Number(i.params?.shift ?? 1),
    attn: i.params?.attn || "flex",
    refs,
  };
  if (i.mode === "outpaint" && i.outpaint && hasPads(i.outpaint) && i.natural) {
    // 扩图：出图尺寸 = 补边画布整幅缩到目标 MP（源端 outputSize，与后端 ImageScaleToTotalPixels 同算法）
    const size = outpaintOutputSize(i.natural.w, i.natural.h, i.outpaint, i.targetMp);
    payload.width = size.w;
    payload.height = size.h;
  } else if (i.natural) {
    const size = editTargetSize(i.natural.w, i.natural.h, i.targetMp);
    payload.width = size.w;
    payload.height = size.h;
  }
  return { payload, issue: "" };
}


