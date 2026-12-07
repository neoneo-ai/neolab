/**
 * M9a 编辑页判据：模式闸门 / refs 位序 / 机位改写 / 目标尺寸算法 / 遮罩纯函数 / 注册表落地。
 * 判据口径与 docs/migration-plan.md 的 M9 一节对齐：
 *   1) 五发出控件、两发不出控件（删除要 SAM3、扩图要 LoRA），闸门只读 /studio/caps 那一张表；
 *   2) refs 位序逐位钉死（遮罩与控制图都进第 1 位）—— 这一位在界面上看不见，错了就是「局部重绘
 *      没反应」「姿势锁不住」，最难查；
 *   3) 机位三档改写出来的句子落进请求体（anglePrompt），且请求体里没有引擎不认的字段
 *      （angle / local_edit / remove_points / outpaint 一律不发，发了就是显式拒）；
 *   4) 目标尺寸与引擎 ImageScaleToTotalPixels(resolution_steps=32) 同算法：pyRound 四舍六入五取偶，
 *      差半格就是差 32px，出图尺寸与内容一起偏；
 *   5) 空遮罩不发空图、涂了才有遮罩；橡皮擦光之后覆盖率落回 0；
 *   6) 首页「编辑」板块从 M8 那块空地长出卡来（注册表 ready 才出卡，未落地的页照样不出）。
 * 出图那四条（t2i / refs / 带遮罩 / 机位出图 / capability_unsupported 原码上屏）要真引擎，
 * 由 scripts/smoke_m9.py 在引擎起来时跑；本文件只钉纯逻辑，不连后端。
 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import {
  EDIT_MODES, BLEND_DEFAULT_PROMPT, POSE_BASE_PROMPT, ANGLE_TEMPLATE, DEFAULT_TARGET_MP,
  REMOVE_DEFAULT_PROMPT, OUTPAINT_DEFAULT_PROMPT, HEAD_SWAP_DEFAULT_PROMPT, BODY_SWAP_DEFAULT_PROMPT,
  editModesFor, gatedModes, modeAvailable, modeGateIssue, autoPromptFor,
  familyForMode, loraFamilyFor, loraForMode,
  pyRound, round32, scaleToMp, editTargetSize, editRefs, buildEditPayload, refLimitFor,
} from "../../.tmp-m7/lib/edit-modes.js";
import {
  ROTATION_VALUES, TILT_VALUES, ZOOM_VALUES, DEFAULT_ANGLE,
  snapToNearest, rotationToDisplay, displayToRotation, anglePrompt, angleLabel, cameraPoint, cameraFaces, faceVisible,
} from "../../.tmp-m7/lib/angle-orb.js";
import { maskCoverage, maskBounds, hasPaint } from "../../.tmp-m7/lib/mask-canvas.js";
import { appById, homeCards, pageId } from "../../.tmp-m7/lib/registry.js";

let n = 0;
const ok = async (label, fn) => { await fn(); n += 1; console.log(`  ok  ${label}`); };

/** 本机当前那张能力表的样子（2026-11-28 读实）：出图家族吃多参考、`qwen21` 验收 LoRA 注入
 *  （引擎 `families/qwen21.py:211` 的 `capabilities.lora=True`，冒烟判据 34 真跑通过），
 *  SAM3 / 遮罩去噪全 False，三颗 LoRA 文件默认按「没探到」写（闸门那一枚单独测）。
 *  `noLoraCaps()` 是「这台机器没有验收 LoRA 的出图家族」那一档：闸门要能点名 capability_unsupported。 */
const lorasOf = (over = {}) => ({
  outpaint: { id: "outpaint", mode: "outpaint", label: "扩图", path: "QwenImage2.1/qwen-image-2.1-outpaint-v2.safetensors", abs_path: "", strength: 1, available: false },
  head_swap: { id: "head_swap", mode: "head_swap", label: "换头", path: "QwenImage2.1/Qwen21-换头bfs_head_v1.1_qwen_2.1.safetensors", abs_path: "", strength: 1, available: false },
  body_swap: { id: "body_swap", mode: "body_swap", label: "换身", path: "QwenImage2.1/Qwen21-换身bfs_body_swap_v1.0_qwen_2.1.safetensors", abs_path: "", strength: 1, available: false },
  ...over,
});
const capsOf = (over = {}) => ({
  version: 2,
  engine_ready: true,
  image_families: {
    qwen21: { id: "qwen21", display: "Qwen Image 2.1", media: "image", caps: { t2i: true, edit_multi_ref: true, negative_cfg: true, lora: true } },
    krea2: { id: "krea2", display: "Krea2 Turbo", media: "image", caps: { t2i: true, edit_multi_ref: false, negative_cfg: false, lora: false } },
  },
  video_families: {},
  frames_grid: "17n+5",
  ref_limits: { images: 9, videos: 3, audios: 3 },
  features: { outpaint: false, mask_edit: false, controlnet: false, sam3: false, pose_3d: false, llm: false },
  loras: lorasOf(),
  notes: [],
  ...over,
});
/** 没有任何出图家族验收 LoRA 注入：LoRA 三发要出「capability_unsupported」那条自述 */
const noLoraCaps = (over = {}) => capsOf({
  image_families: {
    qwen21: { id: "qwen21", display: "Qwen Image 2.1", media: "image", caps: { t2i: true, edit_multi_ref: true, negative_cfg: true, lora: false } },
    krea2: { id: "krea2", display: "Krea2 Turbo", media: "image", caps: { t2i: true, edit_multi_ref: false, negative_cfg: false, lora: false } },
  },
  ...over,
});
const CAPS = capsOf();
const params = { steps: 25, cfg: 1, seed: 0, sampler: "euler", scheduler: "simple", shift: 1, attn: "flex", negative: "bad" };
const submit = (over = {}) => buildEditPayload({
  mode: "normal", prompt: "把背景换成海边日落", family: "qwen21", models: {}, loras: [],
  sourcePath: "D:/data/input/a.png", extraPaths: [], maskPath: "",
  natural: { w: 1024, h: 1024 }, targetMp: DEFAULT_TARGET_MP, angle: DEFAULT_ANGLE,
  caps: CAPS, params, ...over,
});

/* ---------- 模式闸门（只读能力表） ---------- */
await ok("六发出控件（删除走遮罩腿）、扩图 / 换头 / 换身不出控件（LoRA 文件没探到）", () => {
  const ids = editModesFor(CAPS, "qwen21").map((m) => m.id);
  assert.deepEqual(ids, ["normal", "blend", "angle", "local", "pose", "remove"]);
  assert.ok(!ids.includes("outpaint"), "LoRA 文件没探到却出了扩图控件");
  assert.ok(!ids.includes("head_swap"), "LoRA 文件没探到却出了换头控件");
  assert.ok(!ids.includes("body_swap"), "LoRA 文件没探到却出了换身控件");
  assert.equal(EDIT_MODES.length, 9, "模式表应照源端九发列全（出不出控件由闸门定）");
});

await ok("闸门不硬编码：扩图要 features.outpaint + 钉死家族 lora + LoRA 文件三枚都真", () => {
  const outp = EDIT_MODES.find((m) => m.id === "outpaint");
  const head = EDIT_MODES.find((m) => m.id === "head_swap");
  const ready = lorasOf({
    outpaint: { ...lorasOf().outpaint, available: true, abs_path: "D:/models/loras/qwen-image-2.1-outpaint-v2.safetensors" },
    head_swap: { ...lorasOf().head_swap, available: true, abs_path: "D:/models/loras/head.safetensors" },
  });
  assert.ok(!modeAvailable(outp, capsOf({ loras: ready }), "qwen21"),
    "features.outpaint 没翻：家族与文件都真也不出控件");
  assert.ok(!modeAvailable(outp, capsOf({ features: { ...CAPS.features, outpaint: true } }), "qwen21"),
    "LoRA 文件没探到：features 翻了也不出控件");
  assert.ok(!modeAvailable(outp, noLoraCaps({ features: { ...CAPS.features, outpaint: true }, loras: ready }), "qwen21"),
    "家族没验收 LoRA 注入：文件与 features 都翻了也不出控件");
  assert.ok(modeAvailable(outp, capsOf({ features: { ...CAPS.features, outpaint: true }, loras: ready }), "qwen21"),
    "三枚都验收了才出控件");
  // 换头 / 换身不吃 features.outpaint：那一枚只管扩图
  assert.ok(modeAvailable(head, capsOf({ loras: ready }), "qwen21"),
    "换头只吃「家族验收注入 + 那颗文件在盘上」两枚");
});

await ok("家族不吃多参考：非 LoRA 那六发整页没有腿，LoRA 三发钉在验收注入的那一家", () => {
  assert.deepEqual(editModesFor(CAPS, "krea2"), []);
  const gated = gatedModes(CAPS, "krea2");
  assert.equal(gated.length, EDIT_MODES.length);
  const loraIds = ["outpaint", "head_swap", "body_swap"];
  for (const g of gated.filter((x) => !loraIds.includes(x.id)))
    assert.ok(g.note.includes("未验收多图编辑"), `${g.label} 的自述没写原因`);
  for (const g of gated.filter((x) => loraIds.includes(x.id)))
    assert.ok(g.note.includes("LoRA 文件"), `${g.label} 的自述没点名缺的那颗 LoRA 文件`);
});

await ok("没有验收 LoRA 注入的出图家族：三发自述点名 capability_unsupported（扩图那条同样点名）", () => {
  const allReady = lorasOf({
    outpaint: { ...lorasOf().outpaint, available: true, abs_path: "D:/models/loras/outpaint.safetensors" },
    head_swap: { ...lorasOf().head_swap, available: true, abs_path: "D:/models/loras/head.safetensors" },
    body_swap: { ...lorasOf().body_swap, available: true, abs_path: "D:/models/loras/body.safetensors" },
  });
  const gated = gatedModes(noLoraCaps({ features: { ...CAPS.features, outpaint: true }, loras: allReady }), "qwen21");
  assert.deepEqual(gated.map((g) => g.id), ["outpaint", "head_swap", "body_swap"]);
  assert.ok(gated.find((g) => g.id === "outpaint").note.includes("capability_unsupported"));
  assert.ok(gated.find((g) => g.id === "head_swap").note.includes("capability_unsupported"));
  assert.ok(gated.find((g) => g.id === "body_swap").note.includes("capability_unsupported"));
});

await ok("LoRA 三发钉死那一家（参考端「技能钉模型」同一条线）：当前家族 krea2 也出控件、请求体落 qwen21", () => {
  const allReady = lorasOf({
    outpaint: { ...lorasOf().outpaint, available: true, abs_path: "D:/models/loras/outpaint.safetensors" },
    head_swap: { ...lorasOf().head_swap, available: true, abs_path: "D:/models/loras/head.safetensors" },
    body_swap: { ...lorasOf().body_swap, available: true, abs_path: "D:/models/loras/body.safetensors" },
  });
  const caps = capsOf({ features: { ...CAPS.features, outpaint: true }, loras: allReady });
  assert.equal(loraFamilyFor(caps), "qwen21", "钉死的家族要「验收 lora + 吃多图编辑」两枚都真");
  assert.equal(loraFamilyFor(noLoraCaps()), "", "没有这样一家给空串（闸门照旧不出控件）");
  assert.equal(familyForMode(caps, "outpaint", "krea2"), "qwen21");
  assert.equal(familyForMode(caps, "head_swap", "krea2"), "qwen21");
  assert.equal(familyForMode(caps, "normal", "krea2"), "krea2", "非 LoRA 发跟着用户挑的那一家走");
  assert.deepEqual(editModesFor(caps, "krea2").map((m) => m.id), ["outpaint", "head_swap", "body_swap"],
    "krea2 不吃多参考：只有钉在 qwen21 的三发出控件");
  assert.deepEqual(loraForMode(caps, "outpaint", "krea2"),
    [{ path: allReady.outpaint.abs_path, strength: 1 }], "钉到别家照样挂扩图那颗 LoRA");
  const { payload, issue } = submit({
    mode: "outpaint", family: "krea2", caps, prompt: OUTPAINT_DEFAULT_PROMPT,
    models: { dit: "krea2_turbo.safetensors" }, loras: [{ path: "D:/models/loras/krea_lora.safetensors", strength: 1 }],
    outpaint: { left: 128, top: 0, right: 0, bottom: 0 },
  });
  assert.equal(issue, "");
  assert.equal(payload.family, "qwen21", "扩图这一发跑的是钉死的那一家，不是面板当前那一家");
  assert.deepEqual(payload.lora, [{ path: allReady.outpaint.abs_path, strength: 1 }]);
  assert.deepEqual(payload.models, {}, "钉到别家还发上一家的权重文件名 = 内核按权重签名显式拒");
});

await ok("提交前的门：缺原图 / 没涂遮罩 / 没控制图 / 没额外参考各说各的", () => {
  const spec = (id) => EDIT_MODES.find((m) => m.id === id);
  assert.ok(modeGateIssue(spec("normal"), { source: false, painted: false, extraCount: 0 }).includes("原图"));
  assert.ok(modeGateIssue(spec("local"), { source: true, painted: false, extraCount: 0 }).includes("涂抹"));
  assert.ok(modeGateIssue(spec("remove"), { source: true, painted: false, extraCount: 0 }).includes("删除"));
  assert.ok(modeGateIssue(spec("pose"), { source: true, painted: false, extraCount: 0 }).includes("控制图"));
  assert.ok(modeGateIssue(spec("blend"), { source: true, painted: false, extraCount: 0 }).includes("额外参考"));
  assert.ok(modeGateIssue(spec("head_swap"), { source: true, painted: false, extraCount: 0 }).includes("换头"));
  assert.ok(modeGateIssue(spec("body_swap"), { source: true, painted: false, extraCount: 0 }).includes("换身"));
  assert.equal(modeGateIssue(spec("angle"), { source: true, painted: false, extraCount: 0 }), "");
});

/* ---------- 机位：档位、吸附、触发词 ---------- */
await ok("档位环上取最短路：350° 归 0° 不归 315°", () => {
  assert.equal(snapToNearest(350, ROTATION_VALUES), 0);
  assert.equal(snapToNearest(22, ROTATION_VALUES), 0);
  assert.equal(snapToNearest(70, ROTATION_VALUES), 90);
  assert.equal(snapToNearest(-31, TILT_VALUES), -30);
  assert.equal(snapToNearest(NaN, ROTATION_VALUES), ROTATION_VALUES[0]);
});

await ok("界面 -180..180 与后端 0-315 往返：左侧是 -90 不是 270", () => {
  assert.equal(rotationToDisplay(270), -90);
  assert.equal(rotationToDisplay(180), 180);
  assert.equal(displayToRotation(-90), 270);
  assert.equal(displayToRotation(358), 0);
  assert.equal(angleLabel({ rotation: 90, tilt: 30, zoom: 5 }), "右侧90° · 俯拍30° · 中景");
});

await ok("机位默认档是「中景」：镜头 0（远景）会让人以为机位没生效", () => {
  assert.equal(DEFAULT_ANGLE.zoom, 5);
  assert.equal(ROTATION_VALUES.length, 8);
  assert.equal(TILT_VALUES.length, 4);
  assert.equal(ZOOM_VALUES.length, 3);
});

await ok("机位触发词：空模板给整句，三括号模板逐档填死，无括号模板句尾补一段", () => {
  const a = { rotation: 90, tilt: 30, zoom: 10 };
  assert.equal(anglePrompt(a, ""), "Camera: right side view, high-angle shot looking down, close-up.");
  assert.equal(
    anglePrompt(a, "Move the camera to [A], [B], [C] relative to the subject"),
    "Move the camera to right side view, high-angle shot looking down, close-up relative to the subject",
  );
  assert.equal(anglePrompt(a, "keep the subject"),
    "keep the subject, camera: right side view, high-angle shot looking down, close-up");
  assert.equal(ANGLE_TEMPLATE.match(/\[[^\]]*\]/g).length, 3, "机位模板的三个方括号就是转角 / 俯仰 / 镜头");
  assert.ok(anglePrompt(DEFAULT_ANGLE, ANGLE_TEMPLATE).includes("front view"));
});

await ok("机位球几何：相机点在单位球面上，平视看得见对着观众的面", () => {
  const p = cameraPoint(90, 0);
  assert.ok(Math.abs(Math.hypot(p.x, p.y, p.z) - 1) < 1e-9, "相机点必须在半径 1 的球面上");
  assert.ok(Math.abs(p.y) < 1e-9, "平视俯仰不抬高相机");
  const { faces, lensTip } = cameraFaces(0, 0);
  assert.ok(faces.length > 20, "机身 + 手柄 + 取景器 + 镜筒的面都要有");
  assert.ok(faces.some((f) => faceVisible(f.pts)), "至少有一面对着观众");
  assert.ok(lensTip.z < 1, "镜口在球内：镜头朝向球心主体");
});

/* ---------- 目标尺寸（与引擎 ImageScaleToTotalPixels(resolution_steps=32) 同算法） ---------- */
await ok("pyRound 是四舍六入五取偶：JS 的 Math.round 会把 .5 进位，差半格就是差 32px", () => {
  assert.equal(pyRound(0.5), 0);
  assert.equal(pyRound(1.5), 2);
  assert.equal(pyRound(2.5), 2);
  assert.equal(pyRound(3.5), 4);
  assert.equal(pyRound(2.4), 2);
  assert.equal(pyRound(2.6), 3);
  assert.equal(Math.round(2.5), 3, "对照：JS 口径与后端不同，这条必须走 pyRound");
});

await ok("round32 对齐 + 下限 32；scaleToMp 出的是 32 的整数倍", () => {
  assert.equal(round32(1024), 1024);
  assert.equal(round32(1030), 1024);
  assert.equal(round32(1040), 1056);
  assert.equal(round32(7), 32);
  for (const [w, h] of [[1024, 1024], [4096, 2048], [640, 480]]) {
    const s = scaleToMp(w, h, 1.5);
    assert.equal(s.w % 32, 0, `${w}×${h} 宽没 32 对齐`);
    assert.equal(s.h % 32, 0, `${w}×${h} 高没 32 对齐`);
    const mp = (s.w * s.h) / (1024 * 1024);
    assert.ok(mp > 1.2 && mp < 1.8, `${w}×${h} 缩放后 ${mp.toFixed(2)}MP 离目标 1.5MP 太远`);
  }
});

await ok("目标尺寸只封顶不放大：小图保持原尺寸，大图封顶到目标 MP", () => {
  assert.deepEqual(editTargetSize(512, 512, 1.5), { w: 512, h: 512 });
  assert.deepEqual(editTargetSize(1023, 1023, 1.5), { w: 1024, h: 1024 });
  const big = editTargetSize(4096, 4096, 1.5);
  assert.ok(big.w * big.h < 4096 * 4096, "超大原图没封顶");
  assert.equal(big.w % 32, 0);
  assert.equal(big.h % 32, 0);
  // 目标 MP 越界（空 / 0 / 负）落回出厂默认，不发一发 0 像素的目标
  assert.deepEqual(editTargetSize(512, 512, 0), { w: 512, h: 512 });
  assert.deepEqual(editTargetSize(512, 512, NaN), { w: 512, h: 512 });
});

/* ---------- refs 位序（逐位照源端 :284-291） ---------- */
await ok("refs 位序：遮罩与控制图都进第 1 位，机位只吃原图，扩图只吃补好的整图", () => {
  assert.deepEqual(editRefs("local", "a.png", [], "m.png"), ["a.png", "m.png"]);
  assert.deepEqual(editRefs("remove", "a.png", [], "m.png"), ["a.png", "m.png"], "删除与局部重绘同一条腿");
  assert.deepEqual(editRefs("pose", "a.png", ["c.png", "ignored.png"]), ["a.png", "c.png"]);
  assert.deepEqual(editRefs("head_swap", "a.png", ["h.png", "ignored.png"]), ["a.png", "h.png"], "换头只吃第 1 张额外参考（源端 <image2>）");
  assert.deepEqual(editRefs("body_swap", "a.png", ["b.png"]), ["a.png", "b.png"]);
  assert.deepEqual(editRefs("normal", "a.png", ["b.png", "c.png"]), ["a.png", "b.png", "c.png"]);
  assert.deepEqual(editRefs("blend", "a.png", ["b.png"]), ["a.png", "b.png"]);
  assert.deepEqual(editRefs("angle", "a.png", ["b.png"]), ["a.png"]);
  assert.deepEqual(editRefs("outpaint", "padded.png", ["b.png"]), ["padded.png"], "扩图只吃那张补好灰边的整图");
  assert.deepEqual(editRefs("local", "a.png"), ["a.png"], "空遮罩不能占第 1 位");
  assert.deepEqual(editRefs("normal", ""), [], "没原图就没有 refs：这一发发不出去");
  assert.deepEqual(editRefs("normal", "a.png", ["", "  "]), ["a.png"], "空路径不进 refs");
});

await ok("参考位上限吃 caps.ref_limits.images（缺项按 9，与后端 DEFAULT_REF_LIMITS 同口径）", () => {
  assert.equal(refLimitFor(CAPS), 9);
  assert.equal(refLimitFor(capsOf({ ref_limits: { images: 5 } })), 5);
  assert.equal(refLimitFor(capsOf({ ref_limits: {} })), 9);
});

/* ---------- 请求体组装（判据 2/3/4 的静态那半） ---------- */
await ok("局部重绘：遮罩落进 refs[1]，宽高按原图算出来（32 对齐 + 目标 MP 封顶）", () => {
  const { payload, issue } = submit({ mode: "local", maskPath: "D:/data/input/mask_1.png", natural: { w: 1500, h: 1000 } });
  assert.equal(issue, "");
  assert.deepEqual(payload.refs, ["D:/data/input/a.png", "D:/data/input/mask_1.png"]);
  assert.equal(payload.width % 32, 0);
  assert.equal(payload.height % 32, 0);
  assert.ok(payload.width * payload.height <= 1.6 * 1024 * 1024, "1500×1000 没封顶到目标 MP");
});

await ok("拿不到原图尺寸就不发宽高：不发一发凭空的尺寸给引擎", () => {
  const noNat = submit({ natural: null });
  assert.equal(noNat.issue, "");
  assert.ok(!("width" in noNat.payload) && !("height" in noNat.payload));
  const withNat = submit();
  assert.equal(withNat.payload.width, 1024);
  assert.equal(withNat.payload.height, 1024);
});

await ok("能力位没收的那几格根本不发：家族无 negative_cfg / 无 lora 时 payload 里是空", () => {
  const q = submit({ params: { ...params, negative: "watermark, text" } });
  assert.equal(q.payload.negative, "watermark, text", "家族验收负向提示才发得出 negative");
  assert.deepEqual(q.payload.lora, [], "这一发不自带 LoRA、面板也没挑：不发 lora，引擎的 capability_unsupported 留给显式那一发");
  const noNeg = capsOf({ image_families: { ...CAPS.image_families, plain: { id: "plain", display: "Plain", media: "image", caps: { t2i: true, edit_multi_ref: true, negative_cfg: false, lora: false } } } });
  const n = submit({ caps: noNeg, family: "plain", params: { ...params, negative: "watermark, text" } });
  assert.equal(n.issue, "");
  assert.equal(n.payload.negative, "", "家族无 negative_cfg：这一格不发，引擎的显式拒就不该由我们送过去");
  const withLora = capsOf({ image_families: { ...CAPS.image_families, qwen21: { id: "qwen21", display: "Q", media: "image", caps: { t2i: true, edit_multi_ref: true, negative_cfg: true, lora: true } } } });
  const l = submit({ caps: withLora, loras: [{ path: "D:/lora/x.safetensors", strength: 1 }] });
  assert.equal(l.payload.lora.length, 1, "家族验收了注入能力才发得出 lora");
});

await ok("引擎 request_fields 里没有的字段一个都不发（angle / local_edit / remove_points / outpaint）", () => {
  const loraCaps = capsOf({
    features: { ...CAPS.features, outpaint: true },
    image_families: {
      ...CAPS.image_families,
      qwen21: { id: "qwen21", display: "Q", media: "image", caps: { t2i: true, edit_multi_ref: true, negative_cfg: true, lora: true } },
    },
    loras: lorasOf({
      outpaint: { ...lorasOf().outpaint, available: true, abs_path: "D:/models/loras/out.safetensors" },
      head_swap: { ...lorasOf().head_swap, available: true, abs_path: "D:/models/loras/head.safetensors" },
      body_swap: { ...lorasOf().body_swap, available: true, abs_path: "D:/models/loras/body.safetensors" },
    }),
  });
  const modes = ["normal", "blend", "angle", "local", "pose", "remove", "outpaint", "head_swap", "body_swap"];
  for (const mode of modes) {
    const { payload } = submit({
      caps: loraCaps,
      mode,
      maskPath: mode === "local" || mode === "remove" ? "m.png" : "",
      extraPaths: mode === "pose" ? ["c.png"] : (mode === "blend" || mode === "head_swap" || mode === "body_swap") ? ["b.png"] : [],
      outpaint: mode === "outpaint" ? { left: 100, top: 0, right: 100, bottom: 0 } : null,
    });
    assert.equal(payload.prompt !== undefined, true, `${mode} 没组出 payload`);
    for (const key of ["angle", "local_edit", "remove_points", "outpaint", "references", "skill_id", "skip_enhance", "control_direct"]) {
      assert.ok(!(key in payload), `${mode} 的请求体里出现了引擎不认的 ${key}`);
    }
  }
});

await ok("自动触发词：机位按三档改写、融合与姿势落固定句、多图编辑与局部重绘要用户自己写", () => {
  const angle = submit({ mode: "angle", prompt: "", angle: { rotation: 180, tilt: -30, zoom: 0 } });
  assert.equal(angle.issue, "");
  assert.ok(angle.payload.prompt.includes("back view"));
  assert.ok(angle.payload.prompt.includes("low-angle shot looking up"));
  assert.ok(angle.payload.prompt.includes("wide establishing shot"));
  assert.ok(angle.payload.prompt.includes("Move the camera of <image1>"), "机位句子照源端模板改写，落进请求体");
  assert.equal(submit({ mode: "blend", prompt: "", extraPaths: ["b.png"] }).payload.prompt, BLEND_DEFAULT_PROMPT);
  assert.equal(submit({ mode: "pose", prompt: "", extraPaths: ["c.png"] }).payload.prompt, POSE_BASE_PROMPT);
  assert.ok(submit({ mode: "normal", prompt: "  " }).issue.includes("先写一句"), "多图编辑没有自动句：空框要拦下来");
  assert.ok(submit({ mode: "local", prompt: "", maskPath: "m.png" }).issue.includes("先写一句"), "局部重绘要用户自己说要改成什么");
  assert.equal(autoPromptFor("normal"), "");
});

await ok("删除与扩图的触发词逐字照源端（改了模型就不认那句）", () => {
  assert.ok(REMOVE_DEFAULT_PROMPT.startsWith("Remove the object in the red highlighted area"));
  assert.ok(REMOVE_DEFAULT_PROMPT.includes("All other parts of the image remain exactly unchanged."));
  assert.ok(OUTPAINT_DEFAULT_PROMPT.includes("replace the solid gray areas with a seamless continuation"));
  assert.ok(HEAD_SWAP_DEFAULT_PROMPT.includes("replace it with the head from <image2>"));
  assert.ok(BODY_SWAP_DEFAULT_PROMPT.includes("replace it with the body from <image2>"));
  assert.equal(autoPromptFor("remove"), REMOVE_DEFAULT_PROMPT);
  assert.equal(autoPromptFor("outpaint"), OUTPAINT_DEFAULT_PROMPT);
  assert.equal(autoPromptFor("head_swap"), HEAD_SWAP_DEFAULT_PROMPT);
  assert.equal(autoPromptFor("body_swap"), BODY_SWAP_DEFAULT_PROMPT);
});

await ok("门在组装这一层同样收口：缺原图 / 缺遮罩 / 缺控制图 / 模式不认识都不出 payload", () => {
  assert.ok(submit({ sourcePath: "" }).issue.includes("原图"));
  assert.ok(submit({ mode: "local", maskPath: "" }).issue.includes("涂抹"));
  assert.ok(submit({ mode: "pose", extraPaths: [] }).issue.includes("控制图"));
  assert.ok(submit({ mode: "blend", extraPaths: [] }).issue.includes("额外参考"));
  const bad = submit({ mode: "outpaint" });
  assert.ok(bad.issue.includes("控件"), `越权模式要拦下来：${bad.issue}`);
  assert.deepEqual(bad.payload, {});
  const noLeg = submit({ family: "krea2" });
  assert.ok(noLeg.issue.includes("未验收多图编辑"), `家族没有这条腿也要拦下来：${noLeg.issue}`);
  assert.deepEqual(noLeg.payload, {});
});

/* ---------- 遮罩纯函数 ---------- */
await ok("遮罩覆盖率：空遮罩 0，一笔 >0，两笔不减，橡皮擦光落回 0", () => {
  const W = 200, H = 100;
  assert.equal(maskCoverage([], W, H), 0);
  assert.ok(!hasPaint([], W, H));
  const one = [{ pts: [{ x: 50, y: 50 }, { x: 90, y: 50 }], r: 10, erase: false }];
  const c1 = maskCoverage(one, W, H);
  assert.ok(c1 > 0 && c1 < 0.5, `一笔的覆盖率离谱：${c1}`);
  assert.ok(hasPaint(one, W, H));
  const two = [...one, { pts: [{ x: 150, y: 60 }], r: 14, erase: false }];
  assert.ok(maskCoverage(two, W, H) >= c1, "多涂一笔覆盖率不能减");
  const erased = [...two, { pts: [{ x: 50, y: 50 }, { x: 150, y: 60 }], r: 40, erase: true }];
  assert.equal(maskCoverage(erased, W, H), 0, "橡皮擦光之后覆盖率必须落回 0");
  assert.ok(!hasPaint(erased, W, H), "擦光之后 isEmpty 要跟着落，不然提交时才发现是空遮罩");
});

await ok("遮罩包围盒：没涂过给 null，涂过包住落点与笔刷半径", () => {
  assert.equal(maskBounds([]), null);
  const b = maskBounds([{ pts: [{ x: 40, y: 30 }, { x: 80, y: 30 }], r: 10, erase: false }]);
  assert.deepEqual(b, { x0: 30, y0: 20, x1: 90, y1: 40 });
});

/* ---------- 注册表落地（首页「编辑」板块从空地长出卡） ---------- */
await ok("编辑页落地：注册表出卡、板块非空、深链认页名", () => {
  const cards = homeCards();
  assert.ok(cards.edit, "首页没有编辑卡");
  assert.equal(cards.edit.section, "edit");
  assert.equal(cards.edit.target, "page");
  assert.equal(cards.edit.value, "edit");
  assert.equal(pageId("edit"), "edit");
  assert.equal(appById("edit").ready, true);
  const editSection = Object.values(cards).filter((c) => c.section === "edit");
  assert.equal(editSection.length, 1 + EDIT_MODES.filter((m) => m.id !== "normal").length,
    "「编辑」板块 = 注册表那一张直连卡 + 模式表派生的那一叠（M18 首页直落某一发）：全部由注册表派生，不留第二处点名");
  assert.ok(editSection.every((c) => c.target === "page" || c.target === "edit"));
  assert.equal(editSection.filter((c) => c.target === "edit" && !c.defaultHidden).length, 3,
    "出厂首页铺三发要用的（融合 / 机位 / 姿势），其余在「添加卡片」里等着点");
});

await ok("技能页 M11 落地：出卡、落「素材」板块、深链直达这一页", () => {
  const cards = homeCards();
  assert.ok(cards.skills, "首页没有技能卡");
  assert.equal(cards.skills.section, "material");
  assert.equal(cards.skills.target, "page");
  assert.equal(cards.skills.value, "skills");
  assert.equal(pageId("skills"), "skills");
  assert.equal(appById("skills").ready, true);
});

await ok("未落地的页照样不出卡（导演 M12）", () => {
  const cards = homeCards();
  for (const id of ["director"]) {
    assert.ok(!cards[id], `${id} 未落地却出了卡`);
    assert.equal(pageId(id), "home", `${id} 未落地，深链要落回首页`);
  }
});

await ok("画布页 M10 落地：出卡、落「创作」板块、深链直达这一页", () => {
  const cards = homeCards();
  assert.equal(appById("canvas").ready, true);
  assert.equal(pageId("canvas"), "canvas");
  assert.equal(cards.canvas.section, "create", "画布卡要落在创作板块");
  assert.equal(cards.canvas.target, "page");
  assert.equal(cards.canvas.value, "canvas");
});

await ok("素材库页 M9b 落地：出卡、落「素材」板块、深链直达这一页", () => {
  const cards = homeCards();
  assert.equal(appById("assets").ready, true);
  assert.equal(pageId("assets"), "assets");
  assert.equal(cards.assets.section, "material", "素材库卡要落在素材板块");
});

await ok("提示词库页 M9e 落地：出卡、落「素材」板块、深链直达这一页", () => {
  const cards = homeCards();
  assert.equal(appById("prompts").ready, true);
  assert.equal(pageId("prompts"), "prompts");
  assert.equal(cards.prompts.section, "material", "提示词库卡与素材库卡同落素材板块");
  assert.equal(cards.prompts.value, "prompts");
});

console.log(`\nM9a 判据：${n} 条全过`);


