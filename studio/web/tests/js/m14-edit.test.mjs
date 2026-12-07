/**
 * M14 多模式编辑判据：扩图几何 / LoRA 闸门与注入 / 补边整图的请求体 / 页面形态守卫。
 *
 * 钉的口径（docs/migration-plan.md 的 M14 一节，逐处照参考端读实）：
 *   1) 扩图常量照参考端（OUTPAINT_RATIOS 八档 / REF_MP=1.0 / MAX_EXTEND=4），补边填 0.5 中灰
 *      （引擎侧 image_prep.py:18 读实的 128）—— 颜色换了，触发词说的「solid gray areas」就不认；
 *   2) 拖框三条硬规矩：框必须包住原图（只向外扩）、边长封顶 4× 显示尺寸、比例档等比且锚定对边；
 *      把手拖过对边时缩放下限锁在「仍盖住原图」上（参考端 :871-872 那条注释就是踩过坑写的）；
 *   3) 四边留白以「原图归一化到 1MP 那一层」的像素计，出图尺寸 = 补边画布整幅缩到目标 MP（32 对齐）；
 *   4) LoRA 三发的闸门：家族验收注入 + 文件在盘上（扩图还要 features.outpaint），缺一枚就不出控件；
 *      payload 里的 lora 吃后端给的 abs_path，家族没验收就一格不发；
 *   5) 页面形态：三发行块都照参考端 `.neo-gallery-edit-outpaint-row`，与机位行块同一挂载位
 *      （输入卡之上），不是 chip 浮层；扩图画布八把手、导出、拆层三件齐。
 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import {
  DEFAULT_TARGET_MP, OUTPAINT_MAX_EXTEND, OUTPAINT_PAD_RGB, OUTPAINT_RATIOS, OUTPAINT_REF_MP,
  dragResizeBox, editModesFor, familyForMode, fitContain, hasPads, loraFamilyFor, loraForMode, loraReady, modeAvailable,
  outpaintOutputSize, outpaintPaddings, outpaintViewScale, ratioValueOf, snapBoxToRatio,
  buildEditPayload, EDIT_MODES,
} from "../../.tmp-m7/lib/edit-modes.js";

let n = 0;
const ok = (label, fn) => { fn(); n += 1; console.log(`  ok  ${label}`); };
const srcOf = (rel) => readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8");

const lorasOf = (over = {}) => ({
  outpaint: { id: "outpaint", mode: "outpaint", label: "扩图", path: "QwenImage2.1/qwen-image-2.1-outpaint-v2.safetensors", abs_path: "", strength: 1, available: false },
  head_swap: { id: "head_swap", mode: "head_swap", label: "换头", path: "QwenImage2.1/Qwen21-换头bfs_head_v1.1_qwen_2.1.safetensors", abs_path: "", strength: 1, available: false },
  body_swap: { id: "body_swap", mode: "body_swap", label: "换身", path: "QwenImage2.1/Qwen21-换身bfs_body_swap_v1.0_qwen_2.1.safetensors", abs_path: "", strength: 1, available: false },
  ...over,
});
const CAPS = {
  version: 2,
  engine_ready: true,
  image_families: {
    qwen21: { id: "qwen21", display: "Qwen Image 2.1", media: "image", caps: { t2i: true, edit_multi_ref: true, negative_cfg: true, lora: true } },
  },
  video_families: {},
  ref_limits: { images: 9 },
  features: { outpaint: true, mask_edit: false, controlnet: false, sam3: false },
  loras: lorasOf({
    outpaint: { ...lorasOf().outpaint, available: true, abs_path: "F:/models/loras/QwenImage2.1/qwen-image-2.1-outpaint-v2.safetensors" },
    head_swap: { ...lorasOf().head_swap, available: true, abs_path: "F:/models/loras/QwenImage2.1/head.safetensors" },
    body_swap: { ...lorasOf().body_swap, available: true, abs_path: "F:/models/loras/QwenImage2.1/body.safetensors" },
  }),
  notes: [],
};
const params = { steps: 30, cfg: 1, seed: 0, sampler: "euler", scheduler: "simple", shift: 1, attn: "flex", negative: "" };
const submit = (over = {}) => buildEditPayload({
  mode: "outpaint", prompt: "", family: "qwen21", models: {}, loras: [],
  sourcePath: "D:/data/input/a.png", extraPaths: [], maskPath: "",
  natural: { w: 1024, h: 1024 }, targetMp: DEFAULT_TARGET_MP, angle: { rotation: 0, tilt: 0, zoom: 5 },
  caps: CAPS, params, ...over,
});

/* ---------------- 常量与换算（逐字照参考端） ---------------- */

ok("扩图常量照参考端：八档比例 / 1MP 归一化 / 4× 封顶 / 0.5 中灰 128", () => {
  assert.deepEqual(OUTPAINT_RATIOS.map((r) => r.value),
    ["free", "1:1", "4:3", "3:4", "16:9", "9:16", "21:9", "2.35:1"]);
  assert.equal(OUTPAINT_REF_MP, 1.0);
  assert.equal(OUTPAINT_MAX_EXTEND, 4);
  assert.equal(OUTPAINT_PAD_RGB, 128, "补边颜色换了，触发词说的 solid gray areas 就不认");
});

ok("比例档换算：free 给 null，2.35:1 认得，坏值给 null（不锁比例比锁错强）", () => {
  assert.equal(ratioValueOf("free"), null);
  assert.equal(ratioValueOf(""), null);
  assert.equal(ratioValueOf("16:9"), 16 / 9);
  assert.ok(Math.abs(ratioValueOf("2.35:1") - 2.35) < 1e-9);
  assert.equal(ratioValueOf("0:3"), null);
  assert.equal(ratioValueOf("a:b"), null);
});

ok("fitContain 算 contain 结果：量元素盒会把留黑算进画布，这里按自然尺寸 + 舞台盒算", () => {
  assert.deepEqual(fitContain(2000, 1000, 800, 400), { dw: 800, dh: 400 });
  assert.deepEqual(fitContain(1000, 2000, 400, 400), { dw: 200, dh: 400 });
  assert.deepEqual(fitContain(0, 0, 400, 400), { dw: 0, dh: 0 }, "没布局时退回自然尺寸（jsdom 同口径）");
});

ok("画布显示缩放只缩不放大：超出舞台等比缩，装得下就是 1", () => {
  assert.equal(outpaintViewScale({ x: 0, y: 0, w: 400, h: 300 }, 800, 600), 1);
  assert.equal(outpaintViewScale({ x: 0, y: 0, w: 1600, h: 300 }, 800, 600), 0.5);
  assert.equal(outpaintViewScale(null, 800, 600), 1);
});


/* ---------------- 拖框：平移 / 只向外扩 / 封顶 / 比例锁 ---------------- */

ok("平移只挪留白分布：框必须仍包住原图（x≤0 且 x+w≥dw）", () => {
  const b0 = { x: -100, y: -50, w: 600, h: 400 };
  const moved = dragResizeBox("move", 40, 30, b0, 400, 300, null);
  assert.ok(moved.x <= 0 && moved.x + moved.w >= 400, "框把原图放出去了");
  assert.ok(moved.y <= 0 && moved.y + moved.h >= 300, "框把原图放出去了");
  assert.deepEqual([moved.w, moved.h], [600, 400], "平移不许改框尺寸");
  const over = dragResizeBox("move", 9999, 9999, b0, 400, 300, null);
  assert.equal(over.x, 0, "往右拖到头也只能贴到原图右缘");
  assert.equal(over.y, 0);
});

ok("自由档只向外扩：往原图里拖不缩小框，边长封顶 4× 显示尺寸", () => {
  const b0 = { x: 0, y: 0, w: 400, h: 300 };
  const e = dragResizeBox("e", 120, 0, b0, 400, 300, null);
  assert.equal(e.w, 520);
  const inward = dragResizeBox("e", -500, 0, b0, 400, 300, null);
  assert.equal(inward.w, 400, "把手拖过对边要把框钉在原图右缘，不能缩进原图里");
  const w = dragResizeBox("w", -2000, 0, b0, 400, 300, null);
  assert.ok(w.x <= 0 && w.x + w.w >= 400);
  assert.equal(w.w, 400 * OUTPAINT_MAX_EXTEND, "边长封顶 4×：换算随缩放指数增长，不封顶会失控");
  const s = dragResizeBox("s", 0, 2000, b0, 400, 300, null);
  assert.equal(s.h, 300 * OUTPAINT_MAX_EXTEND);
  const n = dragResizeBox("n", 0, -2000, b0, 400, 300, null);
  assert.equal(n.h, 300 * OUTPAINT_MAX_EXTEND);
  assert.ok(n.y <= 0 && n.y + n.h >= 300, "封顶之后框仍要盖住原图");
});

ok("比例锁：等比缩放且锚定对边，1:1 拖完还是正方形", () => {
  const dw = 400, dh = 300;
  const b0 = snapBoxToRatio({ x: 0, y: 0, w: dw, h: dh }, dw, dh, 1);
  assert.ok(Math.abs(b0.w - b0.h) < 1e-6, "1:1 的初始框就该是正方形");
  const e = dragResizeBox("e", 100, 0, b0, dw, dh, 1);
  assert.ok(Math.abs(e.w - e.h) < 1e-6, "拖完长宽比就变了：1:1 被拉成矩形");
  assert.equal(e.x, b0.x, "拖东边要锚住西边");
  const nn = dragResizeBox("n", 0, -80, b0, dw, dh, 1);
  assert.ok(Math.abs(nn.w - nn.h) < 1e-6);
  assert.equal(nn.y, b0.y - 80, "拖北边要锚住南边");
  const se = dragResizeBox("se", 60, 40, b0, dw, dh, 1);
  assert.ok(Math.abs(se.w - se.h) < 1e-6);
  assert.equal(se.x, b0.x);
  assert.equal(se.y, b0.y);
});

ok("比例锁下限：把手拖过对边也不把框缩到包不住原图", () => {
  const dw = 400, dh = 300;
  // 进档时 snapBoxToRatio 已经把框锁成 1:1，这里从拖大的那一发接着往回拖
  const b0 = { x: -200, y: -200, w: 800, h: 800 };
  const e = dragResizeBox("e", -4000, 0, b0, dw, dh, 1);
  assert.ok(e.w >= dw && e.h >= dh, `框缩到 ${e.w}×${e.h}，原图露在框外`);
  assert.ok(e.x <= 0 && e.x + e.w >= dw);
  assert.ok(Math.abs(e.w - e.h) < 1e-6, "锁了比例就不能被下限拆成矩形");
  const corner = dragResizeBox("se", -900, -900, b0, dw, dh, 1);
  assert.ok(corner.w >= dw && corner.h >= dh);
  assert.ok(Math.abs(corner.w / corner.h - 1) < 1e-6);
});

ok("换比例档回到「包住原图的最小框」：连换几次原图不能只剩一小格", () => {
  const dw = 400, dh = 300;
  let box = { x: -600, y: -400, w: 1600, h: 1100 };   // 上一发拖出来的大框
  box = snapBoxToRatio(box, dw, dh, ratioValueOf("16:9"));
  assert.ok(Math.abs(box.w / box.h - 16 / 9) < 1e-6);
  assert.ok(box.w >= dw && box.h >= dh);
  assert.ok(box.w < 1600, "换档只放大不缩回：原图在框里会越缩越小");
  box = snapBoxToRatio(box, dw, dh, ratioValueOf("1:1"));
  assert.ok(Math.abs(box.w - box.h) < 1e-6);
  assert.ok(box.x <= 0 && box.x + box.w >= dw && box.y <= 0 && box.y + box.h >= dh, "框必须盖住原图");
  assert.equal(snapBoxToRatio(box, dw, dh, null), box, "自由档不换框");
});

/* ---------------- 四边留白与出图尺寸（与后端 pad→scale 同序） ---------------- */

ok("四边留白按 1MP 层计：100 显示像素 = 200 自然像素 = 296 层像素（两次换算都算进去）", () => {
  // 自然 800×600 显示成 400×300（一半），1MP 归一化层是 1184×896
  const pads = outpaintPaddings({ x: -100, y: -50, w: 500, h: 350 }, 400, 300, 800, 600);
  assert.equal(pads.left, 296);
  assert.equal(pads.top, 149);
  assert.deepEqual([pads.right, pads.bottom], [0, 0], "框右缘/下缘没越过原图右缘/下缘就是零留白");
  const none = outpaintPaddings({ x: 0, y: 0, w: 400, h: 300 }, 400, 300, 800, 600);
  assert.deepEqual(none, { left: 0, top: 0, right: 0, bottom: 0 });
  assert.equal(hasPads(none), false);
  assert.equal(hasPads(pads), true);
});

ok("出图尺寸 = 补边画布整幅缩到目标 MP：32 对齐、像素数落在目标附近", () => {
  const pads = { left: 300, top: 0, right: 300, bottom: 0 };
  const size = outpaintOutputSize(1024, 1024, pads, DEFAULT_TARGET_MP);
  assert.equal(size.w % 32, 0);
  assert.equal(size.h % 32, 0);
  const mp = (size.w * size.h) / (1024 * 1024);
  assert.ok(mp > 1.2 && mp < 1.8, `目标像素数偏了：${mp.toFixed(2)}MP`);
  assert.ok(size.w > 1024, "左右各补 300px 之后画布更宽，出图宽度不能比原图还小");
  // 没补边也要走同一条链：1MP 层整幅缩到目标 MP（1024×1024 → 1248×1248），不是原图尺寸
  const zero = outpaintOutputSize(1024, 1024, { left: 0, top: 0, right: 0, bottom: 0 }, DEFAULT_TARGET_MP);
  assert.deepEqual(zero, { w: 1248, h: 1248 });
});

/* ---------------- LoRA 闸门与注入（源端钉在技能 config 里的那一发，目标端从 caps 现取） ---------------- */

ok("loraReady 吃 available + abs_path 两枚：旧版后端没有 loras 键就是没有", () => {
  assert.equal(loraReady(CAPS, "outpaint"), true);
  assert.equal(loraReady({ ...CAPS, loras: undefined }, "outpaint"), false);
  assert.equal(loraReady({ ...CAPS, loras: lorasOf() }, "outpaint"), false, "available 假就不算在盘上");
  const noPath = { ...CAPS, loras: { ...CAPS.loras, outpaint: { ...CAPS.loras.outpaint, abs_path: "" } } };
  assert.equal(loraReady(noPath, "outpaint"), false, "available 真却没给路径：引擎吃了就是显式拒");
});

ok("loraForMode：只给这一发自带的那颗，闸门没过就不给；强度吃 preset 出厂值", () => {
  assert.deepEqual(loraForMode(CAPS, "normal"), [], "多图编辑没有自带 LoRA");
  assert.deepEqual(loraForMode(CAPS, "angle"), []);
  assert.deepEqual(loraForMode(CAPS, "outpaint", "qwen21"),
    [{ path: CAPS.loras.outpaint.abs_path, strength: 1 }]);
  assert.deepEqual(loraForMode(CAPS, "head_swap", "qwen21")[0].path, CAPS.loras.head_swap.abs_path);
  assert.deepEqual(loraForMode({ ...CAPS, loras: lorasOf() }, "outpaint", "qwen21"), [], "文件没探到就不给");
  const noLoraFam = { ...CAPS, image_families: { qwen21: { id: "qwen21", display: "Q", media: "image", caps: { t2i: true, edit_multi_ref: true, lora: false } } } };
  assert.deepEqual(loraForMode(noLoraFam, "outpaint", "qwen21"), [], "家族没验收注入能力就不给");
});

ok("扩图请求体：宽高吃补边画布整幅缩到目标 MP，refs 只有那张补好的整图，LoRA 挂上", () => {
  const pads = { left: 300, top: 0, right: 300, bottom: 0 };
  const { payload, issue } = submit({ sourcePath: "D:/in/outpaint_1.png", outpaint: pads });
  assert.equal(issue, "");
  assert.deepEqual(payload.refs, ["D:/in/outpaint_1.png"]);
  assert.deepEqual(payload.lora, [{ path: CAPS.loras.outpaint.abs_path, strength: 1 }]);
  assert.deepEqual([payload.width, payload.height], [1568, 992]);
  assert.ok(String(payload.prompt).includes("replace the solid gray areas"), "扩图触发词落进请求体");
});

ok("一格没拖就是「原图 + 扩图触发词」那一发：宽高走原图封顶，不发凭空的补边尺寸", () => {
  const { payload, issue } = submit({ outpaint: null });
  assert.equal(issue, "");
  assert.deepEqual([payload.width, payload.height], [1024, 1024]);
  assert.equal(payload.lora.length, 1, "扩图那一发自带 LoRA：没拖框也挂（源端 LoRA 钉在技能 config 里）");
});

ok("换头 / 换身请求体：第二张参考进 refs[1]，LoRA 各挂各的，触发词逐字落进 prompt", () => {
  const head = submit({ mode: "head_swap", extraPaths: ["D:/in/head.png", "D:/in/ignored.png"], outpaint: null });
  assert.equal(head.issue, "");
  assert.deepEqual(head.payload.refs, ["D:/data/input/a.png", "D:/in/head.png"]);
  assert.deepEqual(head.payload.lora, [{ path: CAPS.loras.head_swap.abs_path, strength: 1 }]);
  assert.ok(String(head.payload.prompt).includes("replace it with the head from <image2>"));
  const body = submit({ mode: "body_swap", extraPaths: ["D:/in/body.png"], outpaint: null });
  assert.deepEqual(body.payload.refs, ["D:/data/input/a.png", "D:/in/body.png"]);
  assert.deepEqual(body.payload.lora, [{ path: CAPS.loras.body_swap.abs_path, strength: 1 }]);
  assert.ok(String(body.payload.prompt).includes("replace it with the body from <image2>"));
  assert.ok(submit({ mode: "head_swap", extraPaths: [], outpaint: null }).issue.includes("换头"));
});

ok("家族没验收 LoRA 注入：三发全部拦在组装层，payload 空、自述点名缺什么", () => {
  const noLora = {
    ...CAPS,
    image_families: { qwen21: { id: "qwen21", display: "Q", media: "image", caps: { t2i: true, edit_multi_ref: true, negative_cfg: true, lora: false } } },
  };
  for (const mode of ["outpaint", "head_swap", "body_swap"]) {
    const { payload, issue } = submit({ caps: noLora, mode, outpaint: { left: 10, top: 10, right: 10, bottom: 10 }, extraPaths: ["D:/in/x.png"] });
    assert.deepEqual(payload, {}, `${mode} 凑出了引擎必拒的请求`);
    assert.ok(issue.includes("控件"), `${mode} 的自述没写原因：${issue}`);
  }
  assert.ok(modeAvailable(EDIT_MODES.find((m) => m.id === "normal"), noLora, "qwen21"), "多图编辑不吃 LoRA");
});

ok("LoRA 三发钉死那一家（参考端「技能钉模型」同一条线）：当前家族不是 LoRA 家族也出控件、请求体落钉死那一家", () => {
  const two = {
    ...CAPS,
    image_families: {
      ...CAPS.image_families,
      krea2: { id: "krea2", display: "Krea2 Turbo", media: "image", caps: { t2i: true, edit_multi_ref: false, negative_cfg: false, lora: false } },
    },
  };
  assert.equal(loraFamilyFor(two), "qwen21", "钉死的家族要「验收 lora + 吃多图编辑」两枚都真");
  assert.equal(familyForMode(two, "outpaint", "krea2"), "qwen21");
  assert.equal(familyForMode(two, "head_swap", "krea2"), "qwen21");
  assert.equal(familyForMode(two, "body_swap", "krea2"), "qwen21");
  assert.equal(familyForMode(two, "local", "krea2"), "krea2", "非 LoRA 发跟着用户在模型面板挑的那一家走");
  assert.deepEqual(editModesFor(two, "krea2").map((m) => m.id), ["outpaint", "head_swap", "body_swap"],
    "krea2 不吃多参考：只有钉在 qwen21 的三发出控件（旧写法这里整页空，扩图选不了）");
  const { payload, issue } = submit({
    caps: two, family: "krea2", models: { dit: "krea2_turbo.safetensors" },
    loras: [{ path: "D:/loras/krea.safetensors", strength: 1 }],
    outpaint: { left: 100, top: 0, right: 100, bottom: 0 },
  });
  assert.equal(issue, "");
  assert.equal(payload.family, "qwen21", "扩图这一发跑的是钉死的那一家");
  assert.deepEqual(payload.models, {}, "钉到别家还发上一家的权重文件名 = 内核按权重签名显式拒");
  assert.deepEqual(payload.lora, [{ path: CAPS.loras.outpaint.abs_path, strength: 1 }], "挂的是扩图那颗，不是上一家面板里挑的");
});

ok("首页编辑卡钉的那一枚 DiT：深链只带卡 id，编辑页现读版式并过能力闸", () => {
  const src = srcOf("../../src/views/edit.ts");
  assert.ok(src.includes('ctx.query.preset'), "落点吃 ?preset=<卡 id>（与预设卡同一条路，一发参数不进地址栏）");
  assert.ok(src.includes('readPreset(studio, deepPreset, "image")'), "参数本体在版式里现读（lib/home-preset.ts）");
  assert.ok(src.includes("presetSeedFits(hit.seed, fams)"), "钉的这一家要在本机吃得下的那一叠里才切");
  assert.ok(/familyForMode\(caps, mode, want\)/.test(src), "LoRA 三发钉走别家时不硬顶（顶过去就是内核显式拒的 lora_family_*）");
  assert.ok(src.includes("pinGuard = true"), "程序侧换家族走 pinGuard：不绕进 pinFamilyForMode 那一层递归");
});


ok("页面形态：模式钉家族这条线在页面上落地（参考端 skillSel.value = EDIT_MODE_SKILLS[mode] 的等价物）", () => {
  const src = srcOf("../../src/views/edit.ts");
  const comp = srcOf("../../src/composer.ts");
  assert.ok(comp.includes("setFamily:"), "模型面板要有程序侧换家族的口子（chip 标签与角色行跟着换）");
  assert.ok(src.includes("pinFamilyForMode(next)"), "切模式要把这一发钉死的那一家切过去");
  assert.ok(src.includes("familyBeforePin"), "离开 LoRA 那一档要切回用户进档前挑的那一家");
  assert.ok(src.includes("value: editFam"), "编辑页出厂档 = 吃多图编辑 / 验收 LoRA 的那一家（参考端钉 qwen_image_21）");
  assert.ok(src.includes("loraFamilyFor(caps)"), "出厂档按能力表算，不在页面里写死家族名");
});


/* ---------------- 页面形态守卫（DOM 不进 Node，钉源码里必须/必须不存在的写法） ---------------- */

ok("编辑页三发行块都照参考端 .neo-gallery-edit-outpaint-row，与机位行块同一挂载位", () => {
  const src = srcOf("../../src/views/edit.ts");
  const rows = src.match(/class: "neo-gallery-edit-outpaint-row"/g) || [];
  assert.equal(rows.length, 3, `行块应当三发各一块（扩图 / LoRA / 删除），实际 ${rows.length} 处`);
  assert.ok(src.includes("insertBefore(rowEl, page.head)"), "行块要钉在输入卡之上（与机位行块同一处）");
  assert.ok(!/chipPanel\(\{\s*label:\s*t\("扩图"\)/.test(src), "扩图不是 chip 浮层：参考端就是行块");
  assert.ok(src.includes("outpaintRow.hidden") && src.includes("removeRow.hidden"), "行块跟着模式显隐");
  assert.ok(src.includes("teardownOutpaint"), "离开扩图要拆层：原图与画布不能留在舞台上");
  assert.ok(src.includes("mode === \"remove\""), "删除走遮罩这条腿（不是 SAM3 点选）");
});

ok("扩图拖框层：八把手 / 导出补边整图 / 拆层归位三件齐", () => {
  const src = srcOf("../../src/lib/outpaint-canvas.ts");
  assert.ok(src.includes("[\"nw\", \"n\", \"ne\", \"e\", \"se\", \"s\", \"sw\", \"w\"]"), "八把手（参考端同一组）");
  assert.ok(src.includes("neo-gallery-edit-outpaint-handle-"), "手柄类名照参考端不改名");
  assert.ok(src.includes("data-handle"), "按下时认把手");
  assert.ok(src.includes("OUTPAINT_PAD_RGB"), "补边颜色吃常量，不在页面里写死");
  assert.ok(src.includes("exportBlob") && src.includes("destroy"), "导出与拆层都要有");
  assert.ok(src.includes("--op-inv"), "手柄反向缩放：画布缩多小都抓得住");
});

ok("样式：行块与画布各一处定义（手机端覆盖另计），色值只吃 --ns-* token", () => {
  const css = srcOf("../../src/styles.css");
  // 认「基础档那一处」：手机端那一档只压 padding / 宽度，签名行（display: flex 等）只许出现一次
  const baseShapes = [
    [".neo-gallery-edit-outpaint-row", /\.neo-gallery-edit-outpaint-row \{[^}]*display: flex;/g],
    [".neo-gallery-edit-outpaint-canvas", /\.neo-gallery-edit-outpaint-canvas \{[^}]*position: relative;/g],
    [".neo-gallery-edit-outpaint-box", /\.neo-gallery-edit-outpaint-box \{[^}]*inset: 0;/g],
    [".neo-gallery-edit-outpaint-handle", /\.neo-gallery-edit-outpaint-handle \{[^}]*width: 10px;/g],
  ];
  for (const [sel, re] of baseShapes) {
    const hits = (css.match(re) || []).length;
    assert.equal(hits, 1, `${sel} 的基础档定义了 ${hits} 处`);
  }
  for (const pos of ["nw", "n", "ne", "e", "se", "s", "sw", "w"]) {
    assert.ok(css.includes(`.neo-gallery-edit-outpaint-handle-${pos} {`), `少了 ${pos} 把手的定位`);
  }
  const start = css.indexOf("M14 · 编辑页多模式行块");
  assert.ok(start > 0, "样式块要有出处注释（照参考端哪一段搬来的）");
  const block = css.slice(start, start + 4200);
  assert.ok(!/#[0-9a-fA-F]{3,6}/.test(block), "行块与画布的色值要只吃 --ns-* token，浅色档才自动跟上");
  assert.ok(css.includes(".neo-gallery-edit-outpaint-row[hidden] { display: none; }"), "行块收起要真收起");
});

ok("后端契约：caps 带 loras 表，前端类型跟着有这一键", () => {
  const py = srcOf("../../../app/neostudio/caps.py");
  assert.ok(py.includes("LORA_PRESETS") && py.includes("def probe_loras"), "LoRA 探测表要在后端");
  assert.ok(py.includes("\"loras\": loras"), "能力表要下发 loras");
  const ts = srcOf("../../src/engine.ts");
  assert.ok(ts.includes("loras?: Record<string, CapsLora>"), "前端 Caps 类型要认这一键（旧版后端缺键按空表）");
});
/* ---------------- LoRA 钉家族吃的是引擎签名（本机 krea2 两位都真那一发） ---------------- */

/** 本机真实形状：krea2 也验收了 lora + edit_multi_ref（M14-P3 的注入），三发 LoRA 文件是 qwen21 的 */
const MACHINE = (family) => ({
  ...CAPS,
  image_families: {
    krea2: { id: "krea2", display: "Krea2 Turbo", media: "image", caps: { t2i: true, edit_multi_ref: true, negative_cfg: false, lora: true } },
    qwen21: CAPS.image_families.qwen21,
  },
  loras: Object.fromEntries(Object.entries(CAPS.loras).map(([k, v]) => [k, { ...v, family }])),
});

ok("LoRA 三发钉的是这颗 LoRA 真正属于的那一家：krea2 两位都真也不钉它", () => {
  const caps = MACHINE("qwen21");
  assert.equal(loraFamilyFor(caps), "qwen21", "签名钉死 qwen21；按能力位挑第一家会落到排在前面的 krea2（旧写法）");
  for (const mode of ["outpaint", "head_swap", "body_swap"]) {
    assert.equal(familyForMode(caps, mode, "krea2"), "qwen21", `${mode} 钉在 LoRA 那一家`);
  }
  assert.equal(familyForMode(caps, "local", "krea2"), "krea2", "非 LoRA 发跟着用户在模型面板挑的那一家走");
  assert.equal(modeAvailable(EDIT_MODES.find((m) => m.id === "outpaint"), caps, "krea2"), true,
    "扩图按钉死那一家判：面板上挑了 krea2 也出控件（切模式把家族钉过去，参考端切技能同一条线）");
  assert.deepEqual(loraForMode(caps, "outpaint", "krea2"), [{ path: CAPS.loras.outpaint.abs_path, strength: 1 }],
    "钉到 qwen21 就挂扩图那颗 LoRA，不挂 krea2 面板里挑的");
});

ok("没有签名就没有这条根据：旧版后端缺 family / 引擎认不出 / 报的家族不在表里，一律落回能力位", () => {
  assert.equal(loraFamilyFor(MACHINE(undefined)), "krea2", "旧版 caps 不带 family：按能力位挑第一家，不崩不空");
  assert.equal(loraFamilyFor(MACHINE("")), "krea2", "引擎签名零命中：同样落回能力位，不猜一家");
  assert.equal(loraFamilyFor(MACHINE("sd15")), "krea2", "签名报的家族不在能力表里：不算这条根据");
});

ok("签名从后端透到闸门：caps 的 LoRA 行带 family，前端类型与闸门函数都认这一键", () => {
  const py = srcOf("../../../app/neostudio/caps.py");
  assert.ok(py.includes("def engine_lora_family"), "后端要有问引擎 LoRA 签名那一发（registry.lora_family）");
  assert.ok(py.includes("from neolab.engine import registry"), "签名吃引擎，后端不自己写族名");
  assert.ok(py.includes('"family": engine_lora_family('), "探测行要带 family");
  const ts = srcOf("../../src/engine.ts");
  assert.ok(/export interface CapsLora \{[^}]*family\?: string/.test(ts), "前端 CapsLora 要认 family（旧版后端缺键按空串）");
  const lib = srcOf("../../src/lib/edit-modes.ts");
  assert.ok(/loraFamilyFor\(caps: Caps, mode\?: EditMode\)/.test(lib), "闸门按模式要拿到那一发的 LoRA 签名");
  assert.ok(lib.includes("caps.loras?.[id]?.family"), "闸门吃 caps 的 family，不在前端写死家族名");
});



console.log(`\nM14 判据：${n} 条全过`);

