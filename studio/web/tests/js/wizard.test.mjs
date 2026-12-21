/**
 * 向导判据（P1）：探针尺寸 / 家族回退 / 批量集合 / 轮询转发 + 接线契约。
 *
 * 2026-12-19 起开机向导页并入生成预设引导页（views/wizard.ts 删除）：编排契约改钉
 * `web/src/lib/preset-guide.ts`（缺口 / 取件 / 试装载都在引导页里），判据层
 * `web/src/lib/wizard.ts` 不动（探针尺寸 / 批量集合 / 轮询转发仍是同一份）：
 *   1) 探针尺寸必须同时被 align 与 spatial_down×patch 整除（引擎 grid() 同一判法），
 *      且不低于 PROBE_FLOOR —— 32px 的图潜变量只有 2×2 格，一次前向什么都测不出来；
 *   2) 家族回退：manifest 认不得的 id 给空串（显示「未选」），不瞎猜；
 *   3) batchIdsOf ≡ batchItems（同一判据：缺的 + 有精确源 + 不在跑/在队/校验中）；
 *   4) shouldPollHub ≡ shouldPoll、batchBusyOf ≡ batchBusy：判据只有一份；
 *   5) 接线契约：引导页只做编排 —— 缺口走 engine.modelGaps()、取件走 hub/start_batch、
 *      试装载走 /engine/session/load，不自己拼下载地址（GUIDE 里不许出现 http(s)://）；
 *   6) 探针错误码原样上屏（model_required 等），不翻译、不吞。
 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { PROBE_FLOOR, batchIdsOf, familyOf, probeSizeOf } from "../../.tmp-m7/lib/wizard.js";
import { batchItems, shouldPoll } from "../../.tmp-m7/lib/model-hub.js";

let n = 0;
const ok = (label, fn) => { fn(); n += 1; console.log(`  ok  ${label}`); };
const srcOf = (rel) => readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8");
const WIZARD = srcOf("../../src/lib/wizard.ts");
const GUIDE = srcOf("../../src/lib/preset-guide.ts");
const ENGINE = srcOf("../../src/engine.ts");

const dl = (over) => ({
  item_id: "krea2/vae", source: "modelscope", repo: "Comfy-Org/Krea-2",
  path: "vae/qwen_image_vae.safetensors", filename: "qwen_image_vae.safetensors",
  category: "vae", dest_rel: "vae/qwen_image_vae.safetensors",
  total: 1000, done: 250, speed: 125, state: "running",
  error: "", code: "", note: "", started: 0, updated: 0, pct: 25, eta_s: 6,
  ...over,
});
const stateOf = (over) => ({
  success: true, model_root: "F:/models",
  settings: { source: "modelscope", hf_endpoint: "https://huggingface.co", hf_token: "",
              ms_token: "", timeout_total: 3600, sock_read: 180 },
  sources: ["modelscope", "huggingface"], active: null, queue: [], history: [],
  ...over,
});
const gapItem = (over) => ({
  id: "krea2/vae", family: "krea2", role: "vae", kind: "vae", group: "core", required: true,
  category: "vae", files: ["qwen_image_vae.safetensors"], alt_files: ["Krea2-HD-vae.safetensors"],
  size_gb: 0.25, vram_gb: 1, note: "", present: false, found: null, engine_family_ready: true,
  sources: [{ source: "modelscope", repo: "Comfy-Org/Krea-2", path: "vae/qwen_image_vae.safetensors" },
            { source: "huggingface", repo: "Comfy-Org/Krea-2", path: "vae/qwen_image_vae.safetensors" }],
  ...over,
});
const BROWSE_ITEM = gapItem({
  id: "qwen21/dit", role: "dit", kind: "main", category: "diffusion_models/QwenImage2.1",
  files: ["qwen_image_2.1_int8_convrot.safetensors"], alt_files: ["qwen_image_2.1_bf16.safetensors"],
  sources: [{ source: "modelscope", repo: "Comfy-Org/Qwen-Image_ComfyUI", path: "" },
            { source: "huggingface", repo: "Comfy-Org/Qwen-Image_ComfyUI", path: "" }],
});
const gapsOf = (items, over) => ({
  success: true, model_root: "F:/models",
  missing_total: items.filter((i) => !i.present).length,
  required_missing: items.filter((i) => !i.present && i.required).length,
  missing_gb: items.filter((i) => !i.present).reduce((a, i) => a + (i.size_gb || 0), 0),
  families: [], items, notes: [], ...over,
});
const fam = (over) => ({
  display: "Krea2", roles: [{ role: "vae", default: "qwen_image_vae.safetensors" }],
  latent: { align: 32, patch: 2, spatial_down: 16 }, ...over,
});
const manifestOf = (families) => ({ families });

console.log("m24-wizard");

/* ---------- 1. 探针尺寸：对齐判据与引擎 grid() 同一份 ---------- */
ok("探针尺寸同时被 align 与 spatial_down×patch 整除", () => {
  const spec = fam({ latent: { align: 32, patch: 2, spatial_down: 16 } });
  const { width, height } = probeSizeOf(spec);
  const unit = Math.max(32, 16 * 2);            // 32
  assert.equal(width % unit, 0, `${width}`);
  assert.equal(height % unit, 0, `${height}`);
  assert.equal(width, height, "方形探针");
});
ok("PROBE_FLOOR 兜底：再小的潜格也不会给出 32px 探针", () => {
  assert.ok(PROBE_FLOOR >= 512, `${PROBE_FLOOR}`);
  const tiny = fam({ latent: { align: 8, patch: 1, spatial_down: 4 } });
  const { width } = probeSizeOf(tiny);
  assert.ok(width >= PROBE_FLOOR, `${width}`);
  assert.equal(width % Math.max(8, 4), 0);
});
ok("latent 缺失 / 畸形给安全默认（32 / 16），不炸", () => {
  const a = probeSizeOf(null);
  assert.ok(a.width >= PROBE_FLOOR && a.width % 32 === 0);
  const b = probeSizeOf({ display: "x", roles: [], latent: undefined });
  assert.ok(b.width >= PROBE_FLOOR);
  const c = probeSizeOf(fam({ latent: { align: "bad", patch: null, spatial_down: "x" } }));
  assert.ok(c.width >= PROBE_FLOOR && c.width % 32 === 0);
});

/* ---------- 2. 家族回退：认不得的给空串 ---------- */
ok("familyOf：manifest 认得的给 id，认不得 / 空给空串", () => {
  const m = manifestOf({ krea2: fam({}), qwen21: fam({}) });
  assert.equal(familyOf("krea2", m), "krea2");
  assert.equal(familyOf("qwen21", m), "qwen21");
  assert.equal(familyOf("nope", m), "");
  assert.equal(familyOf("", m), "");
  assert.equal(familyOf("krea2", null), "");
});

/* ---------- 3. batchIdsOf ≡ batchItems（同一判据） ---------- */
ok("batchIdsOf 与 batchItems 同集合：缺的 + 有精确源 + 不在跑/在队/校验中", () => {
  const items = [
    gapItem({ id: "a", present: false }),
    gapItem({ id: "b", present: false }),
    gapItem({ id: "c", present: true }),
    BROWSE_ITEM,
  ];
  const gaps = gapsOf(items);
  const hub = stateOf({ active: dl({ item_id: "a", state: "running" }), queue: [dl({ item_id: "b", state: "queued" })] });
  const fromHub = batchItems(gaps, hub).map((i) => i.id).sort();
  const fromWizard = batchIdsOf(gaps, hub).sort();
  assert.deepEqual(fromWizard, fromHub);
  // a 在 active（running）、b 在 queue（queued）都被扣掉；c 是 present、browse 进不了批量 → 空
  assert.deepEqual(fromWizard, [], "在跑 / 在队 / present / 整仓浏览都不进批量");
  // 无 hub 状态：a/b 都该进（present 与 browse 仍被扣）
  assert.deepEqual(batchIdsOf(gaps, null).sort(), ["a", "b"]);
});
ok("batchIdsOf：整仓浏览条目（path 空）进不了批量", () => {
  const gaps = gapsOf([BROWSE_ITEM]);
  assert.deepEqual(batchIdsOf(gaps, null), []);
});
ok("batchIdsOf：null gaps 给空数组，不炸", () => {
  assert.deepEqual(batchIdsOf(null, null), []);
});

/* ---------- 4. 判据转发：shouldPollHub ≡ shouldPoll、batchBusyOf ≡ batchBusy ---------- */
ok("向导转发 model-hub 判据，不另写一份", () => {
  assert.ok(/shouldPollHub\s*=\s*shouldPoll/.test(WIZARD), "shouldPollHub 必须直接转发 shouldPoll");
  assert.ok(/batchBusyOf\s*=\s*batchBusy/.test(WIZARD), "batchBusyOf 必须直接转发 batchBusy");
  assert.ok(!/export function shouldPollHub/.test(WIZARD), "不许另立函数实现");
});

/* ---------- 5. 接线契约：引导页只编排，不拼下载地址 ---------- */
ok("GUIDE 里不出现 http(s):// 直链：取件全走 hub/start_batch", () => {
  assert.ok(!/https?:\/\//.test(GUIDE), "引导页不许自己拼下载地址");
});
ok("缺口 / 取件 / 装载都走 engine 现成方法", () => {
  assert.ok(/engine\.modelGaps\(\)/.test(GUIDE));
  assert.ok(/engine\.modelHubStartBatch\(/.test(GUIDE));
  assert.ok(/engine\.sessionLoad\(/.test(GUIDE));
  assert.ok(/engine\.modelHubState\(\)/.test(GUIDE));
});
ok("探针错误码原样上屏，不翻译", () => {
  assert.ok(/错误码原样上屏/.test(GUIDE), "试装载失败要把引擎错误码原样摆出来");
});
ok("取件轮询只在 shouldPollHub 为真时开表，落定停表", () => {
  assert.ok(/shouldPollHub\(hubState\)/.test(GUIDE), "轮询开关必须走 shouldPollHub");
  assert.ok(/setInterval\(/.test(GUIDE) && /clearInterval\(/.test(GUIDE), "轮询要能停");
  assert.ok(/neo:page-leave/.test(GUIDE), "离开页面要清轮询与作业流");
});
ok("轮询里 done_count 变大：缺口清单重扫 + 模型库作废重扫，落位的件翻成「本机有」", () => {
  assert.ok(/done_count/.test(GUIDE), "done_count 是落位信号，轮询必须认它");
  assert.ok(/invalidateModelLibrary\(\)/.test(GUIDE), "落位后共用模型库要作废重扫");
  assert.ok(/rowsPromise = freshRows\(\)/.test(GUIDE), "实扫候选要重读，不许停在旧清单");
  assert.ok(/engine\.modelGaps\(\)\.then\(\(g\) => \{ gaps = g/.test(GUIDE), "缺口清单要在轮询里重扫（loadSide 只读一回，落位后不许停在旧缺口）");
});
ok("候选去重拿出厂档打底：自动档与可选同一条仅摆一条，未下载也合并", () => {
  assert.ok(/new Set<string>\(defName \? \[defName\] : \[\]\)/.test(GUIDE),
    "seen 必须拿 defName 打底：出厂件由自动档行代表，候选不重复摆同名件");
  assert.ok(/items\.find\(\(i\) => i\.files\[0\] === defName\)/.test(GUIDE),
    "出厂档那一发的缺口件要点名：自动档行带「缺 + 下载」");
  assert.ok(/item\.files\[0\] === defName\) continue/.test(GUIDE),
    "缺行跳过出厂件：同一条不再另摆一行");
  assert.ok(/stopPropagation/.test(GUIDE), "下载钮内点不触发整行选中（选自动是行本身的活）");
});
ok("总结行体现未下载件：与保存自动开取同一份判据（autoFetchIds 两边共用）", () => {
  assert.ok(/function autoFetchIds\(/.test(GUIDE), "autoFetchIds 是判据唯一一份（总结行与保存动作共用）");
  assert.ok((GUIDE.match(/const ids = autoFetchIds\(rows\)/g) || []).length >= 2,
    "保存动作与总结行都走 autoFetchIds，不许另算");
  assert.ok(/t\("未下载"\)/.test(GUIDE), "总结行摆「未下载」标签");
  assert.ok(/保存时自动下载/.test(GUIDE), "总结行说破：保存时自动下载");
});
ok("保存自动开取按选中的加速方式取件：加速角色只取选中预设要的，出厂 LoRA 跟预设走", () => {
  assert.ok(/accelDef\?\.roles\.includes\(item\.role\)/.test(GUIDE), "加速角色按选中预设的 roles 取（别家的不囤）");
  assert.ok(/\} else if \(item\.role === "lora"\)/.test(GUIDE), "lora 单独按预设判（不再一律取）");
  assert.ok(/accelDef\.clears\.includes\("lora"\)/.test(GUIDE), "清 LoRA 又不钉回来的（VDN / Pi）不取出厂 LoRA");
  assert.ok(/default_lora/.test(GUIDE), "出厂 LoRA 按 sampling.default_lora 对名，只取那一发");
});
ok("默认加速是 VDN：出片家声明 vdn_stage 就用它，不可用退回家族出厂 pika", () => {
  assert.ok(/function wizardDefaultAccel/.test(GUIDE), "引导侧有默认加速判据（wizardDefaultAccel）");
  assert.ok(/kind === "video" && .*\.some\(\(r\) => r\.role === "vdn_stage"\)/.test(GUIDE),
    "出片家声明 vdn_stage → VDN");
  assert.ok(/return "vdn"/.test(GUIDE), "可用就回 vdn");
  assert.ok(/wizardDefaultAccel\(seedIn\)/.test(GUIDE), "起手加速档走 wizardDefaultAccel（seed 加速档优先）");
});
ok("加速缺口自报盖选中预设的角色 + 出厂默认 LoRA：缺的都给下载口", () => {
  assert.ok(/curDef\.defaultLora/.test(GUIDE), "出厂 LoRA（pika / two_pass）也报");
  assert.ok(/dlNeed|dlBase/.test(GUIDE), "按 sampling.default_lora 对名");
  assert.ok(/item\.role === "lora"/.test(GUIDE), "lora 缺口件报出来");
  assert.ok(/item\.local_only\) return false/.test(GUIDE), "plato 的 plato_key（local_only、无下载源）不碰");
});
ok("缺口自报逐件给下载钮：缺哪件点哪件下，不只靠底下一键补缺", () => {
  assert.ok(/row\.appendChild\(button\(t\("下载"\)/.test(GUIDE), "缺行摆逐件「下载」钮（modelHubStart 单件）");
  assert.ok(/text: t\("下载中"\)/.test(GUIDE), "在跑 / 在队的摆「下载中」不摆钮");
  assert.ok(/!item\.local_only && item\.sources\.length/.test(GUIDE), "local_only / 无源不摆钮");
});
ok("落位自动钉：选中加速预设缺的角色 / 出厂 LoRA 用向导新清单直接钉回", () => {
  assert.ok(/chips\.model\.setRole\(role, name\)/.test(GUIDE), "角色权重走 setRole 钉（VDN vdn_stage / Pi adapter）");
  assert.ok(/chips\.model\.applySeed\(\{ loras/.test(GUIDE), "出厂 LoRA 走 applySeed 钉（pika）");
  assert.ok(/resolveRoleModel\(role, family, rows\)/.test(GUIDE), "走向导新清单（不是生成面板的旧 ditRows）");
});
ok("保存留在本页并触发下载：不再跳回生成页，「存好并用」钮去掉", () => {
  assert.ok(!/leave\(apply/.test(GUIDE), "doSave 不再带 ?use= 跳回生成页");
  assert.ok(/const queued = await autoFetchAfterSave\(\)/.test(GUIDE), "存完把缺的排进下载（autoFetchAfterSave）");
  assert.ok(!/button\(t\("存好并用"\)/.test(GUIDE), "「存好并用」钮去掉，只剩「保存」");
  assert.ok(/saveBtn\.disabled = busy/.test(GUIDE), "保存钮 busy 时禁用防连点");
});
ok("试装载 models 取家族出厂档，不替用户挑权重", () => {
  assert.ok(/roles/.test(GUIDE) && /\.default/.test(GUIDE), "models 必须来自 manifest.families[].roles[].default");
});

/* ---------- 6. 源码契约：lib/wizard.ts 的公式与注释 ---------- */
ok("probeSizeOf 公式：unit = max(align, down×patch)，side 对齐到 unit 且 ≥ PROBE_FLOOR", () => {
  assert.ok(/Math\.max\(align, down \* patch\)/.test(WIZARD), "unit 取两轴较大者");
  assert.ok(/Math\.ceil\(PROBE_FLOOR \/ unit\) \* unit/.test(WIZARD), "side 向上对齐");
  assert.ok(/Math\.max\(PROBE_FLOOR/.test(WIZARD), "PROBE_FLOOR 兜底");
});
ok("batchIdsOf 转发 batchItems，不另立判据", () => {
  assert.ok(/batchItems\(gaps/.test(WIZARD), "必须调用 batchItems");
  assert.ok(!/function batchIdsOf[\s\S]*missingItems/.test(WIZARD), "不许自己再写 missingItems 过滤");
});
ok("engine.ts 有 sessionLoad 预装载代理（/engine/session/load）", () => {
  assert.ok(/sessionLoad/.test(ENGINE) && /engine\/session\/load/.test(ENGINE), "探针必须走 /engine/session/load");
});

console.log(`wizard: ${n} passed`);