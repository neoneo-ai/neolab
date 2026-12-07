/**
 * M24 开机向导判据（P1）：探针尺寸 / 家族回退 / 批量集合 / 轮询转发 + 页面契约。
 *
 * 钉的是 `web/src/lib/wizard.ts`（判据层）+ `web/src/views/wizard.ts` 的接线：
 *   1) 探针尺寸必须同时被 align 与 spatial_down×patch 整除（引擎 grid() 同一判法），
 *      且不低于 PROBE_FLOOR —— 32px 的图潜变量只有 2×2 格，一次前向什么都测不出来；
 *   2) 家族回退：manifest 认不得的 id 给空串（向导显示「未选」），不瞎猜；
 *   3) batchIdsOf ≡ batchItems（同一判据：缺的 + 有精确源 + 不在跑/在队/校验中），
 *      向导不许另立第二份「什么算能批」；
 *   4) shouldPollHub ≡ shouldPoll、batchBusyOf ≡ batchBusy：判据只有一份；
 *   5) 页面契约：向导只做编排 —— 缺口走 engine.modelGaps()、取件走 hub/start_batch、
 *      就绪走 /engine/session/load，不自己拼下载地址（VIEW 里不许出现 http(s)://）；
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
const VIEW = srcOf("../../src/views/wizard.ts");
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

/* ---------- 5. 页面契约：向导只编排，不拼下载地址 ---------- */
ok("VIEW 里不出现 http(s):// 直链：取件全走 hub/start_batch", () => {
  assert.ok(!/https?:\/\//.test(VIEW), "向导不许自己拼下载地址");
});
ok("缺口 / 取件 / 装载都走 engine 现成方法", () => {
  assert.ok(/engine\.modelGaps\(\)/.test(VIEW));
  assert.ok(/engine\.modelHubStartBatch\(/.test(VIEW));
  assert.ok(/engine\.sessionLoad\(/.test(VIEW));
  assert.ok(/engine\.modelHubState\(\)/.test(VIEW));
});
ok("探针错误码原样上屏：errorBox 收 code，不翻译", () => {
  assert.ok(/errorBox\(probe\.code, probe\.message\)/.test(VIEW), "探针失败要把引擎错误码原样摆出来");
  assert.ok(/model_required/.test(VIEW) || /错误码原样上屏/.test(VIEW), "文档里要写明错误码不翻译");
});
ok("取件轮询只在 shouldPollHub 为真时开表，落定停表", () => {
  assert.ok(/shouldPollHub\(hubState\)/.test(VIEW), "轮询开关必须走 shouldPollHub");
  assert.ok(/setInterval\(/.test(VIEW) && /clearInterval\(/.test(VIEW), "轮询要能停");
  assert.ok(/neo:page-leave/.test(VIEW), "离开页面要清轮询与作业流");
});
ok("预装载 models 取家族出厂档，不替用户挑权重", () => {
  assert.ok(/roles/.test(VIEW) && /\.default/.test(VIEW), "models 必须来自 manifest.families[].roles[].default");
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

console.log(`m24-wizard: ${n} passed`);