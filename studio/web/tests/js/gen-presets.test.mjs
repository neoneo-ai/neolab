/**
 * 加速预设（一键设置）判据：lib/gen-presets.ts 的可用性 / 候选 / 步数窗口三件 +
 * gen-memory 白名单收 preset 一键。
 *
 * 钉的是「不摆引擎要拒的组合」：预设可用性全部由 manifest 声明 × 本机候选判 ——
 * 家族没声明的角色 / 调度器档不摆；本机没候选禁用并说破原因；清单没到手先禁用说「扫描中」。
 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import {
  GEN_PRESETS, resolveRoleModel, presetOptionOf, presetSteps, presetPanelShows,
} from "../../.tmp-m7/lib/gen-presets.js";
import { sanitizeGenSeed } from "../../.tmp-m7/lib/gen-memory.js";

let n = 0;
const ok = (label, fn) => { fn(); n += 1; console.log(`  ok  ${label}`); };

const defOf = (id) => GEN_PRESETS.find((d) => d.id === id);

/** H3 形状的一家：adapter / vdn_stage 两个加速角色 + 配对调度器词表 + tea 档 */
const H3 = {
  roles: [
    { role: "dit", required: true, default: "d.safetensors", quant_ok: [] },
    { role: "te", required: true, default: "te.safetensors", quant_ok: [] },
    { role: "adapter", required: false, default: "", quant_ok: [] },
    { role: "vdn_stage", required: false, default: "", quant_ok: [] },
  ],
  sampling: {
    kernels: ["euler", "er_sde"],
    schedulers: ["simple", "pi_flow", "beta"],
    steps_by_scheduler: { pi_flow: [2, 4], beta: [8] },
    default_steps: 8,
    default_lora: "loras/MMH3/pika_h3_flex_fl2va_v1_bf16.safetensors",
  },
  step_cache_modes: ["off", "tea"],
};

const row = (o) => ({
  name: "", path: "", role: "", dir: "", family: "", engine_family: "",
  supported: true, size_gb: 0, mtime_ms: 0, quant: "plain", quant_form: "",
  adapter_variant: "", tags: [], ...o,
});

const ADAPTER = row({ name: "pi_h3_4step.safetensors", path: "F:/models/loras/pi_h3_4step.safetensors", role: "adapter", dir: "loras", engine_family: "minimax_h3", family: "minimax_h3" });
const STAGE = row({ name: "vdn_stage_h3", path: "F:/models/vdn/vdn_stage_h3", role: "vdn_stage", dir: "vdn", engine_family: "n/a", family: "未分类" });
const PIKA = row({ name: "pika_h3_flex_fl2va_v1_bf16.safetensors", path: "F:/models/loras/MMH3/pika_h3_flex_fl2va_v1_bf16.safetensors", role: "lora", dir: "loras/MMH3", engine_family: "minimax_h3", family: "minimax_h3" });
const ROWS = [ADAPTER, STAGE, PIKA];

function main() {
  /* ---------- 1. 定义层：三套预设各自要什么、清什么 ---------- */
  ok("定义层：VDN 要 vdn_stage、清 adapter 与 LoRA、钉 er_sde/beta、仅 t2va", () => {
    const d = defOf("vdn");
    assert.deepEqual(d.roles, ["vdn_stage"]);
    assert.deepEqual(d.clears, ["adapter", "lora"]);
    assert.equal(d.sampler, "er_sde");
    assert.equal(d.scheduler, "beta");
    assert.equal(d.stepsFromWindow, true);
    assert.equal(d.t2vaOnly, true);
  });
  ok("定义层：Pi 要 adapter、清 vdn_stage 与 LoRA、钉 pi_flow", () => {
    const d = defOf("pi");
    assert.deepEqual(d.roles, ["adapter"]);
    assert.deepEqual(d.clears, ["vdn_stage", "lora"]);
    assert.equal(d.scheduler, "pi_flow");
    assert.equal(d.t2vaOnly, undefined);
  });
  ok("定义层：Pika = 出厂配对（默认 LoRA + 出厂步数 + euler 第一档；清 adapter / VDN / LoRA）", () => {
    const d = defOf("pika");
    assert.deepEqual(d.roles, []);
    assert.deepEqual(d.clears, ["adapter", "vdn_stage", "lora"]);
    assert.equal(d.samplerFirst, true);
    assert.equal(d.factorySteps, true);
    assert.equal(d.defaultLora, true);
  });
  ok("定义层：TeaCache 不要权重、不清角色（纯参数档）；钉步间缓存 tea 档", () => {
    const d = defOf("tea");
    assert.deepEqual(d.roles, []);
    assert.deepEqual(d.clears, []);
    assert.equal(d.scheduler, undefined);
    assert.equal(d.stepCache, "tea");
  });

  /* ---------- 2. 可用性：manifest 声明 × 本机候选 ---------- */
  ok("面板显隐：基线全摆；VDN 只摆 VDN 行（LoRA 块收——引擎拒 LoRA+VDN）；Pi 收 LoRA 块（与蒸馏档互斥）；Tea / Pika 的 LoRA 块照旧", () => {
    assert.deepEqual(presetPanelShows(undefined), { adapter: true, vdn: true, plato: true, lora: true, chrome: true });
    assert.deepEqual(presetPanelShows(defOf("vdn")), { adapter: false, vdn: true, plato: false, lora: false, chrome: false });
    const p = presetPanelShows(defOf("pi"));
    assert.equal(p.adapter, true);
    assert.equal(p.vdn, false);
    assert.equal(p.lora, false, "Pi 清 LoRA（pika 那颗不钉回来）：块收掉，不然留着就是引擎未验收的组合");
    assert.equal(p.chrome, false);
    const k = presetPanelShows(defOf("pika"));
    assert.equal(k.lora, true);
    assert.equal(k.adapter, false);
    const c = presetPanelShows(defOf("tea"));
    assert.deepEqual(c, { adapter: false, vdn: false, plato: false, lora: true, chrome: false }, "TeaCache 不碰 LoRA：块照旧摆");
  });
  ok("可用性：H3 形状四套全可用（角色声明 + 候选在 + 词表声明 + 出厂 LoRA 候选在），且无 pendingWeight", () => {
    for (const id of ["vdn", "pi", "tea", "pika"]) {
      const av = presetOptionOf(defOf(id), H3, ROWS, true, "minimax_h3");
      assert.equal(av.disabled, false, `${id} 应可用：${av.reason}`);
      assert.equal(av.pendingWeight, false, `${id} 候选都在：不该标 pendingWeight`);
    }
  });
  ok("可用性：家族没声明角色 → 禁用并说破", () => {
    const fam = { ...H3, roles: [{ role: "dit" }] };
    const av = presetOptionOf(defOf("vdn"), fam, ROWS, true, "minimax_h3");
    assert.equal(av.disabled, true);
    assert.equal(av.reason, "这一家没有声明这个角色");
  });
  ok("可用性：本机没角色候选（清单到手）→ 不禁用，标 pendingWeight（缺口流取来后再钉）", () => {
    const av = presetOptionOf(defOf("pi"), H3, [], true, "minimax_h3");
    assert.equal(av.disabled, false, "缺候选不禁用：角色留空，缺口流报缺并下载");
    assert.equal(av.pendingWeight, true);
  });
  ok("可用性：adapter 候选过引擎签名闸（别家的 adapter 不算）→ pendingWeight", () => {
    const other = row({ ...ADAPTER, engine_family: "z_image", family: "z_image" });
    const av = presetOptionOf(defOf("pi"), H3, [other], true, "minimax_h3");
    assert.equal(av.disabled, false);
    assert.equal(av.pendingWeight, true, "别家 adapter 不算候选：标 pendingWeight，不禁用");
  });
  ok("可用性：家族没声明出厂默认 LoRA → pika 禁用说破；本机没那一发候选 → 不禁用标 pendingWeight", () => {
    const noDl = { ...H3, sampling: { ...H3.sampling, default_lora: "" } };
    const a = presetOptionOf(defOf("pika"), noDl, ROWS, true, "minimax_h3");
    assert.equal(a.disabled, true);
    assert.equal(a.reason, "这一家没有声明出厂默认 LoRA");
    const b = presetOptionOf(defOf("pika"), H3, [ADAPTER, STAGE], true, "minimax_h3");
    assert.equal(b.disabled, false, "缺 LoRA 候选不禁用：行留空，缺口流取来后再钉");
    assert.equal(b.pendingWeight, true);
  });
  ok("可用性：清单没到手 → 要权重的预设先禁用说「扫描中」，纯参数档照可用", () => {
    const vdn = presetOptionOf(defOf("vdn"), H3, [], false, "minimax_h3");
    assert.equal(vdn.disabled, true);
    assert.equal(vdn.reason, "模型列表扫描中…");
    const tea = presetOptionOf(defOf("tea"), H3, [], false, "minimax_h3");
    assert.equal(tea.disabled, false);
  });
  ok("可用性：调度器不在 steps_by_scheduler 词表 → 禁用", () => {
    const fam = { ...H3, sampling: { ...H3.sampling, steps_by_scheduler: { pi_flow: [2, 4] } } };
    const av = presetOptionOf(defOf("vdn"), fam, ROWS, true, "minimax_h3");
    assert.equal(av.disabled, true);
    assert.equal(av.reason, "这一家没有声明这个调度器档");
  });
  ok("可用性：采样核不在家族 kernels → 禁用", () => {
    const fam = { ...H3, sampling: { ...H3.sampling, kernels: ["euler"] } };
    const av = presetOptionOf(defOf("vdn"), fam, ROWS, true, "minimax_h3");
    assert.equal(av.disabled, true);
    assert.equal(av.reason, "这一家没有声明这个采样核");
  });
  ok("可用性：家族不支持步间缓存 → tea 禁用", () => {
    const fam = { ...H3, step_cache_modes: ["off"] };
    const av = presetOptionOf(defOf("tea"), fam, ROWS, true, "minimax_h3");
    assert.equal(av.disabled, true);
    assert.equal(av.reason, "这一家不支持步间缓存");
  });

  /* ---------- 3. 候选解析与步数窗口 ---------- */
  ok("候选：vdn_stage 目录行直取（目录角色不过签名闸）", () => {
    assert.equal(resolveRoleModel("vdn_stage", "minimax_h3", ROWS), "vdn_stage_h3");
  });
  ok("候选：adapter 只取本家那一发", () => {
    const other = row({ ...ADAPTER, name: "other.safetensors", engine_family: "z_image", family: "z_image" });
    assert.equal(resolveRoleModel("adapter", "minimax_h3", [other, ADAPTER]), "pi_h3_4step.safetensors");
    assert.equal(resolveRoleModel("adapter", "minimax_h3", [other]), "");
  });
  ok("步数：窗口内取最大一档（pi 2/4 → 4；VDN 只收 8）", () => {
    assert.equal(presetSteps(defOf("pi"), H3), 4);
    assert.equal(presetSteps(defOf("vdn"), H3), 8);
    assert.equal(presetSteps(defOf("tea"), H3), undefined);
  });
  ok("步数：窗口没声明 → undefined（落家族出厂步数）", () => {
    const fam = { ...H3, sampling: { ...H3.sampling, steps_by_scheduler: {} } };
    assert.equal(presetSteps(defOf("pi"), fam), undefined);
  });

  /* ---------- 4. 白名单：preset 一键收得进存档 ---------- */
  ok("gen-memory：preset 是字符串键，认不出的键整颗丢", () => {
    const seed = sanitizeGenSeed({ preset: "vdn", junk: "x" });
    assert.equal(seed.preset, "vdn");
    assert.equal(seed.junk, undefined);
    assert.equal(sanitizeGenSeed({ preset: "" }).preset, undefined, "空档不落（与「没存过」同一回事）");
  });

  console.log(`gen-presets: ok（${n} 项判据）`);
}

main();