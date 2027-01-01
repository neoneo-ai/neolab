/**
 * 监控页判据：`lib/monitor-view.ts` 的纯逻辑 + 接线护栏。
 *
 * 钉的四件事：
 *   1) 逐卡聚合口径（sum / mean / max）与「有一张卡报不出就不给汇总」；
 *   2) spark 几何 = Strata `lib/monitor-chart.ts` 那副尺子（100×32、y=30−v/top×26、缺口断开）；
 *   3) 读不到就是 null 的整条链：驻留 / 分阶段 / 步速 / 作业表 / 摘要，任一格不编数；
 *   4) 接线：注册表点了名、main.ts 挂了 renderer、页面不可见不采、离开页面停表、阈值只有一份。
 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import {
  GPU_TEMP_CRIT_C, GPU_TEMP_WARN_C, MONITOR_SAMPLES, STAGE_MIN_SECONDS, aggregate, enginePhase,
  featureRows, featureStateTone, featureTierLabel,
  jobRows, jobSpeed, mergeStepBars,
  numberOf, phaseSeconds, procRows, providerChangeRows, pushSample, ratioLevel, residentRows,
  residencyLogRows, residencyText, sampleOf, seriesOf,
  snapshotText,
  sourceLabel,
  sparkPaths, stageBars, stageFloor, stepSeries, tempLevel, timingLogPath, timingSpans,
  yieldFact,
} from "../../.tmp-m7/lib/monitor-view.js";
import { EN } from "../../.tmp-m7/lib/i18n-en.js";
import { resolveSettingsTab, SETTINGS_TABS } from "../../.tmp-m7/lib/settings-view.js";

let n = 0;
const ok = (label, fn) => { fn(); n += 1; console.log(`  ok  ${label}`); };
const srcOf = (rel) => readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8");

const GPU = {
  index: 0, name: "NVIDIA GeForce RTX 5090 D v2",
  mem_used_mb: 2048, mem_total_mb: 24576, util_pct: 40, mem_util_pct: 12,
  temp_c: 55, power_w: 210.5, power_limit_w: 575, fan_pct: 0, clock_mhz: 2100,
  pcie_gen: 5, pcie_gen_max: 5, pcie_width: 8, pcie_width_max: 16,
};
const ENGINE_METRICS = {
  mean_step_seconds: 0.383, peak_bytes: 20557530112,
  stage_seconds: { dit_load: 17.756, condition_load: 16.541, condition: 1.99,
                   step0: 4.75, sampling: 0.091, decode: 0.286 },
  spans: [{ name: "load.dit_load", seconds: 17.757 },
          { name: "load.condition_load", seconds: 16.541 },
          { name: "condition", seconds: 1.99 },
          { name: "sampling", seconds: 0.82 },
          { name: "decode", seconds: 0.286 }],
};
const JOB = {
  id: "j1", request: {}, status: "succeeded", stage: "done", step: 9, steps: 9,
  family: "z_image", kind: "image",
  created: 1_760_000_000, started: 1_760_000_010, finished: 1_760_000_020,
  artifacts: [], code: null, error: null,
  metrics: {
    mean_step_seconds: 0.37,
    step_seconds: [0.5, 0.4, 0.37, 0],
    stage_seconds: { load: 0.1, condition: 0.3, denoise: 3.4, decode: 1.1 },
    peak_bytes: 14_000_000_000,
  },
};

async function main() {
  /* ---------- 1. 数字归一：读不到 ≠ 0 ---------- */
  ok("numberOf：null / 空串 / [N/A] / 非数一律 null，0 是有效读数", () => {
    assert.equal(numberOf(null), null);
    assert.equal(numberOf(undefined), null);
    assert.equal(numberOf(""), null);
    assert.equal(numberOf("  "), null);
    assert.equal(numberOf("[N/A]"), null);
    assert.equal(numberOf(Number.NaN), null);
    assert.equal(numberOf(Number.POSITIVE_INFINITY), null);
    assert.equal(numberOf(true), null);
    assert.equal(numberOf(0), 0);
    assert.equal(numberOf("12.5"), 12.5);
  });

  /* ---------- 2. 多卡聚合：有一张卡报不出就不给汇总 ---------- */
  ok("aggregate：sum / mean / max，缺一卡即 null，空卡表也 null", () => {
    const second = { ...GPU, index: 1, mem_used_mb: 1024, mem_total_mb: 8192, util_pct: 60, temp_c: 61, power_w: 100, clock_mhz: 1900 };
    assert.equal(aggregate([GPU, second], "mem_used_mb", "sum"), 3072);
    assert.equal(aggregate([GPU, second], "util_pct", "mean"), 50);
    assert.equal(aggregate([GPU, second], "temp_c", "max"), 61);
    assert.equal(aggregate([], "temp_c", "max"), null);
    const blind = { ...second, temp_c: null };
    assert.equal(aggregate([GPU, blind], "temp_c", "max"), null, "半份数据不凑数");
  });

  ok("sampleOf：卡表优先，卡表读不出才落服务端那份显存汇总", () => {
    const sample = sampleOf({ source: "nvml", gpus: [GPU], cpu_util_pct: 37.5, cpu_cores: 16, ram_used_mb: 8192, ram_total_mb: 32768, vram_used_mb: 999, vram_total_mb: 1024 }, 1234);
    assert.equal(sample.t, 1234);
    assert.equal(sample.vram_used_mb, 2048, "卡表有值就用卡表（999 是服务端那份汇总）");
    assert.equal(sample.gpu_util_pct, 40);
    assert.equal(sample.cpu_util_pct, 37.5, "CPU 是服务端差分读数，不经多卡聚合");
    assert.equal(sample.ram_used_mb, 8192);
    const fallback = sampleOf({ source: "unavailable", gpus: [], cpu_util_pct: null, cpu_cores: null, ram_used_mb: null, ram_total_mb: null, vram_used_mb: 3072, vram_total_mb: 32768 }, 1);
    assert.equal(fallback.vram_used_mb, 3072);
    assert.equal(fallback.gpu_util_pct, null);
    assert.equal(fallback.cpu_util_pct, null);
    assert.equal(sampleOf(null, 1).vram_used_mb, null);
  });

  ok("pushSample：新的在末尾，最多 60 点；seriesOf 按列取", () => {
    let history = [];
    for (let i = 0; i < MONITOR_SAMPLES + 5; i += 1) {
      history = pushSample(history, { t: i, vram_used_mb: i, gpu_util_pct: null, gpu_temp_c: null, gpu_power_w: null, gpu_clock_mhz: null, ram_used_mb: null });
    }
    assert.equal(history.length, MONITOR_SAMPLES);
    assert.equal(history[history.length - 1].vram_used_mb, MONITOR_SAMPLES + 4);
    assert.deepEqual(seriesOf(history, "vram_used_mb").slice(0, 2), [5, 6]);
    assert.equal(pushSample([], { t: 1, vram_used_mb: null, gpu_util_pct: null, gpu_temp_c: null, gpu_power_w: null, gpu_clock_mhz: null, ram_used_mb: null }, 1).length, 1);
  });

  /* ---------- 3. spark 几何：Strata 那副尺子 ---------- */
  ok("sparkPaths：y = 30 − v/top × 26，面积收到 y=32", () => {
    const { segments, top } = sparkPaths([0, 50], 100);
    assert.equal(top, 100);
    assert.equal(segments.length, 1);
    // cubic bezier: M x0,y0 C cx,y0 cx,y1 x1,y1
    assert.match(segments[0].line, /^M0\.00,30\.00 C50\.00,30\.00 50\.00,17\.00 100\.00,17\.00$/);
    assert.match(segments[0].area, /L100\.00,32L0\.00,32Z$/);
  });

  ok("sparkPaths：null 缺口断开；单点与全空不画；top 有下限", () => {
    const broken = sparkPaths([1, null, 2, 3], 10);
    assert.equal(broken.segments.length, 1, "前一段只有一个点：不画");
    // cubic bezier for segment [2,3]: x=66.67→100, y=24.8→22.2, cx=(66.67+100)/2=83.335→83.33
    assert.match(broken.segments[0].line, /^M66\.67,24\.80 C83\.33,24\.80 83\.33,22\.20 100\.00,22\.20$/);
    assert.equal(sparkPaths([5], 10).segments.length, 0, "单点没有折线");
    assert.deepEqual(sparkPaths([null, null]).segments, []);
    assert.ok(sparkPaths([0, 0]).top > 0, "全 0 也要有个正的 top，不能除零");
  });

  ok("sparkPaths：超过 maximum 的值被压在顶线上", () => {
    const { segments } = sparkPaths([0, 150], 100);
    // cubic bezier: 150% clamped to 100% (y=4)
    assert.match(segments[0].line, /C50\.00,30\.00 50\.00,4\.00 100\.00,4\.00$/, "150% 压在 top 上（y=4）");
  });

  /* ---------- 4. 阈值与分阶段 ---------- */
  ok("ratioLevel：60% / 85% 两档只有一份（吃 tasks-view 的 memLevelClass）", () => {
    assert.equal(ratioLevel(50, 100), "");
    assert.equal(ratioLevel(60, 100), "warn");
    assert.equal(ratioLevel(85, 100), "crit");
    assert.equal(ratioLevel(10, 0), "");
    assert.equal(ratioLevel(null, 100), "");
  });

  ok("tempLevel：80 °C 起 warn、90 °C 起 crit，读不到不变色", () => {
    assert.equal(tempLevel(null), "");
    assert.equal(tempLevel(GPU_TEMP_WARN_C - 1), "");
    assert.equal(tempLevel(GPU_TEMP_WARN_C), "warn");
    assert.equal(tempLevel(GPU_TEMP_CRIT_C), "crit");
  });

  ok("stageBars：占比合 1、0 与坏值滤掉、顺序照引擎写入", () => {
    const bars = stageBars(JOB.metrics);
    assert.deepEqual(bars.map((bar) => bar.stage), ["load", "condition", "denoise", "decode"]);
    const sum = bars.reduce((total, bar) => total + bar.share, 0);
    assert.ok(Math.abs(sum - 1) < 1e-9);
    assert.ok(bars.every((bar) => bar.seconds > 0));
    assert.deepEqual(stageBars(null), []);
    assert.deepEqual(stageBars({ stage_seconds: { load: 0, decode: null } }), []);
  });

  ok("mergeStepBars：step 刻度并成一条采样线（秒数含尾段、明细进 title、占比重算）", () => {
    const bars = [
      { stage: "dit_load", seconds: 7, share: 0 },
      { stage: "step0", seconds: 4, share: 0 },
      { stage: "step5", seconds: 1, share: 0 },
      { stage: "sampling", seconds: 0.5, share: 0 },
      { stage: "decode", seconds: 1, share: 0 },
    ];
    const out = mergeStepBars(bars);
    assert.deepEqual(out.map((bar) => bar.stage), ["dit_load", "sampling", "decode"]);
    assert.equal(out[1].seconds, 5.5, "刻度之和 + 原 sampling 尾段，不双计");
    assert.equal(out[1].title, "step0 4.00s · step5 1.00s");
    const total = out.reduce((sum, bar) => sum + bar.seconds, 0);
    assert.ok(Math.abs(out[1].share - 5.5 / total) < 1e-9);
    // 没有 step 行：原样返回（span 路 / 老账本不碰）
    const plain = [{ stage: "load", seconds: 1, share: 1 }];
    assert.equal(mergeStepBars(plain), plain);
  });

  ok("stageFloor：逐段只留一秒以上的行（短段不上屏）", () => {
    const rows = [
      { name: "sampling", seconds: 36.24 },
      { name: "lora.apply", seconds: 0.79 },
      { name: "decode", seconds: 1.0 },
      { name: "trim.pool", seconds: 0 },
    ];
    assert.deepEqual(stageFloor(rows, 1).map((row) => row.name), ["sampling", "decode"]);
    assert.equal(STAGE_MIN_SECONDS, 1);
  });

  ok("timingSpans：按引擎写入顺序、占比合 1、0 与坏行滤掉", () => {
    const spans = timingSpans({
      spans: [{ name: "load.dit_load", seconds: 6.05 },
              { name: "condition", seconds: 0.31 },
              { name: "decode", seconds: 0 },
              { seconds: 1.2 },
              { name: "", seconds: 1.2 },
              "junk"],
    });
    assert.deepEqual(spans.map((row) => row.name), ["load.dit_load", "condition"]);
    assert.ok(Math.abs(spans.reduce((sum, row) => sum + row.share, 0) - 1) < 1e-9);
    assert.deepEqual(timingSpans(null), []);
    assert.deepEqual(timingSpans({ spans: "x" }), []);
  });

  ok("timingLogPath：有就交回路径、没有交回空串", () => {
    assert.equal(timingLogPath({ timing_log: "D:/out/timings.jsonl" }), "D:/out/timings.jsonl");
    assert.equal(timingLogPath({}), "");
    assert.equal(timingLogPath(null), "");
  });

  ok("phaseSeconds：四段（装载 / 条件编码 / 采样 / 解码）—— spans 优先、stage 退回", () => {
    const fromSpans = phaseSeconds(ENGINE_METRICS);
    assert.equal(fromSpans.load, 34.298, "装载 = 两段 load.* 之和");
    assert.equal(fromSpans.condition, 1.99);
    assert.equal(fromSpans.sampling, 0.82);
    assert.equal(fromSpans.decode, 0.286);

    const fromStages = phaseSeconds({ stage_seconds: ENGINE_METRICS.stage_seconds });
    assert.equal(fromStages.load, 34.297, "老 sidecar：三段装载相加");
    assert.equal(fromStages.sampling, 4.841, "采样 = sampling + 逐 step 刻度（step0 别漏）");

    assert.deepEqual(
      phaseSeconds({ phases: { load: 9, condition: 1, sampling: 2, decode: 3 } }),
      { load: 9, condition: 1, sampling: 2, decode: 3 },
      "账本回填的 phases 优先",
    );

    // 解码件的装载归「解码」：装载只算 DiT + 条件件
    const withDecoderLoad = phaseSeconds({ spans: [
      { name: "load.dit_load", seconds: 1 },
      { name: "load.condition_load", seconds: 2 },
      { name: "load.decode_load", seconds: 0.5 },
      { name: "decode", seconds: 4 },
    ] });
    assert.equal(withDecoderLoad.load, 3, "解码件装载不算「装载」");
    assert.equal(withDecoderLoad.decode, 4.5, "解码 = 装解码件 + 解码");
    const stagesDecoder = phaseSeconds({ stage_seconds: { dit_load: 1, condition_load: 2, decode_load: 0.5, decode: 4 } });
    assert.equal(stagesDecoder.load, 3);
    assert.equal(stagesDecoder.decode, 4.5);
    // 老 sidecar / 账本兼容：改名前的阶段名也计进「装载」段，老行不空
    const legacyStages = phaseSeconds({ stage_seconds: { denoiser_load: 5, condition_load: 2 } });
    assert.equal(legacyStages.load, 7, "denoiser_load（改名前）照算「装载」");

    assert.deepEqual(phaseSeconds(null), { load: null, condition: null, sampling: null, decode: null });
  });

  /* ---------- 5. 步速与逐步曲线 ---------- */
  ok("jobSpeed：完成的吃 mean_step_seconds；运行中只认采样窗口（不再拿墙钟折算）", () => {
    const done = jobSpeed(JOB);
    assert.equal(done.sec_per_step, 0.37);
    assert.ok(Math.abs(done.steps_per_sec - 1 / 0.37) < 1e-9);
    assert.equal(done.source, "metrics");

    const running = jobSpeed({ ...JOB, status: "running", finished: null, step: 5, steps: 20, started: 1000, metrics: {} },
      { seconds: 10, steps: 5 });
    assert.equal(running.sec_per_step, 2, "采样窗口 10s / 5 步");
    assert.equal(running.steps_per_sec, 0.5);
    assert.equal(running.source, "sampling");

    const noWindow = jobSpeed({ ...JOB, status: "running", finished: null, step: 5, steps: 20, started: 1000, metrics: {} });
    assert.equal(noWindow.sec_per_step, null, "没有采样刻度就空着，不拿含装载的墙钟冒充");

    assert.equal(jobSpeed({ ...JOB, status: "queued", started: null, step: 0, metrics: {} }).sec_per_step, null);
    assert.equal(jobSpeed(null).sec_per_step, null);
    assert.equal(jobSpeed({ ...JOB, status: "running", metrics: {} }, { seconds: 3, steps: 0 }).sec_per_step, null, "0 步不除零");
  });

  ok("jobSpeed：运行中优先吃引擎即时账（每步完成即追加的均值），快照没到才退采样窗口", () => {
    const live = jobSpeed({ ...JOB, status: "running", finished: null, step: 3, steps: 8,
      metrics: { mean_step_seconds: 4.69, step_seconds: [4.5, 4.9, 4.69] } },
      { seconds: 10, steps: 2 });
    assert.equal(live.sec_per_step, 4.69, "即时账赢过采样窗口");
    assert.equal(live.source, "sampling");
    const fallback = jobSpeed({ ...JOB, status: "running", finished: null, step: 2, steps: 8, metrics: {} },
      { seconds: 9.4, steps: 2 });
    assert.equal(fallback.sec_per_step, 4.7, "快照没账才拿采样窗口");
    assert.deepEqual(stepSeries({ ...JOB, status: "running",
      metrics: { step_seconds: [4.5, 4.9] } }), [4.5, 4.9], "逐步曲线跟着即时账走");
  });

  ok("stepSeries：坏值 / 0 / 非数组一律按「没有曲线」收", () => {
    assert.deepEqual(stepSeries(JOB), [0.5, 0.4, 0.37]);
    assert.deepEqual(stepSeries({ ...JOB, metrics: { step_seconds: "x" } }), []);
    assert.deepEqual(stepSeries(null), []);
  });

  /* ---------- 6. 驻留账 ---------- */
  ok("residentRows：bytes → GB、大的在前、峰值 / 主机影子 / 已卸逐条明账", () => {
    const gib = 1024 ** 3;
    const report = residentRows({
      loaded: {
        resident_bytes: { te: 2 * gib, dit: 6 * gib },
        file_bytes: { dit: 5 * gib },
        residency: { dit: "vram", te: "cpu" },
        load_counts: { dit: 2, te: 1 },
        promote_counts: { te: 1 },
        host_shadow_bytes: { te: gib },
        peak_bytes: 8 * gib,
        released: ["vae"],
      },
    });
    assert.deepEqual(report.roles.map((role) => role.role), ["dit", "te"]);
    assert.equal(report.roles[0].gb, 6);
    assert.equal(report.roles[0].residency, "vram");
    assert.equal(report.roles[0].loads, 2);
    assert.equal(report.roles[1].promotes, 1);
    assert.equal(report.roles[0].disk_gb, 5, "磁盘装载列：int8 文件比 fp16 驻留小");
    assert.equal(report.roles[1].disk_gb, null, "没记 = null 不编");
    assert.equal(report.peak_gb, 8);
    assert.equal(report.host_shadow_gb, 1);
    assert.deepEqual(report.released, ["vae"]);
    assert.deepEqual(report.roles.map((role) => role.residency), ["vram", "cpu"]);

    // 没走过 keep_role 的角色：已卸的标 off，还在 assets 里的是「随会话常驻」——不是 "—"
    const mixed = residentRows({
      loaded: {
        resident_bytes: { vae: 1024 ** 3, tae: 512 ** 2 },
        residency: { dit: "vram" },
        released: ["tae"],
      },
    });
    const byRole = Object.fromEntries(mixed.roles.map((role) => [role.role, role.residency]));
    assert.equal(byRole.vae, "session");
    assert.equal(byRole.tae, "off");

    const empty = residentRows(null);
    assert.deepEqual(empty.roles, []);
    assert.equal(empty.peak_gb, null);
    assert.equal(empty.host_shadow_gb, null);
    assert.deepEqual(empty.released, []);
    assert.deepEqual(residentRows({ loaded: {} }).roles, []);
  });

  ok("residentRows：引擎账为空时退回宿主回填的驻留账（账本没有 residency，缺的标 off）", () => {
    const gib = 1024 ** 3;
    const ledger = {
      resident_bytes: { dit: 6 * gib, te: 2 * gib },
      load_counts: { dit: 1, te: 1 },
      promote_counts: {},
      released: ["vae"],
    };
    // 实时会话在场：账本只是后备，不进表
    const live = residentRows({ loaded: { resident_bytes: { dit: gib } } }, ledger);
    assert.deepEqual(live.roles.map((role) => role.role), ["dit"]);
    // 会话空：吃账本 —— 没落档的角色没进 released 就按随会话常驻，进了 released 标 off
    const fallback = residentRows(null, ledger);
    assert.deepEqual(fallback.roles.map((role) => [role.role, role.residency, role.loads]),
      [["dit", "session", 1], ["te", "session", 1]]);
    const withRelease = residentRows({ loaded: null }, { ...ledger, resident_bytes: { vae: gib }, released: ["vae"] });
    assert.equal(withRelease.roles[0].residency, "off");
    assert.deepEqual(withRelease.released, ["vae"]);
    // 账本也没有：照旧空着，不编数
    assert.deepEqual(residentRows(null, null).roles, []);
    assert.deepEqual(residentRows(null, {}).roles, []);
  });

  ok("residentRows：卡上 / 主机两轴合计 + partial 的 K/N 明账（不拆字节、流式标主机）", () => {
    const gib = 1024 ** 3;
    // 实时会话（cuda 设备）：partial 角色 K/N 上账本行；流式角色住宿主；随会话角色按设备进卡上轴。
    const live = residentRows({
      device: "cuda:0",
      loaded: {
        resident_bytes: { dit: 20 * gib, video_vae: 3 * gib, te: 5 * gib, audio_vae: 3 * gib },
        residency: { te: "cpu" },
        dit_load_mode: "partial_stream(45/52)",
        dit_resident_blocks: 45,
        dit_total_blocks: 52,
        video_vae_load_mode: "block_stream",
        load_counts: {}, promote_counts: {},
      },
    });
    const byRole = Object.fromEntries(live.roles.map((role) => [role.role, role]));
    assert.deepEqual(byRole.dit.blocks, { k: 45, n: 52 }, "K/N 明账");
    assert.equal(byRole.dit.note, "常驻 45/52");
    assert.equal(byRole.dit.place, "partial", "partial 不拆字节，单列");
    assert.equal(byRole.video_vae.residency, "cpu");
    assert.equal(byRole.video_vae.note, "流式");
    assert.equal(byRole.video_vae.place, "host");
    assert.equal(byRole.te.residency, "cpu", "落档优先于一切推导");
    assert.equal(live.card_gb, 3, "随会话角色（cuda 会话）进卡上轴");
    assert.equal(live.host_gb, 8, "te 落档 + video_vae 流式进主机轴");
    assert.ok(live.card_gb !== null && byRole.dit.gb === 20 && live.card_gb !== 23,
      "partial 的 20G 不混进卡上合计");

    // 账本回填（无设备）：缺设备的随会话角色不进两轴（不猜），load_modes/blocks 照吃。
    const hist = residentRows(null, {
      resident_bytes: { dit: 20 * gib, te: 5 * gib },
      residency: { te: "cpu" },
      load_modes: { dit: "partial_stream(45/52)" },
      blocks: { dit: [45, 52] },
      load_counts: {}, promote_counts: {}, released: [],
    });
    const histByRole = Object.fromEntries(hist.roles.map((role) => [role.role, role]));
    assert.equal(histByRole.dit.place, "partial");
    assert.deepEqual(histByRole.dit.blocks, { k: 45, n: 52 });
    assert.equal(hist.host_gb, 5);
    assert.equal(hist.card_gb, null, "账本没有设备：随会话/无档角色不进卡上轴");
  });

  ok("residencyLogRows：流水账整形（时间序新在底、绝对+相对时间、逐事件明细；读不出的不编）", () => {
    const log = [
      { t: 1.2, at: 1703500000.0, event: "load", role: "dit", gib: 6.0, mode: "resident" },
      { t: 3.4, at: 1703500002.0, event: "stream", role: "te", mode: "block_stream", est_mib: 2048, budget_mib: null },
      { t: 5.6, at: 1703500004.0, event: "promote", role: "dit", pinned: true },
      { t: 7.8, at: 1703500006.0, event: "keep", role: "te", want: "cpu", mode: "cpu", freed_gib: 2.0, pinned: false },
      { t: 9.0, at: 1703500007.0, event: "release", role: "dit", freed_gib: 6.5 },
      { t: 9.5, at: 1703500008.0, event: "rebalance", role: "dit", budget_mib: 4096, k: 45, n: 52 },
      { t: 12.0, at: 1703500010.0, event: "yield", reason: "host_ram_gate", ram_freed_gib: 8.0, vram_freed_gib: 20.0 },
      { t: 13.0, event: "unknown_event" },
      "garbage",
    ];
    // 会话对象（实时）与账本指标行（回填）同键同路
    const rows = residencyLogRows({ residency_log: log });
    assert.deepEqual(rows.map((row) => row.event),
      ["load", "stream", "promote", "keep", "release", "rebalance", "yield", "unknown_event"],
      "时间序（新的在底，自动滚动跟最新）");
    assert.deepEqual(residencyLogRows(log).map((row) => row.event),
      rows.map((row) => row.event), "裸数组同路");
    const byEvent = Object.fromEntries(rows.map((row) => [row.event, row]));
    assert.equal(byEvent.load.at, 1703500000.0, "绝对时间（墙钟秒）原样收");
    assert.equal(byEvent.unknown_event.at, null, "老账本行没落 at = null 不编");
    assert.equal(byEvent.load.label, "磁盘装载");
    assert.equal(byEvent.load.detail, "6G · resident");
    assert.equal(byEvent.load.role, "dit");
    assert.equal(byEvent.stream.detail, "block_stream · 2048M", "budget null 不编");
    assert.equal(byEvent.promote.label, "升回");
    assert.equal(byEvent.promote.detail, "pinned");
    assert.equal(byEvent.keep.label, "落档");
    assert.ok(byEvent.keep.detail.includes("主机内存") && byEvent.keep.detail.includes("释放 2G"),
      byEvent.keep.detail);
    assert.equal(byEvent.release.detail, "释放 6.5G");
    assert.equal(byEvent.rebalance.detail, "45/52");
    assert.equal(byEvent.yield.role, "", "让卡没有角色");
    assert.ok(byEvent.yield.detail.includes("host_ram_gate")
      && byEvent.yield.detail.includes("内存 8G") && byEvent.yield.detail.includes("显存 20G"),
      byEvent.yield.detail);
    assert.equal(byEvent.unknown_event.label, "unknown_event", "认不出的原样上屏");
    // 空账 / 垃圾输入：空数组，不编
    assert.deepEqual(residencyLogRows(null), []);
    assert.deepEqual(residencyLogRows({}), []);
    assert.deepEqual(residencyLogRows({ residency_log: "nope" }), []);
  });

  ok("资源占用大户：procRows 两轴整形（≥1G 说 G、否则 M；名字带 PID；读不出的枚不收）", () => {
    const rows = procRows([
      { pid: 4242, name: "python.exe", gpu_mib: 20480 },
      { pid: 1, name: "", gpu_mib: 512 },
      { pid: 7, name: "x.exe", gpu_mib: null },
      "garbage",
    ], "gpu_mib");
    assert.deepEqual(rows, [
      { pid: 4242, name: "python.exe", text: "20.0G" },
      { pid: 1, name: "—", text: "512M" },
    ]);
    assert.deepEqual(procRows(null, "ram_mib"), []);
    assert.equal(sourceLabel("tasklist"), "tasklist（子进程）");
    assert.equal(sourceLabel("perf-counter"), "GPU 性能计数器");
  });

  ok("资源占用大户面板：接 /studio/processes、两轴上屏、来源是明账", () => {
    const view = srcOf("../../src/views/monitor.ts");
    assert.ok(view.includes("studio.processes("), "占用大户没接 /studio/processes");
    assert.ok(view.includes("paintProcs("), "占用大户没上屏");
    assert.ok(view.includes('t("资源占用大户")'), "面板标题不在");
    assert.ok(view.includes('t("显存 top")') && view.includes('t("内存 top")'), "两轴表头不全");
    const engine = srcOf("../../src/engine.ts");
    assert.ok(engine.includes("/studio/processes"), "客户端没挂 /studio/processes 契约口");
    assert.ok(view.includes("ns-monitor-procs-cols"), "满幅面板里两轴没并排两栏");
    assert.ok(srcOf("../../src/styles.css").includes(".ns-monitor-procs-cols"),
      "两栏类名没有样式落点");
    const host = srcOf("../../../host/src/core/sysinfo.ts");
    assert.ok(host.includes("PROC_LIMIT = 3"), "两轴数量没在 host 收口到 3");
  });

  ok("溢页明账：峰值超卡物理容量才标 spill；卡总量读不到不标", () => {
    const gib = 1024 ** 3;
    const job = { ...JOB, metrics: { ...JOB.metrics, peak_bytes: 30 * gib } };
    assert.equal(jobRows([job], null, 5, undefined, 24 * gib)[0].spill, true);
    assert.equal(jobRows([job], null, 5, undefined, 48 * gib)[0].spill, false);
    assert.equal(jobRows([job], null, 5)[0].spill, false, "卡总量读不到：不拿溢页冒充");
    assert.equal(jobRows([{ ...JOB }], null, 5, undefined, 24 * gib)[0].spill, false, "没峰值不标");
  });

  ok("让卡明账：yield 账有数才出一行，原由与时刻带上", () => {
    assert.equal(yieldFact(null), null);
    assert.equal(yieldFact({}), null);
    assert.equal(yieldFact({ yield: { count: 0, last: null } }), null, "没让过不出行");
    const note = yieldFact({ yield: { count: 2, last: { reason: "idle_60s", at: 1_797_556_824 } } });
    assert.ok(note.includes("2"), note);
    assert.ok(note.includes("idle_60s"), note);
    assert.match(note, /@ \d{2}:\d{2}:\d{2}/, note);
  });

  ok("摘要驻留行吃面板同一条回填：会话空 + 账本有 → 摘要不空", () => {
    const gib = 1024 ** 3;
    const text = snapshotText({
      at: new Date(), phase: { tone: "ok", label: "x", detail: "" },
      telemetry: null, session: null,
      ledger: { resident_bytes: { dit: 6 * gib, te: 2 * gib } },
      lastJob: null,
    });
    assert.ok(text.includes("dit"), text);
    const bare = snapshotText({
      at: new Date(), phase: { tone: "ok", label: "x", detail: "" },
      telemetry: null, session: null, lastJob: null,
    });
    assert.ok(!bare.includes("Resident"), bare);
  });

  /* ---------- 7. 近期作业表 ---------- */
  ok("jobRows：新的在前、limit 生效、状态文字吃 tasks-view、错误码原样", () => {
    const older = { ...JOB, id: "old", created: 1, started: 1, finished: 11, metrics: {}, status: "failed", code: "family_unsupported", error: "nope" };
    const rows = jobRows([older, JOB], null, 1);
    assert.equal(rows.length, 1);
    assert.equal(rows[0].id, "j1", "最新那一发在前");
    assert.equal(rows[0].status_label, "成功");
    assert.equal(rows[0].family, "z_image", "caps 没到就原样交回家族 id");
    assert.equal(rows[0].kind, "图片");
    assert.equal(rows[0].peak_gb, 14_000_000_000 / 1024 ** 3);
    assert.equal(rows[0].elapsed_ms, 10_000);

    const full = jobRows([older, JOB], null, 5);
    assert.deepEqual(full.map((row) => row.id), ["j1", "old"]);
    assert.equal(full[1].code, "family_unsupported");
    assert.equal(full[1].sec_per_step, null, "历史行没有 metrics：不给速度");
    assert.equal(jobRows([], null, 5).length, 0);

    // 引擎形状的 metrics（spans 在）：四段都算得出来
    const engineered = jobRows([{ ...JOB, metrics: ENGINE_METRICS }], null, 1)[0];
    assert.equal(engineered.phases.load, 34.298);
    assert.equal(engineered.phases.sampling, 0.82);
    assert.equal(engineered.sec_per_step, 0.383);
    // 运行中：只吃传入的采样窗口
    const running = jobRows([{ ...JOB, status: "running", metrics: {} }], null, 1,
      new Map([["j1", { seconds: 10, steps: 5 }]]))[0];
    assert.equal(running.sec_per_step, 2);
    // 提供方：实时引擎作业没这枚 = neolab；外部家原样上屏（错误认得出是哪家）
    assert.equal(engineered.provider, "neolab");
    assert.equal(jobRows([{ ...JOB, id: "ext", provider: "tela" }], null, 1)[0].provider, "tela");
    assert.equal(jobRows([{ ...JOB, id: "ext2", provider: "comfyui" }], null, 1)[0].provider, "comfyui");
  });

  /* ---------- 8. 状态 / 来源 / 摘要 ---------- */
  ok("enginePhase：在线 / 装配中 / 已停止 / 认不出的码原样上屏", () => {
    assert.deepEqual(enginePhase(null, { cuda: true, device: "cuda:0" }),
      { tone: "ok", label: "引擎在线", detail: "cuda:0" });
    assert.equal(enginePhase(null, { cuda: false, device: "cpu" }).detail, "CUDA 不可用");
    const starting = enginePhase({ code: "engine_starting", message: "装配 40%" }, null);
    assert.equal(starting.tone, "warn");
    assert.equal(starting.label, "装配中");
    assert.equal(starting.detail, "装配 40%");
    assert.equal(enginePhase({ code: "service_unreachable" }, null).tone, "bad");
    assert.equal(enginePhase({ code: "weird" }, null).label, "weird");
  });

  ok("sourceLabel：三条明账 + 认不出的原样", () => {
    assert.equal(sourceLabel("nvml"), "NVML（驱动）");
    assert.equal(sourceLabel("nvidia-smi"), "nvidia-smi（子进程）");
    assert.equal(sourceLabel("unavailable"), "读不到");
    assert.equal(sourceLabel(""), "读不到");
    assert.equal(sourceLabel("other"), "other");
  });

  ok("snapshotText：几行读完，值都来自同一份聚合，不出现 undefined / NaN", () => {
    const text = snapshotText({
      at: new Date(2026, 11, 4, 12, 0, 0),
      phase: enginePhase(null, { cuda: true, device: "cuda:0" }),
      telemetry: { source: "nvml", gpus: [GPU], cpu_util_pct: 37.5, cpu_cores: 16, ram_used_mb: 8192, ram_total_mb: 32768, vram_used_mb: 2048, vram_total_mb: 24576 },
      session: { loaded: { resident_bytes: { dit: 6 * 1024 ** 3 }, residency: { dit: "vram" }, load_counts: { dit: 1 } } },
      lastJob: {
        ...JOB,
        metrics: {
          ...JOB.metrics,
          spans: [{ name: "load.dit_load", seconds: 6.05 }, { name: "decode", seconds: 1.1 }],
          timing_log: "D:/out/timings.jsonl",
        },
      },
    });
    assert.match(text, /显存：2\.0G \/ 24\.0G（NVML（驱动））/);
    assert.match(text, /GPU：利用率 40% · 温度 55 °C · 功耗 210\.5 W · 风扇 0% · 时钟 2100 MHz/);
    assert.match(text, /CPU：37\.5%（16 逻辑核）/);
    assert.match(text, /PCIe：Gen5×8（上限 Gen5×16）/);
    assert.match(text, /驻留：dit → GPU 显存 6\.0G/);
    assert.match(text, /分阶段：load 0\.10s/);
    assert.match(text, /逐段：load\.dit_load 6\.05s · decode 1\.10s/);
    assert.match(text, /计时账：D:\/out\/timings\.jsonl/);
    assert.match(text, /最近一发：成功 · 9\/9 步 · 0\.37 s\/步/);
    assert.ok(!/undefined|NaN/.test(text));
  });

  /* ---------- 9. 接线护栏 ---------- */
  ok("注册表：monitor 一条 ready、落系统组、占顶栏页签", () => {
    const registry = srcOf("../../src/lib/registry.ts");
    assert.match(registry, /id: "monitor", tab: t\("监控"\), tabGroup: "system"/);
    assert.match(registry, /id: "system", label: t\("系统"\)/);
  });

  ok("路由：main.ts 挂上 renderMonitor（注册表点名而实现没挂 = 页签在、页不在）", () => {
    const main = srcOf("../../src/main.ts");
    assert.match(main, /import \{ renderMonitor \} from "\.\/views\/monitor"/);
    assert.match(main, /monitor: renderMonitor/);
  });

  ok("页面生命周期：不可见不采、离开页面停表、3s 一发", () => {
    const view = srcOf("../../src/views/monitor.ts");
    assert.ok(view.includes('window.addEventListener("neo:page-leave"'));
    assert.ok(view.includes('document.visibilityState === "hidden"'));
    assert.ok(view.includes('document.removeEventListener("visibilitychange"'));
    assert.ok(view.includes("MONITOR_POLL_MS"));
  });

  ok("residencyText：引擎的黑话翻成人话（vram→GPU 显存 / cpu→主机内存 / off→已卸）", () => {
    assert.equal(residencyText("vram"), "GPU 显存");
    assert.equal(residencyText("cpu"), "主机内存");
    assert.equal(residencyText("off"), "已卸");
    assert.equal(residencyText("session"), "随会话常驻", "非政策角色不是「—」");
    assert.equal(residencyText(""), "—");
    assert.equal(residencyText("weird"), "weird", "认不出的原样上屏");
  });

  ok("重启引擎入口：按钮上动作区 + 接引擎契约口", () => {
    const view = srcOf("../../src/views/monitor.ts");
    assert.ok(view.includes("restartBtn"), "重启钮没上屏");
    assert.ok(view.includes("engine.restart("), "重启钮没接引擎契约口");
  });

  ok("分阶段面板：span 优先、退回 stage_seconds、计时账路径上屏", () => {
    const view = srcOf("../../src/views/monitor.ts");
    assert.ok(view.includes("timingSpans("), "面板没吃逐段 span");
    assert.ok(view.includes("timingLogPath("), "计时账路径没上屏");
    assert.ok(view.includes("SPAN_LABEL"), "span 显示名表不在");
    assert.ok(view.includes("stageBars("), "老 sidecar 没有 spans：要退回 stage_seconds");
  });

  ok("CPU 卡：吃服务端差分读数（cpu_util_pct），画同一份 60 点 spark", () => {
    const view = srcOf("../../src/views/monitor.ts");
    assert.ok(view.includes('setCard("cpu"'), "CPU 卡没接");
    assert.ok(view.includes('seriesOf(state.samples, "cpu_util_pct")'), "CPU 没有 spark");
    assert.ok(view.includes("cpu_cores"), "CPU 副读数（逻辑核数）没接");
  });

  ok("宽屏：满幅 + 两档断点（≥1400 / ≥1900），不再钉 1240px 的窄柱", () => {
    const css = srcOf("../../src/styles.css");
    assert.ok(!/max-width:\s*1240px/.test(css), "监控页又钉回 1240px 了");
    assert.match(css, /@media \(min-width: 1400px\)/, "大窗档断点不在");
    assert.match(css, /@media \(min-width: 1900px\)/, "超宽档断点不在");
    assert.ok(css.includes("repeat(auto-fit, minmax(196px, 1fr))"), "超宽档九张卡一行没接");
    const root = css.slice(css.indexOf(".ns-monitor {"), css.indexOf(".ns-monitor-head"));
    assert.ok(root.includes("width: 100%"), "监控页根节点不是满幅");
  });

  ok("运行中速度：订 SSE、只认 stage=denoise 的采样窗口，终态/离页退订", () => {
    const view = srcOf("../../src/views/monitor.ts");
    assert.ok(view.includes("openJobEvents("), "没订进度流");
    assert.ok(view.includes('stage === "denoise"'), "采样窗口没按 denoise 段取");
    assert.ok(view.includes("closeStream("), "终态/离页没退订");
    assert.ok(view.includes("speedWindow("), "速度没吃采样窗口");
    assert.ok(!view.includes("含装载段"), "墙钟折算的口径必须删干净");
  });

  ok("近期作业：四段列（装载 / 条件编码 / 采样 / 解码）+ 采样秒/步", () => {
    const view = srcOf("../../src/views/monitor.ts");
    for (const head of ['t("装载")', 't("条件编码")', 't("采样")', 't("解码")', 't("采样秒/步")']) {
      assert.ok(view.includes(head), `表头缺 ${head}`);
    }
    assert.ok(view.includes("phaseCell(row.phases.load)"), "装载那一格没接");
    assert.ok(view.includes("phaseCell(row.phases.decode)"), "解码那一格没接");
  });

  ok("近期作业：提供方列 —— 外部家（tela / comfyui）的作业认得出是哪家", () => {
    const view = srcOf("../../src/views/monitor.ts");
    assert.ok(view.includes('t("提供方")'), "表头缺提供方");
    assert.ok(view.includes("row.provider"), "provider 没上屏");
    const lib = srcOf("../../src/lib/monitor-view.ts");
    assert.ok(lib.includes('job.provider || "neolab"'), "provider 缺省不是 neolab 就是空串冒充");
  });

  ok("日志面板：吃 /studio/logs、时间序铺、档位着色、滚动粘性、复制钮、打开日志目录钮", () => {
    const view = srcOf("../../src/views/monitor.ts");
    assert.ok(view.includes("studio.logs("), "日志面板没接 /studio/logs");
    assert.ok(view.includes("ns-monitor-logview"), "日志容器类名不在");
    assert.ok(view.includes('"data-level"'), "日志档位着色不在");
    assert.ok(view.includes("logStick"), "滚动粘性不在（翻旧行会被下一拍拽回底部）");
    assert.ok(view.includes("logCopyBtn"), "没有复制日志的钮");
    assert.ok(view.includes("visibleLogs()"), "复制与铺屏没共用同一份过滤结果（各算各的会复制错）");
    assert.ok(view.includes("copyLogs"), "复制钮没接复制逻辑");
    assert.ok(view.includes('openDir("logs")'), "没有打开日志目录的钮");
    assert.ok(view.includes("paintLogs()"), "paint 没铺日志");
    const css = srcOf("../../src/styles.css");
    assert.ok(css.includes(".ns-monitor-logview"), "日志面板样式不在");
  });

  /* ---------- 状态变化块（P1 漂移账读侧） ---------- */

  ok("providerChangeRows：新在前原样收；detail 有码带码有文案带文案；认不出的行不收", () => {
    const rows = providerChangeRows([
      { ts: "2027-01-01T00:00:00Z", leg: "neolab", from: "ok", to: "broken", code: "engine_import_failed", message: "boom" },
      { ts: "2027-01-01T00:01:00Z", leg: "tela", from: "broken", to: "ok", code: "", message: "" },
      "not-a-record",
      null,
    ]);
    assert.equal(rows.length, 2);
    assert.equal(rows[0].leg, "neolab");
    assert.equal(rows[0].text, "neolab · ok→broken · engine_import_failed · boom");
    assert.equal(rows[1].text, "tela · broken→ok");
  });

  ok("状态变化块接线：吃 /studio/providers/changes、新在前、paint 铺、空账不编行", () => {
    const view = srcOf("../../src/views/monitor.ts");
    assert.ok(view.includes("engine.providerChanges("), "状态变化块没接变化账读侧");
    assert.ok(view.includes("providerChangeRows("), "变化账没走纯逻辑归一");
    assert.ok(view.includes("paintChanges()"), "paint 没铺状态变化");
    assert.ok(view.includes('t("还没有状态变化'), "空账文案不在（不编行）");
  });

  /* ---------- 能力状态块（P2 能力开通状态面） ---------- */

  ok("featureRows：动作归一成三形（fetch_family / jump / 空）；认不出的行不收", () => {
    const rows = featureRows([
      { id: "family:qwen21", kind: "family", tier: "default", label: "qwen21", state: "missing",
        detail: "缺 1 项", action: { kind: "fetch_family", family: "qwen21" } },
      { id: "llm", kind: "llm", tier: "optional", label: "LLM", state: "ok",
        detail: "", action: { kind: "jump", href: "#/settings?tab=llm" } },
      { id: "models", kind: "models", tier: "default", label: "模型库", state: "unknown",
        detail: "认出 0", action: null },
      "not-a-record",
    ]);
    assert.equal(rows.length, 3);
    assert.deepEqual(
      rows.map((row) => [row.id, row.actionKind, row.family, row.href]),
      [
        ["family:qwen21", "fetch_family", "qwen21", ""],
        ["llm", "jump", "", "#/settings?tab=llm"],
        ["models", "", "", ""],
      ],
    );
  });

  ok("featureStateTone：ok 绿 / broken 红 / missing 与 not_started 黄 / 其余中性（不粉饰）", () => {
    assert.equal(featureStateTone("ok"), "ok");
    assert.equal(featureStateTone("broken"), "bad");
    assert.equal(featureStateTone("missing"), "warn");
    assert.equal(featureStateTone("not_started"), "warn");
    assert.equal(featureStateTone("unknown"), "");
    assert.equal(featureStateTone(""), "");
  });

  ok("featureTierLabel：三档人话；认不出的原样上屏", () => {
    assert.equal(featureTierLabel("default"), "缺省");
    assert.equal(featureTierLabel("optional"), "可选");
    assert.equal(featureTierLabel("experimental"), "实验");
    assert.equal(featureTierLabel("weird"), "weird");
  });

  ok("能力面 jump 深链全部可解析：tab 段落认 settings 十档，其余只认 #/models", () => {
    // 后端 features 行的 jump href 形状（与 host 判据同一份清单）：
    const hrefs = [
      "#/settings?tab=caps",       // neolab（引擎健康在本机能力档）
      "#/settings?tab=providers",  // tela / comfyui（开通本质是配置路径）
      "#/settings?tab=llm",        // LLM 链
      "#/settings?tab=agent",      // 扩展（工具走 agent 闸面）
      "#/models",                  // 模型库 / 家族齐了
    ];
    for (const href of hrefs) {
      if (href === "#/models") continue;
      const matched = /^#\/settings\?tab=(.+)$/.exec(href);
      assert.ok(matched !== null, `${href} 形状不认`);
      // resolveSettingsTab 认这一档（认不出落第一档不炸 —— 这里更严：必须在十档清单里）。
      const tab = resolveSettingsTab(matched[1]);
      assert.ok(SETTINGS_TABS.some((entry) => entry.id === tab), `${href} 解析不出`);
      assert.ok(SETTINGS_TABS.some((entry) => entry.id === matched[1]), `${href} 的 tab 不在十档`);
    }
    // 认不出的 tab 落第一档（不炸）。
    assert.equal(resolveSettingsTab("nope"), SETTINGS_TABS[0].id);
  });

  ok("能力状态块接线：吃 /studio/features、补缺钮走 start_batch(family)、坏行 detail 原样、paint 铺", () => {
    const view = srcOf("../../src/views/monitor.ts");
    assert.ok(view.includes("studio.features("), "能力状态块没接 /studio/features");
    assert.ok(view.includes("featureRows("), "能力面没走纯逻辑归一");
    assert.ok(view.includes("modelHubStartBatch([], row.family)"), "补缺钮没走 start_batch 的 family 位");
    assert.ok(view.includes("featureStateTone("), "状态色档不在（坏行要看得见）");
    assert.ok(view.includes("row.detail"), "坏行 detail 没原样上屏");
    assert.ok(view.includes("paintFeatures()"), "paint 没铺能力状态");
    const css = srcOf("../../src/styles.css");
    assert.ok(css.includes('.ns-monitor-logtext[data-tone="ok"]'), "能力行色档样式不在");
  });

  ok("阈值只有一份：页面不吃第二套 60% / 85%", () => {
    const lib = srcOf("../../src/lib/monitor-view.ts");
    assert.ok(lib.includes("memLevelClass"), "占比档必须走 tasks-view 的 memLevelClass");
    assert.ok(!lib.includes("0.85"), "不许在监控页写第二个 crit 阈值");
    assert.ok(!srcOf("../../src/views/monitor.ts").includes("0.85"));
  });

  ok("新句都进了英文字典（m9d 全量闸同跑，这里钉住这一发）", () => {
    const files = ["../../src/lib/monitor-view.ts", "../../src/views/monitor.ts", "../../src/lib/registry.ts"];
    const missing = [];
    for (const rel of files) {
      for (const match of srcOf(rel).matchAll(/(?<![\w$.])(?:tf|t)\(\s*"((?:[^"\\]|\\.)*)"/g)) {
        const key = match[1].replace(/\\"/g, '"');
        if (!(key in EN)) missing.push(key);
      }
    }
    assert.deepEqual([...new Set(missing)], [], `字典缺项：${[...new Set(missing)].join(" / ")}`);
  });

  ok("闸清单：monitor.test 进 test:js（漏了就是闸不跑）", () => {
    const pkg = srcOf("../../package.json");
    assert.ok(/monitor\.test\.mjs/.test(pkg), "package.json 的 test:js 没带 monitor.test");
    assert.ok(/src\/lib\/monitor-view\.ts/.test(pkg), "test:js 的 tsc 清单没带 monitor-view.ts");
  });
}

await main();
console.log(`monitor: ${n} 条判据全通`);
