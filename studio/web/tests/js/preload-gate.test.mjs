/**
 * 静默预热门控判据（B5，ref: FreeVideo web/studio_warm.js + image_view_warm.js 的模式）：
 * 钉住 `lib/preload-gate.ts` 拆出来可 Node 直测的纯逻辑 ——
 *   1) 节流与去重：2s 内的第二发不发；同参数（家族+DiT 档+点名权重同键）不重发；
 *   2) 键的口径：models 条目排序后拼接（同一份选择不同序 = 同一键）；尺寸 / 步数不进键
 *      （PreloadRequest 不吃尺寸步数，改它们不改权重，重发是纯噪音）；
 *   3) 停发与重试：路由缺失（404 / request_field_unknown）本会话停发不再问；
 *      瞬态失败（引擎装配中 / 不可达 / 503）解钉键位，下一次触发重试同一发；
 *      `release` 解钉（容量预判跳过走这条）：同参数下一次触发可再试，节流时刻不受影响。
 *   4) 容量预判（2026-12-19 用户口径）：`/studio/models/fit` 四态里只 `won't_fit` 拦 ——
 *      `may_run_slower`（部分 offload 到内存）与 `unknown`（读不出）照发。
 * 另钉请求体口径：只吃引擎契约三键（family / models / quant）—— 多塞一键就是 request_field_unknown。
 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import {
  PRELOAD_THROTTLE_MS, getPreloadGate, makePreloadGate,
  preloadKeyOf, preloadPayloadOf, preloadVerdictAllows, warmPreload,
} from "../../.tmp-m7/lib/preload-gate.js";

let n = 0;
const ok = (label, fn) => { fn(); n += 1; console.log(`  ok  ${label}`); };
const srcOf = (rel) => readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8");

/* ---------- 键的口径：家族 + DiT 档 + 点名权重 ---------- */
ok("键吃家族 / quant / models；models 排序后拼（同一份选择不同序 = 同一键）", () => {
  const a = preloadKeyOf({ family: "f1", quant: "int8", models: { dit: "d1", vae: "v1" } });
  const b = preloadKeyOf({ family: "f1", quant: "int8", models: { vae: "v1", dit: "d1" } });
  assert.equal(a, b, "条目顺序不同、选择相同 = 同一键");
  assert.notEqual(a, preloadKeyOf({ family: "f2", quant: "int8", models: { dit: "d1", vae: "v1" } }));
  assert.notEqual(a, preloadKeyOf({ family: "f1", quant: "fp8", models: { dit: "d1", vae: "v1" } }));
  assert.notEqual(a, preloadKeyOf({ family: "f1", quant: "int8", models: { dit: "d2", vae: "v1" } }));
  assert.notEqual(a, preloadKeyOf({ family: "f1", quant: "int8", models: {} }), "点名权重变了 = 新一键");
});

ok("尺寸 / 步数 / 种子不进键：改它们不改权重，不重发预热", () => {
  const base = { family: "f1", quant: "int8", models: { dit: "d1" } };
  const k1 = preloadKeyOf(base);
  assert.equal(preloadKeyOf({ ...base, width: 1024, height: 1024, steps: 30, seed: 7 }), k1);
});

ok("没家族 = 空键（发不了也不占键位）", () => {
  assert.equal(preloadKeyOf({}), "");
  assert.equal(preloadKeyOf({ quant: "int8" }), "");
});

/* ---------- 请求体口径：只吃契约三键 ---------- */
ok("请求体只带 family / models / quant；quant 空着不发", () => {
  const body = preloadPayloadOf({ family: "f1", quant: "int8", models: { dit: "d1" }, prompt: "x", width: 64 });
  assert.deepEqual(body, { family: "f1", models: { dit: "d1" }, quant: "int8" });
  const noQuant = preloadPayloadOf({ family: "f1", models: {} });
  assert.deepEqual(noQuant, { family: "f1", models: {} }, "quant 空着不发这颗键（引擎落家族出厂档）");
});

ok("auto 家族 / 没家族：发不了（auto 要靠 models 反解，这里不猜）", () => {
  assert.equal(preloadPayloadOf({ family: "auto", models: { dit: "d1" } }), null);
  assert.equal(preloadPayloadOf({}), null);
});

/* ---------- 门闸：节流 + 同参数不重发 ---------- */
ok("2s 节流：窗口内的第二发不发，窗口外发", () => {
  const gate = makePreloadGate();
  assert.equal(gate.take("k1", 0), true, "第一发总是发");
  assert.equal(gate.take("k2", PRELOAD_THROTTLE_MS - 1), false, "窗口内换家族也不发");
  assert.equal(gate.take("k2", PRELOAD_THROTTLE_MS), true, "窗口外发");
});

ok("同参数不重发：窗口过了也不重发同一键", () => {
  const gate = makePreloadGate();
  assert.equal(gate.take("k1", 0), true);
  assert.equal(gate.take("k1", 10_000), false, "同键：隔多久都不重发");
  assert.equal(gate.take("k2", 10_000), true, "换键照发");
});

ok("空键不发（没家族的选择摆在那也不发空炮）", () => {
  const gate = makePreloadGate();
  assert.equal(gate.take("", 0), false);
});

/* ---------- 失败分类：路由缺失停发；瞬态解钉重试 ---------- */
ok("路由缺失（404 / request_field_unknown）：本会话停发不再问", () => {
  const gate = makePreloadGate();
  gate.noteFailure({ code: "http_404", httpStatus: 404 });
  assert.equal(gate.stopped(), true);
  assert.equal(gate.take("k1", 99_999), false, "停了之后什么键都不发");
  const gate2 = makePreloadGate();
  gate2.noteFailure({ code: "request_field_unknown", httpStatus: 400 });
  assert.equal(gate2.stopped(), true, "契约位被拒 = 引擎不吃这套预热，停");
  const gate3 = makePreloadGate();
  gate3.noteFailure({ httpStatus: 404 });
  assert.equal(gate3.stopped(), true, "光 404 也停（旧引擎进程没这条路由）");
});

ok("家族不验收不停发：换个家族就该再试", () => {
  const gate = makePreloadGate();
  gate.noteFailure({ code: "family_unsupported", httpStatus: 400 });
  assert.equal(gate.stopped(), false);
  gate.noteFailure({ code: "quant_unsupported", httpStatus: 400 });
  assert.equal(gate.stopped(), false);
  gate.noteFailure({ code: "model_required", httpStatus: 400 });
  assert.equal(gate.stopped(), false, "缺件是机会性失败：不停发");
});

ok("瞬态失败（装配中 / 不可达 / 503）：解钉键位，下一次触发重试同一发", () => {
  const gate = makePreloadGate();
  assert.equal(gate.take("k1", 0), true);
  assert.equal(gate.take("k1", 10_000), false, "同键不重发");
  gate.noteFailure({ code: "engine_starting", httpStatus: 503 });
  assert.equal(gate.take("k1", 10_000 + PRELOAD_THROTTLE_MS), true, "解钉后同一键可重试");
  const gate2 = makePreloadGate();
  gate2.take("k1", 0);
  gate2.noteFailure({ code: "service_unreachable", httpStatus: 0 });
  assert.equal(gate2.take("k1", 5000), true);
  const gate3 = makePreloadGate();
  gate3.take("k1", 0);
  gate3.noteFailure({ httpStatus: 503 });
  assert.equal(gate3.take("k1", 5000), true, "光 503 也解钉");
});

ok("停发之后瞬态失败也不复活（停发是会话级口径）", () => {
  const gate = makePreloadGate();
  gate.noteFailure({ httpStatus: 404 });
  gate.noteFailure({ code: "engine_starting", httpStatus: 503 });
  assert.equal(gate.stopped(), true);
  assert.equal(gate.take("k1", 99_999), false);
});

/* ---------- 解钉（容量预判跳过走这条） ---------- */
ok("release 解钉：同参数下一次触发可再试；节流时刻不受影响", () => {
  const gate = makePreloadGate();
  assert.equal(gate.take("k1", 0), true);
  assert.equal(gate.take("k1", 10_000), false, "同键不重发");
  gate.release("k1");
  assert.equal(gate.take("k1", 100), false, "解钉不解节流：窗口内照拦");
  assert.equal(gate.take("k1", PRELOAD_THROTTLE_MS), true, "窗口外同键可重试");
  // 解钉别的键不动当前键位
  const gate2 = makePreloadGate();
  gate2.take("k1", 0);
  gate2.release("other");
  assert.equal(gate2.take("k1", 10_000), false, "release 错键：当前键位照钉");
});

/* ---------- 容量预判：四态只 won't_fit 拦 ---------- */
ok("preloadVerdictAllows：fits / may_run_slower / unknown 照发，只 won't_fit 拦", () => {
  assert.equal(preloadVerdictAllows("fits"), true);
  assert.equal(preloadVerdictAllows("may_run_slower"), true, "部分 offload 到内存：照发");
  assert.equal(preloadVerdictAllows("unknown"), true, "读不出 = 不拿猜拦预热");
  assert.equal(preloadVerdictAllows("won't_fit"), false, "池化不够：不发");
  assert.equal(preloadVerdictAllows(""), true, "畸形 verdict 不拦（机会性）");
});

/* ---------- 会话共用一枚门闸 ---------- */
ok("getPreloadGate 会话级共用：出图页与出片页同一本账", () => {
  assert.equal(getPreloadGate(), getPreloadGate(), "两次取同一枚");
});

/* ---------- warmPreload 接线：engine 走动态 import，失败静默 ---------- */
ok("warmPreload 的 engine 腿走动态 import（Node 直测不炸 location）", () => {
  const src = srcOf("../../src/lib/preload-gate.ts");
  assert.ok(src.includes('await import("../engine")'), "engine 动态 import");
  assert.ok(!/^import \{[^}]*\bengine\b[^}]*\} from "\.\.\/engine"/m.test(src), "engine 不进静态导入图");
  assert.ok(src.includes("gate.noteFailure(exc)"), "失败要过分类（路由缺失才停发）");
});

ok("容量预判接在发预热之前：问 modelsFit、won't_fit 跳过且解钉", () => {
  const src = srcOf("../../src/lib/preload-gate.ts");
  assert.ok(src.includes("studio.modelsFit("), "发预热前问宿主「本机跑得动吗」");
  assert.ok(src.includes("preloadVerdictAllows(fit.verdict)"), "四态判据过纯函数");
  assert.ok(/fitsForPreload[\s\S]{0,200}gate\.release\(key\)/.test(src), "容量不够：跳过 + 解钉（不消费键）");
  // 预判在 take 之后、sessionLoad 之前：跳过的那发不白占节流之外的键位
  const takeAt = src.indexOf("gate.take(key, Date.now())");
  const fitAt = src.indexOf("fitsForPreload(body)");
  const loadAt = src.indexOf("engine.sessionLoad(body)");
  assert.ok(takeAt > 0 && fitAt > takeAt && loadAt > fitAt, "顺序：take → 容量预判 → sessionLoad");
});

ok("预热有日志：console [preload] 行（发 / 容量跳过 / 失败），跳过行带明账", () => {
  const src = srcOf("../../src/lib/preload-gate.ts");
  assert.ok(src.includes("console.log(`[preload]"), "账行进 console、带前缀好筛");
  assert.ok(src.includes("logPreload(`fire:"), "发了一行");
  assert.ok(src.includes("logPreload(`fail:"), "失败了一行");
  // 容量跳过行带预估量 × 两路读数 × 口径：排查「这发怎么没预热」一行就够
  assert.ok(src.includes("skip (won't_fit)"), "容量跳过一行");
  assert.ok(src.includes("need=") && src.includes("vram_free=") && src.includes("host_free=") && src.includes("basis="),
    "跳过行是明账（need / vram_free / host_free / basis）");
  // 例行跳过（节流 / 去重 / 停发）不记：挑参数不刷屏
  assert.ok(!/logPreload\([^)]*(throttle|dedup|stopped)/.test(src), "例行跳过不进日志");
  // 宿主那半本账（session/load 的诊断环行）在 host 包，web 测试不越包查 —— 这里只钉 web 侧
});

ok("两页都挂了预热：开页一发 + 参数变化接门闸", () => {
  for (const rel of ["../../src/views/image.ts", "../../src/views/video.ts"]) {
    const src = srcOf(rel);
    assert.ok(src.includes('import { getPreloadGate, warmPreload } from "../lib/preload-gate"'), `${rel} 要接门闸`);
    assert.ok((src.match(/warmPreload\(/g) ?? []).length >= 2, `${rel} 至少开页一发 + 变化一发`);
  }
});

/* ---------- warmPreload 真跑一发（Node 里 engine 腿必炸：静默 + 分类，不抛） ---------- */
ok("warmPreload 失败静默：engine 腿炸了不抛、过分类", async () => {
  // Node 里 .tmp-m7 的 engine.js 顶层就摸 location（浏览器才有）：动态 import 那一发必炸。
  // 这正好是「静默」要吃的：catch 里 noteFailure 分类完事，不往上抛、也不误判成路由缺失。
  const gate = makePreloadGate();
  const chips = { payload: () => ({ family: "f1", quant: "int8", models: { dit: "d1" } }) };
  await warmPreload(gate, chips);   // 不抛 = 静默口径成立
  assert.equal(gate.stopped(), false, "location 炸不是路由缺失：不停发");
});

console.log(`preload-gate: ${n} ok`);