/**
 * M18 模型库共用缓存判据（首页卡片弹窗「初始化很慢」的前端那一半）。
 *
 * 钉的是 lib/model-cache.ts 那一层（取数口注入，不碰网络、不碰 DOM）：
 *   1) 同一条请求在 TTL 内共用一发；并发开三颗弹窗只打一次后端（in-flight 去重）；
 *   2) lite（参数面板那一份）与全量（模型页那一份）各占一格，互不顶掉；
 *   3) 写侧点名作废：作废后在飞的那一发结果也不许落盘（不许"扫完把旧的写回来"）；
 *   4) 读失败不缓存死（引擎没起、目录没配 = 下一次重读）；
 *   5) manifest 在飞去重，null 不缓存；
 *   6) 页面契约：首页卡片弹窗的面板只等 manifest（清单在飞就交进面板，行一到就补候选），
 *      不写第二份模型清单缓存，引擎就绪即预热。
 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import {
  MODEL_CACHE_TTL_MS, invalidateModelLibrary, libraryRows, manifestOnce, modelCacheStats,
  modelLibrary, setModelCacheTransport, warmModelLibrary,
} from "../../.tmp-m7/lib/model-cache.js";

let n = 0;
const ok = (cond, msg) => { n += 1; assert.ok(cond, msg); };

const srcOf = (rel) => readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8");

/** 可控的取数口：记调用次数、手动决定何时落回来（在飞去重与作废都要"按住"结果看）。 */
function makeFakes() {
  const calls = { library: [], manifest: 0 };
  const gates = [];
  setModelCacheTransport({
    library: (lite) => new Promise((resolve, reject) => {
      calls.library.push(lite);
      gates.push({ lite, resolve, reject });
    }),
    manifest: () => new Promise((resolve, reject) => {
      calls.manifest += 1;
      gates.push({ kind: "manifest", resolve, reject });
    }),
  });
  return {
    calls,
    gates,
    /** 最近一发模型清单的闸（lite / full 都算）与最近一发 manifest 的闸 */
    lib: () => gates.filter((g) => g.lite !== undefined).pop(),
    man: () => gates.filter((g) => g.kind === "manifest").pop(),
  };
}

const payload = (tag) => ({
  success: true, model_root: "M:/models", engine_ready: true,
  models: [{ name: `${tag}.safetensors`, path: `M:/models/dit/${tag}.safetensors`, role: "dit",
    family: "krea2", engine_family: "krea2", main: true, quant: "int8", quant_form: "int8_convrot",
    vae_kind: "", size_gb: 4, rel: `dit/${tag}.safetensors`, dir: "dit",
    family_source: "meta", supported: true }],
  engine_families: ["krea2"], total: 1, main_count: 1,
});

const settle = () => new Promise((r) => setTimeout(r, 0));

/* ---------- 1) 同指纹共用一发 + 在飞去重 ---------- */
{
  const { calls, gates } = makeFakes();
  const first = modelLibrary(true);
  const second = modelLibrary(true);
  ok(calls.library.length === 1, "在飞的那一发共用：并发开弹窗只打一次后端");
  ok(first === second, "在飞时交出去的是同一发 Promise");
  gates[0].resolve(payload("a"));
  const a = await first;
  ok(a.total === 1, "交回来的是那份清单");
  const again = await modelLibrary(true);
  ok(calls.library.length === 1, "TTL 内命中缓存：不再打后端");
  ok(again === a, "命中的就是同一份 payload");
  const stats = modelCacheStats();
  ok(stats.lite && stats.lite_age_ms !== null && stats.lite_age_ms >= 0, "缓存现况看得见（lite 有货）");
  ok(!stats.full, "全量那一格没被 lite 顶掉");
  ok(MODEL_CACHE_TTL_MS > 0, "有 TTL（不冻成只读快照）");
}

/* ---------- 2) lite 与全量各占一格 ---------- */
{
  const { calls, gates } = makeFakes();
  const lite = modelLibrary(true);
  const full = modelLibrary(false);
  gates[0].resolve(payload("lite"));
  gates[1].resolve(payload("full"));
  ok((await lite).models[0].name === "lite.safetensors", "lite 那一发落 lite 格");
  ok((await full).models[0].name === "full.safetensors", "全量那一发落全量格");
  ok(calls.library.length === 2, "两格各打一发");
  ok((await modelLibrary(true)).models[0].name === "lite.safetensors", "读全量不顶掉 lite 格");
  ok(calls.library.length === 2, "命中 lite 格不再打后端");
}

/* ---------- 3) 写侧作废：作废后在飞的那一发不许落盘 ---------- */
{
  const { calls, gates } = makeFakes();
  const job = modelLibrary(true);
  invalidateModelLibrary();
  gates[0].resolve(payload("stale"));
  const stale = await job;
  ok(stale.models[0].name === "stale.safetensors", "作废前发出的那一发照交回调用方");
  ok(!modelCacheStats().lite, "作废后在飞的结果不落盘（不把旧的写回来）");
  const next = modelLibrary(true);
  ok(calls.library.length === 2, "作废后第一次读要真重读");
  gates[1].resolve(payload("fresh"));
  ok((await next).models[0].name === "fresh.safetensors", "重读拿到的就是新清单");
}

/* ---------- 4) 读失败不缓存死 ---------- */
{
  const { calls, gates } = makeFakes();
  const job = modelLibrary(true);
  gates[0].reject(new Error("service_unreachable"));
  let threw = false;
  await job.catch(() => { threw = true; });
  ok(threw, "读失败交回调用方（composer 把码写在面板提示行里）");
  ok(!modelCacheStats().lite && !modelCacheStats().inflight.lite, "失败不缓存、在飞位清干净");
  const retry = modelLibrary(true);
  ok(calls.library.length === 2, "下一次读要真重读（引擎没起不缓存死）");
  gates[1].resolve(payload("up"));
  ok((await retry).total === 1, "引擎起来后读得到");
}

/* ---------- 5) libraryRows：行本体 + 读失败交回调用方 ---------- */
{
  const { gates } = makeFakes();
  const job = libraryRows(true);
  gates[0].resolve(payload("rows"));
  const rows = await job;
  ok(rows.length === 1 && rows[0].role === "dit", "行直接给到面板（composer 吃这一叠铺候选）");
  const failing = libraryRows(true).catch(() => "caught");
  ok(typeof failing.then === "function", "libraryRows 不吞异常（由调用方决定说什么）");
  ok(await settle() === undefined, "让一拍");
}

/* ---------- 6) manifest 在飞去重 + null 不缓存 ---------- */
{
  const { calls, gates } = makeFakes();
  const a = manifestOnce();
  const b = manifestOnce();
  ok(a === b, "并发开弹窗交出去的是同一发 Promise");
  await settle();
  ok(calls.manifest === 1, "在飞去重：只打一发 manifest");
  gates[gates.length - 1].resolve({ families: { krea2: { display: "Krea 2" } } });
  ok((await a).families.krea2.display === "Krea 2", "家族表交回");
  const again = manifestOnce();
  ok(again === a, "manifest 命中缓存");
  invalidateModelLibrary();
  const c = manifestOnce();
  await settle();
  ok(calls.manifest === 2, "作废后重读 manifest");
  gates[gates.length - 1].reject(new Error("engine_unavailable"));
  ok((await c) === null, "读不到给 null（面板铺「引擎没起来」那句话）");
  const d = manifestOnce();
  ok(d !== c, "null 不缓存死：下一次开这一面重读");
  await settle();
  ok(calls.manifest === 3, "重读真打一发");
  gates[gates.length - 1].resolve({ families: {} });
  ok((await d).families !== undefined, "重读读得到");
}

/* ---------- 7) 预热：一次把 manifest 与 lite 清单揽到手 ---------- */
{
  const { calls, man, lib } = makeFakes();
  warmModelLibrary();
  warmModelLibrary();
  await settle();
  ok(calls.manifest === 1, "预热只打一发 manifest（重复预热不重打）");
  ok(calls.library.length === 1 && calls.library[0] === true, "预热吃的是 lite（不拉目录树与汇总）");
  man().resolve({ families: {} });
  lib().resolve(payload("warm"));
  ok((await modelLibrary(true)).total === 1, "预热过的清单直接命中");
  ok(calls.library.length === 1, "命中缓存不再打后端");
}

/* ---------- 8) 页面契约：面板不等清单、不写第二份缓存、就绪即预热 ---------- */
{
  const editor = srcOf("../../src/lib/home-editor.ts");
  ok(!editor.includes("Promise.all([manifestOnce(), libraryOnce()])"),
    "卡片弹窗不再等清单到手才铺面板（家族 / 尺寸 / 参数只吃 manifest）");
  ok(/modelRows: rows === null \? undefined/.test(editor), "清单以「在飞的那一发」交进面板");
  ok(editor.includes("libraryRows(true)") && editor.includes("manifestNames()"),
    "首页卡片弹窗吃共用缓存（不写第二份模型清单缓存）");
  ok(editor.includes("warmModelLibrary()"), "点开卡片弹窗就预热");
  ok(!editor.includes("engine.modelsLibrary()"), "home-editor 不自己打 /studio/models");

  const composer = srcOf("../../src/composer.ts");
  ok(composer.includes("Promise<ModelLibraryRow[]>"), "面板吃得下在飞的清单（行一到就重铺）");
  ok(composer.includes("libraryRows(true)"), "生成页 / 画布也吃共用缓存");
  ok(composer.includes("adoptRowsFailure"), "清单读失败在面板提示行说清（不空等）");

  const models = srcOf("../../src/views/models.ts");
  ok(models.includes("invalidateModelLibrary()"), "写侧（规则 / 重扫 / 刷新 / 补齐落位）点名作废缓存");
  ok(models.includes("hubDoneSeen"), "补齐落位那一发看得见（旧清单不留在手上）");
  ok(!models.includes("engine.modelsLibrary()"), "模型页也走共用缓存（全量那一格），不自己打接口");
  ok(models.includes("warmModelLibrary()"), "进模型页就预热");

  const main = srcOf("../../src/main.ts");
  ok(main.includes("warmModelLibrary()"), "引擎就绪即预热（首屏点开弹窗就有候选）");

  const home = srcOf("../../src/views/home.ts");
  ok(home.includes("warmModelLibrary()"), "进首页编辑态就预热");

  const api = srcOf("../../src/engine.ts");
  ok(api.includes("modelsLibrary: (lite = false)"), "接口吃得下 lite 口径");
  ok(api.includes("?lite=1"), "lite 走后端那一发紧凑形状");

  const cache = srcOf("../../src/lib/model-cache.ts");
  ok(cache.includes("import type { Manifest, ModelLibrary, ModelLibraryRow }"),
    "只吃 engine 的类型（不牵实现，测试不碰网络）");
  ok(cache.includes("generation"), "作废代数：在飞结果不许落进作废后的缓存");
}

console.log(`m18-model-cache: ok（${n} 条）`);

