/**
 * M19 生成页「最近用过的家族与参数」判据（出图页 / 出片页重开页面不再落回出厂档）。
 *
 * 钉的是 lib/gen-memory.ts 那一层（存储口注入，不碰 localStorage、不碰 DOM）+ 页面契约：
 *   1) 形状 = GenParamSeed 的白名单子集：认不出的键整颗丢、数值认不出丢这一格、种子 0（=不固定）留住；
 *   2) 出图 / 出片各占一格，互不顶掉；家族不在这一页吃得下的那一叠里整发不铺；
 *   3) 读不到（没存过 / 存坏了 / 没有存储口 / 隐私模式抛）一律 null —— 参数照出厂档铺，不编一发假的；
 *   4) 面板逐格改动攒一档再落盘（打字不逐键写盘），提交那一发立刻落档并撤掉在飞的计时；
 *   5) 空的一发不覆盖旧档：面板刚铺出厂档就写盘 = 把上一发抹了；
 *   6) 共用件把存过的这一发钉回面板要跑在家族出厂档**之后**（composer.applyStoredValues）：
 *      家族出厂档会把 shift / 采样核 / 调度器 / DiT 档 / fps 重铺掉，认不出的档不落（引擎要拒）。
 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import {
  GEN_MEMORY_COALESCE_MS, GEN_MEMORY_KEY, clearGenMemory, flushGenMemory, genMemoryKey,
  readGenMemory, rememberGenMemory, requestToSeed, sanitizeGenSeed, setGenStore,
} from "../../.tmp-m7/lib/gen-memory.js";
import { EN } from "../../.tmp-m7/lib/i18n-en.js";

let n = 0;
const ok = (label, fn) => { fn(); n += 1; console.log(`  ok  ${label}`); };
const srcOf = (rel) => readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8");
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** 注入的存储表：记写入次数与落盘内容（攒档 / 立刻写都靠这一张表看出来）。 */
function makeStore(over = {}) {
  const map = new Map();
  const store = {
    writes: 0,
    getItem: (k) => (map.has(k) ? map.get(k) : null),
    setItem: (k, v) => {
      if (over.throwOnSet) throw new Error("quota");
      map.set(k, String(v));
      store.writes += 1;
    },
    removeItem: (k) => { map.delete(k); },
    raw: (k) => map.get(k),
  };
  setGenStore(store);
  return store;
}

async function main() {
  /* ---------- 1. 白名单形状：落进请求体的键才存，脏格丢掉 ---------- */
  ok("白名单：认不出的键整颗丢，数值认不出丢这一格", () => {
    const seed = sanitizeGenSeed({
      family: "krea2", steps: 8, width: 1280, height: 736, junk: "x", refs: ["a.png"],
      prompt: "不要落进参数档", cfg: "1.5", seed: "0", shift: "nope",
      loras: [{ path: "L/a.safetensors", strength: 0.7 }, { path: "", strength: 1 }, null],
      models: { dit: "a.safetensors", vae: "" },
      tae: "true", audio: true, keyframe_noise: 0.999,
      plato_key: "plato_keys/dual.safetensors",
      step_cache: "tea", step_cache_threshold: "0.15",
    });
    assert.equal(seed.family, "krea2");
    assert.equal(seed.junk, undefined);
    assert.equal(seed.refs, undefined);
    assert.equal(seed.prompt, undefined);
    assert.equal(seed.steps, 8, "数字字符串要落数");
    assert.equal(seed.cfg, 1.5);
    assert.equal(seed.seed, 0, "种子 0 = 不固定，这一格要留住");
    assert.equal(seed.shift, undefined, "认不出的数丢这一格（落出厂比落 NaN 强）");
    assert.equal(seed.loras.length, 1, "没有 path 的 LoRA 不占格");
    assert.equal(seed.loras[0].strength, 0.7);
    assert.deepEqual(seed.models, { dit: "a.safetensors" });
    assert.equal(seed.tae, undefined, "非布尔的 tae 不落（落进去就是一个字符串键）");
    assert.equal(seed.audio, true);
    assert.equal(seed.keyframe_noise, 0.999);
    assert.equal(seed.plato_key, "plato_keys/dual.safetensors", "投影 key 是字符串键，原样留住");
    assert.equal(seed.step_cache, "tea", "步间缓存档是字符串键，原样留住");
    assert.equal(seed.step_cache_threshold, 0.15, "步间缓存阈值是数值键，数字字符串要落数");
  });

  /* ---------- 2. 出图 / 出片各占一格 ---------- */
  ok("两页各占一格：键名分开，互不顶掉", () => {
    assert.equal(genMemoryKey("image"), `${GEN_MEMORY_KEY}.image`);
    assert.equal(genMemoryKey("video"), `${GEN_MEMORY_KEY}.video`);
    const store = makeStore();
    flushGenMemory("image", { family: "krea2", steps: 8 });
    flushGenMemory("video", { family: "minimax_h3", duration: 10 });
    assert.notEqual(store.raw(genMemoryKey("image")), store.raw(genMemoryKey("video")));
    assert.equal(readGenMemory("image").family, "krea2");
    assert.equal(readGenMemory("video").family, "minimax_h3");
    assert.equal(readGenMemory("image").duration, undefined, "出片那一发不能落进出图格");
    clearGenMemory("image");
    assert.equal(readGenMemory("image"), null);
    assert.equal(readGenMemory("video").family, "minimax_h3", "清一格不动另一格");
  });

  /* ---------- 3. 家族闸门：这一页吃不下的整发不铺 ---------- */
  ok("家族不在这一页吃得下的那一叠里：整发不铺（宁落出厂档）", () => {
    const store = makeStore();
    flushGenMemory("image", { family: "minimax_h3", steps: 8 });
    assert.equal(readGenMemory("image", ["krea2", "qwen21"]), null,
      "出片家族存过也不能铺进出图页（family_not_for_page 是内核显式拒的）");
    assert.equal(readGenMemory("image", ["krea2", "minimax_h3"]).family, "minimax_h3");
    // 没有 family 的一发（只有权重 / LoRA）吃得下
    flushGenMemory("image", { loras: [{ path: "L/a.safetensors", strength: 1 }] });
    assert.equal(readGenMemory("image", ["krea2"]).loras.length, 1);
  });

  /* ---------- 4. 读不到一律 null：不编一发假的 ---------- */
  ok("没存过 / 存坏了 / 没有存储口：读回 null，参数照出厂档", () => {
    const store = makeStore();
    assert.equal(readGenMemory("image"), null, "没存过");
    store.setItem(genMemoryKey("image"), "{不是 JSON");
    assert.equal(readGenMemory("image"), null, "存坏了当没存过");
    store.setItem(genMemoryKey("image"), JSON.stringify({ junk: 1 }));
    assert.equal(readGenMemory("image"), null, "白名单全空当没存过");
    store.setItem(genMemoryKey("image"), JSON.stringify("不是一发"));
    assert.equal(readGenMemory("image"), null, "存的不是对象");
    setGenStore(null);
    assert.equal(readGenMemory("image"), null, "没有存储口（隐私模式）读不到就 null");
    assert.equal(flushGenMemory("image", { family: "krea2" }), false, "写不进不炸，只说没写成");
    const boom = makeStore({ throwOnSet: true });
    assert.equal(flushGenMemory("image", { family: "krea2" }), false);
    assert.equal(boom.writes, 0);
    assert.equal(readGenMemory("image"), null, "写没成就不许读出一发");
  });

  /* ---------- 5. 攒一档落盘 / 提交那一发立刻落盘 ---------- */
  const store5 = makeStore();
  rememberGenMemory("image", { family: "krea2", steps: 8 });
  ok("逐格改动攒一档再写：面板里打字不逐键落盘", () => {
    assert.equal(store5.writes, 0, "计时没到不许落盘");
  });
  rememberGenMemory("image", { family: "krea2", steps: 12 });
  await sleep(GEN_MEMORY_COALESCE_MS + 150);
  ok("攒到点只落最后一发", () => {
    assert.equal(store5.writes, 1, "两格改动只落一次盘");
    assert.equal(JSON.parse(store5.raw(genMemoryKey("image"))).steps, 12);
  });
  ok("空的一发不覆盖旧档", () => {
    rememberGenMemory("image", {});
    assert.equal(store5.writes, 1, "空的连计时都不起");
  });
  rememberGenMemory("image", { family: "qwen21", steps: 25 });   // 在飞的那一发
  ok("提交那一发：立刻落档并撤掉在飞的计时", () => {
    assert.ok(flushGenMemory("image", { family: "krea2", steps: 8 }));
    assert.equal(store5.writes, 2);
  });
  await sleep(GEN_MEMORY_COALESCE_MS + 150);
  ok("在飞的那一发不许把提交的那一份顶掉", () => {
    assert.equal(store5.writes, 2);
    assert.equal(JSON.parse(store5.raw(genMemoryKey("image"))).family, "krea2");
  });

  /* ---------- 6. 页面契约：预设优先、出厂档之后钉回、提交落档 ---------- */
  const imageSrc = srcOf("../../src/views/image.ts");
  const videoSrc = srcOf("../../src/views/video.ts");
  const genSrc = srcOf("../../src/views/canvas/gen.ts");
  const composerSrc = srcOf("../../src/composer.ts");
  const pkgSrc = srcOf("../../package.json");

  ok("出图页 / 出片页：没有预设深链才接最近那一发，家族吃这一页的闸门", () => {
    for (const [label, src, kind] of [["出图", imageSrc, "image"], ["出片", videoSrc, "video"]]) {
      assert.match(src, new RegExp(`readGenMemory\\("${kind}", fams\\)`), `${label}页读档吃家族闸门`);
      assert.match(src, new RegExp(`presetSeed \\? null : readGenMemory\\("${kind}"`), `${label}页预设优先`);
      assert.match(src, /seed: presetSeed \?\? memorySeed \?\? undefined/, `${label}页把这一发交进共用胶囊`);
      assert.match(src, new RegExp(`applyStoredValues\\(\\{ chips, seed: memorySeed \\}`), `${label}页出厂档之后钉回`);
      assert.match(src, new RegExp(`flushGenMemory\\("${kind}", chips\\.values\\(\\)\\)`), `${label}页提交那一发立刻落档`);
      assert.match(src, new RegExp(`rememberGenMemory\\("${kind}"`), `${label}页逐格改动进档`);
    }
  });

  ok("共用件：钉回存过的格跑在家族出厂档之后，认不出的档不落", () => {
    assert.ok(composerSrc.includes("export function applyStoredValues"),
      "钉回这一发是共用件的一发（页面不各写一份控件）");
    assert.ok(/some\(\(op\) => op\.value === v\)/.test(composerSrc),
      "选择档只认这一家列得出来的那一格（sampler_not_allowed 是内核显式拒的）");
    assert.ok(composerSrc.includes("!rows.quant.hidden && pinSelect(c.quant"), "DiT 档只在这一格摆着时钉");
    // 预设深链走同一发（旧版只钉 DiT 档，shift / 采样核 / 调度器 / 注意力全落回出厂档）
    const preset = composerSrc.slice(composerSrc.indexOf("export function applyGenPreset"),
      composerSrc.indexOf("export function applyGenPreset") + 900);
    assert.ok(preset.includes("applyStoredValues({ chips: o.chips, seed: o.seed })"),
      "首页预设与最近一档钉同一件，两处不各写一套");
  });

  ok("画布生成节点：节点存过的参数整份钉回（随画布落盘落得住全）", () => {
    assert.ok(genSrc.includes("applyStoredValues({ chips: made.chips, seed: saved })"),
      "画布节点重铺也吃这一发（家族出厂档铺完再钉）");
  });

  ok("编译清单与闸清单：新组件进 test:js（漏了就是闸不跑）", () => {
    assert.ok(pkgSrc.includes("src/lib/gen-memory.ts"), "gen-memory.ts 在编译清单里");
    assert.ok(pkgSrc.includes("tests/js/m19-gen-memory.test.mjs"), "M19 在 test:js 清单里");
  });

  ok("新增的两句话有英文（i18n 全量闸同跑，这里钉住这一发）", () => {
    for (const key of ["已接上次的出图参数 · {0}", "已接上次的出片参数 · {0}"]) {
      assert.ok(EN[key] && EN[key].includes("{0}"), `缺英文：${key}`);
    }
  });

  /* ---------- 7. 出处复用：引擎请求契约 → 这一侧参数表 ---------- */
  ok("requestToSeed：白名单收干净 + 契约 lora → loras + family=auto 不钉", () => {
    const seed = requestToSeed({
      prompt: "一只猫", family: "auto", steps: 8, width: 1024, height: 576, seed: 42,
      cfg: 1, sampler: "euler", scheduler: "simple", shift: null, attn: "", quant: "int8",
      negative: "", lora: [{ path: "L/a.safetensors", strength: 0.8 }],
      models: { dit: "d.safetensors" }, refs: ["r.png"], out_prefix: "engine",
      check_determinism: false, step_cache: "off", step_cache_threshold: 0,
    });
    assert.equal(seed.family, undefined, "family=auto = 真实家族引擎侧解析的，种子不钉（页面保持当前家族）");
    assert.equal(seed.steps, 8);
    assert.equal(seed.width, 1024);
    assert.equal(seed.seed, 42);
    assert.equal(seed.quant, "int8");
    assert.equal(seed.step_cache_threshold, 0);
    assert.equal(seed.loras.length, 1, "契约的 lora 键 → 这一侧 loras");
    assert.equal(seed.loras[0].strength, 0.8);
    assert.deepEqual(seed.models, { dit: "d.safetensors" });
    assert.equal(seed.refs, undefined, "素材位不进参数表（钉不回的，页面侧说破）");
    assert.equal(seed.prompt, undefined, "提示词不是参数表（复用走 promptField）");
    assert.equal(seed.shift, undefined, "null 的数丢这一格");
    assert.equal(seed.attn, undefined, "空字符串不占格");
    assert.equal(seed.out_prefix, undefined, "契约里认不出的键整颗丢");
  });

  ok("requestToSeed：显式 family 钉得住；请求不是对象给空表", () => {
    assert.equal(requestToSeed({ family: "krea2", steps: 8 }).family, "krea2");
    assert.deepEqual(requestToSeed(null), {});
    assert.deepEqual(requestToSeed("不是一发"), {});
  });

  ok("出处两枚动作的英文与接线（结果卡 → 复用/查看）", () => {
    for (const key of [
      "复用参数（读产物内嵌的 request）", "查看内嵌 request", "内嵌 request · {0}",
      "已复用 {0} 的参数 · {1}", "已复用 {0} 的参数 · {1}（{2}）",
      "这一发是 {0} 出的：本页出不了，其余参数照钉", "参考素材不在参数表里，需重选",
    ]) {
      assert.ok(EN[key] && EN[key].length, `缺英文：${key}`);
    }
    const actionsSrc = srcOf("../../src/lib/result-actions.ts");
    assert.ok(actionsSrc.includes("studio.mediaProvenance"), "复用/查看走宿主的出处路由");
    assert.ok(actionsSrc.includes("requestToSeed"), "契约 → 参数表走共用映射");
    assert.ok(imageSrc.includes("onReuse:") && imageSrc.includes("onViewRequest:"), "出图页结果卡接了两枚");
    assert.ok(videoSrc.includes("onReuse:") && videoSrc.includes("onViewRequest:"), "出片页结果卡接了两枚");
  });

  console.log(`M19 生成页最近参数 ${n} 条判据全通`);
}

main().catch((exc) => {
  console.error("M19 判据未通过：", exc);
  process.exit(1);
});

