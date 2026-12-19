/**
 * A/B 对比判据（B4，ref: FreeVideo web/studio_compare.js 的模式）：
 * 钉住 `lib/compare-view.ts` 拆出来可 Node 直测的纯逻辑 ——
 *   1) 深相等：对象键序无关、数组有序（refs / 步表的顺序是语义）；
 *   2) 差异表：只列值不同的键（含「一边有一边没有」）；键序 = a 在前、b 独有接后；
 *   3) 值格式化：缺 = 空串（UI 落「—」）、对象 = 紧凑 JSON、原始值照写。
 * 另钉接线形状：结果卡有「加入对比」钮、素材库灯箱与出图页都叫 pickForCompare、
 * 出处腿走动态 import（Node 直测不炸 location）。
 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import {
  deepEq, diffParams, fmtParam,
} from "../../.tmp-m7/lib/compare-view.js";

let n = 0;
const ok = (label, fn) => { fn(); n += 1; console.log(`  ok  ${label}`); };
const srcOf = (rel) => readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8");

/* ---------- 深相等：对象键序无关、数组有序 ---------- */
ok("deepEq：原始值 / 对象键序无关 / 数组有序 / 嵌套", () => {
  assert.equal(deepEq(1, 1), true);
  assert.equal(deepEq(1, 2), false);
  assert.equal(deepEq("a", "a"), true);
  assert.equal(deepEq(null, null), true);
  assert.equal(deepEq(null, undefined), false);
  assert.equal(deepEq({ x: 1, y: 2 }, { y: 2, x: 1 }), true, "对象键序无关");
  assert.equal(deepEq({ x: 1 }, { x: 1, y: 2 }), false, "键集合不同");
  assert.equal(deepEq([1, 2], [2, 1]), false, "数组有序：顺序是语义");
  assert.equal(deepEq([1, [2, 3]], [1, [2, 3]]), true, "嵌套递归");
  assert.equal(deepEq([1, [2, 3]], [1, [2, 4]]), false);
  assert.equal(deepEq({ a: { b: [1] } }, { a: { b: [1] } }), true);
});

/* ---------- 值格式化 ---------- */
ok("fmtParam：缺 = 空串、null / 原始值照写、对象 = 紧凑 JSON", () => {
  assert.equal(fmtParam(undefined), "", "缺就是空串（UI 层落「—」）");
  assert.equal(fmtParam(null), "null");
  assert.equal(fmtParam(3.5), "3.5");
  assert.equal(fmtParam("x"), "x");
  assert.equal(fmtParam({ a: 1 }), '{"a":1}', "紧凑 JSON 不带空格");
  assert.equal(fmtParam([1, 2]), "[1,2]");
});

/* ---------- 差异表：只列不同的键 ---------- */
ok("diffParams：全同 = 空表；只列不同的键", () => {
  const a = { family: "f1", steps: 20, cfg: 1, prompt: "cat" };
  const b = { family: "f1", steps: 30, cfg: 1, prompt: "cat" };
  const rows = diffParams(a, b);
  assert.equal(rows.length, 1, "只有一格不同");
  assert.equal(rows[0].key, "steps");
  assert.equal(rows[0].a, "20");
  assert.equal(rows[0].b, "30");
  assert.deepEqual(diffParams(a, { ...a }), [], "全同 = 空表");
});

ok("diffParams：一边有一边没有也列（缺的那侧 = 空串）", () => {
  const rows = diffParams({ family: "f1", seed: 7 }, { family: "f1" });
  assert.equal(rows.length, 1);
  assert.equal(rows[0].key, "seed");
  assert.equal(rows[0].a, "7");
  assert.equal(rows[0].b, "", "b 侧没有 = 空串（UI 落「—」）");
  const rows2 = diffParams({ family: "f1" }, { family: "f1", lora: ["a"] });
  assert.equal(rows2.length, 1);
  assert.equal(rows2[0].key, "lora");
  assert.equal(rows2[0].a, "");
  assert.equal(rows2[0].b, '["a"]');
});

ok("diffParams：键序 = a 在前、b 独有接后；对象值深比（键序差不算差异）", () => {
  const rows = diffParams(
    { w: 1, m: { x: 1, y: 2 } },
    { w: 2, m: { y: 2, x: 1 }, extra: "e" },
  );
  assert.deepEqual(rows.map((r) => r.key), ["w", "extra"], "m 键序不同但深相等：不列；键序 a 前 b 后");
  assert.equal(rows[0].a, "1");
  assert.equal(rows[0].b, "2");
});

ok("diffParams：数组顺序变了算差异（refs / 步表的顺序是语义）", () => {
  const rows = diffParams({ refs: ["a", "b"] }, { refs: ["b", "a"] });
  assert.equal(rows.length, 1);
  assert.equal(rows[0].key, "refs");
});

ok("diffParams：空 / 畸形入参不炸", () => {
  assert.deepEqual(diffParams({}, {}), []);
  assert.deepEqual(diffParams(null, null), []);
  assert.deepEqual(diffParams(undefined, { a: 1 }), [{ key: "a", a: "", b: "1" }]);
});

/* ---------- 接线形状 ---------- */
ok("结果卡有「加入对比」钮；出图页与素材库都叫 pickForCompare", () => {
  const comp = srcOf("../../src/composer.ts");
  assert.ok(comp.includes("onCompare"), "resultCard 要有 onCompare 位");
  assert.ok(comp.includes('icon("compare"'), "钮用 compare 字形");
  const image = srcOf("../../src/views/image.ts");
  assert.ok(image.includes("pickForCompare("), "出图页结果卡接对比入口");
  const assets = srcOf("../../src/views/assets.ts");
  assert.ok(assets.includes("pickForCompare("), "素材库灯箱接对比入口");
});

ok("compare-view 的出处腿走动态 import（Node 直测不炸 location）", () => {
  const src = srcOf("../../src/lib/compare-view.ts");
  assert.ok(src.includes('await import("../engine")'), "studio 客户端动态 import");
  assert.ok(!/^import \{[^}]*\bstudio\b[^}]*\} from "\.\.\/engine"/m.test(src), "studio 不进静态导入图");
  assert.ok(!src.includes('from "../composer"'), "不吃 composer（那条把 engine 带进静态图）");
});

ok("对比窗单例：再开一发先把上一发收干净（不叠两层遮罩）", () => {
  const src = srcOf("../../src/lib/compare-view.ts");
  assert.ok(src.includes("closeActiveCompare()"), "openCompare 先收旧窗");
  assert.ok(src.includes("let activeOverlay"), "在飞窗有账");
  // 错误文案吃共享折法（engine-error），不再自己折一份分岔的那份
  assert.ok(src.includes('from "./engine-error"'), "errText 单一来源");
});

console.log(`compare-diff: ${n} ok`);