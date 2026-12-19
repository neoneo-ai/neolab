/**
 * 快捷键注册表判据（B2，ref: FreeVideo web/shortcuts.js 的模式）：
 * 钉住 `lib/shortcuts.ts` 的纯逻辑 ——
 *   1) 注册表：同 id 替换（页面重渲染不叠）、畸形条目丢而不炸；
 *   2) 组合匹配：修饰组合严格对账（裸 "k" 不吃 ctrl+k），"?" 这类字面键不吃 shift 对账
 *      （"?" 物理上就是 shift+/，精确对账反而堵死字面键）；序列（含空格）不走组合匹配；
 *   3) 序列状态机：共享首键（"g h" / "g i"）按第二键分叉，不绑死第一条；超窗作废。
 * 另钉接线形状：壳里装全局键落并登记 ctrl+k / ? / g 前缀，三页登记自己的动作。
 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import {
  SEQ_WINDOW_MS, installGlobalShortcuts, makeShortcutRegistry, matchesCombo, seqStep, shortcuts,
} from "../../.tmp-m7/lib/shortcuts.js";

let n = 0;
const ok = (label, fn) => { fn(); n += 1; console.log(`  ok  ${label}`); };
const srcOf = (rel) => readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8");

/* ---------- 注册表：同 id 替换、畸形丢而不炸 ---------- */
ok("register：同 id 替换不叠；畸形条目（没 id / 没 run）丢", () => {
  const reg = makeShortcutRegistry();
  const runA = () => {};
  const runB = () => {};
  reg.register([{ id: "a", title: "A", run: runA }, { id: "b", title: "B", run: runB }]);
  assert.equal(reg.list().length, 2);
  reg.register([{ id: "a", title: "A2", run: runB }]);
  assert.equal(reg.list().length, 2, "同 id 替换：还是两条");
  assert.equal(reg.get("a")?.title, "A2", "替换后吃新那份");
  reg.register([null, { id: "", title: "x", run: runA }, { id: "c", title: "C" }]);
  assert.equal(reg.list().length, 2, "畸形条目丢：c 没 run 不进表");
  reg.clear();
  assert.equal(reg.list().length, 0);
});

ok("模块级单例：页面与壳登记进同一份", () => {
  assert.ok(shortcuts && typeof shortcuts.register === "function");
});

/* ---------- 组合匹配 ---------- */
ok("ctrl 组合：ctrl / cmd 都算 mod；裸键不吃 ctrl", () => {
  assert.equal(matchesCombo("ctrl+k", { key: "k", ctrlKey: true }), true);
  assert.equal(matchesCombo("ctrl+k", { key: "k", metaKey: true }), true, "mac 的 cmd 同档");
  assert.equal(matchesCombo("ctrl+k", { key: "k" }), false, "没按修饰：不命中");
  assert.equal(matchesCombo("k", { key: "k", ctrlKey: true }), false, "裸键严格：ctrl+k 不吃");
  assert.equal(matchesCombo("k", { key: "k" }), true);
});

ok("多枚修饰：ctrl+shift+p 要两枚都在", () => {
  assert.equal(matchesCombo("ctrl+shift+p", { key: "p", ctrlKey: true, shiftKey: true }), true);
  assert.equal(matchesCombo("ctrl+shift+p", { key: "p", ctrlKey: true }), false);
  assert.equal(matchesCombo("alt+x", { key: "x", altKey: true }), true);
  assert.equal(matchesCombo("alt+x", { key: "x" }), false);
});

ok("字面键「?」：shift 按不按都命中（? 物理上就是 shift+/）", () => {
  assert.equal(matchesCombo("?", { key: "?", shiftKey: true }), true);
  assert.equal(matchesCombo("?", { key: "?" }), true, "shift 不精确对账：字面键才活得下来");
  assert.equal(matchesCombo("?", { key: "/" }), false, "按的是 / 不是 ?：不命中");
});

ok("大小写不敏感；序列（含空格）不走组合匹配", () => {
  assert.equal(matchesCombo("Ctrl+K", { key: "K", ctrlKey: true }), true);
  assert.equal(matchesCombo("g h", { key: "g" }), false, "序列归状态机管");
});

/* ---------- 序列状态机 ---------- */
ok("共享首键按第二键分叉：g→h 中 g h，g→i 中 g i", () => {
  const combos = ["g h", "g i"];
  let st = seqStep(null, "g", combos, 0, SEQ_WINDOW_MS);
  assert.equal(st.action, "start");
  const r1 = seqStep(st.state, "h", combos, 100, SEQ_WINDOW_MS);
  assert.equal(r1.action, "hit");
  assert.equal(r1.combo, "g h");
  st = seqStep(null, "g", combos, 0, SEQ_WINDOW_MS);
  const r2 = seqStep(st.state, "i", combos, 100, SEQ_WINDOW_MS);
  assert.equal(r2.action, "hit");
  assert.equal(r2.combo, "g i", "第二键分叉：不被第一条绑死");
});

ok("接不上 = idle（清状态）；超窗作废", () => {
  const combos = ["g h"];
  const st = seqStep(null, "g", combos, 0, SEQ_WINDOW_MS);
  assert.equal(seqStep(st.state, "x", combos, 100, SEQ_WINDOW_MS).action, "idle");
  assert.equal(seqStep(st.state, "h", combos, SEQ_WINDOW_MS + 1, SEQ_WINDOW_MS).action, "idle",
    "窗口外才接：作废");
  assert.equal(seqStep(st.state, "h", combos, SEQ_WINDOW_MS, SEQ_WINDOW_MS).action, "hit",
    "压线还在窗口内");
});

ok("三键序列：中途 continue、末位 hit；单键序列不进表", () => {
  const st = seqStep(null, "g", ["g h i"], 0, SEQ_WINDOW_MS);
  assert.equal(st.action, "start");
  const mid = seqStep(st.state, "h", ["g h i"], 100, SEQ_WINDOW_MS);
  assert.equal(mid.action, "continue");
  assert.equal(seqStep(mid.state, "i", ["g h i"], 200, SEQ_WINDOW_MS).action, "hit");
  assert.equal(seqStep(null, "g", ["g"], 0, SEQ_WINDOW_MS).action, "idle", "单键不算序列");
});

/* ---------- 接线形状 ---------- */
ok("壳里装全局键落：ctrl+k / ? / g 前缀跳页都进了注册表", () => {
  const main = srcOf("../../src/main.ts");
  assert.ok(main.includes("installGlobalShortcuts(shortcuts)"), "全局键落要装");
  assert.ok(main.includes('keys: "ctrl+k"'), "ctrl+k 开面板");
  assert.ok(main.includes('keys: "?"'), "? 开快捷键表");
  assert.ok(main.includes('keys: "g h"') && main.includes('keys: "g i"') && main.includes('keys: "g v"'),
    "g 前缀跳页三发");
  assert.ok(main.includes('id: "queue.open"'), "打开队列是全局动作");
});

ok("三页登记自己的动作（生成 / 取消 / 停止全部），同 id 替换口径", () => {
  const image = srcOf("../../src/views/image.ts");
  assert.ok(image.includes('id: "image.submit"') && image.includes('id: "image.cancel"'));
  const video = srcOf("../../src/views/video.ts");
  assert.ok(video.includes('id: "video.submit"') && video.includes('id: "video.cancel"'));
  const canvas = srcOf("../../src/views/canvas/page.ts");
  assert.ok(canvas.includes('id: "canvas.stop-all"'));
});

ok("installGlobalShortcuts 是纯接线件：输入框里裸键不触发、修饰组合照触发", () => {
  // 行为腿要 DOM（window / KeyboardEvent），Node 里只钉形状：监听装在 window 上、回卸载函数
  const src = srcOf("../../src/lib/shortcuts.ts");
  assert.ok(src.includes('window.addEventListener("keydown", onKey)'));
  assert.ok(src.includes('target.tagName === "INPUT"'), "输入框避让在");
  assert.ok(src.includes("return () => window.removeEventListener"), "回卸载函数");
});

console.log(`shortcuts: ${n} ok`);