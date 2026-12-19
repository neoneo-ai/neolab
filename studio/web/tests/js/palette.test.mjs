/**
 * 命令面板判据（B2，ref: FreeVideo web/palette.js 的手写模糊匹配 —— neolab 版只留子序列打分骨架）：
 * 钉住 `lib/palette.ts` 的纯逻辑 ——
 *   1) 模糊打分：query 每个字符按序出现才命中；连续命中与词首命中加分；空 query 中性全收；
 *   2) 排序：分高在前、同分原序在前；副文案命中减 2 分（标题永远排在副文案前面）；
 *   3) 选中移动：↑↓ 循环绕回，从「无选中」出发往下落第一行、往上落最后一行；
 *   4) 命令收集：注册表动作按页过滤（全局常驻、页动作只在那一页），页面跳转去掉当前页、
 *      未落地的页（ready:false）不出。
 * 另钉接线形状：壳里 Ctrl+K / ? 两发都进了注册表，面板与快捷键表共用一份命令源。
 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import {
  fuzzyScore, moveSelection, paletteCommands, rankItems,
} from "../../.tmp-m7/lib/palette.js";
import { makeShortcutRegistry } from "../../.tmp-m7/lib/shortcuts.js";

let n = 0;
const ok = (label, fn) => { fn(); n += 1; console.log(`  ok  ${label}`); };
const srcOf = (rel) => readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8");

/* ---------- 模糊打分：子序列 + 连续 / 词首加分 ---------- */
ok("子序列命中才给分：有一个字符找不到 = -1", () => {
  assert.ok(fuzzyScore("gen", "Generate Image") > 0);
  assert.equal(fuzzyScore("xyz", "Generate Image"), -1);
  assert.equal(fuzzyScore("gz", "Generate"), -1, "乱序不算子序列");
  assert.equal(fuzzyScore("", "anything"), 0, "空 query 中性：全收");
  assert.equal(fuzzyScore("a", ""), -1, "空文本吃不下 query");
});

ok("连续命中比散命中分高；词首再加分", () => {
  assert.ok(fuzzyScore("ab", "ab") > fuzzyScore("ab", "aXbY"), "连着中比隔着中分高");
  assert.ok(fuzzyScore("gen", "gen image") > fuzzyScore("gen", "xgen image"), "词首命中加分");
});

ok("中文按字面子序列：生图命中「生成图片」，图生不命中", () => {
  assert.ok(fuzzyScore("生图", "生成图片") > 0);
  assert.equal(fuzzyScore("图生", "生成图片"), -1, "顺序反了不算");
});

/* ---------- 排序：分高在前、同分原序、副文案减分 ---------- */
ok("rankItems：空 query 原序全收；非空只留命中", () => {
  const items = [
    { id: "a", title: "生成图片", run: () => {} },
    { id: "b", title: "模型库", run: () => {} },
    { id: "c", title: "生成视频", run: () => {} },
  ];
  assert.deepEqual(rankItems(items, "").map((x) => x.id), ["a", "b", "c"], "空 query 原序");
  const got = rankItems(items, "生成").map((x) => x.id);
  assert.deepEqual(got, ["a", "c"], "没命中的收掉");
});

ok("标题命中排在副文案命中前面", () => {
  const items = [
    { id: "sub", title: "X", sub: "生成图片", run: () => {} },
    { id: "title", title: "生成图片", run: () => {} },
  ];
  assert.equal(rankItems(items, "生成")[0].id, "title", "标题分永远压副文案分");
});

/* ---------- 选中移动：循环绕回 ---------- */
ok("moveSelection：上下循环、从无选中出发、空表给 -1", () => {
  assert.equal(moveSelection(2, 1, 5), 3);
  assert.equal(moveSelection(4, 1, 5), 0, "往下绕回第一行");
  assert.equal(moveSelection(0, -1, 5), 4, "往上绕回最后一行");
  assert.equal(moveSelection(-1, 1, 5), 0, "无选中往下落第一行");
  assert.equal(moveSelection(-1, -1, 5), 4, "无选中往上落最后一行");
  assert.equal(moveSelection(0, 1, 0), -1, "空表无处 selectable");
});

/* ---------- 命令收集：按页过滤 + 跳转去当前页 ---------- */
ok("paletteCommands：全局动作常驻、页动作只在那一页", () => {
  const reg = makeShortcutRegistry();
  reg.register([
    { id: "queue.open", title: "打开队列", page: "", run: () => {} },
    { id: "image.submit", title: "生成", page: "image", run: () => {} },
  ]);
  const onImage = paletteCommands(reg, "image");
  assert.ok(onImage.some((x) => x.id === "queue.open"), "全局动作在哪页都出");
  assert.ok(onImage.some((x) => x.id === "image.submit"), "本页动作出");
  const onVideo = paletteCommands(reg, "video");
  assert.ok(onVideo.some((x) => x.id === "queue.open"));
  assert.ok(!onVideo.some((x) => x.id === "image.submit"), "别页动作不出");
});

ok("paletteCommands：noPalette 的键落专用命令（g 前缀跳页）不进面板", () => {
  const reg = makeShortcutRegistry();
  reg.register([
    { id: "nav.image", title: "去绘图", keys: "g i", page: "", noPalette: true, run: () => {} },
    { id: "queue.open", title: "打开队列", page: "", run: () => {} },
  ]);
  const items = paletteCommands(reg, "image");
  assert.ok(!items.some((x) => x.id === "nav.image"), "g 序列只喂键落与快捷键表，不占面板一行");
  assert.ok(items.some((x) => x.id === "queue.open"), "普通全局动作照出");
});

ok("paletteCommands：页面跳转去掉当前页、未落地的页不出", () => {
  const reg = makeShortcutRegistry();
  const jumps = paletteCommands(reg, "image").filter((x) => x.id.startsWith("page."));
  assert.ok(!jumps.some((x) => x.id === "page.image"), "当前页不再给自己出一份跳转");
  assert.ok(jumps.some((x) => x.id === "page.video"), "别的落地页照出");
  assert.ok(!jumps.some((x) => x.id === "page.director"), "导演页 ready:false 不出");
  for (const j of jumps) assert.equal(typeof j.run, "function");
});

/* ---------- 接线形状 ---------- */
ok("壳里 Ctrl+K / ? 都进了注册表；面板与快捷键表共用一份命令源", () => {
  const main = srcOf("../../src/main.ts");
  assert.ok(main.includes('id: "palette.open"') && main.includes('id: "help.shortcuts"'));
  assert.ok(main.includes('run: () => openPalette()') && main.includes('run: () => openShortcutHelp()'));
  const pal = srcOf("../../src/lib/palette.ts");
  assert.ok(pal.includes("paletteCommands(shortcuts, page)"), "面板吃注册表 + STUDIO_APPS 同一份源");
});

console.log(`palette: ${n} ok`);