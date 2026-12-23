/**
 * 前端基座判据：注册表派生 / 素材类型口径 / 缓存守卫。
 * 判据口径与 docs/migration-plan.md 的 M7 一节对齐：
 *   1) 首页卡、页签、路由三处都从注册表派生，未落地的页不出入口；
 *   2) 素材类型只认扩展名，strict 认不出给 null（画布收本地文件要的正是判得出「不收」）；
 *   3) 带 TTL 的缓存会过期，显式 clear 立刻失效。
 * 跑法：npm run test:js（tsc --rootDir src --outDir .tmp-m7 编译 src/lib 那几枚，再跑本目录的判据）
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import {
  STUDIO_APPS, TAB_GROUPS, appById, homeCards, pageId, readyApps, tabAppIds, tabApps, SECTIONS,
} from "../../.tmp-m7/lib/registry.js";
import { EDIT_MODES } from "../../.tmp-m7/lib/edit-modes.js";
import { mediaKindOf, isMediaHref } from "../../.tmp-m7/lib/media-kind.js";
import { ttlCache } from "../../.tmp-m7/lib/cache.js";

const mainSrc = readFileSync(fileURLToPath(new URL("../../src/main.ts", import.meta.url)), "utf8");
const css = readFileSync(fileURLToPath(new URL("../../src/styles.css", import.meta.url)), "utf8");

let n = 0;
const ok = (label, fn) => { fn(); n += 1; console.log(`  ok  ${label}`); };

/** 同步等 ms 毫秒：TTL 判据要跨过 Date.now 的一格，异步 sleep 会把断言推到 microtask 之后。 */
const sleepSync = (ms) => {
  const view = new Int32Array(new SharedArrayBuffer(4));
  Atomics.wait(view, 0, 0, ms);
};

/* ---------- 注册表 ---------- */
ok("注册表 id 不重复", () => {
  const ids = STUDIO_APPS.map((a) => a.id);
  assert.equal(new Set(ids).size, ids.length);
});

ok("页签只出实现到位的页", () => {
  const tabs = tabAppIds();
  for (const id of tabs) {
    const app = appById(id);
    assert.ok(app, `页签 ${id} 必须有描述符`);
    assert.equal(app.ready, true, `页签 ${id} 未落地就不该出页签`);
    assert.ok(app.tab, `页签 ${id} 缺页签文字`);
  }
  // 未落地的页一律不进页签
  for (const app of STUDIO_APPS) {
    if (!app.ready) assert.ok(!tabs.includes(app.id), `${app.id} 未落地却出了页签`);
  }
});

ok("页签顺序钉死：注册表派生不能把已落地页的顺序改散", () => {
  // 基线（M5 及之前 main.ts 硬写的六页）+ M9a 的编辑页 + M9b 的素材库 + M9e 的提示词库 + M10 的画布页
  // + M11 的技能页：注册表派生必须逐位对上。
  // M11 改版：任务中心整页版删了（参考端从来没有第二张任务页，顶栏一颗钮 + 弹出面板就是任务中心）。
  // M15 续：设置从页签里退出去（参考端 app-registry.js:49 不给 tab）——顶栏右端那枚图标位 +
  // 首页那张直连卡就是入口，页签条不吃这一格宽度。
  // 本轮页签改版：画布进核心链紧跟出片；页签文字收短（生图 → 绘图、生视频 → 视频、模型库 → 模型）。
  // 监控页：进顶栏最右的一组（系统），诊断页不给首页卡。
  // M24 续：开机向导进系统组（monitor 之后），也是不给首页卡的诊断 / 装机页。
  // M30：Agent 循环进系统组（wizard 之后），不给首页卡 —— 与监控 / 向导同一档。
  // 2026-12-19：开机向导并入生成预设引导页（wizard 页删除）；预设引导进系统组顶栏一格。
  // 2026-12-23：资源四页（素材 / 提示词 / 技能 / 模型）退页签 —— 入口是首页「资源」板块直连卡。
  assert.deepEqual(tabAppIds(), ["home", "image", "edit", "video", "canvas", "monitor", "preset-guide", "agent"]);
});

ok("页签分组：核心链在左、系统组在右，组与组之间只落一条线", () => {
  const tabs = tabApps();
  assert.deepEqual(tabs.map((tab) => tab.id), tabAppIds(), "tabApps 与 tabAppIds 必须同一份顺序");
  for (const tab of tabs) {
    assert.ok(TAB_GROUPS.some((g) => g.id === tab.group), `页签 ${tab.id} 落在没有的组里：${tab.group}`);
    assert.equal(tab.label, appById(tab.id).tab, `页签 ${tab.id} 的文字不是注册表里那一枚`);
  }
  // 一组一段排完，不来回穿（穿来穿去的分组线读不出边界）
  const groups = tabs.map((tab) => tab.group);
  const runs = groups.filter((g, i) => i === 0 || groups[i - 1] !== g);
  assert.equal(new Set(groups).size, runs.length, "页签分组必须一段排完");
  assert.deepEqual(runs, ["core", "system"]);
  // 页签文字是短名：页签条是最窄的那一行，长名字挤的是创作链那几格
  assert.deepEqual(["image", "video", "canvas"].map((id) => appById(id).tab), ["绘图", "视频", "画布"]);
  // 资源四页不出页签（入口是首页「资源」板块卡）：tab 位没有，卡上的完整说法照旧
  for (const id of ["assets", "prompts", "skills", "models"]) {
    assert.equal(appById(id).tab, undefined, `资源页 ${id} 不该出页签`);
  }
  assert.equal(appById("image").title, "生成图片");
  assert.equal(appById("models").title, "模型库");
  // main.ts 只在组边界落一条 .nav-sep，样式里就一条细线（参考端 .ns-settings-sep 同一条语言）
  assert.ok(mainSrc.includes('class: "nav-sep"'), "main.ts 没在组边界落那条分组线");
  assert.ok(mainSrc.includes("tabApps()"), "main.ts 的页签不是从注册表的分组表派生");
  const plain = css.replace(/\/\*[\s\S]*?\*\//g, "");
  assert.ok(/\.nav-sep\s*\{[^}]*width:\s*1px/.test(plain), ".nav-sep 不是一条细线");
  assert.ok(!/\.nav-sep::after/.test(plain), ".nav-sep 又长出字来（线里不写字）");
});

ok("首页卡只由带板块且落地的页派生（编辑板块那一叠是模式表派生）", () => {
  const cards = homeCards();
  const modeIds = EDIT_MODES.map((m) => m.id);
  for (const [cardId, card] of Object.entries(cards)) {
    assert.equal(card.id, cardId);
    assert.ok(card.target === "page" || card.target === "edit", `卡 ${cardId} 的跳转类型不在注册表派生的两种里`);
    assert.ok(card.title.length > 0, `卡 ${cardId} 缺标题`);
    assert.ok(SECTIONS.some((s) => s.id === card.section), `卡 ${cardId} 板块不在板块表里`);
    if (card.target === "edit") {
      assert.ok(modeIds.includes(card.value), `编辑模式卡 ${cardId} 指的模式不在模式表里`);
      continue;
    }
    const app = appById(card.value);
    assert.ok(app && app.ready, `卡 ${cardId} 指向未落地的页 ${card.value}`);
  }
  for (const app of STUDIO_APPS) {
    if (!app.section || !app.ready) continue;
    assert.ok(cards[app.cardId || app.id], `页 ${app.id} 该有卡却没有`);
  }
});

ok("cardId 与页名不同处按 cardId 落键（旧版式兼容）", () => {
  const cards = homeCards();
  for (const app of STUDIO_APPS) {
    if (!app.cardId) continue;
    assert.ok(cards[app.cardId], `旧版式卡 id ${app.cardId} 必须落键`);
    assert.equal(cards[app.cardId].value, app.id);
  }
});

ok("路由认页名：未落地与不认识的页落回首页", () => {
  assert.equal(pageId("home"), "home");
  assert.equal(pageId("no-such-page"), "home");
  for (const app of STUDIO_APPS) {
    if (!app.ready) assert.equal(pageId(app.id), "home", `${app.id} 未落地应落回首页`);
  }
  assert.equal(appById("no-such-page"), null);
});

ok("ready 的页都有页签或板块（不留隐形页）", () => {
  for (const app of readyApps()) {
    assert.ok(app.tab || app.section, `页 ${app.id} 实现到位却既无页签又无板块`);
  }
});

/* ---------- 素材类型口径 ---------- */
ok("类型只认扩展名", () => {
  assert.equal(mediaKindOf("a/b/c.PNG"), "image");
  assert.equal(mediaKindOf("clip.mp4"), "video");
  assert.equal(mediaKindOf("voice.wav"), "audio");
  assert.equal(mediaKindOf("notes.txt", true), null, "strict 认不出必须给 null");
  assert.equal(mediaKindOf("notes.txt"), "image", "非 strict 沿用既有口径当图片");
  assert.equal(mediaKindOf("x.mp4&neo_token=1"), "video", "扩展名后跟 & 要认得出（缩略图直链就是这形状）");
  assert.equal(mediaKindOf("/view?path=a/b.mp4"), "video", "查询串里以扩展名收尾的要认得出");
  // 源端口径：扩展名后只认 & / # / 结尾，紧跟 ? 不认（我们的直链把 name 放在查询值里，不会出现这形状）
  assert.equal(mediaKindOf("x.mp4?neo_token=1"), "image", "源端口径：扩展名紧跟 ? 落回默认图片档");
});

ok("媒体地址判定与类型判定同口径", () => {
  assert.equal(isMediaHref("/engine/files/a.png"), true);
  assert.equal(isMediaHref("/studio/settings"), false);
});

/* ---------- 缓存守卫 ---------- */
ok("TTL 兜底 + 显式清空", () => {
  const cache = ttlCache("v");
  cache.set("k", "1");
  assert.equal(cache.get("k"), "1");
  assert.equal(cache.size, 1);
  cache.clear();
  assert.equal(cache.get("k"), undefined);
  // 过期那一发必须读不到：TTL 1ms + 同步等 8ms，跨过 Date.now 的那一格
  const stale = ttlCache(1);
  stale.set("k", "3");
  assert.equal(stale.get("k"), "3", "未过期要交回旧值");
  sleepSync(8);
  assert.equal(stale.get("k"), undefined, "过期条目不能交回旧值");
  assert.equal(stale.size, 0, "过期即从表里摘掉，不占内存");
});

console.log(` 前端基座判据 ${n} 条全通`);
