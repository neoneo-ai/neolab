/**
 * 扩展机制判据（web 侧纯逻辑）：交接总线 / 姿势交接薄壳 / 注册表动态覆盖层 /
 * 首页卡合成 / i18n 覆盖登记。
 *
 * 钉的事：
 *   1) handoff-bus 三条款：取一次就没了、TTL 过期不取、槽之间互不串；
 *   2) pose-handoff 是槽 "pose" 的薄壳：语义与总线逐字一致（edit.ts 消费不动）；
 *   3) registry 覆盖层：registerExtPage 认页名（认不出落 home），registerExtCard 进 homeCards；
 *   4) home-layout 渲染路径读「静态 + 覆盖」合成结果：扩展卡进 visibleCards；
 *   5) i18n.add 登记 EN 覆盖：缺译回落中文的口径不变（覆盖表只补 EN）。
 * 真模块加载与页渲染在宿主侧判据（host/tests/ext.test.ts）与真机冒烟里跑；本文件只钉纯逻辑。
 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import {
  HANDOFF_TTL_MS, handoffClear, handoffPeek, handoffSet, handoffTake,
} from "../../.tmp-m7/lib/handoff-bus.js";
import {
  POSE_HANDOFF_TTL_MS, clearPoseHandoff, peekPoseHandoff, poseAssetId, poseTargetMp,
  setPoseHandoff, takePoseHandoff,
} from "../../.tmp-m7/lib/pose-handoff.js";
import {
  homeCards, pageId, parseHash, registerExtCard, registerExtPage,
} from "../../.tmp-m7/lib/registry.js";
import { cardLanding, visibleCards } from "../../.tmp-m7/lib/home-layout.js";
import {
  clearExtNodeTypes, createCanvasNode, faceFor, menuRows, registerExtNodeTypes,
} from "../../.tmp-m7/lib/canvas-store.js";
import { addI18n, initLang, t } from "../../.tmp-m7/lib/i18n.js";

let n = 0;
const ok = (label, fn) => { fn(); n += 1; console.log(`  ok  ${label}`); };

ok("交接总线：取一次就没了", () => {
  handoffSet("bus-a", { v: 1 });
  assert.deepEqual(handoffTake("bus-a"), { v: 1 });
  assert.equal(handoffTake("bus-a"), null, "同一槽取了两次");
  assert.equal(handoffPeek("bus-a"), null);
});

ok("交接总线：TTL 过期不取（取走即没，过期也按没算）", () => {
  handoffSet("bus-ttl", { v: 2 });
  const late = Date.now() + HANDOFF_TTL_MS + 1;
  assert.equal(handoffTake("bus-ttl", late), null, "过期载荷没被拒掉");
  assert.equal(handoffPeek("bus-ttl"), null, "过期那发取走就该没");
  handoffSet("bus-ttl", { v: 3 });
  assert.deepEqual(handoffTake("bus-ttl", Date.now() - 10), { v: 3 });
});

ok("交接总线：槽之间互不串 + clear 只清自己", () => {
  handoffSet("bus-x", { slot: "x" });
  handoffSet("bus-y", { slot: "y" });
  handoffClear("bus-x");
  assert.equal(handoffPeek("bus-x"), null);
  assert.deepEqual(handoffPeek("bus-y"), { slot: "y" });
});

ok("姿势交接薄壳：与总线同语义（槽 pose，TTL 同值）", () => {
  assert.equal(POSE_HANDOFF_TTL_MS, HANDOFF_TTL_MS);
  const payload = { mode: "pose", id: "gallery/Pose/a.png", width: 1024, height: 1024, prompt: "lock" };
  setPoseHandoff(payload);
  assert.deepEqual(peekPoseHandoff(), payload);
  assert.deepEqual(takePoseHandoff(), payload);
  assert.equal(takePoseHandoff(), null, "取一次就没了");
  setPoseHandoff(payload);
  clearPoseHandoff();
  assert.equal(peekPoseHandoff(), null);
  assert.equal(poseAssetId("Pose", "a.png"), "gallery/Pose/a.png");
  assert.equal(poseAssetId("Pose", "gallery/Pose/b.png"), "gallery/Pose/b.png");
  assert.equal(poseTargetMp(1024, 1024), 1);
  assert.equal(poseTargetMp(0, 512), 0);
});

ok("registry 覆盖层：扩展页认页名，认不出落 home", () => {
  registerExtPage("ext-demo");
  assert.equal(pageId("ext-demo"), "ext-demo");
  assert.equal(pageId("no-such-page"), "home");
  assert.equal(parseHash("#/ext-demo?tag=x").page, "ext-demo");
  assert.deepEqual(parseHash("#/ext-demo?tag=x").query, { tag: "x" });
});

ok("registry 覆盖层：扩展卡进 homeCards（与内置卡同一形状）", () => {
  registerExtCard({ id: "ext-demo", section: "create", icon: "cube", title: "Demo", sub: "", target: "page", value: "ext-demo" });
  const cards = homeCards();
  assert.ok(cards["ext-demo"], "扩展卡没进 homeCards");
  assert.equal(cards["ext-demo"].target, "page");
  assert.equal(cards["ext-demo"].value, "ext-demo");
  // 内置卡原样在（静态表不动）
  assert.ok(cards["image"] && cards["assets"], "内置卡被动了");
});

ok("home-layout 渲染路径：扩展卡进 visibleCards（静态 + 覆盖合成）", () => {
  const cards = visibleCards("create", {});
  assert.ok(cards.some((c) => c.id === "ext-demo"), "扩展卡没进 create 板块");
  assert.ok(cards.some((c) => c.id === "image"), "内置卡丢了");
  // 卡点下去的落点：扩展页认覆盖层，不落「不在这台机器的页面表里」
  const landing = cardLanding({ id: "ext-demo", section: "create", icon: "cube", title: "Demo", sub: "", target: "page", value: "ext-demo" });
  assert.equal(landing.kind, "page", "扩展卡落点判成 missing");
  assert.equal(landing.hash, "/ext-demo");
});

ok("canvas 覆盖层：扩展节点登记进 faceFor / 菜单 / 建节点默认框，卸载回落正文面", () => {
  const report = registerExtNodeTypes([
    { type: "demo-x", title: "Demo X", w: 300, h: 200, body: "custom", menu: true, group: "text", render: () => ({}) },
    { type: "text", title: "collide builtin" },
    { type: "BAD ID" },
  ], "ext-a");
  assert.deepEqual(report.added, ["demo-x"], "登记明账不对");
  assert.equal(report.rejected.length, 2, "撞内置与坏 id 该各拒一条");
  const spec = faceFor("demo-x");
  assert.equal(spec.title, "Demo X");
  assert.equal(spec.body, "custom");
  const node = createCanvasNode("demo-x", { x: 0, y: 0 });
  assert.equal(node.title, "Demo X", "建节点默认标题没走覆盖层");
  assert.equal(node.width, 300);
  assert.ok(menuRows().some((r) => r.type === "demo-x" && r.group === "text"), "扩展行没进菜单");
  assert.ok(menuRows().some((r) => r.key === "text"), "内置菜单行丢了");
  clearExtNodeTypes("ext-a");
  assert.equal(faceFor("demo-x").body, "text", "卸载后该回落正文面");
  assert.equal(menuRows().filter((r) => r.type === "demo-x").length, 0);
});

ok("i18n：add 登记 EN 覆盖，缺译回落原文（mock en 环境）", () => {
  const store = new Map([["neo_studio_lang", "en"]]);
  globalThis.localStorage = {
    getItem: (k) => store.get(k) ?? null,
    setItem: (k, v) => store.set(k, String(v)),
    removeItem: (k) => store.delete(k),
  };
  Object.defineProperty(globalThis, "navigator", { value: { language: "en-US" }, configurable: true, writable: true });
  assert.equal(initLang(), "en");
  addI18n({ "扩展判据键": "ext check key" });
  assert.equal(t("扩展判据键"), "ext check key", "EN 覆盖没生效");
  assert.equal(t("没有这个键"), "没有这个键", "缺译回落原文");
});

console.log(`ext: ${n} checks passed`);