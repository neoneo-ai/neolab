/**
 * 完成通知判据（B3，ref: FreeVideo web/notifications.js + done_notify.js 的模式）：
 * 钉住 `lib/notifications.ts` 拆出来可 Node 直测的纯逻辑 ——
 *   1) 存储账：50 条上限 / 7 天过期一处收口（pruneNotifs），落账去重靠 `jobId:status`；
 *   2) 该不该报：终态 + 账里没落过 + 刚跑完（30 分钟内）；预装载永不通知（机会性的事不响铃）；
 *   3) 文案：标题按终态分档、副文案拼家族/产物数/提示词/错误码（错误原样不粉饰）、时间格三档。
 * 另钉接线形状：queue-panel 的终态拍挂 noteJobTerminal、壳里 initNotifications 起来、顶栏有铃铛位。
 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import {
  NOTIF_FRESH_S, NOTIF_LIMIT, NOTIF_TTL_MS,
  clearNotifs, countText, excerpt, getClearedAt, loadNotifs, markAllRead, markRead,
  notifBodyOf, notifIdOf, notifOf, notifTimeOf, notifTitleOf,
  pruneNotifs, pushNotif, shouldNotify, unreadCount,
} from "../../.tmp-m7/lib/notifications.js";

let n = 0;
const ok = (label, fn) => { fn(); n += 1; console.log(`  ok  ${label}`); };
const srcOf = (rel) => readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8");

/* ---------- localStorage 桩（存储腿在 Node 里跑得起） ---------- */
const store = new Map();
globalThis.localStorage = {
  getItem: (k) => (store.has(k) ? store.get(k) : null),
  setItem: (k, v) => { store.set(k, String(v)); },
  removeItem: (k) => { store.delete(k); },
};

/* ---------- 账本口径：上限 / 过期 / 去重键 ---------- */
ok("上限 50 条、过期 7 天、新档 30 分钟：三个数一处定死", () => {
  assert.equal(NOTIF_LIMIT, 50);
  assert.equal(NOTIF_TTL_MS, 7 * 86_400_000);
  assert.equal(NOTIF_FRESH_S, 1800);
});

ok("pruneNotifs：超 7 天的丢、过 50 条的截、坏行丢", () => {
  const now = Date.now();
  const row = (id, at) => ({ id, jobId: id, status: "succeeded", kind: "image", family: "", prompt: "", error: "", artifacts: [], page: "", at, read: false });
  const rows = [
    row("a", now),                                   // 新
    row("b", now - NOTIF_TTL_MS + 1000),             // 差一点过期：留
    row("c", now - NOTIF_TTL_MS - 1000),             // 过期：丢
    row("d", now - 86_400_000),                      // 昨天：留
    null,                                            // 坏行：丢
    { ...row("e", now), at: "not-a-number" },        // at 非数：差值 NaN 比不出「没过期」→ 当坏行丢
  ];
  const pruned = pruneNotifs(rows, now);
  assert.ok(!pruned.some((r) => r.id === "c"), "过期的丢");
  assert.ok(pruned.some((r) => r.id === "b"), "压线的留");
  assert.ok(!pruned.some((r) => r === null), "坏行丢");
  const many = Array.from({ length: 60 }, (_, i) => row(`x${i}`, now - i));
  assert.equal(pruneNotifs(many, now).length, NOTIF_LIMIT, "过档截到 50");
});

ok("去重键 = jobId:status（同一发同一终态只落一条）", () => {
  assert.equal(notifIdOf("abc123", "succeeded"), "abc123:succeeded");
  assert.equal(notifIdOf("", "failed"), ":failed");
});

/* ---------- 该不该报：终态 + 没落过 + 刚跑完；预装载永不报 ---------- */
const job = (over = {}) => ({ id: "j1", status: "succeeded", kind: "image", finished: Date.now() / 1000, ...over });

ok("shouldNotify：非终态 / 已落账 / 旧账都不报，刚跑完的终态报", () => {
  const now = Date.now() / 1000;
  assert.equal(shouldNotify(job({ status: "running" }), new Set(), now), false, "还在跑");
  assert.equal(shouldNotify(job({ status: "queued" }), new Set(), now), false, "还在排");
  assert.equal(shouldNotify(job(), new Set(["j1:succeeded"]), now), false, "账里落过了");
  assert.equal(shouldNotify(job({ finished: now - NOTIF_FRESH_S - 60 }), new Set(), now), false, "跑完太久：旧账不报");
  assert.equal(shouldNotify(job({ finished: now - NOTIF_FRESH_S + 60 }), new Set(), now), true, "压线的新账：报");
  assert.equal(shouldNotify(job({ finished: null }), new Set(), now), true, "finished 缺账：宁可多报");
  assert.equal(shouldNotify(job({ status: "failed", code: "oom" }), new Set(), now), true, "失败也报（错误原样上屏）");
  assert.equal(shouldNotify(job({ status: "cancelled" }), new Set(), now), true, "取消也报");
  assert.equal(shouldNotify(job({ id: "" }), new Set(), now), false, "没 id 不报");
});

ok("预装载永不进通知（机会性的事不响铃）", () => {
  assert.equal(shouldNotify(job({ kind: "preload" }), new Set(), Date.now() / 1000), false);
});

ok("清空对账：清空前收的尾不复活（慢轮下一拍不再把账捞回来）", () => {
  const now = Date.now() / 1000;
  const cleared = now - 30;   // 「清空」时刻：30 秒前
  // finished 在清空之前 → 不报（哪怕还在 30 分钟新鲜窗口内）
  assert.equal(shouldNotify(job({ finished: now - 60 }), new Set(), now, cleared), false,
    "清空前收的尾：压住");
  // finished 在清空之后 → 照报（清空之后新收的尾是新信息）
  assert.equal(shouldNotify(job({ finished: now - 10 }), new Set(), now, cleared), true,
    "清空后收的尾：照报");
  // finished 缺账：created 在清空前 → 压住；缺账且判不了新旧 → 宁可多报
  assert.equal(shouldNotify(job({ finished: null, created: now - 60 }), new Set(), now, cleared), false);
  assert.equal(shouldNotify(job({ finished: null }), new Set(), now, cleared), true);
  // 第 4 参缺省 = 0：没有清空史时口径不变
  assert.equal(shouldNotify(job({ finished: now - 60 }), new Set(), now), true);
});

/* ---------- 文案：标题按终态分档、副文案拼原料、时间格三档 ---------- */
ok("notifOf：行里只存原料（提示词截好、错误码原样、sidecar 不算产物）", () => {
  const row = notifOf({
    id: "j9", status: "failed", kind: "video", family: "flux2",
    request: { prompt: "a\nvery   long prompt" },
    artifacts: ["D:/out/clip.mp4", "D:/out/clip.mp4.json"],
    code: "oom", error: "CUDA out of memory",
    finished: 1, created: 0, started: null, step: 0, steps: 0, stage: "done", metrics: {},
  }, "video");
  assert.equal(row.id, "j9:failed");
  assert.equal(row.page, "video");
  assert.equal(row.error, "oom · CUDA out of memory", "错误码原样拼上，不粉饰");
  assert.deepEqual(row.artifacts, ["D:/out/clip.mp4"], "sidecar .json 不算");
  assert.equal(row.prompt, "a very long prompt", "换行折成空格");
  assert.equal(row.read, false);
});

ok("excerpt：96 字截断加省略号、空白折叠", () => {
  assert.equal(excerpt("hello world"), "hello world");
  assert.equal(excerpt("  a \n b  "), "a b");
  const long = excerpt("x".repeat(200));
  assert.equal(long.length, 97, "96 字 + 省略号");
  assert.ok(long.endsWith("…"));
});

ok("countText：视频说段、其余说张", () => {
  assert.equal(countText(1, "video"), "1 段");
  assert.equal(countText(3, "video"), "3 段");
  assert.equal(countText(1, "image"), "1 张");
  assert.equal(countText(4, "image"), "4 张");
});

ok("标题 / 副文案：终态分档 + 家族/产物数/提示词/错误拼一行", () => {
  const base = {
    id: "j1:succeeded", jobId: "j1", status: "succeeded", kind: "image", family: "flux2",
    prompt: "a cat", error: "", artifacts: ["a.png", "b.png"], page: "image", at: Date.now(), read: false,
  };
  assert.equal(notifTitleOf(base), "图片已完成");
  assert.equal(notifTitleOf({ ...base, status: "failed", kind: "video" }), "视频失败");
  assert.equal(notifTitleOf({ ...base, status: "cancelled" }), "图片已取消");
  assert.equal(notifTitleOf({ ...base, kind: "mystery" }), "mystery已完成", "认不出的 kind 原样上");
  const body = notifBodyOf(base);
  assert.ok(body.includes("flux2") && body.includes("2 张") && body.includes("a cat"), `副文案拼全：${body}`);
  const failed = notifBodyOf({ ...base, status: "failed", error: "oom · CUDA out of memory" });
  assert.ok(failed.includes("oom · CUDA out of memory"), "失败原因原样进副文案");
  assert.ok(!notifBodyOf({ ...base, artifacts: [] }).includes("张"), "没产物不摆计数");
});

ok("时间格：今天 HH:MM / 昨天 / M月D日", () => {
  const now = new Date(2026, 11, 19, 14, 30).getTime();
  const mk = (at) => ({ ...({ id: "", jobId: "", status: "", kind: "", family: "", prompt: "", error: "", artifacts: [], page: "", read: false }), at });
  assert.equal(notifTimeOf(mk(new Date(2026, 11, 19, 9, 5).getTime()), now), "09:05");
  assert.equal(notifTimeOf(mk(new Date(2026, 11, 18, 23, 0).getTime()), now), "昨天");
  assert.equal(notifTimeOf(mk(new Date(2026, 11, 15, 8, 0).getTime()), now), "12月15日");
});

/* ---------- 存储腿：落账 / 去重 / 已读 / 清空（localStorage 桩） ---------- */
ok("pushNotif 落账去重；上限在存那一头收口", () => {
  clearNotifs();
  const mk = (id, status = "succeeded") => ({
    id: notifIdOf(id, status), jobId: id, status, kind: "image", family: "f",
    prompt: "", error: "", artifacts: [], page: "", at: Date.now(), read: false,
  });
  pushNotif(mk("a"));
  pushNotif(mk("a"));                       // 同一发同一终态：顶掉不叠
  assert.equal(loadNotifs().length, 1);
  pushNotif(mk("a", "failed"));             // 同一发换个终态：是另一条
  assert.equal(loadNotifs().length, 2);
  for (let i = 0; i < 60; i += 1) pushNotif(mk(`b${i}`));
  assert.equal(loadNotifs().length, NOTIF_LIMIT, "存进 60 条也只留 50");
  assert.equal(loadNotifs()[0].jobId, "b59", "新在前");
});

ok("已读 / 未读计数 / 清空", () => {
  clearNotifs();
  const mk = (id) => ({
    id: notifIdOf(id, "succeeded"), jobId: id, status: "succeeded", kind: "image", family: "f",
    prompt: "", error: "", artifacts: [], page: "", at: Date.now(), read: false,
  });
  pushNotif(mk("a")); pushNotif(mk("b")); pushNotif(mk("c"));
  assert.equal(unreadCount(), 3);
  markRead(notifIdOf("a", "succeeded"));
  assert.equal(unreadCount(), 2);
  markAllRead();
  assert.equal(unreadCount(), 0);
  clearNotifs();
  assert.deepEqual(loadNotifs(), []);
});

ok("坏 JSON / 读不动：不炸，落空账", () => {
  store.set("neo_studio_notifs", "{not json");
  assert.deepEqual(loadNotifs(), [], "坏 JSON 当空账（内存镜像此时也是空）");
  store.delete("neo_studio_notifs");
});

/* ---------- 接线形状：面板挂账、壳起来、顶栏有铃铛位 ---------- */
ok("queue-panel 的终态拍挂 noteJobTerminal（merge 与外部作业轨两处）+ 轮询让位", () => {
  const src = srcOf("../../src/lib/queue-panel.ts");
  assert.ok(src.includes('import { noteJobTerminal, notePanelOpen } from "./notifications"'));
  assert.ok(src.includes("noteIfTerminal(prev, jobs.get(job.id))"), "实时腿：活跃进终态落账");
  assert.ok(/pullExternal[\s\S]*noteIfTerminal\(hit, jobs\.get\(job\.id\)\)/.test(src), "外部作业轨同账");
  assert.ok(src.includes("notePanelOpen(on)"), "面板轮询起停照会慢轮让位（同一份 /engine/jobs 不养两个轮询）");
});

ok("壳里起铃铛 + 慢轮；顶栏有铃铛位；引擎作业腿走动态 import（Node 可测）", () => {
  const main = srcOf("../../src/main.ts");
  assert.ok(main.includes("initNotifications("), "main.ts 要起通知中心");
  const html = srcOf("../../index.html");
  assert.ok(html.includes('id="ns-notif-toggle"'), "顶栏铃铛位");
  const notif = srcOf("../../src/lib/notifications.ts");
  assert.ok(notif.includes('await import("../engine")'), "engine 走动态 import：测试导入不炸 location");
  assert.ok(!/^import \{[^}]*\bengine\b[^}]*\} from "\.\.\/engine"/m.test(notif), "engine 不进静态导入图");
});

ok("Tauri 通知桥对着插件命令契约：notify 载荷包 options、权限认字符串态", () => {
  const notif = srcOf("../../src/lib/notifications.ts");
  // tauri-plugin-notification 2.x 的 notify 唯一参数叫 options（commands.rs）：
  // 平铺 { title, body } 会被 Tauri 按键解析直接拒 —— 载荷必须包一层。
  assert.ok(notif.includes('{ options: { title, body } }'), "notify 载荷包 options");
  // request_permission 回 PermissionState 字符串（"granted"/…），不是布尔 —— 认字符串。
  assert.ok(notif.includes('state !== "granted"'), "权限态按字符串对账");
  assert.ok(!notif.includes('request_permission")) === true'), "不拿 === true 对权限态");
});

ok("浏览器通知权限只问一发：问过不再追问、降级提示跨刷新只弹一回", () => {
  const notif = srcOf("../../src/lib/notifications.ts");
  assert.ok(notif.includes("!browserPermAsked"), "浏览器权限请求带「问过了」闸，不每发作业都弹框");
  assert.ok(notif.includes("neo_studio_notif_perm_asked"), "问过落 localStorage（跨刷新不追问）");
  assert.ok(notif.includes("neo_studio_notif_toasted"), "降级提示落 localStorage（跨刷新只弹一回）");
});

ok("清空是真清空：时刻落账，慢轮拿它对账不复活", () => {
  clearNotifs();
  assert.ok(getClearedAt() > 0, "清空时刻落账");
  const before = getClearedAt();
  // 清空前收的尾（finished 在清空时刻之前）：shouldNotify 压住
  const now = Date.now() / 1000;
  assert.equal(
    shouldNotify({ id: "jx", status: "succeeded", kind: "image", finished: (before - 5000) / 1000 }, new Set(), now, before / 1000),
    false, "清空前收的尾不复活",
  );
});

console.log(`notifications: ${n} ok`);