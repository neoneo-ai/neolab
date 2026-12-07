/**
 * m9c 判据：云端素材根（第四棵根）在前端那一侧的形状。
 *
 * 口径与 m9b-gallery.test.mjs 一致：纯逻辑吃编译产物，页面契约吃源码。
 * 后端那一侧（索引缓存 / rev 失效 / 离线回落 / 原子下载）由 tests/test_cloud_root.py 钉。
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const LAYOUT = "../../.tmp-m7/lib/gallery-layout.js";
const LAYOUT_SRC = "../../src/lib/gallery-layout.ts";
const ASSETS_SRC = "../../src/views/assets.ts";
const GRID_SRC = "../../src/lib/gallery-grid.ts";
const ENGINE_SRC = "../../src/engine.ts";

const results = [];
async function ok(name, fn) {
  try {
    await fn();
    results.push([true, name]);
  } catch (exc) {
    results.push([false, `${name} :: ${exc.message}`]);
  }
}

const {
  MEDIA_ROOT_IDS, assetId, splitAssetId, isCloudRoot,
  shouldLoadMore, mergePages, dirTagsOf,
} = await import(LAYOUT);

const read = (p) => readFileSync(new URL(p, import.meta.url), "utf8");

await ok("云根进媒体根表：坐标只换前缀，splitAssetId 认得回来", () => {
  assert.ok(MEDIA_ROOT_IDS.includes("cloud"));
  assert.deepEqual(splitAssetId(assetId("cloud", "")), ["cloud", ""]);
  assert.deepEqual(splitAssetId(assetId("cloud", "A/a.png")), ["cloud", "A/a.png"]);
  assert.equal(isCloudRoot("cloud"), true);
  assert.equal(isCloudRoot("gallery"), false);
});

await ok("下一页判据：没填满 + 有总数没吃完 + 不在加载中才发", () => {
  assert.equal(shouldLoadMore(60, 200, true, false), true);
  assert.equal(shouldLoadMore(60, 200, true, true), false, "一页在飞时不许并发");
  assert.equal(shouldLoadMore(200, 200, false, false), false, "取完不给下一页");
  assert.equal(shouldLoadMore(60, 60, false, false), false);
});

await ok("接页合并：目录只认第一页那份，条目按 id 去重、总数吃后端那份", () => {
  const base = {
    id: "cloud/A", root: "cloud", path: "", dirs: [{ id: "cloud/X" }], total: 3,
    offset: 0, limit: 2, truncated: true,
    items: [{ id: "cloud/A/a.png" }, { id: "cloud/A/b.png" }],
  };
  const next = {
    ...base, offset: 2, truncated: false, total: 4,
    dirs: [{ id: "cloud/Y" }],
    items: [{ id: "cloud/A/b.png" }, { id: "cloud/A/c.png" }],
  };
  const merged = mergePages(base, next);
  assert.deepEqual(merged.items.map((it) => it.id),
    ["cloud/A/a.png", "cloud/A/b.png", "cloud/A/c.png"]);
  assert.deepEqual(merged.dirs, [{ id: "cloud/X" }], "接页不许把目录重铺一遍");
  assert.equal(merged.total, 4);
  assert.equal(merged.offset, 2);
});

await ok("云端目录卡的标签：没有 tags 给空数组，本地根的目录也一样", () => {
  assert.deepEqual(dirTagsOf({ id: "cloud/A", tags: ["prompts"] }), ["prompts"]);
  assert.deepEqual(dirTagsOf({ id: "gallery/sub" }), []);
  assert.deepEqual(dirTagsOf({ id: "cloud/A", tags: null }), []);
});

await ok("云根进页面契约：根表 / 只读闸 / 同步钮 / 状态条 / 哨兵都在", () => {
  const src = read(ASSETS_SRC);
  const layout = read(LAYOUT_SRC);
  assert.ok(/MEDIA_ROOT_IDS\s*=\s*\[\s*"gallery",\s*"output",\s*"input",\s*"cloud"/.test(layout),
    "媒体根表里没有云根");
  assert.ok(/id:\s*"material",\s*roots:\s*\[\s*"gallery",\s*"input",\s*"cloud"/.test(layout),
    "素材 tab 的取景根里没有云根（M9f 合并根：云根是素材 tab 里那张跨根卡，不是能切的根）");
  assert.ok(src.includes('cloud: t("云端素材")'), "根标签缺云端那一条");
  assert.ok(src.includes("isCloudRoot(root)"), "页面没走云根判据");
  assert.ok(src.includes("cloudRefresh"), "没有同步这一层");
  assert.ok(src.includes("cloudStatus"), "没有云端状态条");
  assert.ok(src.includes("ns-g-sentinel"), "没有滚动加载的哨兵");
  assert.ok(src.includes("IntersectionObserver"), "没有滚动加载的观察器");
  assert.ok(src.includes("loadMore"), "没有接页那条路");
  assert.ok(src.includes("云端素材是只读根"), "云根的删除闸没写文案");
  // 只读根要说做到「看不见」：详情（灯箱）里云端条目不铺「删除这条」，认的是这一条的坐标
  assert.ok(/o\.deletable && !isCloudId\(item\.id\)/.test(src), "详情里云端条目还铺「删除这条」");
  assert.ok(!/openDir\(ROOT_DIRKIND\[root\]\)/.test(src),
    "打开根目录还按全根取坐标：云根没有本地目录可开");
});

await ok("网格契约：云端目录卡有标签行与缓存点，条目卡有云图标，且云端卡没有删除钮", () => {
  const src = read(GRID_SRC);
  assert.ok(src.includes("ns-g-tags"), "云端目录卡缺标签行");
  assert.ok(src.includes("ns-g-cached"), "云端目录卡缺缓存标记");
  assert.ok(src.includes('class: "ns-g-mark"') && src.includes('icon("cloud", 11)'), "云端目录卡没有云图标标记");
  assert.ok(!src.includes("ns-g-badge"), "目录卡还在封面上钉角标");
  assert.ok(src.includes("ns-g-ondisk"), "云端条目卡缺本地/云端标记");
  assert.ok(!/text: it\.cached \? t\("已缓存"\)/.test(src), "条目卡缓存标记还铺文字：要弱成一枚淡图标");
  // 只读根做到「看不见」：卡片上也不铺删除钮，认的是这一条的坐标（归类视图里云端与本机条目混着铺）
  assert.ok(/hooks\.deletable && hooks\.onDelete && !isCloudId\(it\.id\)/.test(src), "云端条目卡还铺删除钮");
  assert.ok(src.includes("append(payload"), "网格没有接页那条口");
});

await ok("契约类型：云根进 MediaRootId，云端字段进条目与目录", () => {
  const src = read(ENGINE_SRC);
  assert.ok(src.includes('export type MediaRootId = "gallery" | "output" | "input" | "cloud"'));
  assert.ok(src.includes("cloudStatus:"), "studio 没有云端状态那条");
  assert.ok(src.includes("cloudRefresh:"), "studio 没有云端同步那条");
  assert.ok(src.includes("export interface CloudStatus"), "没有云端状态的契约类型");
  assert.ok(/cached\?: boolean/.test(src), "条目/目录没有缓存标记字段");
});

let failed = 0;
for (const [pass, name] of results) {
  console.log(`${pass ? "PASS" : "FAIL"}  ${name}`);
  if (!pass) failed += 1;
}
console.log(`m9c-cloud: ${results.length - failed}/${results.length} 通过`);
if (failed) process.exit(1);
