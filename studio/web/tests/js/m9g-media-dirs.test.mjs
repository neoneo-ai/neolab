/**
 * M9g 自定义目录判据（前端侧契约）：一条挂进来的目录是**一条真根**，不是一份预览。
 *
 * 坐标形状 `d-<10 hex>/<相对名>` —— 首段仍是根名，M9b 那套单坐标寻址（`parse_id` /
 * `files.resolve_in` / `splitAssetId`）一行都不新增。这一发钉的是「两拨根名在前端怎么合流」：
 *   1) 形状闸在前端与后端 `parse_id`（认前缀），存在闸在后端 `root_dir`（摘掉的根显式报错）；
 *   2) 自定义根的名字与「在不在」只有后端知道（注册表在 `studio_config.json`），
 *      面包屑读的是 `/studio/media/roots` 现给的那一份，不是写死的四棵；
 *   3) 挂 / 摘只在素材库页的「管理素材目录」弹窗里 —— 挑素材那扇浮层不开这一发；
 *   4) 摘掉只摘配置：前后端都不碰磁盘（目录里是用户自己的文件）；
 *   5) 归类计数含自定义根（后端 `tab_roots`），产物 tab 不含；
 *   6) 注册表不进设置页白名单：它是素材库的账，不是「设置项」。
 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import {
  CUSTOM_ROOT_PREFIX, assetId, isCustomRootId, rootOfDirId, splitAssetId,
  isMaterialRoot, tabOfRoot,
} from "../../.tmp-m7/lib/gallery-layout.js";

let n = 0;
const ok = (label, fn) => { fn(); n += 1; console.log(`  ok  ${label}`); };

const srcOf = (rel) => readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8");
const engineSrc = srcOf("../../src/engine.ts");
const assetsSrc = srcOf("../../src/views/assets.ts");
const gridSrc = srcOf("../../src/lib/gallery-grid.ts");
const stylesSrc = srcOf("../../src/styles.css");

const CUSTOM = "d-5fe5049b52";

/* ---------- 坐标：两拨根名合流 ---------- */
ok("自定义根认前缀：形状闸在前端，与后端 parse_id 同一口径", () => {
  assert.equal(CUSTOM_ROOT_PREFIX, "d-");
  assert.ok(isCustomRootId(CUSTOM));
  assert.ok(!isCustomRootId("gallery"));
  assert.ok(!isCustomRootId("d"));
  assert.ok(!isCustomRootId("dd-1"));
});

ok("自定义坐标拆得回去：根名是短 id，相对段照旧是 posix 相对路径", () => {
  assert.deepEqual(splitAssetId(assetId(CUSTOM, "")), [CUSTOM, ""]);
  assert.deepEqual(splitAssetId(assetId(CUSTOM, "sub/a.png")), [CUSTOM, "sub/a.png"]);
  assert.deepEqual(splitAssetId(`${CUSTOM}/a/b/c.mp4`), [CUSTOM, "a/b/c.mp4"]);
  // 形状闸只认前缀（与后端 parse_id 逐字同口径）：存不存在由后端 root_dir 把关
  assert.deepEqual(splitAssetId("d-/a.png"), ["d-", "a.png"]);
});

ok("跨根目录卡换根：自定义卡与云端 / 输入卡同一条路（enterDir 只吃 id 首段）", () => {
  assert.equal(rootOfDirId(CUSTOM), CUSTOM);
  assert.equal(rootOfDirId(`${CUSTOM}/2026/10`), CUSTOM);
  assert.equal(rootOfDirId("input"), "input");
  assert.equal(rootOfDirId("cloud/dir-a"), "cloud");
});

ok("自定义根归素材 tab：只读闸与同步钮的显示跟着这一条，产物 tab 不收它", () => {
  assert.equal(tabOfRoot(CUSTOM), "material");
  assert.ok(isMaterialRoot(CUSTOM));
  assert.equal(tabOfRoot("output"), "output");
});

/* ---------- 前端契约：API 与页 ---------- */
ok("API 三条在位：读账本 / 挂 / 摘，坐标一律后端拼", () => {
  assert.ok(/mediaDirs:\s*\(\) => call[^\n]*"\/studio\/media\/dirs"/.test(engineSrc), "缺 mediaDirs");
  assert.ok(engineSrc.includes("mediaDirAdd") && engineSrc.includes('action: "add"'), "缺挂入那一发");
  assert.ok(engineSrc.includes("mediaDirRemove") && engineSrc.includes('action: "remove"'), "缺摘掉那一发");
  assert.ok(engineSrc.includes("custom?: boolean"), "根表不认自定义标记");
  assert.ok(/source\?:\s*"local" \| "oss" \| "custom"/.test(engineSrc), "目录卡不认 custom 来源");
});

ok("管理弹窗只在素材库页开：挑素材那扇浮层不改库的根", () => {
  assert.ok(assetsSrc.includes("function openDirManager"), "没有目录管理弹窗");
  assert.ok(assetsSrc.includes("o.manageDirs"), "弹窗没有页级开关");
  assert.ok(assetsSrc.includes("createAssetsPanel({ deletable: true, manageDirs: true })"),
    "素材库页没开这一发");
  const pickAt = assetsSrc.indexOf("export function openMaterialPicker");
  const pickBody = assetsSrc.slice(pickAt, pickAt + 1400);
  assert.ok(pickAt > 0 && !pickBody.includes("manageDirs"), "挑素材浮层也开了管理入口：挑的人不该改根");
  // 摘完挂完重读三样：根表、归类计数、这一页
  const at = assetsSrc.indexOf("async function afterChange");
  const body = assetsSrc.slice(at, assetsSrc.indexOf("\n  }", at));
  assert.ok(at > 0 && body.includes("loadRoots") && body.includes("loadCounts") && body.includes("load()"),
    "目录改动后没有重读根表 / 计数 / 这一页");
  assert.ok(assetsSrc.includes("if (!isKnownRoot(root))"), "正在看的根被摘掉没有落回 tab 根");
});

ok("根名从后端读：面包屑与打开根目录都吃 rootLabel，不写死四棵", () => {
  assert.ok(assetsSrc.includes("const rootLabel"), "根名没有从根表现读");
  assert.ok(assetsSrc.includes("crumbSegments(rel, rootLabel(root))"), "面包屑还吃写死的根名表");
  assert.ok(assetsSrc.includes("await loadRoots()"), "根表没在刷新第一发读");
});

ok("自定义目录卡：写明它是挂进来的，且没有删除钮", () => {
  const at = gridSrc.indexOf("function dirCard");
  const body = gridSrc.slice(at, gridSrc.indexOf("export function createGalleryGrid"));
  assert.ok(at > 0 && body.length > 0, "网格里没有目录卡实现");
  assert.ok(body.includes('dir.source === "custom"'), "自定义卡不写来源标签");
  assert.ok(!body.includes("ns-g-del"), "目录卡画了删除钮");
  assert.ok(stylesSrc.includes(".ns-g-tag.is-custom"), "自定义标签没有样式");
});

console.log(`\nM9g 判据：${n} 条全过`);

