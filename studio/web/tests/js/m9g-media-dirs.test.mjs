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
const dirsPy = srcOf("../../../app/neostudio/media_dirs.py");
const mediaPy = srcOf("../../../app/neostudio/media.py");
const settingsPy = srcOf("../../../app/neostudio/settings.py");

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

/* ---------- 后端契约：注册表与两条接口 ---------- */
ok("注册表形状：短 id 由路径归一键哈希得来，摘掉只摘配置", () => {
  assert.ok(dirsPy.includes('ID_PREFIX = "d-"'), "前缀不在后端那一侧写死");
  assert.ok(/ID_HEX_LEN\s*=\s*10/.test(dirsPy), "哈希长度不是 10 位");
  assert.ok(/DIRS_MAX\s*=\s*24/.test(dirsPy), "自定义目录没有条数上限");
  assert.ok(dirsPy.includes("def add_dir") && dirsPy.includes("def remove_dir"), "挂 / 摘两条不在");
  // 摘掉只摘配置：这一发里不许出现删文件的调用
  const at = dirsPy.indexOf("def remove_dir");
  const body = dirsPy.slice(at, dirsPy.indexOf("def dirs_payload", at));
  assert.ok(at > 0 && body.length > 0, "摘目录的实现不在");
  for (const banned of ["os.remove", "shutil.rmtree", "unlink", "rmdir"]) {
    assert.ok(!body.includes(banned), `摘目录里出现了 ${banned}：目录里是用户自己的文件`);
  }
  // UNC 不调 resolve()：共享掉线时它会抛进事件循环（源端踩过，worker 直接退出）
  const keyAt = dirsPy.indexOf("def dir_key");
  const keyBody = dirsPy.slice(keyAt, dirsPy.indexOf("def fixed_dir_keys", keyAt));
  assert.ok(keyBody.includes('startswith(r"\\\\")'), "UNC 没有单独走字符串归一");
  assert.ok(/\.lower\(\)/.test(keyBody), "归一键没有小写化：同一条目录会得两个键");
});

ok("根闸两拨合流：root_dir 认注册表，摘掉的根显式报错不给空页", () => {
  assert.ok(/head not in ROOTS and not media_dirs\.is_custom_id\(head\)/.test(mediaPy),
    "parse_id 不认自定义根：挂进来的目录在前端就是非法坐标");
  assert.ok(mediaPy.includes("def root_dir_strict"), "没有严格取根的那一条：调用点会拿 None 去拼路径");
  assert.ok(mediaPy.includes('files.FileError("media_root_unknown"'),
    "摘掉的根没有显式错误码：前端只会看到一张空页");
  assert.ok(mediaPy.includes("media_dirs.custom_dir(root_id)"), "root_dir 不查注册表");
});

ok("两条接口在位：GET 读账本，POST 只认 add / remove", () => {
  assert.ok(mediaPy.includes('@routes.get("/studio/media/dirs")'), "缺 GET /studio/media/dirs");
  assert.ok(mediaPy.includes('@routes.post("/studio/media/dirs")'), "缺 POST /studio/media/dirs");
  assert.ok(mediaPy.includes('("add", "remove")'), "action 没有闸");
  // 根表带 custom 标记：前端面包屑的名字与「在不在」都从这一条读
  assert.ok(mediaPy.includes("media_dirs.dirs_payload()"), "roots 不合并自定义根");
  // 归类视图含自定义根，产物 tab 不含
  assert.ok(mediaPy.includes("def tab_roots") && mediaPy.includes('tab == "material"'),
    "归类扫描没并入自定义根：chip 数的是三棵根，挂进来的不算");
  assert.ok(mediaPy.includes("for root_id in tab_roots(tab)"), "kind_scan 还在吃写死那张表");
});

ok("注册表不进设置页白名单：它是素材库的账，不是设置项", () => {
  const at = settingsPy.indexOf("EDITABLE =");
  const block = settingsPy.slice(at, settingsPy.indexOf("\n", settingsPy.indexOf(")", at)));
  assert.ok(at > 0, "设置白名单不在");
  assert.ok(!block.includes("media_dirs"), "media_dirs 进了设置白名单：两处都能写同一份账");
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

