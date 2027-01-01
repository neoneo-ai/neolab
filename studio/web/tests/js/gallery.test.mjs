/**
 * 素材库判据：占位比例 / 目录封面与元信息 / 分页游标 / 坐标与面包屑 /
 * 取用口径（后端 kind）/ 卡片契约属性。
 * 判据口径与 docs/migration-plan.md 的 M9b 一节对齐（M9g 改了排版那一发）：
 *   1) 卡片按媒体**真实比例**占位，夹在 9:16 ~ 2.5（M9h 放宽：卡里不裁，夹到哪一档就留多高黑边）：
 *      拿不到像素给竖档占位，横幅与细条夹住 —— 装箱器（lib/gallery-masonry.ts）量的是卡片真实高度；
 *   2) 装箱不在这一层：列宽 400（M9k 加宽）、最多 7 列由装箱器按容器实宽排（M9g 删掉了卡宽滑块与估高装箱）；
 *   3) 图不裁：`.ns-g-media` 是 `object-fit: contain`，卡里看的是整张图；
 *   4) 目录卡只进不出：网格里没有目录级删除钮，且与图片卡视觉分得开；
 *   5) 取用只认后端下发的 kind，前端不再判扩展名——两处各判一套是破图的老根子；
 *   6) 坐标只有一个 id：根不带尾斜杠，拆回去要能还原根与相对路径，认不出的根报错；
 *      media-dirs 起根名两拨 —— 固定四棵 + 自定义短 id（`d-…`）。
 * 出图与 take 落盘那几条要真引擎，由 scripts/smoke_m9.py 在引擎起来时跑；本文件只钉纯逻辑。
 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import {
  RATIO_MIN, RATIO_MAX, MASONRY_COLUMN_W, MASONRY_MAX_COLUMNS, mediaRatioOf,
  dirCoverFor, dirMetaText, nextOffset, matchesQuery,
  assetId, splitAssetId, crumbSegments, MEDIA_ROOT_IDS, isCustomRootId, rootOfDirId,
  KIND_DIMS,
} from "../../.tmp-m7/lib/gallery-layout.js";
import { packColumns as masonryPack } from "../../.tmp-m7/lib/gallery-masonry.js";
import { acceptsPick } from "../../.tmp-m7/lib/lib-modal.js";
import { CARD_COLUMN_WIDTH } from "../../.tmp-m7/lib/prompts-view.js";

let n = 0;
const ok = (label, fn) => { fn(); n += 1; console.log(`  ok  ${label}`); };

const srcOf = (rel) => readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8");
const gridSrc = srcOf("../../src/lib/gallery-grid.ts");
const masonrySrc = srcOf("../../src/lib/gallery-masonry.ts");
const modalSrc = srcOf("../../src/lib/lib-modal.ts");
const composerSrc = srcOf("../../src/composer.ts");
const assetsSrc = srcOf("../../src/views/assets.ts");
const stylesSrc = srcOf("../../src/styles.css");

/* ---------- 占位比例（M9g：真实比例夹上下限） ---------- */
ok("拿不到像素给竖档占位（视频未探测、非图都走这一条）", () => {
  assert.equal(mediaRatioOf(0, 0), RATIO_MIN);
  assert.equal(mediaRatioOf(100, 0), RATIO_MIN);
  assert.equal(mediaRatioOf(0, 100), RATIO_MIN);
});

ok("真实比例照抄：竖 4:5 落 0.8、方 1、横 3:2 落 1.5", () => {
  assert.equal(mediaRatioOf(200, 250), 0.8);
  assert.equal(mediaRatioOf(1000, 1000), 1);
  assert.equal(mediaRatioOf(1500, 1000), 1.5);
});

ok("极端长宽比夹住：横幅不占整屏高、细条不是一根线", () => {
  assert.equal(mediaRatioOf(4000, 1000), RATIO_MAX, "4:1 夹在 2.5");
  assert.equal(mediaRatioOf(1000, 4000), RATIO_MIN, "1:4 夹在 9:16");
  assert.ok(RATIO_MIN < 1 && RATIO_MAX > 1, "上下限必须夹得住方档");
});

ok("常见素材比例不夹：卡里不裁，夹到哪一档就留多高黑边（M9h 黑边判据）", () => {
  assert.equal(mediaRatioOf(2, 3), 2 / 3, "2:3 竖图照抄 —— 旧的 3:4 下限会把它夹出上下两条黑边");
  assert.equal(mediaRatioOf(1080, 1920), 9 / 16, "9:16 手机视频正好落在下限，不留边");
  assert.equal(mediaRatioOf(1920, 1080), 16 / 9, "16:9 视频照抄");
  assert.equal(mediaRatioOf(4, 5), 0.8, "4:5 照抄");
});

ok("瀑布流列宽与列数上限：素材页 400 / 7（M9k 加宽，词库页那一档留 280）", () => {
  assert.equal(MASONRY_COLUMN_W, 400);
  assert.equal(MASONRY_MAX_COLUMNS, 7);
  assert.equal(CARD_COLUMN_WIDTH, 280, "词库卡的主语是正文摘要，宽度不能让给封面");
});

ok("装箱器是最短列：下一张永远进当前最矮的那一列", () => {
  const { placement, height } = masonryPack([100, 100, 100, 100], 2);
  assert.deepEqual(placement.map((p) => p[0]), [0, 1, 0, 1]);
  assert.deepEqual(placement.map((p) => p[1]), [0, 0, 112, 112], "GAP 12 要算进列高");
  assert.equal(height, 212, "总高 = 最后一张的底边 − GAP");
});

ok("装箱器列高差在一张卡以内（不会一列拉到底、其余列空半屏）", () => {
  const heights = [200, 60, 60, 60, 120];
  const { placement } = masonryPack(heights, 3);
  const totals = new Array(3).fill(0);
  placement.forEach(([col, top], i) => { totals[col] = Math.max(totals[col], top + heights[i]); });
  assert.ok(Math.max(...totals) - Math.min(...totals) <= Math.max(...heights), `列高差过大：${totals}`);
});

/* ---------- 目录卡数据 ---------- */
const dirOf = (over = {}) => ({
  id: "gallery/2026/10", name: "10", kind: "dir", count: 7, modified: 1762000000,
  cover: "a.png", cover_url: "/studio/media/asset?id=gallery%2Fa.png&mode=thumb", ...over,
});

ok("目录封面吃后端下发的 cover_url：没有给空串，卡片走占位", () => {
  assert.equal(dirCoverFor(dirOf()), "/studio/media/asset?id=gallery%2Fa.png&mode=thumb");
  assert.equal(dirCoverFor(dirOf({ cover_url: "" })), "");
  assert.equal(dirCoverFor(dirOf({ cover_url: undefined })), "");
});

ok("目录那行字：条数 + 最近一次改动", () => {
  assert.match(dirMetaText(dirOf()), /^7 项 · \d{4}-\d{2}-\d{2}$/);
  assert.equal(dirMetaText(dirOf({ modified: 0 })), "7 项");
});

/* ---------- 分页游标 ---------- */
ok("分页游标：这一页填满且总数没吃完才给下一页", () => {
  assert.equal(nextOffset(0, 60, 200, true), 60);
  assert.equal(nextOffset(60, 60, 200, true), 120);
  assert.equal(nextOffset(120, 60, 200, true), 180);
  assert.equal(nextOffset(180, 20, 200, true), null, "最后一口吃完不再给");
  assert.equal(nextOffset(0, 12, 12, false), null, "没截断就没有下一页");
  assert.equal(nextOffset(0, 0, 5, true), null, "空页不给游标（防死循环）");
});

/* ---------- 搜索过滤 ---------- */
ok("搜索过滤：名字命中面大小写不敏感，空串全通", () => {
  assert.ok(matchesQuery("IMG_2048.PNG", "img_20"));
  assert.ok(matchesQuery("a/b/c.png", "B/C"));
  assert.ok(!matchesQuery("a.png", "xyz"));
  assert.ok(matchesQuery("anything", "   "));
});

/* ---------- 坐标 ---------- */
ok("坐标只有一个 id：根不带尾斜杠", () => {
  assert.equal(assetId("gallery", ""), "gallery");
  assert.equal(assetId("gallery", "2026/10"), "gallery/2026/10");
  assert.equal(assetId("input", "a.png"), "input/a.png");
});

ok("坐标拆回去要还原根与相对路径，认不出的根给 null", () => {
  assert.deepEqual(splitAssetId("gallery"), ["gallery", ""]);
  assert.deepEqual(splitAssetId("gallery/2026/10"), ["gallery", "2026/10"]);
  assert.deepEqual(splitAssetId("output/2026/10/a.png"), ["output", "2026/10/a.png"]);
  assert.deepEqual(splitAssetId("d-5fe5049b52/sub/a.png"), ["d-5fe5049b52", "sub/a.png"],
    "自定义根（M9g）也是坐标");
  assert.equal(splitAssetId("models/10"), null, "模型库不是媒体根");
  assert.equal(splitAssetId("d5fe5049b52/a.png"), null, "少了连字符的不是自定义根");
  assert.equal(splitAssetId(""), null);
});

ok("四棵固定根都在媒体根表里：切根只换坐标前缀，不碰文件系统路径", () => {
  assert.deepEqual([...MEDIA_ROOT_IDS], ["gallery", "output", "input", "cloud"]);
  for (const root of MEDIA_ROOT_IDS) {
    assert.deepEqual(splitAssetId(assetId(root, "")), [root, ""]);
    assert.deepEqual(splitAssetId(assetId(root, "x/y.png")), [root, "x/y.png"]);
  }
});

ok("自定义根认前缀不认注册表：形状闸在前端，存在闸在后端", () => {
  assert.ok(isCustomRootId("d-5fe5049b52"));
  assert.ok(!isCustomRootId("gallery"));
  assert.ok(!isCustomRootId("d5fe5049b52"));
  assert.ok(!isCustomRootId(""));
  // 跨根目录卡换根：cloud / input / d-… 三类都认，认不出给 null（enterDir 不吃它）
  assert.equal(rootOfDirId("input"), "input");
  assert.equal(rootOfDirId("cloud/dir-a"), "cloud");
  assert.equal(rootOfDirId("d-5fe5049b52"), "d-5fe5049b52");
  assert.equal(rootOfDirId("d-5fe5049b52/sub"), "d-5fe5049b52");
  assert.equal(rootOfDirId("models/x"), null);
});


ok("面包屑逐段带回根的路径：点哪段回哪层", () => {
  assert.deepEqual(crumbSegments("", "素材库"), [{ label: "素材库", rel: "" }]);
  const segs = crumbSegments("2026/10", "素材库");
  assert.deepEqual(segs.map((s) => s.rel), ["", "2026", "2026/10"]);
  assert.deepEqual(segs.map((s) => s.label), ["素材库", "2026", "10"]);
});

/* ---------- 取用口径 ---------- */
ok("取用只认后端 kind：图片编辑那扇不收视频、音频与目录", () => {
  assert.ok(acceptsPick("image", "image"));
  assert.ok(!acceptsPick("image", "video"));
  assert.ok(!acceptsPick("image", "audio"));
  assert.ok(!acceptsPick("image", "dir"));
  assert.ok(!acceptsPick("image", "text"));
  assert.ok(acceptsPick("video", "video"));
  assert.ok(!acceptsPick("video", "image"));
  assert.ok(acceptsPick("audio", "audio"));
});

ok("不传 accept 时媒体全收，目录与文本照样不收（导演页那条路透视频靠这一条）", () => {
  assert.ok(acceptsPick(null, "image"));
  assert.ok(acceptsPick(null, "video"));
  assert.ok(acceptsPick(null, "audio"));
  assert.ok(!acceptsPick(null, "dir"), "目录不是素材，取用不收");
  assert.ok(!acceptsPick(null, "text"), "文本卡走灯箱浏览，不落进素材槽位");
  assert.ok(!acceptsPick(null, ""), "没类别的不收");
});

/* ---------- 网格契约（源码判据：DOM 契约不该等跑起来才看得见） ---------- */
ok("卡片契约：取用模式认的钥匙都在网格上（id / kind / filename / subfolder）", () => {
  for (const key of [
    "neo-gallery-thumb-container", "data-filename", "data-subfolder", "data-id", "data-kind",
  ]) {
    assert.ok(gridSrc.includes(key), `网格卡片缺 ${key}`);
  }
  // 占位比例写在卡里的媒体上（不在卡片上）：卡片高度由内容给，装箱器量的才是真实高度
  assert.ok(gridSrc.includes("aspect-ratio"), "媒体没有 aspect-ratio 占位：图到位整屏往下蹿");
  assert.ok(gridSrc.includes("data-ratio"), "卡片不写 data-ratio：判据读不到占位比例");
});

ok("瀑布流契约（M9g）：装箱交给装箱器，卡宽滑块与估高装箱都删干净了", () => {
  assert.ok(assetsSrc.includes("attachMasonry"), "素材网格没接瀑布流装箱器");
  assert.ok(gridSrc.includes("MASONRY_COLUMN_W") || assetsSrc.includes("MASONRY_COLUMN_W"),
    "列宽口径不在装箱调用里");
  for (const gone of ["setCardWidth", "columnCount", "packColumns", "cardRatio", "ns-g-col"]) {
    assert.ok(!gridSrc.includes(gone), `网格里还留着 ${gone}：估高装箱没删干净`);
    assert.ok(!assetsSrc.includes(gone), `素材页里还留着 ${gone}`);
  }
  assert.ok(!assetsSrc.includes("neo_studio_asset_card_w"), "卡宽偏好还写在 localStorage 里：滑块删了它就没主了");
  assert.ok(!stylesSrc.includes(".ns-g-size"), "样式里还留着卡宽滑块那一档");
  assert.match(stylesSrc, /\.ns-g-media\s*\{[^}]*object-fit:\s*contain/,
    "卡里的图还在被裁：object-fit 该是 contain");
  assert.match(stylesSrc, /\.ns-g-grid\.neo-gallery-masonry\s*\{[^}]*position:\s*relative/,
    "装箱器写的 left/top 没有落点：容器没进绝对定位那一档");

});


ok("目录卡没有删除钮，且与图片卡视觉分得开", () => {
  const at = gridSrc.indexOf("function dirCard");
  const body = gridSrc.slice(at, gridSrc.indexOf("export function createGalleryGrid"));
  assert.ok(at > 0 && body.length > 0, "网格里没有目录卡实现");
  assert.ok(!body.includes("ns-g-del"), "目录卡画了删除钮：三棵根里都是用户自己铺的层级");
  assert.ok(body.includes("ns-g-stack"), "目录卡缺堆叠卡");
  assert.ok(!body.includes("ns-g-badge"), "目录卡还在封面上钉角标：封面是这一层的脸，图标该跟着标签那一行走");
  assert.ok(body.includes('class: "ns-g-mark"'), "云端目录卡没有云图标标记（跟着标签那一行走）");
  assert.ok(/ns-g-cached\$\{dir\.cached \? " is-on"/.test(body), "缓存标记没跟着 cached 走");
  assert.ok(!/text: dir\.cached \? t\("已缓存"\)/.test(body), "缓存标记还铺文字：这一发用户不关心，要弱成一个点");
  assert.ok(body.includes("ns-g-count"), "目录卡缺条数");
});

ok("取用一律走 take：落点吃后端交回的 path，前端不拼址、不判扩展名", () => {
  assert.ok(assetsSrc.includes("mediaTake"), "取用没走 /studio/media/take");
  for (const banned of ["inputUrl", "neo_token", "mediaKindOf", "pickFromInputDir"]) {
    assert.ok(!assetsSrc.includes(banned), `素材库页里出现了 ${banned}`);
  }
});

ok("挑素材浮层自己发加载：面板装配不铺数据，不发那一发就是一扇空窗", () => {
  const at = assetsSrc.indexOf("export function openMaterialPicker");
  const body = assetsSrc.slice(at, assetsSrc.indexOf("\n}\n", at));
  assert.ok(at > 0 && body.length > 0, "没有挑素材浮层");
  assert.ok(body.includes("void panel.refresh()"),
    "浮层没发加载：面板装配时不铺数据（连顶栏标题都在 load 里才铺），开窗就是一扇空窗");
  assert.ok(body.indexOf("win.open(") < body.indexOf("void panel.refresh()"),
    "加载发要在开窗之后：先开窗，数据到了再铺网格");
});

ok("取用收窗带缘由：先收窗再回调，把取用当取消就是选而无果", () => {
  // 外壳那两条出口（单点卡片、「取用已选」）都先 close 再回调，回调跑在 take 之前
  assert.ok(modalSrc.includes('close("pick")'), "取用出口没有以「取用」缘由收窗");
  assert.ok(/function close\(reason: CloseReason = "close"\)/.test(modalSrc),
    "收窗不吃缘由：宿主在回调那一刻只知道窗收了");
  assert.ok(/if \(onCloseCb\) onCloseCb\(reason\)/.test(modalSrc), "收窗回调没把缘由交出去");
  assert.ok(modalSrc.includes('setOnClose: (fn: ((reason: CloseReason) => void) | null)'),
    "setOnClose 的签名不认缘由");
  const at = assetsSrc.indexOf("export function openMaterialPicker");
  const body = assetsSrc.slice(at, assetsSrc.indexOf("\n}\n", at));
  assert.ok(/setOnClose\(\s*\(reason\)\s*=>/.test(body), "浮层没读收窗缘由");
  assert.ok(body.includes('reason !== "pick"'),
    "取用收窗被当取消：finish([]) 先落定，take 交回的素材被 settled 丢掉 —— 窗收了槽没填");
  assert.ok(!body.includes("byPick"), "缘由都交出来了还留着一份自记的 byPick：两条判据会打架");
});

ok("挑素材开窗直接铺全库这一类：accept 就是开窗的归类维度", () => {
  assert.ok(/initialKind:\s*o\.accept/.test(assetsSrc),
    "浮层没把 accept 喂成开窗的归类维度：开窗只剩根层那排目录卡，挑的人得先选根、再选层");
  assert.ok(/let kind = String\(o\.initialKind/.test(assetsSrc), "面板不吃开窗的归类维度");
  // 归类视图不铺目录卡：按位置看那条口必须留着（chip 的「全部」与面包屑都通着目录视图）
  assert.ok(assetsSrc.includes('text: t("全部")'), "归类 chip 少了回到目录视图那一发");
  assert.ok(/if \(kind\) \{ setKind\(""\); return; \}/.test(assetsSrc),
    "面包屑不通回目录视图：归类视图里出不去");
});

ok("素材方块默认开素材库：整块那一点就是素材库窗，本机那条口单独在「本地」小片上", () => {
  assert.ok(/if \(o\.library\) void pickLibrary\(\); else fileInput\.click\(\)/.test(composerSrc),
    "空方块那一点还直连原生选文件框：参考图弹窗默认打开的是本地窗口");
  assert.ok(composerSrc.includes('class: "ns-slot-local"'),
    "方块上没有「本地」那颗口：默认改成素材库之后，从盘上选文件就没落脚了");
  assert.ok(composerSrc.includes("[local]"), "方块里没铺上「本地」那颗口");
  assert.ok(!composerSrc.includes('class: "ns-slot-lib"'),
    "方块默认就是素材库，右下角不该再摆一颗「素材库」");
  assert.ok(stylesSrc.includes(".ns-slot-local {"), "「本地」那颗口没有样式");
  assert.ok(!stylesSrc.includes(".ns-slot-lib"), "样式里还挂着已删的那颗「素材库」小片");
  assert.ok(/\.ns-slot-cap\s*\{[^}]*top:\s*4px/.test(stylesSrc),
    "标签还钉在方块底沿：与右下角那颗口挤在同一行，参考图三个字压在加号上");
});

ok("素材库开窗那一类从 accept 认：参考视频那格不许开成图片选择器", () => {
  assert.ok(/const libKind = \(\): "image" \| "video" \| "audio" => \{/.test(composerSrc),
    "方块没有「素材库开在哪一类」这一发");
  assert.ok(/if \(o\.accept\?\.startsWith\("video"\)\) return "video";/.test(composerSrc),
    "accept 是 video/* 时素材库不开视频");
  assert.ok(/if \(o\.accept\?\.startsWith\("audio"\)\) return "audio";/.test(composerSrc),
    "accept 是 audio/* 时素材库不开音频");
  assert.ok(/kind: libKind\(\),/.test(composerSrc),
    "开窗还吃着 o.kind ?? \"image\"：参考视频那格开出来全是图，视频卡连勾选都进不了集合");
  const videoSrc = srcOf("../../src/views/video.ts");
  assert.ok(/label: t\("参考视频"\),[^\n]*accept: "video\/\*"/.test(videoSrc), "参考视频那格不吃 video/*");
  assert.ok(/label: t\("参考音频"\),[^\n]*accept: "audio\/\*"/.test(videoSrc), "参考音频那格不吃 audio/*");
});

ok("弹窗标题栏那两颗钮都看得见：最大化有图标，关闭那颗不能是空壳", () => {
  assert.ok(/ns-libmodal-close[\s\S]{0,160}\[icon\("cross", 14\)\]/.test(modalSrc),
    "关闭钮是个空壳：标题栏右端只有最大化那一发，这扇窗只能靠 Esc 和点遮罩收");
  assert.ok(/maxBtn\.replaceChildren\(icon\(maxed \? "restore" : "maximize", 14\)\)/.test(modalSrc),
    "最大化钮没有图标");
});

ok("素材卡的孩子必须进卡：先铺满 kids 再建卡（勾选框 / 文件名 / 删除钮 / 云标过去全丢在卡外）", () => {
  const fn = gridSrc.slice(gridSrc.indexOf("function assetCard"), gridSrc.indexOf("function dirCard"));
  const lastPush = fn.lastIndexOf("kids.push(");
  const cardBuild = fn.indexOf('card = el("div"');
  assert.ok(lastPush > 0, "素材卡里没有 kids.push：勾选框与文件名根本没造");
  assert.ok(cardBuild > lastPush,
    "卡先建、孩子在之后才 push：el 在创建那一刻就挂完 children，勾选框与文件名全丢在卡外（勾选取用整条路断）");
  assert.ok(fn.includes("hooks.pickable && pickOk") && fn.includes("is-nopick"),
    "取用模式里收不下的那一类还出勾选：勾进去也取不走");
  assert.ok(gridSrc.includes("acceptsPick(hooks.accept, it.kind)")
    && gridSrc.includes("accept?: PickAccept | null;"),
    "网格不吃 accept：卡片不知道自己这一扇收不收得下这一类");
});

ok("取用窗里点收不下的素材：拦下来说一句「这一格收不下」，不开灯箱", () => {
  const gate = modalSrc.slice(modalSrc.indexOf('content.addEventListener("click"'));
  assert.ok(gate.includes('card.dataset.card === "asset"') && gate.includes("pickReject(kind)"),
    "收不下的卡照旧落回卡片自己的灯箱：在挑素材里点开一张取不走的大图就是死路");
  assert.ok(modalSrc.includes("pickReject = mode.onReject || null;"), "setPickMode 没接 onReject");
  assert.ok(assetsSrc.includes("onReject: (kind: string)"),
    "挑素材没给收窗那一句：用户只看到 lightbox，不知道为什么这一发取不走");
});

ok("accept 一路贯通到网格与归类 chip：图格那一扇不铺视频那一面", () => {
  assert.ok(/const chips = accept \? all\.filter\(\(c\) => acceptsPick\(accept, c\.key\)\) : all;/.test(assetsSrc),
    "归类 chip 照旧铺全部维度：图格里摆一颗点不动的「视频 85」，点进去全是取不走的卡");
  assert.ok(/const bar = accept \? chips\.length >= 1 : kindBarVisible\(chips\);/.test(assetsSrc),
    "取用模式下一面也铺时整行被藏：「全部」（目录视图那条口）在挑素材里出不去");
  assert.ok(/createGalleryGrid\(\{[\s\S]{0,500}\n\s*accept,/.test(assetsSrc),
    "网格没吃 accept：卡片不知道自己收不收得下这一类");
});

ok("取用模式排面：收不下的卡压暗，勾选框常驻", () => {
  assert.match(stylesSrc, /\.ns-g-card\.is-nopick\s*\{[^}]*opacity/,
    "收不下的卡没压暗：用户看不出这一颗点不动");
  assert.ok(stylesSrc.includes(".ns-g-card.is-pickable .ns-g-check"),
    "勾选框只在 hover 才现：用户不知道还能勾着批量取用");
});

ok("素材库页满幅：列数跟着窗口宽度走，页壳只认页那一份 .ns-g", () => {
  assert.ok(assetsSrc.includes('panel.el.classList.add("ns-g-page")'),
    "页壳没有页级类名可认：满幅只能吃共享类名，会连浮层一起放开");
  assert.match(stylesSrc, /#app:has\(\.ns-g-page\)\s*\{[^}]*max-width:\s*none/,
    "素材库页夹在 #app 那 1180px 一档：宽屏排不出更多列");
  assert.ok(!/#app:has\(\.ns-g\)/.test(stylesSrc),
    "页壳吃共享类名 .ns-g：挑素材浮层挂进 #app 时页壳会跟着解锁");
  // 容器实宽由装箱器的 ResizeObserver 认（M9g 起网格自己不观察尺寸）
  assert.ok(masonrySrc.includes("ResizeObserver"), "装箱器不认容器实宽：拖窗口不会重排");
});


/* ---------- M9h：黑边与目录封面比例 ---------- */
ok("视频位吃视频本体：预览小片优先、静封面走 poster，不喂进缩略图（黑边判据）", () => {
  const at = gridSrc.indexOf('if (it.kind === "video")');
  const body = gridSrc.slice(at, gridSrc.indexOf('if (it.kind === "audio")'));
  assert.ok(at > 0 && body.length > 0, "网格里没有视频位实现");
  assert.ok(/src:\s*preview \|\| it\.src,/.test(body),
    "视频节点的 src 不是视频那条链：把缩略图喂进 <video> 是放不出的");
  assert.ok(/poster:\s*withThumbWidth\(it\.url, px\)/.test(body),
    "有封面时没走 poster：云端视频卡铺一片黑（poster 也要按卡面实宽取尺寸，M9k）");
  assert.ok(body.includes('preload: "metadata"'),
    "视频没 preload=metadata：不取元数据就没有 loadedmetadata，比例停在占位档 = 上下两条黑边");
});

ok("目录卡按封面自己的比例占位（M9h）：竖封面不再被压成方图", () => {
  const at = gridSrc.indexOf("function dirCard");
  const body = gridSrc.slice(at, gridSrc.indexOf("export function createGalleryGrid"));
  assert.ok(at > 0 && body.length > 0, "网格里没有目录卡实现");
  assert.ok(body.includes("cover_w") && body.includes("cover_h"), "目录卡没读封面像素：比例只能钉死方形");
  assert.ok(/mediaRatioOf\(dir\.cover_w/.test(body), "目录卡的比例没吃封面真实比例");
  assert.ok(/fitOnLoad\(coverImg,\s*known,\s*face\)/.test(body),
    "云端封面没像素时没在 load 之后把卡面改成真比例");
  assert.ok(body.includes("DIR_EMPTY_RATIO"), "没封面的目录卡没有方形占位");
});

ok("归类 chip 三面（M9h 取消文本）：旁车不是素材，chip 上不该有「文本 746」", () => {
  assert.deepEqual(KIND_DIMS, ["image", "video", "audio"]);
  assert.ok(!assetsSrc.includes('text: t("文本")'), "标签表里还留着文本那一面");
});


/* ---------- M9h：滚到底自己接下一页（滚动加载，不是点「下一页」） ---------- */
ok("滚动加载吃页自己的滚动容器：哨兵 + 观察器 + 并发闸都在", () => {
  assert.ok(assetsSrc.includes('class: "ns-g-sentinel"'), "没有滚动加载的哨兵");
  assert.ok(assetsSrc.includes("IntersectionObserver"), "哨兵没接进观察器：滚到底不会接下一页");
  assert.ok(/root:\s*scroll/.test(assetsSrc), "观察器不吃页自己的滚动容器");
  assert.ok(/rootMargin:\s*"400px"/.test(assetsSrc), "哨兵没提前量：要滚到最底沿才发请求");
  assert.ok(assetsSrc.includes("shouldLoadMore(shown, base.total, base.truncated, loading)"),
    "接下一页没走共用闸：到底还会发请求");
  assert.ok(assetsSrc.includes("loading = true") && assetsSrc.includes("loading = false"),
    "没有并发闸：一次滚动连发好几页");
});

ok("接完一页重观察哨兵：观察器只在相交状态变化那一下回调", () => {
  assert.ok(/function rearmSentinel\(\): void/.test(assetsSrc), "没有重观察这一发");
  assert.ok(/sentinelWatcher\.unobserve\(sentinel\);\s*sentinelWatcher\.observe\(sentinel\);/.test(assetsSrc),
    "重观察不是 unobserve 再 observe：哨兵还压在视野里就接不动下一页");
  assert.ok(/rearmSentinel\(\);/.test(assetsSrc), "loadMore 收尾没重观察：铺完一页停在原地");
});

ok("页壳吃满整页：滚动条落在 .ns-g-scroll 上，哨兵才进得了观察器的 root", () => {
  // 页壳没高度 → `.ns-g { height: 100% }` 的百分比落空 → 滚动条落在窗口上 →
  // 哨兵永远待在 root 里，接完一页没有新回调，用户只能去点「下一页」
  assert.match(stylesSrc, /\.ns-g\.ns-g-page\s*\{[^}]*height:\s*calc\(100vh - var\(--ns-topbar-h\)\)/,
    "素材库页壳不吃满整页：滚动加载的哨兵进不了视野");
  assert.match(stylesSrc, /\.ns-g\.ns-g-page\s*\{[^}]*overflow:\s*hidden/,
    "页壳不裁掉溢出：窗口与 .ns-g-scroll 两根滚动条抢这一发");
});

ok("有滚动加载就不铺「下一页」钮：钮只留给观察器起不来的环境", () => {
  assert.ok(/next !== null && typeof IntersectionObserver !== "function"/.test(assetsSrc),
    "「下一页」常驻：用户得找那颗钮才接得动下一页");
  assert.ok(assetsSrc.includes('text: t("上一页")'), "上一页那颗钮要留着（跳回看过的层）");
});

/* ---------- M9j：视频卡面的首帧封面与视口自动播 ---------- */
ok("视频卡面吃后端下发的两条：preview_url 上卡、静封面走 poster", () => {
  const at = gridSrc.indexOf('if (it.kind === "video")');
  const body = gridSrc.slice(at, gridSrc.indexOf('if (it.kind === "audio")'));
  assert.ok(body.includes("it.preview_url"), "视频位没读 preview_url：预览小片永远上不了卡");
  assert.ok(/const preview = it\.preview_url \|\| ""/.test(body),
    "preview_url 没兜空串：没有预览的卡会把 src 拼成 undefined");
  assert.ok(/loop:\s*"true"/.test(body), "预览不循环：卡片播完停在最后一帧");
  assert.ok(/node\.muted = true/.test(body) && /node\.playsInline = true/.test(body),
    "静音与内联播走 content attribute：WebView 反射不一致，带音轨的预览被整段拒播");
  assert.ok(/if \(preview\) observeCardPlay\(node\)/.test(body),
    "有预览位没挂视口观察：一屏视频全部同时解码抢带宽");
});

ok("视口自动播：整页一把观察器，进视野播、出视野停回第一帧", () => {
  assert.ok(gridSrc.includes("new IntersectionObserver"), "网格没有视口观察器：自动播铺不出来");
  assert.ok(/movie\.play\?\.\(\)\?\.catch/.test(gridSrc),
    "进视野没调 play()：卡片永远停在一片静封面上（用户看到的「没有自动播」）");
  assert.ok(/movie\.pause\?\.\(\)/.test(gridSrc), "出视野没停：看不见的卡一路在解码");
  assert.ok(/currentTime = 0/.test(gridSrc), "出视野不回第一帧：滚回来是停在半截的那一帧");
  assert.ok(/rootMargin/.test(gridSrc), "观察器没有 rootMargin：进视野那一刻才开始取，慢半拍");
  // 预览要现压 / 现下载：进视野那一刻多半还没解码就绪，play() 会 reject。
  // reject 完不追第二发，这一张就永久停在静封面上 —— 用户看到的「没有自动播」
  assert.ok(/function playCard/.test(gridSrc),
    "play() 没有统一的入口：被拦下没人追这一发，卡片永久静封面");
  assert.ok(/done\.catch/.test(gridSrc) && /loadeddata/.test(gridSrc),
    "被拦下没等第一帧再追：首屏那几张要现压预览的卡就永远不动");
});

ok("要少动效就不自动播：观察器不挂、角标不铺", () => {
  assert.ok(gridSrc.includes("prefers-reduced-motion: reduce"), "没读少动效偏好：这一发由不得用户");
  const at = gridSrc.indexOf("function observeCardPlay");
  const body = gridSrc.slice(at, gridSrc.indexOf("export function releaseCardPlay"));
  assert.ok(/if \(prefersReducedMotion\(\)\) return/.test(body),
    "少动效还挂观察器：那一发根本不该播");
  const card = gridSrc.slice(gridSrc.indexOf("function assetCard"),
    gridSrc.indexOf("function dirCard"));
  assert.ok(/it\.kind === "video" && !prefersReducedMotion\(\)/.test(card),
    "少动效还铺播放角标：标出来会动，那一发就不动");
});

ok("网格重铺放手观察器：旧卡不留，一路铺页不累积", () => {
  const at = gridSrc.indexOf("function paint()");
  const body = gridSrc.slice(at, gridSrc.indexOf("return {", at));
  assert.ok(body.includes("releaseCardPlay()"),
    "重铺不 disconnect：观察器强引用着上一批视频，翻页一路累积");
  assert.ok(gridSrc.includes("cardWatcher?.disconnect()"), "releaseCardPlay 没真 disconnect");
});

ok("视频角标有样式可依：落在卡面右下角，不抢勾选与删除", () => {
  assert.match(stylesSrc, /\.ns-g-kind\s*\{[^}]*position:\s*absolute/,
    "角标没有定位：跟着卡面排版走就是压在封面上的一条");
  assert.match(stylesSrc, /\.ns-g-kind\s*\{[^}]*pointer-events:\s*none/,
    "角标吃点击：点它应当点的是卡（取用 / 灯箱），不是那颗图标");
});

console.log(`\n 判据：${n} 条全过`);
