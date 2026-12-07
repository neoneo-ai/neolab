/**
 * M9f 提示词库判据（读侧纯逻辑）：池子归属 / 显示名与分组 / 筛子与词表 / 图位与预览位的来路 /
 * 媒体位比例 / 空态 / 生图生视频交接槽。
 * 判据口径与 docs/migration-plan.md 的 M9f 一节、源端 `studio/web/prompt-library/prompt-library.js`
 * 对齐，钉的是 lib/prompts-view.ts 那一层（请求与 DOM 在 views/prompts.ts，不进 Node）：
 *   1) 池子归属只有一处出处：首段 `video/` 归视频池，其余归图像池 —— 浮层（preset-picker）与词库页
 *      吃同一个 isVideoPromptName，两处各判一套就是「同一条词两个页说法不一」的老根子；
 *   2) 卡片单位是一条提示词：预设池只读，「设封面 / 删除」在界面上不铺，后端同一处也挡；
 *   3) 一张卡的画面有三条来路（云端媒体本体 / 正文旁边的 sidecar + 指针 / 云端目录封面），
 *      卡片要缩着的那一份、灯箱要本体，两条口径必须一一相对 —— 对不上的就是「卡片清楚、放大糊」；
 *   4) 媒体位高度优先吃写封面那一步记在指针里的 w/h：卡片落位就定高，瀑布流不在画面到位之后
 *      整页重排；
 *   5) 空态分三件事：读取失败（要服务在跑）、搜索无匹配、词库真空 —— 一句「暂无」盖不住前两件；
 *   6) 交接槽只吃「页型对得上 + 没过期 + 正文非空」三条：正文不进 URL（多行上千字会把 hash 撑爆，
 *      编码来回一趟还会吃掉换行），取走即清，配 TTL 防「昨天点的词今天突然冒出来」。
 * 词库读写与送生成落盘那几条要真服务，由 scripts/smoke_m9.py 跑；本文件只钉纯逻辑与页面契约。
 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import {
  CARD_COLUMN_WIDTH, CARD_MAX_COLUMNS, COVER_SEARCH_CHARS, HANDOFF_TTL_MS, MEDIA_HEIGHT_CEIL,
  MEDIA_HEIGHT_FLOOR, PAGE_SIZE, PREVIEW_BATCH, TAG_FILTER_LIMIT,
  agoText, cardBadges, cardCoverSrc, cardOriginalSrc, cardPreviewMedia, cardTitle,
  clearPromptHandoff, cloudPreviewMedia, countText, coverSearchTerm, emptyStateText,
  filterPromptCards, groupOf, isVideoPromptName, mediaHeightRatio, peekPromptHandoff, poolOf,
  previewLine, promptDisplayName, setPromptHandoff, sortPromptCards, takePromptHandoff, topTags,
} from "../../.tmp-m7/lib/prompts-view.js";

let n = 0;
const ok = (label, fn) => { fn(); n += 1; console.log(`  ok  ${label}`); };

const srcOf = (rel) => readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8");
const promptsSrc = srcOf("../../src/views/prompts.ts");
const imageSrc = srcOf("../../src/views/image.ts");
const videoSrc = srcOf("../../src/views/video.ts");
const pickerSrc = srcOf("../../src/lib/preset-picker.ts");
const backendSrc = srcOf("../../../app/neostudio/prompts.py");
const stylesSrc = srcOf("../../src/styles.css");
const promptsViewSrc = srcOf("../../src/lib/prompts-view.ts");

const row = (name, extra = {}) => ({
  name, tags: [], source: "custom", _mtime: 1000, size: 1024, modified: 1000, ...extra,
});

/* ---------- 池子归属 ---------- */
ok("首段 video 归视频池：根下与子目录都算，复数 videos 不算", () => {
  assert.equal(isVideoPromptName("video/couple/地铁通勤"), true);
  assert.equal(isVideoPromptName("video/x"), true);
  assert.equal(isVideoPromptName("video"), true);
  assert.equal(isVideoPromptName("人物/武士"), false);
  assert.equal(isVideoPromptName("videos/x"), false, "复数不是池子标记");
  assert.equal(isVideoPromptName("a/video/x"), false, "只看首段");
  assert.equal(isVideoPromptName(""), false);
  assert.equal(poolOf("video/x"), "video");
  assert.equal(poolOf("风景/海边"), "image");
});

ok("显示名只去 video/ 那一段：子目录留着，非视频名一字不动", () => {
  assert.equal(promptDisplayName("video/couple/地铁通勤"), "couple/地铁通勤");
  assert.equal(promptDisplayName("video/x"), "x");
  assert.equal(promptDisplayName("video"), "video", "整名就是标记时不动它，不给空标题");
  assert.equal(promptDisplayName("人物/武士"), "人物/武士");
  assert.equal(promptDisplayName(""), "");
  assert.equal(groupOf("人物/武士"), "人物");
  assert.equal(groupOf("武士"), "", "根条目没有分组");
  assert.equal(groupOf("video/couple/地铁通勤"), "couple", "分组跟着去掉池子标记");
  assert.equal(groupOf("video/a/b/c"), "a/b");
});

ok("卡片标题只写名字本身：目录段在筛子与 title 属性里，标题行不重复一遍", () => {
  assert.equal(cardTitle("人物/武士"), "武士");
  assert.equal(cardTitle("video/couple/地铁通勤"), "地铁通勤");
  assert.equal(cardTitle("武士"), "武士");
  assert.equal(cardTitle(""), "");
});

/* ---------- 排序与筛子 ---------- */
ok("排序三档：最新在前 / 最早在前 / 名称按去标记后的显示名", () => {
  const rows = [
    row("b/旧", { _mtime: 100 }),
    row("a/新", { _mtime: 300 }),
    row("video/z/中", { _mtime: 200 }),
  ];
  assert.deepEqual(sortPromptCards(rows).map((r) => r.name), ["a/新", "video/z/中", "b/旧"]);
  assert.deepEqual(sortPromptCards(rows, "old").map((r) => r.name), ["b/旧", "video/z/中", "a/新"]);
  assert.deepEqual(sortPromptCards(rows, "name").map((r) => r.name), ["a/新", "b/旧", "video/z/中"],
    "名称吃显示名：video/ 那一段不参与排序，否则视频池永远排在字母表前面");
  assert.deepEqual(sortPromptCards(rows, "没这一档").map((r) => r.name), ["a/新", "video/z/中", "b/旧"],
    "认不出的档位回落默认（最新在前），不给空列表");
  assert.deepEqual(sortPromptCards(null).map((r) => r.name), [], "空列表照给空数组");
  assert.equal(sortPromptCards([row("x", { _mtime: undefined, modified: 55 })])[0].modified, 55,
    "_mtime 缺时吃 modified 排，不塌成 0 沉底");
});

const rows = [
  row("人物/武士", { tags: ["武士", "写实"], source: "custom", _mtime: 300 }),
  row("风景/海边", { source: "presets", _mtime: 100 }),
  row("video/couple/地铁通勤", { tags: ["日常"], _mtime: 200 }),
  row("配方条目", { isRecipe: true, _mtime: 400 }),
  row("", { _mtime: 500 }),
];

ok("筛子四排 + 搜索：配方条目与无名条目不入池，预设池那一枚筛得出来", () => {
  assert.deepEqual(filterPromptCards(rows).map((r) => r.name),
    ["人物/武士", "video/couple/地铁通勤", "风景/海边"],
    "默认最新在前，isRecipe 与空名不入池");
  assert.equal(filterPromptCards(rows, { pool: "video" }).length, 1);
  assert.equal(filterPromptCards(rows, { pool: "image" }).length, 2);
  assert.equal(filterPromptCards(rows, { source: "presets" })[0]?.name, "风景/海边");
  assert.equal(filterPromptCards(rows, { tag: "武士" })[0]?.name, "人物/武士");
  assert.equal(filterPromptCards(rows, { tag: "没有这一颗" }).length, 0);
  assert.equal(filterPromptCards(rows, { pool: "video", query: "武士" }).length, 0,
    "两池互不吃掉对方的命中");
  assert.equal(filterPromptCards(null).length, 0);
});

ok("搜索命中面：去标记后的全名（含目录段）与标签都算命中，大小写不敏感", () => {
  assert.equal(filterPromptCards(rows, { query: "武士" })[0]?.name, "人物/武士");
  assert.equal(filterPromptCards(rows, { query: "人物" }).length, 1, "目录段也算命中");
  assert.equal(filterPromptCards(rows, { query: "写实" }).length, 1, "标签也算命中");
  assert.equal(filterPromptCards(rows, { query: "couple" }).length, 1, "去标记后的路径段算命中");
  assert.equal(filterPromptCards(rows, { query: "COUPLE" }).length, 1, "大小写不敏感");
  assert.equal(filterPromptCards(rows, { query: "  海边  " }).length, 1, "首尾空白吃掉");
  assert.equal(filterPromptCards(rows, { query: "" }).length, 3, "空查询全过");
  assert.equal(filterPromptCards(rows, { query: "月光" }).length, 0);
});

ok("标签词表：按出现次数从多到少，只铺前 limit 颗；没有标签就不铺", () => {
  const many = [
    row("a", { tags: ["甲", "乙"] }),
    row("b", { tags: ["甲"] }),
    row("c", { tags: ["甲", "丙"] }),
    row("d", { tags: [] }),
  ];
  assert.deepEqual(topTags(many), ["甲", "乙", "丙"], "甲三次于前，乙丙各一次保持条目里的先后");
  assert.deepEqual(topTags(many, 2), ["甲", "乙"]);
  assert.deepEqual(topTags([]), []);
  assert.deepEqual(topTags(null), []);
  assert.equal(TAG_FILTER_LIMIT, 14);
});

ok("卡上那两枚徽标：预设/自定义 说得清改不改得动，图像/视频 说得清给哪一池用", () => {
  assert.deepEqual(cardBadges(row("人物/武士", { source: "custom" })), ["自定义", "图像"]);
  assert.deepEqual(cardBadges(row("x", { source: "presets" })), ["预设", "图像"]);
  assert.deepEqual(cardBadges(row("video/x", { source: "presets" })), ["预设", "视频"]);
  assert.deepEqual(cardBadges(null), ["自定义", "图像"], "条目读不到也不给 undefined 上屏");
});

ok("多久前只到「月」这一档：分钟级对这一页没有意义", () => {
  const day = 86400;
  const now = Math.floor(Date.now() / 1000);
  assert.equal(agoText(now), "今天");
  assert.equal(agoText(now - day), "昨天");
  assert.equal(agoText(now - 10 * day), "10 天前");
  assert.equal(agoText(now - 95 * day), "3 个月前");
  assert.match(agoText(0), /个月前$/, "时间读不到也报得出一句话");
});


/* ---------- 摘要与出图搜索词 ---------- */
ok("摘要压成一行：折行吃成空格（钳长度是后端那一发的事）", () => {
  assert.equal(previewLine("  一条\n两行的\t词  "), "一条 两行的 词");
  assert.equal(previewLine("短"), "短");
  assert.equal(previewLine(""), "");
  assert.equal(previewLine(null), "");
});

ok("出图搜索词取正文首行，夹到素材库读得到的长度里", () => {
  assert.equal(coverSearchTerm("一条提示词\n第二行"), "一条提示词");
  assert.equal(coverSearchTerm("  首行带空白  \n第二行"), "首行带空白");
  assert.equal(coverSearchTerm("a".repeat(COVER_SEARCH_CHARS + 40)).length, COVER_SEARCH_CHARS);
  assert.equal(coverSearchTerm(""), "");
  assert.equal(COVER_SEARCH_CHARS, 60);
});

ok("常量与后端同值：摘要批量超过就是后端默默截断，卡上少一行摘要", () => {
  assert.equal(PREVIEW_BATCH, 60, "与 app/neostudio/prompts.py 的 PREVIEW_MAX_NAMES 同值");
  assert.match(backendSrc, /PREVIEW_MAX_NAMES\s*=\s*60/);
  assert.equal(PAGE_SIZE, 24);
  assert.equal(CARD_COLUMN_WIDTH, 280);
  assert.equal(CARD_MAX_COLUMNS, 7);
  assert.equal(HANDOFF_TTL_MS, 120000);
});

/* ---------- 图位与预览位的来路 ---------- */
const cloudImage = { filename: "a.png", subfolder: "cloud/d", type: "image", src: "/raw/a.png", url: "/thumb/a.png" };
const cloudMovie = { filename: "m.mp4", subfolder: "cloud/d", type: "video", preview: true, src: "/raw/m.mp4", preview_src: "/prev/m.mp4" };

ok("卡片图位三条来路按优先级：云端媒体本体 → sidecar → 云端目录封面，都没有就不铺图位", () => {
  assert.equal(cardCoverSrc(row("人物/武士", { media: cloudImage })), "/thumb/a.png",
    "云端那张图是这条真正的产物，走缩略图代理");
  assert.equal(cardCoverSrc(row("人物/武士", { media: { ...cloudImage, url: "" } })), "/raw/a.png",
    "缩略图没有就退本体，不留空图位");
  const sidecar = cardCoverSrc(row("人物/武士", { cover: "武士.jpg", cover_v: 123 }));
  assert.ok(sidecar.startsWith("/studio/prompts/cover?"), sidecar);
  assert.ok(sidecar.includes("v=123"), "封面 mtime 进缓存键：换封面就换这一位");
  assert.equal(cardCoverSrc(row("人物/武士", { dir_cover: { filename: "c.jpg", cover_url: "/dc.jpg" } })), "/dc.jpg");
  assert.equal(cardCoverSrc(row("人物/武士", { dir_cover: { cover_url: "/dc.jpg" } })), "",
    "目录封面没有文件名就当没有这一位：只给 URL 的形状后端不会下发");
  assert.equal(cardCoverSrc(row("人物/武士")), "");
  assert.equal(cardCoverSrc(null), "");
});

ok("预览位两条链都认，缺一就不铺：云端走 480p 小片，本地走封面指针那条成片", () => {
  const cloud = row("video/x", { cover: "x.jpg", media: cloudMovie });
  assert.deepEqual(cardPreviewMedia(cloud), { media: cloudMovie, src: "/prev/m.mp4", original: "/raw/m.mp4" },
    "卡片要小片，灯箱要原片");
  assert.equal(cardPreviewMedia(row("人物/武士", { cover: "x.jpg", media: cloudMovie })), null,
    "图像池的条目不播云端小片：预览是发布时压给视频池的");
  assert.equal(cardPreviewMedia(row("video/x", { media: cloudMovie })), null,
    "没有封面当 poster 就不铺预览：视频位不能没有第一帧");
  assert.equal(cardPreviewMedia(row("video/x", { cover: "x.jpg", media: { ...cloudMovie, preview: false } })), null,
    "云端没配 480p 预览就不铺");
  const local = { filename: "v.mp4", subfolder: "cloud/d", kind: "video", src: "/raw/v.mp4" };
  assert.deepEqual(cardPreviewMedia(row("人物/武士", { cover: "x.jpg", cover_media: local })),
    { media: local, src: "/raw/v.mp4", original: "/raw/v.mp4" },
    "指针说这张封面是那条视频截出来的就播它：池子筛子不决定一张封面的来路");
  assert.equal(cardPreviewMedia(row("人物/武士", { cover_media: local })), null, "没有封面就没有预览位");
  assert.equal(cardPreviewMedia(row("人物/武士", { cover: "x.jpg", cover_media: { ...local, cached: false } })), null,
    "本机没缓存那条成片、又没预览小片就不铺预览：播它每张卡都要吃一发 404，落一张静封面就好");
  // M9j：镜像下来的那条视频，卡片播发布侧压好的 480p 小片（`preview_src`），原片那条只交给灯箱
  const uncached = { ...local, preview_src: "/prev/v.mp4", cached: false };
  assert.deepEqual(cardPreviewMedia(row("人物/武士", { cover: "x.jpg", cover_media: uncached })),
    { media: uncached, src: "/prev/v.mp4", original: "/prev/v.mp4" },
    "原片没缓存也铺得出预览：小片比原片小一到两个数量级，灯箱那一位退回小片");
  const cachedMovie = { ...local, preview_src: "/prev/v.mp4" };
  assert.deepEqual(cardPreviewMedia(row("人物/武士", { cover: "x.jpg", cover_media: cachedMovie })),
    { media: cachedMovie, src: "/prev/v.mp4", original: "/raw/v.mp4" },
    "卡片要小片、灯箱要原片：两条各归各的，不把 2MB 原片挂上卡片");
  assert.match(backendSrc, /media_row\["preview_src"\]/,
    "后端从不发 preview_src：词库页那条预览链永远铺不出预览（用户看到的「没有自动播」）");
  assert.equal(cardPreviewMedia(row("人物/武士", { cover: "x.jpg", cover_media: { ...local, kind: "image" } })), null,
    "指针指的是图就不是预览位");
  assert.equal(cloudPreviewMedia(row("video/x", { cover: "x.jpg", media: cloudImage })), null, "云端图像不是预览");
});

ok("灯箱那一张与卡片一一相对：只把缩着的那一份换成本体", () => {
  assert.equal(cardOriginalSrc(row("人物/武士", { media: cloudImage })), "/raw/a.png", "卡片走缩略图，灯箱走本体");
  const pointer = { filename: "c.png", subfolder: "cloud/d", kind: "image", src: "/raw/c.png", url: "/thumb/c.png" };
  assert.equal(cardOriginalSrc(row("人物/武士", { cover: "x.jpg", cover_media: pointer })), "/raw/c.png",
    "指针指的那张图就是封面本体");
  assert.equal(cardOriginalSrc(row("人物/武士", { cover: "x.jpg", cover_v: 7, cover_media: { ...pointer, cached: true } })),
    "/raw/c.png", "本机缓存了原文件就走本体");
  const uncached = cardOriginalSrc(row("人物/武士", { cover: "x.jpg", cover_v: 7, cover_media: { ...pointer, cached: false } }));
  assert.ok(uncached.startsWith("/studio/prompts/cover?") && uncached.includes("v=7"),
    "云端原文件没缓存：`local=1` 那条直链显式 404，灯箱退回 sidecar 那张，不铺破图");
  const sidecar = cardOriginalSrc(row("人物/武士", { cover: "x.jpg", cover_v: 7 }));
  assert.ok(sidecar.startsWith("/studio/prompts/cover?") && sidecar.includes("v=7"), sidecar);
  assert.equal(cardOriginalSrc(row("人物/武士", { dir_cover: { filename: "c.jpg", src: "/raw/c.jpg", cover_url: "/dc.jpg" } })),
    "/raw/c.jpg", "目录封面也分本体与缩略图");
  assert.equal(cardOriginalSrc(row("人物/武士", { dir_cover: { filename: "c.jpg", cover_url: "/dc.jpg" } })), "/dc.jpg");
  assert.equal(cardOriginalSrc(row("人物/武士")), "", "三条来路都没有就不给空 URL 让灯箱播一张坏图");
});

ok("媒体位高度夹档：横版裁到 3/4 卡宽，竖版整宽最长 2 倍卡宽；尺寸不合法给 0（不写样式）", () => {
  assert.equal(MEDIA_HEIGHT_FLOOR, 0.75);
  assert.equal(MEDIA_HEIGHT_CEIL, 2);
  assert.equal(mediaHeightRatio(4, 3), 0.75, "16:9 这类横版裁到下限");
  assert.equal(mediaHeightRatio(1, 1), 1);
  assert.equal(mediaHeightRatio(9, 16), 16 / 9, "9:16 整幅进位");
  assert.equal(mediaHeightRatio(1, 40), 2, "长截图不铺成长条");
  assert.equal(mediaHeightRatio(0, 100), 0);
  assert.equal(mediaHeightRatio(100, 0), 0);
  assert.equal(mediaHeightRatio(NaN, 100), 0);
});

/* ---------- 计数与空态 ---------- */
ok("顶栏那一行数的是筛出来的那一叠（countText 只数交进去的那一份）", () => {
  assert.equal(countText(rows), "5 条", "整份列表数五条");
  assert.equal(countText(filterPromptCards(rows)), "3 条", "筛过那一叠三条");
  assert.equal(countText([]), "0 条");
  assert.equal(countText(null), "0 条");
});

ok("空态分三件事：读取失败 > 这一叠有东西（不写空态）> 搜索无匹配 > 词库真空", () => {
  assert.equal(emptyStateText({ note: "服务没起来", query: "x", total: 0 }), "服务没起来");
  assert.equal(emptyStateText({ query: "x", total: 3 }), "",
    "筛出来的那一叠有东西时不写空态：空态行只服务空网格");
  assert.match(emptyStateText({ query: "x", total: 0 }), /无匹配/);
  assert.match(emptyStateText({ total: 0 }), /空的/, "词库真空要点名「是空的」");
  assert.match(emptyStateText({}), /生成面板/, "词库真空要说清东西从哪来");
});


/* ---------- 生图 / 生视频交接槽 ---------- */
ok("空正文不进槽：点了个空文件不该把生图页填成空框", () => {
  clearPromptHandoff();
  assert.equal(setPromptHandoff("image", ""), false);
  assert.equal(setPromptHandoff("image", "  \n\t "), false);
  assert.equal(peekPromptHandoff(), null);
});

ok("槽按页型分：生图那一发不会被生视频页取走，取走即清", () => {
  clearPromptHandoff();
  assert.equal(setPromptHandoff("image", "一条 多行\n提示词", "人物/武士"), true);
  assert.equal(takePromptHandoff("video"), null, "页型对不上不取走");
  assert.equal(peekPromptHandoff()?.kind, "image", "对不上的那份留着给它的页");
  const got = takePromptHandoff("image");
  assert.equal(got?.text, "一条 多行\n提示词", "换行原样带过去，不经 URL 编码");
  assert.equal(got?.name, "人物/武士");
  assert.equal(takePromptHandoff("image"), null, "取走即清，第二次是空的");
});

ok("TTL：过期那一发作废，不会「昨天点的词今天突然冒出来」", () => {
  clearPromptHandoff();
  setPromptHandoff("video", "昨天的词", "video/x");
  assert.equal(takePromptHandoff("video", Date.now() + HANDOFF_TTL_MS + 1000), null);
  assert.equal(peekPromptHandoff(), null, "过期这一发也照清");
  setPromptHandoff("video", "刚点的词", "video/x");
  assert.equal(takePromptHandoff("video", Date.now() + HANDOFF_TTL_MS - 1000)?.text, "刚点的词");
});

/* ---------- 页面契约 ---------- */
ok("词库页吃源端那一副版式类：卡片 / 媒体位 / 摘要 / 标签 / 底栏 / 骨架都在", () => {
  for (const cls of ["ns-pl-grid", "ns-pl-card", "ns-pl-media", "ns-pl-cover", "ns-pl-preview",
    "ns-pl-excerpt", "ns-pl-tags", "ns-pl-tag", "ns-pl-badge", "ns-pl-foot", "ns-pl-actions",
    "ns-pl-chip", "ns-pl-search", "ns-pl-skel", "ns-pl-more", "ns-pl-note", "ns-pl-tile",
    "ns-pl-count", "ns-pl-refresh"]) {
    assert.ok(promptsSrc.includes(cls), `缺 ${cls}`);
  }
  assert.ok(!/ns-pw-/.test(promptsSrc), "不留第二套私有类名：版式口径只有一处");
  assert.ok(promptsSrc.includes("attachMasonry(grid, CARD_COLUMN_WIDTH, CARD_MAX_COLUMNS)"),
    "瀑布流吃素材页那一份装箱与列数上限");
});

ok("词库页满幅：列数跟着窗口宽度走，版式类在样式里都有落点", () => {
  assert.match(stylesSrc, /#app:has\(\.ns-prompt-library\)\s*\{[^}]*max-width:\s*none/,
    "不夹在 #app 那 1180px 一档：宽屏排得出几列就排几列");
  const used = new Set((promptsSrc + promptsViewSrc).match(/ns-pl-[a-z0-9-]+/g) ?? []);
  assert.ok(used.size >= 30, `版式类抽取失效：只认到 ${used.size} 枚`);
  const missing = [...used].filter((cls) => !stylesSrc.includes(`.${cls}`));
  assert.deepEqual(missing, [], `版式类在 styles.css 里没有落点：${missing.join(" ")}`);
});

ok("列表到位之前铺骨架，滚到底才追加下一屏：一屏 24 张，底部那一行说清还剩多少", () => {
  assert.ok(promptsSrc.includes("ns-pl-skel"), "没有骨架卡");
  assert.ok(promptsSrc.includes("PAGE_SIZE"), "一屏条数走 prompts-view 那一处");
  assert.ok(promptsSrc.includes("IntersectionObserver"), "滚到底与预览位挂 src 都靠观察者");
  assert.ok(promptsSrc.includes("shown < rows.length"), "底部那一行还在视野里就接着补下一屏");
});

ok("云端预设只读：设封面与删除这两颗钮在卡上与灯箱里都不铺，口径还写在界面上", () => {
  assert.ok(/it\.source !== "presets"/.test(promptsSrc), "卡片那一层挡了");
  assert.ok(promptsSrc.includes('if (it.source !== "presets")'), "灯箱底栏那一层挡了");
  assert.ok(promptsSrc.includes("ns-pl-readonly") && promptsSrc.includes('t("云端预设只读")'),
    "不铺删除钮就要说得出为什么没有：界面上铺了只读那一行");
  assert.ok(stylesSrc.includes(".ns-pl-readonly"), "只读那一行在样式里有落点");
  assert.ok(promptsSrc.includes("promptsSetCover") && promptsSrc.includes("promptsDelete"),
    "写侧两条都接了后端");
  assert.match(backendSrc, /@routes\.post\("\/studio\/prompts\/set_cover"\)/);
  assert.match(backendSrc, /@routes\.post\("\/studio\/prompts\/delete"\)/);
  assert.ok(backendSrc.includes("prompts_readonly_pool"), "后端同一处也挡：换个入口照样改不动云端预设");
});

ok("删除要按两次：第一颗只点名，重画即 disarm", () => {
  assert.ok(promptsSrc.includes("armedDelete"), "没有两段式确认");
  assert.ok(promptsSrc.includes('armedDelete = "";   // 重画即 disarm'),
    "armed 的那一发不能挂到重画后的卡片上");
});

ok("封面只挑图片：本端没有视频抽帧那条口，会动的封面走云端镜像那条指针", () => {
  assert.ok(promptsSrc.includes('accept: "image"'), "素材库开窗只放行图片");
  assert.ok(promptsSrc.includes("src.id"), "坐标吃 take 交回的 id（name 少一段根名）");
  assert.ok(promptsSrc.includes("coverSearchTerm"), "开窗先铺这条的出图搜索词");
});

ok("送生成走交接槽，不走 URL：正文多行上千字，hash 撑不住也不吃换行", () => {
  assert.ok(promptsSrc.includes("setPromptHandoff"));
  assert.ok(!/location\.hash\s*=.*prompt=/.test(promptsSrc), "不把正文塞进 hash");
  assert.ok(imageSrc.includes('takePromptHandoff("image")'), "生图页取走 image 那一发");
  assert.ok(videoSrc.includes('takePromptHandoff("video")'), "生视频页取走 video 那一发");
});

ok("卡片整张开灯箱：←/→ 只在当前筛子那叠有画面的卡之间翻，侧栏吃异步面板", () => {
  assert.ok(promptsSrc.includes("Lightbox.open"), "没有灯箱入口");
  assert.ok(promptsSrc.includes("is-viewable"), "文字位卡片不进这一叠");
  assert.ok(/async function lightboxPanel[\s\S]*Promise<HTMLElement \| null>/.test(promptsSrc),
    "侧栏读不到正文就不占位");
  assert.ok(promptsSrc.includes("preview ? preview.original : cardOriginalSrc(it)"),
    "灯箱播的是本体，不是卡片那一格那一发");
});

ok("刷新那一发先重拉云端索引再重读列表：只重读列表，云端刚发布的卡可以整天不动", () => {
  assert.ok(promptsSrc.includes("cloudRefresh"), "没有重拉云端索引这一发");
  assert.ok(promptsSrc.includes("loadList()"), "重拉完照重读列表");
  assert.ok(promptsSrc.includes("refresh.disabled"), "在飞时这颗钮收着：一发在路上就不排第二发");
});

ok("池子规则只有一处出处：浮层与词库页共用 prompts-view 的判定", () => {
  assert.ok(pickerSrc.includes('from "./prompts-view"'), "浮层吃 prompts-view");
  assert.ok(pickerSrc.includes("isVideoPromptName") || pickerSrc.includes("poolOf"));
  assert.ok(!/split\("\s*\/"\s*\)\[0\]\s*===\s*"video"/.test(pickerSrc), "浮层不再自己判首段 video");
});

ok("后端条目形状与前端读法逐位对得上：cover / _mtime / dir_cover.filename", () => {
  assert.match(backendSrc, /row\["cover"\]\s*=\s*cover\.name/, "卡片图位认 cover");
  assert.ok(backendSrc.includes('"_mtime"'), "排序与「多久前」认 _mtime");
  assert.match(backendSrc, /row\["dir_cover"\][\s\S]{0,120}"filename": thumb_rel\.rsplit/,
    "目录封面带 filename：前端认有文件名才算有一张图位");
  assert.match(backendSrc, /@routes\.get\("\/studio\/prompts\/cover"\)/);
  assert.ok(backendSrc.includes("max-age=0, must-revalidate"),
    "封面缓存不能 immutable：一年期会把重启窗口里那次失败钉死在 URL 上");
});

console.log(`m9e-prompts: ${n} 条判据全通`);

