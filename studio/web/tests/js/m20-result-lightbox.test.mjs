/**
 * M20 出图页结果区「点开大图」判据：点一张成图走通用灯箱（与队列那一发同一套），且那圈卡框整圈摘掉。
 *
 * 报的症（用户拍）：「绘画结果区打开详情页还是跟队列中一样灯箱方式打开，并支持缩放，去掉边框」——
 * 结果区那一张图原本只有一枚「打开」直链（浏览器里看原图，不能缩放），队列里的缩略图点上去反而是灯箱。
 *
 * 口径：
 *   1) 出图页结果卡的画面可点 → lib/lightbox（滚轮缩放 0.5–5x、拖拽平移、F 全屏、Esc 关窗、点空白收窗），
 *      与队列同一出处（artifactUrl 那份直链）；
 *   2) 灯箱吃「结果区现在这一叠」（新在前），落在哪张从那张开，←/→ 在最近几发里走；
 *   3) 看片形态 `bare`：灯箱那圈卡框整圈摘掉（1px 边框 + 卡底 + 卡影 + 内层媒体区灰底全去），
 *      图直接落在遮罩上；F 全屏那一条（100vw × 100vh）压得住这一发的尺寸；
 *   4) 出片页不吃这一发：播放器自带控件与全屏，那一发点下去是要播、要拖进度条；
 *   5) 卡上的「打开」直链与「摆到画布 / 目录 / 删掉」三枚动作原样不动。
 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

let n = 0;
const ok = (label, fn) => { fn(); n += 1; console.log(`  ok  ${label}`); };

const srcOf = (rel) => readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8");
const lightboxSrc = srcOf("../../src/lib/lightbox.ts");
const composerSrc = srcOf("../../src/composer.ts");
const imageSrc = srcOf("../../src/views/image.ts");
const videoSrc = srcOf("../../src/views/video.ts");
const stylesSrc = srcOf("../../src/styles.css");
const i18nSrc = srcOf("../../src/lib/i18n-en.ts");
const pkgSrc = srcOf("../../package.json");

/** CSS 里某一条规则的原文（与 m9f 同一把尺）。 */
const rule = (selector) => {
  const at = stylesSrc.indexOf(selector);
  assert.ok(at >= 0, `styles.css 里没有 ${selector}`);
  const end = stylesSrc.indexOf("}", at);
  return stylesSrc.slice(at, end + 1);
};

/** resultCard 那一段（composer.ts）。 */
const resultCardFn = () => {
  const at = composerSrc.indexOf("export function resultCard(");
  assert.ok(at >= 0, "composer.ts 里没有 resultCard");
  const end = composerSrc.indexOf("/* ---------------- 模型家族弹窗", at);
  assert.ok(end > at, "resultCard 的边界读不到");
  return composerSrc.slice(at, end);
};

/* ---------- 共用件：灯箱吃「看片形态」 ---------- */

ok("看片形态是加出来的一档：bare 上根 class，卡片形态（compact）那条不动", () => {
  assert.ok(/bare\?: boolean;/.test(lightboxSrc), "LightboxOptions 没有 bare 这一位");
  assert.ok(/const \{[^}]*bare = false \} = opts/.test(lightboxSrc), "open() 没接住 bare");
  assert.ok(/bare \? "neo-lightbox-bare" : ""/.test(lightboxSrc), "根 class 没挂 neo-lightbox-bare");
  assert.ok(/compact \? "neo-lightbox-compact" : ""/.test(lightboxSrc), "compact 那条判定被吃掉了");
});

ok("卡框整圈摘掉：边框 / 卡底 / 卡影 / 内边距 / 圆角 + 内层媒体区灰底，一处不留", () => {
  // 带左花括号才认得准：`.neo-lightbox-bare .neo-lightbox-box` 是 `:not(.fullscreen-mode)` 那一发的前缀
  const box = rule(".neo-lightbox-bare .neo-lightbox-box {");
  for (const gone of ["border: 0", "background: transparent", "box-shadow: none", "padding: 0", "border-radius: 0"]) {
    assert.ok(box.includes(gone), `${gone} 没在 .neo-lightbox-bare .neo-lightbox-box 里摘掉`);
  }
  const stage = rule(".neo-lightbox-bare .neo-lightbox-stage");
  assert.ok(/background: transparent/.test(stage), "内层媒体区那一片灰底没摘");
  assert.ok(/border-radius: 0/.test(stage), "内层媒体区那一片圆角没摘");
});

ok("尺寸放开一档，但不压 F 全屏那一条（100vw × 100vh 还在）", () => {
  assert.ok(/\.neo-lightbox-bare \.neo-lightbox-box:not\(\.fullscreen-mode\)/.test(stylesSrc),
    "看片形态的尺寸没给 :not(.fullscreen-mode)：F 全屏会被这一发压回去");
  const size = rule(".neo-lightbox-bare .neo-lightbox-box:not(.fullscreen-mode)");
  assert.ok(/96vw/.test(size) && /94vh/.test(size), "看片形态没把尺寸放开一档");
  const full = rule(".neo-lightbox-box.fullscreen-mode");
  assert.ok(/width: 100vw; height: 100vh/.test(full), "F 全屏那一条被改动");
});

ok("缩放那一套原样：滚轮 0.5–5x、拖拽平移、Esc 与 F、点空白收窗", () => {
  assert.ok(/Math\.max\(0\.5, Math\.min\(5, this\._scale/.test(lightboxSrc), "滚轮缩放的范围被动过");
  assert.ok(/this\._panX = e\.clientX - this\._dragStartX/.test(lightboxSrc), "拖拽平移没了");
  assert.ok(/case "Escape":/.test(lightboxSrc) && /case "f":/.test(lightboxSrc), "Esc / F 两条退路被动过");
  assert.ok(/if \(this\._isBlank\(e\.target as Node\)\) this\.close\(\)/.test(lightboxSrc),
    "点空白收窗那条被改动");
});

ok("灯箱是单例：再开一发先把上一发收干净（不叠两层遮罩）", () => {
  const at = lightboxSrc.indexOf("open(opts: LightboxOptions = {})");
  const head = lightboxSrc.slice(at, at + 240);
  assert.ok(/this\.close\(\);/.test(head), "open() 起手没先 close()");
});

/* ---------- 结果卡：画面可点，且只出图页吃 ---------- */

ok("resultCard 吃 onOpenDetail：给了才让画面可点（class + click + title 三样都在）", () => {
  const fn = resultCardFn();
  assert.ok(/onOpenDetail\?: \(\) => void;/.test(fn), "resultCard 没有 onOpenDetail 这一位");
  assert.ok(/"ns-gen-artifact ns-gen-artifact-open"/.test(fn), "给了 onOpenDetail 没挂可点的 class");
  assert.ok(/on: o\.onOpenDetail \? \{ click: \(\) => o\.onOpenDetail\?\.\(\) \}/.test(fn),
    "画面没接上点开那一发");
  assert.ok(/t\("点开大图预览 · 滚轮缩放"\)/.test(fn), "可点这一发没说清点下去是什么");
});

ok("不吃 onOpenDetail 时画面原样：出片页播放器不接、不挂可点 class", () => {
  const fn = resultCardFn();
  assert.ok(/class: o\.onOpenDetail \? "[^"]*" : "ns-gen-artifact"/.test(fn),
    "不给 onOpenDetail 时图片落回原样 class 这一条没了");
  const at = videoSrc.indexOf("const clipNode = (name: string, meta: string)");
  assert.ok(at >= 0, "出片页读不到结果卡那一段");
  const block = videoSrc.slice(at, videoSrc.indexOf("/** 铺一发进结果区", at));
  assert.ok(/const isVideo = handoffKindOf\(name\) === "video"/.test(block)
    && /kind: isVideo \? "video" : "image"/.test(block),
    "出片页结果卡那一段读歪了");
  assert.ok(!block.includes("onOpenDetail"),
    "出片页也接了点开大图：播放器自带控件与全屏，那一发是要播、要拖进度条");
});

ok("可点那一发的光标先说出来（zoom-in），播放器不吃", () => {
  const cursor = rule(".ns-gen-artifact-open");
  assert.ok(/cursor: zoom-in/.test(cursor), ".ns-gen-artifact-open 没给 zoom-in 光标");
});



/* ---------- 出图页：点开一张 = 灯箱吃结果区那一叠 ---------- */

ok("出图页接上灯箱：吃结果区现在这一叠（新在前），从点开的那张开", () => {
  const at = imageSrc.indexOf("const openDetail = (name: string)");
  assert.ok(at >= 0, "出图页读不到 openDetail");
  const fn = imageSrc.slice(at, imageSrc.indexOf("  };", at));
  assert.ok(/flattenBatches\(batches\)/.test(fn), "灯箱没吃结果区那一叠（只给一张，←/→ 走不动）");
  assert.ok(/items\.findIndex\(\(it\) => it\.title === name\)/.test(fn), "起点没落在点开的那一张上");
  assert.ok(/bare: true/.test(fn), "看片形态没开：那圈卡框还在");
  assert.ok(/artifactUrl\(n\)/.test(fn), "灯箱吃的不是产物直链（与队列那份不同出处）");
  assert.ok(/Lightbox\.open\(/.test(fn), "没走通用灯箱（lib/lightbox）");
});

ok("结果卡把这一发接在画面上，三枚动作与「打开」直链原样", () => {
  const at = imageSrc.indexOf("const clipNode = (name: string, meta: string)");
  assert.ok(at >= 0, "出图页读不到结果卡那一段");
  const block = imageSrc.slice(at, imageSrc.indexOf("/** 铺一发进结果区", at));
  assert.ok(/onOpenDetail: \(\) => openDetail\(name\)/.test(block), "结果卡没接点开大图");
  assert.ok(/onPlace: \(\) => sendToCanvas/.test(block), "摆这张没了");
  assert.ok(/onOpenDir: \(\) => void openOutputDir\(\)/.test(block), "打开所在目录没了");
  assert.ok(/onDelete: \(\) => void deleteOutputFile\(name\)/.test(block), "删掉这张没了");
  const card = resultCardFn();
  assert.ok(/class: "ns-gen-open", attrs: \{ href: o\.url, target: "_blank"/.test(card),
    "卡上的「打开」直链被动过（那一发要的是浏览器里的文件）");
});

/* ---------- 闸清单与新句 ---------- */

ok("新句有英文（i18n 全量闸同跑，这里钉住这一发）", () => {
  assert.ok(/"点开大图预览 · 滚轮缩放":\s*"/.test(i18nSrc), "「点开大图预览 · 滚轮缩放」没进 i18n-en");
});

ok("闸清单：m20 进 test:js（漏了就是闸不跑）", () => {
  assert.ok(/m20-result-lightbox\.test\.mjs/.test(pkgSrc), "package.json 的 test:js 没带 m20");
});

console.log(`m20-result-lightbox: ${n} 条判据全通`);
