/**
 * M9f 灯箱「点空白收窗」判据：空白口径只有一处判定，且认得出哪些点**不算**空白。
 *
 * 钉这一发的理由很直白：灯箱是「看这一张」的窗，用户的下一发点几乎都是图旁边那一片。
 * 旧口径只认遮罩本体 —— 提示词库那套（lib/lightbox.ts）卡片铺 94vw × 92vh，遮罩只剩一圈细边；
 * 素材库那套（views/assets.ts 走 ui.ts 的 modal）是 860px 弹窗，图位 .ns-g-light-media 整片
 * 深色区都在卡片内部。两处点上去都没反应，落到用户那儿就是「灯箱点外面不收窗」。
 *
 * 口径（两处共用同一套语义，实现各一份）：
 *   1) 算空白：遮罩、卡片边缘、媒体列、媒体区四周、还没内容的侧栏、弹窗内边距；
 *   2) 不算空白：图本体 / 播放器 / 正文 / 坐标行 / 底栏按钮 / 侧栏内容 —— 那一发是要选字、要播、要按；
 *   3) 卡片上的按钮一律自挡（stopPropagation）：翻页、全屏、取用、删除不会被吃成「点空白」；
 *   4) 遮罩那一发不动：弹窗遮罩点击照旧收窗，空白口径加在弹窗里面，不替换它；
 *   5) 光标说得出这一发点下去是什么：空白 zoom-out，图本体 default，正文 text；
 *   6) 拖过一张图不算点空白：平移收尾那一下 mouseup 落在图片外时，click 的 target 会退到
 *      共同祖先（媒体区）—— 不堵这一发就是「拖个图把窗拖关」。
 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

let n = 0;
const ok = (label, fn) => { fn(); n += 1; console.log(`  ok  ${label}`); };

const srcOf = (rel) => readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8");
const lightboxSrc = srcOf("../../src/lib/lightbox.ts");
const assetsSrc = srcOf("../../src/views/assets.ts");
const uiSrc = srcOf("../../src/ui.ts");
const libModalSrc = srcOf("../../src/lib/lib-modal.ts");
const stylesSrc = srcOf("../../src/styles.css");

/** 空白判定那一段（lightbox.ts）。 */
const blankFn = () => {
  const at = lightboxSrc.indexOf("private _isBlank");
  assert.ok(at >= 0, "lightbox.ts 里没有 _isBlank 这一处判定");
  return lightboxSrc.slice(at, lightboxSrc.indexOf("private _render", at));
};

/** 素材库灯箱那一段（views/assets.ts 的 openLightbox）。 */
const openLightboxFn = () => {
  const at = assetsSrc.indexOf("function openLightbox");
  assert.ok(at >= 0, "views/assets.ts 里没有 openLightbox");
  const end = assetsSrc.indexOf("/* ---------- 删除确认", at);
  assert.ok(end > at, "openLightbox 的边界读不到");
  return assetsSrc.slice(at, end);
};

/** CSS 里某一条规则的原文。 */
const rule = (selector) => {
  const at = stylesSrc.indexOf(selector);
  assert.ok(at >= 0, `styles.css 里没有 ${selector}`);
  const end = stylesSrc.indexOf("}", at);
  return stylesSrc.slice(at, end + 1);
};

/* ---------- 提示词库那套（lib/lightbox.ts） ---------- */

ok("空白是一处判定，不是「只认遮罩本体」那一句", () => {
  assert.ok(/private _isBlank\(target: Node\): boolean/.test(lightboxSrc), "没有 _isBlank 这一处判定");
  assert.ok(/if \(this\._isBlank\(e\.target as Node\)\) this\.close\(\)/.test(lightboxSrc),
    "遮罩那一发没走空白判定");
  assert.ok(!/if \(e\.target === this\._root\) this\.close\(\)/.test(lightboxSrc),
    "还留着「只认遮罩本体」那一句：卡片铺满时等于没有这条退路");
});

ok("算空白：遮罩 / 卡片 / 媒体列 / 媒体区，四样都在名单里", () => {
  const body = blankFn();
  for (const hit of ["this._root", "this._box", "this._main", "this._stage"]) {
    assert.ok(body.includes(hit), `${hit} 不算空白`);
  }
  assert.ok(/const main = this\._main = el\(/.test(lightboxSrc), "_main 没接住那一列");
});

ok("侧栏只算「还没内容」那一段：有正文时点侧栏不收窗", () => {
  const body = blankFn();
  assert.ok(/childElementCount/.test(body), "侧栏没按内容多少收窄");
  assert.ok(/target === host/.test(body), "侧栏不在空白判定里");
});

ok("不算空白：图本体 / 底栏 / 标题 / 计数 / 尺寸都不在名单里", () => {
  const body = blankFn();
  for (const keep of ["this._media", "this._toolbar", "this._caption", "this._counter", "this._dims"]) {
    assert.ok(!body.includes(keep), `${keep} 不该算空白`);
  }
});

ok("卡片上的按钮一律自挡：翻页 / 全屏 / 关闭 / 底栏动作不被吃成空白", () => {
  const stops = (lightboxSrc.match(/e\.stopPropagation\(\)/g) || []).length;
  assert.ok(stops >= 5, `自挡只有 ${stops} 处（关闭 / 上一张 / 下一张 / 全屏 / 底栏动作各一发）`);
});

ok("拖过一张图不算点空白：平移收尾那一发不顺手收窗", () => {
  assert.ok(/private _dragged = false/.test(lightboxSrc), "没有「刚拖过」那一位");
  assert.ok(/if \(this\._dragged\) \{ this\._dragged = false; return; \}/.test(lightboxSrc),
    "点空白没让位给平移收尾：拖个图就把窗拖关了");
  const zoom = lightboxSrc.slice(lightboxSrc.indexOf("private _attachZoom"),
    lightboxSrc.indexOf("private _removeZoom"));
  assert.ok(/this\._dragged = false;/.test(zoom) && /this\._dragged = true;/.test(zoom), "平移没记「拖过」");
  assert.ok(/_resetTransform\(\): void \{[\s\S]*?this\._dragged = false/.test(lightboxSrc), "关窗没清「拖过」");
});

ok("Esc 与 F 两条退路不动：空白口径是加进来的第四条，不是替换", () => {
  assert.ok(/case "Escape":/.test(lightboxSrc), "Esc 那条没了");
  assert.ok(/case "f":/.test(lightboxSrc) && /toggleFullscreen\(\)/.test(lightboxSrc), "F 键那条没了");
  assert.ok(/document\.addEventListener\("keydown", this\._onKey\)/.test(lightboxSrc), "键盘监听没挂上");
  assert.ok(/document\.removeEventListener\("keydown", this\._onKey\)/.test(lightboxSrc), "关窗时键盘监听没摘");
});

/* ---------- 素材库那套（views/assets.ts + ui.ts 的 modal） ---------- */

ok("素材库灯箱认空白收窗：图位 / 坐标行 / 卡片本体 / 弹窗内边距，四样都算", () => {
  const fn = openLightboxFn();
  const m = fn.match(/const BLANK: Node\[\] = \[([^\]]*)\]/);
  assert.ok(m, "没有空白名单");
  assert.deepEqual(m[1].split(",").map((s) => s.trim()), ["media", "metaRows", "body"]);
  assert.ok(/onOpen: \(host, close\)/.test(fn), "空白监听没挂在弹窗内边距那一层");
  assert.ok(/BLANK\.push\(host\)/.test(fn), "弹窗内边距没算进空白");
  assert.ok(/BLANK\.includes\(e\.target as Node\)/.test(fn), "点击没按名单收窗");
});

ok("图本体与播放器 / 正文都进图位里面，不进空白名单", () => {
  const fn = openLightboxFn();
  assert.ok(/media\.appendChild\(el\("img"/.test(fn), "图片没落在图位里");
  assert.ok(/media\.appendChild\(el\("video"/.test(fn), "视频没落在图位里");
  assert.ok(/media\.appendChild\(pre\)/.test(fn), "正文没落在图位里");
  assert.ok(/ns-g-light-audio/.test(fn), "音频没落在图位里");
  const listed = fn.match(/const BLANK: Node\[\] = \[([^\]]*)\]/)[1].split(",").map((s) => s.trim());
  for (const keep of ["pre", "acts", "img", "video", "audio"]) {
    assert.ok(!listed.includes(keep), `${keep} 不该算空白`);
  }
});

ok("取用与删除那两颗钮不算空白：它们在 acts 里，不进名单", () => {
  const fn = openLightboxFn();
  assert.ok(/acts\.appendChild\(el\("button"/.test(fn), "底栏按钮没铺进 acts");
  const listed = fn.match(/const BLANK: Node\[\] = \[([^\]]*)\]/)[1].split(",").map((s) => s.trim());
  assert.ok(!listed.includes("acts"), "acts 被算进空白：点取用会连窗一起收");
});

ok("遮罩那一发不动：弹窗遮罩点击照旧收窗，空白口径加在弹窗里面", () => {
  assert.ok(/overlay\.addEventListener\("click", \(e\) => \{ if \(e\.target === overlay\) close\(\); \}\)/.test(uiSrc),
    "弹窗遮罩那条收窗被改掉了");
  assert.ok(/closeBtn\.onclick = \(e\) => \{ e\.stopPropagation\(\); close\(\); \}/.test(uiSrc), "✕ 那条没了");
  assert.ok(/if \(e\.key === "Escape" && opened\) close\(\)/.test(uiSrc), "Esc 那条没了");
});

ok("灯箱叠在浮层上时 Esc 归灯箱：浮层不抢着把自己关掉", () => {
  assert.ok(/document\.querySelector\("\.neo-lightbox"\)/.test(libModalSrc),
    "lib-modal 那条「Esc 让位给灯箱」的让位没了");
  assert.ok(/class: "neo-lightbox ns-g-light"/.test(assetsSrc),
    "素材库灯箱不再带 .neo-lightbox：让位那条认不出它");
});

/* ---------- 光标：点下去是什么，光标先说出来 ---------- */

ok("光标口径：空白 zoom-out，图本体 default，正文 text", () => {
  assert.ok(/cursor: zoom-out/.test(rule(".neo-lightbox-stage")), "提示词库灯箱媒体区没给收窗光标");
  assert.ok(/cursor: default/.test(rule(".neo-lightbox-media")), "图本体不该是收窗光标");
  assert.ok(/cursor: zoom-out/.test(rule(".ns-g-light-media")), "素材库灯箱图位没给收窗光标");
  assert.ok(/cursor: default/.test(rule(".ns-g-light-media img")), "素材库灯箱图本体不该是收窗光标");
  assert.ok(/cursor: default/.test(rule(".ns-g-light-audio")), "音频播放器不该是收窗光标");
  assert.ok(/cursor: text/.test(rule(".ns-g-light-text")), "正文该是选字光标");
});

console.log(`m9f-lightbox: ${n} 条判据全通`);
