/**
 * M26 分享包判据（源码契约）：结果卡 / 素材库灯箱「分享打包」+ 素材库页头「解包」，
 * engine 两条助手（下载带文件名与 missing 头、解包走 multipart），卡面样式接线。
 *
 * 宿主侧的 zip 读写 / 出处改写重嵌 / 打包解包口径由 host vitest 的 share-package.test.ts
 * 钉（含引擎 Python 侧写出的跨语言 fixture 与 routes inject），这里只钉 web 接线与文案。
 * 跑法：npm run test:js（或单发 node tests/js/m26-share-package.test.mjs）
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { EN } from "../../.tmp-m7/lib/i18n-en.js";

let n = 0;
const ok = (label, fn) => { fn(); n += 1; console.log(`  ok  ${label}`); };

const srcOf = (rel) => readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8");
const engineSrc = srcOf("../../src/engine.ts");
const resultSrc = srcOf("../../src/lib/result-actions.ts");
const composerSrc = srcOf("../../src/composer.ts");
const assetsSrc = srcOf("../../src/views/assets.ts");
const imageSrc = srcOf("../../src/views/image.ts");
const videoSrc = srcOf("../../src/views/video.ts");
const stylesSrc = srcOf("../../src/styles.css");

ok("engine 两条助手：打包下载（id 进查询串、文件名 + missing 头）与解包（multipart）", () => {
  assert.match(engineSrc, /export async function sharePackageDownload/);
  assert.match(engineSrc, /\/studio\/media\/share-package\$\{q\(\{ id \}\)\}/,
    "id 不进查询串就是打包了一个 undefined");
  assert.match(engineSrc, /x-package-missing/, "没收到的素材靠响应头点名");
  assert.match(engineSrc, /export async function importPackageUpload/);
  assert.match(engineSrc, /\/studio\/media\/import-package/);
});

ok("分享打包动作：blob 落下载 + 没收到的说破，不装都收进去了", () => {
  assert.match(resultSrc, /export async function sharePackage/);
  assert.match(resultSrc, /URL\.createObjectURL\(blob\)/);
  assert.match(resultSrc, /没在盘上、没收到/);
});

ok("结果卡与灯箱各一枚：卡面 ns-gen-share + send 图标，灯箱与复用同一条载体闸", () => {
  assert.match(composerSrc, /onShare\?: \(\) => void/);
  assert.match(composerSrc, /class: "ns-gen-share"/);
  assert.match(composerSrc, /icon\("send", 12\)/);
  assert.match(stylesSrc, /\.ns-gen-share \{/);
  assert.match(assetsSrc, /PROVENANCE_EXTS\.has\(extOf\(item\.id\)\)[\s\S]{0,900}?分享打包/,
    "灯箱两枚 + 分享都在载体闸里：wav / txt 不铺");
  assert.match(assetsSrc, /sharePackage\(item\.id\)/);
});

ok("素材库页头：解包钮 + 隐藏文件口 + 回执照实说（缺料 / 改写失败都点名）", () => {
  assert.match(assetsSrc, /iconBtn\("plus", t\("解包"\), \(\) => importInput\.click\(\)\)/);
  assert.match(assetsSrc, /importPackageUpload\(file\)/);
  assert.match(assetsSrc, /当时就没在包里，需重选/);
  assert.match(assetsSrc, /出处改写失败：素材需重选/);
});

ok("两张结果页都接上 onShare（出片页只在成片卡上）", () => {
  assert.match(imageSrc, /onShare: \(\) => void sharePackage\(artifactMediaId\(name\)\)/);
  assert.match(videoSrc, /onShare: \(\) => void sharePackage\(artifactMediaId\(name\)\)/);
});

ok("新增文案有英文（i18n 全量闸同跑，这里钉住这一发）", () => {
  for (const key of [
    "分享打包", "分享打包（产物 + 参考素材 + 清单）", "分享打包失败 {0}",
    "分享包已下载：{0}", "分享包已下载：{0}（没在盘上、没收到：{1}）",
    "解包", "解包失败 {0}", "解包完成 · 产物 {0} · 素材 {1} 件",
    "，{0} 当时就没在包里，需重选", "，出处改写失败：素材需重选",
  ]) {
    assert.ok(EN[key] && EN[key].length, `缺英文：${key}`);
  }
});

console.log(`M26 分享包 ${n} 条判据全通`);