/**
 * M26 分享包判据（源码契约）：结果卡 / 素材库灯箱「分享打包」+ 素材库页头「解包」，
 * engine 两条助手（下载带文件名与 missing 头、解包走 multipart），卡面样式接线；
 * 另钉结果卡「续接此段」（continuation 记录 id 自动带入「续接自」）的接线与文案。
 *
 * 宿主侧的 zip 读写 / 出处改写重嵌 / 打包解包口径由 host vitest 的 share-package.test.ts
 * 钉（含引擎 Python 侧写出的跨语言 fixture 与 routes inject），这里只钉 web 接线与文案。
 * 跑法：npm run test:js（或单发 node tests/js/m26-share-package.test.mjs）
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { EN } from "../../.tmp-m7/lib/i18n-en.js";
import { restoreBatches } from "../../.tmp-m7/lib/job-stream.js";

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

ok("续接此段：resultCard 给 onContinue 才铺胶囊钮，出片页成片卡接 fillContFrom（记录 id 自动带入 chip）", () => {
  assert.match(composerSrc, /onContinue\?: \(\) => void/);
  assert.match(composerSrc, /class: "ns-gen-cont"/);
  assert.match(stylesSrc, /\.ns-gen-cont\s*[,{]/);
  assert.match(stylesSrc, /\.ns-cont-chip \{/);
  assert.match(videoSrc, /onContinue: \(\) => void fillContFrom\(cont\)/);
  assert.match(videoSrc, /const contChip = el\("div", \{ class: "ns-cont-chip"/, "出片页没有「续接自」chip");
  assert.match(videoSrc, /caps\.continuation !== true/, "能力位没门控");
  assert.match(videoSrc, /payload\.continue_from = contSource/, "提交没带续接源");
  assert.match(videoSrc, /snapMetrics\?\.continuation_record/, "结果卡不从作业快照取记录 id");
  assert.ok(!videoSrc.includes("contInput"), "手贴记录 id 的输入格撤下了（前端不这么用），不该回流");
  for (const key of [
    "续接此段", "续接此段：把记录 id 带进「续接自」，接着生成下一段",
    "续接自：{0}", "清除续接",
    "当前家族不支持续接链（能力位 capabilities.continuation）",
    "记录 id 已不可得（引擎重启或记录被逐出），续不上这一段",
    "已带入记录 id：{0}",
  ]) {
    assert.ok(EN[key] && EN[key].length, `缺英文：${key}`);
  }
});

ok("卡面链信息：恢复卡 meta 带续接标记（历史行 request.continue_from）；活卡带续接段号；成片卡读真实时长", () => {
  const rows = [{
    job_id: "j1", kind: "video", family: "minimax_h3", status: "succeeded", page: "video",
    artifacts: ["2026-12-15/seg1.mp4"],
    request: {
      family: "minimax_h3", width: 480, height: 256, seed: 7,
      continue_from: "855f728bf945998fdeadbeef",
    },
  }];
  const got = restoreBatches(rows, "video");
  assert.equal(got.length, 1);
  assert.ok(got[0].meta.includes("续接 ←855f728b"), `meta 没有续接标记：${got[0].meta}`);
  assert.match(videoSrc, /loadedmetadata/, "成片卡没读真实时长");
  assert.match(videoSrc, /ns-gen-clip-dur/, "时长标签没类名");
  assert.match(videoSrc, /tf\("续接段 \{0\}"/, "活卡 meta 没带续接段号");
  assert.match(videoSrc, /resolveContIds/, "恢复卡没预解析续接 id（死按钮摆出来了）");
  assert.ok(videoSrc.includes("engine.continuationRecord"),
    "恢复卡没问引擎记录 store（问作业快照 = 引擎重启就死按钮）");
  assert.match(engineSrc, /continuation\/record/, "engine.ts 没记录查询助手");
  assert.ok(!videoSrc.includes("batch.jobId ? { jobId: batch.jobId }"),
    "恢复卡还在只凭 jobId 铺续接钮（引擎重启就是死按钮）");
  for (const key of ["续接 ←{0}", "续接段 {0}", "尾路", "记录路", "{0}s"]) {
    assert.ok(EN[key] && EN[key].length, `缺英文：${key}`);
  }
});

ok("链全片 = 一等产物：独立结果卡（chain.mp4 按文件名认、meta 说「拼接全片」）；段卡上不再有切换钮", () => {
  assert.ok(videoSrc.includes("isChain"), "出片页没认链全片卡");
  assert.ok(videoSrc.includes('meta: isChain ? t("拼接全片") : meta'), "链全片卡 meta 没说「拼接全片」");
  assert.ok(!videoSrc.includes("toggleChainFull"), "段卡切换钮撤了，不该回流");
  assert.ok(!composerSrc.includes("onChainFull"), "composer 切换位撤了，不该回流");
  assert.ok(!stylesSrc.includes("ns-gen-chain"), "切换钮样式撤了，不该回流");
  // 恢复卡跟着历史行 artifacts 走：链全片在产物里就照铺一张独立卡
  const rows = [{
    job_id: "j2", kind: "video", family: "minimax_h3", status: "succeeded", page: "video",
    artifacts: ["2026-12-15/seg1.mp4", "2026-12-15/seg1.chain.mp4"],
    request: { family: "minimax_h3", width: 480, height: 256, seed: 7 },
  }];
  const got = restoreBatches(rows, "video");
  assert.deepEqual(got[0].names, ["2026-12-15/seg1.mp4", "2026-12-15/seg1.chain.mp4"],
    "链全片没进恢复卡栈");
  assert.ok(EN["拼接全片"] && EN["拼接全片"].length, "缺英文：拼接全片");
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