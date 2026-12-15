/**
 * M25 出处复用判据（源码契约 + 纯函数真跑）：画布产物节点两枚钮（查看 request / 复用参数
 * = 落预填生成节点 + 上游素材节点）、素材库灯箱两枚（查看同一扇窗 / 复用 = 坐标进交接槽
 * 跳生成页）、交接槽本体行为、素材位归一（planMaterialRestore）与回填接线
 * （出视频页五格整份换上 + 模式档跟着走；画布落素材节点、锚点不强落）；
 * 另钉画布视频节点「续接此段」一枚（解析链 = 记录 store → 任务行预填；无记录 = 明说
 * 外部视频续接暂不支持；落预填生成节点就地生成不跳页）。
 *
 * 钉的是 views/canvas/*、views/assets.ts、views/video.ts 与 lib/result-actions 的接线
 * （DOM 与请求不进 Node，与 m10 同口径只做源码扫描；纯函数在 .tmp-m7 里真跑）；
 * requestToSeed 本体判据在 m19。
 * 跑法：npm run test:js（或单发 node tests/js/m25-canvas-provenance.test.mjs）
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { EN } from "../../.tmp-m7/lib/i18n-en.js";
import {
  clearGenReuseHandoff, peekGenReuseHandoff, setGenReuseHandoff, takeGenReuseHandoff,
} from "../../.tmp-m7/lib/gen-reuse-handoff.js";
import { planMaterialRestore } from "../../.tmp-m7/lib/reuse-materials.js";

let n = 0;
const ok = (label, fn) => { fn(); n += 1; console.log(`  ok  ${label}`); };

const srcOf = (rel) => readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8");
const nodesSrc = srcOf("../../src/views/canvas/nodes.ts");
const pageSrc = srcOf("../../src/views/canvas/page.ts");
const genSrc = srcOf("../../src/views/canvas/gen.ts");
const resultSrc = srcOf("../../src/lib/result-actions.ts");
const assetsSrc = srcOf("../../src/views/assets.ts");
const imageSrc = srcOf("../../src/views/image.ts");
const videoSrc = srcOf("../../src/views/video.ts");

ok("画布视频节点「续接此段」：只铺有文件的视频类节点；解析链 = 记录 store → 任务行预填 → tail 坐标兜底（落预填生成节点，就地生成不跳页）", () => {
  assert.match(nodesSrc, /new Set\(\["video", "video_in"\]\)/, "续接只认视频类节点");
  assert.match(nodesSrc, /CONTINUE_BAR\.has\(node\.type\) && \(heroOf\(node\) \|\| nodePath\(node\)\)/,
    "闸门 = 类型在册 + 有文件落着（与出处两枚同一口径）");
  assert.match(nodesSrc, /nodeAct\("continue", t\("续接此段"\), "plug"/);
  assert.match(nodesSrc, /hooks\.onContinue\(node\)/);
  assert.match(pageSrc, /onContinue: \(node\) => \{/);
  assert.match(pageSrc, /continuationRecord/, "画布续接没先问记录 store（问作业快照 = 引擎重启就死链）");
  assert.ok(!pageSrc.includes("probeVideoSize"), "tail 兜底已撤：画布探针不该回流");
  assert.match(pageSrc, /studio\.tasks\(/, "解析链没查历史行（产物名对 job 预填参数）");
  assert.ok(!pageSrc.includes("cont = mediaId"), "tail 坐标兜底不该回流（外部视频续接暂不支持）");
  assert.match(pageSrc, /这段视频没有链上记录/, "没记录没明说，不装带上了");
  assert.match(pageSrc, /addNode\("gen"/, "解析到了没落生成节点（要就地生成）");
  assert.match(pageSrc, /cont, params/, "生成节点没带续接源与预填参数");
  assert.ok(!pageSrc.includes("这一段没有续接记录"),
    "死端 toast 撤了（tail 兜底接住任何有文件的视频，不该再拒）");
  assert.ok(!pageSrc.includes("/video?cont="), "续接还在跳去出片页（用户要就地生成），不该回流");
  assert.match(genSrc, /payload\.continue_from = cont/, "生成节点 payload 没带续接源");
  assert.match(genSrc, /ns-cont-chip/, "生成节点卡面没亮续接源 chip");
  assert.ok(!videoSrc.includes("query?.cont"), "出片页的 ?cont= 入口撤下了（就地生成），不该回流");
  for (const key of [
    "落一台接着这一段的视频生成节点，在画布上就地生成",
    "已落一台续接生成节点，按运行钮就地生成这一段",
    "这一节点还没落着文件",
    "这段视频没有链上记录：外部视频续接暂不支持，只续链上记录",
  ]) {
    assert.ok(EN[key] && EN[key].length, `缺英文：${key}`);
  }
});

ok("节点栏：出处两枚只铺在有文件的产物节点（图片 / 视频落点 / 视频输入）", () => {
  assert.match(nodesSrc, /PROVENANCE_BAR\.has\(node\.type\) && \(heroOf\(node\) \|\| nodePath\(node\)\)/,
    "闸门 = 类型在册 + 有文件落着（主图位优先：运行落点的图片节点只有 images）");
  assert.match(nodesSrc, /new Set\(\["image", "video", "video_in"\]\)/, "音频输入不收：wav 不内嵌出处");
  assert.match(nodesSrc, /nodeAct\("view-request", t\("查看 request"\), "eye"/, "查看钮与出图 / 出片页结果卡同一枚图标");
  assert.match(nodesSrc, /nodeAct\("reuse-request", t\("复用参数"\), "sliders"/, "复用钮同一枚图标");
  assert.match(nodesSrc, /hooks\.onViewRequest\(node\)/);
  assert.match(nodesSrc, /hooks\.onReuseRequest\(node\)/);
});

ok("运行侧（gen.ts）：NodeHooks 的两枚新回调有兜底桩（GenCtl 认完整形状）", () => {
  assert.match(genSrc, /onViewRequest: \(\) => undefined/);
  assert.match(genSrc, /onReuseRequest: \(\) => undefined/);
});

ok("出处不限根：节点坐标按根表归一成媒体 id，绝不强扭进 output", () => {
  assert.match(pageSrc, /heroOf\(node\) \|\| nodePath\(node\)/,
    "主图位优先（运行落点的图片节点只有 images），再退 path");
  assert.match(pageSrc, /return raw \? resolveAsset\(raw\) : ""/,
    "任何素材根（gallery / input / 自定义 d-…）都读：认内容不认户口；归一不了给空，不猜");
  assert.doesNotMatch(pageSrc, /artifactMediaId/, "画布侧不再过产物名归一（那一发把任意根强扭进 output）");
  assert.match(resultSrc, /studio\.mediaProvenance\(mediaId\)/, "路由入参就是媒体 id");
});

ok("页面接线：复用 = 拉出处 → 生成节点 + 文本节点 → 连线在上游", () => {
  assert.match(pageSrc, /requestToSeed\(request\)/, "契约 → 参数表走共用映射（m19 钉本体）");
  assert.match(pageSrc, /createCanvasNode\("gen", spot, meta\)/);
  assert.match(pageSrc, /createCanvasNode\("text", textSpot, \{ content: prompt \}\)/,
    "提示词住文本节点 —— 画布自己的口径，gen.ts inputs 认它");
  // 落位三格全过 placeGrid（对在场全部节点逐格找空位）：覆盖在构造上不存在 ——
  // 用户看到的「压一片」是大框 bug 的余症（查位框 330×262、实落框 1024×1024）
  assert.match(pageSrc, /placeGrid\(state\.nodes, genBox, \{ x: node\.position\.x - genBox\.width - 60/);
  assert.match(pageSrc, /placeGrid\(state\.nodes, \{ width: spec\.w, height: spec\.h \}, \{ x: matColX, y: matY \}/);
  assert.match(pageSrc, /placeGrid\(state\.nodes, \{ width: 340, height: 240 \}, \{ x: textColX, y: spot\.y \}/);
  assert.match(pageSrc, /fromNodeId: textNode\.id, toNodeId: genNode\.id/, "连线方向：上游（文本）→ 生成");
  assert.match(pageSrc, /writeGate\(\(\) => void reuseRequestOnCanvas/, "离线锁住时写侧先挡");
  assert.match(pageSrc, /params: \{ \.\.\.seed \}/, "参数整份进 metadata.params（随画布落盘）");
  assert.doesNotMatch(pageSrc, /meta\.width = seed\.width/,
    "尺寸散字段是节点框大小 —— 镜像产物分辨率进去就是建一台千级方框的生成节点（用户实测报的）");
  assert.match(pageSrc, /snapshotCanvas\(state\)\);[^\n]*\n\s*const genNode = createCanvasNode\("gen"/,
    "整批一次压栈：撤销一次退干净");
});

ok("查看 request 与页面那两枚同一件（result-actions），入参都是媒体 id", () => {
  assert.match(pageSrc, /void showRequestJson\(id\)/, "弹的是同一份 JSON 窗");
  assert.match(resultSrc, /export function requestHasMaterial/);
  assert.match(resultSrc, /export async function reuseParams\(\n?\s*mediaId: string/, "两枚动作入参都是媒体 id（调用方归一）");
  assert.match(resultSrc, /applyMaterials\?: \(request: Record<string, unknown>\)/,
    "素材位回填器是共用件的一档（出视频页才有格可填）");
});

/* ---------- 素材位回填：参数全同、素材缺一发 = 另一段片，这一半不许含糊 ---------- */

ok("planMaterialRestore：绝对路径按根表归一、认不出的进 missing、字符串与列表都收", () => {
  const roots = [
    { id: "input", dir: "D:\\data\\input" },
    { id: "output", dir: "D:\\data\\output" },
  ];
  const plan = planMaterialRestore({
    first_frame: "D:\\data\\input\\a.png",
    ref_images: ["D:\\data\\input\\b.png", "D:\\nowhere\\c.png", "  "],
    ref_audios: [],
    prompt: "不是素材位", junk: "D:\\data\\input\\d.png",
  }, roots);
  assert.equal(plan.byKey.first_frame?.[0].mediaId, "input/a.png", "单值字符串收进列表");
  assert.equal(plan.byKey.first_frame?.[0].name, "a.png");
  assert.equal(plan.byKey.ref_images?.length, 1, "认不出的不占格");
  assert.equal(plan.byKey.ref_images?.[0].name, "b.png");
  assert.equal(plan.missing.length, 1, "认不出的收名字说破");
  assert.equal(plan.missing[0].name, "c.png");
  assert.equal(plan.byKey.ref_audios, undefined, "空格不占键");
  assert.equal(plan.byKey.ref_videos, undefined);
  assert.equal(plan.byKey.junk, undefined, "请求里认不出的键不进计划");
});

ok("出视频页：素材回填 = 五格整份换上 + 模式档跟着走 + 回不了的进 toast", () => {
  assert.match(videoSrc, /planMaterialRestore\(request, roots\)/);
  assert.match(videoSrc, /firstSlot\.set\(/, "五格都走整份换上（没带的那几格清空，不让上一发漏进来）");
  assert.match(videoSrc, /refAudios\.set\(/);
  assert.match(videoSrc, /modeChip\.select\.value = want/, "锚点回来 → 首尾帧档，参考回来 → 全参考档");
  assert.match(videoSrc, /applyMode\(\)/);
  assert.match(videoSrc, /这一族没有这些素材的模式档/, "模式搬不动就说破：素材在格里也不进这一发");
  assert.match(videoSrc, /applyMaterials \}/, "两处调用点（结果卡 + 灯箱交接）都带着回填器");
});

ok("画布：素材位 = 上游素材节点接进生成节点，锚点不强落", () => {
  assert.match(pageSrc, /planMaterialRestore\(request, roots\)/);
  assert.match(pageSrc, /\["refs", "image"\], \["ref_images", "image"\], \["ref_videos", "video_in"\], \["ref_audios", "audio_in"\]/,
    "图素材落 image 节点（gen.ts inputs 认的是这一型），视频 / 音频各归各桶");
  assert.match(pageSrc, /fromNodeId: matNode\.id, toNodeId: genNode\.id/);
  assert.match(pageSrc, /首尾帧锚点画布出片链没接/, "画布出片链没接锚点 —— 不强落成参考图，说破");
  assert.match(pageSrc, /未恢复的素材（已不在盘上）/);
});

ok("共用槽有程序化入口（set），回填与手挑同一副渲染", () => {
  const composerSrc = srcOf("../../src/composer.ts");
  assert.match(composerSrc, /set: \(next: SlotItem\[\]\): void =>/, "mediaSlot 的整份放入（先收 object URL 再重画）");
});

ok("新增文案有英文（i18n 全量闸同跑，这里钉住这一发）", () => {
  for (const key of [
    "查看产物内嵌的 request", "落一台按这份 request 预填的生成节点", "复用参数",
    "已落好预填的生成节点 · {0}", "已落好预填的生成节点 · {0}（{1}）",
  ]) {
    assert.ok(EN[key] && EN[key].length, `缺英文：${key}`);
  }
});

/* ---------- 素材库灯箱：出处两枚 + 交接槽 ---------- */

ok("交接槽行为：取走即清 / 页型对不上留在槽里 / 过期不冒头 / 空坐标不存", () => {
  clearGenReuseHandoff();
  assert.equal(setGenReuseHandoff("", "image"), false, "空坐标不存");
  assert.equal(setGenReuseHandoff("output/x.png", "image"), true);
  assert.equal(takeGenReuseHandoff("video"), null, "页型对不上：出图那份留着给出图页");
  assert.equal(peekGenReuseHandoff()?.id, "output/x.png", "只读一眼不动槽");
  assert.equal(takeGenReuseHandoff("image")?.id, "output/x.png");
  assert.equal(takeGenReuseHandoff("image"), null, "取走即清：按两发不填两遍");
  setGenReuseHandoff("gallery/y.png", "image");
  assert.equal(takeGenReuseHandoff("image", Date.now() + 120001), null, "过期：昨天的点今天不冒头");
  assert.equal(peekGenReuseHandoff(), null, "过期那份不留槽");
  clearGenReuseHandoff();
});

ok("素材库灯箱：两枚只铺嵌得住的载体，复用 = 坐标进槽 + 跳生成页", () => {
  assert.match(assetsSrc, /PROVENANCE_EXTS\.has\(extOf\(item\.id\)\)/,
    "载体闸与引擎写侧一一对应（png/mp4/mov/m4v）");
  assert.match(assetsSrc, /showRequestJson\(item\.id\)/, "查看与结果卡同一扇窗");
  assert.match(assetsSrc, /setGenReuseHandoff\(item\.id, kind\)/);
  assert.match(assetsSrc, /location\.hash = kind === "video" \? "\/video" : "\/image"/);
  assert.match(resultSrc, /export const PROVENANCE_EXTS/, "载体闸住在出处那件里，不各写一份");
});

ok("生成页接住交接：显式意图压过记忆种子，参数走 reuseParams 同一发", () => {
  for (const [label, src, kind] of [["出图", imageSrc, "image"], ["出片", videoSrc, "video"]]) {
    assert.match(src, new RegExp(`takeGenReuseHandoff\\("${kind}"\\)`), `${label}页接住自己那一发`);
    assert.match(src, new RegExp(`reuseParams\\(reuseHandoff\\.id[^)]*kind: "${kind}"`),
      `${label}页填参数走共用件（素材位说破 / 家族闸门都在那一发里）`);
  }
});

console.log(`M25 画布出处复用 ${n} 条判据全通`);