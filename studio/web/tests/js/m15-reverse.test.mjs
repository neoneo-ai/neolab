/**
 * M15 反推两条页判据：语言档 / 帧数档 / 时间窗几何 / 帧时间标签 / 结果文案 / 交接位 / 页面形态。
 *
 * 钉的口径（与后端 app/neostudio/llm.py 逐条对齐，两边各说一次就会漂）：
 *   1) 语言档认 normalize_reverse_lang：只认 en，别的（空、zh、english）全落中文；
 *   2) 帧数上限 12 = 后端 REVERSE_MAX_FRAMES，默认 8 = 后端 VIDEO_FRAMES_DEFAULT，
 *      「全片」每 6 秒一帧 = 后端 video_frame_bytes 的口径（不探时长），封顶就是后端收下的那一档
 *      —— 页上写 48 帧、模型只吃 12 帧是最难查的漂；
 *   3) 帧时间标签 `分:秒.毫秒三位` = 后端 _fmt_ts：没有时间标签的多张图在模型眼里互不相关，
 *      标签是视频反推的命门，格式漂了就问不出运镜与先后；
 *   4) 时间窗几何：窗宽不塌成零（零宽窗抽出来是一串同一时刻的重复帧，白烧一次调用）、
 *      右缘不越片尾、贴边往内挪；单帧取窗心，不抽同一时刻；
 *   5) 结果文案要说得出「写进了哪个文件」—— 图片落 `.txt`、视频落 `.rp.txt`（同名 `.txt`
 *      是「视频再来一发」读进去的生效参数旁车，反推结果落进去等于覆盖用户填好的参数）；
 *   6) 页面形态：两条页都吃生成页骨架（genPage），逐 token 上屏走 /studio/llm/stream，
 *      取消钮接 AbortController，换页离场收流。
 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import {
  HANDOFF_TTL_MS, REVERSE_ALL_MAX_FRAMES, REVERSE_ALL_STEP_SEC, REVERSE_FRAME_COUNTS, REVERSE_MAX_FRAMES,
  REVERSE_MIN_SPAN_SEC, REVERSE_SKILL_ANY, clampFrameCount, clampWindow, frameCountOptions, frameExtractErrorLabel,
  frameTimesAll, frameTimesForWindow, formatFrameTime, framesLabel, grabOnTrack, isAbortError, nearestFrameCount,
  normalizeReverseLang, reverseLangOptions, reverseResultLabel, reverseSkillOptions, setVideoReverseHandoff,
  spanLabel, takeVideoReverseHandoff, windowFromClick, windowLabel, windowSpan,
} from "../../.tmp-m7/lib/reverse-view.js";

let n = 0;
const ok = (label, fn) => { fn(); n += 1; console.log(`  ok  ${label}`); };
const srcOf = (rel) => readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8");

/* 交接位吃 localStorage：node 里没有这一全局，铺一枚最小的桩（模块只在函数里摸它） */
const store = new Map();
globalThis.localStorage = {
  getItem: (k) => (store.has(k) ? store.get(k) : null),
  setItem: (k, v) => { store.set(k, String(v)); },
  removeItem: (k) => { store.delete(k); },
};

console.log("M15 反推判据");

/* ---- 1) 语言档 ---- */
ok("语言档：只认 en，别的落中文（与后端 normalize_reverse_lang 同口径）", () => {
  assert.equal(normalizeReverseLang("en"), "en");
  assert.equal(normalizeReverseLang("EN "), "en");
  assert.equal(normalizeReverseLang("zh"), "zh");
  assert.equal(normalizeReverseLang(""), "zh");
  assert.equal(normalizeReverseLang(null), "zh");
  assert.equal(normalizeReverseLang(undefined), "zh");
  assert.equal(normalizeReverseLang("english"), "zh");
  assert.equal(normalizeReverseLang("  En  "), "en");
});
ok("语言档 chip：两档齐、中文档显示「中文」", () => {
  const rows = reverseLangOptions();
  assert.equal(rows.length, 2);
  assert.deepEqual(rows.map((r) => r.value), ["zh", "en"]);
  assert.equal(rows[0].label, "中文");
  assert.equal(rows[1].label, "English");
});
ok("技能档：头上永远有一枚「不选技能」（空串 = 后端 system_for 的不选）", () => {
  const rows = reverseSkillOptions([]);
  assert.equal(rows[0].value, REVERSE_SKILL_ANY);
  assert.equal(rows[0].value, "");
  assert.equal(rows[0].label, "不选技能");
});

/* ---- 2) 帧数档 ---- */
ok("帧数档：夹进 1..12，认不出的落默认 8", () => {
  assert.equal(REVERSE_MAX_FRAMES, 12);
  assert.equal(clampFrameCount(0), 1);
  assert.equal(clampFrameCount(-5), 1);
  assert.equal(clampFrameCount(13), 12);
  assert.equal(clampFrameCount("7"), 7);
  assert.equal(clampFrameCount("7.6"), 8);
  assert.equal(clampFrameCount(NaN), 8);
  assert.equal(clampFrameCount("abc"), 8);
  assert.equal(clampFrameCount(30, 4), 4);
  // 上限给 0（配置读歪了）也不给零帧：零帧那一发没有进料，模型只会回一段空话
  assert.equal(clampFrameCount(2, 0), 1);
  assert.equal(frameCountOptions(3).map((r) => r.value).join(","), "1,2,3");
});
ok("常量与后端逐条对齐（app/neostudio/llm.py 读实）", () => {
  const py = srcOf("../../../app/neostudio/llm.py");
  assert.match(py, /REVERSE_MAX_FRAMES\s*=\s*12/);
  assert.match(py, /VIDEO_FRAMES_DEFAULT\s*=\s*8/);
  assert.match(py, /VIDEO_FRAME_INTERVAL\s*=\s*6/);
  assert.equal(REVERSE_MAX_FRAMES, 12);
  assert.equal(REVERSE_ALL_STEP_SEC, 6);
  assert.equal(REVERSE_ALL_MAX_FRAMES, REVERSE_MAX_FRAMES);
});

/* ---- 3) 帧时间标签 ---- */
ok("帧时间标签：mm:ss.mmm 分两位（与后端 reverse_frame_stamp 同口径）", () => {
  assert.equal(formatFrameTime(0), "00:00.000");
  assert.equal(formatFrameTime(7.35), "00:07.350");
  assert.equal(formatFrameTime(65.5), "01:05.500");
  assert.equal(formatFrameTime(600), "10:00.000");
  assert.equal(formatFrameTime(-3), "00:00.000");
  assert.equal(formatFrameTime(NaN), "00:00.000");
  assert.equal(spanLabel(12), "00:12");
  assert.equal(spanLabel(12.25), "00:12.250");
});

/* ---- 4) 时间窗几何 ---- */
ok("窗内均匀落点：首尾都取到（含尾端），单帧取窗心", () => {
  assert.deepEqual(frameTimesForWindow(0, 3, 4), [0, 1, 2, 3]);
  assert.deepEqual(frameTimesForWindow(0, 10, 1), [5]);
  assert.deepEqual(frameTimesForWindow(1, 2, 2), [1, 2]);
  assert.deepEqual(frameTimesForWindow(0, 1, 3), [0, 0.5, 1]);
  // 零宽窗抬到最短一截：一扇 0 宽的窗抽出来是一串同一时刻的重复帧
  assert.deepEqual(frameTimesForWindow(2, 2, 2), [2, 2.5]);
  assert.equal(frameTimesForWindow(0, 0, 8).length, 8);
  assert.ok(frameTimesForWindow(0, 0, 8)[7] >= REVERSE_MIN_SPAN_SEC);
  // 帧数越上限先夹再抽：页上写 20 帧不会真送 20 帧
  assert.equal(frameTimesForWindow(0, 10, 20).length, REVERSE_MAX_FRAMES);
});
ok("「全片」那一发：每 6 秒一帧、封顶就是后端收下的那一档、短片少取几帧", () => {
  assert.deepEqual(frameTimesAll(0), []);
  assert.deepEqual(frameTimesAll(NaN), []);
  // 3 秒的片子只够一帧（每 6 秒一帧）：单帧取窗心，比只给片头那一眼说得清
  assert.deepEqual(frameTimesAll(3), [1.5]);
  assert.deepEqual(frameTimesAll(10), [0, 10]);
  assert.equal(frameTimesAll(300).length, REVERSE_MAX_FRAMES);
  assert.equal(frameTimesAll(300)[0], 0);
  assert.equal(frameTimesAll(300)[REVERSE_MAX_FRAMES - 1], 300);
  assert.equal(frameTimesAll(13).length, 3);
});
ok("窗几何：右缘不越片尾、窗宽不塌成零、贴边往内挪", () => {
  assert.deepEqual(clampWindow(0, 99, 10), { start: 0, end: 10 });
  assert.deepEqual(clampWindow(9, 20, 10), { start: 0, end: 10 });
  assert.deepEqual(clampWindow(5, 5, 10), { start: 5, end: 5.5 });
  assert.deepEqual(clampWindow(9.8, 9.9, 10), { start: 9.5, end: 10 });
  assert.deepEqual(clampWindow(-4, 2, 10), { start: 0, end: 6 });
  assert.deepEqual(clampWindow(0, 0, 0), { start: 0, end: REVERSE_MIN_SPAN_SEC });
  assert.equal(windowSpan(2, 7.25), 5.25);
});
ok("点轨道挪窗：以那一点为中心开一扇当前宽度的窗", () => {
  assert.deepEqual(windowFromClick(0.5, 10, 2), { start: 4, end: 6 });
  assert.deepEqual(windowFromClick(0, 10, 2), { start: 0, end: 2 });
  assert.deepEqual(windowFromClick(1, 10, 2), { start: 8, end: 10 });
  assert.deepEqual(windowFromClick(0.5, 1, 4), { start: 0, end: 1 });
  // 比例越界（指针滑出轨道外松手）夹进片尾，不绕回片头
  assert.deepEqual(windowFromClick(2, 10, 2), { start: 8, end: 10 });
  assert.deepEqual(windowFromClick(-1, 10, 2), { start: 0, end: 2 });
});
ok("拖轨落点 → 新窗（参考端 grabOnTrack）：拖离手最近的柄、两柄不交叉、端点钳进片长", () => {
  assert.deepEqual(grabOnTrack({ pos: 4, start: 2, end: 8, duration: 10 }), { start: 4, end: 8 });
  assert.deepEqual(grabOnTrack({ pos: 6, start: 2, end: 8, duration: 10 }), { start: 2, end: 6 });
  // 越过另一个柄：把它顶到最短一截，窗口不许倒挂
  assert.deepEqual(grabOnTrack({ pos: 9, start: 2, end: 8, duration: 10 }), { start: 2, end: 9 });
  assert.deepEqual(grabOnTrack({ pos: 1, start: 0.2, end: 0.4, duration: 10 }), { start: 0.2, end: 1 });
  // 落点钳进片长：滑出轨道外松手不绕回片头
  assert.deepEqual(grabOnTrack({ pos: 99, start: 2, end: 8, duration: 10 }), { start: 2, end: 10 });
  assert.deepEqual(grabOnTrack({ pos: -3, start: 2, end: 8, duration: 10 }), { start: 0, end: 8 });
  // 片长没落地（0）给一对零，不给 NaN —— 拖轨在没片长时根本不进这一发
  assert.deepEqual(grabOnTrack({ pos: 1, start: 1, end: 1, duration: 0 }), { start: 0, end: 0 });
});
ok("帧数 chips 落档：旧版下拉留下的 3 / 5 / 9 落进最近的一档，别出现「没有一颗亮着」", () => {
  assert.deepEqual(REVERSE_FRAME_COUNTS, [1, 2, 4, 6, 8, 12]);
  assert.equal(nearestFrameCount(12), 12);
  assert.equal(nearestFrameCount(3), 2);
  assert.equal(nearestFrameCount(5), 4);
  assert.equal(nearestFrameCount(9), 8);
  assert.equal(nearestFrameCount(13), 12);      // 越上限先夹再落档
  assert.equal(nearestFrameCount(0), 1);        // 零帧那一发没有进料
  assert.equal(nearestFrameCount("abc"), 8);    // 认不出落默认 8
  assert.ok(REVERSE_FRAME_COUNTS.includes(nearestFrameCount(7)));
});
ok("窗文案：整片就说整片，没片长就明说", () => {
  assert.equal(windowLabel(0, 10, 10), "全片 00:10.000");
  assert.equal(windowLabel(2, 4, 10), "00:02.000 – 00:04.000");
  assert.equal(windowLabel(0, 5, 0), "未取到片长");
  assert.equal(framesLabel([]), "未抽帧");
  assert.equal(framesLabel([0, 1.5]), "2 帧 · 00:00.000 – 00:01.500");
});
ok("结果文案：说得出「哪一发写的、写进了哪个文件」", () => {
  assert.equal(reverseResultLabel({ model: "gpt-v", txt_file: "a.png.txt" }), "已用 gpt-v · 已写进 a.png.txt");
  assert.equal(reverseResultLabel({ cached: true, txt_file: "a.png.txt" }), "已缓存 · 已写进 a.png.txt");
  assert.equal(reverseResultLabel({ model: "m", frames: 8, txt_file: "v.mp4.rp.txt" }), "已用 m · 8 帧 · 已写进 v.mp4.rp.txt");
  // 旁车没写成要明说：静默不落盘，用户下次开页会以为这段字存在
  assert.equal(reverseResultLabel({ model: "m" }), "已用 m · 未写入旁车");
  assert.equal(reverseResultLabel({}), "已完成 · 未写入旁车");
});
ok("抽帧失败分两档：没装 ffmpeg 与解不动不混为一谈", () => {
  assert.match(frameExtractErrorLabel({ ffmpegMissing: true }), /ffmpeg/);
  assert.equal(frameExtractErrorLabel({ count: 6 }), "6 个时刻都解不出画面（片长太短、编码不支持，或视频还在解码）");
});

/* ---- 5) 交接位（填到生视频页）---- */
ok("交接位：一次性取走、过期作废、空正文不递", () => {
  assert.equal(setVideoReverseHandoff(""), false);
  assert.equal(takeVideoReverseHandoff(), null);
  assert.equal(setVideoReverseHandoff("  一段提示词  ", "v.mp4"), true);
  assert.deepEqual(takeVideoReverseHandoff(), { text: "一段提示词", name: "v.mp4" });
  assert.equal(takeVideoReverseHandoff(), null);          // 取过就没了
  setVideoReverseHandoff("过期前写的");
  assert.equal(takeVideoReverseHandoff(Date.now() + HANDOFF_TTL_MS + 1), null);
});

/* ---- 6) 取消判定 ---- */
ok("取消判定：AbortError 不算「这一发真的失败了」", () => {
  assert.equal(isAbortError(new DOMException("aborted", "AbortError")), true);
  assert.equal(isAbortError(new Error("boom")), false);
  assert.equal(isAbortError(undefined), false);
});

/* ---- 7) 页面形态（照生成页那一副骨架，逐 token 上屏走流式）---- */
ok("注册表与路由：两条页都到位、都挂上渲染器", () => {
  const reg = srcOf("../../src/lib/registry.ts");
  assert.match(reg, /id: "reverse", section: "create"/);
  assert.match(reg, /id: "reverse-video", section: "create"/);
  const main = srcOf("../../src/main.ts");
  assert.match(main, /reverse: renderReverse,/);
  assert.match(main, /"reverse-video": renderReverseVideo,/);
});
ok("两条页都吃 genPage 骨架，逐 token 上屏走 /studio/llm/stream", () => {
  for (const rel of ["../../src/views/reverse.ts", "../../src/views/reverse-video.ts"]) {
    const src = srcOf(rel);
    assert.match(src, /genPage\(/);
    assert.match(src, /mediaSlot\(/);
    assert.match(src, /studio\.llmStream\(/);
    assert.match(src, /task: "(reverse|reverse_video)"/);
    assert.match(src, /new AbortController\(\)/);
    assert.match(src, /page\.cancel\.addEventListener/);
    assert.match(src, /onPageLeave\(/);
    assert.match(src, /isAbortError\(/);
    assert.match(src, /llmEnabled\(/);
  }
});
ok("视频页：抽过帧带时间戳上送，没抽帧把帧数交给后端 ffmpeg", () => {
  const src = srcOf("../../src/views/reverse-video.ts");
  assert.match(src, /payload\.frames = frames;/);
  assert.match(src, /payload\.range = \{ start, end, duration \}/);
  assert.match(src, /payload\.frames = frameCount;/);
  assert.match(src, /canvas\.toDataURL\("image\/jpeg"/);
  assert.match(src, /REVERSE_MAX_FRAMES/);
  assert.match(src, /seeked/);
  assert.match(src, /loadedmetadata/);
  assert.match(src, /ns-revvid-track/);
  assert.match(src, /setVideoReverseHandoff\(/);
});
ok("视频页不照参考端把「反推」禁成必须先抽帧：后端 ffmpeg 兜底那一条路留着", () => {
  const src = srcOf("../../src/views/reverse-video.ts");
  assert.ok(!/run\.disabled = !frames/.test(src), "这一端没有「没抽帧就不给反推」那道闸");
  assert.match(src, /没抽帧：把帧数交给后端 ffmpeg 均分取帧/);
});
ok("视频页形态照参考端：类名不改名（.ns-revvid-* 那一族原样搬）", () => {
  const src = srcOf("../../src/views/reverse-video.ts");
  for (const cls of ["ns-revvid-main", "ns-revvid-video-box", "ns-revvid-video", "ns-revvid-timeline",
                     "ns-revvid-track", "ns-revvid-window", "ns-revvid-handle", "ns-revvid-ticks",
                     "ns-revvid-tick", "ns-revvid-range", "ns-revvid-counts", "ns-revvid-chip",
                     "ns-revvid-frames", "ns-revvid-frame", "ns-revvid-out-box", "ns-revvid-out-head",
                     "ns-revvid-langs", "ns-revvid-out", "ns-revvid-status", "ns-revvid-empty",
                     "ns-revvid-empty-icon", "ns-revvid-source", "ns-revvid-btn", "ns-revvid-dim"]) {
    assert.ok(src.includes(cls), `页上没有 ${cls}`);
  }
  // 参考端不收的同族名不许在这页复活（旧版自创的那几枚）
  for (const gone of ["ns-revvid-work", "ns-revvid-player", "ns-revvid-head", "ns-revvid-acts",
                      "ns-revvid-grip", "ns-revvid-timelabel", "ns-revvid-framenote", "ns-revvid-frame-img"]) {
    assert.ok(!src.includes(gone), `旧版自创的 ${gone} 还留在页上`);
  }
});
ok("视频页形态照参考端：结果框出正文才现身、状态句在框外、起手卡片顶替 hero、正文流把舞台滚到底", () => {
  const src = srcOf("../../src/views/reverse-video.ts");
  assert.match(src, /outBox\.hidden = true;\s*\/\/ 正文回来的一刻才现身/);
  assert.match(src, /if \(outBox\.hidden\) \{\s*outBox\.hidden = false;/);
  assert.match(src, /scrollIntoView\(\{ behavior: "smooth", block: "end" \}\)/);
  assert.match(src, /page\.stage\.append\(main, outBox, status, empty\)/);
  assert.match(src, /main\.hidden = !hasVideo/);
  assert.match(src, /empty\.hidden = hasVideo/);
  assert.match(src, /ns-gen-hero-off/);
  // 拖轨 = 拖离手最近的柄 + 拖时跳到那一帧；键盘 ←→ / Shift / Home 是拖轨的替代
  assert.match(src, /grabOnTrack\(\{ pos: at, start, end, duration \}\)/);
  assert.match(src, /setPointerCapture/);
  assert.match(src, /ArrowLeft/);
  assert.match(src, /ke\.key === "Home"/);
  assert.match(src, /player\.currentTime = grabKey === "start"/);
  // 帧预览条 = figure + figcaption（参考端那一形）
  assert.match(src, /el\("figure", \{ class: "ns-revvid-frame" \}/);
  assert.match(src, /el\("figcaption"/);
});
ok("图片页：反推认后端坐标（id），本机文件先收进素材库", () => {
  const src = srcOf("../../src/views/reverse.ts");
  assert.match(src, /uploadReference\(file\)/);
  assert.match(src, /item\?\.id \?\? ""/);
  assert.match(src, /setPromptHandoff\("image"/);
  assert.match(src, /studio\.promptsSave\(/);
});
ok("旁车名从流收尾那条 meta 上屏（engine 的 LlmFrame 带 txt_file）", () => {
  const eng = srcOf("../../src/engine.ts");
  assert.match(eng, /meta\?: \{[^}]*txt_file\?: string/);
  assert.match(eng, /streamLlm\(payload, onFrame, signal\)/);
  assert.match(eng, /signal\?: AbortSignal/);
});
ok("反推的落点：只有反推页那一发 —— 生图页与出片页都不铺反推胶囊", () => {
  const img = srcOf("../../src/views/image.ts");
  // 生图是纯文生图：按生成之前没有成片可反推，这一发也不该塞在写提示词的输入框那一行里
  assert.ok(!img.includes("studio.llmReverse("), "生图页还接着一发图片反推");
  assert.ok(!/label: t\("反推"\)/.test(img), "生图页 chip 行里铺着反推胶囊");
  const vid = srcOf("../../src/views/video.ts");
  // 出片页同理：逐帧上屏那一条是视频反推页自己那一发，输入框那一行不抢这个入口（增强同理）
  assert.ok(!vid.includes("studio.llmReverseVideo("), "出片页还接着一发视频反推");
  assert.ok(!vid.includes("studio.llmEnhance("), "出片页还接着一发增强");
  assert.ok(!/label: t\("反推"\)/.test(vid), "出片页 chip 行里铺着反推胶囊");
  assert.ok(!/label: t\("增强"\)/.test(vid), "出片页 chip 行里铺着增强胶囊");
  // 反推页「填到生视频页」那条交接位照旧吃（与词库同一套交接，后写的赢）
  assert.match(vid, /takeVideoReverseHandoff\(\)/);
});
ok("样式：两条页只补两块卡，色值只吃 --ns-* token", () => {
  const css = srcOf("../../src/styles.css");
  for (const cls of [".ns-rev-card", ".ns-rev-text", ".ns-rev-think", ".ns-revvid-main",
                     ".ns-revvid-video-box", ".ns-revvid-video", ".ns-revvid-timeline",
                     ".ns-revvid-track", ".ns-revvid-window", ".ns-revvid-handle", ".ns-revvid-tick",
                     ".ns-revvid-counts", ".ns-revvid-chip", ".ns-revvid-btn", ".ns-revvid-frames",
                     ".ns-revvid-out-box", ".ns-revvid-out-head", ".ns-revvid-langs", ".ns-revvid-out",
                     ".ns-revvid-status", ".ns-revvid-empty", ".ns-revvid-source"]) {
    assert.ok(css.includes(cls), `缺 ${cls}`);
  }
  // 旧版自创的类名在样式里也要收干净：两端并排看是同一副形态，靠的就是这一条
  for (const gone of [".ns-revvid-work", ".ns-revvid-player", ".ns-revvid-head", ".ns-revvid-acts",
                      ".ns-revvid-grip", ".ns-revvid-timelabel", ".ns-revvid-framenote", ".ns-revvid-frame-img"]) {
    assert.ok(!css.includes(gone), `样式里还留着旧版自创的 ${gone}`);
  }
  const block = css.slice(css.indexOf("M15 反推两条页"));
  assert.ok(!/#[0-9a-fA-F]{3,6}/.test(block.replace(/#000;/g, "")), "新段落里出现了写死的色值");
});
ok("两条反推页不查视觉能力、不因能力挡钮：只认密钥闸门，模型名交给后端那一发", () => {
  for (const rel of ["../../src/views/reverse.ts", "../../src/views/reverse-video.ts"]) {
    const src = srcOf(rel);
    assert.ok(!src.includes("llmCapability"), "反推页不发额外的能力请求（没有这一条口）");
    assert.ok(!src.includes("vision"), "反推页不读视觉能力位：声明与否都不挡页上的钮");
    assert.ok(!src.includes("vision_model"), "反推页不发 vision_model（配置里已没有这一格）");
    assert.ok(src.includes("llmEnabled("), "闸门只认密钥那一发（caps.features.llm）");
  }
});


console.log(`M15 反推判据：${n} 项通过`);
