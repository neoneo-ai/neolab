/**
 * 故事板镜头表判据（纯逻辑）：lib/storyboard.ts 的解析校验。
 *
 * parity 口径：host 侧 core/llm.ts 的 parseStoryboardShots 吃同一份 fixture 出同一 items
 * （host 判据在 tests/llm.test.ts）—— 路由 POST /studio/llm/storyboard 与工具
 * studio_storyboard_shots 走 host 那份，画布故事板节点（UI 腿）走这一份。
 * 两份同一套规则：围栏 / 前言容忍、坏行跳过、size 枚举落空、duration 钳 1-3600、
 * 超 32 行截断、一条不剩显式拒（code 与 host 的 LlmError 同源 llm_storyboard_invalid）。
 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import {
  SHOTS_MAX, SHOT_SIZES, StoryboardError, parseStoryboardShots, shotFrames, shotPrompt,
} from "../../.tmp-m7/lib/storyboard.js";

let n = 0;
const ok = (label, fn) => { fn(); n += 1; console.log(`  ok  ${label}`); };

/** fixture：与 host tests/llm.test.ts 同一份（parity 判据） */
const FIXTURE = JSON.stringify([
  { plot: "站台上，女孩回头。", size: "中景", camera: "缓推", duration_sec: 5 },
  { plot: "她的眼睛特写。", size: "特写", camera: "手持", duration_sec: "4" },
]);

ok("好形状：逐项归一（字符串数字 → 整数）", () => {
  const shots = parseStoryboardShots(FIXTURE);
  assert.equal(shots.length, 2);
  assert.deepEqual(shots[0], { plot: "站台上，女孩回头。", size: "中景", camera: "缓推", duration_sec: 5 });
  assert.equal(shots[1].duration_sec, 4);
});

ok("围栏与前言：都容（取首 '[' 末 ']' 再试）", () => {
  assert.equal(parseStoryboardShots("```json\n" + FIXTURE + "\n```").length, 2);
  assert.equal(parseStoryboardShots("好的，以下是镜头表：\n" + FIXTURE).length, 2);
});

ok("坏行跳过、能用的留下；size 认不出落空；duration 钳 1-3600、缺省落 5", () => {
  const mixed = parseStoryboardShots(JSON.stringify([
    { plot: "" }, { plot: "x", size: "特写" }, "str", null,
    { plot: "y", size: "大头", duration_sec: 9999 },
    { plot: "z" },
    { plot: "w", duration_sec: 0 },
    { plot: "v", duration_sec: null },
  ]));
  assert.equal(mixed.length, 5);
  assert.equal(mixed[0].size, "特写");
  assert.equal(mixed[1].size, "", "认不出的景别落空串");
  assert.equal(mixed[1].duration_sec, 3600);
  assert.deepEqual(mixed[2], { plot: "z", size: "", camera: "", duration_sec: 5 });
  assert.equal(mixed[3].duration_sec, 1);
  assert.equal(mixed[4].duration_sec, 5, "null 落缺省 5（fsutil.num 同口径）");
});

ok("超上限截断到 SHOTS_MAX", () => {
  const many = JSON.stringify(Array.from({ length: 40 }, (_, i) => ({ plot: `p${i}` })));
  assert.equal(parseStoryboardShots(many).length, SHOTS_MAX);
});

ok("坏形状显式拒（code 与 host 的 LlmError 同源）", () => {
  for (const bad of ["", "not json", "{}", "[]", "[1,2]", '[{"plot":""}]']) {
    let code = "";
    try {
      parseStoryboardShots(bad);
    } catch (exc) {
      code = exc instanceof StoryboardError ? exc.code : "other";
    }
    assert.equal(code, "llm_storyboard_invalid", bad);
  }
});

ok("景别词表与上限常量", () => {
  assert.deepEqual([...SHOT_SIZES], ["特写", "近景", "中景", "全景", "远景"]);
  assert.equal(SHOTS_MAX, 32);
});

ok("shotPrompt：景别 · 运镜拼在 plot 前；缺哪格落哪格", () => {
  assert.equal(shotPrompt({ plot: "女孩回头。", size: "中景", camera: "缓推", duration_sec: 5 }), "中景 · 缓推。女孩回头。");
  assert.equal(shotPrompt({ plot: "女孩回头。", size: "", camera: "缓推", duration_sec: 5 }), "缓推。女孩回头。");
  assert.equal(shotPrompt({ plot: "女孩回头。", size: "特写", camera: "", duration_sec: 5 }), "特写。女孩回头。");
  assert.equal(shotPrompt({ plot: "女孩回头。", size: "", camera: "", duration_sec: 5 }), "女孩回头。");
});

ok("shotFrames：17n+5 帧网格，至少一段；与引擎帧网格同口径", () => {
  // n = ceil((sec·fps − 5)/17)：5s·24fps → ceil(115/17) = 7 → 124
  assert.equal(shotFrames(5), 124);
  // 极短（1s·24fps → ceil(19/17) = 2 → 39）仍至少一段
  assert.equal(shotFrames(1), 39);
  // 0 / 负数也落至少一段（越窗由引擎显式拒，这里只算要发的值）
  assert.equal(shotFrames(0), 22);
  // 自定义帧率：2s·12fps → ceil(19/17) = 2 → 39
  assert.equal(shotFrames(2, 12), 39);
  // 网格自洽：发出去的帧数减 5 是 17 的整数倍，且不小于 (sec·fps − 5)
  for (const sec of [1, 3, 5, 10, 60]) {
    const frames = shotFrames(sec);
    assert.equal((frames - 5) % 17, 0, `frames=${frames}`);
    assert.ok(frames >= sec * 24 - 5, `frames=${frames} sec=${sec}`);
  }
});

console.log(`storyboard: ${n} ok`);