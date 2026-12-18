/**
 * @ 提及纯逻辑判据（lib/agent-mention）：词元识别 / 本机闸 / 名单过滤 / 选中替换 / 常量口径。
 * 视图只管 DOM 与键位 —— 纯逻辑钉在这一份。
 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import {
  MENTION_DIR_MAX, MENTION_PICK_KINDS, MENTION_ROWS_CAP, MENTION_TYPE_FILTERS,
  applyMention, directoryOf, filterMentionRows, interleaveByKind, isLocalAsset,
  listDirectories, mentionPreview, mentionTokenAt, scopeRows,
} from "../../.tmp-m7/lib/agent-mention.js";

let passed = 0;
function ok(name, fn) {
  fn();
  passed += 1;
  console.log(`  ok  ${name}`);
}

const row = (id, basename, kind) => ({ id, basename, name: id, kind });

ok("词元识别：行首与空白后都认，空 needle 也认", () => {
  assert.deepEqual(mentionTokenAt("@probe", 6), [0, 6, "probe"]);
  assert.deepEqual(mentionTokenAt("用 @probe", 8), [2, 8, "probe"]);
  assert.deepEqual(mentionTokenAt("用 @", 3), [2, 3, ""]);
  assert.deepEqual(mentionTokenAt("@a @b", 5), [3, 5, "b"]);
});

ok("词元不认：@ 不在光标前结尾、前面非空白非行首", () => {
  assert.equal(mentionTokenAt("probe@", 6), null);
  assert.equal(mentionTokenAt("ab @c", 2), null);
  assert.equal(mentionTokenAt("", 0), null);
});

ok("本机闸：cloud/ 坐标不算本机文件", () => {
  assert.equal(isLocalAsset(row("cloud/x/a.png", "a.png")), false);
  assert.equal(isLocalAsset(row("gallery/x/a.png", "a.png")), true);
  assert.equal(isLocalAsset(row("output/a.png", "a.png")), true);
  assert.equal(isLocalAsset(row("input/a.png", "a.png")), true);
  assert.equal(isLocalAsset(row("d-ab12cd34ef/a.png", "a.png")), true);
});

ok("过滤：空 needle 全给；basename 与全名都命中、大小写不敏感；不中给空", () => {
  const rows = [row("output/武士.png", "武士.png"), row("output/couple/metro.png", "metro.png")];
  assert.equal(filterMentionRows(rows, "").length, 2);
  assert.equal(filterMentionRows(rows, "武士").length, 1);
  assert.equal(filterMentionRows(rows, "METRO").length, 1);
  assert.equal(filterMentionRows(rows, "couple").length, 1);
  assert.equal(filterMentionRows(rows, "zz").length, 0);
});

ok("选中替换：@ 词元换 `@<basename> `，光标落在新词元后", () => {
  const applied = applyMention("用 @pro", [2, 6], row("output/probe.png", "probe.png"));
  assert.equal(applied.value, "用 @probe.png ");
  assert.equal(applied.caret, 13);
  const mid = applyMention("用 @pro 收尾", [2, 6], row("output/probe.png", "probe.png"));
  assert.equal(mid.value, "用 @probe.png  收尾");
  assert.equal(mid.caret, 13);
});

ok("常量口径：拾取三档（text 不进）、名单上限", () => {
  assert.deepEqual([...MENTION_PICK_KINDS], ["image", "video", "audio", "prompt", "model"]);
  assert.equal(MENTION_ROWS_CAP, 100);
});

ok("目录段与目录条目：去重带条数、首现顺序", () => {
  const rows = [
    row("output/sub/a.png", "a.png", "image"),
    row("output/sub/b.png", "b.png", "image"),
    row("output/c.png", "c.png", "video"),
  ];
  assert.equal(directoryOf(rows[0]), "output/sub");
  assert.equal(directoryOf(row("output/c.png", "c.png", "video")), "output");
  assert.deepEqual(listDirectories(rows), [
    { dir: "output/sub", count: 2 },
    { dir: "output", count: 1 },
  ]);
});

ok("三档叠筛：needle × 类型档 × 目录档", () => {
  const rows = [
    row("output/sub/a.png", "a.png", "image"),
    row("output/sub/v.mp4", "v.mp4", "video"),
    row("output/x/b.png", "b.png", "image"),
  ];
  assert.equal(scopeRows(rows, "", "", "").length, 3);
  assert.equal(scopeRows(rows, "", "image", "").length, 2);
  assert.equal(scopeRows(rows, "", "", "output/sub").length, 2);
  assert.equal(scopeRows(rows, "v.mp4", "image", "").length, 0);
  assert.equal(scopeRows(rows, "", "image", "output/sub").length, 1);
});

ok("常量口径：类型档头一项是全部 + 目录行上限", () => {
  assert.deepEqual([...MENTION_TYPE_FILTERS], ["", "image", "video", "audio", "prompt", "model"]);
  assert.equal(MENTION_DIR_MAX, 4);
});

ok("预览位二选一：图/视频静封面按图铺，都铺不了落字母占位（jpg 不喂 <video>）", () => {
  const img = mentionPreview({ id: "output/a.png", basename: "a.png", kind: "image", url: "u1", thumb_ok: true });
  assert.deepEqual(img, { tag: "img", src: "u1", letter: "" });
  // 视频的 url 是静封面（本机首帧 / 云端缩略图）：按图铺，不摆播不了的视频格
  const vid = mentionPreview({ id: "output/v.mp4", basename: "v.mp4", kind: "video", url: "u2" });
  assert.deepEqual(vid, { tag: "img", src: "u2", letter: "" });
  // 没封面：落原文件位（视图侧抓首帧，取回前字母占位）
  const vidBare = mentionPreview({ id: "output/v2.mp4", basename: "v2.mp4", kind: "video", url: "" });
  assert.deepEqual(vidBare, { tag: "video", src: "", letter: "v" });
  const vidSrc = mentionPreview({ id: "output/v3.mp4", basename: "v3.mp4", kind: "video", url: "", src: "F:/o/v3.mp4" });
  assert.deepEqual(vidSrc, { tag: "video", src: "F:/o/v3.mp4", letter: "v" });
  // 有预览位先铺它（即见缩略图），不落在抓帧路上
  const vidPv = mentionPreview({ id: "output/v4.mp4", basename: "v4.mp4", kind: "video", url: "", preview_url: "P480" });
  assert.deepEqual(vidPv, { tag: "img", src: "P480", letter: "" });
  const none = mentionPreview({ id: "output/a.bin", basename: "a.bin", kind: "other", url: "" });
  assert.deepEqual(none, { tag: "kind", src: "", letter: "o" });
});

ok("交错：每类新在前轮流出，默认视图不让一类吃满前排", () => {
  const rows = [
    row("output/v1.mp4", "v1.mp4", "video"),
    row("output/i1.png", "i1.png", "image"),
    row("output/v2.mp4", "v2.mp4", "video"),
    row("output/i2.png", "i2.png", "image"),
    row("output/a1.wav", "a1.wav", "audio"),
  ];
  // 先排新在前（调用方职责），交错后每轮 image / video / audio 各一枚。
  const out = interleaveByKind(rows, MENTION_PICK_KINDS);
  assert.deepEqual(out.map((r) => r.basename), ["i1.png", "v1.mp4", "a1.wav", "i2.png", "v2.mp4"]);
  // 空输入空出空；单类全给且保序。
  assert.deepEqual(interleaveByKind([], MENTION_PICK_KINDS), []);
  const onlyVideo = [row("output/v1.mp4", "v1.mp4", "video"), row("output/v2.mp4", "v2.mp4", "video")];
  assert.deepEqual(interleaveByKind(onlyVideo, MENTION_PICK_KINDS).map((r) => r.basename), ["v1.mp4", "v2.mp4"]);
  // kinds 没列到的类排末尾，不丢。
  const withOther = [row("output/x1.bin", "x1.bin", "other"), row("output/i1.png", "i1.png", "image")];
  const mixed = interleaveByKind(withOther, MENTION_PICK_KINDS);
  assert.equal(mixed.length, 2);
  assert.equal(mixed[0].basename, "i1.png");
  assert.equal(mixed[1].basename, "x1.bin");
});

console.log(`agent-mention: ${passed} checks passed`);