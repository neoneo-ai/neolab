/**
 * M9k 素材库卡面判据：列宽口径 / 缩略图设备像素档位 / 直链改尺寸。
 * 钉的是一件事 —— 卡面那张图不能被放大铺（放大就是糊）：
 *   1) 列宽算法与装箱器（lib/gallery-masonry.ts 的 _layout）逐字一致 —— 两处各算一套，
 *      前端就要按错的宽度去要缩略图；
 *   2) 缩略图按「卡面 CSS 宽 × 屏幕放大比」向上取档：150%~175% 缩放的屏幕上 400 卡宽
 *      要 580~680 设备像素，后端旧口径的固定 320 就是糊的根子；
 *   3) 只动后端直链里 `w=` 那一段：token 与 `local=1` 原样留着 —— 前端手拼址在配对端上就是破图；
 *   4) kind "other"（`.jsonl` 这类认不出的扩展名）永不铺卡：卡面只剩原文件直链 = 一张破图。
 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import {
  MASONRY_COLUMN_W, MASONRY_MAX_COLUMNS, CARD_CHROME_PX, THUMB_LADDER,
  cardWidthOf, thumbPxOf, withThumbWidth,
} from "../../.tmp-m7/lib/gallery-layout.js";
import { GAP } from "../../.tmp-m7/lib/gallery-masonry.js";

let n = 0;
const ok = (label, fn) => { fn(); n += 1; console.log(`  ok  ${label}`); };
const srcOf = (rel) => readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8");
const gridSrc = srcOf("../../src/lib/gallery-grid.ts");
const layoutSrc = srcOf("../../src/lib/gallery-layout.ts");
const masonrySrc = srcOf("../../src/lib/gallery-masonry.ts");

/* ---------- 列宽：与装箱器同一发算法 ---------- */
ok("窄容器夹住定宽列、常规页宽落定宽列", () => {
  assert.equal(cardWidthOf(0), MASONRY_COLUMN_W, "容器还没进 DOM 时按定宽列落位");
  assert.equal(cardWidthOf(-5), MASONRY_COLUMN_W);
  assert.equal(cardWidthOf(200), 200, "容器比定宽列还窄：卡不能比容器宽");
  assert.equal(cardWidthOf(1200), MASONRY_COLUMN_W, "floor(1212/412)=2 列，不夹列数就是定宽");
});

ok("宽屏夹到列数上限时余宽摊给每一列（与 _layout 同）", () => {
  const width = MASONRY_MAX_COLUMNS * MASONRY_COLUMN_W
    + (MASONRY_MAX_COLUMNS - 1) * GAP + 800;
  const cw = cardWidthOf(width);
  assert.ok(cw > MASONRY_COLUMN_W, "夹住列数之后卡要变宽，页面右沿不留一条整幅空白");
  assert.ok(cw * MASONRY_MAX_COLUMNS + (MASONRY_MAX_COLUMNS - 1) * GAP <= width, "摊完不越过容器");
  assert.equal(cw, cardWidthOf(width, MASONRY_COLUMN_W, MASONRY_MAX_COLUMNS));
});

ok("布局层不自己排第二套列数：GAP 只从装箱器那一份读", () => {
  assert.ok(masonrySrc.includes("export const GAP"));
  assert.ok(layoutSrc.includes("import { GAP as MASONRY_GAP }"));
});

/* ---------- 缩略图尺寸：设备像素向上取档 ---------- */
const CARD_CSS_W = MASONRY_COLUMN_W - CARD_CHROME_PX;   // 388：卡面真正的宽度

ok("常规屏幕给 448、125%~175% 缩放往上取档、200% 给 832", () => {
  assert.equal(thumbPxOf(1600, 1), 448);
  assert.equal(thumbPxOf(1600, 1.25), 576);
  assert.equal(thumbPxOf(1600, 1.67), 704);
  assert.equal(thumbPxOf(1600, 2), 832);
});

ok("卡面永不被放大铺：每一档都吃得住 css 宽 × 放大比", () => {
  for (const dpr of [1, 1.25, 1.5, 1.67, 1.75, 2, 2.5]) {
    assert.ok(thumbPxOf(1200, dpr) >= CARD_CSS_W * dpr, `dpr=${dpr} 那一档不够吃`);
  }
  assert.equal(thumbPxOf(1200, 12), THUMB_LADDER[THUMB_LADDER.length - 1], "再大的屏夹在档位顶上");
});

ok("宽屏摊宽的卡跟着要更大的缩略图", () => {
  const wide = MASONRY_MAX_COLUMNS * MASONRY_COLUMN_W + (MASONRY_MAX_COLUMNS - 1) * GAP + 800;
  assert.ok(thumbPxOf(wide, 2) > thumbPxOf(1200, 2), "卡片变宽了，缩略图不能还停在原档");
});

ok("档位表是升序的定档：尺寸进后端缓存键，一发一个数就是缓存洪水", () => {
  for (let i = 1; i < THUMB_LADDER.length; i += 1) {
    assert.ok(THUMB_LADDER[i] > THUMB_LADDER[i - 1], "档位必须严格升序");
  }
  assert.ok(THUMB_LADDER[0] >= 32, "最小档不低于后端下限");
});

/* ---------- 直链只改 w= ---------- */
ok("改尺寸不拼址：token 与 local=1 原样留着", () => {
  const url = "/studio/media/asset?id=cloud/a/b.png&mode=thumb&token=deadbeef&local=1";
  const next = withThumbWidth(url, 448);
  assert.ok(next.includes("w=448"), "尺寸进去了");
  assert.ok(next.includes("token=deadbeef"), "token 不能丢");
  assert.ok(next.includes("local=1"), "云端只认本地缓存那一条不能丢");
  assert.ok(next.startsWith("/studio/media/asset?id=cloud/a/b.png&mode=thumb&token=deadbeef&local=1"),
    "只追加，不动既有段");
});

ok("已有 w= 是替换不是叠第二发", () => {
  const rep = withThumbWidth("/studio/media/asset?id=gallery/a.png&mode=thumb&w=320&token=t", 576);
  assert.ok(rep.includes("w=576") && !rep.includes("w=320"), rep);
  assert.equal((rep.match(/w=\d+/g) || []).length, 1, "一发链接只有一个 w=");
});

ok("拿不到尺寸照抄原链：空链、零宽、非数都不动它", () => {
  const url = "/studio/media/asset?id=gallery/a.png&mode=thumb&token=t";
  assert.equal(withThumbWidth("", 448), "");
  assert.equal(withThumbWidth(url, 0), url);
  assert.equal(withThumbWidth(url, NaN), url);
  assert.equal(withThumbWidth(url, 8_000), `${url}&w=1024`, "越界夹在档位顶上");
});

/* ---------- 卡片契约 ---------- */
ok("认不出的扩展名不铺卡：kind=other 在网格这一层拦掉", () => {
  assert.ok(/it\.kind !== "other"/.test(gridSrc),
    "`.jsonl` 这类只有原文件直链，铺出来就是破图（产物根后端已挡，这里第二道）");
});

ok("图格与目录封面都过取尺寸这一发", () => {
  assert.ok(gridSrc.includes("withThumbWidth(it.url, px)"), "图片卡面");
  assert.ok(gridSrc.includes("{ poster: withThumbWidth(it.url, px) }"), "视频静封面");
  assert.ok(gridSrc.includes("withThumbWidth(cover, px)"), "目录卡封面");
  assert.ok(gridSrc.includes("thumbPxOf(grid.clientWidth"), "按容器实宽取档，不是写死的数");
});

console.log(`m23-gallery-thumb: ${n} 判据通过`);
