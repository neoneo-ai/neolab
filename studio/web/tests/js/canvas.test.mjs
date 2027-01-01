/**
 * 画布判据（纯逻辑 + 页面契约）：视口变换 / 连线几何 / 命中与落位 / 节点建复制 /
 * 读写盘形状 / 撤销重做 / 运行链分档 / 加节点菜单与背景三挡 / 注册表与样式接线 / 素材坐标归一。
 *
 * 判据口径与 docs/migration-plan.md 的 M10 一节、源端 `studio/web/studio/pages/canvas/`
 * 对齐，钉的是 lib/canvas-geometry.ts 与 lib/canvas-store.ts 两层（DOM 与请求在
 * views/canvas/*，不进 Node）：
 *   1) 视口：屏幕↔世界互为逆、滚轮锚点不漂、缩放钳在 [0.05, 5]、平移不动 k；
 *   2) 连线：横轴右出左入、上下叠放走竖轴、自连与悬空端点谈不拢、同方向不重复画、
 *      删节点连带删线；
 *   3) 落位：图片按原图比例且永不超出默认框、网格铺位不重叠、适应内容空画布不甩画面；
 *   4) 读写盘：与后端 `_clean_project` 同键（background_mode 是 snake_case）、
 *      type 原样保留（源端改写回 text 是迁移计划第 183-184 行点名要改的那一处）、
 *      缺字段回默认、未知键忽略、越限在落盘前就说清楚；
 *   5) 撤销栈只记节点与连线，视口与背景不进栈；新改动清重做栈；深度封顶；
 *   6) 接线：注册表把画布置为 ready、main 映射 renderCanvas、引擎七条接口齐、
 *      页面只经引擎走盘且离线锁认 service_unreachable、画布用到的样式类在 styles.css 里都有。
 *   7) 素材坐标：节点里只存媒体坐标（`input/x.png` 这一族）—— 预览按素材根表把绝对路径换回
 *      坐标、交引擎换成磁盘路径（engine_gaps.md:17 只吃磁盘路径），认不出的落占位；
 *      旧画布文件里存的是绝对路径，不能一打开就是一张破图加一行摊出来的路径。
 * 画布读写与出图出片落盘那几条要真服务，由 scripts/smoke_m10.py 跑；本文件只钉纯逻辑与页面契约。
 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import {
  CONNECTION_HIT_WIDTH, GRID_SIZE, MAX_SCALE, MIN_SCALE,
  activeConnectionPathD, addConnection, canvasToScreen, connectionAxis, connectionEnds,
  connectionPathD, fitViewport, getConnectionDropTarget, getConnectionTargetAnchor,
  gridGeometry, hitConnection, marqueeSelect, moveNodes, nodeBounds, normalizeConnection,
  overlaps, panViewport, placeGrid, removeNodes, resizeNode, screenToCanvas, sidePoint,
  zoomViewportAt,
} from "../../.tmp-m7/lib/canvas-geometry.js";
import {
  ADD_GROUPS, ADD_MENU, BACKGROUND_MODES, DEFAULT_BACKGROUND, DUPLICATE_OFFSET, HISTORY_MAX,
  MAX_CONNECTIONS, MAX_NODES, NODE_TYPES, RUN_LABELS, UNIMPLEMENTED_RUNS,
  assetBaseName, canRun, createCanvasNode, createHistory, duplicateNodes, emptyCanvasState, faceFor,
  fitImageSize, genStatusText, heroOf, isDisabled, limitIssue, metaBool, metaNum, metaStr, newNodeId,
  nodeContent, nodeImages, nodeParams, nodePath, readCanvas, resolveAssetId, resolveDiskPath,
  runKind, runLabelFor, serializeCanvas, snapshotCanvas, upstreamNodes, downstreamNodes,
} from "../../.tmp-m7/lib/canvas-store.js";
import {
  HANDOFF_MAX, HANDOFF_TTL_MS, clearCanvasHandoff, handoffPositions, orderHandoff,
  peekCanvasHandoff, setCanvasHandoff, takeCanvasHandoff,
} from "../../.tmp-m7/lib/canvas-handoff.js";
import { appById, pageId, tabAppIds } from "../../.tmp-m7/lib/registry.js";

let n = 0;
const ok = (label, fn) => { fn(); n += 1; console.log(`  ok  ${label}`); };

const srcOf = (rel) => readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8");
const pageSrc = srcOf("../../src/views/canvas/page.ts");
const nodesSrc = srcOf("../../src/views/canvas/nodes.ts");
const connectionsSrc = srcOf("../../src/views/canvas/connections.ts");
const genSrc = srcOf("../../src/views/canvas/gen.ts");
const presetGuideSrc = srcOf("../../src/lib/preset-guide.ts");
const interactionsSrc = srcOf("../../src/views/canvas/interactions.ts");
const registrySrc = srcOf("../../src/lib/registry.ts");
const mainSrc = srcOf("../../src/main.ts");
const engineSrc = srcOf("../../src/engine.ts");
const stylesSrc = srcOf("../../src/styles.css");
const composerSrc = srcOf("../../src/composer.ts");
const assetsSrc = srcOf("../../src/views/assets.ts");
const imageSrc = srcOf("../../src/views/image.ts");
const videoSrc = srcOf("../../src/views/video.ts");
const uiSrc = srcOf("../../src/ui.ts");

const node = (id, x, y, w = 200, h = 120) => ({ id, position: { x, y }, width: w, height: h });
const vp = (x = 0, y = 0, k = 1) => ({ x, y, k });

/* ---------- 1. 视口变换 ---------- */

ok("屏幕↔世界互为逆：来回一趟落回原格（差一个浮点尾）", () => {
  const view = vp(120, -80, 1.7);
  const rect = { left: 40, top: 24 };
  const world = screenToCanvas(view, 640, 400, rect);
  const back = canvasToScreen(view, world.x, world.y, rect);
  assert.ok(Math.abs(back.x - 640) < 1e-9 && Math.abs(back.y - 400) < 1e-9, `${back}`);
});

ok("滚轮锚点不漂：指针那一格缩放前后是同一个世界点", () => {
  const view = vp(60, 30, 1);
  const next = zoomViewportAt(view, 500, 300, -100);
  const before = screenToCanvas(view, 500, 300, { left: 0, top: 0 });
  const after = screenToCanvas(next, 500, 300, { left: 0, top: 0 });
  assert.ok(Math.abs(before.x - after.x) < 1e-9 && Math.abs(before.y - after.y) < 1e-9,
    `锚点漂了 ${before} → ${after}`);
  assert.ok(next.k > view.k, "deltaY<0 是放大");
});

ok("缩放钳在 [0.05, 5]：滚到头就停，不把画面缩成 0 或撑成无穷", () => {
  let view = vp(0, 0, 1);
  for (let i = 0; i < 200; i += 1) view = zoomViewportAt(view, 400, 300, -100);
  assert.equal(view.k, MAX_SCALE);
  for (let i = 0; i < 400; i += 1) view = zoomViewportAt(view, 400, 300, 100);
  assert.equal(view.k, MIN_SCALE);
});

ok("平移只挪 x/y，k 不动（缩放后的画面不能被一次平移拉回 100%）", () => {
  const next = panViewport(vp(10, 20, 0.5), 100, 100, 160, 70);
  assert.deepEqual(next, { x: 70, y: -10, k: 0.5 });

/* ---------- 2. 外接矩形与适应内容 ---------- */

ok("nodeBounds：空表回 null，「适应内容」在空画布上不把画面甩飞", () => {
  assert.equal(nodeBounds([]), null);
  assert.deepEqual(fitViewport([], 800, 600), { x: 0, y: 0, k: 1 });
  assert.deepEqual(fitViewport([node("a", 10, 10)], 0, 600), { x: 0, y: 0, k: 1 }, "stage 宽度 0 不算");
});

ok("fitViewport：把节点连边距一起框进窗口，k 钳在 [MIN,MAX]", () => {
  const nodes = [node("a", 0, 0, 200, 100), node("b", 800, 600, 200, 100)];
  const view = fitViewport(nodes, 1000, 800, 64);
  // 内容 1000×700 + 边距 128 → k = 1000/1128
  assert.ok(Math.abs(view.k - 1000 / 1128) < 1e-9, `${view.k}`);
  // 内容左右各留一样宽的边距
  const leftScreen = view.x + 0 * view.k;
  const rightScreen = view.x + 1000 * view.k;
  assert.ok(Math.abs(leftScreen - (1000 - rightScreen)) < 1e-9, `${leftScreen} / ${rightScreen}`);
  const tiny = fitViewport([node("a", 0, 0, 100000, 100000)], 1000, 1000);
  assert.equal(tiny.k, MIN_SCALE, "超大内容钳到下限");
});

/* ---------- 3. 连线几何 ---------- */

ok("连线走哪根轴：横向有交就是上下叠放走竖轴，正好贴边不算叠放", () => {
  assert.equal(connectionAxis(node("a", 0, 0, 200, 100), node("b", 100, 200, 200, 100)), "y");
  assert.equal(connectionAxis(node("a", 0, 0, 200, 100), node("b", 200, 0, 200, 100)), "x", "贴边照旧走左右");
  assert.equal(connectionAxis(node("a", 0, 0, 200, 100), node("b", 500, 0, 200, 100)), "x");
});

ok("横轴右出左入（ComfyUI 口径）：路径端点落在两台节点的右面与左面", () => {
  const from = node("a", 0, 0, 200, 100), to = node("b", 500, 0, 200, 100);
  const { start, end, curvature } = connectionEnds(from, to);
  assert.deepEqual(start, { x: 200, y: 50 });
  assert.deepEqual(end, { x: 500, y: 50 });
  assert.equal(curvature, 150, "曲率 = max(轴上距离*0.5, 50)");
  const d = connectionPathD(from, to);
  assert.ok(d.startsWith("M 200 50 C") && d.endsWith("500 50"), d);
});

ok("竖轴按谁在谁下方：上面那台出线、下面那台收线（串联正文铺在车厢正上方就这一发）", () => {
  const top = node("a", 0, 0, 200, 100), bottom = node("b", 40, 300, 200, 100);
  const { start, end } = connectionEnds(top, bottom);
  assert.deepEqual(start, { x: 100, y: 100 }, "从顶节点底边出");
  assert.deepEqual(end, { x: 140, y: 300 }, "落进底节点顶边");
  const up = connectionEnds(bottom, top);
  assert.deepEqual(up.start, { x: 140, y: 300 });
  assert.deepEqual(up.end, { x: 100, y: 100 });
});

ok("拉线中的虚线：源端钉在起手接线点上，落到候选节点就吸到迎过来的那一面", () => {
  const from = node("a", 0, 0, 200, 100), to = node("b", 500, 0, 200, 100);
  const handle = { handleType: "source", nodeId: "a" };
  const free = activeConnectionPathD(from, handle, { x: 300, y: 40 }, null);
  assert.ok(free.startsWith("M 200 50 C") && free.endsWith("300 40"), free);
  const snapped = activeConnectionPathD(from, handle, { x: 520, y: 50 }, to);
  assert.ok(snapped.startsWith("M 200 50 C") && snapped.endsWith("500 50"), snapped);
  assert.equal(activeConnectionPathD(null, handle, { x: 0, y: 0 }, null), "", "起手节点不在表上就不画线");
  // 从输入那一头往回拖：悬空那头吸到候选节点迎过来的右面，钉住的那头是自己的左面
  const back = activeConnectionPathD(to, { handleType: "target", nodeId: "b" }, { x: 400, y: 20 }, from);
  assert.ok(back.startsWith("M 200 50 C") && back.endsWith("500 50"), back);
  const freeBack = activeConnectionPathD(to, { handleType: "target", nodeId: "b" }, { x: 400, y: 20 }, null);
  assert.ok(freeBack.startsWith("M 400 20 C") && freeBack.endsWith("500 50"), freeBack);
});

ok("normalizeConnection：自连与端点不在表上谈不拢回 null", () => {
  const nodes = [node("a", 0, 0), node("b", 300, 0)];
  assert.deepEqual(normalizeConnection("a", "b", nodes), { fromNodeId: "a", toNodeId: "b" });
  assert.equal(normalizeConnection("a", "a", nodes), null);
  assert.equal(normalizeConnection("a", "ghost", nodes), null);
});

ok("addConnection：同方向不重复画，反方向算另一条（上游 exists 检查）", () => {
  const nodes = [node("a", 0, 0), node("b", 300, 0)];
  let conns = addConnection([], nodes, "a", "b");
  assert.equal(conns.length, 1);
  conns = addConnection(conns, nodes, "a", "b");
  assert.equal(conns.length, 1, "同方向再来一条要原样返回");
  conns = addConnection(conns, nodes, "b", "a");
  assert.equal(conns.length, 2, "反方向是另一条");
  conns = addConnection(conns, nodes, "a", "ghost");
  assert.equal(conns.length, 2, "谈不拢不改动");
});

});

ok("网格几何跟着画面走：格距 48*k，视口原点取模；缩到 0.12 以下切细点", () => {
  const g = gridGeometry(vp(0, 0, 1));
  assert.equal(g.backgroundSize, `${GRID_SIZE}px ${GRID_SIZE}px`);
  assert.equal(g.fine, false);
  const zoomed = gridGeometry(vp(0, 0, 0.5));
  assert.equal(zoomed.backgroundSize, `${GRID_SIZE * 0.5}px ${GRID_SIZE * 0.5}px`);
  assert.equal(zoomed.fine, false);
  assert.equal(gridGeometry(vp(0, 0, 0.11)).fine, true, "0.11 要切细点，否则整片糊成灰");
  const moved = gridGeometry(vp(100, 60, 1));
  assert.equal(moved.backgroundPosition, `${100 % GRID_SIZE}px ${60 % GRID_SIZE}px`);
});

ok("removeNodes：删节点连带删掉两端接在它上面的连线", () => {
  const nodes = [node("a", 0, 0), node("b", 300, 0), node("c", 600, 0)];
  const conns = addConnection(addConnection([], nodes, "a", "b"), nodes, "b", "c");
  const got = removeNodes(nodes, conns, ["b"]);
  assert.deepEqual(got.nodes.map((x) => x.id), ["a", "c"]);
  assert.equal(got.connections.length, 0, "接在 b 上的两条都要没");
});

ok("moveNodes：只搬选中的那几张，其余原样（连 id 都不换）", () => {
  const nodes = [node("a", 0, 0), node("b", 300, 0)];
  const moved = moveNodes(nodes, ["a"], 10, -20);
  assert.deepEqual(moved[0].position, { x: 10, y: -20 });
  assert.equal(moved[1], nodes[1], "没选中的那张是同一个对象");
});

ok("框选：AABB 相交即选中，baseIds 把框前那一批带进来（Shift 加选）", () => {
  const nodes = [node("a", 0, 0, 100, 100), node("b", 500, 500, 100, 100)];
  assert.deepEqual(marqueeSelect(nodes, { left: 50, top: 50, width: 10, height: 10 }), ["a"]);
  assert.deepEqual(marqueeSelect(nodes, { left: 0, top: 0, width: 0, height: 0 }), [], "零宽框不选");
  const base = marqueeSelect(nodes, { left: 50, top: 50, width: 10, height: 10 }, ["b"]);
  assert.deepEqual(base.sort(), ["a", "b"]);
});

ok("拖角上的尺寸柄：最小 220×160，左/上的柄把节点原点往回挪（右下的角不能跟着跑）", () => {
  const a = resizeNode(node("a", 100, 100, 300, 200), "bottom-right", 50, 40, false);
  assert.deepEqual(a, { width: 350, height: 240, x: 100, y: 100 });
  const b = resizeNode(node("b", 100, 100, 300, 200), "top-left", 400, 400, false);
  assert.deepEqual(b, { width: 220, height: 160, x: 180, y: 140 }, "钳到最小且原点跟着走");
  assert.equal(b.x + b.width, 400, "右下的角不动");
  assert.equal(b.y + b.height, 300);
  const c = resizeNode(node("c", 0, 0, 400, 200), "bottom-right", 100, 0, true);
  assert.equal(c.width, 500);
  assert.equal(c.height, 250, "锁比例按主轴算另一边");
});

ok("命中采样与缩放口径：阈值除以 k，缩到 0.1 也点得中（屏幕那一侧恒为 16px 透明描边）", () => {
  const from = node("a", 0, 0, 200, 100), to = node("b", 500, 0, 200, 100);
  assert.equal(CONNECTION_HIT_WIDTH, 16, "屏幕那一侧的透明描边宽度");
  assert.ok(hitConnection({ x: 350, y: 50 }, from, to, 1), "线正中要命中");
  assert.ok(!hitConnection({ x: 350, y: 400 }, from, to, 1), "离线 350px 不命中");
  // 世界侧容差 = 屏幕 8px / k：k=0.1 时 40 世界单位内算命中，120 世界单位外要脱手
  assert.ok(hitConnection({ x: 350, y: 50 + 40 }, from, to, 0.1), "缩到 0.1 时 4 屏幕px 外照命中");
  assert.ok(!hitConnection({ x: 350, y: 50 + 120 }, from, to, 0.1), "12 屏幕px 外要脱手");
  assert.ok(hitConnection({ x: 350, y: 50 + 4 }, from, to, 1), "k=1 时 4px 内命中");
  assert.ok(!hitConnection({ x: 350, y: 50 + 12 }, from, to, 1), "k=1 时 12px 外脱手");
  // 竖轴叠放那一条走上下两面
  const top = node("a", 0, 0, 200, 100), bottom = node("b", 100, 200, 200, 100);
  assert.ok(hitConnection({ x: 150, y: 150 }, top, bottom, 1), "竖轴那条在中段命中");
  assert.ok(!hitConnection({ x: 150, y: 270 }, top, bottom, 0.1), "竖轴那条离线 12 屏幕px 脱手");
});

ok("拉线落点：节点内 > 锚点半径 > 外扩 32/k，起手那台自己不算目标", () => {
  const nodes = [node("a", 0, 0, 200, 100), node("b", 500, 0, 200, 100)];
  const handle = { handleType: "source", nodeId: "a" };
  assert.deepEqual(getConnectionDropTarget({ x: 550, y: 50 }, nodes, handle, 1),
    { nodeId: "b", isNearNode: true });
  assert.deepEqual(getConnectionDropTarget({ x: 50, y: 50 }, nodes, handle, 1),
    { nodeId: null, isNearNode: true }, "落回起手节点：近，但不能自连");
  assert.deepEqual(getConnectionDropTarget({ x: 2000, y: 2000 }, nodes, handle, 1),
    { nodeId: null, isNearNode: false });
  const anchor = getConnectionTargetAnchor(node("b", 500, 0, 200, 100), handle, node("a", 0, 0, 200, 100));
  assert.deepEqual(anchor, { x: 500, y: 50 }, "横着并排从右侧拖出要落在目标的左中");
});

ok("接线点四枚共用一份算法：sidePoint 落在四边中点", () => {
  const a = node("a", 100, 100, 200, 100);
  assert.deepEqual(sidePoint(a, "left"), { x: 100, y: 150 });
  assert.deepEqual(sidePoint(a, "right"), { x: 300, y: 150 });
  assert.deepEqual(sidePoint(a, "top"), { x: 200, y: 100 });
  assert.deepEqual(sidePoint(a, "bottom"), { x: 200, y: 200 });
});

ok("placeGrid：一行最多 4 个、跳过压着已有节点的格子（结果板一次铺几十张不能叠在一起）", () => {
  const size = { width: 340, height: 360 };
  assert.deepEqual(placeGrid([], size, { x: 0, y: 0 }), { x: 0, y: 0 });
  const taken = [node("a", 0, 0, 340, 360)];
  assert.deepEqual(placeGrid(taken, size, { x: 0, y: 0 }, 32, 4), { x: 372, y: 0 }, "第二格");
  const row = [0, 1, 2, 3].map((i) => node(`n${i}`, i * 372, 0, 340, 360));
  assert.deepEqual(placeGrid(row, size, { x: 0, y: 0 }, 32, 4), { x: 0, y: 392 }, "一行铺满落第二行");
  assert.ok(overlaps(node("a", 0, 0, 100, 100), node("b", 50, 50, 100, 100)));
  assert.ok(!overlaps(node("a", 0, 0, 100, 100), node("b", 100, 0, 100, 100)), "贴边不算压着");
});



/* ---------- 4. 节点规格与建节点 ---------- */

ok("faceFor：认不出的类型回落正文面（type 不丢，内容看得见）", () => {
  assert.equal(faceFor("image").body, "image");
  assert.equal(faceFor("ghost_type").body, "text");
  assert.equal(faceFor("ghost_type").css, "text");
});

ok("createCanvasNode：默认框按类型那一行，metadata 里钉过尺寸与标题就用钉的那一份", () => {
  const a = createCanvasNode("image", { x: 10, y: 20 });
  assert.deepEqual([a.width, a.height], [NODE_TYPES.image.w, NODE_TYPES.image.h]);
  assert.deepEqual(a.position, { x: 10, y: 20 });
  assert.equal(a.metadata.title, undefined, "默认不带 metadata");
  const b = createCanvasNode("image", { x: 0, y: 0 }, { title: "我的图", width: 500, height: 300 });
  assert.deepEqual([b.title, b.width, b.height], ["我的图", 500, 300]);
  const c = createCanvasNode("ghost_type", { x: 0, y: 0 });
  assert.equal(c.type, "ghost_type", "认不出的 type 照原样建（源端改写回 text 是迁移计划点名要改的那一处）");
  assert.equal(c.title, NODE_TYPES.text.title);
});

ok("newNodeId：同一批里不撞号（一次铺几十张时随机尾会撞）", () => {
  const ids = new Set(Array.from({ length: 200 }, () => newNodeId()));
  assert.equal(ids.size, 200);
});

ok("fitImageSize：长边贴框、短边按比例且不小于下限，永不超出默认框", () => {
  const box = { width: 340, height: 360 };
  assert.deepEqual(fitImageSize(2000, 1000, box), { width: 340, height: 170 });
  assert.deepEqual(fitImageSize(1000, 2000, box), { width: 180, height: 360 }, "长边贴框：高 360 时宽按 1:2 落 180");
  const near = fitImageSize(1000, 990, box);
  assert.ok(near.width <= box.width && near.height <= box.height, `不能超出默认框：${near}`);
  const square = fitImageSize(100, 100, box);
  assert.ok(square.width >= 120 && square.height >= 120, `短边下限：${square}`);
  assert.equal(fitImageSize(0, 100, box), null, "宽 0 读不出比例");
  assert.equal(fitImageSize(NaN, 100, box), null);
});

ok("duplicateNodes：新 id、偏移落位、尺寸标题照抄；跨出选中集的连线不跟", () => {
  const a = createCanvasNode("image", { x: 0, y: 0 }, { path: "input/a.png" });
  const b = createCanvasNode("text", { x: 400, y: 0 }, { content: "正文" });
  const c = createCanvasNode("text", { x: 800, y: 0 });
  const nodes = [a, b, c];
  const conns = addConnection(addConnection([], nodes, a.id, b.id), nodes, b.id, c.id);
  const got = duplicateNodes(nodes, conns, [a.id, b.id]);
  assert.equal(got.nodes.length, 2);
  assert.ok(!got.nodes.some((x) => x.id === a.id || x.id === b.id), "新 id");
  assert.deepEqual(got.nodes[0].position, { x: DUPLICATE_OFFSET, y: DUPLICATE_OFFSET });
  assert.equal(got.nodes[0].metadata.path, "input/a.png", "metadata 整份带上");
  assert.equal(got.nodes[1].metadata.content, "正文");
  assert.equal(got.connections.length, 1, "只跟 a→b 那一条，b→c 跨出选中集不跟");
  assert.deepEqual(got.connections[0], {
    id: `conn-${got.ids[0]}-${got.ids[1]}`, fromNodeId: got.ids[0], toNodeId: got.ids[1],
  });
});

/* ---------- 5. 运行链分档（出图 / 出片 / 编辑 / 故事板四条） ---------- */

ok("runKind：生成节点按 metadata.kind 分档，编辑走编辑链，故事板走镜头表；输入节点与成片没有运行钮", () => {
  assert.equal(runKind(createCanvasNode("gen", { x: 0, y: 0 })), "image");
  assert.equal(runKind(createCanvasNode("gen", { x: 0, y: 0 }, { kind: "video" })), "video");
  assert.equal(runKind(createCanvasNode("edit", { x: 0, y: 0 })), "edit");
  assert.equal(runKind(createCanvasNode("storyboard", { x: 0, y: 0 })), "storyboard");
  for (const type of ["image", "text", "video", "video_in", "audio_in"]) {
    assert.equal(runKind(createCanvasNode(type, { x: 0, y: 0 })), null, `${type} 不该有运行链`);
  }
});

ok("链没做的三条不铺按钮（enhance / reverse / car 要等 M11 与 M12）", () => {
  for (const type of ["enhance", "reverse", "recipe"]) {
    const one = createCanvasNode(type, { x: 0, y: 0 });
    assert.equal(canRun(one), false, `${type} 铺了运行钮`);
    assert.equal(runLabelFor(one), "");
  }
  assert.deepEqual(Object.keys(UNIMPLEMENTED_RUNS).sort(), ["car", "enhance", "reverse"]);
});

ok("RUN_LABELS 四条链齐全：出片落 video、出图与编辑落 image、故事板落自身（写回读这一位，链模块不各写一份类型名）", () => {
  assert.deepEqual(Object.keys(RUN_LABELS).sort(), ["edit", "image", "storyboard", "video"]);
  assert.equal(RUN_LABELS.image.out, "image");
  assert.equal(RUN_LABELS.video.out, "video");
  assert.equal(RUN_LABELS.edit.out, "image");
  assert.equal(RUN_LABELS.storyboard.out, "storyboard");
  for (const label of Object.values(RUN_LABELS)) {
    for (const key of ["btn", "tip", "queued", "running", "progress", "fail", "failToast",
      "done", "cancelled", "fell", "offline", "gateNote", "cap"]) {
      assert.ok(label[key] && label[key].length > 0, `${label.btn} 缺 ${key}`);
    }
  }
  assert.equal(runLabelFor(createCanvasNode("gen", { x: 0, y: 0 }, { kind: "video" })), RUN_LABELS.video.btn);
});

ok("上游 / 下游只看直连这一条边：停用节点默认跳过，includeDisabled 才带出来", () => {
  const a = createCanvasNode("text", { x: 0, y: 0 }, { content: "词" });
  const off = createCanvasNode("text", { x: 0, y: 200 }, { disabled: true });
  const gen = createCanvasNode("gen", { x: 400, y: 0 });
  const tail = createCanvasNode("image", { x: 800, y: 0 });
  const state = emptyCanvasState("c1", "画布");
  state.nodes = [a, off, gen, tail];
  state.connections = [
    { id: "x1", fromNodeId: a.id, toNodeId: gen.id },
    { id: "x2", fromNodeId: off.id, toNodeId: gen.id },
    { id: "x3", fromNodeId: gen.id, toNodeId: tail.id },
  ];
  assert.deepEqual(upstreamNodes(state, gen.id).map((x) => x.id), [a.id]);
  assert.deepEqual(upstreamNodes(state, gen.id, { includeDisabled: true }).map((x) => x.id), [a.id, off.id]);
  assert.deepEqual(downstreamNodes(state, gen.id).map((x) => x.id), [tail.id]);
  assert.deepEqual(upstreamNodes(state, tail.id).map((x) => x.id), [gen.id], "不顺着链往下走");
  assert.equal(isDisabled(off), true);
  assert.equal(isDisabled(a), false);
});

ok("metadata 取值一律带兜底：旧画布缺键不炸", () => {
  const bare = { id: "n", type: "image", title: "", position: { x: 0, y: 0 }, width: 1, height: 1, metadata: {} };
  assert.equal(metaStr(bare, "path"), "");
  assert.equal(metaNum(bare, "count", 4), 4);
  assert.equal(metaBool(bare, "disabled"), false);
  assert.deepEqual(nodeImages(bare), []);
  assert.equal(nodePath(bare), "");
  assert.equal(nodeContent(bare), "");
  assert.equal(heroOf(bare), "", "没有图也没有主图回空串");
  const dirty = { ...bare, metadata: { images: ["a.png", 42, "b.png"], hero: "b.png", count: "3", seed: NaN } };
  assert.deepEqual(nodeImages(dirty), ["a.png", "b.png"], "非字符串项丢掉");
  assert.equal(heroOf(dirty), "b.png");
  assert.equal(metaNum(dirty, "count", 1), 1, "字符串数字不算数");
  assert.equal(metaNum(dirty, "seed", 7), 7, "NaN 不算数");
  const first = { ...bare, metadata: { images: ["z.png", "a.png"] } };
  assert.equal(heroOf(first), "z.png", "没钉主图用第一批第一张");
});



/* ---------- 6. 读写盘形状（与后端 canvas.py 唯一的契约） ---------- */

ok("serializeCanvas：键名与后端 _clean_project 同名（background_mode 是 snake_case）", () => {
  const state = emptyCanvasState("c1", "我的画布");
  const a = createCanvasNode("image", { x: 1, y: 2 }, { path: "input/a.png" });
  state.nodes = [a];
  state.connections = [{ id: "c", fromNodeId: a.id, toNodeId: a.id }];
  state.viewport = { x: 10, y: 20, k: 0.5 };
  state.backgroundMode = "lines";
  const out = serializeCanvas(state);
  assert.deepEqual(Object.keys(out).sort(), ["background_mode", "connections", "id", "nodes", "title", "viewport"]);
  assert.deepEqual(Object.keys(out.nodes[0]).sort(),
    ["height", "id", "metadata", "position", "title", "type", "width"],
    "节点就是后端认的七个键，一个不多一个不少");
  assert.equal(out.background_mode, "lines");
  // 落盘是深拷：改交出去的那一份不能把原状态一起改了
  out.nodes[0].metadata.path = "input/changed.png";
  assert.equal(a.metadata.path, "input/a.png");
});

ok("readCanvas：type 原样保留（源端改写回 text，存回去就丢了）", () => {
  const got = readCanvas({ nodes: [{ id: "n1", type: "enhance", position: { x: 0, y: 0 } }] });
  assert.equal(got.nodes[0].type, "enhance");
  assert.deepEqual([got.nodes[0].width, got.nodes[0].height], [NODE_TYPES.enhance.w, NODE_TYPES.enhance.h]);
  const ghost = readCanvas({ nodes: [{ id: "n1", type: "custom_face", position: { x: 0, y: 0 } }] });
  assert.equal(ghost.nodes[0].type, "custom_face", "后端不拦的自定义 type 照原样读");
  assert.deepEqual([ghost.nodes[0].width, ghost.nodes[0].height], [NODE_TYPES.text.w, NODE_TYPES.text.h]);
});

ok("readCanvas：缺字段回默认、未知键忽略、坏形状不炸", () => {
  const got = readCanvas({
    nodes: [
      { id: "n1", type: "image", width: -5, height: 0, position: { x: "10", y: null }, unknown_key: 1 },
      { id: "", type: "text" },
      null,
    ],
    viewport: { k: 0 },
    background_mode: "nope",
    unknown: 1,
  });
  assert.equal(got.nodes.length, 1, "没有 id 的节点丢掉");
  assert.deepEqual([got.nodes[0].width, got.nodes[0].height], [NODE_TYPES.image.w, NODE_TYPES.image.h], "歪尺寸回默认框");
  assert.deepEqual(got.nodes[0].position, { x: 10, y: 0 }, "认不出的坐标落 0");
  assert.equal(got.viewport.k, 1, "k<=0 回 1");
  assert.equal(got.backgroundMode, DEFAULT_BACKGROUND);
  assert.equal(got.title, "未命名画布");
  assert.deepEqual(readCanvas(null).nodes, []);
  assert.deepEqual(readCanvas("nope").connections, []);
});

ok("readCanvas：自连与悬空端点的连线读进来就丢（后端 _clean_connection 同一判据）", () => {
  const got = readCanvas({
    nodes: [{ id: "a", type: "text" }, { id: "b", type: "text" }],
    connections: [
      { id: "c1", fromNodeId: "a", toNodeId: "b" },
      { id: "c2", fromNodeId: "a", toNodeId: "a" },
      { id: "c3", fromNodeId: "a", toNodeId: "ghost" },
      { fromNodeId: "b", toNodeId: "a" },
    ],
  });
  assert.deepEqual(got.connections.map((c) => c.id), ["c1", "conn-b-a"]);
});

ok("存盘↔读盘往返一趟不丢东西（视口与背景与 metadata 整份）", () => {
  const state = emptyCanvasState("c1", "往返");
  const a = createCanvasNode("image", { x: 30, y: 40 }, { images: ["a.png", "b.png"], hero: "b.png", freeResize: true });
  const b = createCanvasNode("gen", { x: 400, y: 0 }, { kind: "video", duration: 7, fps: 12, count: 3 });
  a.title = "我的图"; a.width = 500; a.height = 280;
  state.nodes = [a, b];
  state.connections = [{ id: "c", fromNodeId: a.id, toNodeId: b.id }];
  state.viewport = { x: -50, y: 120, k: 1.4 };
  state.backgroundMode = "blank";
  const back = readCanvas(serializeCanvas(state));
  assert.equal(back.id, "c1");
  assert.equal(back.title, "往返");
  assert.deepEqual(back.viewport, { x: -50, y: 120, k: 1.4 });
  assert.equal(back.backgroundMode, "blank");
  assert.deepEqual(back.nodes.map((x) => x.id), [a.id, b.id]);
  assert.deepEqual([back.nodes[0].title, back.nodes[0].width, back.nodes[0].height], ["我的图", 500, 280]);
  assert.deepEqual(back.nodes[0].metadata, { images: ["a.png", "b.png"], hero: "b.png", freeResize: true });
  assert.deepEqual(back.nodes[1].metadata, { kind: "video", duration: 7, fps: 12, count: 3 });
  assert.deepEqual(back.connections, [{ id: "c", fromNodeId: a.id, toNodeId: b.id }]);
  assert.equal(runKind(back.nodes[1]), "video", "往返之后运行链分档不变");
});

ok("越限在落盘前就说清楚（后端 [:MAX] 截掉超出部分，前端不留半份在盘上）", () => {
  const many = Array.from({ length: MAX_NODES }, (_, i) => createCanvasNode("text", { x: i, y: 0 }));
  assert.equal(limitIssue(many, []), "");
  assert.ok(limitIssue([...many, createCanvasNode("text", { x: 0, y: 0 })], []).includes(String(MAX_NODES)));
  const conns = Array.from({ length: MAX_CONNECTIONS }, (_, i) => ({ id: `c${i}`, fromNodeId: "a", toNodeId: "b" }));
  assert.equal(limitIssue([], conns), "");
  assert.ok(limitIssue([], [...conns, { id: "x", fromNodeId: "a", toNodeId: "b" }]).includes(String(MAX_CONNECTIONS)));
});


/* ---------- 7. 撤销 / 重做 ---------- */

ok("撤销栈只记节点与连线：视口与背景不进栈，快照深拷不跟着后续改动变", () => {
  const state = emptyCanvasState("c1", "栈");
  const a = createCanvasNode("text", { x: 0, y: 0 }, { content: "第一版" });
  state.nodes = [a];
  const snap = snapshotCanvas(state);
  state.viewport.k = 3;
  state.backgroundMode = "blank";
  a.metadata.content = "改过了";
  a.position.x = 999;
  assert.equal(snap.nodes[0].metadata.content, "第一版", "栈里的快照不能跟着变");
  assert.equal(snap.nodes[0].position.x, 0);
  assert.deepEqual(Object.keys(snap).sort(), ["connections", "nodes"], "视口与背景不进栈");
});

ok("push/undo/redo：新改动清重做栈，撤销过之后再改就断链", () => {
  const h = createHistory();
  assert.equal(h.canUndo(), false);
  assert.equal(h.undo({ nodes: [], connections: [] }), null);
  const s0 = { nodes: [{ id: "a", type: "text", title: "", position: { x: 0, y: 0 }, width: 1, height: 1, metadata: {} }], connections: [] };
  const s1 = { nodes: [], connections: [] };
  h.push(s0);
  assert.deepEqual(h.undo(s1), s0);
  assert.equal(h.canRedo(), true);
  assert.deepEqual(h.redo(s0), s1);
  assert.equal(h.canRedo(), false);
  h.push(s0);
  h.undo(s1);
  h.push(s1);
  assert.equal(h.depth().redo, 0, "落笔之前记一份，同时清掉重做栈");
  h.clear();
  assert.deepEqual(h.depth(), { undo: 0, redo: 0 });
});

ok("栈深度封顶 HISTORY_MAX：连续改 200 次只留最近 60 次", () => {
  const h = createHistory();
  const snap = (tag) => ({ nodes: [{ id: tag, type: "text", title: "", position: { x: 0, y: 0 }, width: 1, height: 1, metadata: {} }], connections: [] });
  for (let i = 0; i < 200; i += 1) h.push(snap(`n${i}`));
  assert.equal(h.depth().undo, HISTORY_MAX);
  let last = null;
  for (let i = 0; i < HISTORY_MAX; i += 1) last = h.undo(snap("tail"));
  assert.equal(last.nodes[0].id, `n${200 - HISTORY_MAX}`, "栈底留的是第 141 次那份，更早的 140 次被挤掉");
  assert.equal(h.canUndo(), false, "60 次到底");
});

/* ---------- 8. 加节点菜单与背景三挡 ---------- */

ok("加节点菜单：车厢与增强 / 反推不铺按钮（故事板已落地）", () => {
  const menuTypes = new Set(ADD_MENU.map((row) => row.type));
  assert.ok(!menuTypes.has("recipe"), "车厢要等 M12 配方页");
  for (const type of ["enhance", "reverse", "video"]) {
    assert.ok(!menuTypes.has(type), `${type} 不该出现在菜单里`);
    assert.equal(NODE_TYPES[type].menu, false);
  }
  assert.ok(menuTypes.has("storyboard"), "故事板该在菜单里");
  assert.equal(NODE_TYPES.storyboard.menu, true);
  assert.deepEqual(ADD_MENU.map((row) => row.key),
    ["text", "storyboard", "image", "gen", "edit", "video_gen", "video_in", "audio_in"]);
  assert.deepEqual(ADD_GROUPS.map((g) => g.key), ["text", "image", "video"]);
  for (const row of ADD_MENU) {
    assert.ok(ADD_GROUPS.some((g) => g.key === row.group), `${row.key} 落进不存在的板块`);
    assert.ok(row.label && row.icon, `${row.key} 缺文案或图标`);
  }
  // 「加视频生成节点」落的是图像生成节点的视频档（源端同一口径）
  const vg = ADD_MENU.find((row) => row.key === "video_gen");
  assert.equal(vg.type, "gen");
  assert.equal(vg.defaults.kind, "video");
  assert.equal(runKind(createCanvasNode(vg.type, { x: 0, y: 0 }, vg.defaults)), "video");
});

ok("背景三挡与后端 BACKGROUND_MODES 同序，默认点阵", () => {
  assert.deepEqual(BACKGROUND_MODES, ["dots", "lines", "blank"]);
  assert.equal(DEFAULT_BACKGROUND, "dots");
});

ok("画布空白处双击 = 就地弹「加节点」菜单：菜单钉在指针那一点，不退回工具条", () => {
  // 交互层：舞台接住 dblclick；命中节点是正文焦点，命中空白把指针处那份坐标交回页面
  assert.ok(interactionsSrc.includes('stage.addEventListener("dblclick", dblclick)'), "舞台没接 dblclick");
  assert.ok(interactionsSrc.includes("const nodeEl = (e.target as HTMLElement).closest?.(\".ns-canvas-node\")"),
    "双击没分「命中节点 / 命中空白」");
  assert.ok(interactionsSrc.includes(
    "host.openAddMenu({ world: worldPoint(e.clientX, e.clientY), screen: { x: e.clientX, y: e.clientY } })"),
    "空白处双击没把指针位置交回页面");
  // 页面层：ctx 那条不再把锚点抢回工具条那颗钮；菜单钉在 at.screen 那一点（按视口收边）
  assert.ok(pageSrc.includes("openAddMenu: (at) => openAddMenu(at)"), "ctx.openAddMenu 又把锚点抢回工具条");
  assert.ok(pageSrc.includes("at.screen?.x ?? btnRect.left"), "菜单没钉在指针那一点");
  assert.ok(pageSrc.includes("addMenuSpot = at.world"), "落点没交出来：选完行要在指针那一点铺节点");
  // 工具条那颗钮照旧钉在自己下方：它不给屏幕点，落点照钮自己的矩形算
  assert.ok(pageSrc.includes("openAddMenu({ world: centerWorld(), anchor: addBtn })"),
    "工具条那条要把锚点带进来：给了屏幕点就是钉在指针上，菜单会甩到别处");
  // 菜单形态照参考端：三大类标题行 + 图标 + 名字（钮就是条上那枚钮，只是多写一行名字）；
  // 开合走 -open 类，条上那枚钮跟着抬主色
  assert.ok(pageSrc.includes("class: \"ns-canvas-add-menu\""), "没有 .ns-canvas-add-menu 那一层");
  assert.ok(pageSrc.includes("ns-canvas-add-group"), "菜单里没有三大类的标题行");
  assert.ok(pageSrc.includes("ns-canvas-add-item") && pageSrc.includes("ns-canvas-add-label"),
    "菜单行不是「图标 + 名字」那一形");
  assert.ok(pageSrc.includes("addBtn.classList.add(\"ns-canvas-tool-on\")"), "菜单开着时条上那枚钮没抬起来");
  const menuRule = stylesSrc.slice(stylesSrc.indexOf(".ns-canvas-add-menu {"), stylesSrc.indexOf(".ns-canvas-add-item {"));
  assert.ok(/position:\s*fixed/.test(menuRule), "菜单不是 fixed：视口坐标就不是落点坐标，还会被条的横向滚动裁掉");
  assert.ok(/\.ns-canvas-add-menu-open\s*\{\s*display:\s*flex/.test(stylesSrc), "菜单没有展开那一条");
  assert.ok(/\.ns-canvas-add-group:not\(:first-child\)/.test(stylesSrc),
    "档与档之间没有那条线：菜单二十来行要逐行读完才找得到");
  // 收菜单三条：选完行、点外面、Esc（挂在 document 捕获相 —— 菜单在 fixed 层，不在条里）
  assert.ok(pageSrc.includes("document.addEventListener(\"pointerdown\", addOutside, true)"), "没有「点外面收菜单」");
  assert.ok(pageSrc.includes("document.addEventListener(\"keydown\", addEscape, true)"), "没有「Esc 收菜单」");
  // ui 层：通用菜单照旧收「屏幕上一个点」这种锚点（背景三挡那一发用的就是它）
  assert.ok(uiSrc.includes("export type MenuAnchor = El | { x: number; y: number }"), "menu 不收点锚点");
  assert.ok(uiSrc.includes("export function menu(anchor: MenuAnchor, items: MenuItem[]): void"), "menu 签名没换");
  assert.ok(uiSrc.includes("const r = anchorRect(anchor);"), "落点没走统一的锚点矩形");
  const uiMenuRule = stylesSrc.slice(stylesSrc.indexOf(".ns-menu {"), stylesSrc.indexOf(".ns-menu-item {"));
  assert.ok(/position:\s*fixed/.test(uiMenuRule), "通用菜单不是 fixed：视口坐标就不是落点坐标");
});


/* ---------- 9. 页面接线契约（注册表 / 渲染映射 / 引擎 / 样式） ---------- */

/** 注释里写「enhance 要等 M11」是说明，不是代码；比对代码前先把注释剥掉。 */
function stripComments(src) {
  return src.replace(/\/\*[\s\S]*?\*\//g, "").replace(/^\s*\/\/.*$/gm, "");
}

ok("注册表把画布置为已落地，主入口据此映射 renderCanvas（核心链最后一格，其后是系统组）", () => {
  assert.ok(/id:\s*"canvas"[\s\S]{0,200}ready:\s*true/.test(registrySrc), "registry.ts 里 canvas 没置 ready");
  assert.ok(/canvas:\s*renderCanvas/.test(mainSrc), "main.ts 没把 canvas 映射到 renderCanvas");
  assert.ok(mainSrc.includes('from "./views/canvas/page"'), "main.ts 没引画布页");
  assert.deepEqual(tabAppIds(),
    ["home", "image", "edit", "video", "canvas", "monitor", "preset-guide", "agent"]);
  assert.equal(appById("canvas").ready, true);
  assert.equal(appById("canvas").section, "create", "画布是创作板块的一张直连卡");
  assert.equal(appById("skills").ready, true, "技能页 M11 已落地");
  assert.equal(appById("director"), null, "导演台由扩展承载，内置注册表不占位");
  assert.equal(pageId("canvas"), "canvas", "深链 #/canvas 落画布页");
});

ok("引擎给齐画布七条接口（列表 / 读 / 存 / 改名 / 删 / 上传 / 能力表）", () => {
  for (const api of ["canvasList", "canvasGet", "canvasSave", "canvasRename", "canvasDelete", "canvasUpload", "caps"]) {
    assert.ok(engineSrc.includes(api), `engine.ts 缺 ${api}`);
  }
  assert.ok(engineSrc.includes("/studio/canvas/list") && engineSrc.includes("/studio/canvas/upload"));
  assert.ok(engineSrc.includes("CanvasProject") && engineSrc.includes("CanvasSummary"));
  // 后端 _fail 那份是平的 {success,code,error:文案}：只认嵌套的 {error:{code}} 会把
  // canvas_not_found 报成 http_404，原码与那句人话全丢（迁移计划的「原码上屏」）
  assert.ok(/typeof raw\.code === "string"/.test(engineSrc) && /typeof err === "string"/.test(engineSrc),
    "engine.ts 不认 /studio/* 那份平的错误形状");
  // 拖进画布的文件走裸字节：canvas.py 收的是整份请求体，发 multipart 落盘的是那一层信封
  const uploadBody = engineSrc.slice(engineSrc.indexOf("canvasUpload"), engineSrc.indexOf("canvasUpload") + 1200);
  assert.ok(/body:\s*file\b/.test(uploadBody) && !/form\.append/.test(uploadBody),
    "canvasUpload 发的是 multipart，后端会把信封当文件存下去");
});

ok("页面只经引擎接口走盘，离线锁认 service_unreachable（404 不锁）", () => {
  for (const api of ["studio.canvasList", "studio.canvasGet", "studio.canvasSave",
    "studio.canvasRename", "studio.canvasDelete", "studio.canvasUpload"]) {
    assert.ok(pageSrc.includes(api), `page.ts 缺 ${api}`);
  }
  assert.ok(pageSrc.includes("service_unreachable"), "离线锁判据不在 page.ts");
  assert.ok(pageSrc.includes("engine.health") && pageSrc.includes("studio.caps"), "离线锁与家族表都从 engine 取");
  assert.ok(pageSrc.includes("serializeCanvas") && pageSrc.includes("readCanvas"), "落盘与读盘走同一对纯函数");
});

ok("交互层不碰引擎：拖拽 / 框选 / 连线 / 缩放只回调页面（离线锁与落盘由页面统一管）", () => {
  const code = stripComments(interactionsSrc);
  assert.ok(!/\bengine\./.test(code) && !/\bstudio\./.test(code), "interactions.ts 直接调了引擎");
  assert.ok(interactionsSrc.includes("export interface InteractionHost")
    && interactionsSrc.includes("export function attachCanvasInteractions"));
});

ok("运行链只铺四条：gen.ts 的故事板腿走 llmStream（散文档档），不碰生图生片口", () => {
  const code = stripComments(genSrc);
  assert.ok(code.includes("RUN_LABELS"), "gen.ts 的文案不读 RUN_LABELS");
  assert.ok(!/\bsubmitLlm\b/.test(code) && !/submitStory\b/.test(code), "gen.ts 铺了别的 LLM 口");
  assert.ok(!/"enhance"|"reverse"|"recipe"/.test(code), "gen.ts 出现了没链的类型分支");
  assert.ok(code.includes('task: "storyboard_shots"'), "gen.ts 的故事板腿不在");
  assert.ok(code.includes('kind === "video"') && code.includes("runKind(node)"), "四条链的分派不在");
  // 出片走 ref_images / ref_videos / ref_audios，出图与编辑同一口走 refs（连过来的第一张是要被改的那一张）
  assert.ok(code.includes("payload.ref_images = images;") && code.includes("payload.refs = images;"),
    "素材桶的分派不在（出片与出图共用参数胶囊，请求体的键集分开）");
});

ok("故事板 P1 行级运行：行状态表 / 单行 / 批量 / 只补失败 / 行菜单都有落点", () => {
  const code = stripComments(genSrc);
  // 行级状态表按 nodeId:index 记，结果写回 shots[i] 而非下游节点 —— 行就是落点
  for (const sym of ["rowRuns", "trackRow", "writeRow", "runShot", "runBatch", "genRowState"]) {
    assert.ok(code.includes(sym), `gen.ts 缺 ${sym}`);
  }
  assert.ok(code.includes("shots[index].frame") && code.includes("shots[index].video"),
    "行结果没写回 metadata.shots[i]");
  // 续接链：片腿领上一行的记录，没有记录显式拒不静默回落
  assert.ok(code.includes("continue_from") && code.includes("shots[index - 1]?.contRecord"),
    "续接源没领上一行的记录");
  // 帧网格：片腿的 frames 从行时长算（17n+5），不是钉死一个数
  assert.ok(code.includes("shotFrames(shot.duration_sec)"), "片腿没走帧网格");
  // 行参考图（用户指定，行契约 refs.images）：图腿吃 refs（坐标换磁盘路径）；
  // 片腿不重发 —— 锚点与全参考是两条管线（引擎显式拒同时请求）
  assert.ok(code.includes("shot.refs"), "runShot 没吃行参考图（refs.images）");
  assert.ok(code.includes("payload.refs = refs"), "图腿的参考图没进请求体");
  // 只补失败：runBatch 的第三档（无 frame → 图；有 frame 无 video → 片；有 video → 跳）
  assert.ok(code.includes('"image" | "video" | "fill"'), "runBatch 缺只补失败那一档");
  // NodeHooks 四枚回调：nodes.ts 声明、gen.ts 交回、page.ts 接
  const nodesCode = stripComments(nodesSrc);
  for (const sym of ["onShotRun", "onShotBatch", "onShotAction", "genRowState"]) {
    assert.ok(nodesCode.includes(sym), `nodes.ts 的 NodeHooks 缺 ${sym}`);
  }
  const pageCode = stripComments(pageSrc);
  for (const sym of ["onShotAction", "saveRecipeFromNode", "loadRecipeIntoNode", "recipesFromStoryboard", "recipesSpec"]) {
    assert.ok(pageCode.includes(sym), `page.ts 缺 ${sym}`);
  }
  // 行菜单动作词：nodes.ts 发得出、page.ts 接得住，同一张词表
  for (const action of ["insert-above", "insert-below", "move-up", "move-down",
    "duration", "mode", "cont", "gen-node", "delete", "save-recipe", "load-recipe"]) {
    assert.ok(nodesSrc.includes(`"${action}"`), `nodes.ts 没发行菜单的 ${action}`);
    assert.ok(pageCode.includes(`"${action}"`), `page.ts 没接行菜单的 ${action}`);
  }
  // P3 尾帧链锚点：cont 行真链优先（contRecord → continue_from），记录缺失落上一行
  // tailFrame（first_frame）；出片成功 writeRow 顺手抽尾帧停行上（fire-and-forget）
  assert.ok(code.includes("shots[index - 1]?.tailFrame"), "cont 行没领上一行的尾帧锚点");
  assert.ok(code.includes("extractTailFrame") && code.includes("mediaTailFrame"),
    "尾帧抽帧链没接（writeRow → studio.mediaTailFrame）");
  assert.ok(engineSrc.includes("mediaTailFrame") && engineSrc.includes("/studio/media/tail-frame"),
    "engine.ts 缺尾帧路由包装");
});

ok("画布用到的样式类在 styles.css 里都要有（页面不靠内联样式）", () => {
  const used = new Set();
  for (const src of [pageSrc, nodesSrc, connectionsSrc, interactionsSrc]) {
    for (const m of src.matchAll(/ns-canvas-[a-z0-9-]+/g)) used.add(m[0]);
  }
  assert.ok(used.size >= 40, `只扫到 ${used.size} 个类名，页面拆得不对`);
  const missing = [...used].filter((cls) => !stylesSrc.includes(cls)).sort();
  assert.deepEqual(missing, [], `styles.css 缺这些画布类：${missing.join(", ")}`);
});

/** 样式表结构：括号配平 + 样式规则不套样式规则（@media / @keyframes 里的规则是正常深度）。 */
function cssStructureIssues(src) {
  const AT = /^@(media|supports|layer|container|keyframes|-webkit-keyframes|font-face|page|scope|starting-style|property)/;
  const stack = [];
  const bad = [];
  let line = 1, buf = "", inComment = false;
  for (let i = 0; i < src.length; i += 1) {
    const c = src[i];
    if (c === "\n") line += 1;
    if (inComment) { if (c === "*" && src[i + 1] === "/") { inComment = false; i += 1; } continue; }
    if (c === "/" && src[i + 1] === "*") { inComment = true; i += 1; continue; }
    if (c === "{") {
      const head = buf.trim().replace(/\s+/g, " ");
      const parent = stack[stack.length - 1];
      if (parent && parent.kind === "rule") bad.push(`L${line}「${parent.head}」里套了「${head}」`);
      stack.push({ kind: AT.test(head) ? "at" : "rule", head, line });
      buf = ""; continue;
    }
    if (c === "}") {
      if (!stack.length) bad.push(`L${line} 多出来的 }`);
      else stack.pop();
      buf = ""; continue;
    }
    buf += c;
  }
  for (const open of stack) bad.push(`L${open.line}「${open.head}」开了没关`);
  return bad;
}

ok("styles.css 括号配平、样式规则不套样式规则（少一个 } 就把整页画布样式吃进上一条规则里）", () => {
  // 画布那一段就中过这一枪：.ns-canvas-lock-retry 少了收尾的 }，从 .ns-canvas-stage 起
  // 整段变成 .ns-canvas-lock .ns-canvas-stage 这种永不命中的选择器 —— 背景三挡与世界层一起没了，
  // 而「类名都在」那条判据照过（类名在文本里，规则不生效）
  const bad = cssStructureIssues(stylesSrc);
  assert.deepEqual(bad, [], `styles.css 结构烂了：\n  ${bad.join("\n  ")}`);
  // 画布那几条关键规则要在顶层，且背景三挡逐名钉住（与后端 BACKGROUND_MODES 同三名，参考端同一族类名）
  const stageAt = stylesSrc.indexOf(".ns-canvas-stage {");
  assert.ok(stageAt > 0, "没有 .ns-canvas-stage 这条");
  const canvasBlock = stylesSrc.slice(stageAt, stylesSrc.indexOf(".ns-canvas-node {", stageAt));
  for (const rule of [".ns-canvas-grid", ".ns-canvas-grid-lines", ".ns-canvas-grid-lines-fine", ".ns-canvas-grid-blank"]) {
    assert.ok(new RegExp(`\\${rule}\\s*\\{`).test(canvasBlock), `背景那一挡「${rule}」没有落点`);
  }
  assert.ok(!/data-bg/.test(canvasBlock), "背景三挡还挂在 data-bg 上：参考端落的是 .ns-canvas-grid-* 那一族类名");
  assert.ok(/\.ns-canvas-world \{[^}]*position:\s*absolute/.test(canvasBlock), "世界层不是绝对定位");
});

ok("画布页吃满整页：页壳不给高度，舞台那条 flex:1 塌成 0 高（画布整块看不见）", () => {
  // 2026-11-27 的「看不见」真因：.ns-canvas-page 写 height:100%，而 #app 没有确定高度 ——
  // 百分比落空（素材库那条判据早就记过这一枪），舞台 flex:1 跟着内容塌成 0 高。
  // 舞台 0 高连带第二条症状：双击空白加节点「没反应」—— 点的是页面空白，压根没点到舞台上。
  assert.match(stylesSrc, /\.ns-canvas-page\s*\{[^}]*height:\s*calc\(100vh - var\(--ns-topbar-h\)\)/,
    "画布页壳不吃满整页：#app 没有确定高度，height:100% 的百分比落空");
  assert.match(stylesSrc, /#app:has\(\.ns-canvas-page\)\s*\{[^}]*max-width:\s*none/,
    "画布页没撤 #app 那 1180px 夹档：画布不跟着窗口宽度走，节点摆到边上被夹住");
});

ok("世界层是定位的 0×0：平移缩放全靠那一条 transform（transform 不吃 position:static）", () => {
  const world = stylesSrc.match(/\.ns-canvas-world\s*\{([^}]*)\}/)?.[1] ?? "";
  assert.match(world, /position:\s*absolute/,
    "世界层不是绝对定位：transform 落在 static 元素上整条不生效，平移与缩放一起没了（节点也退回按舞台定位）");
  assert.match(world, /transform-origin:\s*0 0/, "缩放原点不是 0 0：锚点缩放会往指针那一侧滑走");
  assert.match(world, /width:\s*0[^}]*height:\s*0/, "世界层不是 0×0：节点与连线按世界坐标绝对定位，撑不出尺寸");
});

ok("背景层铺满舞台且不吃命中：格距与取模位置由 gridGeometry 落 inline", () => {
  const grid = stylesSrc.match(/\.ns-canvas-grid\s*\{([^}]*)\}/)?.[1] ?? "";
  assert.match(grid, /inset:\s*0/, "背景层不铺满舞台 —— 它是舞台的子层，inset:0 就是整块舞台");
  assert.match(grid, /pointer-events:\s*none/,
    "背景层吃命中：它铺满整块舞台，双击加节点与平移全落不到舞台上");
});

ok("连线层活着：svg 1×1 + overflow:visible、细线有描边色、宽描边吃命中", () => {
  // 2026-11-27「不能连线」：那一段样式被 .ns-canvas-lock-retry 少一个 } 整条吃进 .ns-canvas-lock 后，
  // 这几条全都没生效 —— svg 退回默认 300×150 且 overflow:hidden（线画到框外就没有）、
  // path 退回默认 stroke:none（连上了也看不见）、宽描边没有 pointer-events:stroke（线点不中，删不掉）。
  const links = stylesSrc.match(/\.ns-canvas-links\s*\{([^}]*)\}/)?.[1] ?? "";
  assert.match(links, /position:\s*absolute/, "连线层不是绝对定位：它要铺在世界层里");
  assert.match(links, /width:\s*1px[^}]*height:\s*1px/, "连线层不是 1×1 的框：那张框本身就是世界坐标原点");
  assert.match(links, /overflow:\s*visible/, "连线层裁在框里：线画到 1px 外就没了，画布上一条线都看不见");
  assert.match(links, /pointer-events:\s*none/, "连线层整层要吃命中：它压着节点，节点就点不动");
  const line = stylesSrc.match(/\.ns-canvas-line\s*\{([^}]*)\}/)?.[1] ?? "";
  assert.match(line, /stroke:\s*color-mix\(in srgb, var\(--ns-fg-strong\)/,
    "可见那条线没有描边色：SVG 默认 stroke 是 none，连上了也看不见");
  assert.match(line, /vector-effect:\s*non-scaling-stroke/, "线宽不随缩放收：缩到 25% 就细成一条毛");
  const hit = stylesSrc.match(/\.ns-canvas-line-hit\s*\{([^}]*)\}/)?.[1] ?? "";
  assert.match(hit, /pointer-events:\s*stroke/, "宽描边不吃命中：连上的线点不中，选不了也删不掉");
  assert.match(hit, /stroke:\s*transparent/, "命中那一条要透明：不然一条线看着是两条");
  const active = stylesSrc.match(/\.ns-canvas-active-line\s*\{([^}]*)\}/)?.[1] ?? "";
  assert.match(active, /stroke-dasharray/, "拉线中那一条没有虚线：拉出去看不出正在拉线");
  const handle = stylesSrc.match(/\.ns-canvas-handle\s*\{([^}]*)\}/)?.[1] ?? "";
  assert.match(handle, /cursor:\s*crosshair/, "接线点没有抓手光标：看不出这一按是拉线");
});

ok("连线与选中态走白，橙与红只留给异常（「连线过于抢眼」「选中节点一个白框即可」）", () => {
  // 2026-11-27 用户实测：连线原先 stroke: var(--ns-accent) + 2px、选中 3px 橙，选中节点橙框 + 橙色光晕 ——
  // 满屏比节点本身还显眼。收成「一根小白线 + 一个白框」，橙与红这一页只留给异常。
  const blocks = {
    常态连线: stylesSrc.match(/\.ns-canvas-line\s*\{([^}]*)\}/)?.[1] ?? "",
    选中连线: stylesSrc.match(/\.ns-canvas-line-on\s*\{([^}]*)\}/)?.[1] ?? "",
    拉线中连线: stylesSrc.match(/\.ns-canvas-active-line\s*\{([^}]*)\}/)?.[1] ?? "",
    选中节点: stylesSrc.match(/\.ns-canvas-node-on\s*\{([^}]*)\}/)?.[1] ?? "",
  };
  for (const [name, block] of Object.entries(blocks)) {
    assert.ok(block.length > 0, `样式里找不到 .${name} 那一条`);
    assert.ok(!/--ns-orange|--ns-fill-orange|--ns-err/.test(block),
      `${name} 又吃橙/红：这一页橙与红只留给异常，连线与选中态走白`);
    assert.match(block, /--ns-fg-strong/, `${name} 没有走白（--ns-fg-strong）`);
  }
  assert.match(blocks["常态连线"], /stroke-width:\s*1;/, "常态连线不是 1px：要的是「一根小白线」，不是 2px 粗线");
  assert.match(blocks["选中连线"], /stroke-width:\s*1\.5;/, "选中连线不是 1.5px：选中只比常态重一点点，不铺 3px");
  assert.match(blocks["选中节点"], /border-color:\s*var\(--ns-fg-strong\)/, "选中节点不是白框");
  // 异常那一族照旧是红：一眼认得出
  assert.match(stylesSrc, /\.ns-canvas-gen-fail \{ color: var\(--ns-err\); \}/,
    "生成失败那一句不再是红：异常要一眼认得出");
  assert.match(stylesSrc, /\.ns-canvas-save\[data-tone="bad"\] \{ color: var\(--ns-err\); \}/,
    "保存失败的「没保存」不再是红");
});

ok("选中不铺四角角标（白框够了）：尺寸柄只在悬停那一角露出来", () => {
  // 2026-11-27 用户实测「选中时四个角显得多余」：原先 .ns-canvas-node-on > .ns-canvas-resize { opacity:1 }
  // 一选中就把四枚 L 形角标全铺出来，跟白框打架，像给节点加了裁切标记。
  const resize = stylesSrc.match(/\.ns-canvas-resize\s*\{([^}]*)\}/)?.[1] ?? "";
  assert.match(resize, /opacity:\s*0/, "尺寸柄底形不是 opacity:0：一选中四角就铺出角标");
  assert.ok(!/\.ns-canvas-node-on\s*>\s*\.ns-canvas-resize\s*\{\s*opacity:\s*1/.test(stylesSrc),
    "选中就把四枚角标全铺出来：白框已经说清楚「选中」了，四角那对 L 形像裁切标记，多余");
  assert.match(stylesSrc, /\.ns-canvas-resize:hover\s*\{\s*opacity:\s*1/,
    "悬停那一角要露出角标：不露就找不到改尺寸的落点");
  assert.match(stylesSrc, /\.ns-canvas-node-resizing\s*>\s*\.ns-canvas-resize\s*\{\s*opacity:\s*1/,
    "拉尺寸进行中角标要留住：鼠标拖出那 16px 命中区角标就闪了");
  // 收成悬停才露，不能把「改尺寸」这一发收没：命中区与四角光标照旧
  assert.match(resize, /width:\s*16px[^}]*height:\s*16px/,
    "尺寸柄命中区不是 16px：角标收掉了，命中区就是唯一的落点");
  for (const corner of ["top-left", "top-right", "bottom-left", "bottom-right"]) {
    assert.match(stylesSrc, new RegExp(`\\.ns-canvas-resize-${corner}\\s*\\{[^}]*cursor:\\s*[a-z]+-resize`),
      `缺 .ns-canvas-resize-${corner} 的拉伸光标：摸得到也看不出能拉`);
  }
});

ok("缩放只留「适应内容」一发：缩放走滚轮，工具条不铺 1:1 / 缩小 / 放大 / 比例", () => {
  // 2026-11-27 用户实测「缩放仅保留一自适应就行，其他去掉，基本上滚轮操作」。
  // 缩放本来就有滚轮那一条路（锚点缩放，指针那一格不漂），工具条那一排是重复入口。
  assert.ok(!/缩到 100%/.test(pageSrc), "工具条还铺着「缩到 100%」那一发：缩放本身走滚轮，这一枚多余");
  assert.ok(!/iconBtn\("minimize"/.test(pageSrc), "工具条还铺着 minimize 那一枚缩放钮");
  assert.match(pageSrc, /mkTool\(t\("适应内容"\), "target", \(\) => fitView\(\)\)/,
    "「适应内容」被收了：滚轮缩过头之后没有一键回到看得见的位置");
  assert.match(pageSrc, /class: "ns-canvas-zoom"/,
    "百分比读数没了：滚轮缩放没有别的反馈，得知道现在缩到多少");
  // 滚轮那一发照旧在（锚点缩放）
  assert.match(interactionsSrc, /addEventListener\("wheel", wheel/, "滚轮缩放那一发没了：缩放只剩这一条路");
  assert.match(interactionsSrc, /zoomViewportAt\(state\(\)\.viewport/, "滚轮没有走锚点缩放：指针那一格会漂");
});

ok("视口（平移 / 缩放）算改动标脏：不标脏的话视口-only 的改动不落盘，重开回上一份存点的视口", () => {
  // 用户实测 2026-12-23「画布貌似没有保存拖动位置和缩放状态」—— 落盘链一直齐
  // （serializeCanvas 带 viewport、host 形状门收、readCanvas 读回、离页 flush），
  // 缺的只是 setViewport 不标脏：平移与缩放从不触发保存。节点拖动走收笔 markDirty，从不缺。
  const body = /function setViewport\(v: Viewport\): void \{([\s\S]*?)\n  \}/.exec(pageSrc);
  assert.ok(body, "page.ts 里找不到 setViewport");
  assert.match(body[1], /markDirty\(\)/, "setViewport 不标脏：视口-only 的改动不落盘");
});

ok("画布的新建 / 改名 / 删除收进画布切换面板：条上只有名字，改名与删除在每一行右端", () => {
  // 2026-11-27 用户实测「跟之前一样，将画布删除和编辑放入下拉菜单」；形态照参考端 ——
  // .ns-canvas-project-btn / -panel / -row / -row-name / -row-act / -new：
  // 原生 select 与通用菜单的弹层里铺不出「行名 + 行右端两枚钮」这一形，切换这一层只能自己画。
  assert.ok(!/iconBtn\("pencil"/.test(pageSrc), "工具条还铺着改名那一枚");
  assert.ok(!/iconBtn\("trash"/.test(pageSrc), "工具条还铺着删除那一枚");
  assert.ok(!/select\(\[\]/.test(pageSrc), "画布选择还是原生 select：原生 select 里铺不出「改名 / 删除 / 新建」那一族");
  assert.ok(!/ns-canvas-pick/.test(pageSrc), "画布切换还是通用菜单那一形：弹层里铺不出行右端那两枚钮");
  const at = pageSrc.indexOf("function renderProjectPanel");
  assert.ok(at > 0, "没有「画布切换面板」那一发（renderProjectPanel）");
  const block = pageSrc.slice(at, at + 1700);
  assert.match(block, /canvasList\.map/, "面板里没有画布清单：切画布那一发没了");
  assert.match(block, /p\.id === canvasValue \? " ns-canvas-project-row-on"/, "当前那张没有打上 -row-on");
  assert.match(block, /class: "ns-canvas-project-row-name"[\s\S]{0,220}openCanvas\(p\.id\)/, "面板里点一张画布要真的打开它");
  assert.match(block, /rowAct\(t\("重命名画布"\), "pencil"/, "行右端没有改名那一枚");
  assert.match(block, /rowAct\(t\("删除画布"\), "trash"/, "行右端没有删除那一枚");
  assert.match(block, /ns-canvas-project-new/, "面板末行没有新建画布那一行");
  assert.match(block, /writeGate\(/, "面板里写侧那一族没有闸门：离线锁住时改名 / 删除会直接打到后端");
  assert.match(pageSrc, /projectBtn\.addEventListener\("click"/, "画布名字那颗钮没有挂点击：点不开面板");
  assert.match(pageSrc, /aria-expanded/, "面板没有 aria-expanded：看不出那枚钮正在展开");
  // 面板样式：fixed 才不被工具条的横向滚动裁掉；行右端那两枚默认收着，指针 / 键盘落到那一行才亮
  const panel = stylesSrc.match(/\.ns-canvas-project-panel\s*\{([^}]*)\}/)?.[1] ?? "";
  assert.match(panel, /position:\s*fixed/, "面板不是 fixed：条的横向滚动会把它裁掉");
  assert.match(stylesSrc, /\.ns-canvas-project-panel-open\s*\{\s*display:\s*flex/, "面板没有展开那一条");
  const act = stylesSrc.match(/\.ns-canvas-project-row-act\s*\{([^}]*)\}/)?.[1] ?? "";
  assert.match(act, /opacity:\s*0/, "行右端那两枚没收着：每一行常年挂着两枚钮，比名字还抢眼");
  assert.match(stylesSrc, /\.ns-canvas-project-row:hover \.ns-canvas-project-row-act[\s\S]{0,160}focus-within/,
    "指针或键盘落到那一行都不亮：改名与删除没有入口");
  assert.match(stylesSrc, /@media \(hover: none\) \{ \.ns-canvas-project-row-act \{[^}]*opacity:\s*1/,
    "触屏档没有常显：手机与触屏窗口里永远按不到那两枚");
});

ok("画布页形态与参考端同名同形：条上三组 + 图标钮 + 反缩放浮层（类名不改名）", () => {
  // 迁移硬规则：参考端叫什么就搬什么 —— 工具条三组（.ns-canvas-bar-group / -bar-sep）、
  // 条上每一枚 .ns-canvas-tool、菜单开着那枚 .ns-canvas-tool-on。目标端自造的
  // .ns-canvas-bar-label / .ns-canvas-pick* / .ns-canvas-empty* 这一版收掉。
  for (const name of ["ns-canvas-bar-group", "ns-canvas-bar-sep", "ns-canvas-bar-gap", "ns-canvas-tool"]) {
    assert.ok(pageSrc.includes(name), `条上少了参考端的 ${name}`);
  }
  assert.ok(!/ns-canvas-bar-label/.test(pageSrc), "条上还挂着自造的 .ns-canvas-bar-label：参考端条上没有名字标签");
  assert.ok(!/ns-canvas-pick/.test(stylesSrc), "样式里还留着自造的 .ns-canvas-pick*");
  assert.match(stylesSrc, /\.ns-canvas-bar\s*\{[^}]*flex-wrap:\s*nowrap/, "工具条会换行：参考端是整条不换行、条内横向滚");
  assert.match(stylesSrc, /\.ns-canvas-bar\s*\{[^}]*overflow-x:\s*auto/, "工具条不横向滚：窄窗口下那几枚被夹掉");
  assert.match(stylesSrc, /\.ns-canvas-bar-group\s*\{[^}]*flex:\s*none/, "组会被压扁：窄窗口下组里的钮要跟着挤");
  // 浮出栏与徽标按 1/zoom 反缩放：缩到很小时也按得中（--ns-canvas-inv 由 applyViewport 落）
  assert.match(pageSrc, /setProperty\("--ns-canvas-inv", String\(1 \/ v\.k\)\)/,
    "世界层没有落 --ns-canvas-inv：浮出栏与徽标跟着画面一起缩");
  const nodeBar = stylesSrc.match(/\.ns-canvas-node-bar\s*\{([^}]*)\}/)?.[1] ?? "";
  assert.match(nodeBar, /transform:\s*scale\(var\(--ns-canvas-inv, 1\)\)/, "附加操作栏不反缩放：缩到一半以下就按不中");
  assert.match(nodeBar, /bottom:\s*calc\(100% \+ 6px\)/,
    "附加操作栏不在节点上沿外头：盖在卡面上就是挡住胶囊与正文");
  const tag = stylesSrc.match(/\.ns-canvas-node-tag\s*\{([^}]*)\}/)?.[1] ?? "";
  assert.match(tag, /transform:\s*scale\(var\(--ns-canvas-inv, 1\)\)/, "类型徽标不反缩放：缩小时读不出字");
  // 空画布提示是参考端那一句（.ns-canvas-hint），不吃命中：双击要落到舞台上才开得出加节点菜单
  assert.match(pageSrc, /class: "ns-canvas-hint"/, "空画布提示不是参考端那一层（.ns-canvas-hint）");
  assert.ok(!/ns-canvas-empty/.test(pageSrc), "还挂着自造的 .ns-canvas-empty* 那一族");
  const hint = stylesSrc.match(/\.ns-canvas-hint\s*\{([^}]*)\}/)?.[1] ?? "";
  assert.match(hint, /pointer-events:\s*none/, "空画布提示吃命中：双击加节点落不到舞台上");
});

ok("画布改名 / 删除的弹窗要挂进文档：ui.modal() 不自挂，open() 之前得 appendChild(win.root)", () => {
  // 2026-11-27 用户实测「重命名和删除都无效」：ui.modal() 只把遮罩建出来（open 只是摘掉 ns-hidden），
  // 挂进文档是调用方的事 —— assets.ts 那两处都是 document.body.appendChild(win.root) 再 win.open()。
  // 画布这两发原先只 win.open()，弹窗从来没进过文档，点菜单里那两行就是没反应。
  const at = pageSrc.indexOf("function renameCanvas");
  const delAt = pageSrc.indexOf("function deleteCanvas", at);
  assert.ok(at > 0 && delAt > at, "renameCanvas / deleteCanvas 找不着");
  const rename = pageSrc.slice(at, delAt);
  assert.match(rename, /document\.body\.appendChild\(win\.root\)[\s\S]*?win\.open\(\)/,
    "改名窗没挂进文档就 open()：弹窗不在文档里，点「重命名这张画布」就是没反应");
  const del = pageSrc.slice(delAt);
  assert.match(del, /document\.body\.appendChild\(win\.root\)[\s\S]*?win\.open\(\)/,
    "删除确认窗没挂进文档就 open()：点「删除这张画布」就是没反应");
  // 挂完要收掉：close() 只摘 ns-hidden，遮罩留在文档里；两发各自建窗，不能建一次复用
  assert.match(rename, /const win = modal\(/, "改名窗不是每次新建：遮罩留在文档里，复用会把上一回的窗拖出来");
  assert.match(del, /const win = modal\(/, "删除窗不是每次新建：同上");
});

ok("接线点：隐藏态双闸 + 悬停/选中/拉线中露出 + 命中垫 + 入/源分色（「不能连线」的落点那一头）", () => {
  // 2026-12-13 用户定夺：回「悬停才出现」（2026-11-27 那发常驻低对比是为了治「找不到按哪儿」，
  // 现按用户口径收回）。隐藏态用 `opacity: 0 + pointer-events: none` 双闸 —— 只压 opacity 的话
  // ::after 那圈 23px 命中垫仍在偷节点边框上的点击（落卡面拖节点、落空白平移，都不该被接线点截走）。
  const handle = stylesSrc.match(/\.ns-canvas-handle\s*\{([^}]*)\}/)?.[1] ?? "";
  assert.ok(/opacity:\s*0/.test(handle) && /pointer-events:\s*none/.test(handle),
    "隐藏态双闸缺一道：只压 opacity 的话命中垫仍在偷节点边框上的点击");
  assert.match(handle, /z-index:\s*\d+/, "接线点不压层：11px 的点落在内容面与操作栏底下，按下去是别人的");
  assert.match(stylesSrc, /\.ns-canvas-handle::after\s*\{[^}]*inset:\s*-\d+px/,
    "接线点没有命中垫：11px 的圆点浮在边框外 6px，鼠标差一点就按不中");
  assert.match(stylesSrc, /\.ns-canvas-node:hover \.ns-canvas-handle,[\s\S]{0,120}?opacity:\s*1; pointer-events: auto/,
    "悬停/选中/拉线中接线点不露出不接点击：看得见 11px、按得中 23px 才谈得上连线");
  // 四枚点要分色：左/上收线（青）、右/下出线（橙），一个颜色就看不出该从哪一头拖
  assert.match(nodesSrc, /ns-canvas-handle-\$\{side\} ns-canvas-handle-\$\{type\}/,
    "接线点不带入/源那一类：四枚一个颜色，看不出该从哪一头拖");
  assert.match(stylesSrc, /\.ns-canvas-handle-source\s*\{[^}]*var\(--ns-orange\)/, "源那一头没有橙色描边");
  assert.match(stylesSrc, /\.ns-canvas-handle-target\s*\{[^}]*var\(--ns-accent\)/, "入那一头没有青蓝描边");
});

ok("ctx.state 是活口（getter）不是建页快照：state 这个对象会被整份换掉", () => {
  // 2026-11-27「不能连线」的真因（探针实测：linking 起来了、落点亮了、虚线 d 是空的、线条数 0）：
  // ctx 装配把 state 按值抄进 ctx，而 openCanvas 那一发是 state = readCanvas(...) —— 换的是整个对象。
  // ctx.state 就永远停在建页那一刻的空表上：连线层在空表上找端点（一条线画不出）、
  // 拉线虚线找不到起手节点（d 落空）、生成链取不到上游、gen 往 ctx.state 里 push 的结果节点也丢。
  const assignAt = pageSrc.indexOf("Object.assign(ctx,");
  assert.ok(assignAt > 0, "找不到 ctx 装配那一段");
  const assignBlock = pageSrc.slice(assignAt, pageSrc.indexOf("ensureActivePath(ctx)", assignAt));
  assert.ok(!/^\s*state,\s*$/m.test(assignBlock),
    "ctx 装配把 state 按值抄进去了：三条整份换 state 的路径一跑，ctx.state 就是旧快照（连线与虚线全画不出）");
  assert.match(pageSrc, /Object\.defineProperty\(ctx,\s*"state",\s*\{\s*get:\s*\(\)\s*=>\s*state/,
    "ctx.state 没有活口 getter：connections.ts / gen.ts 读的一直是建页那一刻那份空表");
  const reassigns = [...pageSrc.matchAll(/^\s*state = (?:readCanvas|emptyCanvasState)/gm)];
  assert.ok(reassigns.length >= 3,
    `整份换 state 的路径只剩 ${reassigns.length} 条 —— 改法变了要同步看 ctx.state 那条活口`);
});

ok("renderConnections 重画连线是整层换掉：旧连线那一套不能留在 svg 里跟着叠", () => {
  // 2026-11-27「连太多了 / 拖动时会复制」的现场：连线刷成一把扫帚，拖一次节点拖出一条扫帚尾巴。
  // 旧写法是 keep = 「svg 里所有 data-keep !== active 的孩子」—— 那正是上一轮画的全部连线：
  // 留下它们再追加新的一套，等于每重画一次多一整套 path。
  // 而拖动每帧都走 setNodePositions → renderConnectionsLayer，拖一次节点就是几十帧 = 几十套线叠在一起。
  const fnAt = connectionsSrc.indexOf("export function renderConnections");
  const fn = connectionsSrc.slice(fnAt, connectionsSrc.indexOf("export function renderActiveConnection", fnAt));
  assert.ok(fnAt > 0 && fn.length > 0, "找不到 renderConnections");
  assert.ok(!/getAttribute\("data-keep"\)\s*!==\s*"active"/.test(fn),
    '重画时留下「所有非 active 的孩子」= 每重画一次多一整套 path：拖动每帧重画一次，拖一次节点叠出几十套线');
  assert.match(fn, /replaceChildren\(\s*ensureActivePath\(ctx\)\s*,\s*\.\.\.paths\s*\)/,
    "重画连线要把常驻虚线单独留在第一格、其余整层换掉（replaceChildren(ensureActivePath(ctx), ...paths)）");
  // 拖动那一发是热路径：每帧重画一次连线，path 数只能等于连线数 ×2（命中一条 + 看得见一条）
  assert.match(pageSrc, /function setNodePositions[\s\S]{0,400}renderConnectionsLayer\(\);/,
    "拖动每帧不重画连线的话，线会留在旧位置上不跟手");
});

ok("选中一条连线之后 Delete 删得掉：删除那一发要认 selectedConnection，不能只认节点选中集", () => {
  // 2026-11-27 用户实测「连线不能选中后删除」：点线走的是 setSelection([], connId) —— 选中集是空的，
  // 而 deleteSelection 只把 selection 交给 removeIds，removeIds 第一行 if (!ids.length) return 就收了。
  // 线描成橙色（.ns-canvas-line-on）却按掉什么都没发生，也没有一句话。
  const hostAt = pageSrc.indexOf("const gestureHost: InteractionHost");
  assert.ok(hostAt > 0, "找不到 gestureHost");
  const hostBlock = pageSrc.slice(hostAt, pageSrc.indexOf("/* ---------- 上下文装配", hostAt));
  const del = hostBlock.match(/deleteSelection:\s*\(\)\s*=>\s*\{([\s\S]*?)\n\s{4}\},/);
  assert.ok(del, "找不到 deleteSelection 的实现");
  assert.match(del[1], /selectedConnection/,
    "deleteSelection 只删节点选中集：选中一条连线时 selection 是空的，removeIds([]) 第一行就 return");
  assert.match(pageSrc,
    /function removeConnection\(id: string\): void \{[\s\S]{0,200}?history\.push\(snapshotCanvas\(state\)\)[\s\S]{0,200}?state\.connections = state\.connections\.filter/,
    "页面没有「删单条连线」那一发（删之前要压撤销栈，删完要 commit 才能落盘）");
  assert.match(pageSrc, /selectedConnection = "";\s*\n\s*commit\(\);/,
    "删完连线要把 selectedConnection 收掉再收尾，不然橙色那条删了还占着选中位");
  // 键盘那一发要真的交下来（Delete 与 Backspace 同一发）
  assert.match(interactionsSrc, /e\.key === "Delete" \|\| e\.key === "Backspace"[^\n]*host\.deleteSelection\(\)/,
    "Delete / Backspace 没有交给 host.deleteSelection");
});
ok("节点卡左侧不挂类型条（border-left 落在圆角框上会拐出去，用户明确「左侧没有必要加个蓝条」）", () => {
  // 2026-11-27 用户实测「生成节点样式左侧有点奇怪」，并明确「左侧没有必要加个蓝条」：
  // .ns-canvas-node--gen 那一条 border-left: 3px 落在 border-radius: 10px 的卡框上会跟着圆角往外拐，
  // 上下两端探出卡框，看着像一根贴在旁边的圆头条。类型本来就写在卡里，卡面不需要额外标记。
  for (const type of ["gen", "recipe", "fallback", "storyboard"]) {
    assert.ok(
      !new RegExp(`\\.ns-canvas-node--${type}\\s*\\{[^}]*border-left`).test(stylesSrc),
      `.ns-canvas-node--${type} 还在用 border-left：3px 的左边框落在 border-radius:10px 的卡框上会跟着圆角拐出去，` +
        "上下两端探出卡框，还把左边吃掉 2px 让整张卡面内容偏右",
    );
    assert.ok(!new RegExp(`\\.ns-canvas-node--${type}[^{]*::before[^{]*\\{[^}]*(background|border-left)`).test(stylesSrc),
      `.ns-canvas-node--${type} 又用 ::before 在卡面左边挂了一条类型标（换成内侧竖标也一样：卡面左侧不该有类型条）`);
  }
  // 图位与视频位只按背景分档，卡面边框一律 1px
  assert.match(stylesSrc, /\.ns-canvas-node--image \{ background: var\(--ns-code\); \}/,
    "图位背景那一档丢了");
  assert.match(stylesSrc, /\.ns-canvas-node--video \{ background: #000; \}/,
    "视频位背景那一档丢了");
  assert.match(stylesSrc, /\.ns-canvas-node \{[^}]*border: 1px solid var\(--ns-border\);[^}]*border-radius: 10px;/,
    "节点卡底形（1px 边框 + 10px 圆角）被改了：类型条就是挂在这条边框的左边才拐出去的");
  assert.match(stylesSrc, /\.ns-canvas-gen-fallback \.ns-canvas-node-textarea \{ padding: 6px 10px; \}/,
    "回落面正文框横向 padding 是 0：正文贴着卡框左沿");
});


/* ---------- 10. 素材坐标归一（预览要坐标、引擎要磁盘路径，节点里只存一份） ---------- */

const ROOTS = [
  { id: "input", dir: "D:\\Work\\projects\\Neo-Studio\\data\\input" },
  { id: "output", dir: "D:\\Work\\projects\\Neo-Studio\\data\\output" },
  { id: "gallery", dir: "D:\\Work\\projects\\Neo-Studio\\data\\gallery" },
  { id: "cloud", dir: "D:\\Work\\projects\\Neo-Studio\\data\\cloud" },
  { id: "d-5fe5049b52", dir: "E:\\shots" },
];

ok("坐标原样通过：四棵固定根与自定义根都认（形状闸与后端 parse_id 同口径）", () => {
  assert.equal(resolveAssetId("input/a.png", ROOTS), "input/a.png");
  assert.equal(resolveAssetId("output/2026/10/a.png", ROOTS), "output/2026/10/a.png");
  assert.equal(resolveAssetId("d-5fe5049b52/sub/a.png", ROOTS), "d-5fe5049b52/sub/a.png");
  assert.equal(resolveAssetId("gallery/a.png", []), "gallery/a.png", "根表读不到也不影响坐标");
  assert.equal(resolveAssetId("input\\a.png", ROOTS), "input/a.png", "反斜杠写的坐标也认");
});

ok("旧画布与素材库的绝对路径按根前缀换回坐标：旧画布不坏、换机器不烂", () => {
  assert.equal(resolveAssetId("D:\\Work\\projects\\Neo-Studio\\data\\input\\韩系人像_1.jpg", ROOTS),
    "input/韩系人像_1.jpg");
  assert.equal(resolveAssetId("D:/Work/projects/Neo-Studio/data/output/2026/10/a.png", ROOTS),
    "output/2026/10/a.png");
  assert.equal(resolveAssetId("d:\\work\\PROJECTS\\neo-studio\\data\\input\\a.png", ROOTS),
    "input/a.png", "Windows 大小写不算差异");
  assert.equal(resolveAssetId("E:\\shots\\sub\\a.mp4", ROOTS), "d-5fe5049b52/sub/a.mp4", "自定义根同样认");
  assert.equal(resolveAssetId("C:\\Users\\me\\Desktop\\a.png", ROOTS), "", "根外的路径不拼必破的直链");
  assert.equal(resolveAssetId("", ROOTS), "");
});

ok("嵌套根认最深的那一棵：data/output/2026 挂成根时归它不归 output", () => {
  const nested = [...ROOTS, { id: "d-aaaaaaaaaa", dir: "D:\\Work\\projects\\Neo-Studio\\data\\output\\2026" }];
  assert.equal(resolveAssetId("D:\\Work\\projects\\Neo-Studio\\data\\output\\2026\\10\\a.png", nested),
    "d-aaaaaaaaaa/10/a.png");
  assert.equal(resolveAssetId("D:\\Work\\projects\\Neo-Studio\\data\\output\\2025\\a.png", nested),
    "output/2025/a.png");
});

ok("裸文件名按输入根算（拖放落点落的就是输入根），认不出的给空串", () => {
  assert.equal(resolveAssetId("a.png", ROOTS), "input/a.png");
  assert.equal(resolveAssetId("a.png", []), "input/a.png", "根表读不到也认裸名");
  assert.equal(resolveAssetId("/srv/other/a.png", ROOTS), "");
});

ok("引擎只吃磁盘路径（engine_gaps.md:17）：坐标换回根目录里的真文件，绝对路径往返不改形状", () => {
  assert.equal(resolveDiskPath("input/a.png", ROOTS),
    "D:\\Work\\projects\\Neo-Studio\\data\\input\\a.png");
  assert.equal(resolveDiskPath("output/2026/10/a.png", ROOTS),
    "D:\\Work\\projects\\Neo-Studio\\data\\output\\2026\\10\\a.png");
  assert.equal(resolveDiskPath("D:\\Work\\projects\\Neo-Studio\\data\\input\\a.png", ROOTS),
    "D:\\Work\\projects\\Neo-Studio\\data\\input\\a.png");
  assert.equal(resolveDiskPath("a.png", ROOTS), "D:\\Work\\projects\\Neo-Studio\\data\\input\\a.png");
  assert.equal(resolveDiskPath("C:\\Users\\me\\a.png", ROOTS), "", "认不出根就不交参考");
  assert.equal(resolveDiskPath("input/a.png", []), "", "根表读不到时不猜路径");
});

ok("卡面只写文件名：整条路径摊在节点上就是破图那一行溢出", () => {
  assert.equal(assetBaseName("D:\\Work\\projects\\Neo-Studio\\data\\input\\韩系人像_1.jpg"), "韩系人像_1.jpg");
  assert.equal(assetBaseName("output/2026/10/a.png"), "a.png");
  assert.equal(assetBaseName("a.png"), "a.png");
  assert.equal(assetBaseName(""), "");
});

ok("预览过归一、运行链换磁盘路径、读不到落占位（nodes.ts / gen.ts / page.ts 三处接线）", () => {
  const nodesCode = stripComments(nodesSrc);
  assert.ok(nodesSrc.includes("mediaUrl(hero, hooks.resolveAsset)")
    && nodesSrc.includes("mediaUrl(path, hooks.resolveAsset)"), "卡面预览没过坐标归一");
  assert.ok(nodesSrc.includes("assetBaseName(hero)") && nodesSrc.includes("assetBaseName(path)"),
    "alt 与音频那一行还在摊整条路径");
  assert.ok(/addEventListener\("error"/.test(nodesCode), "图与片读不到不换占位，浏览器就甩一张破图");
  assert.ok(stripComments(genSrc).includes("ctx.resolveDisk"), "交引擎的参考没换成磁盘路径");
  assert.ok(pageSrc.includes("studio.mediaRoots") && pageSrc.includes("resolveAssetId")
    && pageSrc.includes("resolveDiskPath"), "页面没读素材根表，归一就是空谈");
});

ok("取用素材落进画布的是坐标：把本机目录写进画布文件，换机器就全成破图", () => {
  assert.ok(/item\.id \|\| item\.path/.test(pageSrc), "pickMaterial 还在落绝对路径");
  assert.ok(/id\?:\s*string/.test(composerSrc), "SlotItem 没有坐标那一位");
  assert.ok(/id:\s*r\.id/.test(assetsSrc), "素材库取用的行没带坐标");
});

ok("破图的 alt 出不了图框：节点不能 overflow:hidden（栏与接线点在框外），裁在图这一层", () => {
  const at = stylesSrc.indexOf(".ns-canvas-node-img {");
  const rule = stylesSrc.slice(at, stylesSrc.indexOf(".ns-canvas-node-video-el {"));
  assert.ok(at > 0 && /overflow:\s*hidden/.test(rule), ".ns-canvas-node-img 没裁 alt");
});

/* ---------- 12. 拖进来的输入（本地文件与素材卡片，源 docs/canvas.md「拖进来的输入」） ---------- */

const dropBody = () => {
  const at = pageSrc.indexOf("function dropMedia");
  const end = pageSrc.indexOf("function placeHandoff", at);
  assert.ok(at > 0 && end > at, "dropMedia 不在 page.ts 里");
  return stripComments(pageSrc.slice(at, end));
};

ok("拖进来的文件按扩展名分四类：正文读进节点，认不出的不收（不把 .zip 落成一张永远读不出来的图）", () => {
  const code = stripComments(pageSrc);
  assert.ok(/DROP_TEXT_EXT\s*=\s*\/\\\.\(txt\|md\|markdown\|csv\)/.test(code), "正文扩展名表不在");
  assert.ok(code.includes("mediaKindOf(name, true)"), "dropKindOf 没走 strict 判定");
  assert.ok(!/function kindOf\b/.test(code), "旧的 kindOf 还在把未知扩展名一律当图片");
  assert.ok(code.includes('DROP_NODE: Record<DropKind, string>'), "落点类型表不在");
  assert.ok(code.includes('image: "image", video: "video_in", audio: "audio_in", text: "text"'),
    "四类落点写歪了：图 → 图片节点、片 → 视频输入、声 → 音频输入、正文 → 提示词节点");
});

ok("拖放落点说清三件事：不收的文件、正文截断、类型对不上另建一张", () => {
  const body = dropBody();
  assert.ok(body.includes('画布不吃这个文件：{0}'), "不收的扩展名没说一句");
  assert.ok(body.includes("DROP_TEXT_MAX_CHARS"), "正文没有截断上限");
  assert.ok(body.includes('正文太长，已截断到 {0} 字'), "截断没有说一句");
  assert.ok(body.includes('这一张节点吃的是{0} · 已另建一张{1}'), "类型对不上没有说一句");
  assert.ok(body.includes("readDroppedText(file)"), "正文没在本地读（发上传就是把 .txt 当图存进 input/）");
});

ok("拖放不吃离线锁：文件操作不吃内核，上传走应用自己那条路由", () => {
  const body = dropBody();
  assert.ok(!/ctx\.locked/.test(body), "拖放被离线锁拦住了 —— ComfyUI 在不在跑都要落得下");
  assert.ok(pageSrc.includes("studio.canvasUpload(file)"), "上传没走引擎那条裸字节路由");
});

ok("换上去的那一张收回默认框，换一张与铺一批各算一次撤销", () => {
  const swap = stripComments(pageSrc.slice(
    pageSrc.indexOf("function applyDropPick"), pageSrc.indexOf("function placeDropItems")));
  assert.ok(/node\.width = spec\.w/.test(swap) && /node\.height = spec\.h/.test(swap),
    "换上去的框没收回默认那一档 —— 横图会顶着一张竖图的框");
  assert.ok(/metadata\.images = \[path\]/.test(swap) && /metadata\.hero = ""/.test(swap),
    "换图没重置主图：hero 还指着上一张，卡面与出片都吃旧的那一张");
  const pushes = (dropBody().match(/history\.push\(snapshotCanvas\(state\)\)/g) || []).length;
  assert.equal(pushes, 2, "换一张与铺一批要各压一次栈（撤销一次退掉整批）");
});

ok("一次拖进来的一批图按落点铺成不重叠网格：格心对落点，逐张避开已有节点", () => {
  const spec = faceFor("image");
  const at = { x: 500, y: 400 };
  const start = { x: at.x - spec.w / 2, y: at.y - spec.h / 2 };
  const pool = [{ id: "old", position: { x: start.x, y: start.y }, width: spec.w, height: spec.h }];
  const created = [];
  for (let i = 0; i < 12; i += 1) {
    const pos = placeGrid(pool, { width: spec.w, height: spec.h }, start);
    const box = { id: `n${i}`, position: pos, width: spec.w, height: spec.h };
    pool.push(box);
    created.push(box);
  }
  for (let i = 0; i < created.length; i += 1) {
    for (let j = i + 1; j < created.length; j += 1) {
      assert.ok(!overlaps(created[i], created[j]), `第 ${i} 与第 ${j} 张压到一起`);
    }
    assert.ok(!overlaps(created[i], pool[0]), `第 ${i} 张压在已有节点上`);
  }
});

ok("手势层收本地文件那几条不回归：dragover 认 types、原生坐标 (0,0) 有兜底、整发截住", () => {
  const code = stripComments(interactionsSrc);
  assert.ok(code.includes('includes("Files")'), "dragover 阶段不收 types —— 原生文件拖放进不了画布");
  assert.ok(code.includes("dropEffect"), "dragover 没声明 copy，光标落不进这一发");
  assert.ok(/lastDragPoint/.test(code), "原生文件拖放交出 (0,0) 时没有兜底落点");
  assert.ok(code.includes("stopPropagation"), "壳里那份全局文件导入会把整发接走（浏览器还会导航到 file:///）");
  assert.ok(code.includes("paintDropHalo"), "更换落点没有描边 —— 看不出这一放是换它");
  assert.ok(code.includes("NEO_GALLERY_MIME"), "素材卡片那条 mime 不在这条链上");
});

ok("拖放那两份状态挂在闭包起手：let 不提升，挂在 return 之后就是永不执行的那一句", () => {
  const code = interactionsSrc;
  const ret = code.indexOf("return () => {");
  assert.ok(ret > 0, "手势层没有卸载函数");
  for (const decl of ["let dropHalo", "let lastDragPoint"]) {
    const at = code.indexOf(decl);
    assert.ok(at > 0 && at < ret,
      `${decl} 挂在 return 之后 —— 闭包跑到 return 就交了，那两句永不执行，dragover / drop 里一碰就是「Cannot access ... before initialization」，整发拖放全废`);
  }
});

ok("离线锁住时本地文件照旧接得住：dragover / drop 那两道闸只卡素材卡片", () => {
  const code = stripComments(interactionsSrc);
  const over = code.slice(code.indexOf("const dragover"), code.indexOf("const dragleave"));
  assert.ok(over.includes("const local = hasLocalFiles(e)"), "dragover 没先认「本地文件」这一类");
  assert.ok(/if \(!local && \(host\.locked\(\)/.test(over),
    "锁住时 dragover 把本地文件那一条也挡了 —— 不 preventDefault，浏览器就不发 drop，从资源管理器拖进来就是「没支持」");
  assert.ok(code.includes('stage.addEventListener("dragenter", dragenter)'),
    "dragenter 没接住 —— WebKit 那一派要 dragenter 与 dragover 两发都拦才给 drop");
  assert.ok(code.includes('stage.removeEventListener("dragenter", dragenter)'),
    "dragenter 没随页面卸载摘掉");
  const dropFn = code.slice(code.indexOf("function onDrop"), code.indexOf("host.dropMedia(", code.indexOf("function onDrop")));
  assert.ok(/if \(!files\.length && host\.locked\(\)\) return;/.test(dropFn),
    "drop 那一发把本地文件也按离线锁闷掉了 —— 服务真不可达时上传自己会说一句，不在这里闷掉整发");
  assert.ok(dropFn.includes("if (!host.isPageActive()) return;"), "drop 的页面激活闸丢了");
});

ok("素材卡片与本地文件同一条落法：卡片坐标不重复上传，落节点是换它", () => {
  const body = dropBody();
  assert.ok(body.includes("payload.picked"), "素材卡片的落点被丢了");
  assert.ok(body.includes("DROP_ACCEPT[target.type]"), "更换落点不吃类型");
  assert.ok(body.includes("placeDropItems(items, payload.at)"), "多出来的没按添加铺开");
});

ok("桌面壳把文件拖放交回 HTML5：Tauri 默认接走那一发时 dataTransfer.files 是空的", () => {
  const rs = srcOf("../../../desktop/src-tauri/src/lib.rs");
  assert.ok(/\.disable_drag_drop_handler\(\)/.test(rs),
    "窗口没关 Tauri 的 drag-drop 处理 —— Windows 上它换掉了 WebView2 的拖放回调，从资源管理器拖文件进画布不会有任何反应");
});

ok("拖放那三句话有英文（覆盖率闸测之外再钉一遍）", () => {
  const en = srcOf("../../src/lib/i18n-en.ts");
  for (const key of ["画布不吃这个文件：{0}", "正文太长，已截断到 {0} 字",
    "这一张节点吃的是{0} · 已另建一张{1}", "正文"]) {
    assert.ok(en.includes(`"${key}"`), `英文字典缺「${key}」`);
  }
});

/* ---------- 13. 结果板 → 画布（「摆到画布」：源 openCanvasPlace + canvas/page.js placeItems） ---------- */

ok("交接槽：取走即清、过期不取、空 path 收掉、一次封顶", () => {
  clearCanvasHandoff();
  assert.deepEqual(takeCanvasHandoff(), [], "空槽给空表");
  assert.deepEqual(setCanvasHandoff([{ path: "" }, { path: "   " }]), [],
    "空 path 不收 —— 点了个没出图的那一发不该切页");
  assert.deepEqual(peekCanvasHandoff(), [], "空表不存槽");
  const kept = setCanvasHandoff([{ path: "output/a.png", hero: true }, { path: "output/b.png" }]);
  assert.equal(kept.length, 2);
  assert.equal(peekCanvasHandoff().length, 2, "存进去的那一份读得回来");
  assert.equal(takeCanvasHandoff().length, 2);
  assert.deepEqual(takeCanvasHandoff(), [], "取走即清 —— 切两趟画布不能铺两遍");
  const many = Array.from({ length: HANDOFF_MAX + 137 }, (_, i) => ({ path: `output/${i}.png` }));
  assert.equal(setCanvasHandoff(many).length, HANDOFF_MAX,
    "一次交接要封顶 —— 画布文件与撤销栈的自杀式保存");
  clearCanvasHandoff();
  setCanvasHandoff([{ path: "output/a.png" }]);
  assert.deepEqual(takeCanvasHandoff(Date.now() + HANDOFF_TTL_MS + 1000), [],
    "过期不取 —— 昨天的点今天不冒出来");
  clearCanvasHandoff();
});

ok("排布顺序：主图排最前，其余按交过来的顺序（sort 稳定，不重排）", () => {
  const items = [{ path: "a" }, { path: "b", hero: true }, { path: "c" },
    { path: "d", hero: true }, { path: "e" }];
  assert.deepEqual(orderHandoff(items).map((it) => it.path), ["b", "d", "a", "c", "e"]);
  assert.deepEqual(orderHandoff([]), []);
  assert.deepEqual(orderHandoff([{ path: "a" }]).map((it) => it.path), ["a"]);
});

ok("落点：起点在视口中心往左一整格，逐张 placeGrid 不重叠，起点被占时往后铺", () => {
  const spec = { width: 340, height: 360 };
  const center = { x: 800, y: 600 };
  const specFor = (kind) => (kind === "video" ? { width: 340, height: 360 } : spec);
  const plan = handoffPositions(
    [{ path: "a", hero: true }, { path: "b" }, { path: "c", kind: "video" }], [], center, specFor);
  assert.equal(plan.length, 3);
  assert.equal(plan[0].item.path, "a", "主图排最前");
  assert.deepEqual(plan[0].at, { x: center.x - spec.width, y: center.y - spec.height / 2 },
    "起点 = 视口中心往左一整格（指针那一格留给正在看的那一张）");
  const boxes = plan.map((p, i) => ({ id: `n${i}`, position: p.at, width: spec.width, height: spec.height }));
  for (let i = 0; i < boxes.length; i += 1) {
    for (let j = i + 1; j < boxes.length; j += 1) {
      assert.ok(!overlaps(boxes[i], boxes[j]), `第 ${i} 与第 ${j} 张压到一起`);
    }
  }
  const occupied = [{ id: "old", position: plan[0].at, width: spec.width, height: spec.height }];
  const moved = handoffPositions([{ path: "x" }], occupied, center, specFor)[0].at;
  assert.ok(moved.x !== plan[0].at.x || moved.y !== plan[0].at.y, "起点被占时叠在已有节点上了");
  // 一次几十张：整批互不重叠
  const many = Array.from({ length: 24 }, (_, i) => ({ path: `output/${i}.png` }));
  const wide = handoffPositions(many, [], center, specFor)
    .map((p, i) => ({ id: `w${i}`, position: p.at, width: spec.width, height: spec.height }));
  for (let i = 0; i < wide.length; i += 1) {
    for (let j = i + 1; j < wide.length; j += 1) assert.ok(!overlaps(wide[i], wide[j]), `${i}/${j} 压到一起`);
  }
});

ok("出图 / 出片页那枚「摆到画布」：交的是媒体坐标，切页交给画布页落点", () => {
  for (const [name, src] of [["image.ts", imageSrc], ["video.ts", videoSrc]]) {
    assert.ok(src.includes("setCanvasHandoff("), `${name} 没走交接槽`);
    assert.ok(src.includes('location.hash = "/canvas"'), `${name} 没切到画布页`);
    assert.ok(src.includes("path: artifactMediaId(name)"),
      `${name} 交的不是媒体坐标（归一在 engine.ts:artifactMediaId —— 引擎交回的产物名是绝对路径，
      整条塞进 \`output/\${name}\` 后端一句 path_forbidden，画布里存的就是换台机器打不开的坐标）`);
    assert.ok(!/setCanvasHandoff\([\s\S]{0,120}artifactUrl/.test(src),
      `${name} 把 http 直链交进节点了 —— 换台机器就是满画布破图`);
    // 批量「摆到画布」是结果的动作：钉在结果条上（出了片才出现），不在输入框的 chip 行里
    assert.ok(src.includes("page.resultsBar.append(placeBtn)"),
      `${name} 的批量「摆到画布」没钉到结果条上`);
    assert.ok(!src.includes("page.chips.append(placeBtn)"),
      `${name} 的批量「摆到画布」还钉在输入框那一行 —— 还没出片就没什么可摆`);
  }
  assert.ok(composerSrc.includes("resultsBar"), "composer 没有结果条这一位");
  // 结果条住在滚动层外（.ns-gen 顶上一行）：卡按时间序落舞台尾部即可，
  // 旧哨兵 insertBefore(node, resultsBar) 那副形态会把 sticky 钉进网格自己那一行（钉不住顶沿）
  assert.ok(/stage\.appendChild\(node\)/.test(composerSrc),
    "结果卡没按时间序落舞台尾部（顺序散了）");
  assert.ok(!/stage\.insertBefore\(node, resultsBar\)/.test(composerSrc),
    "结果条又回舞台里当尾部哨兵了：进网格的 sticky 钉不住，滚起来浮在内容中间");
  assert.ok(/resultsBar\.hidden = false/.test(composerSrc), "出片之后结果条没收起来");
  assert.ok(stylesSrc.includes(".ns-gen-results-bar"), "styles.css 缺 .ns-gen-results-bar");
  assert.ok(stylesSrc.includes(".ns-gen-results-bar[hidden]"), "结果条的 hidden 要真收起来（author 的 display 压过 UA）");
  // 摆到画布吃「结果区最上沿那一发」（滚动档的新在前）：档空了钮就要灭（M16 续：结果区留最近几发）
  assert.ok(imageSrc.includes("placeBtn.disabled = !(batches[0]?.names.length)"),
    "没出图时那颗钮还亮着（出图页没按滚动档灭钮）");
  assert.ok(videoSrc.includes("placeBtn.disabled = !(batches[0]?.names.length)"),
    "没出片时那颗钮还亮着（出片页没按滚动档灭钮）");
  assert.ok(videoSrc.includes("handoffKindOf(name)"), "成片没按扩展名分图 / 片");
  assert.ok(composerSrc.includes("onPlace"), "结果卡上没有「摆到画布」那一枚");
  assert.ok(stylesSrc.includes(".ns-gen-place"), "styles.css 缺 .ns-gen-place");
});

ok("画布页起手取走交接：整批一次压栈，铺完选中 + 适应内容 + 说一句", () => {
  const at = pageSrc.indexOf("function placeHandoff");
  const end = pageSrc.indexOf("/* ---------- 离线锁", at);
  const body = stripComments(pageSrc.slice(at, end));
  assert.ok(at > 0 && end > at, "画布页没有「摆到画布」的落点函数");
  const bootAt = pageSrc.indexOf("async function boot");
  assert.ok(bootAt > 0 && pageSrc.indexOf("takeCanvasHandoff()", bootAt) > bootAt, "起手没取走交接");
  assert.ok(body.includes("handoffPositions"), "没走网格落点");
  assert.ok(body.includes("history.push(snapshotCanvas(state))"), "整批没压栈");
  assert.ok(body.includes("selectNodes("), "铺完没选中");
  assert.ok(body.includes("fitView()"), "摆完画面没拉回来 —— 一次摆几十张就铺在看不见的地方");
  assert.ok(body.includes("已摆到画布"), "没说一句");
  assert.ok(body.includes("ctx.locked"), "离线锁住时这条写侧没挡");
  assert.ok(body.includes("MAX_NODES"), "越限没闸");
  assert.ok(body.includes('kind === "video" ? "video_in" : "image"'), "成片没落视频输入节点");
  assert.ok(body.includes("hero: item.path"), "主图没落进 metadata.hero");
});

ok("摆到画布那几句话有英文", () => {
  const en = srcOf("../../src/lib/i18n-en.ts");
  for (const key of ["摆到画布", "已摆到画布", "没有可摆放的图", "把这一张摆进画布",
    "节点数量到上限 {0}，只铺得下 {1} 张"]) {
    assert.ok(en.includes(`"${key}"`), `英文字典缺「${key}」`);
  }
});

/* ---------------- 生成节点的参数胶囊（与绘画页 / 出片页共用同一件） ---------------- */

ok("卡面状态行的那一句话由 RUN_LABELS 出：排队 / 进度 / 张数 / 失败 / 取消", () => {
  const img = RUN_LABELS.image;
  assert.equal(genStatusText(img, "", { done: 0, total: 0 }), "");
  assert.equal(genStatusText(img, "queued", { done: 0, total: 0 }), "排队中");
  assert.equal(genStatusText(img, "running", { done: 3, total: 25 }), "生成中 3/25");
  assert.equal(genStatusText(img, "running", { done: 0, total: 0 }), "生成中",
    "没有进度数也要有一句（状态行不能空着）");
  assert.equal(genStatusText(img, "succeeded", { done: 4, total: 0 }), "已出图 4 张");
  assert.equal(genStatusText(img, "failed", { done: 0, total: 0, error: "bad_prompt · 提示词是空的" }),
    "bad_prompt · 提示词是空的", "后端给的原因要原样留在行上");
  assert.equal(genStatusText(img, "failed", { done: 0, total: 0 }), "出图失败");
  assert.equal(genStatusText(img, "cancelled", { done: 0, total: 0 }), "已取消出图");
  assert.equal(genStatusText(RUN_LABELS.video, "succeeded", { done: 1, total: 0 }), "已出片");
});

ok("节点存着的这一发（metadata.params）读得回来：整份优先、散字段兜底", () => {
  const legacy = createCanvasNode("gen", { x: 0, y: 0 },
    { family: "sd35", width: 1280, height: 736, steps: 12, cfg: 3, seed: 7 });
  const a = nodeParams(legacy);
  assert.equal(a.family, "sd35");
  assert.deepEqual([a.width, a.height], [1280, 736], "旧画布文件里的散字段要认得（旧版页面写的就是这几位）");
  assert.deepEqual([a.steps, a.cfg, a.seed], [12, 3, 7]);
  assert.equal(a.attn, "flex", "出图档没存过就走契约默认");
  const saved = createCanvasNode("gen", { x: 0, y: 0 }, {
    family: "sd35",
    params: {
      family: "qwen21", width: 896, height: 1216, steps: 8, quant: "fp8", negative: "低质量",
      models: { dit: "d.safetensors" }, loras: [{ path: "l.safetensors", strength: 0.6 }],
    },
  });
  const b = nodeParams(saved);
  assert.equal(b.family, "sd35", "节点顶层的 family 优先 —— 卡面摘要与旧版页面读的是这一位");
  assert.equal(b.width, 896, "尺寸从整份 params 读");
  assert.equal(b.quant, "fp8");
  assert.equal(b.negative, "低质量");
  assert.deepEqual(b.models, { dit: "d.safetensors" }, "内核自定义那几格要跟着节点走");
  assert.deepEqual(b.loras, [{ path: "l.safetensors", strength: 0.6 }], "LoRA 整份要跟着节点走");
  const vid = createCanvasNode("gen", { x: 0, y: 0 }, { kind: "video", duration: 8, fps: 16 });
  const c = nodeParams(vid);
  assert.deepEqual([c.fps, c.duration], [16, 8]);
  assert.equal(c.attn, "flex", "出片档也认注意力档（VideoRequest 有 attn 键，没存过落契约默认）");
});

ok("生成节点吃共用参数胶囊：画布不各铺一份控件，改一格就写回节点", () => {
  assert.ok(genSrc.includes("genParamChips({"), "画布生成节点没用共用件（与绘画页 / 出片页同一件）");
  assert.ok(genSrc.includes("chipsEntry"), "共用件要按节点存一份（签名没变接同一块）");
  assert.ok(/class: "ns-canvas-gen-skill"/.test(genSrc) && /class: "ns-canvas-gen-params"/.test(genSrc),
    "控件两行没按参考端的类名落（ns-canvas-gen-skill / ns-canvas-gen-params）");
  assert.ok(genSrc.includes("kept.chips.dispose()"), "换签名要把旧的浮层与 document 监听收掉");
  assert.ok(genSrc.includes("live.metadata.params = "), "参数没写回节点 metadata（落盘与复制节点都读这一位）");
  assert.ok(genSrc.includes("live.metadata.family = "), "家族没镜像到 metadata.family");
  assert.ok(genSrc.includes("live.metadata.width = "), "尺寸没镜像到 metadata.width");
  assert.ok(genSrc.includes("ctx.markDirty()"), "写完参数没标脏 —— 关掉页面就丢");
  assert.ok(genSrc.includes("kept.chips.payload()"), "运行请求没吃共用件的 payload");
  assert.ok(!genSrc.includes("SIZE_CHOICES"), "画布还自己铺一份尺寸档");
  assert.ok(!genSrc.includes("framesFor("), "画布还自己算一份帧网格");
  assert.ok(genSrc.includes("async function warm"), "manifest 到手没把胶囊建起来（参数面板一开就空）");
  assert.ok(pageSrc.includes("gen.warm()"), "画布页起手没建胶囊");
  assert.ok(pageSrc.includes("gen.pruneNodes()"), "节点没了没收控件与浮层");
  assert.ok(nodesSrc.includes("export function paintGenStatus"), "状态行没有局部更新的出口");
  assert.ok(pageSrc.includes("updateGenStatus"), "页面没接状态行的局部更新");
  assert.ok(genSrc.includes("ctx.updateGenStatus(node.id)"),
    "进度每来一格只改那一行（整层重画会把胶囊的焦点与滚动位置扫掉）");
  assert.ok(stylesSrc.includes(".ns-canvas-gen-skill") && stylesSrc.includes(".ns-canvas-gen-params"),
    "控件两行没有样式落点");
  assert.ok(interactionsSrc.includes(".ns-canvas-gen-ctl .ns-chip"),
    "点在参数胶囊上要先起拖动（下拉与面板开不出来）");
  assert.ok(genSrc.includes('tf("家族 {0} · {1}×{2}",'), "主模型摘要要说清是哪一家（参考端 modelText 口径）");
  assert.ok(genSrc.includes("myPresetsChip("), "生成节点没铺「我的预设」chip（与出图 / 出片页同一件）");
  assert.ok(/promptField: null/.test(genSrc), "生成节点没有提示词框：预设提示词不预填");
  assert.ok(genSrc.includes("onApplied:"), "点行钉回要把整份参数写回节点存档（落盘与复制节点都读这一位）");
  assert.ok(/chip\.el\.hidden = true/.test(presetGuideSrc), "「我的预设」chip 没做「有预设才显示」（空库也占一颗空 chip）");
  assert.ok(stylesSrc.includes(".ns-chip-wrap[hidden]"),
    "chip 壳的 [hidden] 没收 display —— .ns-chip-wrap 自带 display（inline-flex / 画布里 block），author 规则压过 UA 的 [hidden]，不补这条空壳收不掉");
});

console.log(`\n 画布：${n} 项通过`);
