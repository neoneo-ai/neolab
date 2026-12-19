/**
 * 进度流断线兜底判据（B1，ref: FreeVideo web/progress_connection.js 的「WS + 快照合并去重」模式）：
 * 钉住 `lib/job-stream.ts` 里拆出来可 Node 直测的三件事 ——
 *   1) 退避表：1s / 2s / 4s ……封顶 30s，畸形次数按第一次算（重连节奏只有一处说了算）；
 *   2) 去重闸门：带 sequence 按单调 sequence 去重；neolab 壳的事件不带 sequence，
 *      退到 `(status, stage, step)` 元组 —— 重连前后重复投递的同一格进度不重放；
 *   3) 终态锁：收过终态之后非终态事件一律拒（重连对账快照与流上重放的进度都不能把
 *      「已完成」倒灌回「采样中」）；`final` / `timeout` 是收口判据，永不参与去重。
 * 另钉 `engine.ts` 的接线形状：onerror 不再直接关流放弃，重连与对账走上面这两个纯函数。
 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import {
  RECONNECT_BASE_MS, RECONNECT_MAX_ATTEMPTS, RECONNECT_MAX_MS,
  makeProgressGate, reconnectDelayMs, runOutcome,
} from "../../.tmp-m7/lib/job-stream.js";

let n = 0;
const ok = (label, fn) => { fn(); n += 1; console.log(`  ok  ${label}`); };
const srcOf = (rel) => readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8");
const engineSrc = srcOf("../../src/engine.ts");

/* ---------- 退避表：1s / 2s / 4s ……封顶 30s ---------- */
ok("退避按 2 的幂翻倍、封顶 30s", () => {
  assert.equal(RECONNECT_BASE_MS, 1000);
  assert.equal(RECONNECT_MAX_MS, 30_000);
  assert.equal(reconnectDelayMs(1), 1000);
  assert.equal(reconnectDelayMs(2), 2000);
  assert.equal(reconnectDelayMs(3), 4000);
  assert.equal(reconnectDelayMs(4), 8000);
  assert.equal(reconnectDelayMs(5), 16_000);
  assert.equal(reconnectDelayMs(6), 30_000, "2^5×1s=32s 越顶：夹回 30s");
  assert.equal(reconnectDelayMs(9), 30_000, "再翻也不越过封顶");
});

ok("畸形次数按第一次算，不给出 0 / NaN 的立即重连", () => {
  assert.equal(reconnectDelayMs(0), 1000);
  assert.equal(reconnectDelayMs(-3), 1000);
  assert.equal(reconnectDelayMs(Number.NaN), 1000);
});

/* ---------- 去重闸门：元组模式（neolab 壳的事件不带 sequence） ---------- */
const prog = (status, stage, step, extra = {}) => ({ status, stage, step, ...extra });

ok("首格放行；与上一格完全相同的重放丢掉；进度走一格放行", () => {
  const gate = makeProgressGate();
  assert.equal(gate.accept("progress", prog("running", "denoise", 12)), true, "第一格是新信息");
  assert.equal(gate.accept("progress", prog("running", "denoise", 12)), false, "重连重放的同一格：丢");
  assert.equal(gate.accept("progress", prog("running", "denoise", 13)), true, "步数走了：放行");
  assert.equal(gate.accept("progress", prog("running", "denoise", 13)), false);
});

ok("阶段 / 状态变化即新信息（装载 → 采样不算重复）", () => {
  const gate = makeProgressGate();
  assert.equal(gate.accept("progress", prog("running", "load", 0)), true);
  assert.equal(gate.accept("progress", prog("running", "denoise", 0)), true, "换阶段：放行");
  assert.equal(gate.accept("progress", prog("queued", "load", 0)), true, "换状态：放行");
});

ok("终态锁：收过终态之后，非终态事件一律拒（快照倒灌不倒灌状态行）", () => {
  const gate = makeProgressGate();
  assert.equal(gate.accept("progress", prog("running", "denoise", 20)), true);
  assert.equal(gate.accept("snapshot", prog("succeeded", "done", 0, { artifacts: ["a.png"] })), true,
    "对账快照报终态：放行（终态 / 产物以快照为准）");
  assert.equal(gate.accept("progress", prog("running", "denoise", 20)), false,
    "流上重放的旧进度：终态之后不倒灌");
  assert.equal(gate.accept("snapshot", prog("running", "denoise", 19)), false,
    "陈旧快照同样不倒灌");
  assert.equal(gate.lastStatus(), "succeeded");
});

ok("final / timeout 是收口判据：永不参与去重", () => {
  const gate = makeProgressGate();
  assert.equal(gate.accept("final", prog("succeeded", "done", 0)), true);
  assert.equal(gate.accept("final", prog("succeeded", "done", 0)), true, "同一份 final 再来也放行（收口幂等）");
  const gate2 = makeProgressGate();
  assert.equal(gate2.accept("timeout", { id: "j1" }), true);
  assert.equal(gate2.accept("timeout", { id: "j1" }), true);
});

ok("rearm 放行一次同元组重显（重连后状态行刷新），终态锁不受影响", () => {
  const gate = makeProgressGate();
  assert.equal(gate.accept("progress", prog("running", "load", 0)), true);
  assert.equal(gate.accept("progress", prog("running", "load", 0)), false);
  gate.rearm();
  assert.equal(gate.accept("progress", prog("running", "load", 0)), true, "重连后的重显：放行一次");
  assert.equal(gate.accept("progress", prog("running", "load", 0)), false, "再重放：还是丢");
  const gate2 = makeProgressGate();
  gate2.accept("snapshot", prog("succeeded", "done", 0));
  gate2.rearm();
  assert.equal(gate2.accept("progress", prog("running", "denoise", 3)), false,
    "rearm 不解终态锁");
});

/* ---------- 去重闸门：sequence 模式（事件带单调序号时以它为准） ---------- */
ok("带 sequence：单调才放行，重复 / 回退都丢", () => {
  const gate = makeProgressGate();
  assert.equal(gate.accept("progress", prog("running", "denoise", 1, { sequence: 5 })), true);
  assert.equal(gate.accept("progress", prog("running", "denoise", 1, { sequence: 5 })), false, "同序号重放");
  assert.equal(gate.accept("progress", prog("running", "denoise", 9, { sequence: 4 })), false, "序号回退");
  assert.equal(gate.accept("progress", prog("running", "denoise", 2, { sequence: 6 })), true, "序号前进");
});

ok("sequence 模式下终态锁同样生效", () => {
  const gate = makeProgressGate();
  assert.equal(gate.accept("progress", prog("succeeded", "done", 0, { sequence: 9 })), true);
  assert.equal(gate.accept("progress", prog("running", "denoise", 1, { sequence: 10 })), false,
    "序号再新也不能把终态倒灌回运行中");
});

/* ---------- 收口判据不被兜底改动 ---------- */
ok("runOutcome 口径原样：snapshot kind 走 progress 同一套收口", () => {
  assert.equal(runOutcome("snapshot", "running", []), "run");
  assert.equal(runOutcome("snapshot", "succeeded", ["a.png"]), "close", "对账快照带产物：立刻收口");
  assert.equal(runOutcome("snapshot", "succeeded", []), "await-final", "成功没产物：等 final");
  assert.equal(runOutcome("final", "succeeded", []), "close");
});

/* ---------- engine.ts 接线形状：断线不关流放弃，重连 + 对账走纯函数 ---------- */
ok("openJobEvents 接上退避重连与快照对账（不再 onerror 即关流）", () => {
  assert.ok(engineSrc.includes('from "./lib/job-stream"'), "engine 吃 job-stream 的纯函数");
  assert.ok(engineSrc.includes("makeProgressGate()"), "事件过闸门");
  assert.ok(engineSrc.includes("reconnectDelayMs(backoff)"), "重连节奏走退避表");
  assert.ok(engineSrc.includes("RECONNECT_MAX_ATTEMPTS"), "重连次数有上限");
  assert.ok(engineSrc.includes("gate.rearm()"), "重连成功后放行重显");
  assert.ok(/reconcile[\s\S]{0,400}engine\.job\(jobId\)/.test(engineSrc), "重连后先拉 engine.job 对账");
  assert.ok(engineSrc.includes('onReconnecting'), "重连状态显式上屏（不静默）");
  assert.ok(RECONNECT_MAX_ATTEMPTS >= 1, "默认重连次数至少 1");
});

ok("出图 / 出片 / 编辑 / 画布四条作业轨都挂了「重连中」标注", () => {
  for (const rel of ["../../src/views/image.ts", "../../src/views/video.ts",
    "../../src/views/edit.ts", "../../src/views/canvas/gen.ts"]) {
    const src = srcOf(rel);
    assert.ok(src.includes("onReconnecting"), `${rel} 要标「重连中」`);
  }
});

console.log(`job-stream-reconnect: ${n} ok`);