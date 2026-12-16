/**
 * Agent 页判据：`lib/agent-view.ts` 的纯逻辑 + 接线护栏。
 *
 * 钉的事：
 *   1) 终态集与后端 agent_runs.TERMINAL_STATUSES 同一份口径（五个终态、running 不在内）；
 *   2) 状态人话：认不出的原样上屏（错误码原样纪律）；
 *   3) 步骤行 / 历史行前缀：类别认不出的原样上屏，不翻译不粉饰；
 *   4) 产物名取末段（绝对路径与 id 形都收）；会话标题空落「未命名会话」、超长截断；
 *   5) 接线：注册表点了名、main.ts 挂了 renderer。
 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import {
  TERMINAL_STATUSES, artifactLeaf, formatDecision, historyLine, isTerminal, parseToolFeed,
  sessionLabel, statusClass, statusLabel, stepLine, toolFeedArtifacts,
} from "../../.tmp-m7/lib/agent-view.js";

let n = 0;
const ok = (label, fn) => { fn(); n += 1; console.log(`  ok  ${label}`); };
const srcOf = (rel) => readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8");

ok("终态集与后端口径一致：五个终态，running 不在内", () => {
  assert.deepEqual(
    [...TERMINAL_STATUSES].sort(),
    ["budget_exceeded", "cancelled", "failed", "interrupted", "succeeded"],
  );
  assert.equal(isTerminal("running"), false);
  assert.equal(isTerminal("succeeded"), true);
  assert.equal(isTerminal("interrupted"), true);
});

ok("状态人话：认不出的原样上屏", () => {
  assert.equal(statusLabel("running"), "运行中");
  assert.equal(statusLabel("budget_exceeded"), "步数触顶");
  assert.equal(statusLabel("agent_run_busy"), "agent_run_busy");
});

ok("步骤行：#步号 · 类别 · 内容；类别认不出的原样上屏", () => {
  assert.equal(stepLine({ step: 3, kind: "llm", text: "x" }), "#3 决策 · x");
  assert.equal(stepLine({ step: 3, kind: "tool_call", text: "y" }), "#3 工具 · y");
  assert.equal(stepLine({ step: 3, kind: "tool_result", text: "z" }), "#3 结果 · z");
  assert.equal(stepLine({ step: 1, kind: "weird_kind", text: "w" }), "#1 weird_kind · w");
});

ok("历史行：goal/action/tool_result 有人话前缀，其余按角色落", () => {
  assert.equal(historyLine({ role: "user", kind: "goal", text: "a" }), "目标 · a");
  assert.equal(historyLine({ role: "assistant", kind: "action", text: "b" }), "决策 · b");
  assert.equal(historyLine({ role: "user", kind: "tool_result", text: "c" }), "结果 · c");
  assert.equal(historyLine({ role: "assistant", kind: "note", text: "d" }), "决策 · d");
  assert.equal(historyLine({ role: "user", kind: "note", text: "e" }), "注记 · e");
});

ok("决策位格式化：finish → 收尾/摘要；tool → 工具/名字(参数)；解不出 → null", () => {
  const fin = formatDecision('{"action":"finish","summary":"done"}');
  assert.equal(fin.label, "收尾");
  assert.equal(fin.body, "done");
  assert.equal(fin.md, true);
  const fenced = formatDecision('```json\n{"action":"tool","tool":"studio_info","args":{}}\n```');
  assert.equal(fenced.label, "工具");
  assert.equal(fenced.body, "studio_info");
  assert.equal(fenced.md, false);
  const withArgs = formatDecision('{"action":"tool","tool":"studio_info","args":{"a":1}}');
  assert.equal(withArgs.body, 'studio_info({"a":1})');
  assert.equal(formatDecision("oops"), null);
  assert.equal(formatDecision('{"action":"weird"}'), null);
});

ok("工具结果折叠行：摘要 = 码 / 状态 / 产物数；解不出给原文截断", () => {
  const okRow = parseToolFeed('tool result [studio_gen_image]: {"job_id":"job-1","status":"succeeded","artifacts":["a.png","b.png"]}');
  assert.equal(okRow.name, "studio_gen_image");
  assert.equal(okRow.summary, "已完成 · job-1 · 2 个产物");
  const errRow = parseToolFeed('tool result [studio_info]: {"code":"engine_unavailable","error":"down"}');
  assert.equal(errRow.summary, "engine_unavailable");
  const plain = parseToolFeed("tool result [x]: not json");
  assert.equal(plain.summary, "not json");
  assert.equal(parseToolFeed("no prefix here"), null);
  assert.deepEqual(toolFeedArtifacts('tool result [g]: {"artifacts":["a.png"]}'), ["a.png"]);
  assert.deepEqual(toolFeedArtifacts("tool result [g]: {"), []);
});

ok("状态胶囊色档：running / ok / bad / warn 各归其位，认不出不染色", () => {
  assert.equal(statusClass("running"), "ns-agent-chip-running");
  assert.equal(statusClass("succeeded"), "ns-agent-chip-ok");
  assert.equal(statusClass("failed"), "ns-agent-chip-bad");
  assert.equal(statusClass("budget_exceeded"), "ns-agent-chip-warn");
  assert.equal(statusClass("interrupted"), "ns-agent-chip-warn");
  assert.equal(statusClass("weird"), "");
});

ok("产物名取末段：绝对路径与 id 形都收", () => {
  assert.equal(artifactLeaf("D:\\models\\out\\cat.png"), "cat.png");
  assert.equal(artifactLeaf("/tmp/out/cat.png"), "cat.png");
  assert.equal(artifactLeaf("output/cat.png"), "cat.png");
  assert.equal(artifactLeaf("cat.png"), "cat.png");
});

ok("会话标题：空落「未命名会话」，超长截断", () => {
  assert.equal(sessionLabel(""), "未命名会话");
  assert.equal(sessionLabel("  "), "未命名会话");
  assert.equal(sessionLabel("短标题"), "短标题");
  const long = sessionLabel("一".repeat(80), 40);
  assert.equal([...long].length, 41);
  assert.ok(long.endsWith("…"));
});

ok("接线：注册表点了名、main.ts 挂了 renderer", () => {
  const registry = srcOf("../../src/lib/registry.ts");
  assert.ok(registry.includes('id: "agent"'), "registry.ts 缺 agent 条目");
  const main = srcOf("../../src/main.ts");
  assert.ok(main.includes('agent: renderAgent'), "main.ts 缺 agent renderer 接线");
  assert.ok(main.includes('from "./views/agent"'), "main.ts 缺 agent 页 import");
});

console.log(`agent: ${n} checks passed`);