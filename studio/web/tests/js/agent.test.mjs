/**
 * Agent 页判据：`lib/agent-view.ts` 的纯逻辑 + 接线护栏。
 *
 * 钉的事：
 *   1) 终态集与后端 agent_runs.TERMINAL_STATUSES 同一份口径（五个终态、running 不在内）；
 *   2) 状态人话：认不出的原样上屏（错误码原样纪律）；
 *   3) 步骤行 / 历史行前缀：类别认不出的原样上屏，不翻译不粉饰；
 *   4) 产物名取末段（绝对路径与 id 形都收）；会话标题空落「未命名会话」、超长截断；
 *   5) 接线：注册表点了名、main.ts 挂了 renderer；底栏胶囊行（技能 / 模型 / 思考档）
 *      与绑定槽接线；单枚发起停止钮；会话行 hover 删除；engine 客户端带
 *      skill / model / reasoning 透传。
 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import {
  TERMINAL_STATUSES, artifactLeaf, formatDecision, historyLabelOf, historyLine, isMediaCoord,
  isTerminal, parseToolFeed,
  sessionLabel, skillChipLabel, statusClass, statusLabel, stepLine, toolFeedArtifacts,
  planCardData,
  pendingAfterInjection, pendingLabel, steerErrorText, steerUiState,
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

ok("历史行：context_summary marker 渲染注记行，前缀「上下文压缩」", () => {
  assert.equal(
    historyLine({ role: "assistant", kind: "context_summary", text: "压缩摘要正文" }),
    "上下文压缩 · 压缩摘要正文",
  );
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

ok("素材行结果：take / upload 交回 assetRow 一行，id 即坐标 —— 缩略图条直接显示取的是哪条媒体", () => {
  assert.deepEqual(
    toolFeedArtifacts('tool result [studio_media_take]: {"id":"input/a_1.jpg","basename":"a_1.jpg","kind":"image"}'),
    ["input/a_1.jpg"]);
  // 不误收：id 不是坐标（无根前缀）、或 kind 不在媒体四类词表里。
  assert.deepEqual(toolFeedArtifacts('tool result [x]: {"id":"abc","kind":"image"}'), []);
  assert.deepEqual(toolFeedArtifacts('tool result [x]: {"id":"input/a","kind":"folder"}'), []);
});

ok("isMediaCoord：固定根与挂的目录（d-<10 hex>）算坐标；裸名 / 绝对路径不算", () => {
  assert.equal(isMediaCoord("input/a.jpg"), true);
  assert.equal(isMediaCoord("output/a.png"), true);
  assert.equal(isMediaCoord("gallery/a.png"), true);
  assert.equal(isMediaCoord("d-0123abc456/a.jpg"), true);
  assert.equal(isMediaCoord("D:\\x\\y\\a.png"), false);
  assert.equal(isMediaCoord("a.png"), false);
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

ok("绑定技能位：空 → 空串；命中 → 「绑定技能: 标题」；认不出的 id 原样上屏", () => {
  const rows = [{ id: "probe", title: "探针技能" }];
  assert.equal(skillChipLabel("", rows), "");
  assert.equal(skillChipLabel("   ", rows), "");
  assert.equal(skillChipLabel("probe", rows), "绑定技能: 探针技能");
  assert.equal(skillChipLabel("ghost", rows), "绑定技能: ghost");
  assert.equal(skillChipLabel("probe", []), "绑定技能: probe");
});

ok("接线：agent 页带胶囊行（技能 / 模型 / 思考档）与绑定槽；单枚发起停止钮；会话行 hover 删除", () => {
  const view = srcOf("../../src/views/agent.ts");
  assert.ok(view.includes("chipPanel"), "views/agent.ts 缺 chipPanel 胶囊接线（底栏浮层与生成页同一副）");
  assert.ok(!view.includes('t("无技能")'), "views/agent.ts 技能头一项不该叫「无技能」（歧义）");
  assert.ok(view.includes("llmModelOptions"), "views/agent.ts 缺模型胶囊接线");
  assert.ok(view.includes("LLM_REASONING_OPTIONS"), "views/agent.ts 缺思考档胶囊接线");
  assert.ok(view.includes("skillChipLabel"), "views/agent.ts 缺绑定槽显示");
  assert.ok(view.includes("showSkill"), "views/agent.ts 缺绑定槽胶囊");
  assert.ok(view.includes('t("停止")'), "views/agent.ts 缺停止态（send→stop 同一枚钮）");
  assert.ok(view.includes("ns-agent-session-del"), "views/agent.ts 缺会话行删除钮");
  assert.ok(view.includes("ns-agent-tabs"), "views/agent.ts 缺会话页签条");
  assert.ok(view.includes("openBlankTab"), "views/agent.ts 缺空页签（新建会话）入口");
  assert.ok(view.includes("ns-agent-input-shell"), "views/agent.ts 缺输入框壳（底栏融入输入框内部）");
  assert.ok(view.includes("goalHistory"), "views/agent.ts 缺历史召回接线");
  assert.ok(view.includes("ns-agent-mention"), "views/agent.ts 缺 @ 提及浮层");
  assert.ok(view.includes("ns-agent-recent"), "views/agent.ts 缺最近清单（初始页居中）");
  assert.ok(!view.includes("ns-agent-side"), "views/agent.ts 还留着旧会话侧栏");
  assert.ok(view.includes("ArrowUp"), "views/agent.ts 缺箭头键位");
  assert.ok(view.includes("mentionedIds"), "views/agent.ts 缺提及素材 id 表");
  assert.ok(view.includes("ns-agent-mention-thumb"), "views/agent.ts 缺预览位（缩略图）");
  assert.ok(view.includes("job_progress"), "views/agent.ts 缺生成在飞进度行接线");
  assert.ok(view.includes("lib/agent-mention"), "views/agent.ts 缺 agent-mention 纯逻辑接线");
  assert.ok(view.includes("scopeRows"), "views/agent.ts 缺三档叠筛接线");
  assert.ok(view.includes("ns-agent-mention-dir"), "views/agent.ts 缺目录分组组头接线");
  assert.ok(view.includes("ns-agent-mention-foot"), "views/agent.ts 缺底浏览文件入口");
  assert.ok(view.includes("openMaterialPicker"), "views/agent.ts 浏览文件入口缺挑素材浮层接线（不跳页）");
  assert.ok(view.includes("openLocalPicker"), "views/agent.ts 缺桌面端本地文件入口");
  assert.ok(view.includes("tauriCore"), "views/agent.ts 本地文件入口缺桌面门");
  const engine = srcOf("../../src/engine.ts");
  assert.ok(engine.includes("skill: string"), "engine.ts AgentRun 缺 skill 位");
  assert.ok(engine.includes("model: opts.model"), "engine.ts startRun 缺 model 透传");
  assert.ok(engine.includes("reasoning_effort: opts.reasoning"), "engine.ts startRun 缺 reasoning 透传");
  assert.ok(engine.includes("plan_mode"), "engine.ts startRun 缺 plan_mode 透传");
  assert.ok(engine.includes("approveRun"), "engine.ts 缺 approveRun 客户端");
});

ok("计划卡纯逻辑：awaiting 出按钮 / 决策后出结果", () => {
  // awaiting 态：出步骤清单 + 按钮。
  const awaiting = planCardData({
    run_id: "r1", status: "awaiting_approval", plan_mode: true,
    plan: [{ id: "s1", title: "步骤一", detail: "详情" }],
  });
  assert.ok(awaiting !== null, "awaiting 态应出计划卡");
  assert.equal(awaiting.awaiting, true);
  assert.equal(awaiting.steps.length, 1);
  assert.equal(awaiting.decision, "");
  // 决策后（succeeded）：出结果，decision = approve。
  const done = planCardData({
    run_id: "r2", status: "succeeded", plan_mode: true,
    plan: [{ id: "s1", title: "步骤", detail: "" }],
  });
  assert.ok(done !== null);
  assert.equal(done.awaiting, false);
  assert.equal(done.decision, "approve");
  // 非计划模式：不出卡。
  const noPlan = planCardData({ run_id: "r3", status: "running", plan_mode: false, plan: [] });
  assert.equal(noPlan, null);
});

/* ---------- 运行中插话（P4，Kilo 式） ---------- */

ok("插话按钮状态：运行中输入框可打字 + 插话钮可见；非运行态收掉", () => {
  const running = steerUiState(true);
  assert.equal(running.inputEnabled, true);
  assert.equal(running.steerVisible, true);
  const idle = steerUiState(false);
  assert.equal(idle.inputEnabled, false);
  assert.equal(idle.steerVisible, false);
});

ok("排队待注入计数：>0 摆「N 条排队中」；0 收掉（不摆「0 条」）；注入减一到下限 0", () => {
  assert.equal(pendingLabel(0), "");
  assert.equal(pendingLabel(1), "1 条排队中");
  assert.equal(pendingLabel(3), "3 条排队中");
  assert.equal(pendingAfterInjection(2), 1);
  assert.equal(pendingAfterInjection(1), 0);
  assert.equal(pendingAfterInjection(0), 0);
});

ok("插话失败码分支：原码上屏不粉饰（队满 / 不在飞 / 空文本 / 不存在；认不出的原样给码）", () => {
  assert.ok(steerErrorText("agent_steer_queue_full").startsWith("agent_steer_queue_full"));
  assert.ok(steerErrorText("agent_run_not_running").startsWith("agent_run_not_running"));
  assert.ok(steerErrorText("agent_steer_empty").startsWith("agent_steer_empty"));
  assert.ok(steerErrorText("agent_run_not_found").startsWith("agent_run_not_found"));
  assert.equal(steerErrorText("weird_code"), "weird_code");
  assert.equal(steerErrorText(""), "");
});

ok("历史行 steer 分支：前「用户插话」（与 context_summary 标记同一渲染形态）", () => {
  assert.equal(historyLabelOf({ role: "user", kind: "steer" }), "用户插话");
  assert.equal(historyLine({ role: "user", kind: "steer", text: "先看这个" }), "用户插话 · 先看这个");
  // 其余形态不动（回归护栏）。
  assert.equal(historyLabelOf({ role: "user", kind: "goal" }), "目标");
  assert.equal(historyLabelOf({ role: "assistant", kind: "context_summary" }), "上下文压缩");
  assert.equal(historyLabelOf({ role: "user", kind: "note" }), "注记");
});

ok("接线：运行中插话钮 / 排队计数 / steerRunMessage 客户端都在", () => {
  const view = srcOf("../../src/views/agent.ts");
  assert.ok(view.includes("sendSteer"), "views/agent.ts 缺插话发送");
  assert.ok(view.includes("steerUiState"), "views/agent.ts 缺按钮状态纯逻辑接线");
  assert.ok(view.includes("pendingAfterInjection"), "views/agent.ts 缺注入减一接线");
  assert.ok(view.includes("pendingLabel"), "views/agent.ts 缺排队计数显示");
  assert.ok(view.includes("steerErrorText"), "views/agent.ts 缺失败码分支");
  assert.ok(view.includes("ns-agent-steer-pending"), "views/agent.ts 缺排队计数位");
  assert.ok(view.includes('t("插话")'), "views/agent.ts 缺插话钮文案");
  assert.ok(view.includes("steerRunMessage"), "views/agent.ts 缺 steerRunMessage 调用");
  const engine = srcOf("../../src/engine.ts");
  assert.ok(engine.includes("steerRunMessage"), "engine.ts 缺 steerRunMessage 客户端");
  assert.ok(engine.includes("/message"), "engine.ts 插话路由不在");
});

console.log(`agent: ${n} checks passed`);