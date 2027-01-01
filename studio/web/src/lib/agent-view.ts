/**
 * agent-view.ts — Agent 页的纯逻辑（状态标签 / 步骤行 / 历史行 / 产物名）。
 * 判据钉在这里（tests/js/agent.test.mjs）；views/agent.ts 只管 DOM 与进出。
 */
import { t, tf } from "./i18n";

/** 运行终态集（与后端 agent_runs.TERMINAL_STATUSES 同一份口径）。 */
export const TERMINAL_STATUSES = new Set([
  "succeeded", "failed", "cancelled", "budget_exceeded", "interrupted",
]);

export function isTerminal(status: string): boolean {
  return TERMINAL_STATUSES.has(status);
}

/** 状态的人话；认不出的原样上屏（错误码原样纪律）。 */
export function statusLabel(status: string): string {
  switch (status) {
    case "running": return t("运行中");
    case "succeeded": return t("已完成");
    case "failed": return t("失败");
    case "cancelled": return t("已取消");
    case "budget_exceeded": return t("步数触顶");
    case "interrupted": return t("已中断");
    default: return status;
  }
}

/** 步骤时间线的一行：`#步号 · 类别 · 内容`。类别认不出的原样上屏。 */
export function stepLine(step: { step: number; kind: string; text: string }): string {
  const label = STEP_LABELS[step.kind] ?? step.kind;
  return `#${step.step} ${label} · ${step.text}`;
}

/** 步骤行的前缀标签（`#步号 · 类别`）：视图把前缀与正文分开拼 —— 正文走 markdown。 */
export function stepLabelOf(step: { step: number; kind: string }): string {
  return `#${step.step} ${STEP_LABELS[step.kind] ?? step.kind}`;
}

/** 走 markdown 渲染的步骤类别：决策位（流式 live 与收尾整段）。工具结果位保持原样（JSON 不被语法吃掉）。 */
export const MD_STEP_KINDS = new Set(["llm", "llm_live"]);

const STEP_LABELS: Record<string, string> = {
  llm: t("决策"),
  llm_live: t("决策"),
  tool_call: t("工具"),
  tool_result: t("结果"),
  note: t("注记"),
};

/** 会话历史的一行（回看只读）：role + kind 的人话前缀。 */
export function historyLine(entry: { role: string; kind: string; text: string }): string {
  return `${historyLabelOf(entry)} · ${entry.text}`;
}

/** 历史行的前缀标签：视图把前缀与正文分开拼 —— 决策位正文走 markdown。 */
export function historyLabelOf(entry: { role: string; kind: string }): string {
  return entry.kind === "goal" ? t("目标")
    : entry.kind === "action" ? t("决策")
    : entry.kind === "tool_result" ? t("结果")
    : entry.kind === "context_summary" ? t("上下文压缩")
    : entry.kind === "steer" ? t("用户插话")
    : entry.role === "assistant" ? t("决策") : t("注记");
}

/** 运行中插话（P4，Kilo 式）：运行中输入框可打字 + 底栏单列「插话」发送钮
 *  （与停止钮分开，停止钮不动）；非运行态收掉。 */
export function steerUiState(running: boolean): { inputEnabled: boolean; steerVisible: boolean } {
  return { inputEnabled: running, steerVisible: running };
}

/** 排队待注入计数显示：>0 摆「N 条排队中」（注入后消失）；0 收掉（不摆「0 条」）。 */
export function pendingLabel(count: number): string {
  return count > 0 ? tf("{0} 条排队中", count) : "";
}

/** 观察到注入（步骤流里的插话 note）：待注入计数减一（下限 0，不摆负数）。 */
export function pendingAfterInjection(count: number): number {
  return Math.max(0, count - 1);
}

/** 插话发送失败码 → 上屏文案（错误码原样上屏，不粉饰；认不出的原样给码）。 */
export function steerErrorText(code: string): string {
  const raw = String(code ?? "").trim();
  if (!raw) return "";
  switch (raw) {
    case "agent_steer_queue_full": return `${raw} · ${t("插话队列已满：等注入后再发")}`;
    case "agent_run_not_running": return `${raw} · ${t("运行不在飞：等待态走回答 / 批准，终态不再收")}`;
    case "agent_steer_empty": return `${raw} · ${t("插话内容不能为空")}`;
    case "agent_run_not_found": return `${raw} · ${t("运行不存在")}`;
    default: return raw;
  }
}

/** 历史位走 markdown 渲染的类别：决策位（LLM 动作原文）。其余保持原样。 */
export const MD_HISTORY_KINDS = new Set(["action"]);

/** 决策位的格式化结果：label 是动作语义前缀，body 是人读正文，md 决定正文走不走 markdown，
 *  finish 标记收尾形态（完成卡才是收尾的账，调用方据此去重）。 */
export interface FormattedDecision {
  label: string
  body: string
  md: boolean
  finish: boolean
}

/**
 * 决策位（LLM 动作原文）按动作语义格式化：`finish` → 「收尾 · 摘要」，`tool` → 「工具 · 名字(参数)」。
 * 解不出的给 null（调用方照旧原样上屏 —— 容错口径与循环侧同一份：剥围栏、取第一个完整 `{…}`）。
 * 对话账与携带仍是原样文本，这里只改回看显示。
 */
export function formatDecision(text: string): FormattedDecision | null {
  // 围栏剥除的正则走 RegExp 构造（反引号不进正则字面量 —— i18n 扫描器会误判，同 lib/md.ts 口径）。
  const cleaned = String(text ?? "").replace(new RegExp("\\u0060\\u0060\\u0060[a-zA-Z0-9_-]*\\r?\\n?", "g"), "\n");
  let start = -1;
  let depth = 0;
  let candidate = "";
  for (let i = 0; i < cleaned.length; i += 1) {
    const ch = cleaned[i];
    if (ch === "{") {
      if (depth === 0) start = i;
      depth += 1;
    } else if (ch === "}") {
      depth -= 1;
      if (depth === 0 && start >= 0) {
        candidate = cleaned.slice(start, i + 1);
        break;
      }
      if (depth < 0) { start = -1; depth = 0; }
    }
  }
  if (!candidate) return null;
  let parsed: unknown;
  try {
    parsed = JSON.parse(candidate);
  } catch {
    return null;
  }
  if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) return null;
  const row = parsed as Record<string, unknown>;
  const action = String(row.action ?? "");
  if (action === "finish") {
    const summary = String(row.summary ?? "").trim();
    return { label: t("收尾"), body: summary || t("（无摘要）"), md: true, finish: true };
  }
  if (action === "tool") {
    const tool = String(row.tool ?? "").trim();
    if (!tool) return null;
    const args = row.args !== null && typeof row.args === "object" && !Array.isArray(row.args)
      ? row.args as Record<string, unknown> : {};
    const argText = Object.keys(args).length ? JSON.stringify(args) : "";
    return { label: t("工具"), body: `${tool}${argText ? `(${argText})` : ""}`, md: false, finish: false };
  }
  return null;
}

/** 产物名只留末段（绝对路径与 id 形都收）。 */
export function artifactLeaf(name: string): string {
  const parts = String(name ?? "").replace(/\\/g, "/").split("/");
  return parts[parts.length - 1] || String(name ?? "");
}

  /** 运行状态 → 状态胶囊的色档类（只吃 --ns token，判据在 agent.test）。 */
export function statusClass(status: string): string {
  switch (status) {
    case "running": return "ns-agent-chip-running";
    case "succeeded": return "ns-agent-chip-ok";
    case "failed": return "ns-agent-chip-bad";
    case "cancelled": return "ns-agent-chip-warn";
    case "budget_exceeded": return "ns-agent-chip-warn";
    case "interrupted": return "ns-agent-chip-warn";
    default: return "";
  }
}

/** 工具结果行的摘要：`tool result [name]: {json}` → 名字 + 一句人读摘要（码 / 状态 / 产物数）。 */
export interface ToolFeedSummary {
  name: string
  summary: string
}

export function parseToolFeed(text: string): ToolFeedSummary | null {
  const matched = /^tool result \[([^\]]+)\]:\s*([\s\S]*)$/.exec(String(text ?? ""));
  if (matched === null) return null;
  const name = matched[1];
  const raw = matched[2];
  let payload: Record<string, unknown> | null = null;
  try {
    const parsed: unknown = JSON.parse(raw);
    if (parsed !== null && typeof parsed === "object" && !Array.isArray(parsed)) {
      payload = parsed as Record<string, unknown>;
    }
  } catch {
    payload = null;
  }
  if (payload === null) return { name, summary: [...raw].slice(0, 120).join("") };
  const parts: string[] = [];
  const code = String(payload.code ?? "").trim();
  if (code) parts.push(code);
  const status = String(payload.status ?? "").trim();
  if (status) parts.push(status === "succeeded" ? t("已完成") : statusLabel(status));
  const jobId = String(payload.job_id ?? payload.id ?? "").trim();
  if (jobId) parts.push(jobId);
  const artifacts = Array.isArray(payload.artifacts) ? payload.artifacts.length : 0;
  if (artifacts) parts.push(tf("{0} 个产物", String(artifacts)));
  if (!parts.length) {
    // 认不出的形状（清单类结果等）：截原文进摘要行，展开才看全量。
    const err = String(payload.error ?? "").trim();
    parts.push(err ? [...err].slice(0, 120).join("") : [...raw].slice(0, 120).join(""));
  }
  return { name, summary: parts.join(" · ") };
}

/** 工具结果里的产物名列表（折叠行下面铺缩略图用）。 */
export function toolFeedArtifacts(text: string): string[] {
  const matched = /^tool result \[([^\]]+)\]:\s*([\s\S]*)$/.exec(String(text ?? ""));
  if (matched === null) return [];
  try {
    const parsed: unknown = JSON.parse(matched[2]);
    if (parsed !== null && typeof parsed === "object" && !Array.isArray(parsed)) {
      const row = parsed as Record<string, unknown>;
      const artifacts = row.artifacts;
      if (Array.isArray(artifacts)) return artifacts.map(String);
      // 素材行结果（media_take / media_upload 交回 assetRow 一行）：没有 artifacts[]，
      // id 就是那条素材的坐标 —— 回它一枚，缩略图条直接显示取的是哪条媒体。
      const id = typeof row.id === "string" ? row.id : "";
      const kind = typeof row.kind === "string" ? row.kind : "";
      if (id !== "" && id.includes("/") && MEDIA_ROW_KINDS.has(kind)) return [id];
    }
  } catch {
    /* 解不出就是没产物 */
  }
  return [];
}

/** assetRow 的 kind 词表（媒体四类）：认得出才当素材行，不误收别的 {id,kind} 形状。 */
const MEDIA_ROW_KINDS = new Set(["image", "video", "audio", "text"]);

/** 素材坐标：固定根（gallery/output/input/cloud）或用户挂的目录（d-<10 hex>）开头 ——
 *  素材路由认这些 id；裸名 / 绝对路径不算（走产物路由，收口在 output 根）。 */
export function isMediaCoord(name: string): boolean {
  return /^(gallery|output|input|cloud)\//.test(name) || /^d-[0-9a-f]{10}\//.test(name);
}

/** 会话标题的显示形：空标题落「未命名会话」，超长截断。 */
export function sessionLabel(title: string, limit = 40): string {
  const text = String(title ?? "").trim();
  if (!text) return t("未命名会话");
  const chars = [...text];
  return chars.length <= limit ? text : `${chars.slice(0, limit).join("")}…`;
}

/** 绑定技能位的显示形：空 id → 空串（视图收掉胶囊）；命中池内行 → 「绑定技能: 标题」；
 *  池里认不出的 id 原样上屏（错误码原样纪律，不假装认得）。 */
export function skillChipLabel(skillId: string, rows: { id: string; title: string }[]): string {
  const id = String(skillId ?? "").trim();
  if (!id) return "";
  const hit = rows.find((row) => row.id === id);
  const title = hit ? String(hit.title ?? "").trim() : "";
  return `${t("绑定技能")}: ${title || id}`;
}

/** 计划模式步骤（与后端 runs.ts PlanStep 同形）。 */
export interface PlanStep {
  id: string;
  title: string;
  detail: string;
}

/** 检测 LLM 输出中的函数调用语法（非 JSON 动作协议）：返回干净提示或 null。 */
export function detectFunctionCallSyntax(text: string): string | null {
  const raw = String(text ?? "");
  // 检测常见函数调用格式：<tool_call><function=...>、<tool_call>...
  if (raw.includes("<tool_call>") || raw.includes("<function=") || /<function=[^>]+>/.test(raw)) {
    return t("LLM 输出了函数调用格式（不符合 JSON 动作协议）");
  }
  return null;
}

/** 计划卡渲染数据：awaiting 态出步骤清单 + 批准/拒绝按钮；决策后出结果明账。 */
export interface PlanCardData {
  /** 运行 id（批准/拒绝路由用）。 */
  runId: string;
  /** 计划步骤清单。 */
  steps: PlanStep[];
  /** 是否 awaiting 态（出按钮）；false = 已决策（出结果）。 */
  awaiting: boolean;
  /** 决策结果（approve / reject；awaiting 态为空）。 */
  decision: string;
  /** 拒绝反馈（reject 时有值）。 */
  feedback: string;
}

/** 从运行记录提取计划卡数据（纯逻辑，判据在 agent.test）。 */
export function planCardData(run: {
  run_id: string;
  status: string;
  plan: PlanStep[];
  plan_mode: boolean;
}): PlanCardData | null {
  if (!run.plan_mode || run.plan.length === 0) return null;
  const awaiting = run.status === "awaiting_approval";
  return {
    runId: run.run_id,
    steps: run.plan,
    awaiting,
    decision: awaiting ? "" : run.status === "succeeded" ? "approve" : "reject",
    feedback: "",
  };
}