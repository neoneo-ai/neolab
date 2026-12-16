/**
 * Agent 页（程序内自主循环）：会话侧栏 + 会话视图。
 *
 * - 侧栏：会话历史列表（GET /studio/agent/sessions）+「新建会话」+ 删除会话。
 * - 会话视图：目标输入 + 发起按钮（运行中禁用）；步骤时间线逐条上屏
 *   （SSE 补发历史 + live tail，frames 形状与作业事件流同口径）；取消按钮；
 *   错误码原样上屏不粉饰（三条铁律）。
 * - 切到旧会话 = 只读回看其对话历史与逐 run 记录；在该会话发起新 run 自动携带旧上下文。
 *
 * 纯逻辑（状态标签 / 步骤行 / 历史行）在 lib/agent-view.ts —— 判据钉在那儿。
 */
import {
  agent, artifactUrl, engine, EngineError, openAgentRunEvents, studio,
  type AgentLogEntry, type AgentRun, type AgentSession, type AgentStep,
} from "../engine";
import { clear, el, errorBox, toast } from "../ui";
import { icon } from "../lib/icons";
import { t, tf } from "../lib/i18n";
import { mediaKindOf } from "../lib/media-kind";
import { mdToHtml } from "../lib/md";
import { Lightbox } from "../lib/lightbox";
import {
  artifactLeaf, formatDecision, historyLabelOf, parseToolFeed,
  sessionLabel, statusClass, statusLabel, stepLabelOf, toolFeedArtifacts,
} from "../lib/agent-view";
import type { PageContext } from "../lib/registry";

export async function renderAgent(host: HTMLElement, ctx: PageContext = { query: {} }): Promise<void> {
  clear(host);
  let sessions: AgentSession[] = [];
  let currentSession: AgentSession | null = null;
  let currentRun: AgentRun | null = null;
  let stopStream: (() => void) | null = null;

  /* ---------- 骨架 ---------- */
  const root = el("div", { class: "ns-agent" });
  const side = el("div", { class: "ns-agent-side" });
  const main = el("div", { class: "ns-agent-main" });
  root.append(side, main);
  host.appendChild(root);

  const sideHead = el("div", { class: "ns-agent-side-head" });
  const newBtn = el("button", { class: "btn btn-ghost", text: t("新建会话") });
  newBtn.addEventListener("click", () => void createSession());
  sideHead.append(el("span", { class: "ns-agent-side-title", text: t("会话历史") }), newBtn);
  const sessionList = el("div", { class: "ns-agent-sessions" });
  side.append(sideHead, sessionList);

  const goalBox = el("textarea", {
    class: "input textarea", attrs: { rows: "3", placeholder: t("给 agent 一个自然语言目标…") },
  }) as HTMLTextAreaElement;
  /** 单一转录流（kilo 式）：对话历史与运行步骤同一条流，历史不再另铺只读小盒。 */
  const stream = el("div", { class: "ns-agent-steps" });
  const statusChip = el("span", { class: "ns-agent-chip", text: t("空闲") });
  const runBar = el("div", { class: "ns-agent-runbar" }, [statusChip]);
  const startBtn = el("button", { class: "btn btn-primary", text: t("发起") }) as HTMLButtonElement;
  const cancelBtn = el("button", { class: "btn btn-ghost", text: t("取消") }) as HTMLButtonElement;
  cancelBtn.disabled = true;
  startBtn.addEventListener("click", () => void startRun());
  cancelBtn.addEventListener("click", () => void cancelRun());
  runBar.append(startBtn, cancelBtn);
  const composer = el("div", { class: "ns-agent-composer" }, [goalBox, runBar]);
  /** 空态面板：无会话无运行时给引导 + 候选目标 + 当前读数（引擎 / LLM / 窗口档）。 */
  const emptyState = el("div", { class: "ns-agent-empty-state", attrs: { hidden: "" } });
  main.append(emptyState, stream, composer);

  const EMPTY_GOALS = [
    t("用 moss 生成一张古装美女图"),
    t("生成一段5秒的480P飞吻的视频"),
    t("用 z_image 生成一张赛博朋克雨夜街景图"),
  ];

  function syncEmptyState(): void {
    const idle = currentRun === null && stream.childElementCount === 0;
    emptyState.hidden = !idle;
  }

  function buildEmptyState(): void {
    clear(emptyState);
    emptyState.appendChild(el("div", { class: "ns-agent-empty-title", text: t("Agent 循环") }));
    emptyState.appendChild(el("div", {
      class: "ns-agent-empty-sub",
      text: t("目标驱动自主循环：LLM 规划 · 引擎出图出片 · 看结果迭代"),
    }));
    const chips = el("div", { class: "ns-agent-empty-chips" });
    for (const goal of EMPTY_GOALS) {
      const chip = el("button", { class: "ns-agent-empty-chip", attrs: { type: "button" }, text: goal });
      chip.addEventListener("click", () => { goalBox.value = goal; goalBox.focus(); });
      chips.appendChild(chip);
    }
    emptyState.appendChild(chips);
    const status = el("div", { class: "ns-agent-empty-status" });
    emptyState.appendChild(status);
    void loadEmptyStatus(status);
  }

  /** 空态读数行：引擎 / LLM / 窗口档 —— 读不到哪条就哪条明说不装。 */
  async function loadEmptyStatus(status: HTMLElement): Promise<void> {
    const parts: string[] = [];
    try {
      const health = await engine.health();
      const vram = Number(health.vram_free_mib ?? 0);
      parts.push(`${t("引擎")}: ${health.ok ? t("就绪") : t("未就绪")}`
        + `${health.device ? ` · ${String(health.device)}` : ""}`
        + `${vram > 0 ? ` · VRAM free ${Math.round(vram / 1024)} GiB` : ""}`);
    } catch {
      parts.push(`${t("引擎")}: ${t("读不到")}`);
    }
    try {
      const cfg = await studio.llmConfig();
      parts.push(`${t("LLM")}: ${String(cfg.model ?? "").trim() || t("未配置")}`
        + `${cfg.api_key_set ? "" : ` · ${t("密钥未设")}`}`);
    } catch {
      parts.push(`${t("LLM")}: ${t("读不到")}`);
    }
    try {
      const settings = await engine.settings();
      parts.push(`${t("窗口")}: ${String(settings.llm_window ?? "")}`);
    } catch {
      /* 读不到不加行 —— 空态不堆错误噪音 */
    }
    status.textContent = parts.join(" · ");
  }

  /* ---------- 侧栏 ---------- */
  function renderSessions(): void {
    clear(sessionList);
    if (!sessions.length) {
      sessionList.appendChild(el("div", { class: "ns-agent-empty", text: t("还没有会话") }));
      return;
    }
    for (const session of sessions) {
      const row = el("button", {
        class: `ns-agent-session${currentSession?.id === session.id ? " is-on" : ""}`,
        attrs: { type: "button" },
      }, [
        el("span", { class: "ns-agent-session-title", text: sessionLabel(session.title) }),
        el("span", { class: "ns-agent-session-meta", text: `${session.run_count} run` }),
      ]);
      row.addEventListener("click", () => void selectSession(session.id));
      sessionList.appendChild(row);
    }
  }

  async function refreshSessions(keepSelection = true): Promise<void> {
    try {
      const payload = await agent.sessions();
      sessions = payload.sessions;
      if (keepSelection && currentSession) {
        const hit = sessions.find((row) => row.id === currentSession!.id);
        currentSession = hit ?? currentSession;
      }
      renderSessions();
    } catch (exc) {
      const err = exc instanceof EngineError ? exc : null;
      toast(tf("会话清单读不到：{0}", err?.message ?? String(exc)));
    }
  }

  async function createSession(): Promise<void> {
    try {
      const created = await agent.createSession();
      await refreshSessions(false);
      await selectSession(created.session_id);
    } catch (exc) {
      const err = exc instanceof EngineError ? exc : null;
      toast(tf("新建会话失败：{0}", err?.message ?? String(exc)));
    }
  }

  async function deleteCurrent(): Promise<void> {
    if (!currentSession) return;
    try {
      await agent.deleteSession(currentSession.id);
      currentSession = null;
      currentRun = null;
      stopStream?.();
      stopStream = null;
      clear(stream);
      clearLive();
      syncEmptyState();
      await refreshSessions(false);
      setStatus(t("空闲"));
    } catch (exc) {
      const err = exc instanceof EngineError ? exc : null;
      toast(tf("会话清单读不到：{0}", err?.message ?? String(exc)));
    }
  }

  /* ---------- 会话视图 ---------- */
  function setStatus(text: string, status = ""): void {
    statusChip.textContent = text;
    statusChip.className = status ? `ns-agent-chip ${statusClass(status)}` : "ns-agent-chip";
  }

  function setRunning(running: boolean): void {
    startBtn.disabled = running;
    cancelBtn.disabled = !running;
    goalBox.disabled = running;
  }

  /** 流式决策的 live 累积块：逐段替换同一行（正文走 markdown），收尾整段到达时收掉。 */
  let liveEl: HTMLElement | null = null;
  let liveBody: HTMLElement | null = null;
  let liveText = "";

  /** kilo 式一步一小盒：头部（标签 + 摘要 + 折展角标）+ 可收放正文。 */
  const clip = (text: string, limit = 120): string => {
    const chars = [...String(text ?? "")];
    return chars.length <= limit ? chars.join("") : `${chars.slice(0, limit).join("")}…`;
  };

  function card(label: string, summary: string, body: HTMLElement, open: boolean): HTMLElement {
    const box = el("div", { class: `ns-agent-card${open ? " is-open" : ""}` });
    const head = el("div", { class: "ns-agent-card-head" });
    head.appendChild(el("span", { class: "ns-agent-card-label", text: label }));
    if (summary) head.appendChild(el("span", { class: "ns-agent-card-summary", text: summary }));
    const chevron = el("span", { class: "ns-agent-card-chevron" });
    chevron.appendChild(icon("chevron", 12));
    head.appendChild(chevron);
    head.addEventListener("click", () => {
      const bodyEl = box.querySelector(".ns-agent-card-body") as HTMLElement | null;
      if (bodyEl === null) return;
      bodyEl.hidden = !bodyEl.hidden;
      box.classList.toggle("is-open", !bodyEl.hidden);
    });
    const bodyEl = el("div", { class: "ns-agent-card-body" });
    bodyEl.appendChild(body);
    if (!open) bodyEl.hidden = true;
    box.append(head, bodyEl);
    return box;
  }

  /** 推理/决策小盒：默认开 + 正文限高直接内滚（不点展开）；工具结果默认收。 */
  function clampedCard(label: string, summary: string, body: HTMLElement): HTMLElement {
    const box = card(label, summary, body, true);
    const bodyEl = box.querySelector(".ns-agent-card-body") as HTMLElement | null;
    if (bodyEl !== null) bodyEl.classList.add("is-clamped");
    return box;
  }

  /** 决策位小盒：散文 / 收尾形态限高内滚；工具形态默认收的小盒（展开看全参数，不被省略号吞）。 */
  function decisionCard(text: string): HTMLElement {
    const formatted = formatDecision(text);
    if (formatted === null) {
      return clampedCard(t("决策"), clip(text), el("span", { class: "ns-md", html: mdToHtml(text) }));
    }
    if (!formatted.md) {
      return toolCard(formatted.label, clip(formatted.body), formatted.body, []);
    }
    return clampedCard(formatted.label, clip(formatted.body),
      el("span", { class: "ns-md", html: mdToHtml(formatted.body) }));
  }

  /** 工具位小盒：默认收（头部 = 名字 + 摘要）；展开看全文（等宽可滚）+ 缩略图条 ——
   *  长内容不被单行省略号吞掉（用户口径：默认收 ≠ 完全不能展）。 */
  function toolCard(label: string, summary: string, fullText: string, names: string[]): HTMLElement {
    const body = el("div", { class: "ns-agent-card-body-inner" });
    if (names.length) {
      const strip = el("div", { class: "ns-agent-artifacts" });
      renderArtifactsInto(strip, names);
      body.appendChild(strip);
    }
    body.appendChild(el("pre", { class: "ns-agent-tool-raw", text: fullText }));
    return card(label, summary, body, false);
  }

  /** 工具结果位：默认收的小盒；头部带名字 + 摘要（码 / 状态 / 产物数）。 */
  function toolResultBox(text: string): HTMLElement {
    const feed = parseToolFeed(text);
    return toolCard(t("结果"), feed ? `${feed.name} · ${feed.summary}` : clip(text), text, toolFeedArtifacts(text));
  }

  /** 工具调用与它的结果合进同一个小盒（用户口径：不需要隔离开）：调用时落盒（头部 =
   *  名字 + 参数摘要）；结果到达原位换头部摘要、原文与缩略图条塞进同一盒；
   *  没有对应调用的结果（补发缺口等）回退独立结果盒。 */
  const pendingTool = new Map<string, { summary: HTMLElement; body: HTMLElement }>();

  function clearPendingTools(): void {
    pendingTool.clear();
  }

  function pushToolUnit(kind: "call" | "result", text: string): void {
    if (kind === "call") {
      const name = /^([A-Za-z0-9_]+)/.exec(text)?.[1] ?? "";
      const box = toolCard(t("工具"), clip(text), text, []);
      const summary = box.querySelector(".ns-agent-card-summary") as HTMLElement | null;
      const body = box.querySelector(".ns-agent-card-body-inner") as HTMLElement | null;
      if (name !== "" && summary !== null && body !== null) pendingTool.set(name, { summary, body });
      stream.appendChild(box);
      return;
    }
    const feed = parseToolFeed(text);
    const pending = feed === null ? undefined : pendingTool.get(feed.name);
    if (feed !== null && pending !== undefined) {
      pending.summary.textContent = `${feed.name} · ${feed.summary}`;
      const names = toolFeedArtifacts(text);
      if (names.length) {
        const strip = el("div", { class: "ns-agent-artifacts" });
        renderArtifactsInto(strip, names);
        pending.body.appendChild(strip);
      }
      pending.body.appendChild(el("pre", { class: "ns-agent-tool-raw", text }));
      pendingTool.delete(feed.name);
      return;
    }
    stream.appendChild(toolResultBox(text));
  }

  function renderStep(step: AgentStep): void {
    if (step.kind === "llm_live") {
      liveText += step.text;
      if (!liveEl) {
        const body = el("span", { class: "ns-md ns-agent-step-text" });
        liveBody = body;
        liveEl = el("div", { class: "ns-agent-step ns-agent-step-llm-live" });
        liveEl.appendChild(el("span", { class: "ns-agent-step-label", text: `${stepLabelOf(step)} · ` }));
        liveEl.appendChild(body);
        stream.appendChild(liveEl);
      }
      if (liveBody) liveBody.innerHTML = mdToHtml(liveText);
      syncEmptyState();
      stream.scrollTop = stream.scrollHeight;
      return;
    }
    const prior = liveEl;
    liveEl = null;
    liveBody = null;
    liveText = "";
    if (prior) prior.remove();
    if (step.kind === "llm") {
      // 决策位只铺散文形态：工具形态由合并小盒承载（调用 + 结果同一盒），
      // 收尾形态由完成卡承载 —— 同一段内容不双显。
      const formatted = formatDecision(step.text);
      if (formatted === null) stream.appendChild(decisionCard(step.text));
    } else if (step.kind === "tool_result") {
      pushToolUnit("result", step.text);
    } else if (step.kind === "tool_call") {
      pushToolUnit("call", step.text);
    } else {
      stream.appendChild(card(stepLabelOf(step), clip(step.text),
        el("span", { text: step.text }), true));
    }
    syncEmptyState();
    stream.scrollTop = stream.scrollHeight;
  }

  function clearLive(): void {
    liveEl = null;
    liveBody = null;
    liveText = "";
  }

  /** 产物缩略图条：图 / 视频点开灯箱放大（同一份清单可翻），其余直链新窗口。 */
  function renderArtifactsInto(box: HTMLElement, names: string[]): void {
    const items = names.map((name) => {
      const kind = mediaKindOf(artifactLeaf(name));
      return {
        kind: kind === "video" ? ("video" as const) : kind === "audio" ? ("audio" as const) : ("image" as const),
        url: artifactUrl(name),
        title: artifactLeaf(name),
      };
    });
    names.forEach((name, index) => {
      const kind = mediaKindOf(artifactLeaf(name));
      if (kind === "image") {
        const img = el("img", { class: "ns-agent-artifact", attrs: { src: artifactUrl(name), title: artifactLeaf(name) } });
        img.addEventListener("click", () => Lightbox.open({ items, index }));
        box.appendChild(img);
      } else if (kind === "video" || kind === "audio") {
        const media = el("video", {
          class: "ns-agent-artifact",
          attrs: { src: artifactUrl(name), preload: "metadata", muted: "true", playsinline: "true" },
        });
        media.addEventListener("click", () => Lightbox.open({ items, index }));
        box.appendChild(media);
      } else {
        box.appendChild(el("a", {
          class: "ns-agent-artifact-link", attrs: { href: artifactUrl(name), target: "_blank" },
          text: artifactLeaf(name),
        }));
      }
    });
  }

  function renderArtifacts(run: AgentRun): void {
    if (!run.artifacts.length) return;
    const box = el("div", { class: "ns-agent-artifacts" });
    renderArtifactsInto(box, run.artifacts);
    stream.appendChild(box);
  }

  function renderRunFinal(run: AgentRun): void {
    setStatus(statusLabel(run.status), run.status);
    setRunning(false);
    if (run.summary) {
      stream.appendChild(clampedCard(t("完成"), clip(run.summary),
        el("span", { class: "ns-md", html: mdToHtml(run.summary) })));
    }
    if (run.code || run.message) {
      stream.appendChild(errorBox(run.code || "unknown", run.message));
    }
    renderArtifacts(run);
    syncEmptyState();
    void refreshSessions(true);
  }

  function subscribe(runId: string): void {
    stopStream?.();
    stopStream = openAgentRunEvents(
      runId,
      (step) => renderStep(step),
      (run) => {
        currentRun = run;
        clearLive();
        renderRunFinal(run);
        stopStream?.();
        stopStream = null;
      },
      (message) => { toast(message); },
    );
  }

  /** 转录流里的一行（对话日志回看）：目标 / 散文决策走小盒；工具调用与结果
   *  由 pushToolUnit 合并进同一盒（返回 null，调用方不另铺）。 */
  function transcriptLine(entry: AgentLogEntry): HTMLElement | null {
    if (entry.kind === "tool_result") return null;
    if (entry.kind === "action") return decisionCard(entry.text);
    // 目标位：头部只挂标签 —— 正文本就全显，摘要再摆一遍是重复。
    if (entry.kind === "goal") {
      return card(historyLabelOf(entry), "", el("span", { text: entry.text }), true);
    }
    return card(historyLabelOf(entry), clip(entry.text), el("span", { text: entry.text }), true);
  }

  /** 对话日志位铺进转录流：工具调用 / 结果合并进同一小盒。
   *  `skipFinish` 给最新一发用：收尾摘要由完成卡承载，不双显；旧运行没有完成卡，照铺。 */
  function appendHistory(entries: AgentLogEntry[], skipFinish = false): void {
    for (const entry of entries) {
      if (entry.kind === "tool_result") {
        pushToolUnit("result", entry.text);
        continue;
      }
      if (entry.kind === "action") {
        const formatted = formatDecision(entry.text);
        if (formatted !== null && !formatted.md) {
          pushToolUnit("call", formatted.body);
          continue;
        }
        if (formatted !== null && formatted.finish) {
          // 最新一发的收尾摘要由完成卡承载（不双显）；旧运行没有完成卡，照铺。
          if (skipFinish) continue;
          stream.appendChild(clampedCard(formatted.label, clip(formatted.body),
            el("span", { class: "ns-md", html: mdToHtml(formatted.body) })));
          continue;
        }
      }
      const line = transcriptLine(entry);
      if (line !== null) stream.appendChild(line);
    }
  }

  async function selectSession(id: string): Promise<void> {
    stopStream?.();
    stopStream = null;
    try {
      const payload = await agent.session(id);
      currentSession = payload.session;
      renderSessions();
      clear(stream);
      clearLive();
      clearPendingTools();
      const runs = await agent.sessionRuns(id);
      const latest = runs.runs[0] ?? null;
      // 单一转录流：旧 run 按对话日志回看；最新在飞 run 交 SSE（补发从头，不重不漏）。
      const previous = latest === null
        ? payload.history
        : payload.history.filter((entry) => entry.run_id !== latest.run_id);
      appendHistory(previous);
      if (latest !== null && latest.status === "running") {
        currentRun = latest;
        setStatus(statusLabel(latest.status), latest.status);
        setRunning(true);
        subscribe(latest.run_id);
      } else if (latest !== null) {
        currentRun = latest;
        appendHistory(payload.history.filter((item) => item.run_id === latest.run_id), true);
        setStatus(`${statusLabel(latest.status)}${t(" · 上次运行")}`, latest.status);
        setRunning(false);
        renderRunFinal(latest);
      } else {
        currentRun = null;
        setStatus(t("空闲"));
        setRunning(false);
      }
      syncEmptyState();
      stream.scrollTop = stream.scrollHeight;
    } catch (exc) {
      const err = exc instanceof EngineError ? exc : null;
      stream.appendChild(errorBox(err?.code ?? "unknown", err?.message ?? String(exc)));
      syncEmptyState();
    }
  }

  async function startRun(): Promise<void> {
    const goal = goalBox.value.trim();
    if (!goal) {
      stream.appendChild(errorBox("agent_goal_missing", t("goal 不能为空")));
      return;
    }
    clear(stream);
    clearLive();
    clearPendingTools();
    try {
      const started = await agent.startRun(goal, currentSession?.id ?? "");
      currentRun = null;
      setStatus(t("运行中"), "running");
      setRunning(true);
      // 目标位宿主发起时已落盘；本地先铺一行（SSE 补发只覆盖步骤位）。
      stream.appendChild(card(t("目标"), "", el("span", { text: goal }), true));
      // 新会话（缺省建会话那一发）：选中它再订阅。
      if (!currentSession || currentSession.id !== started.session_id) {
        await refreshSessions(false);
        const hit = sessions.find((row) => row.id === started.session_id);
        currentSession = hit ?? null;
        renderSessions();
      }
      subscribe(started.run_id);
      void refreshSessions(true);
    } catch (exc) {
      setRunning(false);
      const err = exc instanceof EngineError ? exc : null;
      stream.appendChild(errorBox(err?.code ?? "unknown", err?.message ?? String(exc)));
    }
  }

  async function cancelRun(): Promise<void> {
    if (!currentRun) return;
    try {
      await agent.cancelRun(currentRun.run_id);
    } catch (exc) {
      const err = exc instanceof EngineError ? exc : null;
      stream.appendChild(errorBox(err?.code ?? "unknown", err?.message ?? String(exc)));
    }
  }

  /* ---------- 进出 ---------- */
  const delBtn = el("button", { class: "btn btn-ghost", text: t("删除会话") });
  delBtn.addEventListener("click", () => void deleteCurrent());
  runBar.append(delBtn);

  await refreshSessions(false);
  buildEmptyState();
  const deep = (ctx as { query?: Record<string, string> })?.query?.session ?? "";
  if (deep) {
    await selectSession(deep);
  } else if (sessions.length) {
    await selectSession(sessions[0].id);
  } else {
    setStatus(t("空闲"));
    syncEmptyState();
  }

  window.addEventListener("neo:page-leave", () => { stopStream?.(); }, { once: true });
}