/**
 * Agent 页（程序内自主循环）：会话页签 + 会话视图。
 *
 * - 页签：开着的会话一枚一签，点签切换、× 关签（会话留在最近清单不删）；
 *   新建会话唯一入口 = 条末加号（回空态）；最近清单在空态面板里（删除挂清单行上）。
 * - 会话视图（kilo 式 composer）：目标输入 + 底栏胶囊行（技能 / 模型 / 思考档）
 *   + 右下角单枚发起 / 停止钮（同一枚：空闲 = 发起 send 形，运行中 = 停止方块形）；
 *   运行中插话（P4）：输入框可打字 + 单列「插话」钮（排队不抢占，当前步做完才收到；
 *   输入框上方摆排队待注入计数，注入后消失）；
 *   步骤时间线逐条上屏（SSE 补发历史 + live tail，frames 形状与作业事件流同口径）；
 *   错误码原样上屏不粉饰（三条铁律）。
 * - 运行级覆盖：技能绑定 / 模型 / 推理强度都随这一发走（空 = 跟配置走）。
 * - 绑定技能：运行记录带 `skill` 位，胶囊明账显示「绑定技能: 标题」；正文不铺。
 * - 切到旧会话 = 只读回看其对话历史与逐 run 记录；在该会话发起新 run 自动携带旧上下文。
 *
 * 纯逻辑（状态标签 / 步骤行 / 历史行 / 技能胶囊）在 lib/agent-view.ts —— 判据钉在那儿。
 */
import {
  agent, artifactUrl, assetUrl, engine, EngineError, openAgentRunEvents, studio,
  type AgentLogEntry, type AgentRun, type AgentSession, type AgentStep,
  type LlmModelRow, type MediaAsset, type SkillRow,
} from "../engine";
import { clear, el, errorBox, toast, button } from "../ui";
import { shellInvoke, tauriCore } from "../lib/shell";
import { icon, setIconLabel } from "../lib/icons";
import { chipPanel } from "../composer";
import { t, tf } from "../lib/i18n";
import { mediaKindOf } from "../lib/media-kind";
import { mdToHtml } from "../lib/md";
import { Lightbox } from "../lib/lightbox";
import { LLM_REASONING_OPTIONS, llmModelOptions, skillOptions } from "../lib/llm-view";
import { agoText, cardCoverSrc } from "../lib/prompts-view";
import { openMaterialPicker } from "./assets";
import {
  MENTION_PICK_KINDS, MENTION_ROWS_CAP, MENTION_TYPE_FILTERS,
  applyMention, directoryOf, interleaveByKind, isLocalAsset,
  mentionPreview, mentionTokenAt, scopeRows,
} from "../lib/agent-mention";
import {
  artifactLeaf, formatDecision, historyLabelOf, isMediaCoord, parseToolFeed,
  sessionLabel, skillChipLabel, statusClass, statusLabel, stepLabelOf, toolFeedArtifacts,
  planCardData, detectFunctionCallSyntax,
  pendingAfterInjection, pendingLabel, steerErrorText, steerUiState,
  type PlanStep,
} from "../lib/agent-view";
import type { PageContext } from "../lib/registry";

/** 浮层名单重读窗口（与两端清单 TTL 同口气）：过窗口再开浮层重读一次。 */
const MENTION_REFRESH_MS = 30_000;

/** 模型路径的固定首段（diffusion_models / loras 每条都带）：摆路径时去掉，不重复占位。 */
function stripFixedHead(rel: string): string {
  const at = rel.indexOf('/');
  const head = at < 0 ? rel : rel.slice(0, at);
  return head === 'diffusion_models' || head === 'loras' ? rel.slice(at + 1) : rel;
}

export async function renderAgent(host: HTMLElement, ctx: PageContext = { query: {} }): Promise<void> {
  clear(host);
  let sessions: AgentSession[] = [];
  let currentSession: AgentSession | null = null;
  let currentRun: AgentRun | null = null;
  /** Run id of the in-flight run started / resumed in this view: stop button cancels by it
   *  (currentRun stays null until the SSE final frame arrives, so cancel cannot rely on it). */
  let activeRunId = "";
  let stopStream: (() => void) | null = null;
  let skillRows: SkillRow[] = [];
  /** Run-in-progress bit: the button in the bottom bar switches between start / stop shapes based on this. */
  let runActive = false;
  /** 运行中插话（P4）：已排未注入的计数（发送成功 +1，观察到注入 -1；终态 / 切会话归零）。 */
  let steerPending = 0;
  /** Recent list state: whether expanded to all + the list and "show more" button (both built inside the empty state). */
  let recentAll = false;
  let recentList: HTMLElement | null = null;
  let recentMore: HTMLElement | null = null;
  /** The initial-page recent list shows this many rows by default; "show more" expands all. */
  const RECENT_SHOW = 3;

  /* ---------- Skeleton: tab bar (open sessions as tabs) + single column ---------- */
  const root = el("div", { class: "ns-agent" });
  const main = el("div", { class: "ns-agent-main" });
  const tabBar = el("div", { class: "ns-agent-tabs" });
  root.append(main);
  main.append(tabBar);
  host.appendChild(root);
  /** Open tabs: session ids, or null = the fresh「新会话」tab; activeTab = -1 = initial view. */
  const openTabs: Array<string | null> = [];
  let activeTab = -1;

  const goalBox = el("textarea", {
    class: "input textarea",
    attrs: { rows: "3", placeholder: t("给 agent 一个自然语言目标…（@ 提文件 · ↑↓ 翻历史）") },
  }) as HTMLTextAreaElement;
  /** kilo 式 composer 底栏：胶囊行（技能 / 模型 / 思考档）+ 右下角单枚发起 / 停止钮。
   *  技能胶囊（运行级绑定）：与生成页胶囊同一副浮层；数据源与技能页同一份；
   * 头一项「技能」= 不绑定（不摆「无技能」：读起来像没有技能可选）。 */
  /* 底栏三枚胶囊走 chipPanel 浮层（Kilo 式悬浮切换要整行都是浮层；原生 select 程序化开不了）。
     清单异步到（技能 / 模型）：setItems 重铺，现值还在就留着；disabled 跟运行态走。 */
  function agentListChip(label: string): {
    el: HTMLElement;
    setItems: (items: { value: string; label: string; disabled?: boolean }[]) => void;
    getValue: () => string;
    setValue: (v: string) => void;
    setDisabled: (v: boolean) => void;
  } {
    let items: { value: string; label: string; disabled?: boolean }[] = [];
    let cur = "";
    const body = el("div", { class: "ns-chip-list-wrap" }, [el("div", { class: "ns-chip-list" })]);
    const chip = chipPanel({ label, panelClass: "ns-chip-list-panel-auto", body, onPanelOpen: () => fill() });
    function fill(): void {
      const list = body.querySelector(".ns-chip-list") as HTMLElement;
      list.replaceChildren(...items.map((it) => {
        const row = el("button", {
          class: `ns-chip-list-row${it.value === cur ? " is-on" : ""}`,
          attrs: { type: "button", title: it.label },
          text: it.label,
        }) as HTMLButtonElement;
        row.disabled = !!it.disabled;
        row.addEventListener("click", () => { chip.close(); setValue(it.value); });
        return row;
      }));
      chip.setValue(items.find((it) => it.value === cur)?.label ?? "");
    }
    function setValue(v: string): void {
      cur = items.some((it) => it.value === v) ? v : "";
      fill();
    }
    return {
      el: chip.el,
      setItems: (next) => { items = next; setValue(cur); },
      getValue: () => cur,
      setValue,
      setDisabled: (v) => {
        const btn = chip.el.querySelector(".ns-chip-btn") as HTMLButtonElement | null;
        if (btn) btn.disabled = v;
      },
    };
  }
  const skillChip = agentListChip(t("技能"));
  skillChip.setItems([{ value: "", label: t("技能") }]);
  /** 模型胶囊（运行级覆盖）：列表从端点取；取不到只给「跟配置」与已配置那一发。 */
  const modelChip = agentListChip(t("模型"));
  modelChip.setItems([{ value: "", label: t("跟配置") }]);
  /** 思考档胶囊（运行级推理强度）：与设置页同一份名单；空 = 不送这一位。 */
  const reasoningChip = agentListChip(t("思考"));
  reasoningChip.setItems(LLM_REASONING_OPTIONS.map((o) => ({ value: o.value, label: o.label })));
  /** 绑定槽胶囊：当前运行带绑定就显示「绑定技能: 标题」；未绑定收掉。 */
  const skillBound = el("span", { class: "ns-agent-chip ns-agent-skill-chip", attrs: { hidden: "" } });
  /** 计划模式开关（composer 底栏胶囊）：缺省关；开启的运行进规划相。 */
  let planModeOn = false;
  const planToggle = el("button", {
    class: "ns-agent-chip ns-agent-plan-toggle",
    attrs: { type: "button", title: t("先出计划：运行进规划相，产出步骤清单后暂停等批准") },
    text: t("先出计划"),
  });
  planToggle.addEventListener("click", () => {
    planModeOn = !planModeOn;
    planToggle.classList.toggle("is-on", planModeOn);
  });
  /** 单一转录流（kilo 式）：对话历史与运行步骤同一条流，历史不再另铺只读小盒。 */
  const stream = el("div", { class: "ns-agent-steps" });
  const statusChip = el("span", { class: "ns-agent-chip ns-hidden", text: t("空闲") });
  /** @ 提及入口（与手打 @ 同一条路）：光标位插一枚 @ 并走 input 事件开浮层。 */
  const atBtn = el("button", {
    class: "ns-agent-at", attrs: { type: "button", title: t("@ 提文件") }, text: "@",
  }) as HTMLButtonElement;
  atBtn.addEventListener("click", () => {
    goalBox.focus();
    const caret = goalBox.selectionStart ?? goalBox.value.length;
    // 光标处已经是 @ 词元（连点不叠 @@）：光标摆到词元尾就够，浮层照开
    const token = mentionTokenAt(goalBox.value, caret);
    if (token === null) {
      goalBox.value = `${goalBox.value.slice(0, caret)}@${goalBox.value.slice(caret)}`;
      goalBox.setSelectionRange(caret + 1, caret + 1);
    } else {
      goalBox.setSelectionRange(token[1], token[1]);
    }
    goalBox.dispatchEvent(new Event("input", { bubbles: true }));
  });
  /** 单枚发起 / 停止钮（kilo 式 send→stop）：同一枚槽 —— 空闲 = 发起（send 形），
   *  运行中 = 停止（方块形）；钉右下角。 */
  const runBtn = el("button", { class: "btn btn-primary" }) as HTMLButtonElement;
  setIconLabel(runBtn, "send", t("发起"));
  runBtn.addEventListener("click", () => {
    if (runActive) void cancelRun();
    else void startRun();
  });
  /** 运行中插话钮（P4，Kilo 式）：与停止钮分开（停止钮不动），仅运行中可见。
   *  排队不抢占 —— 当前步做完才收到；成功清空输入框。 */
  const steerBtn = el("button", {
    class: "btn btn-ghost ns-agent-steer",
    text: t("插话"),
    attrs: { type: "button", title: t("运行中插话：排队不抢占，当前步做完才收到") },
    on: { click: () => void sendSteer() },
  }) as HTMLButtonElement;
  setIconLabel(steerBtn, "send", t("插话"));
  steerBtn.hidden = true;
  const runBar = el("div", { class: "ns-agent-runbar" }, [
    atBtn, skillChip.el, modelChip.el, reasoningChip.el, skillBound, planToggle,
  ]);
  // 状态 chip 挂进底栏（runBtn 前）：setStatus 一直在写它，缺这一挂它就是悬空节点 ——
  // 运行中 / 已完成那枚状态徽标上不了屏（浏览器 smoke 抓到）。
  // 插话钮在状态 chip 与停止钮之间（单列，不与停止钮同槽）。
  runBar.append(statusChip, steerBtn, runBtn);
  /** @ 提及浮层：自输入盒上缘向上弹（kilo 式菜单浮层，不占流）；开时铺行、关时收掉。 */
  const mentionBox = el("div", { class: "ns-agent-mention", attrs: { hidden: "" } });
  /** kilo 式输入框：textarea 与底栏（胶囊 + 单枚钮）同住一个带边框的盒；
   *  盒自己吃边框与焦点环，里面的 textarea 无边框透明。 */
  /** @ 提及的缩略图条：进入目标的文件摆缩略图不摆名字（名字进 title），× 摘掉连词元一起收。 */
  const mentionStrip = el("div", { class: "ns-agent-mention-strip", attrs: { hidden: "" } });
  /** 排队待注入计数（kilo 式）：输入框上方摆「N 条排队中」；注入后消失（0 收掉不摆）。 */
  const steerPendingEl = el("div", { class: "ns-agent-steer-pending", attrs: { hidden: "" } });
  const inputShell = el("div", { class: "ns-agent-input-shell" }, [steerPendingEl, goalBox, mentionStrip, mentionBox, runBar]);
  const composer = el("div", { class: "ns-agent-composer" }, [inputShell]);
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
    // 初始页内容整体居中（一块居中、块内各自左对齐）：内容收进一个内块，内块自居中。
    const inner = el("div", { class: "ns-agent-empty-inner" });
    emptyState.appendChild(inner);
    inner.appendChild(el("div", { class: "ns-agent-empty-title", text: t("Agent 循环") }));
    inner.appendChild(el("div", {
      class: "ns-agent-empty-sub",
      text: t("目标驱动自主循环：LLM 规划 · 引擎出图出片 · 看结果迭代"),
    }));
    const chips = el("div", { class: "ns-agent-empty-chips" });
    for (const goal of EMPTY_GOALS) {
      const chip = el("button", { class: "ns-agent-empty-chip", attrs: { type: "button" }, text: goal });
      chip.addEventListener("click", () => { goalBox.value = goal; goalBox.focus(); });
      chips.appendChild(chip);
    }
    inner.appendChild(chips);
    const status = el("div", { class: "ns-agent-empty-status" });
    inner.appendChild(status);
    void loadEmptyStatus(status);
    // Recent list (kilo-style centered entry point): a few rows by default, "show more" expands all;
    // clicking a row opens that session, hover to delete.
    inner.appendChild(el("div", { class: "ns-agent-recent-head" }, [
      el("span", { class: "ns-agent-recent-title", text: t("最近") }),
    ]));
    recentList = el("div", { class: "ns-agent-recent" });
    inner.appendChild(recentList);
    recentMore = el("button", { class: "btn btn-ghost ns-agent-recent-more", text: t("显示更多") });
    recentMore.addEventListener("click", () => { recentAll = !recentAll; renderRecent(); });
    inner.appendChild(recentMore);
    renderRecent();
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

  /* ---------- 最近清单（初始页居中） ---------- */

  /** 最近会话清单：默认几条，「显示更多」全开并把钮翻成「收起」。 */
  function renderRecent(): void {
    if (recentList === null || recentMore === null) return;
    clear(recentList);
    const shown = recentAll ? sessions : sessions.slice(0, RECENT_SHOW);
    if (shown.length === 0) {
      recentList.appendChild(el("div", { class: "ns-agent-empty", text: t("还没有会话") }));
    }
    for (const session of shown) {
      const row = el("button", {
        class: `ns-agent-session${currentSession?.id === session.id ? " is-on" : ""}`,
        attrs: { type: "button" },
      }, [
        el("span", { class: "ns-agent-session-title", text: sessionLabel(session.title) }),
        el("span", { class: "ns-agent-session-meta", text: `${session.run_count} run · ${agoOf(session)}` }),
      ]);
      row.addEventListener("click", () => void selectSession(session.id));
      /** 会话行上的删除钮：hover 才出现（kilo 式列表行动作）；点击吞掉传播不触选中。 */
      const del = el("span", {
        class: "ns-agent-session-del",
        attrs: { role: "button", tabindex: "0", title: t("删除会话") },
      });
      del.appendChild(icon("trash", 12));
      del.addEventListener("click", (event) => {
        event.stopPropagation();
        void deleteSession(session.id);
      });
      del.addEventListener("keydown", (event) => {
        if (event.key !== "Enter" && event.key !== " ") return;
        event.preventDefault();
        event.stopPropagation();
        void deleteSession(session.id);
      });
      row.appendChild(del);
      recentList.appendChild(row);
    }
    recentMore.hidden = sessions.length <= RECENT_SHOW;
    recentMore.textContent = recentAll ? t("收起") : t("显示更多");
  }

  /** 会话行上那句「多久前」：吃记录自带的 updated 时间（与词表页 agoText 同口径）。 */
  function agoOf(session: AgentSession): string {
    const ms = Date.parse(String(session.updated ?? ""));
    return Number.isFinite(ms) ? agoText(Math.floor(ms / 1000)) : "";
  }

  /* ---------- 页签（会话开成 tab：切换不丢其余页签的会话） ---------- */

  /** 页签条：一枚页签一个会话（空页签 = 新建）；点切换、× 关（会话留在最近清单）。 */
  function renderTabs(): void {
    clear(tabBar);
    openTabs.forEach((entry, index) => {
      const session = entry === null ? null : sessions.find((row) => row.id === entry) ?? null;
      const label = entry === null ? t("新会话")
        : session === null ? entry : sessionLabel(session.title);
      const tab = el("button", {
        class: `ns-agent-tab${index === activeTab ? " is-on" : ""}`,
        attrs: { type: "button", title: label },
      }, [el("span", { class: "ns-agent-tab-label", text: label })]);
      tab.addEventListener("click", () => void activateTab(index));
      const close = el("span", {
        class: "ns-agent-tab-close",
        attrs: { role: "button", tabindex: "0", title: t("关掉页签（会话留在最近清单）") },
      });
      close.appendChild(icon("cross", 10));
      close.addEventListener("click", (event) => {
        event.stopPropagation();
        closeTab(index);
      });
      close.addEventListener("keydown", (event) => {
        if (event.key !== "Enter" && event.key !== " ") return;
        event.preventDefault();
        event.stopPropagation();
        closeTab(index);
      });
      tab.appendChild(close);
      tabBar.appendChild(tab);
    });
    // 加号：页签末尾一枚「新建会话」（底栏那枚取消，入口只这一处）。
    const add = el("button", { class: "ns-agent-tab-add", attrs: { type: "button", title: t("新建会话") } });
    add.appendChild(icon("plus", 12));
    add.addEventListener("click", openBlankTab);
    tabBar.appendChild(add);
  }

  /** 切到某页签：会话页签读会话铺流，新会话页签回空态视图。 */
  function activateTab(index: number): void {
    activeTab = index;
    renderTabs();
    const entry = openTabs[index] ?? null;
    if (entry === null) resetViewBlank();
    else void selectSession(entry);
  }

  /** 新建会话入口（条末加号）：补一枚「新会话」页签并切过去 —— 看得见反应。 */
  function openBlankTab(): void {
    openTabs.push(null);
    activeTab = openTabs.length - 1;
    renderTabs();
    resetViewBlank();
  }

  /** 页签选中某会话：active 是新会话签就原地转正，否则补一枚。 */
  function ensureTab(id: string): void {
    const hit = openTabs.indexOf(id);
    if (hit >= 0) {
      activeTab = hit;
    } else if (activeTab >= 0 && openTabs[activeTab] === null) {
      openTabs[activeTab] = id;
    } else {
      openTabs.push(id);
      activeTab = openTabs.length - 1;
    }
    renderTabs();
  }

  /** 关页签：active 是它 → 邻签（邻签是新会话签则回空态视图）；全关光回空态。 */
  function closeTab(index: number): void {
    openTabs.splice(index, 1);
    if (openTabs.length === 0) {
      activeTab = -1;
      renderTabs();
      resetViewBlank();
      return;
    }
    if (activeTab === index) {
      activeTab = Math.min(index, openTabs.length - 1);
      renderTabs();
      const entry = openTabs[activeTab] ?? null;
      if (entry === null) resetViewBlank();
      else void selectSession(entry);
      return;
    }
    if (activeTab > index) activeTab -= 1;
    renderTabs();
  }

  /** 空页签视图：清流回空闲（最近清单在空态面板里）。 */
  function resetViewBlank(): void {
    currentSession = null;
    currentRun = null;
    activeRunId = "";
    stopStream?.();
    stopStream = null;
    // 清除记住的会话：用户主动开空页签，下次不再自动恢复。
    try { localStorage.removeItem("neo-agent-last-session"); } catch { /* 清不了就算了 */ }
    clear(stream);
    clearLive();
    clearPendingTools();
    showSkill("");
    setRunning(false);
    setStatus(t("空闲"));
    syncEmptyState();
    renderRecent();
  }

  async function refreshSessions(keepSelection = true): Promise<void> {
    try {
      const payload = await agent.sessions();
      sessions = payload.sessions;
      if (keepSelection && currentSession) {
        const hit = sessions.find((row) => row.id === currentSession!.id);
        currentSession = hit ?? currentSession;
      }
      renderTabs();
      renderRecent();
    } catch (exc) {
      const err = exc instanceof EngineError ? exc : null;
      toast(tf("会话清单读不到：{0}", err?.message ?? String(exc)));
    }
  }

  /** 删一条会话（会话行 hover 入口）：删的是当前会话就清视图回空闲；别的只从清单收掉。 */
  async function deleteSession(id: string): Promise<void> {
    try {
      await agent.deleteSession(id);
      // 页签账：删掉的会话从页签收掉；active 正好是它 → 邻签（新会话签回空态视图）。
      const at = openTabs.indexOf(id);
      if (at >= 0) {
        openTabs.splice(at, 1);
        if (activeTab === at) {
          if (openTabs.length === 0) {
            activeTab = -1;
            resetViewBlank();
          } else {
            activeTab = Math.min(at, openTabs.length - 1);
            const entry = openTabs[activeTab] ?? null;
            if (entry === null) resetViewBlank();
            else void selectSession(entry);
          }
        } else if (activeTab > at) activeTab -= 1;
      }
      renderTabs();
      await refreshSessions(false);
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
    runActive = running;
    // 运行中（P4）：输入框可打字（插话）+ 插话钮单列可见；空闲态照旧（新目标）。
    // 纯逻辑在 lib/agent-view.ts（steerUiState），这里只落 DOM。
    const steer = steerUiState(running);
    goalBox.disabled = !steer.inputEnabled;
    steerBtn.hidden = !steer.steerVisible;
    atBtn.disabled = running;
    skillChip.setDisabled(running);
    modelChip.setDisabled(running);
    reasoningChip.setDisabled(running);
    (planToggle as HTMLButtonElement).disabled = running;
    setIconLabel(runBtn, running ? "stop" : "send", running ? t("停止") : t("发起"));
    updateSteerPending();
  }

  /** 排队待注入计数上屏：>0 摆「N 条排队中」；0 收掉（不摆「0 条」）。 */
  function updateSteerPending(): void {
    const label = pendingLabel(steerPending);
    steerPendingEl.textContent = label;
    steerPendingEl.hidden = label === "";
  }

  /** 运行中插话（P4）：读输入框 → 排队路由；成功清空输入（含 @ 提及条）；
   *  失败码分支 toast 原码上屏（队满 / 不在飞等，不粉饰）。 */
  async function sendSteer(): Promise<void> {
    const runId = activeRunId || currentRun?.run_id || "";
    const text = goalBox.value.trim();
    if (!runId || !text) return;
    try {
      await agent.steerRunMessage(runId, text);
      goalBox.value = "";
      mentionedIds.length = 0;
      renderMentionStrip();
      steerPending += 1;
      updateSteerPending();
    } catch (exc) {
      const err = exc instanceof EngineError ? exc : null;
      toast(steerErrorText(err?.code ?? "unknown"));
    }
  }

  /* ---------- 底栏胶囊数据源（运行级覆盖）：技能 / 模型 / 思考档 ---------- */

  /** 胶囊数据源：技能与技能页同一份；模型列表从端点取（取不到只给已配置那一发）；
   *  思考档缺省跟配置档。读不到哪条就哪条留缺省项 —— 不堆错误噪音。 */
  async function loadComposerSources(): Promise<void> {
    try {
      skillRows = (await studio.skillsList()).skills;
    } catch {
      skillRows = [];
    }
    renderSkillOptions();
    let cfgModel = "";
    let cfgReasoning = "";
    try {
      const cfg = await studio.llmConfig();
      cfgModel = String(cfg.model ?? "");
      cfgReasoning = String(cfg.reasoning_effort ?? "");
    } catch { /* 配置读不到：模型留「跟配置」、思考档留不送 */ }
    let rows: LlmModelRow[] = [];
    try {
      rows = (await studio.llmModels()).models;
    } catch { /* 端点列表取不到：只给已配置那一发 */ }
    renderModelOptions(cfgModel, rows);
    reasoningChip.setValue(cfgReasoning);
  }

  /** 技能胶囊重铺：头一项「技能」（value 空 = 不绑定），其余走 skillOptions 同一份分组形
   *  （隐藏三类不进；分组标题锁住选不中）。 */
  function renderSkillOptions(): void {
    const items: { value: string; label: string; disabled?: boolean }[] = [{ value: "", label: t("技能") }];
    for (const option of skillOptions(skillRows)) {
      items.push({ value: option.value, label: option.label, disabled: option.disabled });
    }
    skillChip.setItems(items);
  }

  /** 模型胶囊重铺：头一项「跟配置」（value 空 = 运行不带 model 位），其余走 llmModelOptions
   *  同一份文案（已加载排前）；缺省选中配置里那一发。 */
  function renderModelOptions(current: string, rows: LlmModelRow[]): void {
    const items = [{ value: "", label: t("跟配置") }];
    for (const option of llmModelOptions(current, rows)) {
      items.push({ value: option.value, label: option.label });
    }
    modelChip.setItems(items);
    const pick = modelChip.getValue() || current;
    modelChip.setValue(pick);
  }

  /** 绑定技能胶囊：当前运行带绑定就显示「绑定技能: 标题」（池里认不出的 id 原样上屏）；
   *  未绑定收掉。只摆标签，不铺正文。 */
  function showSkill(skillId: string): void {
    const label = skillChipLabel(skillId, skillRows);
    skillBound.textContent = label;
    skillBound.hidden = !label;
  }

  /* ---------- 输入框增强：@ 文件提及 + ↑↓ 全局历史召回 ---------- */

  /** 全局目标历史（新在前）：↑↓ 召回从这里取；首召才加载一次，读不到就空召回不堆噪音。 */
  let goalHistoryRows: string[] = [];
  let historyLoaded = false;
  let historyIndex = -1;

  async function loadGoalHistory(): Promise<void> {
    historyLoaded = true;
    try {
      goalHistoryRows = (await agent.goalHistory(100)).history;
    } catch {
      goalHistoryRows = [];
    }
  }

  /** 召回：dir=1 往旧（↑）、dir=-1 往新（↓）；退过最新一条清空输入退出召回态。
   *  光标在头位才触发（编辑器式历史召回口径）；手打编辑退出召回态。 */
  async function recallHistory(dir: 1 | -1): Promise<void> {
    if (!historyLoaded) await loadGoalHistory();
    if (goalHistoryRows.length === 0) return;
    historyIndex = dir === 1
      ? (historyIndex < 0 ? 0 : Math.min(historyIndex + 1, goalHistoryRows.length - 1))
      : historyIndex - 1;
    if (historyIndex < 0) {
      historyIndex = -1;
      goalBox.value = "";
      return;
    }
    goalBox.value = goalHistoryRows[historyIndex];
    const end = goalBox.value.length;
    goalBox.setSelectionRange(end, end);
  }

  /** @ 提及：文件名单（素材库两 tab 聚合、懒加载、新在前、封顶 100 条）。
   *  `mediaKind` 空 `kind` 只回计数不带条目 —— 要条目得按类型逐档取（四档 × 两 tab）。 */
  let mentionRows: MediaAsset[] = [];
  let mentionFiltered: MediaAsset[] = [];
  /** 铺出去的那一份（分组截顶后的平表）：键盘选行与点行都认它的下标。 */
  let mentionRendered: MediaAsset[] = [];
  let mentionIndex = 0;
  let mentionLoading = false;
  /** 名单上次加载时刻：过 30 秒窗口（与两端清单 TTL 同口气）重读一次。 */
  let mentionLoadedAt = 0;
  let mentionRange: [number, number] | null = null;
  /** 这一发运行带上的 @ 提及素材 id 表（去重；发起成功后清空）。 */
  const mentionedIds: string[] = [];

  /** 名单：媒体三档吃交错封顶（一屏前排每类都有）；提示词库 / 模型库联动位全量进 ——
   *  组默认收着，行不铺就不渲染，全量不贵；交错封顶会把联动位挤得「明显不全」。 */
  async function loadMentionRows(): Promise<void> {
    const merged: MediaAsset[] = [];
    for (const tab of ["material", "output"] as const) {
      for (const kind of MENTION_PICK_KINDS) {
        if (kind === "prompt" || kind === "model") continue;   // 联动位不走媒体口
        try {
          // 400 = 宿主归类扫描上限：limit 摆小名单漏后排条目（chip 找不到行只摆名字）
          const items = (await studio.mediaKind({ tab, kind, limit: 400 })).items;
          merged.push(...items.filter(isLocalAsset));
        } catch { /* 一档读不到就空那一档 */ }
      }
    }
    // Prompt library / model library linkage slots: full-volume进账 (groups default to collapsed, rows aren't rendered unless expanded,
    // full volume isn't expensive; interleaved capping would squeeze the linkage slots into "obviously incomplete").
    const promptRows: MediaAsset[] = [];
    try {
      const res = await studio.promptsList();
      for (const entry of res.prompts ?? []) {
        // If there's a cover, lay out a thumbnail (same source caliber as the vocabulary page card); if not, fall back to the type-letter placeholder
        const cover = cardCoverSrc(entry);
        promptRows.push({
          id: `prompt/${entry.name}`, basename: entry.name, kind: "prompt", name: entry.name,
          ...(cover !== "" ? { url: cover, thumb_ok: true } : {}),
        } as MediaAsset);
      }
    } catch { /* If the prompt library can't be read, leave that section empty */ }
    const modelRows: MediaAsset[] = [];
    try {
      // The model-library linkage slot consumes specific weights from the host manifest (pick down to the model, not the family): only accept those whose signature is recognized and supported
      // (family_source=engine); unrecognized ones fall to uncategorized, and mentioning them can't pin the generation model slot.
      const res = await engine.modelsLibrary(true);
      for (const row of res.models ?? []) {
        if (row.family_source !== "engine" || !row.supported) continue;
        const rel = String(row.rel ?? "");
        if (rel === "") continue;
        modelRows.push({
          id: `model/${rel}`, basename: String(row.name ?? rel), kind: "model", name: rel,
          role: String(row.role ?? ""), family: String(row.family ?? ""),
        } as unknown as MediaAsset);
      }
    } catch { /* If the model library can't be read, leave that section empty */ }
    merged.sort((a, b) => (b.modified ?? 0) - (a.modified ?? 0));
    // Interleave by type then cap: the default view has front rows for every kind, so one kind can't eat it all; linkage slots are appended in full after that.
    mentionRows = [
      ...interleaveByKind(merged, MENTION_PICK_KINDS).slice(0, MENTION_ROWS_CAP),
      ...promptRows,
      ...modelRows,
    ];
    mentionLoadedAt = Date.now();
    renderMentionStrip();
  }

  /** 认光标处的 @ 词元（纯逻辑在 lib/agent-mention）。 */
  function mentionToken(): [number, number, string] | null {
    return mentionTokenAt(goalBox.value, goalBox.selectionStart ?? 0);
  }

  /** 类型档与展开组（浮层浏览态）：类型空 = 全部；组空 = 全收着（点组头才展开）。 */
  let mentionType = "";
  let mentionDir = "";

  /** 文件名单重算：needle × 类型档两档叠筛；组展开在铺的时候才分。 */
  function refreshMention(): void {
    const token = mentionToken();
    if (token === null) return;
    mentionFiltered = scopeRows(mentionRows, token[2], mentionType, "");
    if (mentionIndex >= mentionFiltered.length) mentionIndex = 0;
    renderMention();
  }

  /** 输入 / 光标移动都重算词元：无词元收掉；有词元铺菜单（名单懒加载，只加载一次）。 */
  function updateMention(): void {
    const token = mentionToken();
    if (token === null) {
      closeMention();
      return;
    }
    mentionRange = [token[0], token[1]];
    if (mentionRows.length === 0 && !mentionLoading) {
      mentionLoading = true;
      void loadMentionRows().then(() => {
        mentionLoading = false;
        updateMention();
      });
    } else if (!mentionLoading && Date.now() - mentionLoadedAt > MENTION_REFRESH_MS) {
      // 名单过窗口就重读（挪文件 / 新下载后浮层照见新的）：读失败落回旧名单不炸
      mentionLoading = true;
      void loadMentionRows().then(() => {
        mentionLoading = false;
        updateMention();
      });
    }
    refreshMention();
    mentionBox.hidden = false;
  }

  /* 视频无静封面时的首帧缩略：浏览器对裸 <video preload=metadata> 不画首帧 = 空格子。
     抓帧进 canvas dataURL（队列面板 thumbFrameCache 同口径）：按 URL 缓存，
     取回前摆字母占位，取回失败保持占位不摆碎图。 */
  const mentionFrameCache = new Map<string, string>();
  const mentionFramePending = new Map<string, Promise<string>>();
  function grabVideoFrame(url: string): Promise<string> {
    const hit = mentionFramePending.get(url);
    if (hit !== undefined) return hit;
    const p = new Promise<string>((resolve, reject) => {
      const vid = document.createElement("video");
      vid.muted = true;
      vid.preload = "auto";
      vid.src = url;
      vid.onloadeddata = () => { vid.currentTime = Math.min(0.1, (vid.duration || 0.2) / 2); };
      vid.onseeked = () => {
        try {
          const canvas = document.createElement("canvas");
          canvas.width = 96;
          canvas.height = 96;
          const ctx = canvas.getContext("2d");
          if (!ctx) { reject(new Error("no-ctx")); return; }
          const vw = vid.videoWidth || 1;
          const vh = vid.videoHeight || 1;
          const side = Math.min(vw, vh);
          ctx.drawImage(vid, (vw - side) / 2, (vh - side) / 2, side, side, 0, 0, 96, 96);
          resolve(canvas.toDataURL("image/png"));
        } catch (exc) {
          reject(exc instanceof Error ? exc : new Error(String(exc)));
        }
      };
      vid.onerror = () => reject(new Error("video-error"));
    });
    mentionFramePending.set(url, p);
    return p;
  }
  function videoThumbEl(url: string): HTMLElement {
    const cached = url !== "" ? mentionFrameCache.get(url) : undefined;
    // 取回前空格子（同尺寸对齐用，不摆假字母 clip）；失败保持空格子不摆碎图。
    const box = el("span", { class: "ns-agent-mention-thumb" }, cached !== undefined
      ? [el("img", { attrs: { src: cached, alt: "" } })] : []);
    if (url !== "" && cached === undefined) {
      grabVideoFrame(url).then((data) => {
        mentionFrameCache.set(url, data);
        clear(box);
        box.appendChild(el("img", { attrs: { src: data, alt: "" } }));
      }).catch(() => undefined);
    }
    return box;
  }

  /** 浮层 = kilo 式菜单：类型顶排 →（收窄时）返回行 → 目录行 → 文件行 → 底「浏览文件…」入口。 */
  function renderMention(): void {
    clear(mentionBox);

    // 类型顶排：全部 / 图像 / 视频 / 音频 —— 点一下收窄，亮的是当前档。
    const filterRow = el("div", { class: "ns-agent-mention-filter" });
    for (const type of MENTION_TYPE_FILTERS) {
      const label = type === "" ? t("全部")
        : type === "image" ? t("图像")
          : type === "video" ? t("视频")
            : type === "prompt" ? t("提示词")
              : type === "model" ? t("模型")
                : t("音频");
      const chip = el("button", {
        class: `ns-agent-mention-filter-chip${type === mentionType ? " is-on" : ""}`,
        attrs: { type: "button", "data-type": type },
        text: label,
      });
      filterRow.appendChild(chip);
    }
    mentionBox.appendChild(filterRow);

    // 文件行分组跟模型库页同逻辑：模型行按家族聚（组头 = 家族名 + 计数），
    // 提示词行聚成一档（提示词库），媒体行照目录段；组默认收着，点组头才展开。
    if (mentionFiltered.length === 0) {
      mentionBox.appendChild(el("div", { class: "ns-agent-mention-empty", text: t("没有可用文件") }));
    }
    mentionRendered = [];
    const groupKeyOf = (row: MediaAsset): string => {
      if (row.kind === "model") return String((row as unknown as Record<string, unknown>).family ?? "") || directoryOf(row) || "/";
      if (row.kind === "prompt") return "prompt";
      return directoryOf(row) || "/";
    };
    const groups = new Map<string, MediaAsset[]>();
    const ranks = new Map<string, number>();
    for (const row of mentionFiltered) {
      const dir = groupKeyOf(row);
      const list = groups.get(dir);
      if (list !== undefined) list.push(row);
      else {
        groups.set(dir, [row]);
        // 阅读顺序：素材库 → 提示词库 → 模型库（家族组）→ 其余保持首现顺序
        ranks.set(dir, dir === "gallery" ? 0 : dir === "prompt" ? 1 : row.kind === "model" ? 2 : 3);
      }
    }
    const groupLabel = (dir: string): string =>
      dir === "gallery" ? t("素材库") : dir === "prompt" ? t("提示词库") : dir;
    const groupOrder = [...groups.keys()].sort((a, b) => (ranks.get(a) ?? 3) - (ranks.get(b) ?? 3));
    for (const dir of groupOrder) {
      const rows = groups.get(dir) ?? [];
      // 组头图标跟内容走：模型家族 cube、提示词 list、素材库 image、其余目录 folder
      const icon0 = rows[0] === undefined ? "folder"
        : rows[0].kind === "model" ? "cube"
          : rows[0].kind === "prompt" ? "list"
            : dir === "gallery" ? "image" : "folder";
      mentionBox.appendChild(el("div", { class: "ns-agent-mention-dir", attrs: { "data-dir": dir } }, [
        el("span", { class: "ns-agent-mention-dir-name" }, [
          icon(icon0, 12),
          document.createTextNode(` ${groupLabel(dir)}`),
        ]),
        el("span", { class: "ns-agent-mention-dir-count", text: String(rows.length) }),
      ]));
      if (mentionDir !== dir) continue;
      // 同角色一般聚在同一个子目录里（自动判断，不保证每个用户都这么做；不同角色
      // 不会混在一起，所以按角色各判各的首段，不跨角色混判）。
      const roleOf = (r: MediaAsset): string => String((r as unknown as Record<string, unknown>).role ?? "");
      const headsByRole = new Map<string, string>();
      for (const role of [...new Set(rows.map(roleOf))]) {
        const rels = rows.filter((r) => roleOf(r) === role).map((r) => stripFixedHead(String(r.name ?? "")));
        const heads = [...new Set(rels.map((s) => s.split("/")[0] ?? ""))];
        headsByRole.set(role, heads.length === 1 && heads[0] !== "" && rels.every((s) => s.includes("/"))
          ? heads[0] : "");
      }
      for (const row of rows) {
        const index = mentionRendered.length;
        mentionRendered.push(row);
        const preview = mentionPreview(row);
        // 预览位：图铺缩略图、视频抓首帧；铺不了就不铺（假字母 clip 没意义）。
        const thumb = preview.tag === "img"
          ? thumbImgEl(preview.src, String(row.src ?? preview.src))
          : preview.tag === "video"
            ? videoThumbEl(preview.src)
            : null;
        const item = el("div", {
          class: `ns-agent-mention-row${index === mentionIndex ? " is-on" : ""}`,
          attrs: { role: "button", "data-index": String(index) },
        }, [
          ...(thumb === null ? [] : [thumb]),
          // 来路跟名字放左边一起摆：模型行去固定首段（diffusion_models / loras 每条都带，
          // 重复摆没信息），媒体行目录段+名字
          el("span", {
            class: "ns-agent-mention-name",
            text: row.kind === "model"
              ? (() => {
                const rel = stripFixedHead(String(row.name ?? ""));
                const head = headsByRole.get(roleOf(row)) ?? "";
                return head === "" ? rel : rel.slice(head.length + 1);
              })()
              : `${directoryOf(row)}/${row.basename}`,
          }),
          // 角色位：lora / dit / te 一类一眼分得出（提及进哪个槽位靠它）
          ...(row.kind === "model" && String((row as unknown as Record<string, unknown>).role ?? "") !== ""
            ? [el("span", {
              class: "ns-agent-mention-role",
              text: String((row as unknown as Record<string, unknown>).role ?? ""),
            })] : []),
        ]);
        item.addEventListener("mouseenter", () => {
          mentionIndex = index;
          renderMention();
        });
        mentionBox.appendChild(item);
      }
    }

    // 底入口一：浏览素材库… —— 开挑素材浮层（不跳页）；取用写回输入框并记 id。
    const foot = el("div", { class: "ns-agent-mention-foot", attrs: { "data-act": "library" } });
    const footName = el("span", { class: "ns-agent-mention-foot-name" });
    footName.appendChild(icon("folder", 12));
    footName.appendChild(document.createTextNode(` ${t("浏览素材库…")}`));
    foot.appendChild(footName);
    foot.appendChild(el("span", { class: "ns-agent-mention-foot-desc", text: t("浮层里挑素材") }));
    mentionBox.appendChild(foot);
    // 底入口二（仅桌面端）：浏览本地文件… —— 系统文件对话框；浏览器直连没有壳，不铺。
    if (tauriCore() !== null) {
      const local = el("div", { class: "ns-agent-mention-foot", attrs: { "data-act": "local" } });
      const localName = el("span", { class: "ns-agent-mention-foot-name" });
      localName.appendChild(icon("folder", 12));
      localName.appendChild(document.createTextNode(` ${t("浏览本地文件…")}`));
      local.appendChild(localName);
      local.appendChild(el("span", { class: "ns-agent-mention-foot-desc", text: t("桌面端系统对话框") }));
      mentionBox.appendChild(local);
    }
  }

  /** 取用的文件写回输入框：有 @ 词元就替换词元（不在它头上再叠一个 @）；否则插光标位。 */
  function insertMention(id: string, name: string, range: [number, number] | null): void {
    if (!id || !name) return;
    if (!mentionedIds.includes(id)) mentionedIds.push(id);
    let caret = range !== null ? range[0] : (goalBox.selectionStart ?? goalBox.value.length);
    let end = range !== null ? range[1] : caret;
    const value = goalBox.value;
    goalBox.value = `${value.slice(0, caret)}@${name} ${value.slice(end)}`;
    caret += name.length + 2;
    goalBox.setSelectionRange(caret, caret);
    renderMentionStrip();
  }

  /** 缩略图 img：thumb 链失败落原文件再试一次，再失败收起 img（名字位照摆，不摆破图）。 */
  function thumbImgEl(src: string, fallback: string): HTMLImageElement {
    const img = el("img", { class: "ns-agent-mention-thumb", attrs: { src, alt: "" } }) as HTMLImageElement;
    img.addEventListener("error", () => {
      if (img.dataset.probed === undefined) {
        img.dataset.probed = "1";
        img.src = fallback;
        return;
      }
      img.style.display = "none";
    }, { once: false });
    return img;
  }

  /** chip 行解析缓存：名单外（cap 排不进）的提及按 id 现查单行元数据 —— id 已知，
   *  缺的只是 token 化直链与排版位；翻整棵根目录找一行是浪费。 */
  const stripResolved = new Map<string, MediaAsset>();
  let stripResolving = false;

  function resolveStripRows(): void {
    const missing = mentionedIds.filter((id) =>
      !stripResolved.has(id) && !mentionRows.some((item) => item.id === id));
    if (missing.length === 0 || stripResolving) return;
    stripResolving = true;
    void Promise.all(missing.map(async (id) => {
      try {
        const hit = await studio.mediaRow(id);
        if (hit !== null && typeof hit === 'object') stripResolved.set(id, hit);
      } catch { /* 解析不出就只摆名字 */ }
    })).then(() => {
      stripResolving = false;
      renderMentionStrip();
    });
  }

  /** 提及缩略图条：mentionedIds 摆缩略图不摆名字（名字进 title）；× 摘掉 id 连词元一起收。 */
  function renderMentionStrip(): void {
    clear(mentionStrip);
    if (mentionedIds.length === 0) {
      mentionStrip.hidden = true;
      return;
    }
    mentionStrip.hidden = false;
    resolveStripRows();
    for (const id of mentionedIds) {
      const row = mentionRows.find((item) => item.id === id) ?? stripResolved.get(id);
      const preview = row === undefined ? null : mentionPreview(row);
      // chip = 缩略图一枚；名字不重复摆（目标盒里 @ 词就是名字），进 title。
      // 铺不了缩略图的提及（模型 / 提示词位）不摆 chip：名字在目标盒里看得见。
      if (preview === null || preview.tag === "kind") continue;
      const thumbNode = preview.tag === "img"
        ? thumbImgEl(preview.src, String(row?.src ?? preview.src))
        : videoThumbEl(preview.src);
      // 缩略图点开放大看（灯箱同一条路：图 / 视频本体）
      thumbNode.addEventListener("click", (event) => {
        event.stopPropagation();
        Lightbox.open({
          items: [{
            kind: row?.kind === "video" ? "video" : "image",
            url: String(row?.src ?? preview.src),
            title: row?.basename ?? id,
          }],
          index: 0,
        });
      });
      const chip = el("span", { class: "ns-agent-mention-chip" }, [thumbNode]);
      chip.title = row?.basename ?? id;
      const drop = el("button", {
        class: "ns-agent-mention-chip-x", attrs: { type: "button", title: t("移除") }, text: "×",
      });
      drop.addEventListener("click", () => {
        const at = mentionedIds.indexOf(id);
        if (at >= 0) mentionedIds.splice(at, 1);
        const token = `@${row?.basename ?? ""} `;
        if (row !== undefined) goalBox.value = goalBox.value.replace(token, "");
        renderMentionStrip();
      });
      chip.appendChild(drop);
      mentionStrip.appendChild(chip);
    }
  }

  /** 底入口动作：开挑素材浮层（不跳页）；取用的行写回输入框并记 id。 */
  function openBrowsePicker(): void {
    // 先记 @ 词元位：选完替换词元 —— 插光标位会在 @ 头上再叠一个（@@）。
    let range = mentionRange;
    closeMention();
    void openMaterialPicker({ label: t("浏览素材库…") }).then((rows) => {
      for (const row of rows) {
        insertMention(String(row.id ?? ""), String(row.basename ?? ""), range);
        range = null; // 词元已替掉，后续那几枚走光标位
      }
      goalBox.focus();
    });
  }

  /** 底入口动作（仅桌面端）：系统文件对话框挑一枚本地文件；绝对路径写回作提及（引擎吃磁盘路径）。 */
  function openLocalPicker(): void {
    const core = tauriCore();
    const range = mentionRange;
    closeMention();
    if (core === null) {
      toast(t("浏览本地文件只在桌面端支持"));
      return;
    }
    void shellInvoke(core, "pick_file").then((picked) => {
      const text = String(picked ?? "");
      if (!text) return; // 取消就静默收掉，不写东西
      insertMention(text, text.split(/[\\/]/).pop() ?? text, range);
      goalBox.focus();
    });
  }

  /** 浮层统一走委托：真实按下时事件目标可能落在壳的空隙上（行上的监听接不到），
   *  用 `elementFromPoint` 反查指针底下那一行 —— 类型档 / 目录行 / 文件行都走这一条。 */
  function mentionHit(event: MouseEvent, className: string): Element | null {
    const target = event.target instanceof HTMLElement ? event.target : null;
    const viaTarget = target?.closest(className) ?? null;
    if (viaTarget !== null) return viaTarget;
    const hit = document.elementFromPoint(event.clientX, event.clientY);
    return hit?.closest(className) ?? null;
  }

  mentionBox.addEventListener("mousedown", (event) => {
    if (mentionRange === null) return;
    const chip = mentionHit(event, ".ns-agent-mention-filter-chip");
    if (chip !== null) {
      event.preventDefault();
      mentionType = chip.getAttribute("data-type") ?? "";
      refreshMention();
      return;
    }
    const dir = mentionHit(event, ".ns-agent-mention-dir");
    if (dir !== null) {
      event.preventDefault();
      // 组头：点一下展开 / 再点收着（跟其他 agent 的目录列表同口径）
      const hit = dir.getAttribute("data-dir") ?? "";
      mentionDir = mentionDir === hit ? "" : hit;
      renderMention();
      return;
    }
    const row = mentionHit(event, ".ns-agent-mention-row");
    if (row !== null) {
      event.preventDefault();
      mentionIndex = Number(row.getAttribute("data-index") ?? "-1");
      pickMention();
      return;
    }
    // 底入口走 mousedown（与行同一条路）：click 等不到 —— 按下那一下 blur 就把浮层收掉了。
    const foot = mentionHit(event, ".ns-agent-mention-foot");
    if (foot !== null) {
      event.preventDefault();
      if (foot.getAttribute("data-act") === "local") openLocalPicker();
      else openBrowsePicker();
    }
  });

  /** @ 词元换 `@<basename> ` 并收掉浮层；素材 id 记进这一发的提及表（去重）。 */
  function pickMention(): void {
    const row = mentionRendered[mentionIndex];
    if (row === undefined || mentionRange === null) {
      closeMention();
      return;
    }
    if (!mentionedIds.includes(row.id)) mentionedIds.push(row.id);
    const applied = applyMention(goalBox.value, mentionRange, row);
    goalBox.value = applied.value;
    goalBox.setSelectionRange(applied.caret, applied.caret);
    closeMention();
    goalBox.focus();
    renderMentionStrip();
  }

  function closeMention(): void {
    mentionRange = null;
    mentionIndex = 0;
    mentionFiltered = [];
    mentionType = "";
    mentionDir = "";
    mentionBox.hidden = true;
  }

  /** 键位口径：浮层开着箭头选行、Enter 选、Esc 收；浮层关着光标头位箭头召回历史。 */
  goalBox.addEventListener("keydown", (event) => {
    if (event.key === "ArrowUp" || event.key === "ArrowDown") {
      if (mentionRange !== null) {
        event.preventDefault();
        const last = mentionRendered.length - 1;
        mentionIndex = event.key === "ArrowDown" ? Math.min(mentionIndex + 1, last) : Math.max(mentionIndex - 1, 0);
        renderMention();
        return;
      }
      const atStart = (goalBox.selectionStart ?? 0) === 0 && (goalBox.selectionEnd ?? 0) === 0;
      if (!atStart) return;
      event.preventDefault();
      void recallHistory(event.key === "ArrowUp" ? 1 : -1);
      return;
    }
    if (event.key === "Enter" && mentionRange !== null) {
      event.preventDefault();
      pickMention();
      return;
    }
    if (event.key === "Escape" && mentionRange !== null) {
      event.preventDefault();
      closeMention();
    }
  });
  goalBox.addEventListener("input", () => {
    historyIndex = -1; // 手打编辑退出历史召回态
    updateMention();
  });
  goalBox.addEventListener("keyup", () => { updateMention(); });
  goalBox.addEventListener("blur", () => { closeMention(); });

  /** 流式决策的 live 累积块：逐段替换同一行（正文走 markdown），收尾整段到达时收掉。 */
  let liveEl: HTMLElement | null = null;
  let liveBody: HTMLElement | null = null;
  let liveText = "";
  /** 推理流式块（kilo 式独立一段：脑图标 + 暗色斜体），与决策 live 块分开累积。 */
  let thinkEl: HTMLElement | null = null;
  let thinkBody: HTMLElement | null = null;
  let thinkText = "";

  /** kilo 式一步一小盒：头部（标签 + 摘要 + 折展角标）+ 可收放正文。 */
  const clip = (text: string, limit = 120): string => {
    const chars = [...String(text ?? "")];
    return chars.length <= limit ? chars.join("") : `${chars.slice(0, limit).join("")}…`;
  };

  /** 行头摘要：正文本就全显的行（注记一类的短文本）头不重摆一遍 —— 截断了才摆摘要。 */
  const headSummary = (text: string): string => {
    const chars = [...text];
    return chars.length > 120 ? `${chars.slice(0, 120).join("")}…` : "";
  };

  /** 一行转录。`tone` 是行型色档（tool / decision / finish）：行首图标与标签带型色，
   *  正文保持素色 —— kilo 式靠颜色与图标分型，不靠框。 */
  function card(label: string, summary: string, body: HTMLElement, open: boolean, iconName = "", tone = ""): HTMLElement {
    const box = el("div", { class: `ns-agent-card${open ? " is-open" : ""}${tone !== "" ? ` tone-${tone}` : ""}` });
    const head = el("div", { class: "ns-agent-card-head" });
    if (iconName !== "") {
      head.appendChild(el("span", { class: "ns-agent-card-icon" }, [icon(iconName, 12)]));
    }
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
  function clampedCard(label: string, summary: string, body: HTMLElement, tone = "", iconName = ""): HTMLElement {
    const box = card(label, summary, body, true, iconName, tone);
    const bodyEl = box.querySelector(".ns-agent-card-body") as HTMLElement | null;
    if (bodyEl !== null) bodyEl.classList.add("is-clamped");
    return box;
  }

  /** 决策位小盒：散文 / 收尾形态限高内滚；工具形态默认收的小盒（展开看全参数，不被省略号吞）。 */
  function decisionCard(text: string): HTMLElement {
    const formatted = formatDecision(text);
    if (formatted === null) {
      return clampedCard(t("决策"), headSummary(text), el("span", { class: "ns-md", html: mdToHtml(text) }), "decision", "sparkles");
    }
    if (!formatted.md) {
      return toolCard(formatted.label, clip(formatted.body), formatted.body, []);
    }
    return clampedCard(formatted.label, headSummary(formatted.body),
      el("span", { class: "ns-md", html: mdToHtml(formatted.body) }), "finish", "circle-check");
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
    return card(label, summary, body, false, "terminal", "tool");
  }

  /** 工具结果位：默认收的小盒；头部带名字 + 摘要（码 / 状态 / 产物数）。 */
  function toolResultBox(text: string): HTMLElement {
    const feed = parseToolFeed(text);
    return toolCard(t("结果"), feed ? `${feed.name} · ${feed.summary}` : clip(text), text, toolFeedArtifacts(text));
  }

  /** 计划卡：awaiting 态出步骤清单 + 批准/拒绝按钮；决策后出结果明账。 */
  function planCard(data: { runId: string; steps: PlanStep[]; awaiting: boolean; decision: string; feedback: string }): HTMLElement {
    const box = el("div", { class: "ns-agent-plan-card" });
    box.appendChild(el("div", { class: "ns-agent-plan-title", text: t("计划") }));
    const list = el("div", { class: "ns-agent-plan-steps" });
    for (const step of data.steps) {
      const stepRow = el("div", { class: "ns-agent-plan-step" });
      stepRow.appendChild(el("span", { class: "ns-agent-plan-step-id", text: step.id }));
      const content = el("div", { class: "ns-agent-plan-step-content" });
      content.appendChild(el("div", { class: "ns-agent-plan-step-title", text: step.title }));
      if (step.detail) {
        content.appendChild(el("div", { class: "ns-agent-plan-step-detail", text: step.detail }));
      }
      stepRow.appendChild(content);
      list.appendChild(stepRow);
    }
    box.appendChild(list);
    if (data.awaiting) {
      const actions = el("div", { class: "ns-agent-plan-actions" });
      const approveBtn = el("button", { class: "btn btn-primary ns-agent-plan-approve", text: t("批准") });
      approveBtn.addEventListener("click", () => void handleApprove(data.runId, "approve", ""));
      const rejectBtn = el("button", { class: "btn btn-ghost ns-agent-plan-reject", text: t("拒绝") });
      rejectBtn.addEventListener("click", () => void handleApprove(data.runId, "reject", ""));
      actions.appendChild(approveBtn);
      actions.appendChild(rejectBtn);
      box.appendChild(actions);
    } else {
      box.appendChild(el("div", {
        class: "ns-agent-plan-result",
        text: data.decision === "approve" ? t("已批准，进执行相") : t("已拒绝，回规划相"),
      }));
    }
    return box;
  }

  /** 审批动作：approve / reject → 路由 → 刷新运行状态。 */
  async function handleApprove(runId: string, decision: "approve" | "reject", feedback: string): Promise<void> {
    try {
      const result = await agent.approveRun(runId, decision, feedback);
      currentRun = result.run;
      setStatus(statusLabel(result.run.status), result.run.status);
      // 刷新计划卡：移除旧卡，铺新卡。
      const oldCard = stream.querySelector(".ns-agent-plan-card");
      if (oldCard) oldCard.remove();
      const newData = planCardData(result.run as unknown as { run_id: string; status: string; plan: PlanStep[]; plan_mode: boolean });
      if (newData !== null) stream.appendChild(planCard(newData));
      // 进执行相：重新订阅（SSE 补发历史 + live tail）。
      if (result.run.status === "running") {
        setRunning(true);
        subscribe(runId);
      }
      syncEmptyState();
      stream.scrollTop = stream.scrollHeight;
    } catch (exc) {
      const err = exc instanceof EngineError ? exc : null;
      stream.appendChild(errorBox(err?.code ?? "unknown", err?.message ?? String(exc)));
    }
  }

  /** 工具调用与它的结果合进同一个小盒（用户口径：不需要隔离开）：调用时落盒（头部 =
   *  名字 + 参数摘要）；结果到达原位换头部摘要、原文与缩略图条塞进同一盒；
   *  没有对应调用的结果（补发缺口等）回退独立结果盒。 */
  const pendingTool = new Map<string, { summary: HTMLElement; body: HTMLElement }>();

  function clearPendingTools(): void {
    pendingTool.clear();
  }

  /** 闸关提醒：工具结果带 agent_writes_disabled / agent_shell_disabled 才挂红提醒
   *  （码 + 关的是哪道闸 + 去设置入口），不整页铺 —— 用户口径：响应到工具时才提醒。 */
  function gateReminderFor(text: string): HTMLElement | null {
    const closed: string[] = [];
    if (text.includes("agent_writes_disabled")) closed.push(t("agent_writes 写闸"));
    if (text.includes("agent_shell_disabled")) closed.push(t("agent_shell 终端"));
    if (!closed.length) return null;
    const box = errorBox("permissions_closed",
      t(`Agent 权限未开：${closed.join("、")} 关着 —— 这一发工具被显式拒。去设置打开即热生效。`));
    box.append(button(t("去设置"), () => { location.hash = "#/settings"; }, "danger"));
    return box;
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
      const rem = gateReminderFor(text);
      if (rem !== null) pending.body.appendChild(rem);
      pendingTool.delete(feed.name);
      return;
    }
    stream.appendChild(toolResultBox(text));
    const rem = gateReminderFor(text);
    if (rem !== null) stream.appendChild(rem);
  }

  /** 生成在飞明账：每发作业一行，进度帧原地替换（终态后留最后一发读数）。 */
  const jobProgressRows = new Map<string, HTMLElement>();

  function renderStep(step: AgentStep): void {
    // 插话注入（P4）：步骤流里的插话 note = 队列里一条已注入 —— 待注入计数减一
    // （kilo 式：排队计数随注入消失）。认 data.steer 形（不认中文前缀 —— i18n 档不炸）。
    // note 照旧上屏（注记行）。
    if (step.kind === "note" && (step.data as Record<string, unknown> | undefined)?.steer === true) {
      steerPending = pendingAfterInjection(steerPending);
      updateSteerPending();
    }
    if (step.kind === "job_progress") {
      const jobId = String((step.data as Record<string, unknown> | undefined)?.job_id ?? "");
      let row = jobProgressRows.get(jobId);
      if (row === undefined) {
        row = el("div", { class: "ns-agent-step ns-agent-step-progress" });
        jobProgressRows.set(jobId, row);
        stream.appendChild(row);
      }
      row.textContent = step.text;
      stream.scrollTop = stream.scrollHeight;
      return;
    }
    if (step.kind === "llm_live") {
      // 推理段与正文段分开累积（kilo 式：推理独立一段暗色斜体，正文走决策 live 块）。
      const thinking = Boolean((step.data as Record<string, unknown> | undefined)?.thinking);
      if (thinking) {
        thinkText += step.text;
        if (!thinkEl) {
          const body = el("span", { class: "ns-md ns-agent-step-text" });
          thinkBody = body;
          const head = el("span", { class: "ns-agent-step-label ns-agent-step-think-label" });
          head.appendChild(icon("brain", 12));
          head.appendChild(el("span", { text: ` ${t("推理")} · ` }));
          thinkEl = el("div", { class: "ns-agent-step ns-agent-step-think" }, [
            head,
            el("div", { class: "ns-agent-live-scroll" }, [body]),
          ]);
          stream.appendChild(thinkEl);
        }
        if (thinkBody) thinkBody.innerHTML = mdToHtml(thinkText);
        const scroller = thinkEl.querySelector(".ns-agent-live-scroll");
        if (scroller !== null) scroller.scrollTop = scroller.scrollHeight;
        syncEmptyState();
        return;
      }
      liveText += step.text;
      if (!liveEl) {
        const body = el("span", { class: "ns-md ns-agent-step-text" });
        liveBody = body;
        // 推理过程在自己盒里滚（max-height + overflow）：不接管整条流，满屏滚的是它自己
        liveEl = el("div", { class: "ns-agent-step ns-agent-step-llm-live" }, [
          el("span", { class: "ns-agent-step-label", text: `${stepLabelOf(step)} · ` }),
          el("div", { class: "ns-agent-live-scroll" }, [body]),
        ]);
        stream.appendChild(liveEl);
      }
      if (liveBody) liveBody.innerHTML = mdToHtml(liveText);
      const scroller = liveEl.querySelector(".ns-agent-live-scroll");
      if (scroller !== null) scroller.scrollTop = scroller.scrollHeight;
      syncEmptyState();
      return;
    }
    const prior = liveEl;
    const priorThink = thinkEl;
    liveEl = null;
    liveBody = null;
    liveText = "";
    thinkEl = null;
    thinkBody = null;
    thinkText = "";
    if (prior) prior.remove();
    if (priorThink) priorThink.remove();
    if (step.kind === "llm") {
      // 决策位只铺散文形态：工具形态由合并小盒承载（调用 + 结果同一盒），
      // 收尾形态由完成卡承载 —— 同一段内容不双显。
      // 检测函数调用语法：显示干净提示而不是原始语法。
      const fnCallMsg = detectFunctionCallSyntax(step.text);
      if (fnCallMsg !== null) {
        stream.appendChild(card(t("决策"), fnCallMsg, el("span", { text: fnCallMsg }), true, "sparkles", "decision"));
      } else {
        const formatted = formatDecision(step.text);
        if (formatted === null) stream.appendChild(decisionCard(step.text));
      }
    } else if (step.kind === "tool_result") {
      pushToolUnit("result", step.text);
    } else if (step.kind === "tool_call") {
      pushToolUnit("call", step.text);
    } else {
      stream.appendChild(card(stepLabelOf(step), headSummary(step.text),
        el("span", { text: step.text }), true));
    }
    syncEmptyState();
    stream.scrollTop = stream.scrollHeight;
  }

  function clearLive(): void {
    liveEl = null;
    liveBody = null;
    liveText = "";
    thinkEl = null;
    thinkBody = null;
    thinkText = "";
  }

  /** 产物直链：素材坐标（gallery/output/input/cloud/挂的目录）走素材路由 —— 任意根都认；
   *  裸名 / 绝对路径走产物路由（收口在 output 根，artifactUrl 同口径）。 */
  function artifactSrcUrl(name: string): string {
    return isMediaCoord(name) ? assetUrl(name, "file") : artifactUrl(name);
  }

  /** 产物缩略图条：图 / 视频点开灯箱放大（同一份清单可翻），其余直链新窗口。 */
  function renderArtifactsInto(box: HTMLElement, names: string[]): void {
    const items = names.map((name) => {
      const kind = mediaKindOf(artifactLeaf(name));
      return {
        kind: kind === "video" ? ("video" as const) : kind === "audio" ? ("audio" as const) : ("image" as const),
        url: artifactSrcUrl(name),
        title: artifactLeaf(name),
      };
    });
    names.forEach((name, index) => {
      const kind = mediaKindOf(artifactLeaf(name));
      if (kind === "image") {
        const img = el("img", { class: "ns-agent-artifact", attrs: { src: artifactSrcUrl(name), title: artifactLeaf(name) } });
        img.addEventListener("click", () => Lightbox.open({ items, index }));
        box.appendChild(img);
      } else if (kind === "video" || kind === "audio") {
        const media = el("video", {
          class: "ns-agent-artifact",
          attrs: { src: artifactSrcUrl(name), preload: "metadata", muted: "true", playsinline: "true" },
        });
        media.addEventListener("click", () => Lightbox.open({ items, index }));
        box.appendChild(media);
      } else {
        box.appendChild(el("a", {
          class: "ns-agent-artifact-link", attrs: { href: artifactSrcUrl(name), target: "_blank" },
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
    // 终态：排队计数归零（队列随运行清，不留孤儿计数）。
    steerPending = 0;
    updateSteerPending();
    // 绑定槽以运行记录为准（SSE final 与回看同一口径）。
    showSkill(run.skill ?? "");
    // 计划卡由 appendHistory 在历史中渲染（正确位置），这里不重复渲染。
    if (run.summary) {
      stream.appendChild(clampedCard(t("完成"), headSummary(run.summary),
        el("span", { class: "ns-md", html: mdToHtml(run.summary) }), "finish", "circle-check"));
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
        activeRunId = "";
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
    // 目标位：短文本直接摆标签同一行（行头摘要位）；太长才摘要截断 + 正文展开全显。
    if (entry.kind === "goal") {
      const long = [...entry.text].length > 120;
      return card(historyLabelOf(entry), long ? clip(entry.text) : entry.text,
        el("span", { text: entry.text }), long, "target");
    }
    return card(historyLabelOf(entry), headSummary(entry.text), el("span", { text: entry.text }), true);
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
        // 计划动作：解析步骤并渲染计划卡（不是决策卡）。
        const planMatch = /"action"\s*:\s*"plan"\s*,\s*"steps"\s*:\s*(\[[^]]*\])/.exec(entry.text);
        if (planMatch !== null) {
          try {
            const steps = JSON.parse(planMatch[1]) as PlanStep[];
            if (Array.isArray(steps) && steps.length > 0) {
              // 历史计划卡：决策结果从运行记录推断（简化：显示为已批准）。
              stream.appendChild(planCard({
                runId: entry.run_id,
                steps,
                awaiting: false,
                decision: "approve",
                feedback: "",
              }));
              continue;
            }
          } catch { /* 解析失败就跳过 */ }
        }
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
    ensureTab(id);
    try {
      const payload = await agent.session(id);
      currentSession = payload.session;
      // 记住当前会话：存 localStorage，下次打开自动恢复。
      try { localStorage.setItem("neo-agent-last-session", id); } catch { /* 存不了就算了 */ }
      renderRecent();
      clear(stream);
      clearLive();
      clearPendingTools();
      // 切会话：排队计数归零（那是上一发运行的账）。
      steerPending = 0;
      updateSteerPending();
      const runs = await agent.sessionRuns(id);
      const latest = runs.runs[0] ?? null;
      // 绑定槽以最新一发的运行记录为准（未绑定收掉胶囊）。
      showSkill(latest?.skill ?? "");
      // 单一转录流：旧 run 按对话日志回看；最新在飞 run 交 SSE（补发从头，不重不漏）。
      const previous = latest === null
        ? payload.history
        : payload.history.filter((entry) => entry.run_id !== latest.run_id);
      appendHistory(previous);
      if (latest !== null && latest.status === "running") {
        currentRun = latest;
        activeRunId = latest.run_id;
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
    const skill = skillChip.getValue().trim();
    const model = modelChip.getValue().trim();
    clear(stream);
    clearLive();
    clearPendingTools();
    try {
      const started = await agent.startRun({
        goal,
        sessionId: currentSession?.id ?? "",
        skill,
        model,
        reasoning: reasoningChip.getValue(),
        mentions: mentionedIds.slice(),
        planMode: planModeOn,
      });
      mentionedIds.length = 0;
      renderMentionStrip();
      currentRun = null;
      activeRunId = started.run_id;
      setStatus(t("运行中"), "running");
      setRunning(true);
      // 新运行：排队计数归零（上一发的残留不带走）。
      steerPending = 0;
      updateSteerPending();
      // 目标位宿主发起时已落盘；本地先铺一行（SSE 补发只覆盖步骤位）。
      // 短目标直接摆标签同一行；太长才摘要截断 + 正文展开全显。绑了技能：技能位同线缀前（中点隔）。
      const goalLong = [...goal].length > 120;
      const goalSummary = goalLong ? clip(goal) : goal;
      const skillLabel = skillChipLabel(skill, skillRows);
      stream.appendChild(card(t("目标"), skillLabel !== "" ? `${skillLabel} · ${goalSummary}` : goalSummary,
        el("span", { text: goal }), goalLong, "target"));
      showSkill(skill);
      // 新会话（缺省建会话那一发）：选中它再订阅。
      if (!currentSession || currentSession.id !== started.session_id) {
        await refreshSessions(false);
        const hit = sessions.find((row) => row.id === started.session_id);
        currentSession = hit ?? null;
        // 新会话签发起：原地转正成会话签；无签（空态）发起才补一枚。
        if (activeTab >= 0 && openTabs[activeTab] === null) openTabs[activeTab] = started.session_id;
        else if (activeTab === -1) {
          openTabs.push(started.session_id);
          activeTab = openTabs.length - 1;
        }
        renderTabs();
        renderRecent();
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
    const runId = activeRunId || currentRun?.run_id || "";
    if (!runId) return;
    try {
      await agent.cancelRun(runId);
    } catch (exc) {
      const err = exc instanceof EngineError ? exc : null;
      stream.appendChild(errorBox(err?.code ?? "unknown", err?.message ?? String(exc)));
    }
  }

  /* ---------- 进出 ---------- */
  await refreshSessions(false);
  buildEmptyState();
  void loadComposerSources();
  const deep = (ctx as { query?: Record<string, string> })?.query?.session ?? "";
  if (deep) {
    await selectSession(deep);
  } else {
    // 恢复上次会话：localStorage 里有就自动选回来。
    let lastSession = "";
    try { lastSession = localStorage.getItem("neo-agent-last-session") ?? ""; } catch { /* 读不了就算了 */ }
    if (lastSession && sessions.some((s) => s.id === lastSession)) {
      await selectSession(lastSession);
    } else {
      // 初始页：无激活页签 + 最近清单居中（kilo 式），不自动选旧会话。
      activeTab = -1;
      renderTabs();
      setStatus(t("空闲"));
      syncEmptyState();
    }
  }

  window.addEventListener("neo:page-leave", () => { stopStream?.(); }, { once: true });
}