/**
 * engine-env.ts — 首跑引擎环境入口（A1 分发口径）：
 * 开机查一发引擎环境状态（GET /studio/engine-env）—— missing / failed 摆 setup 入口弹窗；
 * 装中轮询进度（状态 + 输出尾行）；装好收窗。
 *
 * 纪律（与宿主同口径）：
 * - **不自动装**：弹窗摆出来，用户点按钮才发 setup（显式动作，~3GB 下载不替用户决定）；
 * - **不静默降级**：引擎失败码照旧上屏（顶栏状态灯 / 错误框），这枚弹窗只补 setup 入口，
 *   不吞任何码；
 * - **失败可重试**：失败态弹窗给「重试安装」，再发一发 setup（半成品由宿主清掉重装）。
 * 会话内只摆一次（gateShown）：用户收窗 = 这一会话不再拦；下次开机照查照摆。
 */
import { el, toast } from "../ui";
import { t, tf } from "./i18n";
import { studio, type EngineEnvStatus } from "../engine";

const POLL_MS = 1500;

let gateShown = false;
let overlay: HTMLElement | null = null;
let pollTimer: number | null = null;

function stopPoll(): void {
  if (pollTimer !== null) {
    window.clearTimeout(pollTimer);
    pollTimer = null;
  }
}

const DISMISSED_KEY = "ns-engineenv-dismissed";

function closeDialog(): void {
  stopPoll();
  overlay?.remove();
  overlay = null;
  try { localStorage.setItem(DISMISSED_KEY, "1"); } catch { /* 存储不可用：退回会话内一次 */ }
}

/** 状态 → 人话（弹窗主文案）。失败态带码与明细原样上屏，不粉饰。 */
function bodyMessage(status: EngineEnvStatus): string {
  if (status.state === "failed") {
    const err = (status.error ?? {}) as { code?: unknown; message?: unknown; remedy?: unknown };
    const code = String(err.code ?? "engine_env_setup_failed");
    const message = String(err.message ?? "");
    const remedy = String(err.remedy ?? "");
    return tf("引擎环境安装失败：{0} · {1}{2}", code, message, remedy ? `\n${remedy}` : "");
  }
  if (!status.packaged_python_present) {
    return t("随包 Python 运行时不在（安装目录缺 runtime/python）：这一套装不了引擎环境。补包（重新解压便携版 / 重装），或在设置页「引擎解释器」钉一枚带引擎依赖的 python.exe。");
  }
  return t("引擎环境还没装。首跑会用随包 Python 在数据根建隔离环境（engine-env），按钉版清单安装引擎依赖（约 3GB 下载，进度可见）。装好后引擎解释器自动命中，不需要再配。");
}

function renderProgress(box: HTMLElement, lines: string[]): void {
  const pre = box.querySelector(".ns-engineenv-progress");
  if (!pre) return;
  pre.textContent = lines.slice(-40).join("\n");
  pre.scrollTop = pre.scrollHeight;
}

/** 段名查表（host 给语言中立的段 id，这里翻人话）：与 host SETUP_STAGES 一一对应。 */
const STAGE_TEXT: Record<string, () => string> = {
  base: () => t("选择基底解释器"),
  venv: () => t("创建虚拟环境"),
  torch: () => t("安装 torch（CUDA）"),
  deps: () => t("安装引擎依赖"),
  finalize: () => t("校验并落定"),
};

function elapsedText(secs: number): string {
  const m = Math.floor(secs / 60);
  const s = secs % 60;
  return m > 0 ? tf("{0} 分 {1} 秒", m, s) : tf("{0} 秒", s);
}

/** 进度条：分段口径（pip 管输出口径没有字节级百分比，不假造）——
 *  填充 = 已完成段 / 总段，段名 + 已用时长 + pip 明细尾如实上屏。非 installing 态整条藏。 */
function renderBar(box: HTMLElement, status: EngineEnvStatus): void {
  const wrap = box.querySelector(".ns-engineenv-barwrap");
  if (!wrap) return;
  const p = status.progress;
  if (!p) {
    wrap.classList.add("ns-hidden");
    return;
  }
  wrap.classList.remove("ns-hidden");
  const fill = wrap.querySelector(".ns-engineenv-barfill") as HTMLElement;
  fill.style.width = `${Math.round((p.index / p.total) * 100)}%`;
  const stageEl = wrap.querySelector(".ns-engineenv-stage") as HTMLElement;
  const label = STAGE_TEXT[p.stage]?.() ?? p.stage;
  const secs = Math.max(0, Math.round((Date.now() - p.started_at) / 1000));
  stageEl.textContent = tf("第 {0}/{1} 段 · {2} · 已用 {3}", p.index + 1, p.total, label, elapsedText(secs));
  const detailEl = wrap.querySelector(".ns-engineenv-detail") as HTMLElement;
  detailEl.textContent = p.detail;
  detailEl.hidden = !p.detail;
}

function setBusy(box: HTMLElement, busy: boolean, label: string): void {
  const btn = box.querySelector(".ns-engineenv-setup");
  if (!btn) return;
  (btn as HTMLButtonElement).disabled = busy;
  btn.textContent = label;
}

/** 弹窗本体：状态文案 + 进度条 + 进度区 + 动作钮。装中轮询状态翻转，终态（installed / failed）落定。 */
function openDialog(status: EngineEnvStatus): void {
  const msg = el("div", { class: "ns-engineenv-msg", text: bodyMessage(status) });
  const barWrap = el("div", { class: "ns-engineenv-barwrap ns-hidden" }, [
    el("div", { class: "ns-engineenv-bar" }, [el("div", { class: "ns-engineenv-barfill" })]),
    el("div", { class: "ns-engineenv-stage" }),
    el("div", { class: "ns-engineenv-detail ns-hidden" }),
  ]);
  const progress = el("pre", { class: "ns-engineenv-progress ns-hidden" });
  const actions = el("div", { class: "ns-engineenv-actions" });
  const closeBtn = el("button", {
    class: "ns-btn", text: t("关闭"),
    on: { click: () => closeDialog() },
  });
  const setupBtn = el("button", {
    class: "ns-btn ns-engineenv-setup",
    text: status.state === "failed" ? t("重试安装") : t("安装引擎环境"),
    on: { click: () => void runSetup(box) },
  });
  actions.append(closeBtn, setupBtn);
  const box = el("div", { class: "ns-engineenv-box" }, [
    el("div", { class: "ns-engineenv-head" }, [
      el("span", { class: "ns-engineenv-title", text: t("引擎环境") }),
    ]),
    el("div", { class: "ns-engineenv-body" }, [msg, barWrap, progress, actions]),
  ]);
  overlay = el("div", { class: "ns-engineenv-overlay" }, [box]);
  document.body.appendChild(overlay);
  if (status.state === "installing") {
    // 开机撞上装中（宿主内存态）：直接进轮询，不重发 setup。
    setBusy(box, true, t("安装中……"));
    progress.classList.remove("ns-hidden");
    renderProgress(box, status.lines);
    renderBar(box, status);
    void poll(box);
  }
}

async function runSetup(box: HTMLElement): Promise<void> {
  setBusy(box, true, t("安装中……"));
  const progress = box.querySelector(".ns-engineenv-progress");
  progress?.classList.remove("ns-hidden");
  const msg = box.querySelector(".ns-engineenv-msg");
  if (msg) msg.textContent = t("正在安装引擎环境（约 3GB 下载，进度可见）……");
  try {
    await studio.engineEnvSetup();
  } catch {
    // 发不动（服务没起 / 路由缺）：落回失败文案，按钮恢复可再点。
    setBusy(box, false, t("重试安装"));
    if (msg) msg.textContent = t("安装请求没发出去：服务可能没起。重试或重启应用。");
    return;
  }
  void poll(box);
}

/** 装中轮询：状态翻 installed → 收窗报好；翻 failed → 明细上屏、按钮恢复可重试。 */
async function poll(box: HTMLElement): Promise<void> {
  stopPoll();
  let status: EngineEnvStatus;
  try {
    status = await studio.engineEnv();
  } catch {
    pollTimer = window.setTimeout(() => void poll(box), POLL_MS);
    return;
  }
  const msg = box.querySelector(".ns-engineenv-msg");
  const progress = box.querySelector(".ns-engineenv-progress");
  if (status.state === "installing") {
    progress?.classList.remove("ns-hidden");
    renderProgress(box, status.lines);
    renderBar(box, status);
    pollTimer = window.setTimeout(() => void poll(box), POLL_MS);
    return;
  }
  if (status.state === "installed") {
    closeDialog();
    toast(t("引擎环境装好，引擎正在接上新环境（无需重启应用）。"));
    return;
  }
  // failed：明细上屏（码 + 人话 + remedy 原样），按钮恢复。
  if (msg) msg.textContent = bodyMessage(status);
  setBusy(box, false, t("重试安装"));
  progress?.classList.add("ns-hidden");
  renderBar(box, status);
}

/** 开机门：查一发状态，missing / failed 摆弹窗（会话内一次）。读不到不拦启动。 */
export async function checkEngineEnvGate(): Promise<void> {
  if (gateShown || overlay) return;
  let status: EngineEnvStatus;
  try {
    status = await studio.engineEnv();
  } catch {
    return;
  }
  if (status.state === "installed" || status.state === "installing") return;
  // 用户已关闭过：不再每刷新一次拦（failed 仍摆，保留重试入口）
  try { if (localStorage.getItem(DISMISSED_KEY) && status.state !== "failed") return; } catch { /* 存储不可用：照旧摆 */ }
  gateShown = true;
  openDialog(status);
}

/** 会话内重摆入口（设置页 / 顶栏将来接它）：门已摆过也允许再开。 */
export function showEngineEnvDialog(): void {
  void (async () => {
    try {
      const status = await studio.engineEnv();
      closeDialog();
      openDialog(status);
    } catch { /* 服务没起：不摆 */ }
  })();
}