/**
 * update.ts — 版本更新 UI 编排（host 驱动更新机制；设置页「关于」档入口）。
 *
 * 检查：GET /studio/update（host 查 GitHub、与本机版本比；失败显式码上屏，不静默）。
 * 更新（桌面壳）：POST /studio/update/install 下载 → 轮询进度 → 装好后壳发
 * spawn_update_wrapper（等应用退出 → 静装 → 重启）→ quit。安装编排为什么在壳不在 host：
 * host 是 sidecar 挂进 KILL_ON_JOB_CLOSE 的作业，应用退出时 host 与引擎全收，host 拉起的
 * 壳会被 job 连坐杀掉；壳（NeoStudio.exe）不在 job 里，它拉起的壳存活 —— 见 lib.rs。
 * 更新（浏览器直连）：没有壳、没有安装编排 —— Release 页交系统浏览器，用户自己下载安装。
 * 失败码原样上屏（update_repo_unreachable / update_check_failed / update_download_failed）。
 */
import { button, clear, el, toast } from "../ui";
import { t, tf } from "./i18n";
import { studio, EngineError, type UpdateInfo, type UpdateProgress } from "../engine";
import { openExternalUrl, shellInvoke, tauriCore } from "./shell";

const POLL_MS = 800;

/** 「关于」档里的更新段：一行状态 + 进度条 + 动作钮。检查与更新都在这一段里收口。 */
export function updateSection(): HTMLElement {
  const title = el("div", { class: "ns-update-title", text: t("版本更新") });
  const status = el("div", { class: "ns-update-status muted", text: t("点「检查更新」查最新版本。") });
  const bar = el("div", { class: "ns-update-bar ns-hidden" }, [el("div", { class: "ns-update-barfill" })]);
  const actions = el("div", { class: "row" });
  const checkBtn = button(t("检查更新"), () => void check(), "primary") as HTMLButtonElement;
  actions.appendChild(checkBtn);
  const root = el("div", { class: "ns-update" }, [title, status, bar, actions]);

  let info: UpdateInfo | null = null;

  async function check(): Promise<void> {
    checkBtn.disabled = true;
    status.textContent = t("查询中…");
    try {
      info = await studio.updateCheck(true);
      paintInfo();
    } catch (exc) {
      const err = exc instanceof EngineError ? exc : null;
      status.textContent = `${err?.code ?? "unknown"} · ${err?.message ?? String(exc)}`;
    } finally {
      checkBtn.disabled = false;
    }
  }

  function paintInfo(): void {
    if (!info) return;
    if (!info.has_update) {
      status.textContent = tf("已是最新（{0}）。", info.current);
      clear(actions);
      actions.appendChild(checkBtn);
      return;
    }
    status.textContent = tf("新版本 {0} 可用（当前 {1}）。", info.latest, info.current);
    clear(actions);
    if (tauriCore() !== null && info.asset_url) {
      actions.appendChild(button(t("下载并更新"), () => void install(), "primary"));
    } else {
      // 浏览器直连（或 Release 上没有安装包）：交系统浏览器下安装包，用户自己装。
      actions.appendChild(button(t("去下载新版本"), () => openExternalUrl(info?.url ?? ""), "primary"));
      actions.appendChild(checkBtn);
      status.textContent = tf("新版本 {0} 可用（当前 {1}）· 浏览器形态手动安装：下载并运行安装包。", info.latest, info.current);
    }
  }

  async function install(): Promise<void> {
    clear(actions);
    bar.classList.remove("ns-hidden");
    status.textContent = t("下载更新包…");
    try {
      await studio.updateInstall();
    } catch (exc) {
      const err = exc instanceof EngineError ? exc : null;
      status.textContent = `${err?.code ?? "unknown"} · ${err?.message ?? String(exc)}`;
      bar.classList.add("ns-hidden");
      actions.appendChild(button(t("检查更新"), () => void check()));
      return;
    }
    void pollDownload();
  }

  function pollDownload(): void {
    const fill = bar.querySelector(".ns-update-barfill") as HTMLElement;
    const timer = window.setInterval(() => {
      void (async () => {
        let p: UpdateProgress;
        try {
          p = await studio.updateProgress();
        } catch {
          return; // 服务瞬态不可达：下一拍再问，不当错
        }
        if (p.phase === "downloading") {
          const pct = p.total > 0 ? Math.round((p.received / p.total) * 100) : 0;
          fill.style.width = `${pct}%`;
          status.textContent = tf("下载更新包… {0}%", pct);
          return;
        }
        if (p.phase === "done") {
          window.clearInterval(timer);
          fill.style.width = "100%";
          status.textContent = t("下载完成 · 应用即将重启安装…");
          void finishInstall(p.path);
          return;
        }
        if (p.phase === "failed") {
          window.clearInterval(timer);
          bar.classList.add("ns-hidden");
          status.textContent = `${t("下载失败")}：${p.error}`;
          clear(actions);
          actions.appendChild(button(t("检查更新"), () => void check()));
        }
      })();
    }, POLL_MS);
  }

  async function finishInstall(path: string): Promise<void> {
    const core = tauriCore();
    if (core === null) {
      toast(t("没有桌面壳：请手动运行下载的安装包。"));
      return;
    }
    // 壳拉安装壳（等应用退出 → 静装 → 重启），再 quit。先后由「等进程退出」保证。
    await shellInvoke(core, "spawn_update_wrapper", { installer: path });
    await shellInvoke(core, "quit");
  }

  return root;
}

/** 启动静检（一次性，会话内）：有新版本就落一条 toast 指路「关于」档，不打断使用。
 *  离线 / 私有仓查不动：静默（更新检查是尽力而为，不摆错误框）。缓存由 host 侧管（1 小时）。 */
export async function maybeToastUpdate(): Promise<void> {
  let info: UpdateInfo;
  try {
    info = await studio.updateCheck(false);
  } catch {
    return;
  }
  if (!info.has_update) return;
  toast(tf("新版本 {0} 可用 · 设置 → 关于 里更新", info.latest));
}