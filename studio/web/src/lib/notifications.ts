/**
 * notifications.ts — 作业完成通知（B3，ref: FreeVideo web/notifications.js + done_notify.js，Apache-2.0）。
 *
 * 两条通道、同一本账：
 *
 * 1. **应用内铃铛中心**：作业终态（含非当前页、agent 驱动的作业）写 localStorage
 *    （50 条 / 7 天上限，`pruneNotifs` 一处收口），顶栏铃铛角标（未读条数）+ 下拉列表；
 *    点一行跳结果（有产物开灯箱）或跳提交页。
 * 2. **桌面系统通知**：Tauri 壳里走 `tauri-plugin-notification`（raw invoke，壳不加 npm 依赖），
 *    浏览器里走 Notification API（权限只问一发：问过不再追问，不每发作业都弹权限框）；
 *    两者都不可用只落 in-app 中心，降级原因显式上屏（降级 toast 只弹一回、下拉里常驻一行），不静默吞。
 *
 * 观察有两条腿，同一本账去重（`jobId:status`）：
 * - 本模块自带 5s 慢轮 `/engine/jobs`（面板收起也跑 —— 覆盖 agent 驱动的作业与
 *   「用户人在别的页、作业在别处跑完」那类没人盯的终态）；
 * - `queue-panel.ts` 在活跃作业进终态的那一拍调 `noteJobTerminal`（面板开着时即时，不等慢轮）。
 *
 * 预装载（kind="preload"）不进通知：预热是机会性的（B5 口径：失败静默、监控页可见），
 * 每次改参数都响一声铃铛就是骚扰。
 *
 * 纯逻辑（上限 / 过期 / 去重 / 文案）全在文件头部的纯函数里，Node 可直测
 * （`tests/js/notifications.test.mjs`）；DOM 与系统通知桥在文件后半。
 */
import { el, toast, clear } from "../ui";
import { icon } from "./icons";
import { t, tf } from "./i18n";
import { isTerminal, jobFamilyLabel, jobKindLabel } from "./tasks-view";
import { mediaArtifacts, mediaKindOf } from "./media-kind";
import { Lightbox } from "./lightbox";
import { tauriCore } from "./shell";
import type { Caps, JobSnapshot } from "../engine";

/* ---------------- 纯逻辑（Node 直测） ---------------- */

/** 铃铛中心留多少条（新在前）：50 条够翻好几天，再多就是历史档案不是通知了。 */
export const NOTIF_LIMIT = 50;
/** 通知留几天：7 天 —— 与「这周跑过什么」的回忆窗口对齐。 */
export const NOTIF_TTL_MS = 7 * 86_400_000;
/** 只报「刚跑完」的终态：finished 距今超过这个秒数算旧账（开页面不糊一墙旧通知）。 */
export const NOTIF_FRESH_S = 1800;
/** 慢轮节拍：与顶栏引擎探针同拍（5s），终态最多晚 5s 落账。 */
export const NOTIF_POLL_MS = 5000;

export interface NotifRow {
  /** `jobId:status` —— 去重键（同一发作业的同一终态只落一条）。 */
  id: string;
  jobId: string;
  status: string;
  kind: string;
  family: string;
  /** 提示词摘要（落库时截好：通知行是一行，长提示词不挤掉时间）。 */
  prompt: string;
  /** 失败原因（`code · error` 原样），成功 / 取消为空串。 */
  error: string;
  /** 媒体产物（sidecar `.json` 不算）：点行开灯箱吃这一份。 */
  artifacts: string[];
  /** 提交落点页（image / video / canvas / …）：空 = 点行按 kind 兜底。 */
  page: string;
  /** 落账时刻（毫秒）。 */
  at: number;
  read: boolean;
}

export function notifIdOf(jobId: string, status: string): string {
  return `${String(jobId ?? "")}:${String(status ?? "")}`;
}

/** 过期清理 + 上限：超 7 天的丢掉，只留最近 50 条（行序新在前，调用方保证）。 */
export function pruneNotifs(rows: NotifRow[], now: number): NotifRow[] {
  const kept = (Array.isArray(rows) ? rows : []).filter(
    (r) => r && typeof r === "object" && now - Number(r.at || 0) <= NOTIF_TTL_MS,
  );
  return kept.slice(0, NOTIF_LIMIT);
}

/** 提示词摘要：换行折成空格、截 96 字（超长加省略号）。 */
export function excerpt(text: string, max = 96): string {
  const flat = String(text ?? "").replace(/\s+/g, " ").trim();
  return flat.length > max ? `${flat.slice(0, max)}…` : flat;
}

/** 这一发终态该不该落通知：终态 + 账里没落过 + 刚跑完（预装载永不通知）。
 *  `nowSec` 与引擎 `finished` 同单位（秒）；`finished` 缺账按刚跑完算 —— 判不了新旧宁可多报一条。
 *  `clearedBeforeSec` = 「清空」时刻（秒）：清空前就 finished 的作业不再复活 —— 去重账本会被清掉，
 *  慢轮下一拍又会从引擎作业表里把它们捞回来（引擎终态作业整个进程生命周期都在），清空就得是真清空。 */
export function shouldNotify(
  job: { id?: unknown; status?: unknown; kind?: unknown; finished?: unknown; created?: unknown },
  knownIds: Set<string>, nowSec: number, clearedBeforeSec = 0,
): boolean {
  if (String(job.kind ?? "") === "preload") return false;
  const id = String(job.id ?? "");
  const status = String(job.status ?? "");
  if (!id || !isTerminal(status)) return false;
  if (knownIds.has(notifIdOf(id, status))) return false;
  const finished = Number(job.finished ?? 0);
  if (finished > 0) {
    if (finished <= clearedBeforeSec) return false;   // 清空前收的尾：不复活
    return nowSec - finished <= NOTIF_FRESH_S;
  }
  const created = Number(job.created ?? 0);
  if (created > 0 && created <= clearedBeforeSec) return false;
  return true;
}

/** 作业快照 → 通知行（文案在展示时现渲染，行里只存原料 —— 切语言后旧行跟着换）。 */
export function notifOf(job: JobSnapshot, page = ""): NotifRow {
  const req = (job.request ?? {}) as Record<string, unknown>;
  const failed = String(job.status ?? "") === "failed";
  return {
    id: notifIdOf(String(job.id ?? ""), String(job.status ?? "")),
    jobId: String(job.id ?? ""),
    status: String(job.status ?? ""),
    kind: String(job.kind ?? ""),
    family: String(job.family ?? ""),
    prompt: excerpt(String(req.prompt ?? req.text ?? "")),
    error: failed
      ? [String(job.code ?? ""), String(job.error ?? "")].filter(Boolean).join(" · ")
      : "",
    artifacts: mediaArtifacts(job.artifacts),
    page: String(page ?? ""),
    at: Date.now(),
    read: false,
  };
}

/** 产物计数那一格：视频说「段」，其余说「张」（与队列面板同一口径往上加视频那档）。 */
export function countText(n: number, kind: string): string {
  if (kind === "video") return n > 1 ? tf("{0} 段", n) : t("1 段");
  return n > 1 ? tf("{0} 张", n) : t("1 张");
}

export function notifTitleOf(row: NotifRow): string {
  const kind = jobKindLabel(row.kind) || t("生成");
  if (row.status === "succeeded") return tf("{0}已完成", kind);
  if (row.status === "failed") return tf("{0}失败", kind);
  return tf("{0}已取消", kind);
}

/** 行内副文案：家族 · 产物数 / 提示词摘要 / 失败原因（错误码原样，不粉饰）。 */
export function notifBodyOf(row: NotifRow, caps: Caps | null = null): string {
  const parts: string[] = [];
  const fam = jobFamilyLabel(row.family, caps);
  if (fam) parts.push(fam);
  if (row.status === "succeeded" && row.artifacts.length) {
    parts.push(countText(row.artifacts.length, row.kind));
  }
  if (row.prompt) parts.push(row.prompt);
  if (row.error) parts.push(row.error);
  return parts.join(" · ");
}

const pad2 = (n: number): string => String(n).padStart(2, "0");

/** 行的时间格：今天 HH:MM / 昨天 / M月D日（与队列面板的日分组同一口径）。 */
export function notifTimeOf(row: NotifRow, now: number): string {
  const d = new Date(Number(row.at) || 0);
  const n = new Date(now);
  if (d.getFullYear() === n.getFullYear() && d.getMonth() === n.getMonth() && d.getDate() === n.getDate()) {
    return `${pad2(d.getHours())}:${pad2(d.getMinutes())}`;
  }
  const y = new Date(now - 86_400_000);
  if (d.getFullYear() === y.getFullYear() && d.getMonth() === y.getMonth() && d.getDate() === y.getDate()) {
    return t("昨天");
  }
  return tf("{0}月{1}日", d.getMonth() + 1, d.getDate());
}

/* ---------------- 存储（localStorage + 内存镜像兜底） ---------------- */

const STORE_KEY = "neo_studio_notifs";
/** 隐私模式 / 配额写不进：本会话内存镜像顶着（刷新即丢，好过抛异常炸页面）。 */
let memRows: NotifRow[] | null = null;

export function loadNotifs(): NotifRow[] {
  try {
    const raw = localStorage.getItem(STORE_KEY);
    if (raw !== null) {
      const parsed: unknown = JSON.parse(raw);
      if (Array.isArray(parsed)) return pruneNotifs(parsed as NotifRow[], Date.now());
    }
  } catch {
    /* 读不动（隐私模式 / 坏 JSON）：落内存镜像 */
  }
  return memRows ? [...memRows] : [];
}

export function saveNotifs(rows: NotifRow[]): NotifRow[] {
  const pruned = pruneNotifs(rows, Date.now());
  memRows = pruned;
  try {
    localStorage.setItem(STORE_KEY, JSON.stringify(pruned));
  } catch {
    /* 写不进：内存镜像兜着（见上） */
  }
  return pruned;
}

/** 落一条（同 id 顶掉旧的 —— 同一发的终态只留一条），返回落账后的全量。 */
export function pushNotif(row: NotifRow): NotifRow[] {
  const rows = loadNotifs().filter((r) => r.id !== row.id);
  return saveNotifs([row, ...rows]);
}

export function markRead(id: string): void {
  saveNotifs(loadNotifs().map((r) => (r.id === id ? { ...r, read: true } : r)));
}

export function markAllRead(): void {
  saveNotifs(loadNotifs().map((r) => ({ ...r, read: true })));
}

/* 「清空」的时刻（毫秒）：账本可以被清掉，但「清到哪一刻」要留着 ——
   慢轮下一拍拿它跟作业的 finished 对账，清空前收的尾不再复活（shouldNotify 第 4 参）。 */
const CLEARED_KEY = "neo_studio_notif_cleared";
let memClearedAt = 0;

export function getClearedAt(): number {
  try {
    const n = Number(localStorage.getItem(CLEARED_KEY) ?? "");
    return Number.isFinite(n) && n > 0 ? n : memClearedAt;
  } catch {
    return memClearedAt;
  }
}

export function clearNotifs(): void {
  saveNotifs([]);
  memClearedAt = Date.now();
  try {
    localStorage.setItem(CLEARED_KEY, String(memClearedAt));
  } catch {
    /* 写不进：内存镜像兜着（本会话内清空仍然有效） */
  }
}

export function unreadCount(): number {
  return loadNotifs().filter((r) => !r.read).length;
}

/* ---------------- 系统通知桥（Tauri 插件 / 浏览器 Notification API） ---------------- */

/** 浏览器通知权限只问一发：问过（无论批没批）就落账，之后不再弹浏览器的权限框 ——
 *  每发作业完成都弹一次权限框是骚扰；用户把框关掉不表态也算问过，不再追第二回。
 *  落 localStorage 跨刷新生效（Tauri 壳走插件权限，不经过这一份）。 */
const PERM_ASKED_KEY = "neo_studio_notif_perm_asked";
let browserPermAsked = false;
try {
  browserPermAsked = localStorage.getItem(PERM_ASKED_KEY) === "1";
} catch {
  /* 读不动（隐私模式 / 测试环境无 localStorage）：当没问过，本会话内问一发 */
}

function markPermAsked(): void {
  browserPermAsked = true;
  try {
    localStorage.setItem(PERM_ASKED_KEY, "1");
  } catch {
    /* 写不动：至少本会话内不再问第二回 */
  }
}

/** 发一发桌面系统通知：回空串 = 发出去了；回非空 = 降级原因码（上层显式上屏，不静默）。
 *  Tauri 壳里走 tauri-plugin-notification 的 raw invoke（壳不养 npm 依赖，与 open_dir 同一副桥）；
 *  浏览器里走 Notification API（permission 没决先问一发 —— 只问这一发，问完还是不成就算降级）。
 *
 *  插件命令契约（tauri-plugin-notification 2.x，对着 commands.rs 与官方 JS shim 核过）：
 *  - `is_permission_granted` → `Option<bool>`：true=已授权 / false=已拒 / null=还没问过；
 *  - `request_permission` → `PermissionState` **字符串**（"granted" / "denied" / "prompt" / …），
 *    不是布尔 —— 拿 `=== true` 对账永远不中，会把刚批的权限误读成「权限被拒」；
 *  - `notify` 的唯一参数叫 `options`：载荷必须是 `{ options: { title, body } }`，
 *    平铺 `{ title, body }` 会被 Tauri 的参数按键解析直接拒（missing required key options）。 */
export async function desktopNotify(title: string, body: string): Promise<string> {
  const core = tauriCore();
  if (core) {
    try {
      const granted = (await core.invoke("plugin:notification|is_permission_granted")) === true;
      if (!granted) {
        const state = await core.invoke("plugin:notification|request_permission");
        if (state !== "granted") return "denied";
      }
      await core.invoke("plugin:notification|notify", { options: { title, body } });
      return "";
    } catch (exc) {
      return `tauri:${exc instanceof Error ? exc.message : String(exc)}`;
    }
  }
  const w = window as unknown as {
    Notification?: { permission: string; requestPermission?: () => Promise<string> };
  };
  const N = w.Notification;
  if (!N) return "no_api";
  try {
    let perm = N.permission;
    if (perm === "default" && !browserPermAsked && typeof N.requestPermission === "function") {
      markPermAsked();
      perm = await N.requestPermission();
    }
    if (perm !== "granted") return perm === "denied" ? "denied" : "unavailable";
    new (N as unknown as new (title: string, opts?: { body?: string }) => unknown)(title, { body });
    return "";
  } catch (exc) {
    return `browser:${exc instanceof Error ? exc.message : String(exc)}`;
  }
}

/** 降级原因码 → 上屏文案（`tauri:` / `browser:` 前缀的明细原样带上，错误不粉饰）。 */
export function degradeText(reason: string): string {
  if (reason === "denied") return t("权限被拒");
  if (reason === "no_api") return t("浏览器没有系统通知");
  if (reason === "unavailable") return t("浏览器系统通知不可用");
  return reason;
}

/* ---------------- 落账入口 + 慢轮观察 ---------------- */

/** 系统通知降级原因（空 = 可用）：下拉里常驻一行说清，不静默吞。 */
let degradeReason = "";
/** 铃铛重画钩子（initNotifications 挂上；落账 / 降级变化都叫一声）。 */
let rowsChanged: (() => void) | null = null;
/** 降级提示只弹一回：落 localStorage 跨刷新压住 —— 用户要能「忽略」它，不是每刷新弹一回。 */
const TOASTED_KEY = "neo_studio_notif_toasted";
let degradeToasted = false;
try {
  degradeToasted = localStorage.getItem(TOASTED_KEY) === "1";
} catch {
  /* 读不动：当没弹过，本会话内弹一回 */
}
let watchGo: ((page: string) => void) | null = null;

/** 终态落账（queue-panel 挂接与慢轮共用这一处）：`shouldNotify` 一口径过闸（终态 + 非预装载
 *  + 没落过 + 刚跑完 + 清空前收的尾不复活）→ 写铃铛中心 → 发桌面系统通知。
 *  回 null = 闸没过 —— 调用方不用管后续。闸门收在这里而不是各腿各判：面板挂接腿与慢轮腿
 *  对「同一发作业」必须给同一个答案（睡眠/唤醒后面板看到的陈旧转态，慢轮会压，面板腿也压）。 */
export function noteJobTerminal(job: JobSnapshot, page = ""): NotifRow | null {
  if (!job) return null;
  const known = new Set(loadNotifs().map((r) => r.id));
  if (!shouldNotify(job, known, Date.now() / 1000, getClearedAt() / 1000)) return null;
  const row = notifOf(job, page);
  pushNotif(row);
  rowsChanged?.();
  void deliverDesktop(row);
  return row;
}

async function deliverDesktop(row: NotifRow): Promise<void> {
  const reason = await desktopNotify(notifTitleOf(row), notifBodyOf(row));
  degradeReason = reason;
  if (reason && !degradeToasted) {
    degradeToasted = true;
    try {
      localStorage.setItem(TOASTED_KEY, "1");
    } catch {
      /* 写不动：本会话内压住即可 */
    }
    toast(tf("系统通知不可用（{0}）：完成事件只落铃铛", degradeText(reason)));
  }
  rowsChanged?.();
}

/** 队列面板开着没有：它自己的轮询（展开期间每 jobPollMs 一发）与终态挂接已经覆盖落账，
 *  慢轮就让位 —— 同一份 /engine/jobs 不养两个轮询。 */
let panelOpen = false;
let polling = false;

export function notePanelOpen(open: boolean): void {
  panelOpen = !!open;
}

/** 慢轮一发：/engine/jobs 全量过一遍 `shouldNotify`（终态 + 没落过 + 刚跑完 + 清空对账）。
 *  引擎没起 / 瞬态失败：等下一拍 —— 通知是尽力而为，不摆错误框。
 *  在飞守卫：上一拍还没落账（引擎忙 / 作业表大）就不叠下一发。 */
async function poll(): Promise<void> {
  if (polling || panelOpen) return;
  polling = true;
  try {
    const { engine } = await import("../engine");
    const res = await engine.jobs();
    const known = new Set(loadNotifs().map((r) => r.id));
    const nowSec = Date.now() / 1000;
    const clearedSec = getClearedAt() / 1000;
    for (const job of res.jobs ?? []) {
      if (!shouldNotify(job, known, nowSec, clearedSec)) continue;
      known.add(notifIdOf(String(job.id ?? ""), String(job.status ?? "")));
      noteJobTerminal(job, "");
    }
  } catch {
    /* 见上 */
  } finally {
    polling = false;
  }
}

/* ---------------- 顶栏铃铛 + 下拉列表 ---------------- */

/** kind 兜底落点：慢轮落账的行没带 page（引擎快照不存页落点），按类型回生成页。 */
const PAGE_FALLBACK: Record<string, string> = { image: "image", video: "video" };

export function initNotifications(opts: {
  caps?: () => Caps | null;
  /** 跳页的执行：与队列面板「到该页」同一交法（壳里认页 id）。 */
  go?: (page: string) => void;
} = {}): void {
  const toggle = document.getElementById("ns-notif-toggle");
  const topbar = document.getElementById("topbar");
  if (!toggle || !topbar) return;
  const toggleEl: HTMLElement = toggle;
  watchGo = opts.go ?? null;

  const badge = el("span", { class: "ns-queue-badge ns-notif-badge" });
  badge.hidden = true;
  toggleEl.prepend(icon("bell", 15));
  toggleEl.appendChild(badge);
  toggleEl.title = t("完成通知 · 作业终态落这里");

  const list = el("div", { class: "ns-notif-list" });
  const empty = el("div", { class: "ns-queue-empty", text: t("没有通知") });
  const degradeNote = el("div", { class: "ns-notif-degrade" });
  degradeNote.hidden = true;
  const markAllBtn = el("button", {
    class: "ns-queue-mem-clear", attrs: { type: "button" }, text: t("全部已读"),
  }) as HTMLButtonElement;
  markAllBtn.addEventListener("click", () => { markAllRead(); paint(); });
  const clearBtn = el("button", {
    class: "ns-queue-mem-clear", attrs: { type: "button" }, text: t("清空"),
  }) as HTMLButtonElement;
  clearBtn.addEventListener("click", () => { clearNotifs(); paint(); });
  const panelEl = el("div", { class: "ns-notif", attrs: { hidden: "" } }, [
    el("div", { class: "ns-queue-head" }, [
      el("span", { class: "ns-queue-title", text: t("完成通知") }),
      el("span", { class: "ns-queue-note", text: t("留最近 50 条 · 7 天") }),
    ]),
    degradeNote,
    el("div", { class: "ns-notif-tools" }, [markAllBtn, clearBtn]),
    list, empty,
  ]);
  topbar.appendChild(panelEl);

  let open = false;

  function setOpen(on: boolean): void {
    open = on;
    panelEl.hidden = !on;
    if (on) paint();
  }

  toggleEl.addEventListener("click", () => setOpen(!open));

  /** 点行：有产物开灯箱看结果；没产物跳提交页。行随之记已读、面板收起。 */
  async function activate(row: NotifRow): Promise<void> {
    markRead(row.id);
    setOpen(false);
    paint();
    const first = row.artifacts[0];
    if (first) {
      const kind = mediaKindOf(first);
      if (kind) {
        const { artifactUrl, artifactName } = await import("../engine");
        Lightbox.open({ items: [{ kind, url: artifactUrl(first), title: artifactName(first) }], index: 0 });
        return;
      }
    }
    const page = row.page || PAGE_FALLBACK[row.kind] || "";
    if (page && watchGo) watchGo(page);
  }

  function rowEl(row: NotifRow): HTMLElement {
    const caps = opts.caps?.() ?? null;
    const icoName = row.status === "succeeded" ? "check" : row.status === "failed" ? "cross" : "ban";
    const body = notifBodyOf(row, caps);
    const node = el("button", {
      class: "ns-notif-row" + (row.read ? "" : " ns-notif-unread"),
      attrs: { type: "button", title: tf("作业 {0}", row.jobId) },
    }, [
      el("span", { class: `ns-notif-ico ns-notif-ico-${row.status}` }, [icon(icoName, 13)]),
      el("span", { class: "ns-notif-main" }, [
        el("span", { class: "ns-notif-title", text: notifTitleOf(row) }),
        body ? el("span", { class: "ns-notif-body", attrs: { title: body }, text: body }) : null,
      ]),
      el("span", { class: "ns-notif-time", text: notifTimeOf(row, Date.now()) }),
    ]);
    node.addEventListener("click", () => void activate(row));
    return node;
  }

  function paint(): void {
    const rows = loadNotifs();
    const unread = rows.filter((r) => !r.read).length;
    // 铃铛只在有账时露面：空铃铛占顶栏位置没有意义（队列钮同款收法）。
    // 收钮的同时收面板：「清空」后钮没了、面板还开着就没有任何收口路径（Esc / 点空白都不认），
    // 队列面板 applyEntry 同一口径（钮隐 → 窗必收）。
    toggleEl.hidden = rows.length === 0;
    if (toggleEl.hidden && open) setOpen(false);
    badge.textContent = unread > 99 ? "99+" : String(unread);
    badge.hidden = unread === 0;
    if (!open) return;
    clear(list);
    for (const row of rows) list.appendChild(rowEl(row));
    empty.hidden = rows.length > 0;
    degradeNote.hidden = degradeReason === "";
    degradeNote.textContent = degradeReason === "" ? ""
      : tf("系统通知不可用（{0}）：完成事件只落这里", degradeText(degradeReason));
  }

  rowsChanged = paint;
  paint();
  window.setInterval(() => void poll(), NOTIF_POLL_MS);
  void poll();
}