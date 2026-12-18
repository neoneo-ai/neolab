/**
 * 取件 hub 的纯逻辑（P1，判据在 tests/js/m17-model-hub.test.mjs）：缺口条目 → 该摆哪个动作，
 * 进度快照 → 该怎么说（百分比 / 速度 / 剩余 / 状态话术）。
 *
 * 后端是 `app/neostudio/model_hub.py`（`/studio/models/hub/*`）：一次一条 + 队列接力，
 * `.part` + `Range` 断点续传，暂停留断点、取消清断点。这里只把那一套翻成界面上的动作，
 * 不自己发明状态：**按钮说的话必须与后端认的状态逐一对得上**，
 * 「已在队列里」还摆「取件」就是骗人按下第二发。
 *
 * `path` 为空的条目（整仓浏览）没有精确文件可下 —— 后端只肯下缺口清单声明过的文件，
 * 所以那一行给的是「进仓库挑文件」的口，不是一个会 404 的直链。
 */
import { t, tf } from "./i18n";
import type { HubDownload, HubFile, HubState, ModelGapItem, ModelGapSource, ModelGaps } from "../engine";
import { gapItemsOf, missingItems } from "./model-gaps";

/** 进度轮询的节奏：一条 13 GB 的下载，秒级刷新够了，不该把本机服务打成刷接口 */
export const POLL_MS = 900;
/** 后端认的状态全集（`model_hub._finish` 落的那几个 + 校验中间态 `verifying`） */
export const HUB_STATES = ["queued", "running", "verifying", "paused", "done", "error", "cancelled"];
export const BUSY_STATES = ["queued", "running", "verifying"];

const clampPct = (n: number): number => Math.max(0, Math.min(100, Number.isFinite(n) ? n : 0));

/** 快照里还有没有在跑 / 排队的活儿：有就继续轮，没有就停表（不进补齐页也不该刷接口） */
export function shouldPoll(st: HubState | null): boolean {
  if (st?.active && BUSY_STATES.includes(st.active.state)) return true;
  return (st?.queue ?? []).some((d) => BUSY_STATES.includes(d.state));
}

export function percentOf(d: HubDownload | null): number {
  if (!d) return 0;
  const total = Number(d.total ?? 0);
  if (d.state === "done" && total > 0) return 100;
  const raw = Number(d.pct ?? 0);
  if (raw > 0) return clampPct(raw);
  return total > 0 ? clampPct((Number(d.done ?? 0) / total) * 100) : 0;
}

/** 字节数说成人话：模型库看的量级是 GB，不到 1 GB 才降到 MB */
export function bytesText(n: number): string {
  const v = Number(n ?? 0);
  if (!Number.isFinite(v) || v <= 0) return "-";
  const gb = v / 1024 ** 3;
  if (gb >= 1) return `${gb.toFixed(gb >= 10 ? 1 : 2)} GB`;
  return `${Math.max(1, Math.round(v / 1024 ** 2))} MB`;
}

export function speedText(d: HubDownload | null): string {
  const v = Number(d?.speed ?? 0);
  if (!v || v <= 0.01) return "-";
  return tf("{0}/秒", bytesText(v));
}

/** 剩余时间：速度是瞬时窗口，算不出就说「估算中」，不给一个假的 mm:ss */
export function etaText(d: HubDownload | null): string {
  const eta = d?.eta_s;
  if (eta === null || eta === undefined || !Number.isFinite(Number(eta)) || Number(eta) < 0) return t("估算中");
  const left = Math.round(Number(eta));
  const mm = Math.floor(left / 60);
  const ss = left % 60;
  return mm >= 60 ? tf("{0} 小时 {1} 分", Math.floor(mm / 60), mm % 60)
    : tf("{0}:{1}", String(mm).padStart(2, "0"), String(ss).padStart(2, "0"));
}

export const STATE_TEXT: Record<string, string> = {
  queued: t("排队中"),
  running: t("下载中"),
  verifying: t("校验中"),
  paused: t("已暂停"),
  done: t("已就位"),
  error: t("中断"),
  cancelled: t("已取消"),
};

/** 状态话术：认得的说人话，认不出原样给（后端加了新状态时界面不会瞎编） */
export function stateText(state: string): string {
  return STATE_TEXT[state] ?? state;
}

/** 这一条在快照里的那一发（当前条 / 队列里的那条都算「有它的活儿」） */
export function downloadOf(st: HubState | null, itemId: string): HubDownload | null {
  if (!st) return null;
  if (st.active && st.active.item_id === itemId) return st.active;
  return (st.queue ?? []).find((d) => d.item_id === itemId) ?? null;
}

export type FetchKind = "fetch" | "resume" | "browse" | "running" | "queued" | "installed" | "local";

export interface FetchPlan {
  kind: FetchKind;
  /** 这一行摆不摆可点的按钮（running / queued / installed 只说话不摆动作） */
  actionable: boolean;
  label: string;
}

/**
 * 缺口行上的那一枚动作：
 * - 清单只认到仓库（`path` 全空）→ `browse`：进仓库挑文件，不编直链；
 * - 这一条正在下载 / 已排进队列 → 只报状态，再按就是排第二发；
 * - 暂停 / 中断后还有断点 → `resume`（续传，从 `.part` 的字节起）；
 * - 已就位 → 只报状态（重按也不该重下 13 GB）。
 */
export function fetchPlan(item: ModelGapItem, st: HubState | null): FetchPlan {
  const d = downloadOf(st, item.id);
  if (d) {
    if (d.state === "running") return { kind: "running", actionable: false, label: t("下载中") };
    if (d.state === "verifying") return { kind: "running", actionable: false, label: t("校验中") };
    if (d.state === "queued") return { kind: "queued", actionable: false, label: t("排队中") };
    if (d.state === "done") return { kind: "installed", actionable: false, label: t("已就位") };
    if (d.state === "paused" || d.state === "error") return { kind: "resume", actionable: true, label: t("续传") };
  }
  // 本地/标定产物（出厂默认 LoRA / Plato key）：没有下载源，只报在缺不摆取件动作。
  if (item.local_only) return { kind: "local", actionable: false, label: t("本地产物") };
  if (isBrowseOnly(item)) return { kind: "browse", actionable: true, label: t("挑文件") };
  return { kind: "fetch", actionable: true, label: t("取件") };
}

/** 整仓浏览条目：清单里两个源都没有精确路径（引擎重打包名，公开双源没有那一发） */
export function isBrowseOnly(item: ModelGapItem): boolean {
  return (item.sources ?? []).every((s) => !String(s.path ?? "").trim());
}

/** 这一条挑文件用的仓库（整仓浏览口）：取第一条源即可，两个源是同一份仓库 */
export function browseRepoOf(item: ModelGapItem): ModelGapSource | null {
  return (item.sources ?? [])[0] ?? null;
}

/** 点取件时走哪枚源：设置里的默认源优先，没有就落清单第一条（与后端 `item_source` 同口径） */
export function pickSourceId(item: ModelGapItem, settingsSource: string): string {
  const available: string[] = (item.sources ?? []).map((s) => s.source);
  return available.includes(settingsSource) ? settingsSource : (available[0] ?? "");
}

/** 挑文件弹窗里的候选：只出「这一条落名认得」的那些（落名必须是引擎认得的名字） */
export function pickableFiles(item: ModelGapItem, files: HubFile[]): HubFile[] {
  const names = [...(item.files ?? []), ...(item.alt_files ?? [])].map((n) => n.toLowerCase());
  if (!names.length) return files;
  const hit = files.filter((f) => names.includes(String(f.filename).toLowerCase()));
  return hit.length ? hit : files;
}

/** 进度条要说的一句话：文件名 · 状态 · 已下/总长 · 速度 · 剩余 */
export function progressLine(d: HubDownload): string {
  const size = tf("{0} / {1}", bytesText(d.done), bytesText(d.total));
  const tail = d.state === "running"
    ? tf("{0} · 剩 {1}", speedText(d), etaText(d))
    : d.state === "done"
      ? t("已原子落位（.part 已清）")
      : t("断点保留，可续传");
  return tf("{0} · {1} · {2} · {3}", d.filename, stateText(d.state), size, tail);
}

/** 队列与已补的汇总话术（进度条右上角那一行） */
export function hubSummary(st: HubState | null): string {
  if (!st) return t("取件状态读不到");
  const queue = (st.queue ?? []).length;
  const done = (st.history ?? []).length;
  const bits = [queue > 0 ? tf("队列 {0} 条", queue) : t("无排队")];
  if (done > 0) bits.push(tf("本次已补 {0} 项", done));
  return bits.join(" · ");
}

/** 一键补缺能点不点：在跑的 / 排队的活儿都算占用（批量走同一队列，并发提交只会撞 queue_full） */
export function batchBusy(st: HubState | null): boolean {
  return shouldPoll(st);
}

/** 一键补缺挑哪几条：缺的里面只挑「有精确源、又不在下载中 / 队列里」的（整仓浏览条目要人挑文件，进不了批量） */
export function batchItems(gaps: ModelGaps | null, st: HubState | null): ModelGapItem[] {
  const out: ModelGapItem[] = [];
  for (const item of missingItems(gapItemsOf(gaps))) {
    if (isBrowseOnly(item)) continue;
    const d = downloadOf(st, item.id);
    if (d && (d.state === "running" || d.state === "verifying" || d.state === "queued")) continue;
    out.push(item);
  }
  return out;
}