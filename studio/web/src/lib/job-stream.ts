/**
 * job-stream.ts — 作业事件流的收口判据 + 结果区的滚动档（出图页 / 出片页共用件，M16 续）。
 *
 * 两件事都只在这一处判，页面不各写一份：
 *
 * 1. **事件收口**：壳的 SSE 在终态那一拍**先发 `progress` 再发 `final`**
 *    （`app/neostudio/stream.py:78-86`），而 `progress` 那份载荷是 `_snapshot_fields` 投出来的。
 *    它历史上不带 `artifacts`（2026-12-04 补上），页面又一认终态就关流 —— 于是永远只吃到
 *    没有产物那一份：状态落成「已完成 · 0 张」、舞台空着，图在库与队列面板里躺着（实机踩到）。
 *    判据：`progress` 报成功但没带产物 = 不收口，等 `final`；带了产物 = 立刻收口（新壳快路）；
 *    `final` / `timeout` 一律收口（`final` 也没带产物时页面自己去补一发 `engine.job`）。
 *
 * 2. **结果区的滚动档**：结果区留最近 `RESULT_BATCH_LIMIT` 发（含打开页面时从历史恢复的），
 *    新的一发进来把最旧那一发整批发摘掉——出图是分钟级的事，堆到二十张就不是一屏而是翻页。
 */
import { mediaArtifacts } from "./media-kind";
import { jobFamilyLabel } from "./tasks-view";
import { t, tf } from "./i18n";
import type { StudioTaskRow } from "../engine";

/** 引擎阶段名 -> 状态行文案（出图 / 出片页共用）：状态行不再把 `load` / `condition`
 *  这类英文阶段名直接甩给用户 —— 出片的首发要装载几十 GB 权重 + 首编码条件，
 *  那几分钟里状态行是唯一的进度交代（2026-12-07 实机：用户对着「load · 0/0」以为卡死）。
 *  字典在函数里建（不在模块级）：`t()` 吃启动时解析的语言，模块求值早于 `initLang()` 就会冻成中文。 */
function stageLabels(): Record<string, string> {
  return {
    queued: t("排队中"), load: t("装载"), condition: t("条件编码"),
    denoise: t("采样"), decode: t("解码"), done: t("完成"),
  };
}

/** 状态行文案：阶段名 + 步数（`denoise` / `decode` 才有步数账；没有步数的阶段只显阶段名）。 */
export function stageStatus(stage: unknown, step: number, total: number): string {
  const key = String(stage ?? "");
  const label = stageLabels()[key] ?? (key || t("采样"));
  return total > 0 && step > 0 ? tf("{0} {1}/{2}", label, step, total) : label;
}

/** 引擎的终态集合（`jobs.py:TERMINAL`，前端这一份只认这三个字）。 */
export const TERMINAL_STATUSES = ["succeeded", "failed", "cancelled"];

export function isTerminalStatus(status: unknown): boolean {
  return TERMINAL_STATUSES.includes(String(status ?? ""));
}

/** 这一发事件之后，页面这条流还开不开：`run` = 继续跑，`close` = 收口铺图，
 *  `await-final` = 已经知道成功了，但这一份没带产物，等 `final`。 */
export type RunOutcome = "run" | "close" | "await-final";

export function runOutcome(kind: string, status: unknown, names: string[]): RunOutcome {
  const ev = String(kind ?? "");
  const st = String(status ?? "");
  // 流到头了（超时 / 收流）：页面自己收尾，不能再等
  if (ev === "final" || ev === "timeout") return "close";
  if (!isTerminalStatus(st)) return "run";
  if (st !== "succeeded") return "close";               // 失败 / 取消：没有产物可铺
  if (names.length > 0) return "close";                 // 新壳：progress 就带了产物，立刻铺
  return "await-final";                                 // 旧壳 / 载荷缺项：等 final 那一份
}

/** 事件里的媒体产物（sidecar `.json` 不算一张，`api.py:109`）。 */
export function mediaNamesOf(artifacts: unknown): string[] {
  return mediaArtifacts(artifacts);
}

/** 产物的出处：事件带的优先，空了吃作业快照那一份（`engine.job` 兜底）。 */
export function pickMediaNames(fromEvent: unknown, fromJob: unknown): string[] {
  const names = mediaNamesOf(fromEvent);
  return names.length ? names : mediaNamesOf(fromJob);
}

/* ---------------- 进度流断线兜底（ref: FreeVideo web/progress_connection.js，Apache-2.0） ----------------
 *
 * SSE 丢线不再等于作业失明：`engine.ts openJobEvents` 按这里的退避表重连，重连成功后先拉一发
 * `engine.job` 快照对账（终态 / 产物以快照为准），事件过下面这枚闸门再去页面 —— 重连前后
 * 重复投递的同一格进度不重放，终态之后的陈旧进度不倒灌。模式借鉴自 FreeVideo 的
 * 「WS + 快照合并去重」， neolab 壳的事件不带 sequence，去重键退到 `(status, stage, step)` 元组。 */

/** 重连退避：1s / 2s / 4s ……封顶 30s；连败这么多次后放弃并报错（不无限重试吊着页面）。 */
export const RECONNECT_BASE_MS = 1000;
export const RECONNECT_MAX_MS = 30_000;
export const RECONNECT_MAX_ATTEMPTS = 6;

/** 第 `attempt` 次重连前等多久（attempt 从 1 起；畸形值按 1 算，封顶 30s）。 */
export function reconnectDelayMs(attempt: number): number {
  const n = Math.max(1, Math.floor(Number(attempt) || 1));
  return Math.min(RECONNECT_MAX_MS, RECONNECT_BASE_MS * 2 ** (n - 1));
}

/** 事件闸门：去重 + 终态锁。
 *
 *  - 带 `sequence`（单调递增数值）的事件按 sequence 去重；neolab 壳的事件不带，退到
 *    `(status, stage, step)` 元组 —— 与上一格完全相同的事件是重连重放，丢掉；
 *  - 终态锁：收过一条终态之后，非终态事件一律拒（重连对账快照与流上重放的进度
 *    都不能把「已完成」倒灌回「采样中」）；
 *  - `final` / `timeout` 是收口判据事件，永不参与去重（`runOutcome` 靠它们收口）。
 *
 * 重连成功后调一次 `rearm()`：放行断开前那一格的重显（状态行刷新用），终态锁不受影响。 */
export interface ProgressGate {
  /** 收一条事件：true = 新信息（交给页面），false = 重复 / 陈旧（丢）。 */
  accept(kind: string, payload: Record<string, unknown>): boolean;
  /** 重连后放行一次同元组重显。 */
  rearm(): void;
  /** 最近收下的状态（对账与展示用；没收到过给空串）。 */
  lastStatus(): string;
}

export function makeProgressGate(): ProgressGate {
  let lastSeq: number | null = null;
  let lastKey: string | null = null;
  let lastStatus = "";
  let terminal = false;
  const keyOf = (p: Record<string, unknown>): string =>
    `${String(p.status ?? "")}|${String(p.stage ?? "")}|${String(p.step ?? 0)}`;
  return {
    accept(kind: string, payload: Record<string, unknown>): boolean {
      const p = payload ?? {};
      const ev = String(kind ?? "");
      const st = String(p.status ?? "");
      if (ev === "final" || ev === "timeout") {
        if (isTerminalStatus(st)) { terminal = true; lastStatus = st; }
        return true;
      }
      const seq = typeof p.sequence === "number" && Number.isFinite(p.sequence) ? p.sequence : null;
      // 终态锁两种模式都生效：序号再新，也不能把终态倒灌回运行中
      if (terminal && !isTerminalStatus(st)) return false;
      if (seq !== null) {
        if (lastSeq !== null && seq <= lastSeq) return false;
        lastSeq = seq;
      } else {
        const key = keyOf(p);
        if (key === lastKey) return false;
        lastKey = key;
      }
      lastStatus = st;
      if (isTerminalStatus(st)) terminal = true;
      return true;
    },
    rearm(): void { lastKey = null; },
    lastStatus(): string { return lastStatus; },
  };
}

/* ---------------- 结果区的滚动档 ---------------- */

/** 结果区留最近几发（一发 = 一次作业交回的那一批）。 */
export const RESULT_BATCH_LIMIT = 7;

export interface ResultBatch {
  /** 卡上的细注：本次生成是页面现算的参数，恢复的是历史行里的参数 */
  meta: string;
  names: string[];
  /** 引擎作业 id（历史行带）：恢复的成片卡「续接此段」凭它补查记录 id */
  jobId?: string;
}

/** 历史行 → 一发（`studio.tasks` 的行 newest-first，进行中的排最前）：
 *  只吃落点这页的成功发，成片已不在盘上的不铺（摆一张读不出来的破图比空着更糟）。 */
function batchOfRow(row: StudioTaskRow): ResultBatch | null {
  if (String(row.status ?? "") !== "succeeded") return null;
  if (row.missing === true) return null;
  const names = mediaNamesOf(row.artifacts);
  if (!names.length) return null;
  const req = (row.request ?? {}) as Record<string, unknown>;
  const parts: string[] = [];
  const fam = jobFamilyLabel(String(row.family ?? ""), null);
  if (fam) parts.push(fam);
  const w = Number(req.width) || 0;
  const h = Number(req.height) || 0;
  if (w > 0 && h > 0) parts.push(`${w}×${h}`);
  const seed = Number(req.seed) || 0;
  if (seed > 0) parts.push(tf("种子 {0}", seed));
  // 续接标记：历史行的 request 带着 continue_from 的就是续接段产物 —— 卡面认得出
  // 「哪一段是接着谁续的」（段号要 metrics，历史行没有，源 id 前缀够用）。
  const contFrom = String(req.continue_from ?? "");
  if (contFrom) parts.push(tf("续接 ←{0}", contFrom.length >= 8 ? contFrom.slice(0, 8) : contFrom));
  return { meta: parts.join(" · "), names, jobId: String(row.job_id ?? "") || undefined };
}

/** 打开页面时从历史恢复最近几发：`page` 是落点（image / video），行序新在前。 */
export function restoreBatches(rows: unknown, page: string, limit: number = RESULT_BATCH_LIMIT): ResultBatch[] {
  const out: ResultBatch[] = [];
  for (const raw of Array.isArray(rows) ? rows : []) {
    const row = raw as StudioTaskRow;
    if (String(row.page ?? "") !== String(page)) continue;
    const batch = batchOfRow(row);
    if (!batch) continue;
    out.push(batch);
    if (out.length >= Math.max(1, Math.floor(Number(limit) || RESULT_BATCH_LIMIT))) break;
  }
  return out;
}

/** 新的一发进结果区（数组新在前）：过档了把最旧那一发整批发摘掉，交回它那些名字让页面收卡。 */
export function pushBatch(
  batches: ResultBatch[], batch: ResultBatch, limit: number = RESULT_BATCH_LIMIT,
): { batches: ResultBatch[]; dropped: string[] } {
  const cap = Math.max(1, Math.floor(Number(limit) || RESULT_BATCH_LIMIT));
  const names = batch.names.filter((n) => String(n || ""));
  const kept = (Array.isArray(batches) ? batches : []).filter((b) => b && b.names.length);
  if (!names.length) return { batches: kept, dropped: [] };
  const next = [{ ...batch, names }, ...kept.filter((b) => b.names.join("|") !== names.join("|"))];
  const dropped = next.length > cap ? (next[next.length - 1]?.names ?? []) : [];
  return { batches: next.slice(0, cap), dropped };
}

/** 删掉一张：那一发空了就整发从档里收掉（剩一堆空壳会让「最近 N 发」说谎）。 */
export function dropFromBatches(batches: ResultBatch[], name: string): ResultBatch[] {
  return (Array.isArray(batches) ? batches : [])
    .map((b) => ({ ...b, names: b.names.filter((n) => n !== name) }))
    .filter((b) => b.names.length > 0);
}

/** 档里现在都躺着哪些文件（页面按它数「结果区几张」、按它收卡）。 */
export function flattenBatches(batches: ResultBatch[]): string[] {
  return (Array.isArray(batches) ? batches : []).flatMap((b) => b.names);
}
