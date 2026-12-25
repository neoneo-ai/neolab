/**
 * tasks-view.ts — 任务中心的纯逻辑（M11 改版）。
 *
 * 引擎交回的 JobSnapshot 是契约形状：`status` / `kind` / `family` / `stage` 全是英文原样。
 * 这一层只干一件事——把契约说成人话：标签、进度、耗时、筛选、空态，全是纯函数，Node 里可判。
 *
 * 铁律不破（ui.ts 的 errorBox 同口径）：错误码与 `stage` 原样上屏，这里只加中文标签，
 * 不改写、不粉饰、不把「failed」说成「生成失败」。家族显示名一律吃 caps（UI 唯一真值），
 * 不在前端写死一份家族表——引擎加了家族，写死的那份就是下一个 bug。
 */
import { t, tf } from "./i18n";
import { mediaArtifacts } from "./media-kind";
import type { Caps, JobSnapshot, StudioTaskRow } from "../engine";

export type JobStatus = JobSnapshot["status"];

/** 队列里可能出现的状态：筛选 chips 按这一份派生，顺序就是 chips 的顺序。 */
export const JOB_STATUSES: JobStatus[] = ["queued", "running", "succeeded", "failed", "cancelled"];

/** 终态三条：进度与耗时都按终态收口，非终态才要订阅进度流。 */
export const TERMINAL_STATUSES: JobStatus[] = ["succeeded", "failed", "cancelled"];

/** 自动刷新那一发的间隔：轮询只补 SSE 补不到的（新作业进队、别人提交的作业）。 */
export const JOB_POLL_MS = 2000;

export function isTerminal(status: string): boolean {
  return TERMINAL_STATUSES.includes(status as JobStatus);
}

const STATUS_LABEL: Record<string, string> = {
  queued: t("排队中"),
  running: t("运行中"),
  succeeded: t("成功"),
  failed: t("失败"),
  cancelled: t("已取消"),
};

const KIND_LABEL: Record<string, string> = {
  image: t("图片"),
  video: t("视频"),
  audio: t("音频"),
  text: t("文本"),
  // 预装载作业（B5 静默预热 / 引导页试装载）：队列与监控页里认得出自己那一行
  preload: t("预装载"),
};

/** 状态徽标文字：认不出的状态原样上屏——引擎加了新状态，界面要看得见，不能显示成空白。 */
export function jobStatusLabel(status: string): string {
  return STATUS_LABEL[status] ?? status;
}

/** 作业类型文字（生图 / 生视频两条链提交时就是 image / video）。 */
export function jobKindLabel(kind: string): string {
  return KIND_LABEL[String(kind || "").toLowerCase()] ?? String(kind || "");
}

/** 家族显示名：吃 caps 里那份 display（manifest 派生），caps 没到就原样交回 id。 */
export function jobFamilyLabel(family: string, caps: Caps | null): string {
  const id = String(family || "");
  const hit = caps?.image_families?.[id] ?? caps?.video_families?.[id];
  return hit?.display || id;
}

export type JobProgress = { pct: number; text: string; live: boolean };

function pctOf(step: number, steps: number): number {
  const s = Number(step) || 0;
  const n = Number(steps) || 0;
  if (n <= 0) return 0;
  return Math.max(0, Math.min(100, Math.round((s / n) * 100)));
}

/** 进度条的一格：成功铺满；排队压着不动；失败与取消停在它停下的那一步（不抹成 0 也不抹成 100）。 */
export function jobProgress(job: JobSnapshot): JobProgress {
  const step = Number(job.step) || 0;
  const steps = Number(job.steps) || 0;
  switch (job.status) {
    case "succeeded":
      return { pct: 100, text: t("已完成"), live: false };
    case "queued":
      return { pct: 0, text: t("排队中"), live: false };
    case "failed":
      return { pct: pctOf(step, steps), text: tf("停在 {0}/{1}", step, steps), live: false };
    case "cancelled":
      return { pct: pctOf(step, steps), text: tf("停在 {0}/{1}", step, steps), live: false };
    default:
      return { pct: pctOf(step, steps), text: `${step}/${steps}`, live: true };
  }
}


/** 跑了多久：排队中的作业没有「开始」，就是 0（不拿 created 冒充，那是进队时间）。
 *  终态作业缺 `finished`（stale_task 收标等异常腿）拿 `updated`（收标时刻）冻结 ——
 *  耗时不随 now 一直涨；running 才跟 now 走。 */
export function jobElapsedMs(job: JobSnapshot, nowSec = Date.now() / 1000): number {
  const started = Number(job.started ?? 0);
  if (!started) return 0;
  const finished = Number(job.finished ?? 0);
  let end: number;
  if (finished > 0) end = finished;
  else if (isTerminal(job.status) && Number(job.updated ?? 0) > 0) end = Number(job.updated);
  else end = Math.max(started, Number(nowSec) || started);
  return Math.max(0, Math.round((end - started) * 1000));
}

/** 耗时说人话：毫秒 / 秒（一秒内留一位小数）/ 分秒 / 时分。 */
export function formatElapsed(ms: number): string {
  const safe = Math.max(0, Math.round(Number(ms) || 0));
  if (safe < 1000) return tf("{0} 毫秒", safe);
  const sec = safe / 1000;
  if (sec < 60) return tf("{0} 秒", sec < 10 ? sec.toFixed(1) : String(Math.round(sec)));
  const total = Math.round(sec);
  const minute = Math.floor(total / 60);
  const rest = total % 60;
  if (minute < 60) return tf("{0} 分 {1} 秒", minute, String(rest).padStart(2, "0"));
  return tf("{0} 小时 {1} 分", Math.floor(minute / 60), String(minute % 60).padStart(2, "0"));
}

/** 作业提示词：卡片摘要与搜索都吃这一条（引擎原样存在 request 里，不加工）。 */
export function jobPromptOf(job: JobSnapshot): string {
  const raw = (job.request ?? {}) as Record<string, unknown>;
  return String(raw.prompt ?? raw.text ?? "");
}

/** 搜索吃的那一坨文本：小写拼好，匹配只做 includes。 */
export function jobSearchText(job: JobSnapshot): string {
  return [
    job.id,
    job.kind,
    job.family,
    job.stage,
    jobPromptOf(job),
    (job.artifacts ?? []).join(" "),
  ].join(" ").toLowerCase();
}

export type JobFilter = { status: string; kind: string; q: string };

export const EMPTY_JOB_FILTER: JobFilter = { status: "", kind: "", q: "" };

export function isJobFilterEmpty(f: JobFilter): boolean {
  return !String(f.status || "") && !String(f.kind || "") && !String(f.q || "").trim();
}

/** 新的在前：引擎交回的队列是提交顺序，任务中心要第一眼看见刚提交的那一发。 */
export function sortJobsNewest(jobs: JobSnapshot[]): JobSnapshot[] {
  return [...jobs].sort((a, b) => (Number(b.created) || 0) - (Number(a.created) || 0));
}

/** 筛选：空值 = 全部；搜索命中 id / 类型 / 家族 / 阶段 / 提示词 / 产物名任一条。 */
export function filterJobs(jobs: JobSnapshot[], f: JobFilter): JobSnapshot[] {
  const status = String(f.status || "");
  const kind = String(f.kind || "");
  const q = String(f.q || "").trim().toLowerCase();
  return sortJobsNewest(jobs.filter((job) => {
    if (status && job.status !== status) return false;
    if (kind && String(job.kind || "").toLowerCase() !== kind) return false;
    if (q && !jobSearchText(job).includes(q)) return false;
    return true;
  }));
}

export type JobChip = { id: string; label: string; count: number };

/** 状态 chips：「全部」永远在，其余只列队列里真出现过的（出现过的状态才占一格）。 */
export function jobStatusChips(jobs: JobSnapshot[]): JobChip[] {
  const chips: JobChip[] = [{ id: "", label: t("全部"), count: jobs.length }];
  for (const status of JOB_STATUSES) {
    const count = jobs.filter((job) => job.status === status).length;
    if (count > 0) chips.push({ id: status, label: jobStatusLabel(status), count });
  }
  return chips;
}

/** 类型 chips：同上，只列出真出现过的类型。 */
export function jobKindChips(jobs: JobSnapshot[]): JobChip[] {
  const seen: { id: string; count: number }[] = [];
  for (const job of jobs) {
    const id = String(job.kind || "").toLowerCase();
    if (!id) continue;
    const hit = seen.find((it) => it.id === id);
    if (hit) hit.count += 1;
    else seen.push({ id, count: 1 });
  }
  return [
    { id: "", label: t("全部类型"), count: jobs.length },
    ...seen.map((it) => ({ id: it.id, label: jobKindLabel(it.id), count: it.count })),
  ];
}

/** 汇总那一行：总数与各类计数，筛过之后补一句「显示 N 条」。 */
export function jobSummaryText(jobs: JobSnapshot[], shown: number): string {
  const count = (status: JobStatus): number => jobs.filter((job) => job.status === status).length;
  const parts = [
    tf("共 {0} 条", jobs.length),
    tf("运行中 {0}", count("running")),
    tf("排队中 {0}", count("queued")),
    tf("成功 {0}", count("succeeded")),
    tf("失败 {0}", count("failed")),
    tf("已取消 {0}", count("cancelled")),
  ];
  if (shown !== jobs.length) parts.push(tf("显示 {0} 条", shown));
  return parts.join(" · ");
}

/** 空态分三种自述：服务不在、队列真空、筛完没有——三件事不能共用一句话。 */
export function jobEmptyText(opts: { offline: boolean; total: number; shown: number }): string {
  if (opts.offline) return t("引擎服务不在：起服务之后这里才会列出作业。");
  if (opts.total === 0) return t("队列为空：到生图或生视频页提交一发，这里就会出现这一发的进度。");
  return t("筛完一条没有：换一颗筛子，或清空搜索。");
}

/** 轮询间隔：关掉自动刷新就是 0（不排这一发）。 */
export function jobPollMs(auto: boolean): number {
  return auto ? JOB_POLL_MS : 0;
}

/** 卡片标题：类型 + 家族中文显示名，不带裸契约串。 */
export function jobCardTitle(job: JobSnapshot, caps: Caps | null): string {
  const kind = jobKindLabel(job.kind);
  const family = jobFamilyLabel(job.family, caps);
  const base = family ? `${kind} · ${family}` : kind;
  const chain = chainTagOf(job);
  return chain ? `${base} · ${chain}` : base;
}

/** 链标识（一键链编排的 request.chain_id）：任务中心 / 队列卡据此显示链归属。 */
export function chainIdOf(job: JobSnapshot): string {
  return String(((job.request ?? {}) as Record<string, unknown>).chain_id ?? "");
}

export function chainTagOf(job: JobSnapshot): string {
  const id = chainIdOf(job);
  return id ? tf("链·{0}", id.length > 8 ? id.slice(-8) : id) : "";
}

/* ---------------- M16 · 持久历史（`/studio/tasks` 的行 → 面板的行） ---------------- */

/**
 * 历史行 → 面板行：形状与 `JobSnapshot` 对齐，行渲染那一条代码不用认「这是历史还是实时」。
 *
 * 三条口径：
 * - `metrics` 历史里不落（面板不读它），给空对象；
 * - `started` / `finished` 由后端原样存（`task_center.py`），排队中的作业仍是 null ——
 *   耗时那一格照 `jobElapsedMs` 收 0，不拿提交时间冒充；
 * - `page` 是提交时登记的落点，面板「到该页」优先吃它（重启前提交的作业也认得回哪一页）。
 */
export function taskRowToJob(row: StudioTaskRow): JobSnapshot {
  return {
    id: String(row.job_id ?? ""),
    request: row.request ?? {},
    status: (row.status || "succeeded") as JobSnapshot["status"],
    stage: String(row.stage ?? ""),
    step: Number(row.step) || 0,
    steps: Number(row.steps) || 0,
    family: String(row.family ?? ""),
    kind: String(row.kind ?? ""),
    // 历史行的 provider 原样带出（空 = neolab，providerOf 同口径）：监控页作业表据此认出外部家。
    provider: row.provider ? String(row.provider) : undefined,
    created: Number(row.created) || 0,
    started: row.started === null || row.started === undefined ? null : Number(row.started),
    finished: row.finished === null || row.finished === undefined ? null : Number(row.finished),
    // 末次写库时刻带出：终态缺 finished 的兜底结束时刻（jobElapsedMs 吃）。
    updated: Number(row.updated) || null,
    artifacts: mediaArtifacts(row.artifacts),
    // 历史行的计时摘要由服务端从引擎账本回填（采样秒/步 / 装载 / 峰值）；没有就是空对象，
    // 表格里那几格保持 `—` —— 不拿墙钟打折冒充读数。
    metrics: row.metrics && typeof row.metrics === "object" ? { ...row.metrics } : {},
    code: row.code || null,
    error: row.error || null,
  };
}

/** 播种：历史先铺，实时那一发覆盖同 id 的历史（面板展开时两条腿一起读，参考端 runSeed 同口径）。 */
export function seedJobs(history: StudioTaskRow[], live: JobSnapshot[]): JobSnapshot[] {
  const byId = new Map<string, JobSnapshot>();
  for (const row of history) {
    const job = taskRowToJob(row);
    if (job.id) byId.set(job.id, job);
  }
  for (const job of live) {
    if (job.id) byId.set(job.id, job);
  }
  return sortJobsNewest([...byId.values()]);
}

/** 顶栏那颗钮在不在：在线才数实时队列，离线只要还有历史可读就留着入口（参考端 `show = on || history`）。 */
export function queueEntryVisible(online: boolean, historyCount: number): boolean {
  return online || historyCount > 0;
}

/* ---------------- M16 · 读数条（显存 / 内存）：阈值与单位口径集中在这层，DOM 层不算第二份 ---------------- */

/** 占比过这两档就变色（参考端 `queue-panel.js:411 setMemItem` 同口径）。 */
export const MEM_WARN_RATIO = 0.6;
export const MEM_CRIT_RATIO = 0.85;

/** 读数那一格的颜色档：总量无效给 ""（这一格由调用方收起，不拿 0 除）。 */
export function memLevelClass(usedMiB: number, totalMiB: number): "" | "warn" | "crit" {
  const total = Number(totalMiB) || 0;
  if (total <= 0) return "";
  const ratio = (Number(usedMiB) || 0) / total;
  if (ratio >= MEM_CRIT_RATIO) return "crit";
  if (ratio >= MEM_WARN_RATIO) return "warn";
  return "";
}

/** MiB 说人话：满 1G 说 G（一位小数），其余说 M（参考端 `fmtBytes` 同口径）。 */
export function fmtMib(miB: number): string {
  const mib = Number(miB) || 0;
  if (mib >= 1024) return `${(mib / 1024).toFixed(1)}G`;
  return `${Math.round(mib)}M`;
}

/** 读数那一格的文字：`显存 12.3G / 24.0G`（参考端口径是**已用/总量**，不是空闲）。 */
export function memItemText(label: string, usedMiB: number, totalMiB: number): string {
  return tf("{0} {1} / {2}", label, fmtMib(usedMiB), fmtMib(totalMiB));
}

/** 服务读不到驱动级显存时的兜底：只剩引擎契约那份空闲，口径要说明白是「空闲」。 */
export function vramFreeText(freeMiB: number): string {
  return tf("显存 空闲 {0}", fmtMib(freeMiB));
}

/** 「清理」那一颗的落话：报得出具体的释放量才报，清完不降就说没生效（参考端 `setClearResult`）。 */
export function memFreedText(beforeMiB: number, afterMiB: number): string {
  const freed = (Number(beforeMiB) || 0) - (Number(afterMiB) || 0);
  if (freed <= 0) return "";
  return tf("释放 {0}", fmtMib(freed));
}
