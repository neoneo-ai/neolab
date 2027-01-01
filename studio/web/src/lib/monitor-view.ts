/**
 * monitor-view.ts — 监控页的纯逻辑：把四条数据面（`/studio/telemetry`、
 * `/engine/health`、`/engine/jobs`、`/studio/tasks`）说成页面上那几张卡与两张表。
 * DOM 只在 `views/monitor.ts`，这一层不碰 window、不碰 fetch。
 *
 * 信息架构照 Strata 的 Monitor（`app/host/src/screens/Monitor.tsx`）：读数卡 = 一个主值
 * + 一条副读数 + 一条 spark；多卡聚合口径照 `app/host/src/lib/monitor-hardware.ts`
 * —— 显存 / 功耗求和、利用率取均值、温度 / 时钟取最大，**有一张卡报不出就不给汇总**
 * （半份总量比没有总量更误导）。
 *
 * 铁律照旧：读不到就是 null，页面那一格跟着收起 —— 不编数、不拿 0 冒充读数。
 */
import { t, tf } from "./i18n";
import { fmtMib, formatElapsed, jobElapsedMs, jobFamilyLabel, jobKindLabel, jobStatusLabel, memLevelClass } from "./tasks-view";
import type { Caps, JobSnapshot, StudioGpuReading, StudioTelemetry } from "../engine";

/** 采样节拍与窗口：3s × 60 点 = 3 分钟（Strata `monitor.mjs` 的 `HISTORY = 60` 同口径）。 */
export const MONITOR_POLL_MS = 1500;
export const MONITOR_SAMPLES = 60;

/** 温度两档：80 °C 起 warn、90 °C 起 crit（Strata `monitor.mjs:116` 的 tempLimit 90）。 */
export const GPU_TEMP_WARN_C = 80;
export const GPU_TEMP_CRIT_C = 90;

/** 逐卡读数与遥测的形状归契约层（`engine.ts` 的 `StudioGpuReading` / `StudioTelemetry`）：
 *  这一层只起别名 —— 形状写两份，迟早有一份先漂。 */
export type GpuReading = StudioGpuReading;
export type Telemetry = StudioTelemetry;

/** 一次采样的那一列（spark 的历史就是这一份的环形数组）。 */
export interface MonitorSample {
  t: number;
  vram_used_mb: number | null;
  gpu_util_pct: number | null;
  gpu_temp_c: number | null;
  gpu_power_w: number | null;
  gpu_clock_mhz: number | null;
  cpu_util_pct: number | null;
  ram_used_mb: number | null;
  pcie_rx_mbs: number | null;
  disk_read_mbs: number | null;
}

export type SampleKey = Exclude<keyof MonitorSample, "t">;
export type GpuNumberKey =
  | "mem_used_mb" | "mem_total_mb" | "util_pct" | "mem_util_pct" | "temp_c"
  | "power_w" | "power_limit_w" | "fan_pct" | "clock_mhz"
  | "pcie_gen" | "pcie_gen_max" | "pcie_width" | "pcie_width_max"
  | "pcie_rx_kbps" | "pcie_tx_kbps";

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** 数字归一：null / undefined / 空串 / 非数一律 null（0 是有效读数，不能跟「没读到」混）。 */
export function numberOf(value: unknown): number | null {
  if (typeof value === "number") return Number.isFinite(value) ? value : null;
  if (typeof value === "string" && value.trim() !== "") {
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : null;
  }
  return null;
}

/**
 * 多卡聚合：**每张卡都要报得出**才给汇总（Strata `gpuMetric` 同一条）。
 * `sum` 给显存 / 功耗，`mean` 给利用率，`max` 给温度 / 时钟。
 */
export function aggregate(gpus: GpuReading[], key: GpuNumberKey, mode: "sum" | "mean" | "max"): number | null {
  if (!gpus.length) return null;
  const values = gpus.map((gpu) => numberOf(gpu[key]));
  if (values.some((value) => value === null)) return null;
  const list = values as number[];
  if (mode === "max") return Math.max(...list);
  const total = list.reduce((sum, value) => sum + value, 0);
  return mode === "mean" ? total / list.length : total;
}

/** 这一拍的采样：卡表读不出时落服务端那份显存汇总（同一条口径的两个来源）。 */
export function sampleOf(telemetry: Telemetry | null, nowMs = Date.now()): MonitorSample {
  const gpus = telemetry?.gpus ?? [];
  const rxKbps = aggregate(gpus, "pcie_rx_kbps", "sum");
  return {
    t: nowMs,
    vram_used_mb: aggregate(gpus, "mem_used_mb", "sum") ?? numberOf(telemetry?.vram_used_mb),
    gpu_util_pct: aggregate(gpus, "util_pct", "mean"),
    gpu_temp_c: aggregate(gpus, "temp_c", "max"),
    gpu_power_w: aggregate(gpus, "power_w", "sum"),
    gpu_clock_mhz: aggregate(gpus, "clock_mhz", "max"),
    cpu_util_pct: numberOf(telemetry?.cpu_util_pct),
    ram_used_mb: numberOf(telemetry?.ram_used_mb),
    pcie_rx_mbs: rxKbps === null ? null : rxKbps / 1024,
    disk_read_mbs: numberOf(telemetry?.disk_read_mbs),
  };
}

/** 环形历史：新的在末尾，最多 `limit` 点（纯函数，调用方自己留着返回值）。 */
export function pushSample(history: MonitorSample[], sample: MonitorSample, limit = MONITOR_SAMPLES): MonitorSample[] {
  const size = Math.max(1, Math.round(limit));
  return [...history, sample].slice(-size);
}

/** 一条历史里某一列的值（spark 吃这一份；缺口留 null）。 */
export function seriesOf(history: MonitorSample[], key: SampleKey): (number | null)[] {
  return history.map((sample) => sample[key]);
}

export interface SparkGeometry {
  top: number;
  /** 折线 + 面积两条路径：缺口（null）处断开，段内至少两点才画。 */
  segments: { line: string; area: string }[];
}

/**
 * spark 的几何：100×32 视图，`y = 30 − v/top × 26`，面积收到 y=32 ——
 * 与 Strata `lib/monitor-chart.ts` 的 `referencePaths` 同一副尺子（换的是 SVG 不吃 React）。
 */
export function sparkPaths(values: (number | null | undefined)[], maximum?: number): SparkGeometry {
  const finite = values.filter((value): value is number => typeof value === "number" && Number.isFinite(value));
  const top = Math.max(maximum ?? 0, ...finite, 1e-9);
  const points = values.map((value, index) => {
    if (typeof value !== "number" || !Number.isFinite(value)) return null;
    const x = values.length > 1 ? (index / (values.length - 1)) * 100 : 0;
    const clamped = Math.max(0, Math.min(value, top));
    return [x, 30 - (clamped / top) * 26] as const;
  });
  const segments: { line: string; area: string }[] = [];
  let run: (readonly [number, number])[] = [];
  const flush = (): void => {
    if (run.length > 1) {
      // 用 cubic bezier 曲线平滑连接点（参考 Strata 的 smooth curve）。
      let line = `M${run[0][0].toFixed(2)},${run[0][1].toFixed(2)}`;
      for (let i = 1; i < run.length; i++) {
        const [x0, y0] = run[i - 1];
        const [x1, y1] = run[i];
        // 控制点：水平中点，保持平滑过渡。
        const cx = (x0 + x1) / 2;
        line += ` C${cx.toFixed(2)},${y0.toFixed(2)} ${cx.toFixed(2)},${y1.toFixed(2)} ${x1.toFixed(2)},${y1.toFixed(2)}`;
      }
      const last = run[run.length - 1];
      const first = run[0];
      segments.push({ line, area: `${line}L${last[0].toFixed(2)},32L${first[0].toFixed(2)},32Z` });
    }
    run = [];
  };
  for (const point of points) {
    if (point === null) flush();
    else run.push(point);
  }
  flush();
  return { top, segments };
}

/** 占比的颜色档：口径只有一份（`tasks-view.ts` 的 60% / 85%），这里不写第二个阈值。 */
export function ratioLevel(used: number | null, total: number | null): "" | "warn" | "crit" {
  if (used === null || total === null || total <= 0) return "";
  return memLevelClass(used, total);
}

/** 显存的颜色档：AIGC / 大模型本来就占显存，弱化 crit（只 warn，不红）。 */
export function vramLevel(used: number | null, total: number | null): "" | "warn" | "crit" {
  if (used === null || total === null || total <= 0) return "";
  const ratio = used / total;
  if (ratio >= 0.6) return "warn";
  return "";
}

/** 温度的颜色档：80 °C / 90 °C 两档，读不到不变色。 */
/** `health.session.loaded` → 驻留账（角色 / 落档 / 显存字节 + 装载与升级次数）。
 *
 *  住哪（`place`）从引擎账推导，不猜：落档 `residency`（vram/cpu/off）优先；
 *  没落档的角色看 `<role>_load_mode`（block_stream = 块组住宿主、partial_stream(K/N) =
 *  K 块在卡余块流式、resident = 整副在卡）；两者都没有 = 随会话常驻 —— 实时会话按
 *  会话设备定（装载落在会话设备上），账本回填没有设备就不进卡/内存合计，不编。 */
export interface ResidentRole {
  role: string;
  gb: number | null;
  residency: string;
  /** 引擎装载档（`<role>_load_mode`）：resident / block_stream / partial_stream(K/N)；"" = 没记。 */
  mode: string;
  /** partial residency 的 K/N；null = 非 partial 角色或没记。 */
  blocks: { k: number; n: number } | null;
  /** 驻留位置后缀（partial 的「常驻 K/N」/ 流式的「流式」）；空 = 无后缀。 */
  note: string;
  /** 合计口径：gpu / host / partial（不拆字节，单列）/ unknown（设备读不到，不进合计）。 */
  place: "gpu" | "host" | "partial" | "unknown";
  loads: number;
  promotes: number;
  /** 磁盘装载字节（file_bytes → GB）：这枚角色装载时从盘上读了多少；null = 没记。
   *  量化件 file_bytes < resident_bytes（int8 文件、内存反量化 fp16）——两列对着看才见码制账。 */
  disk_gb: number | null;
}

export interface ResidentReport {
  roles: ResidentRole[];
  peak_gb: number | null;
  host_shadow_gb: number | null;
  released: string[];
  /** 卡上驻留合计（GB）：place=gpu 的角色字节和；一枚都没有 = null。 */
  card_gb: number | null;
  /** 主机内存驻留合计（GB）：place=host 的角色字节和；一枚都没有 = null。 */
  host_gb: number | null;
}

/** 驻留账的回填源（宿主 `timing_ledger.metricsFor` 的驻留键，来自引擎 `timings.jsonl`；
 *  老账本行没落 `residency` / `load_modes` / `blocks` —— 缺哪块空哪块，不编）。 */
export interface ResidentLedger {
  resident_bytes?: unknown;
  residency?: unknown;
  load_counts?: unknown;
  promote_counts?: unknown;
  released?: unknown;
  load_modes?: unknown;
  blocks?: unknown;
  file_bytes?: unknown;
  /** 驻留流水账（会话级累积、跨发跨 unload）：装载/升回/落档/卸除/流式/重夹/让卡时间线。
   *  老账本行没落 —— 缺就空着，不编。 */
  residency_log?: unknown;
}

export function residentRows(session: unknown, ledger?: ResidentLedger | null): ResidentReport {
  const sessionRec = isRecord(session) ? session : null;
  const loaded = isRecord(sessionRec?.loaded) ? sessionRec.loaded : null;
  const source = loaded ?? (ledger ?? null);
  const bytes = isRecord(source?.resident_bytes) ? source.resident_bytes : {};
  const fileBytes = isRecord(source?.file_bytes) ? source.file_bytes : {};
  const residency = isRecord(source?.residency) ? source.residency : {};
  const loads = isRecord(source?.load_counts) ? source.load_counts : {};
  const promotes = isRecord(source?.promote_counts) ? source.promote_counts : {};
  const released = Array.isArray(source?.released) ? source.released.map(String) : [];
  const loadModes = isRecord(source?.load_modes) ? source.load_modes : {};
  const blockRec = isRecord(source?.blocks) ? source.blocks : {};
  // 实时会话的设备决定「随会话常驻」角色住哪（装载落在会话设备上）；账本回填没有设备。
  const cuda = typeof sessionRec?.device === "string" && sessionRec.device.startsWith("cuda");
  const roles: ResidentRole[] = [];
  for (const [role, raw] of Object.entries(bytes)) {
    const value = numberOf(raw);
    const reported = String(residency[role] ?? "");
    const mode = String(loaded?.[`${role}_load_mode`] ?? loadModes[role] ?? "");
    let k = numberOf(loaded?.[`${role}_resident_blocks`]);
    let n = numberOf(loaded?.[`${role}_total_blocks`]);
    const backfilled = blockRec[role];
    if (Array.isArray(backfilled) && backfilled.length === 2) {
      if (k === null) k = numberOf(backfilled[0]);
      if (n === null) n = numberOf(backfilled[1]);
    }
    const partial = /^partial_stream\((\d+)\/(\d+)\)$/.exec(mode);
    if (partial) {
      k = parseInt(partial[1], 10);
      n = parseInt(partial[2], 10);
    }
    let residencyOut = reported;
    let note = "";
    let place: ResidentRole["place"] = "unknown";
    if (partial && k !== null && n !== null && n > 0) {
      // K 块在卡、余块流式住宿主：字节不拆（引擎只记块数），单列不混进卡/内存合计。
      residencyOut = reported || "vram";
      place = "partial";
      note = tf("常驻 {0}/{1}", k, n);
    } else if (mode === "block_stream") {
      residencyOut = reported || "cpu";
      place = "host";
      note = t("流式");
    } else if (mode === "resident") {
      residencyOut = reported || "vram";
      place = "gpu";
    } else if (reported === "cpu") {
      place = "host";
    } else if (reported === "vram") {
      place = "gpu";
    } else if (reported === "off" || released.includes(role)) {
      residencyOut = "off";
    } else {
      // 非政策角色：随会话常驻。实时会话按设备定住哪；账本回填不猜。
      residencyOut = "session";
      if (typeof sessionRec?.device === "string") place = cuda ? "gpu" : "host";
    }
    const fb = numberOf(fileBytes[role]);
    roles.push({
      role,
      gb: value === null ? null : value / 1024 ** 3,
      residency: residencyOut,
      mode,
      blocks: k !== null && n !== null ? { k, n } : null,
      note,
      place,
      loads: numberOf(loads[role]) ?? 0,
      promotes: numberOf(promotes[role]) ?? 0,
      disk_gb: fb === null ? null : fb / 1024 ** 3,
    });
  }
  // 大的在前：一眼看见占显存的那一副；同尺寸按角色名定序 —— 每次重画顺序都不跳。
  roles.sort((a, b) => (b.gb ?? 0) - (a.gb ?? 0) || a.role.localeCompare(b.role));
  const sumOf = (place: ResidentRole["place"]): number =>
    roles.filter((row) => row.place === place).reduce((sum, row) => sum + (row.gb ?? 0), 0);
  const card = sumOf("gpu");
  const host = sumOf("host");
  const shadow = isRecord(loaded?.host_shadow_bytes) ? loaded.host_shadow_bytes : {};
  const shadowBytes = Object.values(shadow)
    .reduce<number>((sum, raw) => sum + (numberOf(raw) ?? 0), 0);
  const peak = numberOf(loaded?.peak_bytes);
  return {
    roles,
    peak_gb: peak === null ? null : peak / 1024 ** 3,
    host_shadow_gb: shadowBytes > 0 ? shadowBytes / 1024 ** 3 : null,
    released,
    card_gb: card > 0 ? card : null,
    host_gb: host > 0 ? host : null,
  };
}

/** 分阶段墙钟（`metrics.stage_seconds`，M21）：按引擎写入的顺序摆（load → condition → …）。 */
export interface StageBar {
  stage: string;
  seconds: number;
  share: number;
  /** 合并行的明细（逐 step 刻度等）：title 用，label 上不挤。 */
  title?: string;
}

export function stageBars(metrics: unknown): StageBar[] {
  const stages = isRecord(metrics) && isRecord(metrics.stage_seconds) ? metrics.stage_seconds : {};
  const rows = Object.entries(stages)
    .map(([stage, raw]) => ({ stage, seconds: numberOf(raw) }))
    .filter((row): row is { stage: string; seconds: number } => row.seconds !== null && row.seconds > 0);
  const total = rows.reduce((sum, row) => sum + row.seconds, 0);
  return rows.map((row) => ({ ...row, share: total > 0 ? row.seconds / total : 0 }));
}

/** 逐段上屏门槛（秒）：短于它的段不上屏（一秒上下不用怎么关注）；
 *  合计与占比仍按全账算 —— 这一层只决定哪几行上屏。 */
export const STAGE_MIN_SECONDS = 1;

export function stageFloor<T extends { seconds: number }>(rows: T[], min: number): T[] {
  return rows.filter((row) => row.seconds >= min);
}

/** 逐 step 刻度（step0/step5/…）并成一条「采样」线：秒数 = 刻度之和（含原 `sampling` 尾段），
 *  逐 step 明细进 title —— 面板上一眼只数阶段，不数刻度。没有 step 行原样返回。 */
export function mergeStepBars(bars: StageBar[]): StageBar[] {
  const isStep = (name: string): boolean => /^step\d+$/.test(name);
  if (!bars.some((bar) => isStep(bar.stage))) return bars;
  const steps = bars.filter((bar) => isStep(bar.stage));
  const sum = steps.reduce((acc, bar) => acc + bar.seconds, 0);
  const sampling = bars.find((bar) => bar.stage === "sampling");
  const detail = steps.map((bar) => `${bar.stage} ${bar.seconds.toFixed(2)}s`).join(" · ");
  const out: StageBar[] = [];
  let placed = false;
  for (const bar of bars) {
    if (isStep(bar.stage)) {
      if (!placed) {
        out.push({ stage: "sampling", seconds: sum + (sampling?.seconds ?? 0), share: 0, title: detail });
        placed = true;
      }
      continue;
    }
    if (bar.stage === "sampling") continue; // 尾段折进合并行，不双计
    out.push(bar);
  }
  const total = out.reduce((acc, bar) => acc + bar.seconds, 0);
  return out.map((bar) => ({ ...bar, share: total > 0 ? bar.seconds / total : 0 }));
}

/**
 * 逐段计时（`metrics.spans`）：阶段机在阶段边界打的 span，比 `stage_seconds` 多出
 * 「卸条件塔 / 卸 DiT / 清缓存池」这几段以前藏在"墙钟 − 阶段和"残差里的时间。
 * 顺序就是流水线顺序（引擎按发生顺序追加），这里不重排。
 */
export interface TimingRow {
  name: string;
  seconds: number;
  share: number;
}

export function timingSpans(metrics: unknown): TimingRow[] {
  const raw = isRecord(metrics) && Array.isArray(metrics.spans) ? metrics.spans : [];
  const rows = raw
    .filter((item): item is Record<string, unknown> => isRecord(item))
    .map((item) => ({ name: String(item.name ?? ""), seconds: numberOf(item.seconds) }))
    // family.* 那几条是引擎内部 span（装载/条件子段），与 load/condition 大段重复，
    // 面板不摆；账本里还在，要看去 timings.jsonl
    .filter((row): row is { name: string; seconds: number } =>
      row.name !== "" && row.seconds !== null && row.seconds > 0
      && !row.name.startsWith("family."));
  const total = rows.reduce((sum, row) => sum + row.seconds, 0);
  return rows.map((row) => ({ ...row, share: total > 0 ? row.seconds / total : 0 }));
}

/** 驻留档的显示名（`session.residency` 的三个值）：引擎说 `vram` / `cpu` / `off`，
 *  页面上要说清「住哪」—— 卡上 = GPU 显存，主机 = 系统内存（pinned 影子）。 */
export function residencyText(value: string | undefined): string {
  const id = String(value ?? "");
  if (id === "vram") return t("GPU 显存");
  if (id === "cpu") return t("主机内存");
  if (id === "off") return t("已卸");
  if (id === "session") return t("随会话常驻");
  return id || "—";
}

/** 资源占用大户一行（`/studio/processes` 的一枚）：名字带 PID；占用 ≥1024 MiB 说 G（一位小数），
 *  否则说 M。读不出的枚不收（不拿 0 冒充）。 */
export interface ProcRow {
  pid: number;
  name: string;
  text: string;
}

export function procRows(list: unknown, field: "ram_mib" | "gpu_mib"): ProcRow[] {
  const rows = (Array.isArray(list) ? list : []).filter(isRecord)
    .map((row) => ({ pid: numberOf(row.pid) ?? 0, name: String(row.name ?? ""), mib: numberOf(row[field]) }))
    .filter((row): row is { pid: number; name: string; mib: number } => row.mib !== null);
  return rows.map((row) => ({
    pid: row.pid,
    name: row.name || "—",
    text: row.mib >= 1024 ? `${(row.mib / 1024).toFixed(1)}G` : `${Math.round(row.mib)}M`,
  }));
}

/** 让卡明账（`health.session.yield`）：闲置让卡事件几条 + 最近一条的原由与时刻；没让过 = null。
 *  驻留账被让卡清空是「账为什么空了」的答案，页面不靠猜。 */
export function yieldFact(session: unknown): string | null {
  if (!isRecord(session) || !isRecord(session.yield)) return null;
  const count = numberOf(session.yield.count);
  if (count === null || count <= 0) return null;
  const last = isRecord(session.yield.last) ? session.yield.last : null;
  const reason = last ? String(last.reason ?? "") : "";
  const at = last ? numberOf(last.at) : null;
  const when = at === null ? "" : hhmmss(at);
  return tf("闲置让卡 {0} 次 · 最近 {1}{2}", count, reason || "—",
            when ? ` @ ${when}` : "");
}

/** 本地 时:分:秒（让卡账的时刻列；view 层 clockOf 的纯函数版）。 */
function hhmmss(epochSec: number): string {
  const d = new Date(epochSec * 1000);
  const pad = (n: number): string => String(n).padStart(2, "0");
  return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

/** 驻留流水账事件名（引擎 `session.residency_log` 的 event）→ 页面文案。 */
export function logEventLabel(event: string): string {
  if (event === "load") return t("磁盘装载");
  if (event === "promote") return t("升回");
  if (event === "keep") return t("落档");
  if (event === "release") return t("卸除");
  if (event === "stream") return t("流式档");
  if (event === "rebalance") return t("重夹");
  if (event === "yield") return t("让卡");
  return event || "—";
}

/** 驻留流水账一行（引擎 `residency_log` 条目）：t = 会话起算秒（相对时间）；
 *  at = 墙钟秒（绝对时间，与让卡账同口径；老账本行没落 = null 不编）；
 *  label = 事件中文；detail = 该事件的明细串（字节 / 档位 / K/N / 释放量）。 */
export interface ResidencyLogRow {
  t: number;
  at: number | null;
  event: string;
  label: string;
  role: string;
  detail: string;
}

/** 流水账归一化：`source` 可以是会话对象（取 `.residency_log`）、账本指标行
 *  （`timing_ledger` 回填，同键）或裸数组。返回**时间序**（旧的在前、新的在底）——
 *  与日志面板同纪律，自动滚动跟最新一条。 */
export function residencyLogRows(source: unknown): ResidencyLogRow[] {
  const raw = isRecord(source) ? source.residency_log : source;
  const list = Array.isArray(raw) ? raw : [];
  return list
    .filter(isRecord)
    .map((row): ResidencyLogRow | null => {
      const event = String(row.event ?? "");
      if (event === "") return null;
      const gib = numberOf(row.gib);
      const freed = numberOf(row.freed_gib);
      const est = numberOf(row.est_mib);
      const budget = numberOf(row.budget_mib);
      const pinned = row.pinned === true;
      const ramFreed = numberOf(row.ram_freed_gib);
      const vramFreed = numberOf(row.vram_freed_gib);
      let detail = "";
      if (event === "load") {
        detail = [gib !== null ? `${gib}G` : "", String(row.mode ?? "")].filter(Boolean).join(" · ");
      } else if (event === "promote") {
        detail = pinned ? t("pinned") : t("非 pinned");
      } else if (event === "keep") {
        detail = [
          residencyText(String(row.want ?? "")),
          freed !== null ? tf("释放 {0}G", freed) : "",
          pinned ? t("pinned") : "",
        ].filter(Boolean).join(" · ");
      } else if (event === "release") {
        detail = freed !== null ? tf("释放 {0}G", freed) : "";
      } else if (event === "stream") {
        detail = [
          String(row.mode ?? ""),
          est !== null ? `${est}M` : "",
          budget !== null ? tf("预算 {0}M", budget) : "",
        ].filter(Boolean).join(" · ");
      } else if (event === "rebalance") {
        const k = numberOf(row.k);
        const n = numberOf(row.n);
        detail = k !== null && n !== null ? `${k}/${n}` : "";
      } else if (event === "yield") {
        detail = [
          String(row.reason ?? ""),
          ramFreed !== null ? tf("内存 {0}G", ramFreed) : "",
          vramFreed !== null ? tf("显存 {0}G", vramFreed) : "",
        ].filter(Boolean).join(" · ");
      }
      return {
        t: numberOf(row.t) ?? 0,
        at: numberOf(row.at),
        event, label: logEventLabel(event),
        role: String(row.role ?? ""), detail,
      };
    })
    .filter((row): row is ResidencyLogRow => row !== null);
}

/** 计时账落点（`metrics.timing_log`）：引擎把这一发追加进 `timings.jsonl` 的那份路径。 */
export function timingLogPath(metrics: unknown): string {
  if (!isRecord(metrics)) return "";
  return String(metrics.timing_log ?? "");
}

/** 一发作业的步速：**只认采样段**。
 *
 * 运行中：引擎在跑动期间把部分账拷进作业快照（`step_seconds` 一步完成即追加、
 * `mean_step_seconds` 同步累计）—— 每步完成即给出，运行中优先吃这一份；
 * 快照拿不到才退 SSE 采到的采样窗口。终态吃 `metrics.mean_step_seconds`。
 *
 * 为什么不拿「起跑到现在」折算：那一段含装载与条件编码（实测冷跑 30 s 级），把它除进步数
 * 得到的是假速度。运行中拿不到采样刻度时给 null（那一格先空着），不用墙钟冒充。
 */
export interface JobSpeed {
  sec_per_step: number | null;
  steps_per_sec: number | null;
  steps: number;
  step: number;
  source: "metrics" | "sampling" | "none";
}

/** 运行中作业的采样窗口（监控页从 SSE 的 `stage="denoise"` 首末两拍算出来）。 */
export interface TimingWindow {
  seconds: number;
  steps: number;
}

export function jobSpeed(job: JobSnapshot | null, window?: TimingWindow | null): JobSpeed {
  const step = Number(job?.step) || 0;
  const steps = Number(job?.steps) || 0;
  if (!job) return { sec_per_step: null, steps_per_sec: null, steps, step, source: "none" };
  const metrics = isRecord(job.metrics) ? job.metrics : {};
  const mean = numberOf(metrics.mean_step_seconds);
  // 运行中优先吃引擎的即时账（每步完成即追加的均值）；拿不到才退 SSE 采样窗口。
  if (job.status === "running") {
    if (mean !== null && mean > 0) {
      return { sec_per_step: mean, steps_per_sec: 1 / mean, steps, step, source: "sampling" };
    }
    if (window && window.steps >= 1 && window.seconds > 0) {
      const seconds = window.seconds / window.steps;
      return { sec_per_step: seconds, steps_per_sec: 1 / seconds, steps, step, source: "sampling" };
    }
    return { sec_per_step: null, steps_per_sec: null, steps, step, source: "none" };
  }
  if (mean !== null && mean > 0) {
    return { sec_per_step: mean, steps_per_sec: 1 / mean, steps, step, source: "metrics" };
  }
  return { sec_per_step: null, steps_per_sec: null, steps, step, source: "none" };
}

/** 四段的阶段名：解码件的装载算「解码」那一段，`装载` 只留 DiT 与条件件。 */
// 旧 sidecar 兼容：denoiser_load（改名前的阶段名）也计进「装载」段，老行不空。
export const LOAD_STAGES = ["dit_load", "denoiser_load", "condition_load"] as const;
export const DECODE_STAGES = ["decode_load", "decode"] as const;

/** 四段墙钟（秒）：装载 / 条件编码 / 采样 / 解码 —— 速度只按采样算，其余三段照样要看得见。 */
export interface PhaseSeconds {
  load: number | null;
  condition: number | null;
  sampling: number | null;
  decode: number | null;
}

function spanTotal(spans: unknown, pick: (name: string) => boolean): number | null {
  let total = 0;
  let seen = false;
  for (const item of Array.isArray(spans) ? spans : []) {
    if (!isRecord(item)) continue;
    if (!pick(String(item.name ?? ""))) continue;
    const value = numberOf(item.seconds);
    if (value !== null) {
      total += value;
      seen = true;
    }
  }
  return seen ? total : null;
}

function stageTotal(stages: Record<string, unknown>, pick: (key: string) => boolean): number | null {
  let total = 0;
  let seen = false;
  for (const [key, raw] of Object.entries(stages)) {
    if (!pick(key)) continue;
    const value = numberOf(raw);
    if (value !== null) {
      total += value;
      seen = true;
    }
  }
  return seen ? total : null;
}

/**
 * 四段墙钟：账本回填的 `metrics.phases` 优先；没有就现场算 ——
 * `spans` 优先（阶段机在边界上打的，采样段是整段 `sampling`），老 sidecar 退回 `stage_seconds`
 * （采样 = `sampling` + 逐 `stepN` 刻度之和；引擎的 `step0` 里含首步预热，别漏）。
 */
export function phaseSeconds(metrics: unknown): PhaseSeconds {
  const bag = isRecord(metrics) ? metrics : {};
  const reported = isRecord(bag.phases) ? bag.phases : null;
  if (reported) {
    const out: PhaseSeconds = {
      load: numberOf(reported.load), condition: numberOf(reported.condition),
      sampling: numberOf(reported.sampling), decode: numberOf(reported.decode),
    };
    if (out.load !== null || out.condition !== null || out.sampling !== null || out.decode !== null) {
      return out;
    }
  }
  const stages = isRecord(bag.stage_seconds) ? bag.stage_seconds : {};
  const spans = bag.spans;
  let condition = spanTotal(spans, (name) => name === "condition");
  if (condition === null) condition = stageTotal(stages, (key) => key === "condition");
  let sampling = spanTotal(spans, (name) => name === "sampling");
  if (sampling === null) sampling = stageTotal(stages, (key) => key === "sampling" || key.startsWith("step"));
  let decode = spanTotal(spans, (name) => name === "decode" || name === "load.decode_load");
  if (decode === null) decode = stageTotal(stages, (key) => (DECODE_STAGES as readonly string[]).includes(key));
  let load = spanTotal(spans, (name) => name.startsWith("load.") && name !== "load.decode_load");
  if (load === null) load = stageTotal(stages, (key) => (LOAD_STAGES as readonly string[]).includes(key));
  return { load, condition, sampling, decode };
}

/** 最近一发里逐步的墙钟（`metrics.step_seconds`）：spark 那一条逐 step 曲线。 */
export function stepSeries(job: JobSnapshot | null): number[] {
  const metrics = isRecord(job?.metrics) ? job.metrics : {};
  const raw = metrics.step_seconds;
  if (!Array.isArray(raw)) return [];
  return raw.map((value) => numberOf(value))
    .filter((value): value is number => value !== null && value > 0);
}

/** 温度的颜色档：80 °C / 90 °C 两档，读不到不变色。 */
export function tempLevel(celsius: number | null): "" | "warn" | "crit" {
  if (celsius === null) return "";
  if (celsius >= GPU_TEMP_CRIT_C) return "crit";
  if (celsius >= GPU_TEMP_WARN_C) return "warn";
  return "";
}

/** 近期作业表的一行：状态与家族的文字吃 `tasks-view.ts` 那一份（不写第二张标签表）。 */
export interface JobRow {
  id: string;
  at_sec: number;
  status: string;
  status_label: string;
  family: string;
  /** 引擎提供方（neolab / tela / comfyui）：外部家的错误要认得出是哪家。 */
  provider: string;
  kind: string;
  step: number;
  steps: number;
  sec_per_step: number | null;
  /** 四段墙钟（装载 / 条件编码 / 采样 / 解码）：装载这几段可能比采样还大，必须看得见。 */
  phases: PhaseSeconds;
  peak_gb: number | null;
  /** 峰值显存超卡物理容量 = WDDM 溢页到宿主内存（慢得不明不白的常见根因）。 */
  spill: boolean;
  elapsed_ms: number;
  code: string;
  error: string;
}

export function jobRows(jobs: JobSnapshot[], caps: Caps | null, limit = 12,
                        windows?: Map<string, TimingWindow>,
                        vram_total_bytes: number | null = null): JobRow[] {
  return [...jobs]
    .sort((a, b) => (Number(b.created) || 0) - (Number(a.created) || 0))
    .slice(0, Math.max(1, Math.round(limit)))
    .map((job) => {
      const metrics = isRecord(job.metrics) ? job.metrics : {};
      const speed = jobSpeed(job, windows?.get(job.id));
      const peak = numberOf(metrics.peak_bytes);
      return {
        id: job.id,
        at_sec: Number(job.created) || 0,
        status: job.status,
        status_label: jobStatusLabel(job.status),
        family: jobFamilyLabel(job.family, caps),
        // 实时引擎作业没这枚 = neolab（providerOf 同口径）：表里不拿空串冒充「认不出」。
        provider: String(job.provider || "neolab"),
        kind: jobKindLabel(job.kind),
        step: Number(job.step) || 0,
        steps: Number(job.steps) || 0,
        sec_per_step: speed.sec_per_step,
        phases: phaseSeconds(job.metrics),
        peak_gb: peak === null ? null : peak / 1024 ** 3,
        spill: peak !== null && vram_total_bytes !== null && peak > vram_total_bytes,
        elapsed_ms: jobElapsedMs(job),
        code: String(job.code ?? ""),
        error: String(job.error ?? ""),
      };
    });
}

/** 耗时说人话：直接吃 `tasks-view.formatElapsed`（与队列面板同一套口径）。 */
export function elapsedLabel(ms: number): string {
  return formatElapsed(ms);
}

/** 引擎状态徽标：在线 / 装配中 / 已停止 / 认不出的码原样上屏。 */
export interface EnginePhase {
  tone: "ok" | "warn" | "bad";
  label: string;
  detail: string;
}

export function enginePhase(
  error: { code?: string; message?: string } | null,
  health: { cuda?: boolean; device?: string } | null,
): EnginePhase {
  if (!error) {
    return {
      tone: "ok",
      label: t("引擎在线"),
      detail: health?.cuda ? String(health.device ?? "") : t("CUDA 不可用"),
    };
  }
  const code = String(error.code ?? "");
  const message = String(error.message ?? "");
  if (code === "engine_starting") return { tone: "warn", label: t("装配中"), detail: message };
  if (code === "service_unreachable") {
    return { tone: "bad", label: t("引擎已停止"), detail: t("服务不可达：起服务之后这里才有读数") };
  }
  return { tone: "warn", label: code || t("异常"), detail: message };
}

/** 遥测来源的明账：`nvml` / `nvidia-smi` / `unavailable`（其余码原样交回）。 */
export function sourceLabel(source: string | undefined): string {
  const id = String(source ?? "");
  if (id === "nvml") return t("NVML（驱动）");
  if (id === "nvidia-smi") return t("nvidia-smi（子进程）");
  if (id === "tasklist") return t("tasklist（子进程）");
  if (id === "perf-counter") return t("GPU 性能计数器");
  if (id === "unavailable") return t("读不到");
  return id || t("读不到");
}

export interface SnapshotInput {
  at: Date;
  phase: EnginePhase;
  telemetry: Telemetry | null;
  /** `/engine/health` 的 `session`（驻留账那一块）。 */
  session: unknown;
  /** 驻留账的历史回填源（与面板同一条：引擎账为空时吃最近一发的 timings 回填）。 */
  ledger?: ResidentLedger | null;
  lastJob: JobSnapshot | null;
}

/** 诊断摘要（「复制摘要」那颗钮的正文）：几行能读完，口径与页面同一份。 */
export function snapshotText(input: SnapshotInput): string {
  const gpus = input.telemetry?.gpus ?? [];
  const lines: string[] = [
    tf("Neo-Studio 监控快照 · {0}", input.at.toLocaleString()),
    tf("引擎：{0} · {1}", input.phase.label, input.phase.detail || "—"),
  ];
  const vramUsed = aggregate(gpus, "mem_used_mb", "sum") ?? numberOf(input.telemetry?.vram_used_mb);
  const vramTotal = aggregate(gpus, "mem_total_mb", "sum") ?? numberOf(input.telemetry?.vram_total_mb);
  lines.push(vramUsed === null || vramTotal === null
    ? t("显存：读不到")
    : tf("显存：{0} / {1}（{2}）", fmtMib(vramUsed), fmtMib(vramTotal), sourceLabel(input.telemetry?.source)));
  const ramUsed = numberOf(input.telemetry?.ram_used_mb);
  const ramTotal = numberOf(input.telemetry?.ram_total_mb);
  if (ramUsed !== null && ramTotal !== null) {
    lines.push(tf("内存：{0} / {1}", fmtMib(ramUsed), fmtMib(ramTotal)));
  }
  const parts: string[] = [];
  const util = aggregate(gpus, "util_pct", "mean");
  const temp = aggregate(gpus, "temp_c", "max");
  const power = aggregate(gpus, "power_w", "sum");
  const fan = aggregate(gpus, "fan_pct", "max");
  const clock = aggregate(gpus, "clock_mhz", "max");
  if (util !== null) parts.push(tf("利用率 {0}%", util.toFixed(0)));
  if (temp !== null) parts.push(tf("温度 {0} °C", temp.toFixed(0)));
  if (power !== null) parts.push(tf("功耗 {0} W", power.toFixed(1)));
  if (fan !== null) parts.push(tf("风扇 {0}%", fan.toFixed(0)));
  if (clock !== null) parts.push(tf("时钟 {0} MHz", clock.toFixed(0)));
  if (parts.length) lines.push(tf("GPU：{0}", parts.join(" · ")));
  const cpu = numberOf(input.telemetry?.cpu_util_pct);
  const cores = numberOf(input.telemetry?.cpu_cores);
  if (cpu !== null) {
    lines.push(cores === null ? tf("CPU：{0}%", cpu.toFixed(1))
      : tf("CPU：{0}%（{1} 逻辑核）", cpu.toFixed(1), Math.round(cores)));
  }
  const gen = aggregate(gpus, "pcie_gen", "max");
  const width = aggregate(gpus, "pcie_width", "max");
  const genMax = aggregate(gpus, "pcie_gen_max", "max");
  const widthMax = aggregate(gpus, "pcie_width_max", "max");
  if (gen !== null && width !== null) {
    const current = tf("Gen{0}×{1}", gen, width);
    lines.push(genMax === null || widthMax === null
      ? tf("PCIe：{0}", current)
      : tf("PCIe：{0}（上限 {1}）", current, tf("Gen{0}×{1}", genMax, widthMax)));
  }
  const report = residentRows(input.session, input.ledger ?? null);
  if (report.roles.length) {
    const text = report.roles
      .map((role) => `${role.role} → ${residencyText(role.residency)}`
        + `${role.note ? ` · ${role.note}` : ""}`
        + ` ${role.gb === null ? "—" : `${role.gb.toFixed(1)}G`}`)
      .join(" · ");
    lines.push(tf("驻留：{0}", text));
  }
  const bars = stageBars(input.lastJob?.metrics);
  if (bars.length) {
    lines.push(tf("分阶段：{0}", bars.map((bar) => `${bar.stage} ${bar.seconds.toFixed(2)}s`).join(" · ")));
  }
  const spans = timingSpans(input.lastJob?.metrics);
  if (spans.length) {
    lines.push(tf("逐段：{0}", spans.map((row) => `${row.name} ${row.seconds.toFixed(2)}s`).join(" · ")));
  }
  const logPath = timingLogPath(input.lastJob?.metrics);
  if (logPath) lines.push(tf("计时账：{0}", logPath));
  const speed = jobSpeed(input.lastJob);
  if (input.lastJob && speed.sec_per_step !== null) {
    const steps = speed.steps > 0 ? `${speed.step}/${speed.steps}` : "—";
    lines.push(tf("最近一发：{0} · {1} 步 · {2} s/步",
      jobStatusLabel(input.lastJob.status), steps, speed.sec_per_step.toFixed(2)));
  }
  return lines.join("\n");
}

/** 「状态变化」块的一行（新在前）：时间 · 腿 · from→to · 码/文案。 */
export interface ProviderChangeRow {
  ts: string;
  leg: string;
  from: string;
  to: string;
  code: string;
  message: string;
  /** 一行文字（视图层前缀时间）：`腿 · from→to · 码/文案`。 */
  text: string;
}

/** 变化账条目归一成显示行：认不出的行不收（不拿空串冒充）；detail 有码带码、有文案带文案。 */
export function providerChangeRows(entries: unknown): ProviderChangeRow[] {
  const list = Array.isArray(entries) ? entries : [];
  return list
    .filter(isRecord)
    .map((row) => {
      const leg = String(row.leg ?? "");
      const from = String(row.from ?? "");
      const to = String(row.to ?? "");
      const code = String(row.code ?? "");
      const message = String(row.message ?? "");
      const detail = [code, message].filter(Boolean).join(" · ");
      return {
        ts: String(row.ts ?? ""),
        leg, from, to, code, message,
        text: `${leg || "—"} · ${from || "?"}→${to || "?"}${detail ? ` · ${detail}` : ""}`,
      };
    });
}

/** 「能力状态」块的一行（GET /studio/features 的读侧形状）：动作归一成三形（补缺 / 深链 / 无）。 */
export interface FeatureRowView {
  id: string;
  kind: string;
  tier: string;
  label: string;
  state: string;
  detail: string;
  actionKind: "fetch_family" | "jump" | "";
  /** fetch_family 的家族名（补缺钮入队用）。 */
  family: string;
  /** jump 的深链（`#/settings?tab=x` / `#/models`）。 */
  href: string;
}

/** 能力行归一：认不出的行不收；动作缺 = 空形（不编钮）。 */
export function featureRows(features: unknown): FeatureRowView[] {
  const list = Array.isArray(features) ? features : [];
  return list
    .filter(isRecord)
    .map((row) => {
      const action = isRecord(row.action) ? row.action : null;
      const rawKind = action ? String(action.kind ?? "") : "";
      const actionKind = rawKind === "fetch_family" || rawKind === "jump" ? rawKind : "";
      return {
        id: String(row.id ?? ""),
        kind: String(row.kind ?? ""),
        tier: String(row.tier ?? ""),
        label: String(row.label ?? ""),
        state: String(row.state ?? ""),
        detail: String(row.detail ?? ""),
        actionKind,
        family: action ? String(action.family ?? "") : "",
        href: action ? String(action.href ?? "") : "",
      };
    });
}

/** 能力状态的色档：ok 绿 / broken 红 / missing 与 not_started 黄 / 其余中性（不粉饰）。 */
export function featureStateTone(state: string): "ok" | "warn" | "bad" | "" {
  if (state === "ok") return "ok";
  if (state === "broken") return "bad";
  if (state === "missing" || state === "not_started") return "warn";
  return "";
}

/** tier 的人话：default 缺省 / optional 可选 / experimental 实验（认不出的原样上屏）。 */
export function featureTierLabel(tier: string): string {
  if (tier === "default") return t("缺省");
  if (tier === "optional") return t("可选");
  if (tier === "experimental") return t("实验");
  return tier;
}



