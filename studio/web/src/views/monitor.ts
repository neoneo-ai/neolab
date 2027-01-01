/**
 * 监控页：引擎 / 显存 / 资源占用大户 / 驻留 / 分阶段 / 近期作业 / 日志，一整页。
 *
 * 信息架构照 Strata 的 Monitor（Strata 项目 `app/host/src/screens/Monitor.tsx`）：
 * 状态条 + 读数卡 + 资源占用大户 / 驻留账 / 分阶段 / 近期作业；数据面换成本引擎的契约
 * （`/studio/telemetry`、`/studio/processes`、`/engine/health`、`/engine/jobs`、`/studio/tasks`）。
 * 日志面板吃 `/studio/logs`（host 诊断日志环：引擎 stderr / 外部 provider 错误 / 生命周期，
 * 错误自带引擎标识）—— 作业表里的错误码在这份账里能翻到出处。
 *
 * 生命周期照 `views/models.ts` 的取件轮询与 `queue-panel.ts` 的显存轮询同一条：
 * 3s 一发，页面不可见（`visibilityState === "hidden"`）不采，离开页面（`neo:page-leave`）立刻停表。
 * 类名 `.ns-monitor*`，色值只吃 `--ns-*` token，不引第二套色板。
 */
import { engine, openDir, openJobEvents, studio, type Caps, type EngineHealth, type JobSnapshot, type StudioLogLine, type StudioProcesses, type StudioTaskRow } from "../engine";
import { clear, el, toast } from "../ui";
import { icon } from "../lib/icons";
import { t, tf } from "../lib/i18n";
import { errText } from "../composer";
import { fmtMib, jobStatusLabel, memFreedText, seedJobs } from "../lib/tasks-view";
import {
  GPU_TEMP_CRIT_C, MONITOR_POLL_MS, aggregate, elapsedLabel, enginePhase, featureRows,
  featureStateTone, featureTierLabel, jobRows, jobSpeed,
  mergeStepBars, numberOf,
  STAGE_MIN_SECONDS, procRows, providerChangeRows, pushSample, ratioLevel, residentRows,
  residencyLogRows, residencyText,
  sampleOf, seriesOf,
  snapshotText, sourceLabel, sparkPaths, stageBars, stageFloor, stepSeries, tempLevel,
  timingLogPath, timingSpans, vramLevel,
  yieldFact,
  type EnginePhase, type FeatureRowView, type JobRow, type MonitorSample, type ProcRow,
  type ProviderChangeRow, type ResidencyLogRow, type Telemetry, type TimingWindow,
} from "../lib/monitor-view";

/** 分阶段的显示名（引擎写的是契约串，页面上补一句人话；认不出的原样上屏）。 */
const STAGE_LABEL: Record<string, string> = {
  load: t("装载"),
  condition: t("条件编码"),
  denoise: t("采样"),
  decode: t("解码"),
};

/** 逐段 span 的显示名（引擎在阶段机里打的名字；认不出的原样上屏，title 里留契约名）。 */
const SPAN_LABEL: Record<string, string> = {
  "load.dit_load": t("装载 · DiT"),
  "load.condition_load": t("装载 · 条件件"),
  "load.decode_load": t("装载 · 解码件"),
  condition: t("条件编码"),
  sampling: t("采样"),
  decode: t("解码"),
  "release.te": t("卸条件塔"),
  "release.dit": t("卸 DiT"),
  "lora.apply": t("挂 LoRA"),
  "lora.release": t("卸 LoRA"),
  "trim.pool": t("清缓存池"),
};

interface MonitorState {
  telemetry: Telemetry | null;
  health: EngineHealth | null;
  healthError: { code?: string; message?: string } | null;
  jobs: JobSnapshot[];
  history: StudioTaskRow[];
  samples: MonitorSample[];
  caps: Caps | null;
  /** 诊断日志环的最近几条（`/studio/logs`；旧的在前）。 */
  logs: StudioLogLine[];
  /** 日志落盘路径（面板脚注显示；读侧失败时留着上一发的）。 */
  logPath: string;
  /** 日志搜索过滤词（空 = 不过滤）。 */
  logFilter: string;
  /** 资源占用大户（`/studio/processes`；读不到 = null，面板空着不编数）。 */
  procs: StudioProcesses | null;
  /** 状态变化账（`/studio/providers/changes`；新在前；读不到留空不编）。 */
  changes: ProviderChangeRow[];
  /** 能力开通状态面（`/studio/features`；30s 一拍 + 挂载即取；读不到留空不编）。 */
  features: FeatureRowView[];
  at: number;
}

/** 日志面板一次取的条数（环上限 500，面板铺最近这一截；滚动可见更早的）。 */
const LOG_TAIL = 500;

/** 能力状态面的取数节拍：30s 一拍（与宿主健康巡检同节拍）+ 挂载即取 + 刷新钮即刻。 */
const FEATURES_FETCH_MS = 30_000;

/** 一张读数卡的把手：值 / 单位 / 副读数 / spark 只更新文本与路径，不重建骨架。 */
interface CardRefs {
  root: HTMLElement;
  value: HTMLElement;
  unit: HTMLElement;
  sub: HTMLElement;
  spark: SVGSVGElement;
}

function stageLabel(stage: string): string {
  return STAGE_LABEL[stage] ?? stage;
}

function spanLabel(name: string): string {
  return SPAN_LABEL[name] ?? name;
}

/** 采样行 hover 明细：首遍 / 精修两阶段拆开（精修是 sampling 的子段，账本单列）。 */
function samplingTitle(spans: { name: string; seconds: number }[]): string | undefined {
  const row = spans.find((s) => s.name === "sampling");
  if (!row) return undefined;
  const refine = spans.find((s) => s.name === "two_pass.refine")?.seconds ?? 0;
  return refine > 0
    ? `${row.seconds.toFixed(2)}s = first pass ${(row.seconds - refine).toFixed(2)}s + refine ${refine.toFixed(2)}s`
    : `${row.seconds.toFixed(2)}s`;
}

/** 本地时:分:秒（作业表与状态条那一行）。 */
function clockOf(epochSec: number): string {
  const d = new Date(epochSec * 1000);
  const pad = (n: number): string => String(n).padStart(2, "0");
  return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

function sampledAt(ms: number): string {
  return ms > 0 ? clockOf(ms / 1000) : "—";
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export async function renderMonitor(host: HTMLElement): Promise<void> {
  clear(host);
  const state: MonitorState = {
    telemetry: null, health: null, healthError: null,
    jobs: [], history: [], samples: [], caps: null, logs: [], logPath: "", logFilter: "",
    procs: null, changes: [], features: [], at: 0,
  };
  let stopped = false;
  let timer: number | null = null;
  /** 能力状态面取数：上次取的时刻 + 刷新钮置的即刻取旗标。 */
  let featuresAt = 0;
  let forceFeatures = false;
  /** 运行中作业的采样窗口（SSE 里 `stage="denoise"` 的首末两拍）：速度只按这一段算。 */
  const sampling = new Map<string, { t0: number; step0: number; lastT: number; lastStep: number }>();
  const streams = new Map<string, () => void>();

  /* ---------- 骨架 ---------- */
  const strip = el("div", { class: "ns-monitor-strip" });
  const cardsHost = el("div", { class: "ns-monitor-cards" });
  const residentHost = el("div", { class: "ns-monitor-panel-body" });
  const stagesHost = el("div", { class: "ns-monitor-panel-body" });
  const procsHost = el("div", { class: "ns-monitor-panel-body" });
  const jobsHost = el("div", { class: "ns-monitor-panel-body" });
  const featuresHost = el("div", { class: "ns-monitor-panel-body" });
  const changesHost = el("div", { class: "ns-monitor-panel-body" });
  const logView = el("div", { class: "ns-monitor-logview" });
  const logPathFoot = el("p", { class: "ns-monitor-foot ns-monitor-log" });

  const unloadBtn = el("button", {
    class: "btn btn-ghost", attrs: { type: "button", title: t("卸掉引擎里常驻的权重，把显存还回来") }, text: t("卸载模型"),
  });
  const restartBtn = el("button", {
    class: "btn btn-ghost",
    attrs: { type: "button", title: t("重启引擎子进程（清内存会话与驻留账，引擎端口会换）") },
    text: t("重启引擎"),
  });
  const copyBtn = el("button", {
    class: "btn btn-ghost", attrs: { type: "button", title: t("把这一屏的读数复制成几行文字") }, text: t("复制摘要"),
  });
  const refreshBtn = el("button", {
    class: "btn btn-ghost", attrs: { type: "button", title: t("立刻重读一次") }, text: t("刷新"),
  });
  const dirBtn = el("button", {
    class: "btn btn-ghost", attrs: { type: "button", title: t("在资源管理器里打开产物目录") }, text: t("输出目录"),
  });
  const logDirBtn = el("button", {
    class: "btn btn-ghost", attrs: { type: "button", title: t("在资源管理器里打开日志目录") }, text: t("打开日志目录"),
  });
  const logCopyBtn = el("button", {
    class: "btn btn-ghost", attrs: { type: "button", title: t("复制当前显示的日志行") }, text: t("复制日志"),
  });
  const logSearch = el("input", {
    class: "ns-monitor-log-search",
    attrs: { type: "text", placeholder: t("搜索日志…") },
  });

  /** 日志面板的滚动粘性：用户往上翻旧行时不把他拽回底部；贴着底就随新线跟进。 */
  let logStick = true;
  logView.addEventListener("scroll", () => {
    const gap = logView.scrollHeight - logView.scrollTop - logView.clientHeight;
    logStick = gap < 40;
  });

  /** 驻留流水的滚动粘性：与日志面板同纪律 —— 往上翻旧行不拽回底部；贴着底就跟最新条。
   *  流水容器每轮重画重建，监听器随建随挂；标志跨重画留存。 */
  let resLogStick = true;

  host.appendChild(el("div", { class: "ns-monitor" }, [
    el("header", { class: "ns-monitor-head" }, [
      el("div", { class: "ns-monitor-head-main" }, [
        el("h1", { class: "ns-monitor-title", text: t("监控") }),
        el("p", { class: "ns-monitor-sub", text: tf("引擎 · 显存 · 驻留 · 作业 · 每 {0} 秒刷新", MONITOR_POLL_MS / 1000) }),
      ]),
      el("div", { class: "ns-monitor-actions" }, [unloadBtn, restartBtn, copyBtn, refreshBtn, dirBtn]),
    ]),
    strip,
    cardsHost,
    el("section", { class: "ns-monitor-panel ns-monitor-panel-wide" }, [
      el("h2", { class: "ns-monitor-panel-title", text: t("资源占用大户") }),
      el("p", { class: "ns-monitor-panel-note", text: t("本地占用显存与主机内存最大的几枚进程；显存轴读 Windows 性能计数器（WDDM 视图，含图形进程），读不到退 nvidia-smi（只 CUDA 计算进程）；neolab 引擎按命令行认出") }),
      procsHost,
    ]),
    el("div", { class: "ns-monitor-panels" }, [
      el("section", { class: "ns-monitor-panel" }, [
        el("h2", { class: "ns-monitor-panel-title", text: t("驻留账") }),
        el("p", { class: "ns-monitor-panel-note", text: t("每个角色现在住哪（GPU 显存 / 主机内存 / 已卸）、占多少；装载 / 升回是本会话累计次数（升回 = 从主机内存搬回 GPU）") }),
        residentHost,
      ]),
      el("section", { class: "ns-monitor-panel" }, [
        el("h2", { class: "ns-monitor-panel-title", text: t("分阶段耗时") }),
        el("p", { class: "ns-monitor-panel-note", text: t("最近一发作业的逐段墙钟；仅显示1秒以上的段") }),
        stagesHost,
      ]),
    ]),
    el("section", { class: "ns-monitor-panel ns-monitor-panel-wide" }, [
      el("h2", { class: "ns-monitor-panel-title", text: t("近期作业") }),
      el("p", { class: "ns-monitor-panel-note", text: t("实时队列 + 持久历史，新的在前；错误码原样上屏") }),
      jobsHost,
    ]),
    el("section", { class: "ns-monitor-panel ns-monitor-panel-wide" }, [
      el("h2", { class: "ns-monitor-panel-title", text: t("能力状态") }),
      el("p", { class: "ns-monitor-panel-note", text: t("功能开通与好坏（与设置页「本机能力」是两个维度）：模型家族缺件行摆「补缺」钮——点击入队取件 hub，入队即明账；坏行 detail 原样上屏不粉饰") }),
      featuresHost,
    ]),
    el("section", { class: "ns-monitor-panel ns-monitor-panel-wide" }, [
      el("h2", { class: "ns-monitor-panel-title", text: t("状态变化") }),
      el("p", { class: "ns-monitor-panel-note", text: t("provider / 引擎健康巡检的漂移账：只在状态变化时记一条（新在前）；没配置的家不探不记") }),
      changesHost,
    ]),
    el("section", { class: "ns-monitor-panel ns-monitor-panel-wide" }, [
      el("div", { class: "ns-monitor-panel-head" }, [
        el("h2", { class: "ns-monitor-panel-title", text: t("日志") }),
        el("div", { class: "ns-monitor-log-actions" }, [logSearch, logCopyBtn, logDirBtn]),
      ]),
      el("p", { class: "ns-monitor-panel-note", text: t("主机与引擎的诊断日志（引擎 stderr / 外部 provider 错误 / 生命周期）；错误自带引擎标识，一眼认得出是哪家") }),
      logView,
      logPathFoot,
    ]),
    el("p", { class: "ns-monitor-hint", text: t("读数出自服务进程（NVML / nvidia-smi）与引擎契约；读不到就是「—」，不编数。") }),
  ]));

  /* ---------- 读数卡 ---------- */
  const cardSpecs: { id: string; label: string; iconName: string }[] = [
    { id: "vram", label: t("显存"), iconName: "layers" },
    { id: "util", label: t("GPU 利用率"), iconName: "gauge" },
    { id: "temp", label: t("GPU 温度"), iconName: "thermometer" },
    { id: "power", label: t("GPU 功耗"), iconName: "bolt" },
    { id: "clock", label: t("风扇 / 时钟"), iconName: "clock" },
    { id: "ram", label: t("内存"), iconName: "cube" },
    { id: "pcie", label: t("PCIe 链路"), iconName: "plug" },
    { id: "cpu", label: t("CPU"), iconName: "cpu" },
    { id: "disk", label: t("磁盘"), iconName: "save" },
    { id: "speed", label: t("作业步速"), iconName: "play" },
  ];
  const cards = new Map<string, CardRefs>();
  for (const spec of cardSpecs) {
    const value = el("span", { class: "ns-monitor-card-value", text: "—" });
    const unit = el("span", { class: "ns-monitor-card-unit" });
    const sub = el("span", { class: "ns-monitor-card-sub" });
    const spark = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    spark.setAttribute("viewBox", "0 0 100 32");
    spark.setAttribute("preserveAspectRatio", "none");
    spark.setAttribute("class", "ns-monitor-spark");
    spark.setAttribute("role", "img");
    // 渐变定义：从 ok 色（绿）到透明，用于 spark 区域填充（通用 ID，所有卡共用）。
    const defs = document.createElementNS("http://www.w3.org/2000/svg", "defs");
    const gradient = document.createElementNS("http://www.w3.org/2000/svg", "linearGradient");
    gradient.setAttribute("id", "sparkGradient");
    gradient.setAttribute("x1", "0");
    gradient.setAttribute("y1", "0");
    gradient.setAttribute("x2", "0");
    gradient.setAttribute("y2", "1");
    const stop1 = document.createElementNS("http://www.w3.org/2000/svg", "stop");
    stop1.setAttribute("offset", "0%");
    stop1.setAttribute("stop-color", "var(--ns-ok)");
    stop1.setAttribute("stop-opacity", "0.6");
    const stop2 = document.createElementNS("http://www.w3.org/2000/svg", "stop");
    stop2.setAttribute("offset", "100%");
    stop2.setAttribute("stop-color", "var(--ns-ok)");
    stop2.setAttribute("stop-opacity", "0");
    gradient.appendChild(stop1);
    gradient.appendChild(stop2);
    defs.appendChild(gradient);
    spark.appendChild(defs);
    const root = el("section", { class: `ns-monitor-card ns-monitor-card-${spec.id}`, attrs: { "data-level": "" } }, [
      el("div", { class: "ns-monitor-card-head" }, [
        el("span", { class: "ns-monitor-card-icon" }, [icon(spec.iconName, 16)]),
        el("span", { class: "ns-monitor-card-label", text: spec.label }),
      ]),
      el("div", { class: "ns-monitor-card-reading" }, [value, unit]),
      sub,
      spark,
    ]);
    cardsHost.appendChild(root);
    cards.set(spec.id, { root, value, unit, sub, spark });
  }

  /** spark 一次重画：缺口断开是几何层算好的（`sparkPaths`），这里只落两条路径（保留 defs）。 */
  function setSpark(card: CardRefs | undefined, values: (number | null)[], maximum?: number, tone = ""): void {
    if (!card) return;
    const geometry = sparkPaths(values, maximum);
    // 只更新路径元素，保留 defs（渐变定义）。
    const paths = geometry.segments.map((segment) =>
      `<path d="${segment.area}" class="ns-monitor-spark-area"${tone ? ` style="fill:${tone}"` : ""}/>`
      + `<path d="${segment.line}" class="ns-monitor-spark-line"${tone ? ` style="stroke:${tone}"` : ""}/>`).join("");
    // 移除旧路径，插入新路径（defs 渐变定义原样留着，不在移除之列）。
    card.spark.querySelectorAll("path").forEach((p) => p.remove());
    const temp = document.createElementNS("http://www.w3.org/2000/svg", "g");
    temp.innerHTML = paths;
    while (temp.firstChild) {
      card.spark.appendChild(temp.firstChild);
    }
  }

  function setCard(id: string, reading: { value: string; unit?: string; sub?: string; level?: string }): void {
    const card = cards.get(id);
    if (!card) return;
    card.value.textContent = reading.value;
    card.unit.textContent = reading.unit ?? "";
    card.sub.textContent = reading.sub ?? "";
    card.root.dataset.level = reading.level ?? "";
  }

  /* ---------- 运行中作业的采样窗口（SSE 兜底） ----------
   * 运行中引擎把部分账拷进作业快照（`api.py` 的 `_publish_live` / `_progress_cb`：
   * `step_seconds` 一步完成即追加），步速与逐步曲线直接吃这一份；
   * 快照还没到账时拿 SSE 的 `stage === "denoise"` 首末两拍兜底 —— 起跑到现在那一段
   * 含装载与条件编码，拿来除步数就是假速度。终态/离开页面一律退订。 */

  function speedWindow(id: string): TimingWindow | null {
    const win = sampling.get(id);
    if (!win) return null;
    const steps = win.lastStep - win.step0;
    const seconds = win.lastT - win.t0;
    return steps >= 1 && seconds > 0 ? { seconds, steps } : null;
  }

  function windowsOf(): Map<string, TimingWindow> {
    const out = new Map<string, TimingWindow>();
    for (const id of sampling.keys()) {
      const win = speedWindow(id);
      if (win) out.set(id, win);
    }
    return out;
  }

  function closeStream(id: string): void {
    const stop = streams.get(id);
    if (!stop) return;
    stop();
    streams.delete(id);
  }

  function watchJob(id: string): void {
    if (streams.has(id)) return;
    const stop = openJobEvents(id, (kind, payload) => {
      const stage = String(payload.stage ?? "");
      const step = Number(payload.step) || 0;
      const at = Date.now() / 1000;
      if (stage === "denoise" && step > 0) {
        const win = sampling.get(id);
        if (!win) sampling.set(id, { t0: at, step0: step, lastT: at, lastStep: step });
        else if (step > win.lastStep) { win.lastT = at; win.lastStep = step; }
      }
      if (kind === "final") closeStream(id);
      paint();
    }, () => closeStream(id));
    streams.set(id, stop);
  }

  /* ---------- 状态条与读数卡 ---------- */

  function mergedJobs(): JobSnapshot[] {
    return seedJobs(state.history, state.jobs);
  }

  /** 最近一发**带指标**的作业：历史行不落 metrics（`taskRowToJob` 给空对象），别拿它冒充速度。 */
  function latestWithMetrics(jobs: JobSnapshot[]): JobSnapshot | null {
    for (const job of jobs) {
      const metrics = job.metrics;
      if (metrics && typeof metrics === "object" && Object.keys(metrics).length > 0) return job;
    }
    return jobs[0] ?? null;
  }

  function paintStrip(): void {
    const phase: EnginePhase = enginePhase(state.healthError, state.health);
    const health = state.health;
    const families = Array.isArray(health?.families) ? health.families.length : null;
    const gpusNow = state.telemetry?.gpus ?? [];
    const facts: { label: string; value: string }[] = [
      { label: t("设备"), value: health?.device ? String(health.device) : "—" },
      { label: t("家族"), value: families === null ? "—" : String(families) },
      { label: t("显卡"), value: gpusNow.length ? gpusNow.map((gpu) => gpu.name).join(" + ") : "—" },
      { label: t("采集源"), value: sourceLabel(state.telemetry?.source) },
      { label: t("采样于"), value: sampledAt(state.at) },
    ];
    clear(strip);
    strip.appendChild(el("span", {
      class: "ns-monitor-phase",
      attrs: { "data-tone": phase.tone },
      text: `${phase.label}${phase.detail ? ` · ${phase.detail}` : ""}`,
    }));
    for (const fact of facts) {
      strip.appendChild(el("span", { class: "ns-monitor-fact" }, [
        el("span", { class: "ns-monitor-fact-label", text: fact.label }),
        el("span", { class: "ns-monitor-fact-value", text: fact.value }),
      ]));
    }
  }

  function paintCards(last: JobSnapshot | null): void {
    const tele = state.telemetry;
    const gpusNow = tele?.gpus ?? [];

    const vramUsed = aggregate(gpusNow, "mem_used_mb", "sum") ?? numberOf(tele?.vram_used_mb);
    const vramTotal = aggregate(gpusNow, "mem_total_mb", "sum") ?? numberOf(tele?.vram_total_mb);
    const freeMiB = numberOf(state.health?.vram_free_mib);
    const metrics = last && typeof last.metrics === "object" ? last.metrics as Record<string, unknown> : {};
    const peakBytes = numberOf(metrics.peak_bytes);
    const vramSub = [
      freeMiB === null ? "" : tf("引擎空闲 {0}", fmtMib(freeMiB)),
      peakBytes === null ? "" : tf("GPU 峰值 {0}", fmtMib(peakBytes / 1024 / 1024)),
      // 峰值超卡物理容量 = 那一发走过 WDDM 溢页（宿主内存代存）：慢得不明不白的常见根因，明账上屏
      peakBytes !== null && vramTotal !== null && peakBytes > vramTotal * 1024 * 1024
        ? tf("峰值 {0} 超卡容量（溢页）", fmtMib(peakBytes / 1024 / 1024))
        : "",
    ].filter(Boolean).join(" · ");
    setCard("vram", {
      value: vramUsed === null ? "—" : fmtMib(vramUsed),
      unit: vramTotal === null ? "" : `/ ${fmtMib(vramTotal)}`,
      sub: vramSub || sourceLabel(tele?.source),
      level: vramLevel(vramUsed, vramTotal),
    });
    setSpark(cards.get("vram"), seriesOf(state.samples, "vram_used_mb"), vramTotal ?? undefined);

    const util = aggregate(gpusNow, "util_pct", "mean");
    const memUtil = aggregate(gpusNow, "mem_util_pct", "mean");
    setCard("util", {
      value: util === null ? "—" : String(Math.round(util)),
      unit: util === null ? "" : "%",
      sub: memUtil === null ? sourceLabel(tele?.source) : tf("显存控制器 {0}%", Math.round(memUtil)),
    });
    setSpark(cards.get("util"), seriesOf(state.samples, "gpu_util_pct"), 100);

    const temp = aggregate(gpusNow, "temp_c", "max");
    setCard("temp", {
      value: temp === null ? "—" : String(Math.round(temp)),
      unit: temp === null ? "" : "°C",
      sub: tf("告警线 {0} °C", GPU_TEMP_CRIT_C),
      level: tempLevel(temp),
    });
    setSpark(cards.get("temp"), seriesOf(state.samples, "gpu_temp_c"), 100);

    const power = aggregate(gpusNow, "power_w", "sum");
    const limit = aggregate(gpusNow, "power_limit_w", "sum");
    setCard("power", {
      value: power === null ? "—" : power.toFixed(1),
      unit: power === null ? "" : "W",
      sub: limit === null ? sourceLabel(tele?.source) : tf("上限 {0} W", limit.toFixed(0)),
    });
    setSpark(cards.get("power"), seriesOf(state.samples, "gpu_power_w"));

    const fan = aggregate(gpusNow, "fan_pct", "max");
    const clock = aggregate(gpusNow, "clock_mhz", "max");
    setCard("clock", {
      value: fan === null ? "—" : String(Math.round(fan)),
      unit: fan === null ? "" : "%",
      sub: clock === null ? t("时钟读不到") : tf("时钟 {0} MHz", Math.round(clock)),
    });
    setSpark(cards.get("clock"), seriesOf(state.samples, "gpu_clock_mhz"));

    const gen = aggregate(gpusNow, "pcie_gen", "max");
    const width = aggregate(gpusNow, "pcie_width", "max");
    const genMax = aggregate(gpusNow, "pcie_gen_max", "max");
    const widthMax = aggregate(gpusNow, "pcie_width_max", "max");
    const rxKbps = aggregate(gpusNow, "pcie_rx_kbps", "sum");
    const txKbps = aggregate(gpusNow, "pcie_tx_kbps", "sum");
    const pcieValue = gen === null || width === null ? "—" : `Gen${gen}×${width}`;
    const speedText = rxKbps === null && txKbps === null ? "" : 
      tf(" · rx {0} tx {1} MB/s",
        rxKbps === null ? "—" : (rxKbps / 1024).toFixed(1),
        txKbps === null ? "—" : (txKbps / 1024).toFixed(1));
    const pcieSub = genMax === null || widthMax === null
      ? (gen === null || width === null ? sourceLabel(tele?.source) : t("上限读不到"))
      : (gen !== null && gen < genMax
        ? tf("上限 Gen{0}×{1} · 空闲会降档", genMax, widthMax) + speedText
        : tf("上限 Gen{0}×{1}", genMax, widthMax) + speedText);
    setCard("pcie", { value: pcieValue, sub: pcieSub });
    setSpark(cards.get("pcie"), seriesOf(state.samples, "pcie_rx_mbs"));

    const cpuUtil = numberOf(tele?.cpu_util_pct);
    const cpuCores = numberOf(tele?.cpu_cores);
    setCard("cpu", {
      value: cpuUtil === null ? "—" : String(Math.round(cpuUtil)),
      unit: cpuUtil === null ? "" : "%",
      sub: cpuCores === null ? sourceLabel(tele?.source) : tf("{0} 逻辑核", Math.round(cpuCores)),
      level: ratioLevel(cpuUtil, 100),
    });
    setSpark(cards.get("cpu"), seriesOf(state.samples, "cpu_util_pct"), 100);

    const ramUsed = numberOf(tele?.ram_used_mb);
    const ramTotal = numberOf(tele?.ram_total_mb);
    setCard("ram", {
      value: ramUsed === null ? "—" : fmtMib(ramUsed),
      unit: ramTotal === null ? "" : `/ ${fmtMib(ramTotal)}`,
      sub: ramUsed === null || ramTotal === null || ramTotal <= 0
        ? t("读不到")
        : tf("已用 {0}%", Math.round((ramUsed / ramTotal) * 100)),
      level: ratioLevel(ramUsed, ramTotal),
    });
    setSpark(cards.get("ram"), seriesOf(state.samples, "ram_used_mb"), ramTotal ?? undefined);

    // 磁盘读写速率（MB/s）。
    const diskRead = numberOf(tele?.disk_read_mbs);
    const diskWrite = numberOf(tele?.disk_write_mbs);
    setCard("disk", {
      value: diskRead === null ? "—" : diskRead.toFixed(1),
      unit: diskRead === null ? "" : "MB/s",
      sub: diskWrite === null ? t("读不出") : tf("写 {0} MB/s", diskWrite.toFixed(1)),
    });
    setSpark(cards.get("disk"), seriesOf(state.samples, "disk_read_mbs"));

    const speed = jobSpeed(last, last ? speedWindow(last.id) : null);
    setCard("speed", {
      value: speed.sec_per_step === null ? "—" : speed.sec_per_step.toFixed(2),
      unit: speed.sec_per_step === null ? "" : t("s/步"),
      sub: speed.steps_per_sec === null
        ? (last ? tf("{0} · 累计 {1}/{2} 步", jobStatusLabel(last.status), speed.step, speed.steps) : t("还没有作业"))
        : tf("{0} 步/秒 · {1}", speed.steps_per_sec.toFixed(2),
          speed.source === "sampling" ? t("采样中（按采样段实测）") : t("最近一发均值")),
    });
    setSpark(cards.get("speed"), stepSeries(last));
  }

  /* ---------- 三块表：驻留账 / 分阶段 / 近期作业 ---------- */

  function table(headers: string[], rows: HTMLElement[][], empty: string): HTMLElement {
    if (!rows.length) return el("p", { class: "ns-monitor-empty", text: empty });
    return el("div", { class: "ns-monitor-tablewrap" }, [
      el("table", { class: "ns-monitor-table" }, [
        el("thead", {}, [el("tr", {}, headers.map((head) => el("th", { text: head })))]),
        el("tbody", {}, rows.map((cells) => el("tr", {}, cells))),
      ]),
    ]);
  }

  /** 驻留账的历史回填源：最近一条带 resident_bytes 的历史行（引擎刚起/已卸时面板与摘要共用）。 */
  function historyResident(): { metrics: Record<string, unknown> | null; jobId: string } {
    for (const item of state.history) {
      const metrics = item.metrics;
      if (isRecord(metrics) && isRecord(metrics.resident_bytes)
          && Object.keys(metrics.resident_bytes).length > 0) {
        return { metrics, jobId: item.job_id };
      }
    }
    return { metrics: null, jobId: "" };
  }

  function paintResident(): void {
    const live = residentRows(state.health?.session);
    if (live.roles.length) {
      paintResidentBody(live, null, residencyLogRows(state.health?.session));
      return;
    }
    // 引擎刚起 / 已卸载：驻留账退回最近一发历史（宿主从 timings.jsonl 回填的落档字节）。
    // 明账标来源，不把上一发的账冒充成「现在驻留」；账本里也没有这一发就照旧空着。
    const hist = historyResident();
    paintResidentBody(residentRows(null, hist.metrics ?? null),
      hist.jobId ? tf("来源：最近一发历史 {0}", hist.jobId) : null,
      residencyLogRows(hist.metrics));
  }

  function paintResidentBody(
    report: ReturnType<typeof residentRows>,
    source: string | null,
    logRows: ResidencyLogRow[],
  ): void {
    clear(residentHost);
    if (source) {
      residentHost.appendChild(el("p", { class: "ns-monitor-foot", text: source }));
    }
    if (report.roles.length) {
      const rows = report.roles.map((role) => [
        el("td", { class: "ns-monitor-mono", text: role.role }),
        el("td", {
          text: role.note ? `${residencyText(role.residency)} · ${role.note}` : residencyText(role.residency),
          attrs: role.residency === "session"
            ? { title: t("引擎没给这个角色的落档（非政策角色，随会话常驻）") } : {},
        }),
        el("td", { class: "ns-monitor-num", text: role.gb === null ? "—" : `${role.gb.toFixed(1)}G` }),
        // 磁盘装载列：这枚角色装载时从盘上读了多少（file_bytes）。量化件比驻留字节小 —— 码制账。
        el("td", {
          class: "ns-monitor-num",
          text: role.disk_gb === null ? "—" : `${role.disk_gb.toFixed(1)}G`,
          attrs: role.disk_gb === null ? {} : { title: t("装载时从磁盘读的字节（file_bytes）") },
        }),
        el("td", { class: "ns-monitor-num", text: String(role.loads) }),
        el("td", { class: "ns-monitor-num", text: String(role.promotes) }),
      ]);
      residentHost.appendChild(table(
        [t("角色"), t("驻留位置"), t("占用"), t("磁盘"), t("装载"), t("升回")],
        rows,
        t("这一发还没装载过权重（引擎刚起 / 已卸载）"),
      ));
      const facts: string[] = [];
      if (report.peak_gb !== null) facts.push(tf("GPU 峰值 {0}", `${report.peak_gb.toFixed(1)}G`));
      if (report.host_shadow_gb !== null) {
        facts.push(tf("主机 pinned 影子 {0}", `${report.host_shadow_gb.toFixed(1)}G`));
      }
      if (report.released.length) facts.push(tf("已卸 {0}", report.released.join(" / ")));
      // 卡上 / 主机两轴合计：partial 角色不拆字节，不进这两轴（它的 K/N 在行上明账）。
      if (report.card_gb !== null) facts.push(tf("卡上驻留 {0}G", report.card_gb.toFixed(1)));
      if (report.host_gb !== null) facts.push(tf("主机驻留 {0}G", report.host_gb.toFixed(1)));
      // 对账脚注：引擎声称的驻留合计 vs 卡上实际占用——不一致是明账，不报错也不藏。
      if (report.roles.length) {
        const used = numberOf(state.telemetry?.vram_used_mb);
        if (used !== null) {
          const sum = report.roles.reduce((acc, role) => acc + (role.gb ?? 0), 0);
          facts.push(tf("驻留合计 {0}G · 卡上占用 {1}G", sum.toFixed(1), (used / 1024).toFixed(1)));
        }
      }
      const yieldNote = yieldFact(state.health?.session);
      if (yieldNote) facts.push(yieldNote);
      if (facts.length) residentHost.appendChild(el("p", { class: "ns-monitor-foot", text: facts.join(" · ") }));
    } else {
      residentHost.appendChild(el("p", {
        class: "ns-monitor-empty",
        text: t("这一发还没装载过权重（引擎刚起 / 已卸载）"),
      }));
    }
    // 驻留流水账（会话级累积、跨 unload 存活）：装载/升回/落档/卸除/流式/重夹/让卡时间线。
    // 卸了卡账还在 —— 这正是「驻留账为什么空了」的答案，空账也摆流水。
    // 与日志面板同纪律：时间序（新的在底）+ 自动滚动跟最新条；每行给绝对时间（墙钟）
    // 与相对时间（会话起算秒）；老账本行没落 at = 绝对时间给 "—"，不编。
    if (logRows.length) {
      residentHost.appendChild(el("p", {
        class: "ns-monitor-foot",
        text: tf("驻留流水（最近 {0} 条）", logRows.length),
      }));
      const logHost = el("div", { class: "ns-monitor-reslog" },
        logRows.map((row) => el("div", { class: "ns-monitor-reslog-row" }, [
          el("span", { class: "ns-monitor-logtime", text: row.at === null ? "—" : clockOf(row.at) }),
          el("span", { class: "ns-monitor-mono ns-monitor-reslog-t", text: `+${row.t.toFixed(1)}s` }),
          el("span", { class: "ns-monitor-reslog-event", text: row.label }),
          row.role ? el("span", { class: "ns-monitor-mono", text: row.role }) : null,
          row.detail ? el("span", { class: "ns-monitor-reslog-detail", text: row.detail }) : null,
        ])));
      logHost.addEventListener("scroll", () => {
        const gap = logHost.scrollHeight - logHost.scrollTop - logHost.clientHeight;
        resLogStick = gap < 40;
      });
      residentHost.appendChild(logHost);
      if (resLogStick) logHost.scrollTop = logHost.scrollHeight;
    }
  }

  function stageRow(name: string, label: string, seconds: number, share: number, title?: string): HTMLElement {
    return el("div", { class: "ns-monitor-stage" }, [
      el("span", { class: "ns-monitor-stage-name", text: label, attrs: { title: title ?? name } }),
      el("span", { class: "ns-monitor-stage-bar" }, [
        el("span", { attrs: { style: `width:${(share * 100).toFixed(1)}%` } }),
      ]),
      el("span", { class: "ns-monitor-stage-sec", text: `${seconds.toFixed(2)}s` }),
    ]);
  }

  function paintStages(last: JobSnapshot | null): void {
    const metrics = last?.metrics;
    const spans = timingSpans(metrics);
    const bars = stageBars(metrics);
    // 采样行 hover 给首遍/精修两阶段拆开；其余行不摆冗余明细
    const detail = samplingTitle(spans);
    clear(stagesHost);
    if (!spans.length && !bars.length) {
      stagesHost.appendChild(el("p", {
        class: "ns-monitor-empty",
        text: t("最近一发没有逐段墙钟：跑完一发作业再看"),
      }));
      return;
    }
    // 只上屏一秒以上的段：短段不用怎么关注；合计仍按全账算（藏行不藏账）。
    const shownSpans = stageFloor(spans, STAGE_MIN_SECONDS);
    const shownBars = stageFloor(mergeStepBars(bars), STAGE_MIN_SECONDS);
    if (spans.length) {
      // 逐段 span 优先：它是阶段机在边界上打的，多出「卸条件塔 / 卸 DiT / 清缓存池」三段
      stagesHost.appendChild(el("p", {
        class: "ns-monitor-foot", text: t("逐段（阶段机 span，含释放 / 清池）"),
      }));
      for (const row of shownSpans) {
        stagesHost.appendChild(stageRow(row.name, spanLabel(row.name), row.seconds, row.share,
          row.name === "sampling" ? detail : undefined));
      }
      const total = spans.reduce((sum, row) => sum + row.seconds, 0);
      stagesHost.appendChild(el("p", { class: "ns-monitor-foot", text: tf("逐段合计 {0} 秒", total.toFixed(2)) }));
    } else {
      // 逐 step 刻度并成一条采样线（明细进 title）：面板只数阶段，不数刻度
      for (const bar of shownBars) {
        stagesHost.appendChild(stageRow(bar.stage, stageLabel(bar.stage), bar.seconds, bar.share,
          bar.title ?? detail));
      }
      const total = bars.reduce((sum, bar) => sum + bar.seconds, 0);
      stagesHost.appendChild(el("p", { class: "ns-monitor-foot", text: tf("合计 {0} 秒", total.toFixed(2)) }));
    }
    const logPath = timingLogPath(metrics);
    if (logPath) {
      stagesHost.appendChild(el("p", {
        class: "ns-monitor-foot ns-monitor-log", attrs: { title: logPath }, text: tf("计时账：{0}", logPath),
      }));
    }
  }

  /** 分段那一格：秒数一位小数；这一发没有这一段就给 `—`（不拿 0 冒充「没花时间」）。 */
  function phaseCell(seconds: number | null): HTMLElement {
    return el("td", { class: "ns-monitor-num", text: seconds === null ? "—" : `${seconds.toFixed(1)}s` });
  }

  function paintJobs(rows: JobRow[]): void {
    clear(jobsHost);
    const body = rows.map((row) => [
      el("td", { class: "ns-monitor-num", text: row.at_sec > 0 ? clockOf(row.at_sec) : "—" }),
      el("td", {}, [el("span", {
        class: "ns-monitor-status", attrs: { "data-status": row.status }, text: row.status_label,
      })]),
      el("td", { text: row.family || "—" }),
      // 引擎提供方：外部家（tela / comfyui）的作业在这格认得出是哪家 —— 错误标识的另一条腿。
      el("td", { text: row.provider || "—" }),
      el("td", { text: row.kind || "—" }),
      el("td", { class: "ns-monitor-num", text: row.steps > 0 ? `${row.step}/${row.steps}` : "—" }),
      el("td", { class: "ns-monitor-num", text: row.sec_per_step === null ? "—" : row.sec_per_step.toFixed(2) }),
      // 四段墙钟：采样之外的装载 / 条件编码 / 解码可能有几秒到几十秒，单列出来才看得见
      phaseCell(row.phases.load),
      phaseCell(row.phases.condition),
      phaseCell(row.phases.sampling),
      phaseCell(row.phases.decode),
      el("td", {
        class: row.spill ? "ns-monitor-num ns-monitor-spill" : "ns-monitor-num",
        text: row.peak_gb === null ? "—" : `${row.peak_gb.toFixed(1)}G`,
        attrs: row.spill ? { title: t("峰值显存超卡物理容量：WDDM 溢页到宿主内存") } : {},
      }),
      el("td", { class: "ns-monitor-num", text: row.elapsed_ms > 0 ? elapsedLabel(row.elapsed_ms) : "—" }),
      el("td", { class: "ns-monitor-code", attrs: { title: row.error || "" }, text: row.code || "—" }),
    ]);
    jobsHost.appendChild(table(
      [t("时间"), t("状态"), t("家族"), t("提供方"), t("类型"), t("步"), t("采样秒/步"),
        t("装载"), t("条件编码"), t("采样"), t("解码"), t("峰值显存"), t("耗时"), t("错误码")],
      body,
      t("队列还是空的：到绘图 / 视频页提交一发"),
    ));
  }

  /** 日志面板当前摆出来的条目（搜索过滤后的那份）：铺屏与复制共用同一份，不各算各的。
   *  搜索过滤：logFilter 非空时只留匹配的条目（大小写不敏感，匹配 text / source / level）。 */
  function visibleLogs(): StudioLogLine[] {
    const filter = state.logFilter.trim().toLowerCase();
    return filter
      ? state.logs.filter((line) =>
          line.text.toLowerCase().includes(filter)
          || line.source.toLowerCase().includes(filter)
          || line.level.toLowerCase().includes(filter))
      : state.logs;
  }

  /** 日志面板：时间序铺（新的在底），档位着色吃 `data-level`；脚注给落盘路径。 */
  function paintLogs(): void {
    clear(logView);
    const filtered = visibleLogs();
    if (!filtered.length) {
      logView.appendChild(el("p", {
        class: "ns-monitor-empty",
        text: state.logFilter.trim()
          ? t("没有匹配的日志")
          : t("还没有日志：提交一发作业或出错时这里会出现记录"),
      }));
    } else {
      for (const line of filtered) {
        logView.appendChild(el("div", {
          class: "ns-monitor-logline", attrs: { "data-level": line.level },
        }, [
          el("span", { class: "ns-monitor-logtime", text: clockOf(line.ts / 1000) }),
          el("span", { class: "ns-monitor-logsource", text: line.source }),
          el("span", { class: "ns-monitor-logtext", text: line.text }),
        ]));
      }
    }
    if (logStick) logView.scrollTop = logView.scrollHeight;
    logPathFoot.textContent = state.logPath ? tf("日志文件：{0}", state.logPath) : "";
    logPathFoot.setAttribute("title", state.logPath);
  }

  /* ---------- 拼装与轮询 ---------- */

  /** 资源占用大户：满幅面板里显存 / 内存两轴并排两栏（名字 + PID + 占用，各只前 3 枚
   *  —— 数量在 host 收口；满幅下两栏宽度足够，名字不挤）；读不到空着不编数；
   *  脚注来源是明账（哪两本账真读到了）。 */
  function paintProcs(): void {
    clear(procsHost);
    const payload = state.procs;
    const gpu = procRows(payload?.gpu_top, "gpu_mib");
    const ram = procRows(payload?.ram_top, "ram_mib");
    if (!gpu.length && !ram.length) {
      procsHost.appendChild(el("p", {
        class: "ns-monitor-empty",
        text: t("读不到进程读数（非 Windows / 命令失败）"),
      }));
      return;
    }
    // 满幅面板里两轴并排两栏（宽度足够，名字不挤）；窄屏回单列。
    const col = (title: string, rows: ProcRow[]): HTMLElement => el("div", { class: "ns-monitor-procs-col" }, [
      el("p", { class: "ns-monitor-foot", text: title }),
      el("div", { class: "ns-monitor-tablewrap" }, [
        el("table", { class: "ns-monitor-table" }, [
          el("tbody", {}, rows.map((row) => el("tr", {}, [
            el("td", { class: "ns-monitor-mono", text: `${row.name} (${row.pid})` }),
            el("td", { class: "ns-monitor-num", text: row.text }),
          ]))),
        ]),
      ]),
    ]);
    const cols = el("div", { class: "ns-monitor-procs-cols" });
    if (gpu.length) cols.appendChild(col(t("显存 top"), gpu));
    if (ram.length) cols.appendChild(col(t("内存 top"), ram));
    procsHost.appendChild(cols);
    if (payload !== null) {
      procsHost.appendChild(el("p", {
        class: "ns-monitor-foot",
        text: tf("来源：内存 {0} · 显存 {1}", sourceLabel(payload.ram_source), sourceLabel(payload.gpu_source)),
      }));
    }
  }

  /** 状态变化块：新在前；行 = 时间 · 腿 · from→to · 码/文案。空账不编行。 */
  function paintChanges(): void {
    clear(changesHost);
    if (!state.changes.length) {
      changesHost.appendChild(el("p", {
        class: "ns-monitor-empty",
        text: t("还没有状态变化：健康巡检只在状态变化时记一条"),
      }));
      return;
    }
    for (const row of state.changes) {
      const at = Date.parse(row.ts);
      changesHost.appendChild(el("div", { class: "ns-monitor-logline" }, [
        el("span", { class: "ns-monitor-logtime", text: Number.isFinite(at) ? clockOf(at / 1000) : "—" }),
        el("span", { class: "ns-monitor-logtext", text: row.text }),
      ]));
    }
  }

  /** 能力状态块：tier 徽标 + 状态 + detail（坏行原样上屏不粉饰）；
   *  家族缺件行摆「补缺」钮（入队现有取件 hub，入队即明账）；其余行 jump 深链。 */
  function paintFeatures(): void {
    clear(featuresHost);
    if (!state.features.length) {
      featuresHost.appendChild(el("p", {
        class: "ns-monitor-empty",
        text: t("能力状态面还没读到：服务起来之后这里会摆各家开通状态"),
      }));
      return;
    }
    for (const row of state.features) {
      const tone = featureStateTone(row.state);
      const actionCell: HTMLElement[] = [];
      if (row.actionKind === "fetch_family" && row.family !== "") {
        const btn = el("button", {
          class: "btn btn-ghost",
          attrs: { type: "button", title: t("把这一家缺的条目入队取件 hub（与向导一键补缺同一条路；用户显式动作）") },
          text: t("补缺"),
        }) as HTMLButtonElement;
        btn.addEventListener("click", () => {
          btn.setAttribute("disabled", "");
          void (async () => {
            try {
              const st = await engine.modelHubStartBatch([], row.family);
              const queued = (st.queue?.length ?? 0) + (st.active ? 1 : 0);
              toast(tf("补缺已入队：{0} 条", queued));
              forceFeatures = true;
              void tick();
            } catch (exc) {
              toast(errText(exc));
            } finally {
              btn.removeAttribute("disabled");
            }
          })();
        });
        actionCell.push(btn);
      } else if (row.actionKind === "jump" && row.href !== "") {
        actionCell.push(el("a", { class: "ns-monitor-foot", attrs: { href: row.href }, text: t("查看") }));
      }
      featuresHost.appendChild(el("div", { class: "ns-monitor-logline" }, [
        el("span", { class: "ns-monitor-logsource", attrs: { title: row.tier }, text: featureTierLabel(row.tier) }),
        el("span", {
          class: "ns-monitor-logtext",
          attrs: { "data-tone": tone },
          text: `${row.label} · ${row.state}${row.detail !== "" ? ` · ${row.detail}` : ""}`,
        }),
        ...actionCell,
      ]));
    }
  }

  function paint(): void {
    const jobs = mergedJobs();
    const last = latestWithMetrics(jobs);
    paintStrip();
    paintCards(last);
    paintResident();
    paintStages(last);
    paintProcs();
    const totalMb = aggregate(state.telemetry?.gpus ?? [], "mem_total_mb", "sum");
    paintJobs(jobRows(jobs, state.caps, 12, windowsOf(),
      totalMb === null ? null : totalMb * 1024 * 1024));
    paintFeatures();
    paintChanges();
    paintLogs();
  }

  async function tick(): Promise<void> {
    if (stopped) return;
    if (typeof document !== "undefined" && document.visibilityState === "hidden") return;
    const at = Date.now();
    const [telemetry, health, jobs, history, logs, procs, changes] = await Promise.all([
      studio.telemetry().catch(() => null),
      engine.health()
        .then((value) => ({ value, error: null as { code?: string; message?: string } | null }))
        .catch((exc) => ({ value: null, error: exc as { code?: string; message?: string } })),
      engine.jobs().then((res) => res.jobs ?? []).catch(() => [] as JobSnapshot[]),
      studio.tasks(24).then((res) => res.rows ?? []).catch(() => [] as StudioTaskRow[]),
      studio.logs(LOG_TAIL).catch(() => null),
      studio.processes().catch(() => null),
      engine.providerChanges(20).catch(() => null),
    ]);
    if (stopped) return;
    state.telemetry = telemetry;
    state.health = health.value;
    state.healthError = health.error;
    state.jobs = jobs;
    state.history = history;
    state.procs = procs;
    if (logs) {
      state.logs = logs.lines ?? [];
      if (logs.path) state.logPath = logs.path;
    }
    if (changes) state.changes = providerChangeRows(changes.entries);
    // 能力状态面：30s 一拍 + 挂载即取 + 刷新钮即刻（探测腿有 HTTP 超时，不随 1.5s 轮）。
    const wantFeatures = forceFeatures || featuresAt === 0 || Date.now() - featuresAt >= FEATURES_FETCH_MS;
    forceFeatures = false;
    if (wantFeatures) {
      const features = await studio.features().catch(() => null);
      if (features) {
        state.features = featureRows(features.features);
        featuresAt = Date.now();
      }
    }
    state.at = at;
    state.samples = pushSample(state.samples, sampleOf(telemetry, at));
    // 运行中的作业订上它的进度流（采样窗口），终态/消失的一律退订
    for (const job of state.jobs) if (job.status === "running") watchJob(job.id);
    for (const id of [...streams.keys()]) {
      const job = state.jobs.find((item) => item.id === id);
      if (!job || job.status !== "running") closeStream(id);
    }
    paint();
  }

  async function unloadModels(): Promise<void> {
    const before = numberOf(state.telemetry?.vram_used_mb);
    unloadBtn.setAttribute("disabled", "");
    unloadBtn.textContent = t("卸载中…");
    let note = "";
    try {
      const res = await engine.unload();
      note = res.unloaded ? t("已卸载") : t("卸载未生效");
    } catch (exc) {
      note = errText(exc);
    }
    if (before !== null) {
      // 卸载要等显存真降下来：隔 1.2 秒再读一发（队列面板「清理」同一口径）
      await new Promise((resolve) => window.setTimeout(resolve, 1200));
      const after = numberOf((await studio.telemetry().catch(() => null))?.vram_used_mb);
      if (after !== null) note = memFreedText(before, after) || note;
    }
    toast(note);
    unloadBtn.removeAttribute("disabled");
    unloadBtn.textContent = t("卸载模型");
    void tick();
  }

  /** 日志面板的复制：把当前摆出来的条目（搜索过滤后那份）铺成可贴的几行——
   *  时刻 + 来源 + 档位 + 正文，排查时贴一段就能说清是哪家、什么档、说了什么。 */
  async function copyLogs(): Promise<void> {
    const lines = visibleLogs();
    if (!lines.length) {
      toast(t("没有可复制的日志"));
      return;
    }
    const text = lines
      .map((line) => `[${clockOf(line.ts / 1000)}] ${line.source} ${line.level}: ${line.text}`)
      .join("\n");
    try {
      await navigator.clipboard.writeText(text);
      toast(tf("日志已复制：{0} 条", lines.length));
    } catch {
      toast(t("复制失败：浏览器没给剪贴板权限"));
    }
  }

  async function copySummary(): Promise<void> {
    const jobs = mergedJobs();
    const text = snapshotText({
      at: new Date(),
      phase: enginePhase(state.healthError, state.health),
      telemetry: state.telemetry,
      session: state.health?.session ?? null,
      ledger: historyResident().metrics ?? null,
      lastJob: latestWithMetrics(jobs),
    });
    try {
      await navigator.clipboard.writeText(text);
      toast(t("摘要已复制"));
    } catch {
      toast(t("复制失败：浏览器没给剪贴板权限"));
    }
  }

  async function restartEngine(): Promise<void> {
    restartBtn.setAttribute("disabled", "");
    restartBtn.textContent = t("重启中…");
    let note = "";
    try {
      await engine.restart();
      note = t("已请求重启引擎：装配要几秒，就绪后读数恢复");
    } catch (exc) {
      note = errText(exc);
    }
    toast(note);
    restartBtn.removeAttribute("disabled");
    restartBtn.textContent = t("重启引擎");
    void tick();
  }

  unloadBtn.addEventListener("click", () => void unloadModels());
  restartBtn.addEventListener("click", () => void restartEngine());
  copyBtn.addEventListener("click", () => void copySummary());
  refreshBtn.addEventListener("click", () => { forceFeatures = true; void tick(); });
  dirBtn.addEventListener("click", () => {
    void (async () => {
      try {
        toast(tf("已在资源管理器打开：{0}", await openDir("output")));
      } catch (exc) {
        toast(errText(exc));
      }
    })();
  });
  logDirBtn.addEventListener("click", () => {
    void (async () => {
      try {
        toast(tf("已在资源管理器打开：{0}", await openDir("logs")));
      } catch (exc) {
        toast(errText(exc));
      }
    })();
  });
  logCopyBtn.addEventListener("click", () => void copyLogs());
  logSearch.addEventListener("input", () => {
    state.logFilter = (logSearch as HTMLInputElement).value;
    paintLogs();
  });

  /* ---------- 生命周期：不可见不采，离开页面停表 ---------- */
  function stop(): void {
    if (stopped) return;
    stopped = true;
    for (const id of [...streams.keys()]) closeStream(id);
    if (timer !== null) {
      window.clearInterval(timer);
      timer = null;
    }
    document.removeEventListener("visibilitychange", onVisibility);
  }

  function onVisibility(): void {
    if (document.visibilityState !== "hidden") void tick();
  }

  window.addEventListener("neo:page-leave", stop, { once: true });
  document.addEventListener("visibilitychange", onVisibility);

  paint();                       // 先铺「—」，第一发网络回来再填数
  void tick();
  timer = window.setInterval(() => void tick(), MONITOR_POLL_MS);
  void studio.caps().then((caps) => { state.caps = caps; }).catch(() => { state.caps = null; });
}





