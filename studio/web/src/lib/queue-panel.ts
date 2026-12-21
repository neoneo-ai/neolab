/**
 * queue-panel.ts — 顶栏「队列」：一颗钮 + 挂在顶栏下方的弹出面板。
 *
 * 形态照参考端 `studio/web/queue-panel.js` + `queue-panel.css`（类名不改名）：顶栏图标钮带右上角
 * 徽标计数，面板钉在顶栏下方那一片浮层，一行一发——缩略格 + 主列（类别 / 时间·时长·张数 / 进度条）
 * + 右列（状态 + 动作小钮：取消 / 看图 / 打开 / 到该页 / 移除）。按提交日分组，展开才轮询与订阅进度流，
 * 收起全停表；引擎离线收掉入口（参考端 setQueueOnline 同口径）。
 *
 * 整页版（原来那一页 #/tasks）删了：筛子与搜索、卸载模型、打开输出目录全收进这一片浮层，
 * 顶栏一颗钮就够——参考端从来没有第二张任务页。
 *
 * 数据吃目标端 `GET /engine/jobs`（实时）+ `GET /studio/tasks`（持久历史，M16）：
 * 引擎的队列是进程内存的（`engine/src/neolab/core/jobs.py:41` 一个 dict），重启就空，
 * 历史由 Neo-Studio 落一份 SQLite（`app/neostudio/task_center.py`，照参考端同名模块）。
 * 展开时两条腿一起播种（历史先铺、实时覆盖同 id），收起全停表；离线只要还有历史可读就留着入口。
 * 标签 / 进度 / 耗时 / 筛选 / 读数阈值口径全在 lib/tasks-view.ts —— 这一层只管 DOM 与进出，不写第二份算法。
 */
import { assetUrl, artifactMediaId, artifactName, artifactUrl, engine, openDir, openJobEvents, studio,
  type Caps, type HubDownload, type HubState, type JobSnapshot, type StudioTaskRow } from "../engine";
import { clear, el, toast } from "../ui";
import { errText } from "../composer";
import { icon } from "./icons";
import { t, tf } from "./i18n";
import { mediaKindOf, mediaArtifacts } from "./media-kind";
import { Lightbox } from "./lightbox";
import { noteJobTerminal, notePanelOpen } from "./notifications";
import {
  EMPTY_JOB_FILTER, filterJobs, formatElapsed, isTerminal, jobElapsedMs, jobEmptyText,
  jobFamilyLabel, jobKindLabel, jobPollMs, jobProgress, jobPromptOf, jobStatusLabel, jobStatusChips,
  jobSummaryText, memFreedText, memItemText, memLevelClass, queueEntryVisible, seedJobs,
  vramFreeText, chainIdOf, chainTagOf, type JobFilter,
} from "./tasks-view";

const THUMB_W = 96;
const ACTIVE = ["queued", "running"];
/** 显存读数的刷新节拍：只在面板展开时跑（参考端 MEM_POLL_MS 同口径）。 */
const MEM_POLL_MS = 3000;
/** 「到该页」的兜底落点：提交时没登记页 id 的作业（重启前提交的）按类型落回生图 / 生视频页。 */
const PAGE_BY_KIND: Record<string, string> = { image: "image", video: "video" };

export interface QueuePanelHandle {
  refresh: () => Promise<void>;
  setOnline: (on: boolean) => void;
  /** 提交那一发之后展开面板：进度落在这里，编辑区交回用户（参考端 queueTrack 的落点）。 */
  open: () => void;
}

/**
 * 提交那一发之后叫一声：展开面板，并把「到该页」的落点登记在这一发的作业号上。
 *
 * 面板与页面之间不建全局 store（参考端一样）：这里只往 window 抛一条 `neo:queue-track`，
 * 面板在不在都发得出去，面板没起来就是没人听——生成页不会因为面板没接上而卡住。
 */
export function queueTrack(id: string, page = ""): void {
  window.dispatchEvent(new CustomEvent("neo:queue-track", { detail: { id, page } }));
}

const pad2 = (n: number): string => String(n).padStart(2, "0");

/** 提交时刻：列表按天分组，行内只给本地的时:分。 */
function clockOf(epochSec: number): string {
  const d = new Date(epochSec * 1000);
  return `${pad2(d.getHours())}:${pad2(d.getMinutes())}`;
}

/** 行分组标签：今天 / 昨天 / 年月日，按提交时刻落在哪一天。 */
function dayOf(epochSec: number): string {
  const midnight = (ms: number): number => {
    const d = new Date(ms);
    return new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
  };
  const days = Math.round((midnight(Date.now()) - midnight(epochSec * 1000)) / 86400000);
  if (days === 0) return t("今天");
  if (days === 1) return t("昨天");
  const d = new Date(epochSec * 1000);
  return tf("{0}年{1}月{2}日", d.getFullYear(), d.getMonth() + 1, d.getDate());
}

/** 产物张数那一格：图说「N 张」，其余说「N 个」。 */
function countLabel(n: number): string {
  return n > 1 ? tf("{0} 张", n) : t("1 张");
}

export function initQueuePanel(opts: {
  caps?: () => Caps | null;
  /** 「到该页」的执行：面板只交页 id，怎么换页由壳里（main.ts）认。 */
  go?: (page: string) => void;
} = {}): QueuePanelHandle | null {
  const toggle = document.getElementById("ns-queue-toggle");
  const topbar = document.getElementById("topbar");
  if (!toggle || !topbar) return null;
  /** 顶栏那颗钮：闭包里也要认它是非空（TS 不在闭包里保留 null 收窄）。 */
  const toggleEl: HTMLElement = toggle;

  const jobs = new Map<string, JobSnapshot>();
  const streams = new Map<string, () => void>();
  /** 提交那一发登记的落点（参考端 row.page）：历史行自带的 page 也灌进这一份（重启前提交的也认得回哪一页）。 */
  const pages = new Map<string, string>();
  let pollTimer: number | null = null;
  let memTimer: number | null = null;
  let online = false;
  /** 持久历史里有多少条：离线时顶栏那颗钮留不留就看它（参考端 `show = on || history`）。 */
  let historyCount = 0;
  /** 成片已不在磁盘上的行（历史行只记名字，文件被删了行还在）：缩略格与「看图」按这一份收，不摆破图。
   *  实时那一发覆盖同 id 时收掉这一位 —— 引擎说文件在，就是在。 */
  const missingArtifacts = new Set<string>();
  /** 最近一次读到的驱动级显存已用量：「清理」要报的是清理前后的差值。 */
  let vramUsedMiB: number | null = null;
  let filter: JobFilter = { ...EMPTY_JOB_FILTER };
  /** 取件 hub 快照（宿主路由，引擎停着也读得到）：在跑一条 + 队列进面板同列。 */
  let hub: HubState | null = null;

  /** 能力位说这条腿做了才读历史：`caps.features.task_history`（task_center.py 落地开关）。 */
  function historyReadable(): boolean {
    const caps = opts.caps?.() ?? null;
    // caps 还没到就先当有：顶栏探针比能力表先到，入口收不收由随后那一发 applyEntry 定
    return caps ? caps.features?.task_history === true : true;
  }

  const badge = el("span", { class: "ns-queue-badge" });
  badge.hidden = true;
  toggleEl.prepend(icon("list", 15));
  toggleEl.appendChild(badge);
  toggleEl.title = t("队列 · 出图与出片的进度都在这里");

  const list = el("div", { class: "ns-queue-list" });
  const empty = el("div", { class: "ns-queue-empty", text: t("没有生成任务") });
  /** 显存那一格：吃 `/studio/memory` 的驱动级读数（sysinfo.py 的 NVML 口径）；读不到整格收起，不摆一个永远的 `--`。 */
  const memVram = el("span", { class: "ns-queue-mem-item ns-queue-mem-vram" });
  memVram.hidden = true;
  /** 内存读数：参考端这一条一直在，目标端引擎还没报内存——报不到就整格收起，不摆一个永远的 `--`。 */
  const memRam = el("span", { class: "ns-queue-mem-item ns-queue-mem-ram" });
  memRam.hidden = true;
  const clearBtn = el("button", { class: "ns-queue-mem-clear", attrs: { type: "button" }, text: t("清理") }) as HTMLButtonElement;
  clearBtn.title = t("卸载空闲模型 · 生成后显存迟迟不降时用");
  const memStrip = el("div", { class: "ns-queue-mem" }, [memVram, memRam, clearBtn]);
  /* 筛子与搜索：整页版删了，这两发跟着进浮层（口径全在 lib/tasks-view.ts 的 filterJobs）。 */
  const searchIn = el("input", {
    class: "ns-queue-search",
    attrs: { type: "search", spellcheck: "false", placeholder: t("搜索提示词 / 家族 / 作业号") },
  }) as HTMLInputElement;
  const chips = el("div", { class: "ns-queue-chips" });
  const summary = el("div", { class: "ns-queue-summary" });
  summary.hidden = true;
  const panelEl = el("div", { class: "ns-queue", attrs: { hidden: "" } }, [
    el("div", { class: "ns-queue-head" }, [
      el("span", { class: "ns-queue-title", text: t("队列") }),
      el("span", { class: "ns-queue-note", text: t("任务由引擎排队执行") }),
    ]),
    memStrip,
    el("div", { class: "ns-queue-filter" }, [searchIn, chips]),
    summary, list, empty,
  ]);
  topbar.appendChild(panelEl);

  /** 历史行灌进面板：行形状与实时作业对齐，页落点跟着登记（参考端 runSeed 播种那一步）。 */
  function seedHistory(rows: StudioTaskRow[]): void {
    historyCount = rows.length;
    for (const row of rows) {
      const id = String(row.job_id ?? "");
      if (!id) continue;
      if (row.page) pages.set(id, String(row.page));
      if (row.missing === true) missingArtifacts.add(id);
      else if (row.missing === false) missingArtifacts.delete(id);
    }
    for (const job of seedJobs(rows, [])) jobs.set(job.id, job);
  }

  /** 读一次持久历史：这条腿吃服务进程的 SQLite，引擎停着也读得到（服务在，引擎不在）。 */
  async function loadHistoryRows(): Promise<StudioTaskRow[]> {
    if (!historyReadable()) return [];
    try {
      const res = await studio.tasks();
      return res.rows ?? [];
    } catch {
      return [];
    }
  }

  function merge(rows: JobSnapshot[]): void {
    for (const job of rows) {
      /* 引擎交回的产物是 `[png, sidecar.json]` 这样一对（api.py:109）：面板实时这条不吃 mediaArtifacts
         就会把 sidecar 数成第二张——历史那条后端已滤过（task_center.py:83），两条腿必须说同一个数。 */
      const prev = jobs.get(job.id);
      jobs.set(job.id, { ...job, artifacts: mediaArtifacts(job.artifacts) });
      // 引擎说这一发现在有哪些产物 = 现值：历史那一条「成片已不在」的判断被现值顶掉
      missingArtifacts.delete(job.id);
      noteIfTerminal(prev, jobs.get(job.id));
    }
  }

  /** 活跃作业进终态的那一拍：完成通知落账（B3）。与 notifications 自带的 5s 慢轮同一本账
   *  （jobId:status 去重），面板开着时这一发即时，不等慢轮。 */
  function noteIfTerminal(prev: JobSnapshot | undefined, job: JobSnapshot | undefined): void {
    if (!prev || !job) return;
    if (!ACTIVE.includes(prev.status)) return;
    if (!isTerminal(job.status)) return;
    noteJobTerminal(job, pages.get(job.id) ?? "");
  }

  function sorted(): JobSnapshot[] {
    return [...jobs.values()].sort((a, b) => b.created - a.created);
  }

  function activeJobs(): JobSnapshot[] {
    return sorted().filter((j) => ACTIVE.includes(j.status));
  }

  function renderBadge(): void {
    const n = activeJobs().length + hubRows().length;
    badge.textContent = n > 99 ? "99+" : String(n);
    badge.hidden = n === 0;
  }

  /* ---------- 取件行（宿主 hub 账：在跑一条 + 队列；引擎停着也摆） ---------- */

  function hubRows(): HubDownload[] {
    if (hub === null) return [];
    const out: HubDownload[] = [];
    if (hub.active !== null && hub.active.state !== "done") out.push(hub.active);
    for (const d of hub.queue ?? []) out.push(d);
    return out;
  }

  const gib = (n: number): string => `${(n / 2 ** 30).toFixed(1)}G`;

  async function hubAct(queue: boolean): Promise<void> {
    try {
      hub = await engine.modelHubCancel(queue);
      paint();
    } catch (exc) {
      toast(errText(exc));
    }
  }

  function hubRowEl(d: HubDownload, firstQueued: boolean): HTMLElement {
    const pct = Math.max(0, Math.min(100, Math.round(d.pct ?? 0)));
    const statusText = d.state === "running" ? tf("下载中 {0}/{1}", gib(d.done), gib(d.total))
      : d.state === "verifying" ? t("校验中")
        : d.state === "paused" ? t("暂停")
          : d.state === "error" ? (d.code || t("失败"))
            : t("排队中");
    const bar = el("div", { class: "ns-queue-bar" }, [
      el("div", { attrs: { style: `width:${pct}%` } }),
    ]);
    bar.hidden = !(d.state === "running" || d.state === "verifying");
    const actions = el("span", { class: "ns-queue-actions" });
    if (d.state === "running" || d.state === "verifying" || d.state === "paused") {
      actions.appendChild(el("button", {
        class: "ns-queue-act", attrs: { type: "button", title: t("取消这一条") }, text: t("取消这一条"),
        on: { click: () => void hubAct(false) },
      }));
    }
    if (firstQueued) {
      actions.appendChild(el("button", {
        class: "ns-queue-act", attrs: { type: "button", title: t("清队列") }, text: t("清队列"),
        on: { click: () => void hubAct(true) },
      }));
    }
    return el("div", { class: "ns-queue-row" }, [
      el("div", { class: "ns-queue-thumb ns-queue-thumb-fetch", text: t("下载") }),
      el("div", { class: "ns-queue-main" }, [
        el("div", { class: "ns-queue-top" }, [
          el("span", { class: "ns-queue-kind", text: t("下载") }),
          el("span", { class: "ns-queue-label", attrs: { title: d.dest_rel }, text: d.filename }),
        ]),
        el("div", { class: "ns-queue-meta" }, [
          el("span", { class: "ns-queue-time", text: d.source }),
          d.eta_s !== null
            ? el("span", { class: "ns-queue-dur", text: tf("剩余 {0}", formatElapsed(d.eta_s * 1000)), attrs: { title: t("预计剩余时间") } })
            : el("span", { class: "ns-queue-dur", text: "—" }),
        ]),
        bar,
      ]),
      el("div", { class: "ns-queue-side" }, [
        el("span", {
          class: "ns-queue-status"
            + (d.state === "done" ? " ns-queue-status-done" : "")
            + (d.state === "error" ? " ns-queue-status-failed" : ""),
          text: statusText,
        }),
        actions,
      ]),
    ]);
  }

  /* ---------- 进度流：展开才订阅，收起全关 ---------- */

  function subscribe(jobId: string): void {
    if (streams.has(jobId)) return;
    const stop = openJobEvents(jobId, (kind, payload) => {
      const hit = jobs.get(jobId);
      if (!hit) return;
      const patch = payload as Partial<JobSnapshot>;
      jobs.set(jobId, {
        ...hit,
        status: (patch.status ?? hit.status) as JobSnapshot["status"],
        stage: patch.stage ?? hit.stage,
        step: patch.step ?? hit.step,
        steps: patch.steps ?? hit.steps,
        artifacts: patch.artifacts ? mediaArtifacts(patch.artifacts) : hit.artifacts,
        started: patch.started ?? hit.started,
        finished: patch.finished ?? hit.finished,
        code: patch.code ?? hit.code,
        error: patch.error ?? hit.error,
      });
      if (kind === "final") streams.delete(jobId);
      paint();
    });
    streams.set(jobId, stop);
  }

  function closeStreams(): void {
    for (const stop of streams.values()) stop();
    streams.clear();
  }

  /* ---------- 行 ---------- */

  async function openArtifactDir(): Promise<void> {
    try {
      toast(tf("已在资源管理器打开：{0}", await openDir("output")));
    } catch (exc) {
      toast(errText(exc));
    }
  }

  function openArtifact(name: string): void {
    const kind = mediaKindOf(name);
    // 认不出类型的产物不硬塞进灯箱：直接把输出目录开在资源管理器里，比开一张碎图诚实
    if (!kind) { void openArtifactDir(); return; }
    Lightbox.open({ items: [{ kind, url: artifactUrl(name), title: artifactName(name) }], index: 0 });
  }

  /** 视频首帧抓一次缓存成 data URL：面板每 tick 重铺行 DOM，<video> 元素每次重建都要
   *  重新解码 = 肉眼可见的闪动（2026-12-14 用户报「这页不断在刷新」）。解码只做一发，
   *  之后铺缓存的 img（即时、不闪）；解不出留空格，不摆碎图。 */
  const thumbFrameCache = new Map<string, string>();
  const thumbFramePending = new Map<string, Promise<string>>();
  function grabVideoFrame(url: string): Promise<string> {
    const hit = thumbFramePending.get(url);
    if (hit) return hit;
    const p = new Promise<string>((resolve, reject) => {
      const vid = document.createElement("video");
      vid.muted = true;
      vid.preload = "auto";
      vid.src = url;
      vid.onloadeddata = () => {
        try {
          vid.currentTime = Math.min(0.1, (vid.duration || 0.2) / 2);
        } catch {
          reject(new Error("seek-failed"));
        }
      };
      vid.onseeked = () => {
        try {
          const canvas = document.createElement("canvas");
          canvas.width = THUMB_W * 2;
          canvas.height = Math.round((vid.videoHeight / Math.max(1, vid.videoWidth)) * THUMB_W * 2) || THUMB_W;
          const ctx = canvas.getContext("2d");
          if (!ctx) { reject(new Error("no-ctx")); return; }
          ctx.drawImage(vid, 0, 0, canvas.width, canvas.height);
          resolve(canvas.toDataURL("image/png"));
        } catch (exc) {
          reject(exc instanceof Error ? exc : new Error(String(exc)));
        }
      };
      vid.onerror = () => reject(new Error("decode-failed"));
    });
    thumbFramePending.set(url, p);
    void p.then((data) => { thumbFrameCache.set(url, data); }).catch(() => undefined);
    return p;
  }

  function thumbEl(job: JobSnapshot): HTMLElement {
    const box = el("div", { class: "ns-queue-thumb" });
    const first = (job.artifacts ?? [])[0];
    // 成片已被删掉：摆一张读不出来的碎图比空着更糟（灯箱那条链一样吃这个判断）
    if (missingArtifacts.has(job.id)) {
      box.classList.add("ns-queue-thumb-gone");
      box.appendChild(el("span", { class: "ns-queue-thumb-gone-mark", text: t("已删") }));
      box.title = t("这一发的成片已不在磁盘上：打开输出目录看看");
      box.addEventListener("click", () => void openArtifactDir());
      return box;
    }
    // 图铺缩略格；视频首帧让浏览器自己解（muted + metadata 预载，本地直链字节），
    // 不再等后端压一份 —— 压不出来就一直空着的那格就是这改之前的样子；解不出元素留空，不摆碎图。
    if (!first) return box;
    const firstKind = mediaKindOf(first);
    if (firstKind === "video") {
      const url = artifactUrl(first);
      box.title = tf("{0}（点开预览）", artifactName(first));
      box.addEventListener("click", () => openArtifact(first));
      const cached = thumbFrameCache.get(url);
      if (cached) {
        box.appendChild(el("img", {
          attrs: { src: cached, alt: artifactName(first), loading: "lazy", decoding: "async" },
        }));
        return box;
      }
      void grabVideoFrame(url).then(
        (data) => {
          if (box.isConnected) {
            box.appendChild(el("img", { attrs: { src: data, alt: artifactName(first), loading: "lazy" } }));
          }
        },
        () => { /* 解不出：格留空，不摆碎图 */ },
      );
      return box;
    }
    if (firstKind !== "image") return box;
    const img = el("img", {
      attrs: { src: assetUrl(artifactMediaId(first), "thumb", THUMB_W), alt: artifactName(first), loading: "lazy", decoding: "async" },
    });
    img.addEventListener("error", () => img.remove());
    box.title = tf("{0}（点开预览）", artifactName(first));
    box.addEventListener("click", () => openArtifact(first));
    box.appendChild(img);
    return box;
  }

  function rowEl(job: JobSnapshot): HTMLElement {
    const prog = jobProgress(job);
    const artifacts = job.artifacts ?? [];
    const caps = opts.caps?.() ?? null;
    const family = jobFamilyLabel(job.family, caps);
    const status = el("span", {
      class: "ns-queue-status"
        + (job.status === "succeeded" ? " ns-queue-status-done" : "")
        + (job.status === "failed" || job.status === "cancelled" ? " ns-queue-status-failed" : ""),
      text: job.status === "running" && job.steps > 0
        ? tf("生成中 {0}/{1}", job.step, job.steps)
        : jobStatusLabel(job.status),
    });
    const bar = el("div", { class: "ns-queue-bar" }, [
      el("div", { attrs: { style: `width:${prog.pct}%` } }),
    ]);
    bar.hidden = !(job.status === "running" && job.steps > 0);

    const meta = [el("span", { class: "ns-queue-time", text: clockOf(job.created), attrs: { title: t("提交时间") } })];
    // 链归属（一键链编排的 chain_id）：行上亮链标签，同链各段一眼认得出
    const chainTag = chainTagOf(job);
    if (chainTag) {
      meta.push(el("span", {
        class: "ns-queue-chain", text: chainTag,
        attrs: { title: tf("链 {0}", chainIdOf(job)) },
      }));
    }
    if (job.status !== "queued") {
      // 耗时要有「开始」才算得出：外部腿的 comfyui 作业没有开始时刻（实例不广播执行消息），
      // 0 ms 是编出来的数 —— 没有开始就摆破折号，不拿进队时间冒充。
      const started = Number(job.started ?? 0);
      meta.push(el("span", {
        class: "ns-queue-dur",
        text: started ? formatElapsed(jobElapsedMs(job)) : "—",
        attrs: { title: job.status === "running" ? t("已用时长") : t("生成耗时") },
      }));
    }
    if (artifacts.length > 1) {
      meta.push(el("span", { class: "ns-queue-cnt", attrs: { title: t("产物数量") }, text: countLabel(artifacts.length) }));
    }

    const actions = el("span", { class: "ns-queue-actions" });
    if (ACTIVE.includes(job.status)) {
      actions.appendChild(el("button", {
        class: "ns-queue-act", attrs: { type: "button" }, text: t("取消"),
        on: { click: () => void cancelRow(job.id) },
      }));
    } else if (artifacts.length) {
      const first = artifacts[0];
      const gone = missingArtifacts.has(job.id);
      actions.appendChild(el("button", {
        class: "ns-queue-act",
        attrs: { type: "button", title: gone ? t("这一发的成片已不在磁盘上：打开输出目录看看") : artifactName(first) },
        text: gone
          ? t("产物已不在")
          : artifacts.length > 1
            ? countLabel(artifacts.length)
            : (mediaKindOf(first) === "image" ? t("看图") : t("打开")),
        on: { click: () => (gone ? void openArtifactDir() : openArtifact(first)) },
      }));
      actions.appendChild(el("button", {
        class: "ns-queue-act", attrs: { type: "button", title: t("打开输出目录") },
        on: { click: () => void openArtifactDir() },
      }, [icon("folder", 12)]));
    }
    /* 到该页：提交时登记过落点就走那一条，没登记（重启前提交的）按类型落回生图 / 生视频页。 */
    const page = pages.get(job.id) ?? PAGE_BY_KIND[String(job.kind || "").toLowerCase()] ?? "";
    if (page && opts.go) {
      actions.appendChild(el("button", {
        class: "ns-queue-act",
        attrs: { type: "button", title: t("跳到提交这一发的页面") },
        text: t("到该页"),
        on: { click: () => opts.go?.(page) },
      }));
    }
    if (isTerminal(job.status)) {
      const drop = el("button", {
        class: "ns-queue-act ns-queue-drop", attrs: { type: "button", title: t("从列表移除") },
      }, [icon("cross", 12)]);
      drop.addEventListener("click", () => { jobs.delete(job.id); paint(); });
      actions.appendChild(drop);
    }

    return rowShell(job, family, meta, bar, status, actions);
  }

  /** 关联位：作业行 request 带 agent_run（agent 循环提交的那一发）挂一枚角标（title 是运行 id）——
   *  任务中心里引擎作业行与 agent 运行行是两本账，这枚角标让这对行读成一件事。 */
  function agentRunChip(job: JobSnapshot): HTMLElement | null {
    const request = (job.request ?? {}) as Record<string, unknown>;
    const runId = String(request.agent_run ?? "").trim();
    if (!runId) return null;
    return el("span", {
      class: "ns-queue-kind ns-queue-kind-agent",
      attrs: { title: tf("Agent 运行 {0}", runId) },
      text: t("agent 驱动"),
    });
  }

  function rowShell(job: JobSnapshot, family: string, meta: HTMLElement[], bar: HTMLElement, status: HTMLElement, actions: HTMLElement): HTMLElement {
    return el("div", { class: "ns-queue-row" }, [
      thumbEl(job),
      el("div", { class: "ns-queue-main" }, [
        el("div", { class: "ns-queue-top" }, [
          el("span", { class: "ns-queue-kind", text: jobKindLabel(job.kind) }),
          ...(agentRunChip(job) ? [agentRunChip(job)] : []),
          el("span", { class: "ns-queue-label", attrs: { title: family }, text: family }),
          el("span", { class: "ns-queue-prompt", attrs: { title: jobPromptOf(job) }, text: jobPromptOf(job) || t("无") }),
        ]),
        el("div", { class: "ns-queue-meta" }, meta),
        bar,
      ]),
      el("div", { class: "ns-queue-side" }, [status, actions]),
    ]);
  }

  /** 状态筛子：只列队列里真出现过的（口径在 jobStatusChips），点一颗就收一层。 */
  function paintChips(all: JobSnapshot[]): void {
    const list2 = jobStatusChips(all);
    clear(chips);
    for (const chip of list2) {
      chips.appendChild(el("button", {
        class: "ns-queue-chip" + (filter.status === chip.id ? " is-on" : ""),
        attrs: { type: "button", title: t("只看这一类") },
        on: { click: () => { filter = { ...filter, status: chip.id }; paint(); } },
      }, [
        el("span", { text: chip.label }),
        el("span", { class: "ns-queue-chip-n", text: String(chip.count) }),
      ]));
    }
    // 空队列时只剩一颗「全部」：一颗没有意义的筛子不占版面
    chips.hidden = list2.length <= 1;
  }

  /** 重铺签名：行内容没动就不重铺 DOM —— 每 tick 整列重建 + 视频首帧重解码 = 肉眼可见的
   *  闪动（2026-12-14 用户报「这页不断在刷新 / 图标间歇闪动」）。签名吃状态 / 步数 / 产物数 / 错误。 */
  function sigNow(): string {
    const hubSig = hub === null ? ""
      : `${hub.active?.item_id ?? ""}:${hub.active?.state ?? ""}:${hub.active?.pct ?? 0}:${hub.queue.length}`;
    return [...jobs.values()]
      .map((j) => `${j.id}:${j.status}:${j.step}:${(j.artifacts ?? []).length}:${j.error ?? ""}`)
      .join("|") + `#${hubSig}`;
  }
  let lastPaintSig = "";

  function paint(): void {
    const all = sorted();
    const shown = filterJobs(all, filter);
    const active = shown.filter((j) => ACTIVE.includes(j.status));
    const done = shown.filter((j) => !ACTIVE.includes(j.status));
    clear(list);
    // 取件行置顶：在跑一条 + 队列（hub 账不走引擎队列，引擎离线也摆）
    const hubRowsNow = hubRows();
    hubRowsNow.forEach((d, i) => list.appendChild(hubRowEl(d, i === 0 && (hub?.queue?.length ?? 0) > 0)));
    let day = "";
    for (const job of [...active, ...done]) {
      const label = dayOf(job.created);
      if (label !== day) {
        day = label;
        list.appendChild(el("div", { class: "ns-queue-day", text: label }));
      }
      list.appendChild(rowEl(job));
    }
    empty.hidden = shown.length > 0;
    // 空态三句分开：服务不在 / 队列真空 / 筛完没有（共用一句就是把三件事说成一件）
    empty.textContent = jobEmptyText({ offline: !online, total: all.length, shown: shown.length });
    summary.textContent = jobSummaryText(all, shown.length);
    summary.hidden = all.length === 0;
    paintChips(all);
    renderBadge();
  }

  /* ---------- 进出：展开才轮询与订阅进度流，收起全停表 ---------- */

  /** 展开那一发：历史一条 + 实时一条（实时覆盖同 id 的历史行）。离线只剩历史这条腿。
   *  取件 hub 另有一条腿（宿主路由，引擎停着也读得到）：在跑一条 + 队列进面板同列。 */
  async function pull(): Promise<void> {
    const rows = await loadHistoryRows();
    seedHistory(rows);
    applyEntry();
    hub = await engine.modelHubState().catch(() => null);
    if (online) await pullLive();
    paint();
    lastPaintSig = sigNow();
  }

  /** 轮询只跑实时那条：历史每 2s 重读没有意义（落库就在读侧那一发，轮一次等于写一次）；
   *  但外部 provider 作业不在引擎实时腿里（/engine/jobs 没有它、也没有 SSE），
   *  这一发顺带逐条补 /studio/providers/jobs/{id}，否则行永远冻在 queued/running。 */
  async function pullLive(): Promise<void> {
    // 取件腿不吃引擎在线位：宿主路由独立于引擎进程，离线也读得到在跑/队列
    hub = await engine.modelHubState().catch(() => hub);
    if (online) {
      try {
        const res = await engine.jobs();
        // 外部作业的历史行：宿主巡检把终态落库，本面板历史是展开那一发读的 ——
        // 外部作业在途时每 tick 重读历史按 id 并进来（实时腿随后覆盖同 id），行不冻在 queued。
        if (activeJobs().some((j) => j.provider && j.provider !== "neolab")) {
          try {
            const rows = await loadHistoryRows();
            for (const job of seedJobs(rows, [])) jobs.set(job.id, job);
          } catch { /* 瞬态失败：等下一 tick */ }
        }
        merge(res.jobs);
        await pullExternal();
      } catch (exc) {
        // 面板里不弹错误框：顶栏那颗灯已经说了在线 / 已停止，这里只把话留在空态那一行
        if ((exc as { code?: string }).code === "service_unreachable") setOnline(false);
      }
    }
    const sig = sigNow();
    if (sig !== lastPaintSig) {
      lastPaintSig = sig;
      paint();
    }
    if (online) for (const job of activeJobs()) subscribe(job.id);
  }

  /** 外部作业轨（与 video 页同口径）：逐条轮在途的外部作业，终态把行收口（含产物与耗时收口用的 finished）。 */
  async function pullExternal(): Promise<void> {
    const external = activeJobs().filter((j) => j.provider && j.provider !== "neolab");
    if (external.length === 0) return;
    await Promise.all(external.map(async (job) => {
      try {
        const snap = await engine.providerJob(job.id);
        const hit = jobs.get(job.id);
        if (!hit) return;
        jobs.set(job.id, {
          ...hit,
          status: (snap.status === "completed" ? "succeeded"
            : snap.status === "failed" ? "failed"
            : snap.status === "running" ? "running" : "queued") as JobSnapshot["status"],
          stage: snap.stage ?? hit.stage,
          step: snap.step ?? hit.step,
          steps: snap.steps ?? hit.steps,
          artifacts: mediaArtifacts(snap.artifacts ?? hit.artifacts),
          error: snap.error || hit.error,
          started: snap.started ?? hit.started,
          finished: snap.finished ?? hit.finished,
        });
        noteIfTerminal(hit, jobs.get(job.id));
      } catch {
        /* 瞬态轮询失败：行留上一发状态，下一 tick 再补；宿主重启后的终态由历史重读兜（stale 清理） */
      }
    }));
  }

  /** 读数那一格的颜色档：`warn` / `crit` 两档由 tasks-view 的占比阈值定。 */
  function setMemLevel(node: HTMLElement, level: string): void {
    node.classList.toggle("warn", level === "warn");
    node.classList.toggle("crit", level === "crit");
  }

  async function pollMem(): Promise<void> {
    /* 两条读数都出自服务进程（浏览器直连拿不到实时内存/显存）：引擎停着也读得到，
       「清理」「显存占用」本来就是服务进程的账，不该跟引擎探针绑在一起。 */
    try {
      const mem = await studio.memory().catch(() => null);
      const vramTotal = Number(mem?.vram_total_mb ?? 0);
      const vramUsed = Number(mem?.vram_used_mb ?? 0);
      if (vramTotal > 0) {
        vramUsedMiB = vramUsed;
        memVram.hidden = false;
        memVram.textContent = memItemText(t("显存"), vramUsed, vramTotal);
        setMemLevel(memVram, memLevelClass(vramUsed, vramTotal));
      } else {
        // 服务读不到驱动级显存（没 NVML / 无驱动）：落回引擎契约那份空闲，口径说明白是「空闲」
        const health = online ? await engine.health().catch(() => null) : null;
        if (health?.cuda) {
          memVram.hidden = false;
          memVram.textContent = vramFreeText(Number(health.vram_free_mib));
          setMemLevel(memVram, health.vram_free_mib < 1024 ? "crit" : health.vram_free_mib < 2048 ? "warn" : "");
        } else {
          vramUsedMiB = null;
          memVram.hidden = true;
          memVram.textContent = "";
          setMemLevel(memVram, "");
        }
      }
      // 内存那一格：读数有效才占位（参考端 setMemItem 同口径：总量无效就收起这一格）
      const total = Number(mem?.ram_total_mb ?? 0);
      const used = Number(mem?.ram_used_mb ?? 0);
      memRam.hidden = !(total > 0);
      memRam.textContent = total > 0 ? memItemText(t("内存"), used, total) : "";
      setMemLevel(memRam, memLevelClass(used, total));
    } catch {
      memVram.hidden = true;
      memVram.textContent = "";
      setMemLevel(memVram, "");
      memRam.hidden = true;
      memRam.textContent = "";
      setMemLevel(memRam, "");
    }
  }

  function armTimers(on: boolean): void {
    // 面板轮询的真起停都过这里（setOpen / setOnline 两条腿）：notifications 的慢轮照着让位，
    // 同一份 /engine/jobs 不养两个轮询（面板开着时它自己的轮询 + 终态挂接已覆盖落账）。
    notePanelOpen(on);
    if (!on) {
      if (pollTimer !== null) { window.clearInterval(pollTimer); pollTimer = null; }
      if (memTimer !== null) { window.clearInterval(memTimer); memTimer = null; }
      closeStreams();
      return;
    }
    if (pollTimer === null) pollTimer = window.setInterval(() => void pullLive(), jobPollMs(true));
    if (memTimer === null) memTimer = window.setInterval(() => void pollMem(), MEM_POLL_MS);
    void pollMem();
  }

  async function cancelRow(id: string): Promise<void> {
    try {
      await engine.cancel(id);
      toast(tf("已请求取消 {0}", id));
      await pull();
    } catch (exc) {
      toast(errText(exc));
    }
  }

  clearBtn.addEventListener("click", () => {
    clearBtn.disabled = true;
    clearBtn.textContent = t("清理中…");
    void (async () => {
      const before = vramUsedMiB;
      let result = "";
      try {
        const res = await engine.unload();
        result = res.unloaded ? t("已卸载") : t("卸载未生效");
      } catch (exc) {
        result = errText(exc);
      }
      /* 报得出具体的释放量才报数（参考端 setClearResult）：卸载要等显存真降下来，隔 1.2 秒再读一发。
         报不出差值（服务读不到显存 / 清完不降）就退回上面那句，不编一个「释放了 X」。 */
      if (before !== null) {
        await new Promise((resolve) => window.setTimeout(resolve, 1200));
        const mem = await studio.memory().catch(() => null);
        result = memFreedText(before, Number(mem?.vram_used_mb ?? 0)) || result;
      }
      clearBtn.textContent = result;
      window.setTimeout(() => {
        clearBtn.disabled = false;
        clearBtn.textContent = t("清理");
      }, 2500);
      void pollMem();
    })();
  });

  function setOpen(on: boolean): void {
    panelEl.hidden = !on;
    if (!on) { armTimers(false); return; }
    void pull();
    armTimers(true);
  }

  toggleEl.addEventListener("click", () => setOpen(panelEl.hidden));
  searchIn.addEventListener("input", () => {
    filter = { ...filter, q: searchIn.value };
    paint();
  });
  /* 提交那一发：展开面板并登记「到该页」的落点（queueTrack 抛的事件，参考端 queueTrack 同口径）。 */
  window.addEventListener("neo:queue-track", (e) => {
    const detail = (e as CustomEvent<{ id?: string; page?: string }>).detail ?? {};
    if (detail.id && detail.page) pages.set(detail.id, detail.page);
    setOpen(true);
  });

  /** 顶栏那颗钮：在线就亮着；离线只要还有历史可读也留着入口（参考端 `show = on || history`）。 */
  function applyEntry(): void {
    toggleEl.hidden = !queueEntryVisible(online, historyCount);
    if (toggleEl.hidden) panelEl.hidden = true;
  }

  function setOnline(on: boolean): void {
    online = on;
    if (!on) {
      panelEl.hidden = true;
      armTimers(false);
    }
    applyEntry();
    paint();
  }

  paint();
  /* 开机先读一次历史：离线时那颗钮留不留，看的是「还有没有历史可读」，不能等顶栏探针回来才决定。 */
  void (async () => {
    seedHistory(await loadHistoryRows());
    applyEntry();
    paint();
  })();
  return { refresh: pull, setOnline, open: () => setOpen(true) };
}