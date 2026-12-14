/**
 * 开机向导（M24）：一台新机器从「引擎在不在」到「能出第一发」的全流程。
 *
 * 五步：引擎健康 → 模型缺口 → 一键补缺（hub/start_batch）→ 预装载探针 → 放行。
 * 向导只做编排，不发明第二份能力：
 *  - 缺口清单 = `engine.modelGaps()`（与模型库同一份，引擎侧 catalog 真源）；
 *  - 批量取件 = `engine.modelHubStartBatch()`（后端整批解析 + 放行，任一条被拒整批不动）；
 *  - 就绪闸门 = `engine.sessionLoad()`（/engine/session/load 预装载代理，作业走 SSE 收口）；
 *  - 取件进度 = hub/state 轮询（`shouldPollHub`：有活儿才轮，落定停表）。
 * 每步可跳过；引擎没就绪照样能走缺口 / 取件（取件不吃引擎），到探针步再回头要引擎。
 * 预装载的 `models` 一律取家族出厂档（manifest.families[].roles[].default）——
 * 向导只测「机器装不装得下这一家」，不替用户挑权重。
 */
import {
  EngineError,
  engine,
  openJobEvents,
  type HubState,
  type JobSnapshot,
  type Manifest,
  type ModelGaps,
  type ModelGapItem,
} from "../engine";
import {
  POLL_MS,
  batchBusy,
  bytesText,
  percentOf,
  progressLine,
  stateText,
} from "../lib/model-hub";
import { missingItems, usable } from "../lib/model-gaps";
import { sizeText } from "../lib/models-view";
import { batchIdsOf, familyOf, probeSizeOf, shouldPollHub } from "../lib/wizard";
import { button, clear, el, errorBox, panel, toast } from "../ui";
import { t, tf } from "../lib/i18n";
import type { PageContext } from "../lib/registry";

const errText = (exc: unknown): string =>
  exc instanceof EngineError ? `${exc.code}：${exc.message}` : String(exc);

const STEPS = [t("引擎健康"), t("模型缺口"), t("取件补缺"), t("预装载探针"), t("放行")];

/** 一步的静态文案：标题 + 一句说明（说明里允许 {0} 占位）。 */
function stepText(step: number): { title: string; sub: string } {
  switch (step) {
    case 0: return { title: STEPS[0], sub: t("引擎装配好没好 · 健康接口回不回") };
    case 1: return { title: STEPS[1], sub: t("缺口清单里还缺哪几发 · 必需先补") };
    case 2: return { title: STEPS[2], sub: t("一键补缺：缺的进队列，一次一条接力下") };
    case 3: return { title: STEPS[3], sub: t("把家族权重装进常驻会话 · 探针尺寸对齐家族潜格") };
    default: return { title: STEPS[4], sub: t("缺口补齐且探针装载成功 = 这台机器能跑") };
  }
}

export async function renderWizard(host: HTMLElement, _ctx: PageContext = { query: {} }): Promise<void> {
  clear(host);
  const page = panel(t("向导"), t("引擎 → 缺口 → 取件 → 预装载，一路走到底"));
  host.appendChild(page.root);

  let step = 0;
  let manifest: Manifest | null = null;
  let gaps: ModelGaps | null = null;
  let hubState: HubState | null = null;
  let chosenFamily = "";
  let health: Record<string, unknown> | null = null;
  let healthErr = "";
  let busy = false;
  let probe: { job: JobSnapshot | null; status: string; code: string; message: string } | null = null;
  let hubTimer: ReturnType<typeof setInterval> | null = null;
  let jobStop: (() => void) | null = null;

  const body = el("div", { class: "ns-wizard-body" });
  const nav = el("div", { class: "ns-wizard-nav" });
  page.body.appendChild(el("div", { class: "ns-wizard-steps" }));
  page.body.appendChild(body);
  page.body.appendChild(nav);

  function stopPoll(): void {
    if (hubTimer === null) return;
    clearInterval(hubTimer);
    hubTimer = null;
  }
  function stopJob(): void {
    if (jobStop) { jobStop(); jobStop = null; }
  }
  function leavePage(): void {
    stopPoll();
    stopJob();
  }

  /** 步骤条：当前步点亮，已走到的步可点回去（跳过与重看都不拦）。 */
  function drawSteps(): void {
    const box = page.body.firstElementChild as HTMLElement;
    clear(box);
    STEPS.forEach((label, i) => {
      box.appendChild(el("button", {
        class: `ns-wizard-step${i === step ? " is-on" : ""}${i < step ? " is-done" : ""}`,
        attrs: { type: "button", disabled: i > step && busy ? "true" : "" },
        text: `${i + 1}. ${label}`,
        on: { click: () => { if (i <= step) { step = i; draw(); } } },
      }));
    });
  }

  /** 底部导航：上一步 / 跳过 / 下一步（每步自己定「下一步」能不能点）。 */
  function drawNav(nextLabel: string, nextOk: boolean, onNext: () => void): void {
    clear(nav);
    if (step > 0) nav.appendChild(button(t("上一步"), () => { step -= 1; draw(); }));
    nav.appendChild(el("div", { class: "ns-wizard-nav-gap" }));
    nav.appendChild(button(t("跳过"), () => { step += 1; draw(); }, "ghost"));
    const next = button(nextLabel, onNext, "primary") as HTMLButtonElement;
    next.disabled = !nextOk;
    nav.appendChild(next);
  }

  /* ---------- 第 1 步：引擎健康 ---------- */
  function stepHealth(): void {
    clear(body);
    body.appendChild(el("div", { class: "ns-wizard-head" }, [
      el("div", { class: "ns-wizard-title", text: stepText(0).title }),
      el("div", { class: "ns-wizard-sub", text: stepText(0).sub }),
    ]));
    const out = el("div", { class: "ns-wizard-out" });
    body.appendChild(out);
    const probeBtn = button(t("开始检测"), () => {
      void engine.health().then((d) => {
        health = d as unknown as Record<string, unknown>;
        healthErr = "";
        draw();
      }).catch((exc) => {
        health = null;
        healthErr = errText(exc);
        draw();
      });
    }, "primary");
    body.appendChild(probeBtn);
    if (health) {
      out.appendChild(el("div", {
        class: "ns-wizard-ok",
        text: tf("引擎在 · 版本 {0} · 模型根 {1}", String(health.version ?? "?"), String(health.model_root ?? "?")),
      }));
      drawNav(t("下一步"), true, () => { step += 1; void loadGaps(); });
    } else if (healthErr) {
      out.appendChild(errorBox("engine_unreachable", healthErr));
      out.appendChild(el("div", { class: "ns-wizard-note", text: t("引擎没起来也能往下走：取件不吃引擎，探针步再回头") }));
      drawNav(t("下一步"), true, () => { step += 1; void loadGaps(); });
    } else {
      out.appendChild(el("div", { class: "ns-wizard-note", text: t("先探一发引擎健康（也可以直接跳过）") }));
      drawNav(t("下一步"), true, () => { step += 1; void loadGaps(); });
    }
  }

  /* ---------- 第 2 步：模型缺口 ---------- */
  function stepGaps(): void {
    clear(body);
    body.appendChild(el("div", { class: "ns-wizard-head" }, [
      el("div", { class: "ns-wizard-title", text: stepText(1).title }),
      el("div", { class: "ns-wizard-sub", text: stepText(1).sub }),
    ]));
    if (!gaps) {
      body.appendChild(el("div", { class: "ns-wizard-note", text: t("缺口清单还没读到：点「重新检测」再试") }));
      body.appendChild(button(t("重新检测"), () => void loadGaps().then(draw), "primary"));
      drawNav(t("下一步"), true, () => { step += 1; draw(); });
      return;
    }
    const g = usable(gaps);
    if (!g) {
      body.appendChild(errorBox(gaps.code || "gaps_unavailable", t("缺口清单不可用")));
      drawNav(t("下一步"), true, () => { step += 1; draw(); });
      return;
    }
    const famSel = el("select", { class: "input select", attrs: { "aria-label": t("家族") } }) as HTMLSelectElement;
    famSel.appendChild(el("option", { text: t("全部家族"), attrs: { value: "" } }));
    for (const f of g.families) {
      famSel.appendChild(el("option", {
        text: `${f.family} · ${t("缺")} ${f.missing}`,
        attrs: { value: f.family },
      }));
    }
    famSel.value = chosenFamily;
    famSel.addEventListener("change", () => { chosenFamily = famSel.value; draw(); });
    body.appendChild(el("div", { class: "ns-wizard-row" }, [
      el("span", { class: "ns-wizard-label", text: t("家族") }), famSel,
      button(t("重新检测"), () => void loadGaps().then(draw), "ghost"),
    ]));
    const items = gapItemsOfFamily(g, chosenFamily);
    const miss = missingItems(items);
    body.appendChild(el("div", {
      class: "ns-wizard-summary",
      text: tf("缺 {0} 项 · 必需 {1} 项 · 约 {2} GB", g.missing_total, g.required_missing, g.missing_gb.toFixed(1)),
    }));
    const list = el("div", { class: "ns-wizard-list" });
    for (const item of miss.slice(0, 40)) list.appendChild(gapRow(item));
    if (miss.length > 40) list.appendChild(el("div", { class: "ns-wizard-note", text: tf("还有 {0} 项没列（去模型库看全量）", miss.length - 40) }));
    if (!miss.length) list.appendChild(el("div", { class: "ns-wizard-ok", text: t("这一家没有缺口：权重都在盘上") }));
    body.appendChild(list);
    drawNav(t("下一步"), true, () => { step += 1; void refreshHub().then(draw); });
  }

  /** 缺口清单里这一家的条目（不选家族 = 全部；顺序与模型库一致：必需先）。 */
  function gapItemsOfFamily(g: ModelGaps, family: string): ModelGapItem[] {
    const want = String(family || "").toLowerCase();
    return g.items.filter((i) => !want || i.family === want);
  }

  function gapRow(item: ModelGapItem): HTMLElement {
    return el("div", { class: "ns-wizard-gap-row" }, [
      el("span", { class: "ns-wizard-gap-id mono", text: item.id }),
      el("span", { class: "ns-wizard-gap-role", text: item.role }),
      el("span", { class: "ns-wizard-gap-size", text: sizeText(item.size_gb) }),
      el("span", {
        class: `ns-wizard-gap-flag is-${item.required ? "required" : "optional"}`,
        text: item.required ? t("必需") : t("可选"),
      }),
    ]);
  }

  /* ---------- 第 3 步：一键补缺 ---------- */
  function stepFetch(): void {
    clear(body);
    body.appendChild(el("div", { class: "ns-wizard-head" }, [
      el("div", { class: "ns-wizard-title", text: stepText(2).title }),
      el("div", { class: "ns-wizard-sub", text: stepText(2).sub }),
    ]));
    if (!hubState) {
      body.appendChild(el("div", { class: "ns-wizard-note", text: t("取件状态读不到：先读一发再试") }));
      body.appendChild(button(t("重新检测"), () => void refreshHub().then(draw), "primary"));
      drawNav(t("下一步"), true, () => { step += 1; draw(); });
      return;
    }
    const ids = batchIdsOf(gaps, hubState);
    const busyNow = batchBusy(hubState);
    body.appendChild(el("div", { class: "ns-wizard-summary", text: tf("可批量补缺 {0} 条", ids.length) }));
    if (ids.length) {
      const btn = button(tf("一键补缺 {0} 条", ids.length), () => {
        busy = true;
        draw();
        void engine.modelHubStartBatch(ids).then((st) => {
          hubState = st;
          toast(t("已排进队列"));
        }).catch((exc) => {
          toast(`${t("取件操作失败")}：${errText(exc)}`);
        }).finally(() => { busy = false; draw(); });
      }, "primary") as HTMLButtonElement;
      if (busyNow) {
        btn.disabled = true;
        btn.title = t("有取件在跑 / 在队：这一批排不进第二条队列");
      }
      body.appendChild(el("div", { class: "ns-wizard-row" }, [
        btn,
        el("span", { class: "ns-wizard-note", text: t("一次一条接力下；有断点的从断点续") }),
      ]));
    } else {
      body.appendChild(el("div", { class: "ns-wizard-note", text: t("没有可批量的缺口：整仓浏览的条目要先进仓库挑文件") }));
    }
    const active = hubState.active;
    if (active) {
      const pct = percentOf(active);
      const fill = el("div", { class: "ns-wizard-bar-fill" });
      fill.style.width = `${pct.toFixed(1)}%`;
      body.appendChild(el("div", { class: "ns-wizard-row" }, [
        el("span", { class: `ns-wizard-hub-state is-${active.state}`, text: stateText(active.state) }),
        el("span", { class: "mono", text: active.filename }),
        el("span", { class: "ns-wizard-note mono", text: `${pct.toFixed(pct >= 10 ? 0 : 1)}%` }),
      ]));
      body.appendChild(el("div", { class: "ns-wizard-bar" }, [fill]));
      body.appendChild(el("div", { class: "ns-wizard-note", text: progressLine(active) }));
      for (const row of hubState.queue ?? []) {
        body.appendChild(el("div", { class: "ns-wizard-note" }, [
          el("span", { class: "ns-wizard-hub-state is-queued", text: stateText(row.state) }),
          el("span", { text: ` ${row.filename} · ${row.total ? bytesText(row.total) : "-"}` }),
        ]));
      }
    }
    drawNav(t("下一步"), true, () => { step += 1; draw(); });
  }

  /* ---------- 第 4 步：预装载探针 ---------- */
  function stepProbe(): void {
    clear(body);
    body.appendChild(el("div", { class: "ns-wizard-head" }, [
      el("div", { class: "ns-wizard-title", text: stepText(3).title }),
      el("div", { class: "ns-wizard-sub", text: stepText(3).sub }),
    ]));
    if (!manifest) {
      body.appendChild(el("div", { class: "ns-wizard-note", text: t("引擎 manifest 没读到：先回第 1 步探引擎") }));
      body.appendChild(button(t("重新检测"), () => void loadManifest().then(draw), "primary"));
      drawNav(t("下一步"), true, () => { step += 1; draw(); });
      return;
    }
    const fams = Object.keys(manifest.families);
    const famSel = el("select", { class: "input select", attrs: { "aria-label": t("家族") } }) as HTMLSelectElement;
    for (const id of fams) {
      famSel.appendChild(el("option", { text: manifest.families[id].display || id, attrs: { value: id } }));
    }
    famSel.value = familyOf(chosenFamily, manifest) || fams[0] || "";
    famSel.addEventListener("change", () => { chosenFamily = famSel.value; draw(); });
    body.appendChild(el("div", { class: "ns-wizard-row" }, [
      el("span", { class: "ns-wizard-label", text: t("家族") }), famSel,
    ]));
    const spec = manifest.families[famSel.value];
    const size = probeSizeOf(spec);
    body.appendChild(el("div", {
      class: "ns-wizard-note",
      text: tf("探针尺寸 {0}×{1}（对齐家族潜格 {2}）", size.width, size.height,
        String(spec?.latent?.spatial_down ?? 16)),
    }));
    if (probe) {
      const st = probe.status;
      body.appendChild(el("div", {
        class: st === "succeeded" ? "ns-wizard-ok" : "ns-wizard-bad",
        text: st === "succeeded"
          ? t("预装载成功：家族权重已装进常驻会话")
          : t("预装载失败（错误码原样上屏）"),
      }));
      if (probe.code) body.appendChild(errorBox(probe.code, probe.message));
      body.appendChild(button(t("再探一发"), () => void runProbe(famSel.value), "ghost"));
    } else {
      body.appendChild(button(tf("预装载 {0}", famSel.value), () => void runProbe(famSel.value), "primary"));
    }
    drawNav(t("下一步"), true, () => { step += 1; draw(); });
  }

  /** 预装载一发：提交 → SSE 收口 → 快照落进 probe。错误码原样上屏（model_required 等）。 */
  async function runProbe(family: string): Promise<void> {
    const spec = manifest?.families[family];
    const models: Record<string, string> = {};
    for (const r of spec?.roles ?? []) {
      if (r.default) models[r.role] = r.default;
    }
    probe = { job: null, status: t("排队中…"), code: "", message: "" };
    draw();
    try {
      const job = await engine.sessionLoad({ family, models });
      probe.job = job;
      probe.status = String(job.status ?? "");
      stopJob();
      jobStop = openJobEvents(job.id, (_kind, snap) => {
        const status = String(snap.status ?? "");
        probe!.status = status;
        probe!.code = String(snap.code ?? "");
        probe!.message = String(snap.error ?? "");
        draw();
        if (status === "succeeded" || status === "failed" || status === "cancelled") stopJob();
      }, (msg) => {
        probe!.status = t("进度流断开");
        probe!.message = msg;
        draw();
      });
    } catch (exc) {
      const err = exc instanceof EngineError ? exc : null;
      probe = { job: null, status: "failed", code: err?.code ?? "unknown", message: err?.message ?? String(exc) };
      draw();
    }
  }

  /* ---------- 第 5 步：放行 ---------- */
  function stepFinish(): void {
    clear(body);
    const ok = probe?.status === "succeeded";
    body.appendChild(el("div", { class: "ns-wizard-head" }, [
      el("div", { class: "ns-wizard-title", text: ok ? t("全部就绪") : t("还没就绪") }),
      el("div", { class: "ns-wizard-sub", text: stepText(4).sub }),
    ]));
    body.appendChild(el("div", {
      class: ok ? "ns-wizard-ok" : "ns-wizard-bad",
      text: ok
        ? t("缺口补齐、探针装载成功：这台机器可以出第一发了")
        : t("探针还没过：回第 4 步再探一发（或去模型库补权重）"),
    }));
    body.appendChild(button(ok ? t("去模型库") : t("重新检测"), () => {
      if (ok) { location.hash = "#/models"; return; }
      step = 0; probe = null; draw();
    }, ok ? "primary" : "ghost"));
    drawNav(t("完成"), true, () => { location.hash = "#/image"; });
  }

  /* ---------- 数据加载与总调度 ---------- */
  async function loadGaps(): Promise<void> {
    try { gaps = await engine.modelGaps(); } catch { gaps = null; }
  }
  async function loadManifest(): Promise<void> {
    try { manifest = await engine.manifest(); } catch { manifest = null; }
  }
  async function refreshHub(): Promise<void> {
    try { hubState = await engine.modelHubState(); } catch { hubState = null; }
  }

  function draw(): void {
    stopPoll();
    drawSteps();
    switch (step) {
      case 0: stepHealth(); break;
      case 1: stepGaps(); break;
      case 2: stepFetch(); break;
      case 3: stepProbe(); break;
      default: stepFinish(); break;
    }
    // 取件在跑 / 在队：0.9s 轮一次，落定了停表（判据与模型库同一份 shouldPollHub）
    if (shouldPollHub(hubState)) {
      hubTimer = setInterval(() => {
        void engine.modelHubState().then((st) => { hubState = st; if (step === 2) draw(); })
          .catch(() => { hubState = null; });
      }, POLL_MS);
    }
  }

  window.addEventListener("neo:page-leave", leavePage, { once: true });
  void loadManifest();
  void loadGaps();
  void refreshHub();
  draw();
}