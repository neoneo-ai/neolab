/**
 * gen.ts — 画布上的生成链（源 studio/web/studio/pages/canvas/{gen,gen-image,gen-video,gen-state}.js 收窄移植）。
 *
 * M10 只建得出两条链：出图（含图像编辑）与出片，请求走新 app 的引擎口
 * （engine.submitImage / submitVideo + openJobEvents 的 SSE），源端那套 /neo_gen/* 技能路由不在这一版里。
 * 故事板那条后补（LLM 镜头表：llmStream 收帧 → lib/storyboard.ts 解析 → 写 metadata.shots，
 * 不进生图生片口）；enhance / reverse 两条要等 M11 的 llm.py，recipe 车厢要等 M12 配方页 ——
 * 注册表里那几行没有 run，卡面上不铺运行钮（见 lib/canvas-store.ts 的 runKind）。
 *
 * 三条口径写在最前面：
 *  1) 只吃直接上游：素材与正文按连线顺序取，停用节点跳过；
 *  2) 结果写回下游：先按连线顺序填连着的空落点（图片节点 / 视频节点），填不下才新建；
 *  3) 切画布与卸页先停流：结果不写旧画布（ctx.detachRuns 走 stopAll）。
 */
import { el, toast } from "../../ui";
import { icon, setIconLabel } from "../../lib/icons";
import { t, tf } from "../../lib/i18n";
import { EngineError, engine, openJobEvents, studio } from "../../engine";
import type { Manifest } from "../../engine";
import { applyStoredValues, genParamChips, type GenParamChips } from "../../composer";
import { myPresetsChip, stashGuideSeed } from "../../lib/preset-guide";
import {
  RUN_LABELS, createCanvasNode, downstreamNodes, faceFor, genStatusText, isDisabled, metaNum, metaStr,
  nodeContent, nodeParams, nodePath, nodeShots, runKind, runLabelFor, upstreamNodes,
} from "../../lib/canvas-store";
import { placeGrid } from "../../lib/canvas-geometry";
import { GEN_KIND_DEFAULTS, familyShortName } from "../../lib/gen-params";
import { applyLlmFrame, createLlmAccumulator } from "../../lib/llm-view";
import { parseStoryboardShots, shotFrames, shotPrompt } from "../../lib/storyboard";
import { queueTrack } from "../../lib/queue-panel";
import type { CanvasNode } from "../../lib/canvas-store";
import type { GenRunState, NodeHooks } from "./nodes";
import type { CanvasCtx } from "./context";

const TERMINAL = ["succeeded", "failed", "cancelled"];

function codeOf(exc: unknown): string {
  return exc instanceof EngineError ? exc.code : "unknown";
}

function textOf(exc: unknown): string {
  return exc instanceof Error ? exc.message : String(exc);
}

/** 一次在跑的链：状态行、作业 id 与那条 SSE 的收流把手 */
interface RunEntry extends GenRunState {
  jobId: string | null;
  stop: (() => void) | null;
  /** 这一发走外部 provider 轮询轨（无 SSE）：取消口与收流把手跟着分叉 */
  provider?: boolean;
}

/** 故事板行级一发（P1）：按 `nodeId:index` 记，结果写回 metadata.shots[i] 而非下游节点
 *  —— 行就是落点。settled 是批量腿的等待把手（行落终态收口）。 */
interface RowRun extends GenRunState {
  jobId: string | null;
  stop: (() => void) | null;
  settled?: Promise<void>;
  settle: (() => void) | null;
}

/** 生成节点上的共用参数胶囊按节点存一份（签名 + 那一套控件）：画布每改一格参数就整层重画，
 *  签名没变接同一块（下拉的焦点与滚动位置留着，挂在 body 上的面板不被重建）；家族换了、
 *  manifest 到手、这一发开跑 —— 签名变了才换新的。 */
interface ChipEntry {
  key: string;
  chips: GenParamChips;
}

export interface GenCtl extends NodeHooks {
  run(node: CanvasNode): void;
  /** 链编排入口：可等待版 run（ov 覆写 payload：chain_id / out_prefix 等，不改节点 meta） */
  runNode(node: CanvasNode, ov?: Record<string, unknown>): Promise<void>;
  /** 这一发在跑的作业 id（终态后清空：链编排要在终态前取走） */
  jobIdOf(node: CanvasNode): string;
  /** 节点胶囊参数的现值拷贝（链编排复制给后续段做预填）；没建过控件回 null */
  valuesOf(node: CanvasNode): Record<string, unknown> | null;
  promptOf(node: CanvasNode): string;
  stop(nodeId: string): void;
  stopAll(): void;
  /** 闸门：离线 / 这一链没有可用家族时说清缺哪一项 */
  gateNote(node: CanvasNode): string;
  /** 故事板行级（P1）：单行 [图]/[片]、批量（fill = 只补失败） */
  runShot(node: CanvasNode, index: number, which: "image" | "video"): void;
  runBatch(node: CanvasNode, which: "image" | "video" | "fill"): void;
  /** manifest 到手就把画布上每台生成节点的控件建起来（参数弹窗一开就有东西，不等运行那一发） */
  warm(): Promise<void>;
  /** 节点没了（删节点、切画布）就把这台节点的控件与面板一起收掉 */
  pruneNodes(): void;
}

/** 画布运行侧：状态表 + 三条回调 + 运行入口。页面把这一份交进节点卡面 */
export function createGenCtl(ctx: CanvasCtx): GenCtl {
  const runs = new Map<string, RunEntry>();
  const rowRuns = new Map<string, RowRun>();
  const chipCache = new Map<string, ChipEntry>();
  let manifest: Manifest | null = null;

  const entry = (nodeId: string): RunEntry => {
    let got = runs.get(nodeId);
    if (!got) {
      got = { status: "", done: 0, total: 0, jobId: null, stop: null };
      runs.set(nodeId, got);
    }
    return got;
  };

  const rowKey = (nodeId: string, index: number): string => `${nodeId}:${index}`;
  const rowEntry = (nodeId: string, index: number): RowRun => {
    const key = rowKey(nodeId, index);
    let got = rowRuns.get(key);
    if (!got) {
      got = { status: "", done: 0, total: 0, jobId: null, stop: null, settle: null };
      rowRuns.set(key, got);
    }
    return got;
  };

  async function ensureManifest(): Promise<Manifest | null> {
    if (manifest) return manifest;
    try {
      manifest = await engine.manifest();
    } catch {
      manifest = null;   // 引擎没就位：家族档空着，运行侧照旧按闸门说话
    }
    return manifest;
  }

  /* 引擎提供方（与出视频页同口径）：档位住模型家族弹窗底部（共用件的 provider 格，不铺第二份）；
     探测结果跨节点共享提示位 —— 不可用的家点名说清、不装绿，生成时后端按显式失败码拒。 */
  let providersState: { id: string; available: boolean }[] = [];
  let providersProbeFailed = false;
  const providerNotes: HTMLElement[] = [];
  function providerNoteText(): string {
    if (providersProbeFailed) return t("探测失败：生成时后端按显式失败码拒");
    if (!providersState.length) return t("读取中…");
    const bad = providersState.filter((p) => !p.available && p.id !== "neolab");
    return bad.length
      ? tf("{0} 当前不可用：{1}", bad.map((p) => p.id).join(" / "), t("看设置「外部提供方」一栏的探测明细"))
      : t("三家探测正常");
  }
  function paintProviderNotes(): void {
    const text = providerNoteText();
    for (const note of providerNotes) note.textContent = text;
  }
  void engine.providers().then((res) => {
    providersState = res.providers.map((p) => ({ id: p.id, available: p.available }));
    paintProviderNotes();
  }).catch(() => {
    providersProbeFailed = true;
    paintProviderNotes();
  });

  /** 这一链可用的家族：出图看 image_families、出片看 video_families（caps 是后端算好的那份） */
  function familiesFor(kind: string): { value: string; label: string }[] {
    const caps = ctx.caps;
    const table = kind === "video" ? caps?.video_families : caps?.image_families;
    return Object.entries(table || {}).map(([id, fam]) => ({ value: id, label: familyShortName(fam.display) || id }));
  }

  function gateNote(node: CanvasNode): string {
    const kind = runKind(node);
    if (!kind) return "";
    const labels = RUN_LABELS[kind];
    // 故事板腿走宿主的 LLM 链，不吃 ComfyUI 执行队列：闸门只有 LLM 密钥这一道
    if (kind === "storyboard") {
      return ctx.caps?.features?.llm ? "" : labels.gateNote;
    }
    if (ctx.locked) return labels.gateNote;
    if (!familiesFor(kind).length) {
      return tf("这一链没有可用家族：{0}", kind === "video" ? t("出片") : t("出图"));
    }
    return "";
  }

  /** 卡上的控件两行（形态照参考端 canvas gen-controls.js）：第一行是模型家族胶囊，
   *  第二行是尺寸 /（出片多一枚时长）/ 参数胶囊 + 运行钮（跑着时多一枚取消）。
   *  胶囊本体按节点签名存一份（chipCache）—— 画布每改一格参数就整层重画，签名没变接同一块，
   *  下拉的焦点与滚动位置留着；挂在 body 上的参数面板不被重建。 */
  function controls(node: CanvasNode): HTMLElement[] {
    const kind = runKind(node);
    if (!kind) return [];
    const labels = RUN_LABELS[kind];
    // 故事板腿没有参数胶囊（镜头表那条链吃的是上游正文与 LLM 密钥，不读卡不占显存）：
    // 一行运行钮，跑着时多一枚取消
    if (kind === "storyboard") {
      const sbSt = entry(node.id);
      const busy = sbSt.status === "queued" || sbSt.status === "running";
      const runBtn = el("button", {
        class: "ns-canvas-gen-btn ns-canvas-gen-go",
        attrs: { type: "button", title: labels.tip, "aria-label": labels.tip, ...(busy ? { disabled: "" } : {}) },
      });
      setIconLabel(runBtn, "wand", labels.btn);
      runBtn.addEventListener("click", () => run(node));
      const tail: HTMLElement[] = [runBtn];
      if (busy) {
        tail.push(el("button", {
          class: "ns-canvas-gen-btn ns-canvas-gen-stop",
          text: t("取消"), attrs: { type: "button", title: t("取消这一发任务") },
          on: { click: () => stop(node.id) },
        }));
      }
      return [el("div", { class: "ns-canvas-gen-ctl" }, [
        el("div", { class: "ns-canvas-gen-params" }, tail),
      ])];
    }
    const kept = chipsEntry(node, kind);
    if (!kept) {
      // manifest / 家族表没到手（引擎没起来、刚进页）：卡上不铺空壳控件，缺什么由这一行说清
      return [el("div", { class: "ns-canvas-gen-ctl" }, [
        el("span", { class: "ns-canvas-gen-note", text: gateNote(node) || t("生成参数读取中…") }),
      ])];
    }
    const st = entry(node.id);
    const busy = st.status === "queued" || st.status === "running";
    const runBtn = el("button", {
      class: "ns-canvas-gen-btn ns-canvas-gen-go",
      attrs: { type: "button", title: labels.tip, "aria-label": labels.tip, ...(busy ? { disabled: "" } : {}) },
    });
    setIconLabel(runBtn, kind === "video" ? "film" : "sparkles", runLabelFor(node));
    runBtn.addEventListener("click", () => run(node));
    const tail: HTMLElement[] = [runBtn];
    if (busy) {
      tail.push(el("button", {
        class: "ns-canvas-gen-btn ns-canvas-gen-stop",
        text: t("取消"), attrs: { type: "button", title: t("取消这一发任务") },
        on: { click: () => stop(node.id) },
      }));
    }
    // 续接源 chip（「续接此段」落出来的生成节点才有）：说清接着哪一段 + 清除钮
    const contId = metaStr(node, "cont");
    return [el("div", { class: "ns-canvas-gen-ctl" }, [
      el("div", { class: "ns-canvas-gen-skill" }, [kept.chips.chips.model]),
      el("div", { class: "ns-canvas-gen-params" }, [
        // 加速预设只出片链铺（出图家族没有这些加速角色，胶囊铺了也永远只剩默认档）
        ...(kind === "video" ? [kept.chips.chips.preset] : []),
        kept.chips.chips.size,
        ...(kept.chips.chips.duration ? [kept.chips.chips.duration] : []),
        kept.chips.chips.param,
        myPresetsChip({
          kind: kind === "video" ? "video" : "image",
          families: familiesFor(kind).map((f) => f.value),
          chips: kept.chips,
          promptField: null,
          // 点行钉回：家族与整份参数已进控件（myPresetsChip 内），落盘 = writeParams 随画布走
          onApplied: () => { writeParams(node); ctx.renderNodes(); },
          // 菜单里的「＋ 新建预设…」：把这台的现值交棒进引导页当起手（与出图 / 出片页同一条）
          onNewPreset: () => {
            stashGuideSeed(kept.chips.values());
            location.hash = `#/preset-guide?kind=${kind === "video" ? "video" : "image"}`;
          },
        }),
        ...(contId ? [contChipEl(node)] : []),
        ...tail,
      ]),
    ])];
  }

  /** 生成节点卡面的「续接自」chip：人话标签（续接源提示词前缀，拿不到就「上一段」）
   *  + 清除钮（清了回到常规作业）。记录 id 是内部账，不上屏。 */
  function contChipEl(node: CanvasNode): HTMLElement {
    const chip = el("span", { class: "ns-cont-chip ns-canvas-gen-cont" });
    const label = metaStr(node, "contLabel").trim() || metaStr(node, "prompt").trim() || t("上一段");
    chip.appendChild(el("span", {
      class: "ns-cont-chip-label",
      text: tf("续接自：{0}", label.length > 12 ? label.slice(0, 12) + "…" : label),
    }));
    chip.title = t("接着这一段的记录生成下一段；清除后回到常规作业");
    chip.appendChild(el("button", {
      class: "ns-cont-chip-x",
      attrs: { type: "button", title: t("清除续接"), "aria-label": t("清除续接") },
      on: {
        click: () => {
          const live = ctx.state.nodes.find((n) => n.id === node.id);
          if (!live) return;
          live.metadata.cont = "";
          ctx.markDirty();
          ctx.renderNodes();
        },
      },
    }, [icon("cross", 10)]));
    return chip;
  }

  /** 这一发存着的参数整份写回节点（随画布落盘、复制节点跟着走）：家族与尺寸另外镜像在 metadata
   *  的散字段上 —— 卡面那一行主模型摘要、旧版页面与运行侧都读那两位。 */
  function writeParams(node: CanvasNode): void {
    const live = ctx.state.nodes.find((n) => n.id === node.id);
    const kept = chipCache.get(node.id);
    if (!live || !kept) return;
    const v = kept.chips.values();
    live.metadata.params = { ...v };
    live.metadata.family = String(v.family ?? "");
    live.metadata.width = Number(v.width);
    live.metadata.height = Number(v.height);
    if (runKind(live) === "video") {
      live.metadata.fps = Number(v.fps ?? 24);
      live.metadata.duration = Number(v.duration ?? 5);
    }
    ctx.markDirty();
  }

  /** 一台节点一套胶囊：签名（档 + 家族 + 家族表长度 + 这一发跑没跑）没变就接同一块 */
  function chipsEntry(node: CanvasNode, kind: string): ChipEntry | null {
    if (!manifest) return null;
    const fams = familiesFor(kind).map((f) => f.value);
    if (!fams.length) return null;
    const saved = nodeParams(node);
    const st = entry(node.id);
    const busy = st.status === "queued" || st.status === "running";
    const key = `${kind}|${saved.family}|${fams.length}|${busy ? 1 : 0}`;
    const kept = chipCache.get(node.id);
    if (kept && kept.key === key) {
      kept.chips.sync();
      return kept;
    }
    if (kept) kept.chips.dispose();
    const made: ChipEntry = {
      key,
      chips: genParamChips({
        kind: kind === "video" ? "video" : "image",
        families: fams,
        manifest,
        seed: saved,
        // provider 档只给出片链（外部路由只有出片那一口，出图不铺这格，与出视频页同口径）；
        // 提示位按节点建（面板挂节点身上），探测到手由 paintProviderNotes 回填。
        ...(kind === "video" ? {
          provider: {
            options: [
              { value: "neolab", label: t("neolab · 默认引擎") },
              { value: "tela", label: "tela" },
              { value: "comfyui", label: "ComfyUI" },
            ],
            value: "neolab",
            note: (() => {
              const note = el("p", { class: "ns-panel-hint", text: providerNoteText() });
              providerNotes.push(note);
              return note;
            })(),
            onChange: (sel) => {
              const hit = providersState.find((p) => p.id === sel);
              if (hit && !hit.available) {
                ctx.setStatus(tf("「{0}」当前不可用：{1}", sel, t("看设置「外部提供方」一栏的探测明细")));
              }
            },
          },
        } : {}),
        // 改一格参数 = 写回节点 + 整层重画（签名没变，接回的是同一块控件与同一副面板）
        onChanged: () => { writeParams(node); ctx.renderNodes(); },
        // 节点存着加速预设而清单那时没到手（候选判不出）：到手补钉一发（钉上就随 writeParams 落盘）
        onLoaded: () => { queueMicrotask(() => { if (saved?.preset) made.chips.applyPreset(saved.preset, true); }); },
      }),
    };
    // 家族出厂档在构造末尾按家族重铺过 shift / 采样核 / 调度器 / DiT 档 / fps：
    // 节点存过的这几格要在它之后钉回去，否则「参数随画布落盘」只落得住一半
    applyStoredValues({ chips: made.chips, seed: saved });
    chipCache.set(node.id, made);
    return made;
  }

  /** 节点没了（删节点、切画布）：控件与挂在 body 上的面板一起收掉 —— 那一层里没有节点认得它了 */
  function pruneNodes(): void {
    for (const [id, kept] of Array.from(chipCache.entries())) {
      if (ctx.state.nodes.some((n) => n.id === id)) continue;
      kept.chips.dispose();
      chipCache.delete(id);
    }
    for (const key of Array.from(rowRuns.keys())) {
      const nodeId = key.slice(0, key.indexOf(":"));
      if (ctx.state.nodes.some((n) => n.id === nodeId)) continue;
      rowRuns.delete(key);
    }
  }

  /** manifest 到手就把每台生成节点的胶囊建起来：参数弹窗一开就有内容，不等运行那一发 */
  async function warm(): Promise<void> {
    await ensureManifest();
    let made = false;
    for (const node of ctx.state.nodes) {
      const kind = runKind(node);
      // 故事板腿没有胶囊（运行钮在 controls 里单独铺）：不进这一炉
      if (kind && kind !== "storyboard" && chipsEntry(node, kind)) made = true;
    }
    // 首层卡面是在 manifest 到手之前画的（那一行「生成参数读取中…」）：控件建起来就把节点层重画一次
    if (made) ctx.renderNodes();
  }

  /** 节点上那行主模型摘要（参考端 modelText 的口径：「家族 X · 1024×1024」）：胶囊建起来了就读现值 */
  function model(node: CanvasNode): string {
    const kind = runKind(node);
    if (!kind) return "";
    const kept = chipCache.get(node.id);
    const fam = kept ? kept.chips.family() : metaStr(node, "family");
    const caps = ctx.caps;
    const table = kind === "video" ? caps?.video_families : caps?.image_families;
    const display = fam ? (familyShortName(table?.[fam]?.display) || fam) : t("未选家族");
    // 尺寸没存过就落出厂那一档（与共用胶囊同一份 GEN_KIND_DEFAULTS）：出片短边 768，卡面别写 1024
    const def = kind === "video" ? GEN_KIND_DEFAULTS.video : GEN_KIND_DEFAULTS.image;
    const w = metaNum(node, "width", def.width), h = metaNum(node, "height", def.height);
    return tf("家族 {0} · {1}×{2}", display, w, h);
  }

  /** 直接上游分三桶（源 genInputs 的口径）：正文进提示词，图 / 视频 / 音频进参考。
   *  停用节点跳过；编辑链的第一张图就是要被改的那一张。
   *  参考一律换成磁盘路径再交引擎 —— 节点里存的是媒体坐标（`input/x.png`），
   *  而 `docs/engine_gaps.md` 第 17 行写明 `refs` / `ref_images` 只吃磁盘路径 */
  function inputs(node: CanvasNode) {
    const ups = upstreamNodes(ctx.state, node.id, { includeDisabled: true });
    const skipped = ups.filter(isDisabled).length;
    const live = ups.filter((n) => !isDisabled(n));
    const prompts: string[] = [];
    const images: string[] = [];
    const videos: string[] = [];
    const audios: string[] = [];
    for (const up of live) {
      const path = nodePath(up);
      if (up.type === "text" || faceFor(up.type).bodyText) {
        const text = nodeContent(up);
        if (text.trim()) prompts.push(text.trim());
        continue;
      }
      if (up.type === "image") {
        const hero = metaStr(up, "hero") || nodePath(up);
        const disk = hero ? ctx.resolveDisk(hero) : "";
        if (disk) images.push(disk);
        continue;
      }
      const disk = path ? ctx.resolveDisk(path) : "";
      if (up.type === "video_in" && disk) { videos.push(disk); continue; }
      if (up.type === "audio_in" && disk) audios.push(disk);
    }
    const own = metaStr(node, "prompt").trim();
    const prompt = own || prompts.join("\n");
    return { prompt, images, videos, audios, skipped };
  }

  /** 结果写回下游（源 applyGenResult）：先按连线顺序填连着的空落点，填不下才在下游方向新建。
   *  图片节点把整批写进 metadata.images（主图位清掉，第一张自然当主图）；视频节点一段片一个落点 */
  function applyResult(node: CanvasNode, kind: string, names: string[]): void {
    const outType = RUN_LABELS[kind].out;
    const paths = names.map((name) => assetCoord(name));
    ctx.pushHistory();
    const targets = downstreamNodes(ctx.state, node.id).filter((n) => n.type === outType && !nodePath(n));
    let at = 0;
    for (const path of paths) {
      const target = targets[at];
      if (target) {
        if (outType === "image") {
          target.metadata.images = [path];
          target.metadata.hero = "";
        } else {
          target.metadata.path = path;
        }
        at += 1;
        continue;
      }
      const box = { width: 340, height: outType === "image" ? 360 : 240 };
      const spot = placeGrid(ctx.state.nodes, box, {
        x: node.position.x + node.width + 40, y: node.position.y,
      });
      const created = createCanvasNode(outType, spot, outType === "image" ? { images: [path] } : { path });
      ctx.state.nodes.push(created);
      ctx.state.connections.push({
        id: `conn-${node.id}-${created.id}`, fromNodeId: node.id, toNodeId: created.id,
      });
      at += 1;
    }
    ctx.commit();
  }

  function track(node: CanvasNode, kind: string, jobId: string): void {
    const st = entry(node.id);
    const labels = RUN_LABELS[kind];
    st.status = "queued"; st.jobId = jobId; st.done = 0; st.total = 0; st.error = undefined;
    queueTrack(jobId, "canvas");   // 顶栏「队列」的落点：面板里点「到该页」回到画布这一页
    ctx.renderNodes();
    st.stop = openJobEvents(jobId, (_kind, snap) => {
      const status = String(snap.status ?? "");
      st.done = Number(snap.step ?? 0);
      st.total = Number(snap.steps ?? 0);
      if (status === "running" || status === "queued") st.status = status;
      if (!TERMINAL.includes(status)) {
        // 进度每来一格只改卡面那一行状态文字：整层重画会把节点里的胶囊焦点与滚动位置全扫掉
        ctx.updateGenStatus(node.id);
        return;
      }
      st.stop?.();
      st.stop = null;
      st.jobId = null;
      if (status === "succeeded") {
        const names = (snap.artifacts as string[] | undefined) ?? [];
        st.status = "succeeded";
        st.done = names.length;
        st.total = 0;
        applyResult(node, kind, names);
        ctx.setStatus(genStatusText(labels, "succeeded", { done: names.length, total: 0 }));
        return;
      }
      st.status = status === "failed" ? "failed" : "cancelled";
      st.error = status === "failed"
        ? `${String(snap.code ?? "unknown")} · ${String(snap.error ?? labels.fail)}`
        : labels.cancelled;
      ctx.renderNodes();
      ctx.setStatus(st.error);
      if (status === "failed") toast(labels.failToast);
    }, (msg) => {
      st.stop = null;
      st.jobId = null;
      st.status = "failed";
      st.error = msg;
      ctx.renderNodes();
      ctx.setStatus(msg);
    }, {
      // 断线退避重连（engine.openJobEvents 兜底）：全局状态行显式标「重连中」，卡面进度停在最后一格
      onReconnecting: (n) => ctx.setStatus(tf("进度流断开 · 重连中（第 {0} 次）", n)),
    });
  }

  /** 外部 provider 作业轨：无 SSE（/engine/jobs/{id}/events 是引擎口），与出视频页同口径
   *  轮询 /studio/providers/jobs/{id}；终态收口卡面（结果写回下游 / 错误原样上屏）。 */
  function trackExternal(node: CanvasNode, kind: string, jobId: string): void {
    const st = entry(node.id);
    const labels = RUN_LABELS[kind];
    st.status = "queued"; st.jobId = jobId; st.done = 0; st.total = 0; st.error = undefined;
    st.provider = true;
    queueTrack(jobId, "canvas");   // 顶栏「队列」的落点：面板里点「到该页」回到画布这一页
    ctx.renderNodes();
    const settle = (status: string, names: string[], error: string): void => {
      st.stop?.();
      st.stop = null;
      st.jobId = null;
      st.provider = false;
      if (status === "succeeded") {
        st.status = "succeeded";
        st.done = names.length;
        st.total = 0;
        applyResult(node, kind, names);
        ctx.renderNodes();
        ctx.setStatus(genStatusText(labels, "succeeded", { done: names.length, total: 0 }));
        return;
      }
      st.status = "failed";
      st.error = error;
      ctx.renderNodes();
      ctx.setStatus(st.error);
      toast(labels.failToast);
    };
    const tick = async (): Promise<void> => {
      if (st.jobId !== jobId) return;   // 收口之后在飞的那一拍不落字
      let job: Awaited<ReturnType<typeof engine.providerJob>>;
      try {
        job = await engine.providerJob(jobId);
      } catch (exc) {
        settle("failed", [], `${codeOf(exc)} · ${textOf(exc)}`);
        return;
      }
      const status = String(job.status ?? "");
      st.done = Number(job.step ?? 0);
      st.total = Number(job.steps ?? 0);
      if (status === "completed") { settle("succeeded", job.artifacts ?? [], ""); return; }
      if (status === "failed") { settle("failed", [], job.error || labels.fail); return; }
      if (status === "running") st.status = "running";
      ctx.updateGenStatus(node.id);
    };
    void tick();
    const timer = setInterval(() => void tick(), 2000);
    st.stop = () => clearInterval(timer);
  }

  async function run(node: CanvasNode, ov?: Record<string, unknown>): Promise<void> {
    const kind = runKind(node);
    if (!kind) return;
    const note = gateNote(node);
    if (note) { ctx.toast(note); ctx.setStatus(note); return; }
    const st = entry(node.id);
    if (st.status === "queued" || st.status === "running") return;
    if (kind === "storyboard") { await runStoryboard(node); return; }
    const fams = familiesFor(kind);
    const family = metaStr(node, "family") || fams[0]?.value || "";
    const { prompt, images, videos, audios, skipped } = inputs(node);
    if (!prompt && !images.length && kind !== "video") {
      const tip = t("连一张图或一段提示词进来再按");
      ctx.toast(tip); ctx.setStatus(tip); return;
    }
    if (!prompt && kind === "video") {
      const tip = t("出片要一段提示词：连一个提示词节点进来");
      ctx.toast(tip); ctx.setStatus(tip); return;
    }
    await ensureManifest();
    // 参数那一整份由卡上的共用胶囊出（composer.genParamChips，与绘画页 / 出视频页同一件）：
    // 家族出厂档、内核自定义、LoRA、时长 → 帧数都在那一发里，节点不再各读散字段拼一份
    const kept = chipCache.get(node.id);
    const provider = kept ? kept.chips.model.provider() : "neolab";
    if (kept && provider && provider !== "neolab") {
      // 外部家：显式选、缺件显式拒（素材面 / 加速 adapter 是引擎契约面，外部首版不吃），
      // 永不静默降级回 neolab；无 SSE，作业轨走轮询口（trackExternal）。
      if (images.length || videos.length || audios.length) {
        const tip = t("外部提供方首版只吃纯文本出片：去掉素材或换 neolab");
        ctx.toast(tip); ctx.setStatus(tip); return;
      }
      if (kept.chips.model.models().adapter) {
        const tip = t("外部提供方首版不吃加速 adapter：去掉 adapter 或换 neolab");
        ctx.toast(tip); ctx.setStatus(tip); return;
      }
      const v = kept.chips.values();
      try {
        const job = await engine.submitProviderVideo({
          provider,
          prompt,
          width: Number(v.width) || 864,
          height: Number(v.height) || 480,
          frames: Number(kept.chips.frames()) || 73,
          steps: Number(v.steps) || 20,
          seed: Number(v.seed) || 0,
          cfg: 1.0,
        });
        trackExternal(node, kind, job.id);
      } catch (exc) {
        // provider 错误码原样上屏（provider_unavailable / provider_busy / provider_asset_missing …）
        const code = codeOf(exc), message = textOf(exc);
        st.status = "failed";
        st.error = `${code} · ${message}`;
        ctx.renderNodes();
        ctx.setStatus(st.error);
      }
      return;
    }
    const payload: Record<string, unknown> = {
      prompt,
      ...(kept ? kept.chips.payload() : { family, width: metaNum(node, "width", 1024), height: metaNum(node, "height", 1024) }),
    };
    if (kind === "video") {
      payload.ref_images = images;
      payload.ref_videos = videos;
      payload.ref_audios = audios;
      // 续接源（「续接此段」落出来的生成节点才有）：潜变量钉扎不是参考输入 ——
      // 引擎解析记录并校验几何/身份/链时钟；没值 = 常规作业。
      const cont = metaStr(node, "cont");
      if (cont) payload.continue_from = cont;
    } else {
      // 编辑链：连过来的第一张是要被改的那一张，后面的依次进参考（与绘画页编辑面板同一口径）
      payload.refs = images;
    }
    // 链编排覆写（chain_id / out_prefix 等由调用方给，不改节点 meta）
    if (ov) Object.assign(payload, ov);
    if (skipped) ctx.setStatus(tf("已跳过 {0} 张停用节点", skipped));
    try {
      const job = kind === "video" ? await engine.submitVideo(payload) : await engine.submitImage(payload);
      track(node, kind, job.id);
    } catch (exc) {
      // 引擎错误码原样上屏，不翻译成「生成失败」
      const code = codeOf(exc), message = textOf(exc);
      st.status = "failed";
      st.error = `${code} · ${message}`;
      ctx.renderNodes();
      ctx.setStatus(st.error);
      toast(RUN_LABELS[kind].failToast);
    }
  }

  /** 故事板腿：上游正文 → LLM 镜头表（流式口收帧）→ 解析校验 → 写 metadata.shots。
   *  没有作业 id、没有作业流 —— engine.llmStream 收帧（[ERROR] 帧抛 EngineError），
   *  取消口是 AbortController（stop 的无作业 id 分支走它）。解析失败显式上屏，
   *  原文进 metadata.shotsRaw 取证，不静默回落散文。 */
  async function runStoryboard(node: CanvasNode): Promise<void> {
    const st = entry(node.id);
    const { prompt } = inputs(node);
    if (!prompt.trim()) {
      const tip = t("故事板要一段想法：连一个提示词节点（想法 / 剧本 / 梗概）进来再按");
      ctx.toast(tip); ctx.setStatus(tip); return;
    }
    st.status = "running"; st.error = undefined; st.done = 0; st.total = 0;
    ctx.renderNodes();
    const acc = createLlmAccumulator();
    const ctrl = new AbortController();
    st.stop = () => ctrl.abort();
    try {
      await studio.llmStream(
        { task: "storyboard_shots", prompt },
        (frame) => {
          applyLlmFrame(acc, frame);
          ctx.updateGenStatus(node.id);
        },
        ctrl.signal,
      );
      const shots = parseStoryboardShots(acc.content);
      const live = ctx.state.nodes.find((n) => n.id === node.id);
      if (live) {
        ctx.pushHistory();
        live.metadata.shots = shots;
        live.metadata.shotsRaw = acc.content.slice(0, 20000);
      }
      st.stop = null;
      st.status = "succeeded"; st.done = shots.length; st.total = 0;
      ctx.commit();
      ctx.setStatus(tf("已拆好故事板 · {0} 镜", shots.length));
    } catch (exc) {
      st.stop = null;
      const cancelled = ctrl.signal.aborted;
      st.status = cancelled ? "cancelled" : "failed";
      st.error = cancelled
        ? t("已取消")
        : (exc instanceof EngineError ? `${exc.code} · ${exc.message}` : textOf(exc));
      ctx.renderNodes();
      ctx.setStatus(st.error);
      if (!cancelled) toast(RUN_LABELS.storyboard.failToast);
    }
  }

  /* ---------------- 故事板行级运行（P1）：[图]/[片] 逐行 + 批量明账 ----------------
   *  行级状态表按 `nodeId:index` 记，结果写回 metadata.shots[i]（frame / video）
   *  而非下游节点 —— 行就是落点。续接记录跟着行的视频成功走（引擎账
   *  metrics.continuation_record.id），下一行 [片] 领它。 */

  /** 行级收流：与 track() 同形，差在结果写回 shots[i]、续接记录跟行 */
  function trackRow(node: CanvasNode, index: number, which: "image" | "video", jobId: string): void {
    const st = rowEntry(node.id, index);
    st.status = "queued"; st.jobId = jobId; st.done = 0; st.total = 0; st.error = undefined;
    queueTrack(jobId, "canvas");
    ctx.renderNodes();
    let resolveSettle!: () => void;
    st.settled = new Promise<void>((resolve) => { resolveSettle = resolve; });
    const finish = (status: string, names: string[], error: string, contRecord: string): void => {
      st.stop?.();
      st.stop = null;
      st.jobId = null;
      st.status = status === "succeeded" ? "succeeded" : status === "failed" ? "failed" : "cancelled";
      st.error = error || undefined;
      if (status === "succeeded") {
        st.done = names.length;
        st.total = 0;
        writeRow(node, index, which, names[0] ?? "", contRecord);
      }
      resolveSettle();
      st.settle = null;
      ctx.renderNodes();
      if (status === "failed") ctx.setStatus(error);
    };
    st.stop = openJobEvents(jobId, (_kind, snap) => {
      const status = String(snap.status ?? "");
      st.done = Number(snap.step ?? 0);
      st.total = Number(snap.steps ?? 0);
      if (status === "running" || status === "queued") st.status = status;
      if (!TERMINAL.includes(status)) {
        ctx.updateGenStatus(node.id);
        return;
      }
      const metrics = snap.metrics as Record<string, unknown> | undefined;
      const contRecord = String(
        ((metrics?.continuation_record as Record<string, unknown> | undefined)?.id) ?? "",
      );
      finish(
        status,
        (snap.artifacts as string[] | undefined) ?? [],
        status === "failed" ? `${String(snap.code ?? "unknown")} · ${String(snap.error ?? "")}` : "",
        contRecord,
      );
    }, (msg) => {
      finish("failed", [], msg, "");
    });
  }

  /** 作业产物 → 媒体坐标：引擎 artifacts 是绝对路径（`D:\...\output\x.png`），先按根表归一；
   *  根表认不出就取文件名落产出根（出图 / 出片的产物根就是 output）。此前直接拼 `output/${name}`：
   *  name 是绝对路径时拼成 `output/D:\...` 的坏坐标 —— 卡面破图、换机器全烂在这一条。 */
  function assetCoord(name: string): string {
    const id = ctx.resolveAsset(name);
    if (id) return id;
    const base = String(name).replace(/^.*[\\/]/, "");
    return base ? `output/${base}` : "";
  }

  /** 行结果写回 metadata.shots[i] + 续接记录（每行写压一份栈，与 applyResult 同口径） */
  function writeRow(node: CanvasNode, index: number, which: "image" | "video", name: string, contRecord: string): void {
    const live = ctx.state.nodes.find((n) => n.id === node.id);
    const shots = live?.metadata.shots;
    if (!live || !Array.isArray(shots) || !shots[index]) return;
    ctx.pushHistory();
    if (name) {
      const coord = assetCoord(name);
      if (which === "image") shots[index].frame = coord;
      else shots[index].video = coord;
    }
    if (contRecord) shots[index].contRecord = contRecord;
    ctx.markDirty();
    // 尾帧链锚点（P3）：出片成功顺手抽尾帧停行上 —— 下一行 cont 行在续接记录
    // 缺失 / 被逐出时领它当 first_frame。抽帧是 fire-and-forget：失败不砸行
    // （下一行 cont 的显式拒兜底，不静默）。
    if (which === "video" && name) void extractTailFrame(node, index, assetCoord(name));
  }

  /** 尾帧抽帧（host ffmpeg 单帧，缓存键含源 mtime/size）：坐标停行上，换机器按根表归一。 */
  async function extractTailFrame(node: CanvasNode, index: number, coord: string): Promise<void> {
    try {
      const res = await studio.mediaTailFrame(coord);
      const live = ctx.state.nodes.find((n) => n.id === node.id);
      const shots = live?.metadata.shots;
      if (!live || !Array.isArray(shots) || !shots[index]) return;
      ctx.pushHistory();
      shots[index].tailFrame = res.id;
      ctx.markDirty();
      ctx.renderNodes();
    } catch {
      /* 抽帧失败不砸行：下一行 cont 的显式拒兜底 */
    }
  }

  /** 单行 [图]/[片]：提示词 = shotPrompt（景别 · 运镜。plot），家族 = 节点镜像或家族表头一个；
   *  片腿：first_frame = 行的 frame（磁盘路径）、frames = 17n+5，续接标记带上一行的记录
   *  （上一行没出片 = 没记录，显式拒不静默回落）。 */
  async function runShot(node: CanvasNode, index: number, which: "image" | "video"): Promise<void> {
    const shots = nodeShots(node);
    const shot = shots[index];
    if (!shot) return;
    const st = rowEntry(node.id, index);
    if (st.status === "queued" || st.status === "running") return;
    const isVideo = which === "video";
    await ensureManifest();
    const fams = familiesFor(isVideo ? "video" : "image");
    if (!fams.length) {
      const note = tf("这一链没有可用家族：{0}", isVideo ? t("出片") : t("出图"));
      ctx.toast(note); ctx.setStatus(note); return;
    }
    if (ctx.locked) {
      const note = RUN_LABELS[isVideo ? "video" : "image"].gateNote;
      ctx.toast(note); ctx.setStatus(note); return;
    }
    const prompt = shotPrompt(shot).trim();
    if (!prompt) {
      st.status = "failed"; st.error = t("这一行没有画面描述");
      ctx.renderNodes(); return;
    }
    const def = isVideo ? GEN_KIND_DEFAULTS.video : GEN_KIND_DEFAULTS.image;
    const payload: Record<string, unknown> = {
      prompt,
      family: metaStr(node, "family") || fams[0].value,
      width: metaNum(node, "width", def.width),
      height: metaNum(node, "height", def.height),
      steps: def.steps,
    };
    if (isVideo) {
      if (!shot.frame) {
        st.status = "failed"; st.error = t("缺首帧：先按「图」出分镜图");
        ctx.renderNodes(); return;
      }
      if (shot.cont) {
        // 真链优先（E1）：上一行的续接记录 → continue_from（前缀钉扎）。
        // 记录缺失 / 被逐出（LRU 64）→ 尾帧链锚点兜底：上一行的尾帧当 first_frame
        // （P3，host ffmpeg 抽帧；锚点腿要 keyframe_anchors）。两样都没有 = 显式拒。
        const rec = shots[index - 1]?.contRecord ?? "";
        const tail = shots[index - 1]?.tailFrame ?? "";
        if (rec) {
          payload.continue_from = rec;
        } else if (tail) {
          payload.first_frame = ctx.resolveDisk(tail);
        } else {
          st.status = "failed"; st.error = t("续接源还没有记录：先出上一行的片");
          ctx.renderNodes(); return;
        }
      } else {
        payload.first_frame = ctx.resolveDisk(shot.frame);
      }
      payload.frames = shotFrames(shot.duration_sec);
    } else {
      // 行参考图（用户指定，行契约 refs.images）：图腿多参考口径 —— 角色 / 风格一致性
      // 进分镜图。坐标换磁盘路径（引擎只吃磁盘路径，engine_gaps.md:17）；认不出的收掉
      // （根表归不了坐标 = 素材已不在盘上）。片腿不重发参考：first_frame 锚点与全参考
      // 是两条管线（引擎显式拒同时请求），参考已经进分镜图。
      const refs = (shot.refs?.images ?? []).map((r) => ctx.resolveDisk(r)).filter(Boolean);
      if (refs.length) payload.refs = refs;
    }
    try {
      const job = isVideo ? await engine.submitVideo(payload) : await engine.submitImage(payload);
      trackRow(node, index, which, job.id);
    } catch (exc) {
      st.status = "failed";
      st.error = `${codeOf(exc)} · ${textOf(exc)}`;
      ctx.renderNodes();
      ctx.setStatus(st.error);
    }
  }

  /** 批量：[全部图]/[全部片] 跑所有行；[只补失败] 跳过有结果的行
   *  （无 frame → 图；有 frame 无 video → 片；有 video → 跳）。串行按行过引擎队列；
   *  节点级取消口（stop）连坐行级，循环见 cancelled 收工。 */
  async function runBatch(node: CanvasNode, which: "image" | "video" | "fill"): Promise<void> {
    const shots = nodeShots(node);
    if (!shots.length) return;
    const st = entry(node.id);
    if (st.status === "queued" || st.status === "running") return;
    const targets: Array<{ index: number; run: "image" | "video" }> = [];
    shots.forEach((shot, index) => {
      if (which === "image") targets.push({ index, run: "image" });
      else if (which === "video") targets.push({ index, run: "video" });
      else if (!shot.frame) targets.push({ index, run: "image" });
      else if (!shot.video) targets.push({ index, run: "video" });
    });
    if (!targets.length) { ctx.setStatus(t("没有要跑的行")); return; }
    st.status = "running"; st.error = undefined; st.done = 0; st.total = targets.length;
    ctx.renderNodes();
    let ok = 0;
    for (const target of targets) {
      if (entry(node.id).status === "cancelled") break;
      await runShot(node, target.index, target.run);
      const rowSt = rowRuns.get(rowKey(node.id, target.index));
      if (rowSt?.settled) await rowSt.settled;
      if (rowSt?.status === "succeeded") ok += 1;
    }
    const nodeSt = entry(node.id);
    if (nodeSt.status !== "cancelled") {
      nodeSt.status = "succeeded";
      nodeSt.done = ok;
      nodeSt.total = targets.length;
    }
    ctx.commit();
    ctx.setStatus(tf("批量收工 · {0}/{1} 行成功", ok, targets.length));
  }

  function stop(nodeId: string): void {
    const st = runs.get(nodeId);
    // 行级腿：这个前缀下的行一起收（批量的停止与单行的停止同一条出口）
    let rows = 0;
    for (const [key, rowSt] of Array.from(rowRuns.entries())) {
      if (!key.startsWith(`${nodeId}:`)) continue;
      rows += 1;
      if (rowSt.jobId) {
        const jobId = rowSt.jobId;
        rowSt.jobId = null;
        engine.cancel(jobId).catch(() => { /* 作业已经收尾：取消晚到一步不算错 */ });
      }
      rowSt.stop?.();
      rowSt.stop = null;
      rowSt.status = "cancelled";
      rowSt.error = t("已取消");
      rowSt.settle?.();
      rowSt.settle = null;
    }
    if (rows > 0) ctx.renderNodes();
    if (!st) return;
    if (!st.jobId) {
      // 故事板腿（LLM 流）或批量壳：没有作业 id，取消口是 AbortController / 批量循环见 cancelled 收工
      st.stop?.();
      st.stop = null;
      st.status = "cancelled";
      st.error = t("已取消");
      ctx.renderNodes();
      return;
    }
    const jobId = st.jobId;
    const external = st.provider === true;
    st.provider = false;
    const cancel = external ? engine.providerCancel(jobId) : engine.cancel(jobId);
    cancel.catch(() => { /* 作业已经收尾：取消晚到一步不算错 */ });
    st.stop?.();
    st.stop = null;
    st.status = "cancelled";
    st.error = t("已取消");
    ctx.renderNodes();
  }

  /** 切画布与卸页：停掉在跑的结果流，结果不写旧画布 */
  function stopAll(): void {
    for (const st of runs.values()) st.stop?.();
    runs.clear();
    for (const st of rowRuns.values()) {
      st.stop?.();
      st.settle?.();
    }
    rowRuns.clear();
  }

  return {
    genState: (node) => {
      const st = runs.get(node.id);
      return st ? { status: st.status, done: st.done, total: st.total, error: st.error } : null;
    },
    runNode: (node, ov) => run(node, ov),
    jobIdOf: (node) => String(runs.get(node.id)?.jobId ?? ""),
    valuesOf: (node) => {
      const kept = chipCache.get(node.id);
      return kept ? { ...kept.chips.values() } : null;
    },
    promptOf: (node) => inputs(node).prompt,
    genControls: controls,
    genModel: model,
    run: (node) => { void run(node); },
    stop,
    stopAll,
    gateNote,
    runShot: (node, index, which) => { void runShot(node, index, which); },
    runBatch: (node, which) => { void runBatch(node, which); },
    genRowState: (node, index) => {
      const st = rowRuns.get(rowKey(node.id, index));
      return st ? { status: st.status, done: st.done, total: st.total, error: st.error } : null;
    },
    onShotRun: (node, index, which) => { void runShot(node, index, which); },
    onShotBatch: (node, which) => { void runBatch(node, which); },
    onShotAction: () => undefined,
    warm,
    pruneNodes,
    // 节点卡面上与运行无关的三枚由页面自己接（取素材 / 设主图 / 提示词库 / 删除 / 复制 / 停用）
    onText: () => undefined,
    onShotText: () => undefined,
    onPick: () => undefined,
    onPickPrompt: () => undefined,
    onHero: () => undefined,
    onDelete: () => undefined,
    onCopy: () => undefined,
    onToggleDisabled: () => undefined,
    onViewRequest: () => undefined,
    onReuseRequest: () => undefined,
    onContinue: () => undefined,
    onMediaSize: () => undefined,
    // 坐标归一由页面拿着根表做，这一层只转交（GenCtl 认 NodeHooks 的完整形状）
    resolveAsset: (raw: string) => ctx.resolveAsset(raw),
  };
}
