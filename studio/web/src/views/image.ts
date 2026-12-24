/** 生图页：整页舞台 + 钉在页底的聊天框输入卡（版式照原桌面端绘画页）。
 *  字段严格对齐引擎契约（GET /engine/manifest 给的档），能力位不足由引擎显式报错、码原样上屏。 */
import {
  artifactMediaId, artifactName, artifactUrl, EngineError, engine, openJobEvents, studio,
  type Manifest, type StudioTaskRow,
} from "../engine";
import {
  RESULT_BATCH_LIMIT, dropFromBatches, flattenBatches, mediaNamesOf, pushBatch,
  restoreBatches, runOutcome, stageStatus, type ResultBatch,
} from "../lib/job-stream";
import {
  applyGenPreset, applyStoredValues, chipGroup, errText, genPage, genParamChips, resultCard,
  type GenParamChips,
} from "../composer";
import { clear, el, toast } from "../ui";
import { openPresetPicker, randomPromptText } from "../lib/preset-picker";
import { getPreloadGate, warmPreload } from "../lib/preload-gate";
import { shortcuts } from "../lib/shortcuts";
import { myPresetsChip, stashGuideSeed } from "../lib/preset-guide";
import { genPresetFits, readGenPresets } from "../lib/preset-store";
import { promptDisplayName, takePromptHandoff } from "../lib/prompts-view";
import { setCanvasHandoff } from "../lib/canvas-handoff";
import { Lightbox } from "../lib/lightbox";
import { presetSeedFits, readPreset } from "../lib/home-preset";
import { flushGenMemory, readGenMemory, rememberGenMemory } from "../lib/gen-memory";
import { takeGenReuseHandoff } from "../lib/gen-reuse-handoff";
import { seedSummary } from "../lib/gen-params";
import type { HandoffItem } from "../lib/canvas-handoff";
import type { PageContext } from "../lib/registry";
import { queueTrack } from "../lib/queue-panel";
import { deleteOutputFile, reuseParams, sharePackage, showRequestJson } from "../lib/result-actions";
import { pickForCompare } from "../lib/compare-view";
import { t, tf } from "../lib/i18n";

function codeOf(exc: unknown): string {
  return exc instanceof EngineError ? exc.code : "unknown";
}

export async function renderImage(host: HTMLElement, ctx?: PageContext): Promise<void> {
  clear(host);
  host.classList.add("ns-gen-page");
  const page = genPage({
    title: t("出图"),
    sub: t("写一句话，然后生成"),
    placeholder: t("描述这张图要画成什么样…（Ctrl+Enter 直接生成）"),
    runLabel: t("生成"),
  });
  host.appendChild(page.root);

  // 提示词库那一发：点「拿去生图」带过来的正文先落进框里（引擎没起来也照填，词库不依赖引擎）。
  const handed = takePromptHandoff("image");
  if (handed) {
    page.prompt.value = handed.text;
    page.prompt.focus();
    toast(tf("已填入提示词库的「{0}」", promptDisplayName(handed.name) || t("未命名")));
  }

  let manifest: Manifest;
  try {
    manifest = await engine.manifest();
  } catch (exc) {
    page.run.disabled = true;
    page.showErr(codeOf(exc), exc instanceof Error ? exc.message : String(exc));
    return;
  }

  /* 生图页 = 纯文生图：家族闸门只吃能力位 t2i（图生图那条腿在编辑页，这一页不摆参考图）。
     清单由 manifest 给，页面不写家族名；一家都不吃 t2i 就显式停（不猜）。 */
  const fams = Object.keys(manifest.families).filter(
    (id) => manifest.media[id] === "image" && manifest.capabilities[id]?.t2i === true,
  );
  if (!fams.length) {
    page.run.disabled = true;
    page.showErr("capability_unsupported", t("manifest 里没有出图家族"));
    return;
  }

  /* 三枚参数胶囊（模型家族 / 尺寸 / 参数）与参数面板是画布生成节点同一件（composer.genParamChips）：
     家族出厂步数、CFG 区间、采样核 / 调度器档、shift、DiT 档、注意力档与负向提示的显隐
     全在那一件里按家族铺 —— 页面只交家族表与 manifest，不各铺一份控件。 */
  /* 首页那张参数预设卡点进来的这一发（`#/image?preset=<卡 id>`）：预设本体在版式里（首页卡的配置，
     不是一枚应用），这里现读一份。家族 / 角色权重 / LoRA / 尺寸 / 步数 / 种子由共用胶囊按 seed 铺
     （画布生成节点同一件），DiT 档与预填提示词在下面补。
     家族不在这一页吃得下的那一叠里就不铺——拿 A 家的签名去喂 B 家是内核显式拒的，宁落出厂档。 */
  const preset = await readPreset(studio, String(ctx?.query?.preset ?? ""), "image");
  const presetSeed = preset && presetSeedFits(preset.seed, fams) ? preset.seed : undefined;
  /* 没有预设深链才接「这一页最近用过的那一发」（lib/gen-memory）：家族 / DiT 档 / 采样核 /
     尺寸 / 步数 / LoRA 一格要挑好几秒，重开页面落回出厂档 = 每次重挑。首页卡点进来的预设是
     显式意图，优先于这一份。家族不在这一页吃得下的那一叠里（引擎换了家族表）整发不铺。 */
  const memorySeed = presetSeed ? null : readGenMemory("image", fams);
  let chips: GenParamChips;
  const built = genParamChips({
    kind: "image",
    families: fams,
    manifest,
    seed: presetSeed ?? memorySeed ?? undefined,
    title: t("内核自定义：生成家族 + 各角色权重 + LoRA（只发你改过的那几格）"),
    // 面板里任何一格动了就进档（攒一档再落盘，见 lib/gen-memory 的 coalesce）；
    // 顺路静默预热（B5）：家族 / DiT 档 / 点名权重一动就把权重先装进常驻会话（门闸节流去重）
    onChanged: () => {
      if (built) {
        rememberGenMemory("image", built.values());
        void warmPreload(getPreloadGate(), built);
      }
    },
    // 记忆 / 预设带着加速预设而清单那时没到手（候选判不出）：到手补钉一发
    onLoaded: () => { queueMicrotask(() => { if (memorySeed?.preset) built.applyPreset(memorySeed.preset, true); }); },
  });
  chips = built;
  const model = chips.model;
  const { width, height, steps, cfg, seed } = chips.controls;

  // 静默预热（B5）：页面一开就把恢复出来的家族先装进常驻会话 —— 首发生成的装载空窗
  // 挪到用户挑参数的时候；后续参数变化由 onChanged 接（门闸节流 + 同参数不重发）
  void warmPreload(getPreloadGate(), built);

  // 加速预设胶囊不出图页不铺：出图家族没有 adapter / vdn_stage 这些加速角色（词表判不出可用档）
  page.chips.append(chips.chips.model, chips.chips.size, chips.chips.param);
  /* 「我的预设」：只管用（引导入口 / 点行钉回）；存与删都在预设引导页 */
  page.chips.append(myPresetsChip({
    kind: "image",
    families: fams,
    chips,
    promptField: page.prompt,
    onNewPreset: () => {
      stashGuideSeed(built?.values() ?? {});
      location.hash = "#/preset-guide?kind=image";
    },
  }));

  /* ?use= 深链（#/image?use=<预设 id>）：现读库把这一发钉回本页 */
  const useId = String(ctx?.query?.use ?? "");
  if (useId) {
    void readGenPresets(studio).then((rows) => {
      const row = rows.find((r) => r.id === useId && r.page === "image");
      if (!row) { toast(t("这条预设不在了")); return; }
      if (!genPresetFits(row, fams)) { toast(t("这张预设钉的家族在本机出不了图：参数照出厂档")); return; }
      const fam = String(row.seed.family ?? "");
      if (fam && fam !== chips.family()) chips.model.setFamily(fam);
      applyStoredValues({ chips, seed: row.seed });
      // 预设钉回的家族 / 权重就是一发意图：预热跟着钉（门闸同参数不重发）
      void warmPreload(getPreloadGate(), chips);
      if (String(row.prompt ?? "").trim()) page.prompt.value = row.prompt;
      toast(tf("已应用预设「{0}」", row.name));
    });
  }

  if (preset && !presetSeed) {
    toast(t("这张卡钉的家族在本机出不了图：参数照出厂档"));
  } else if (preset) {
    applyGenPreset({
      chips, seed: presetSeed, prompt: preset.prompt,
      promptField: page.prompt, label: preset.title, kindLabel: t("出图"),
    });
  } else if (memorySeed) {
    /* 家族出厂档在共用件里铺完面板（shift / 采样核 / 调度器 / DiT 档 / 注意力全按家族重铺），
       存过的那几格要在它之后钉回去才钉得住（composer.applyStoredValues）。 */
    applyStoredValues({ chips, seed: memorySeed });
    toast(tf("已接上次的出图参数 · {0}", seedSummary(memorySeed) || chips.family()));
  }
  // 素材库灯箱那发「复用参数」：显式意图压过记忆种子 —— 坐标进槽、跳页，这里自己拉出处填
  const reuseHandoff = takeGenReuseHandoff("image");
  if (reuseHandoff) {
    void reuseParams(reuseHandoff.id, { chips, promptField: page.prompt, fams, kind: "image" })
      .catch((exc) => toast(errText(exc)));
  }

  /* 提示词一体胶囊（源端绘画页右上角那一发）：原本「提示词 / 骰子抽一条 / 存为提示词」三颗胶囊并排，
   *  三个入口在 chip 行里抢位置 —— 收成一副壳：文字入口挑一条、骰子抽一条、存为一枚图标小钮。
   *  两条填词都落进这一页现成的提示词框；词库为空与服务离线是两件事，分开说。
   *  「存为提示词」是本地动作（不吃 LLM 闸门），弱化成保存小钮就够，不必占一颗胶囊。 */
  const promptGroup = chipGroup({
    label: t("提示词"),
    title: t("从图像提示词列表里挑一条填进提示词"),
    onLabel: () => void openPresetPicker({
      kind: "image",
      anchor: promptGroup,
      onPick: (text) => { page.prompt.value = text; page.prompt.focus(); },
    }),
    parts: [
      {
        icon: "dice",
        title: t("随机填入一条图像提示词"),
        run: async () => {
          const text = await randomPromptText("image");
          if (!text.trim()) { toast(t("提示词库为空，抽不到图像提示词")); return; }
          page.prompt.value = text;
          page.prompt.focus();
        },
      },
      {
        icon: "save",
        title: t("把提示词框里这一段存进自定义池（名字取前 24 字）"),
        run: async () => {
          const text = page.prompt.value.trim();
          if (!text) { toast(t("提示词是空的：没什么可存")); return; }
          const res = await studio.promptsSave("", text, "custom");
          toast(res.renamed
            ? tf("已存为「{0}」（同名追加了序号）", res.name)
            : tf("已存为「{0}」", res.name));
        },
      },
    ],
  });
  page.chips.append(promptGroup);

  let jobId: string | null = null;
  let stop: (() => void) | null = null;
  /** 结果区现在的档（新在前）+ 名字 → 卡节点：滚动档收卡、删掉这张收卡都认这一张表 */
  let batches: ResultBatch[] = [];
  const nodes = new Map<string, HTMLElement>();
  /** 本次会话跑过一发了就没再恢复历史：恢复铺的卡不能压在正在跑的这一发底下 */
  let liveStarted = false;

  /* 结果板 → 画布（源绘画页那枚「摆到画布」）：一次交接交的是**媒体坐标**（`output/<根内相对名>`），
   *  不是 artifactUrl 那条 http 直链 —— 直链写进节点，换台机器、挪数据目录就是满画布破图。
   *  交接槽存一次 + 切页，画布页起手取走（与提示词库那条同一套，见 lib/canvas-handoff.ts）。
   *  这一枚钉在结果条上（出了图才出现）：它是结果的动作，不塞在写提示词的输入框那一行里。
   *  交的是「结果区最上沿那一发」（最新一发），不是整叠——批量摆的是刚出的那一批旧语义不变。 */
  const sendToCanvas = (items: HandoffItem[]): void => {
    if (!setCanvasHandoff(items).length) { toast(t("没有可摆放的图")); return; }
    location.hash = "/canvas";
  };
  const placeBtn = el("button", {
    class: "ns-chip ns-chip-btn",
    attrs: { type: "button", title: t("把这一发生成的图一次铺进画布（主图排最前）"), disabled: "true" },
  }, [el("span", { class: "ns-chip-label", text: t("摆到画布") })]) as HTMLButtonElement;
  placeBtn.addEventListener("click", () => {
    const names = batches[0]?.names ?? [];
    sendToCanvas(names.map((name, i) => ({ path: artifactMediaId(name), kind: "image" as const, hero: i === 0 })));
  });
  page.resultsBar.append(placeBtn);

  const syncPlace = (): void => { placeBtn.disabled = !(batches[0]?.names.length); };

  /* 点开一张成图 = 通用灯箱（lib/lightbox，与队列那一发同一套：滚轮缩放 0.5–5x、拖拽平移、
     F 全屏、Esc 关窗、点空白收窗）。灯箱吃的是「结果区现在这一叠」（新在前）—— 从点开的这一张起，
     ←/→ 在最近几发里走，不用先收窗再点下一张。
     `bare`：灯箱那圈卡框整圈摘掉（1px 边框 + 卡底 + 卡影 + 内层媒体区那一片灰底），
     图直接落在遮罩上 —— 看片要看的是画面本身，不是那圈框（关闭 / 翻页 / 底栏细注照常浮着）。
     卡上的「打开」不动：那一发要的是浏览器里的文件直链。 */
  const openDetail = (name: string): void => {
    const names = flattenBatches(batches);
    const items = (names.length ? names : [name]).map(
      (n) => ({ kind: "image" as const, url: artifactUrl(n), title: n }),
    );
    Lightbox.open({
      items,
      index: Math.max(0, items.findIndex((it) => it.title === name)),
      bare: true,
    });
  };

  /** 一张成图卡：动作几枚（摆这张 / 复用参数 / 查看 request / 删掉）+ 滚动档的收口都挂在这一处 */
  const clipNode = (name: string, meta: string): HTMLElement => {
    const node = resultCard({
      kind: "image", name: artifactName(name), url: artifactUrl(name), meta,
      // 点开这一张 → 通用灯箱（与队列同一套）
      onOpenDetail: () => openDetail(name),
      // 摆这一张：单张交接排最前，落进画布就是这一发的主图
      onPlace: () => sendToCanvas([{ path: artifactMediaId(name), kind: "image", hero: true }]),
      // 复用参数：这一发内嵌的 request 钉回面板（素材位钉不回的，toast 里说破）
      onReuse: () => void reuseParams(artifactMediaId(name), { chips, promptField: page.prompt, fams, kind: "image" })
        .catch((exc) => toast(errText(exc))),
      // 查看 request：内嵌的完整请求摊开看（产物就是契约）
      onViewRequest: () => void showRequestJson(artifactMediaId(name)),
      // 加入对比：A/B 对比的第一选 —— 再点第二张开并排 viewer + 参数差异表（lib/compare-view）
      onCompare: () => void pickForCompare({
        mediaId: artifactMediaId(name), url: artifactUrl(name),
        title: artifactName(name), kind: "image",
      }),
      // 分享打包：产物 + 参考素材 + 清单一个 zip —— 对面解包后「复用参数」连素材一起回来
      onShare: () => void sharePackage(artifactMediaId(name)),
      // 删掉这张：产物根里真删（后端连画布引用一起摘），卡与档里那一发随文件一起收
      onDelete: () => void deleteOutputFile(name).then((ok) => {
        if (!ok) return;
        nodes.get(name)?.remove();
        nodes.delete(name);
        batches = dropFromBatches(batches, name);
        syncPlace();
      }),
    });
    nodes.set(name, node);
    return node;
  };

  /** 铺一发进结果区：先进档（过档交回被摘掉的最旧那一发），再补卡、收卡。
   *  产物名归一到素材坐标（幂等）：活快照绝对路径与任务行相对名同键去重，防双卡。 */
  const showBatch = (namesIn: string[], meta: string): void => {
    const names = namesIn.map(artifactMediaId);
    const res = pushBatch(batches, { meta, names });
    batches = res.batches;
    for (const name of res.dropped) {
      nodes.get(name)?.remove();
      nodes.delete(name);
    }
    for (const name of names) {
      if (nodes.has(name)) continue;
      page.addResult(clipNode(name, meta));
    }
    syncPlace();
  };

  /* 打开这一页先把上次的成片铺进结果区（`/studio/tasks?page=image` 的落点行，最近 RESULT_BATCH_LIMIT 发）：
     出图是分钟级的事，人回来该看见刚出的那几张，而不是一句「写一句话，然后生成」。
     读不到就安静空着——服务不在 / 历史为空都不编话。 */
  async function restoreResults(): Promise<void> {
    let rows: StudioTaskRow[] = [];
    try {
      rows = (await studio.tasks(24, "image")).rows ?? [];
    } catch {
      return;
    }
    if (liveStarted) return;
    const restored = restoreBatches(rows, "image", RESULT_BATCH_LIMIT)
      .map((b) => ({ ...b, names: b.names.map(artifactMediaId) }));
    if (!restored.length) return;
    batches = restored;
    // 卡永远插在最上沿：从最旧那一发铺起，最新那一发才停在结果条底下
    for (const batch of [...restored].reverse()) {
      for (const name of batch.names) {
        if (nodes.has(name)) continue;
        page.addResult(clipNode(name, batch.meta));
      }
    }
    syncPlace();
    if (!liveStarted) {
      page.setStatus(tf("结果区载入最近 {0} 发 · {1} 张", batches.length, flattenBatches(batches).length));
    }
  }

  /* 生图页的 chip 行只这一颗提示词一体胶囊：增强与反推不在这里 —— 生图是纯文生图，这一发在按生成
   *  之前根本没有成片可反推；写细提示词是出片 / 编辑 / 提示词库那几页的链。
   *  存提示词（chip 行里那枚保存小钮）走 studio.promptsSave，本地动作，不吃 LLM 闸门。 */

  const metaText = (): string => `${model.family()} · ${width.value}×${height.value}`
    + tf(" · {0} 步 · CFG {1} · 种子 {2}", steps.value, cfg.value,
      Number(seed.value) > 0 ? String(seed.value) : t("随机（不固定）"));

  /** 一发作业：状态行 + 进度条在输入卡里，成片进结果区最上沿；终态之后取消钮收起、生成钮放开。
   *  收口口径只吃 `lib/job-stream.runOutcome`：壳的 `progress` 与 `final` 都会报终态
   *  （`stream.py:78-86` 那一串），页面认的是**带产物的那一份**——`progress` 报成功却没带产物
   *  就继续等 `final`，关流由判据说了算，不再一看见「succeeded」就闭流吃空产物。 */
  function track(id: string, meta: string): void {
    jobId = id;
    liveStarted = true;
    // 顶栏「队列」：提交这一发就登记落点，面板展开后「到该页」能回到这里（参考端 queueTrack 同口径）
    queueTrack(id, "image");
    page.beginRun(t("排队中…"));
    stop = openJobEvents(id, (kind, snap) => {
      const status = String(snap.status ?? "");
      const step = Number(snap.step ?? 0);
      const total = Number(snap.steps ?? 0);
      if (status === "queued") page.setStatus(t("排队中…"));
      if (status === "running") {
        page.setStatus(stageStatus(snap.stage, step, total));
        page.setProgress(total ? step / total : null);
      }
      const outcome = runOutcome(kind, status, mediaNamesOf(snap.artifacts));
      if (outcome !== "close") return;
      if (stop) stop();
      stop = null;
      page.endRun();
      if (status === "succeeded" || kind === "timeout") {
        void finishRun(id, meta, status, snap);
        return;
      }
      page.setStatus(status === "failed" ? t("失败") : t("已取消"));
      if (status === "failed") {
        page.showErr(String(snap.code ?? "unknown"), String(snap.error ?? ""));
      }
    }, (msg) => {
      page.setStatus(msg);
      page.endRun();
    }, {
      // 断线退避重连（engine.openJobEvents 兜底）：状态行显式标「重连中」，不静默装没事
      onReconnecting: (n) => page.setStatus(tf("进度流断开 · 重连中（第 {0} 次）", n)),
    });
  }

  /** 收口这一发的产物出处：事件带的优先，空了补一发 `engine.job` 全快照（老壳 / 丢事件不空手）。
   *  成功却一张都没有要明说——那是引擎侧的异常，不能空着舞台不吭声。 */
  async function finishRun(
    id: string, meta: string, status: string, snap: Record<string, unknown>,
  ): Promise<void> {
    let names = mediaNamesOf(snap.artifacts);
    if (!names.length) {
      try {
        const job = await engine.job(id) as unknown as { artifacts?: unknown };
        names = mediaNamesOf(job.artifacts);
      } catch {
        names = [];
      }
    }
    if (!names.length) {
      page.setStatus(status === "succeeded"
        ? tf("已完成 · {0} 张", 0)
        : t("进度流断了：这一发没交回产物"));
      return;
    }
    page.setStatus(tf("已完成 · {0} 张", names.length));
    showBatch(names, meta);
  }

  async function submit(): Promise<void> {
    // 参数那几键（家族 / 内核自定义 / LoRA / 尺寸 / 步数 / CFG / 种子 / 采样核 / 调度器 / shift /
    // 注意力 / DiT 档 / 负向提示）由共用胶囊出（composer.genParamChips），键集照引擎请求契约
    const payload: Record<string, unknown> = {
      prompt: page.prompt.value,
      ...chips.payload(),
    };
    const meta = metaText();
    // 这一发用的就是这一份参数：立刻落档（面板里改一格的攒档不等这一发）
    flushGenMemory("image", chips.values());
    try {
      const job = await engine.submitImage(payload, "image");
      track(job.id, meta);
    } catch (exc) {
      // 引擎错误码原样上屏，不翻译成「生成失败」。
      page.showErr(codeOf(exc), exc instanceof Error ? exc.message : String(exc));
    }
  }

  page.run.addEventListener("click", () => void submit());
  page.cancel.addEventListener("click", () => {
    if (!jobId) return;
    engine.cancel(jobId).catch((exc) => { page.setStatus(errText(exc)); });
  });
  page.prompt.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      if (!page.run.disabled) void submit();
    }
  });
  /* 命令面板（B2）：本页两发 —— 提交 / 取消（重渲染同 id 替换，不叠）。
     走钮的 .click()：disabled 的钮点不动，与用户手点同一套语义。 */
  shortcuts.register([
    { id: "image.submit", page: "image", title: t("生成"), run: () => page.run.click() },
    { id: "image.cancel", page: "image", title: t("取消生成"), run: () => page.cancel.click() },
  ]);

  void restoreResults();
  page.prompt.focus();
}
