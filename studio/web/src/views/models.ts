/**
 * 模型库（M16 收口）：默认只出主模型（全部 DiT 权重），家族 / 角色 / 量化靠胶囊切换。
 *
 * 家族只有一个来源 = 引擎的 header 签名。手动规则那一层（目录 / 名称 / 单文件规则、
 * 「自动认家族」开关、`data/configs/model_families.json`）整层删除：规则能把签名认不出的权重
 * 归进一家、把家族卡填满，引擎对同一条文件照旧显式 `family_unsupported` —— 分组与可用性
 * 从此不再有两套口径。签名认不出（含 `n/a`）一律落「未分类」，卡上把失败码摆出来
 * （`lora_family_unsupported` / `family_unsupported` / `container_unreadable`）。
 * 唯一能改变「引擎认不认」的入口是「家族识别」窗里的清签名重扫（`openSignature`）。
 *
 * 胶囊与家族卡都**默认只摆相关的**：未分类的家与码制形态收进「更多标签」，
 * 引擎一条没认出的大坨收起成一行 —— 判据在 lib/models-view.ts 的 `chipSplit` / `foldGroups`，
 * 计数照旧进摘要行（收起是收入口，不是藏数据）。
 *
 * 形态照参考端：一行一路由的平铺表收掉，换成「标签条 + 家族分组卡」——家族分组那一形照
 * `model-hub.css` 的 `.neo-hub-ready-family`（一家一段、段头带徽标），筛子胶囊 / 搜索格 /
 * 摘要行沿用队列面板那一套（`.ns-queue-chip` / `.ns-queue-search` / `.ns-queue-summary`）。
 * 颜色只吃 :root 的 `--ns-*` token。
 *
 * 逐行钉一枚「引擎认得出 / 认不出」：分组是分组，这一发文件引擎认不认是另一回事
 * （选进请求体就吃显式拒绝）。LoRA / TE / VAE 的徽标直接写引擎判出的那一家。
 */
import {
  EngineError,
  engine,
  type HubFile,
  type HubState,
  type ModelGapFamily,
  type ModelGapItem,
  type ModelGaps,
  type ModelLibrary,
  type ModelLibraryRow,
} from "../engine";
import {
  gapBadge,
  gapItemsOf,
  gapRowIndexes,
  gapUrl,
  isRepoBrowse,
  missingItems,
  presentItems,
  repoBrowseUrl,
  rowGapId,
  usable,
} from "../lib/model-gaps";
import {
  POLL_MS,
  batchBusy,
  batchItems,
  browseRepoOf,
  bytesText,
  downloadOf,
  fetchPlan,
  hubSummary,
  percentOf,
  pickSourceId,
  pickableFiles,
  progressLine,
  shouldPoll,
  stateText,
  type FetchPlan,
} from "../lib/model-hub";
import {
  MAIN_TAG, ROLE_LABEL, SOURCE_LABEL, buildTags, chipSplit, componentFamilyOf, engineVerified,
  failCodeLabel, foldGroups, groupOrder, loraFamilyOf, pickTag, quantOf,
  rowsFor, sizeText, summaryOf, vaeKindOf,
  type FoldedGroup, type Tag,
} from "../lib/models-view";
import { button, clear, el, errorBox, modal, panel, select, textInput, toast } from "../ui";
import { t, tf } from "../lib/i18n";
import { modelLibrary, invalidateModelLibrary, warmModelLibrary } from "../lib/model-cache";
import { familyShortName } from "../lib/gen-params";
import type { PageContext } from "../lib/registry";

/** 页级缓存：切标签与换搜索词不重扫盘（保存规则 / 重扫后清掉） */
let cache: ModelLibrary | null = null;

/** 缺口清单（引擎侧 catalog × 本机清单）：读侧一条 GET，不进 modelsLibrary 的缓存
 *  （清单不随重扫变，模型行才随重扫变）。读不到就整块面板显式说「清单不可用」。 */
let gaps: ModelGaps | null = null;
let gapIndexes: Map<string, string> = new Map();

const setGaps = (data: ModelGaps | null): void => {
  gaps = data;
  gapIndexes = gapRowIndexes(data);
};

/* ================= 取件 hub（P1）的进度读侧与轮询 =================
 * 快照 = 当前条 + 队列 + 已补历史（`/studio/models/hub/state`）：补齐视图轮它，
 * 离开补齐视图 / 离开本页就停表 —— 没有活儿还每 0.9s 打一次本机接口是白耗 CPU。 */
let hubState: HubState | null = null;
let hubTimer: ReturnType<typeof setInterval> | null = null;

function stopHubPoll(): void {
  if (hubTimer === null) return;
  clearInterval(hubTimer);
  hubTimer = null;
}

/** 已看过的"已补几条"：变大就是这一轮里落位了一发权重（模型库共用缓存要点名作废）。 */
let hubDoneSeen = 0;

function startHubPoll(onTick: () => void): void {
  if (hubTimer !== null) return;
  hubTimer = setInterval(() => {
    void engine.modelHubState()
      .then((d) => {
        const done = Number(d.done_count ?? 0);
        if (done > hubDoneSeen) {
          // 补完 2.1 GB 打开模型库还是那一发 = 骗人：旧清单（这一页那份 + 共用缓存那份）一起作废
          invalidateModelLibrary();
          cache = null;
          // 缺口清单也要重扫：落位的件从「缺」翻成「本机有」，落定后重画一次
          void engine.modelGaps().then((g) => { setGaps(g); onTick(); }).catch(() => {});
        }
        hubDoneSeen = done;
        hubState = d;
        onTick();
      })
      .catch(() => { hubState = null; onTick(); });
  }, POLL_MS);
}

/** 家族卡上的缺口徽标：缺才摆，齐了不摆（徽标是催办的，不是状态展示） */
function gapChip(fam: string): HTMLElement | null {
  const badge = gapBadge(gaps, fam);
  if (!badge) return null;
  const hash = `#/models?view=fill${fam ? `&family=${encodeURIComponent(fam)}` : ""}`;
  return el("button", {
    class: `ns-modelhub-badge ns-modelhub-gap${badge.blocking ? " is-block" : ""}`,
    attrs: {
      type: "button",
      title: badge.blocking
        ? t("必需件缺：这一家现在跑不起来，补齐就能跑")
        : t("只缺可选件：不影响跑，补上多一份档"),
    },
    on: { click: () => { location.hash = hash; } },
  }, [
    el("span", { text: tf("缺 {0} 项 · {1} GB", badge.n, badge.gb.toFixed(badge.gb >= 1 ? 1 : 2)) }),
    el("span", { class: "ns-modelhub-gap-go", text: t("去补齐") }),
  ]);
}

/** 行上的缺口徽标：本机这一发正是缺口清单里「缺」的那条（清单认的落点），点它进补齐视图 */
function gapRowChip(r: ModelLibraryRow): HTMLElement | null {
  const id = rowGapId(gaps, gapIndexes, r);
  if (!id) return null;
  const item = gaps?.items.find((x) => x.id === id) ?? null;
  return el("button", {
    class: `ns-modelhub-gap ns-modelhub-rowgap${item?.required ? " is-block" : ""}`,
    attrs: {
      type: "button",
      title: tf("缺口清单（{0}）里这一条标缺：{1} · 建议落点 {2}",
               item?.group === "extra" ? t("可选") : t("必需"),
               item?.files.join(" / ") ?? r.name, item?.category || "/"),
    },
    on: { click: () => { location.hash = `#/models?view=fill&family=${encodeURIComponent(r.family)}`; } },
  }, [el("span", { text: t("缺") })]);
}


const errText = (exc: unknown): string =>
  exc instanceof EngineError ? `${exc.code}：${exc.message}` : String(exc);

/** 深链写回地址栏走 replaceState：切标签自己重铺，不触发 hashchange 整页重渲染 */
function writeHash(tag: Tag, family: string): void {
  const sp = new URLSearchParams();
  if (tag.id !== MAIN_TAG) sp.set("tag", tag.id);
  if (family) sp.set("family", family);
  const qs = sp.toString();
  const target = `#/models${qs ? `?${qs}` : ""}`;
  if (location.hash !== target) history.replaceState(null, "", target);
}

/** 码制徽标：说 header 判出来的形态；文件名那串标记只在提示里出现（它会骗人） */
function quantBadge(r: ModelLibraryRow): HTMLElement | null {
  const form = quantOf(r);
  if (!form || form === "plain") return null;
  const hint = r.quant && r.quant !== form
    ? tf("文件名标记 {0}（与 header 不吻合）", r.quant) : "";
  return el("span", {
    class: "ns-modelhub-quant",
    text: form,
    attrs: { title: [tf("码制形态（header 判定）：{0}", form), hint].filter(Boolean).join(" · ") },
  });
}

/** TE / VAE 行的徽标：引擎签名判出的那一家（同选择器口径），认不出钉「引擎判不出」。
 *  图像 / 视频 / 音频三档按 `vae_kind` 定（认不出 kind = 照 manifest 角色来，audio_vae = 音频）。
 *  不属于 te/vae/video_vae/audio_vae 的行不参与（返回 null，落到通用的已验收 / 认不出两档）。 */
function componentBadge(r: ModelLibraryRow): HTMLElement | null {
  if (!["te", "vae", "video_vae", "audio_vae"].includes(r.role)) return null;
  const fam = componentFamilyOf(r);
  const kind = vaeKindOf(r);
  const label = r.role === "te" ? (fam ? tf("TE · {0}", fam) : t("TE · 引擎判不出"))
    : kind === "video" ? (fam ? tf("视频 VAE · {0}", fam) : t("视频 VAE · 引擎判不出"))
    : kind === "audio" ? (fam ? tf("音频 VAE · {0}", fam) : t("音频 VAE · 引擎判不出"))
    : r.role === "audio_vae" ? (fam ? tf("音频 VAE · {0}", fam) : t("音频 VAE · 引擎判不出"))
    : (fam ? tf("VAE · {0}", fam) : t("VAE · 引擎判不出"));
  return el("span", {
    class: `ns-modelhub-vf ${fam ? "is-ok" : "is-warn"}`,
    text: label,
    attrs: {
      title: tf("引擎条件件签名（header 形状判族）：{0} · 选择器只列本家族那几发", r.engine_family || "—"),
    },
  });
}

function modelRow(r: ModelLibraryRow): HTMLElement {
  return el("div", { class: "ns-modelhub-row" }, [
    el("span", { class: "ns-modelhub-role", text: ROLE_LABEL[r.role] ?? r.role }),
    el("span", { class: "ns-modelhub-name mono", text: r.name, attrs: { title: r.path } }),
    quantBadge(r),
    gapRowChip(r),
    el("span", { class: "ns-modelhub-size", text: sizeText(r.size_gb) }),
    el("span", { class: "ns-modelhub-dir mono", text: r.dir || "/", attrs: { title: r.rel } }),
    ...r.tags.map((x) => el("span", { class: "ns-modelhub-tag", text: `#${x}` })),
    el("span", {
      class: `ns-modelhub-src is-${r.family_source}`,
      text: SOURCE_LABEL[r.family_source] ?? r.family_source,
      attrs: { title: tf("这一行凭什么落进这一家：{0}", SOURCE_LABEL[r.family_source] ?? r.family_source) },
    }),
    /* 逐条的引擎签名：分组是分组，这一发文件引擎认不认是另一回事（选进请求体就吃显式拒绝）。
       LoRA / TE / VAE 行直接写引擎判出的那一家 —— 判据就是 header 形状签名，选择器也按它过滤。 */
    r.role === "lora"
      ? el("span", {
          class: `ns-modelhub-vf ${loraFamilyOf(r) ? "is-ok" : "is-warn"}`,
          text: loraFamilyOf(r) ? tf("LoRA · {0}", loraFamilyOf(r)) : t("LoRA · 引擎判不出"),
          attrs: {
            title: tf("引擎 LoRA 签名（header 键判族）：{0} · 选择器只列本家族那几发",
                      r.engine_family || "—"),
          },
        })
      : componentBadge(r) ?? (r.supported
      ? el("span", {
          class: "ns-modelhub-vf is-ok",
          text: t("引擎认得出"),
          attrs: { title: tf("引擎签名认出的家族：{0}", r.engine_family) },
        })
      : el("span", {
          class: "ns-modelhub-vf is-warn",
          text: r.fail_code ? tf("引擎认不出 · {0}", failCodeLabel(r.fail_code)) : t("引擎认不出"),
          attrs: {
            title: tf("引擎签名：{0} · 前缀归一后仍无匹配家族（不是文件名问题），选进请求体显式拒绝；要让引擎认得这一发，只能在引擎侧补这一家的签名",
                      r.engine_family || "—"),
          },
        })),
  ]);
}

/** 家族卡（照参考端 `.neo-hub-ready-family` 那一形：一家一段、段头带徽标）。
 *  徽标只有一种真话：签名认出来的家 = 「引擎已验收 N 条」，签名认不出 = 「引擎认不出 · 生成用不了」
 *  并把这一家堆里的失败码逐条说出来（`lora_family_unsupported` 254 条与 `container_unreadable`
 *  6 条是两件不同的事，混成「未分类」就没有下一步）。 */
function familyCard(data: ModelLibrary, fam: string, rows: ModelLibraryRow[]): HTMLElement {
  const sum = summaryOf(data, fam);
  const size = rows.reduce((acc, r) => acc + (r.size_gb || 0), 0);
  const mainN = rows.filter((r) => r.main).length;
  const verified = rows.filter(engineVerified).length;
  const codes = rows.reduce<Record<string, number>>((acc, r) => {
    if (r.fail_code) acc[r.fail_code] = (acc[r.fail_code] ?? 0) + 1;
    return acc;
  }, {});
  const codeLine = Object.entries(codes)
    .sort((a, b) => b[1] - a[1])
    .map(([code, n]) => tf("{0} × {1}", failCodeLabel(code), n))
    .join(" · ");
  return el("section", { class: "ns-modelhub-family" }, [
    el("div", { class: "ns-modelhub-fam-head" }, [
      el("span", { class: "ns-modelhub-fam-name", text: sum?.display || fam }),
      el("span", {
        class: "ns-modelhub-fam-meta",
        text: tf("{0} 项 · {1} GB", rows.length, size.toFixed(size >= 1 ? 1 : 2)),
      }),
      mainN ? el("span", { class: "ns-modelhub-badge", text: tf("主模型 {0}", mainN) }) : null,
      gapChip(fam),
      verified
        ? el("span", {
            class: "ns-modelhub-badge is-ok",
            text: verified === rows.length
              ? tf("引擎已验收 {0} 条", verified)
              : tf("引擎已验收 {0}/{1}", verified, rows.length),
            attrs: { title: t("这一家的每一条都是引擎的 header 签名认出来的：家族只有签名这一条腿") },
          })
        : el("span", {
            class: "ns-modelhub-badge is-warn",
            text: t("引擎认不出 · 生成用不了"),
            attrs: {
              title: codeLine
                ? tf("签名逐条显式失败：{0} · 要让引擎认得，只能在引擎侧补这一家的签名（改目录规则这条路已删）", codeLine)
                : t("这一家没有基模键可签（LoRA / 附属位签名零命中或 `n/a`）· 要让引擎认得，只能在引擎侧补签名"),
            },
          }),
    ]),
    ...rows.map((r) => modelRow(r)),
  ]);
}

export async function renderModels(host: HTMLElement, ctx: PageContext = { query: {} }): Promise<void> {
  clear(host);
  /* 换页即停取件轮询：进度轮询只属于补齐视图，挂在列表页上是白打接口 */
  stopHubPoll();
  // 进模型页就预热：这一页吃全量，卡片弹窗与生成页吃 lite —— 预热过的 lite 直接命中
  warmModelLibrary();
  const list = panel(t("模型库"), t("默认只列主模型（全部 DiT 权重）· 家族 = 引擎签名识别"));
  host.appendChild(list.root);
  const scanning = el("p", { class: "muted", text: t("扫描中…") });
  list.body.appendChild(scanning);

  let data: ModelLibrary;
  try {
    data = cache ?? await modelLibrary(false);
  } catch (exc) {
    const err = exc instanceof EngineError ? exc : null;
    clear(list.body);
    list.body.appendChild(errorBox(err?.code ?? "unknown", err?.message ?? String(exc)));
    return;
  }
  /* 清单到手就把这一句摘掉：`draw()` 只清 `groups`，占位符不会自清 ——
     留在盘上就是「永远扫描中」，底下明明已经铺好九百行了。 */
  scanning.remove();
  cache = data;

  const tags = buildTags(data);
  const pickedTag = pickTag(tags, ctx.query.tag);
  /* 默认只摆与引擎相关的胶囊：未分类的家、码制形态、#标签收进「更多标签」。
     深链直达收起那一枚（?tag=family:未分类）时自动展开，不空屏 —— 比的是 tag id，
     两回 `buildTags` 出来的是两个对象，拿引用比就是永不命中。 */
  const foldedIds = new Set(chipSplit(data, false).folded.map((x) => x.id));
  let showMore = readMore() || foldedIds.has(pickedTag.id);
  let tag = pickedTag;
  let family = String(ctx.query.family ?? "");
  let term = "";
  const openedGroups = new Set<string>();
  let groupsAll = false;
  /* 补齐视图（view=fill）是模型页的第二视图：列表 / 补齐同一张页换来换去，不新开一页 */
  const fillView = String(ctx.query.view ?? "") === "fill";

  const reload = (): void => {
    cache = null;
    invalidateModelLibrary();   // 「刷新」就要真重读一发：共用缓存里那份旧清单不许留在手上
    void renderModels(host, { query: { tag: tag.id, family } });
  };

  const search = el("input", {
    class: "ns-queue-search",
    attrs: { type: "search", placeholder: t("搜名字 / 目录 / 家族") },
  }) as HTMLInputElement;
  const chips = el("div", { class: "ns-queue-chips" });
  const summary = el("div", { class: "ns-queue-summary" });
  const groups = el("div", { class: "ns-modelhub-groups" });

  /* 重扫不在页面上铺钮：它动的是引擎家族签名缓存 —— 那是全平台唯一能改变「引擎认不认」的一发，
     落「家族识别」窗才讲得清代价（默认只清认不出的那些，全清要按两下）。 */
  const bar = el("div", { class: "ns-modelhub-bar" }, [
    search,
    button(t("家族识别"), () => openSignature(data, reload)),
    el("button", {
      class: `ns-queue-chip ns-modelhub-viewchip${fillView ? " is-on" : ""}`,
      attrs: {
        type: "button",
        title: fillView
          ? t("回模型列表：本机有什么、怎么分组")
          : t("看缺什么：缺口清单认得的必需件 / 可选件，逐条给落点与双源"),
      },
      on: {
        click: () => {
          location.hash = fillView
            ? `#/models${family ? `?family=${encodeURIComponent(family)}` : ""}`
            : `#/models?view=fill${family ? `&family=${encodeURIComponent(family)}` : ""}`;
        },
      },
    }, [el("span", { text: fillView ? t("回模型列表") : t("补齐缺的模型") })]),
  ]);

  function paintChips(): void {
    clear(chips);
    const split = chipSplit(data, showMore);
    for (const x of split.chips) {
      chips.appendChild(el("button", {
        class: `ns-queue-chip${x.id === tag.id ? " is-on" : ""}`,
        attrs: { type: "button", title: tf("{0}：{1} 项", x.label, x.n) },
        on: {
          click: () => {
            tag = x;
            writeHash(tag, family);
            paintChips();
            draw();
          },
        },
      }, [el("span", { text: x.label }), el("span", { class: "ns-queue-chip-n", text: String(x.n) })]));
    }
    /* 「更多标签」这一枚不是筛子，是胶囊条自己的展开位（计数说的是收起的那几枚） */
    chips.appendChild(el("button", {
      class: `ns-queue-chip ns-modelhub-more-chip${showMore ? " is-on" : ""}`,
      attrs: {
        type: "button",
        title: showMore ? t("只留与引擎相关的胶囊") : t("铺出全部胶囊：未分类的家 / 码制形态 / #标签"),
      },
      on: {
        click: () => {
          showMore = !showMore;
          writeMore(showMore);
          paintChips();
          draw();
        },
      },
    }, [el("span", { text: showMore ? t("收起标签") : tf("更多标签 · {0}", split.folded.length) })]));
  }

  function draw(): void {
    if (fillView) { drawFill(); return; }
    /* 模型列表视图不轮取件进度：进度只在补齐视图里说 */
    stopHubPoll();
    const rows = rowsFor(data, tag, family, term);
    const fold = foldGroups(data, groupOrder(data, rows), { term, showAll: groupsAll, opened: [...openedGroups] });
    const hidden = rows.filter((r) => fold.folded.some((f) => f.family === r.family));
    summary.textContent = tf("共 {0} 项 · 显示 {1} 项", data.total, rows.length - hidden.length)
      + (fold.folded.length ? tf(" · 已收起 {0} 家 · {1} 项", fold.folded.length, hidden.length) : "");
    clear(groups);
    if (!rows.length) {
      groups.appendChild(el("p", { class: "ns-modelhub-empty", text: t("没有匹配项") }));
      return;
    }
    for (const fam of fold.open) {
      groups.appendChild(familyCard(data, fam, rows.filter((r) => r.family === fam)));
    }
    if (fold.folded.length) groups.appendChild(foldBar(fold.folded, hidden.length));
  }

  /** 收起的那几家铺成一行汇总（不铺那 443 行）：逐家展开 + 展开全部 / 收回去 */
  function foldBar(folded: FoldedGroup[], hiddenN: number): HTMLElement {
    return el("div", { class: "ns-modelhub-fold" }, [
      el("span", {
        class: "ns-modelhub-fold-text",
        text: tf("已收起 {0} 家 · {1} 项（引擎一条没认出的大坨）", folded.length, hiddenN),
        attrs: { title: t("这些条的签名全没认出（去「家族识别」窗看失败码）：默认不铺成几百行挡路") },
      }),
      ...folded.map((f) => el("button", {
        class: "ns-queue-chip ns-modelhub-fold-chip",
        attrs: { type: "button", title: tf("展开这一家的 {0} 行", f.count) },
        on: { click: () => { openedGroups.add(f.family); draw(); } },
      }, [el("span", { text: f.display }), el("span", { class: "ns-queue-chip-n", text: String(f.count) })])),
      el("button", {
        class: `ns-queue-chip ns-modelhub-fold-chip${groupsAll ? " is-on" : ""}`,
        attrs: { type: "button", title: t("搜索词一写就自动展开（人在找东西，收起会显得没有匹配项）") },
        on: {
          click: () => {
            groupsAll = !groupsAll;
            if (groupsAll) openedGroups.clear();
            draw();
          },
        },
      }, [el("span", { text: groupsAll ? t("收回去") : t("展开全部") })]),
    ]);
  }

  /** 这一档顶不顶得上这一条：落名必须在引擎认得的名字里（写歪了文件躺在盘上而引擎看不见） */
  function itemPickable(item: ModelGapItem, f: HubFile): boolean {
    const name = String(f.filename || "").toLowerCase();
    return [...item.files, ...item.alt_files].some((n) => n.toLowerCase() === name);
  }

  /** 取件进度面板（补齐视图顶部）：当前条 + 进度条 + 暂停 / 续传 / 取消 + 队列与已补 */
  function hubPanel(): HTMLElement {
    const st = hubState;
    const active = st?.active ?? null;
    const batchIds = batchItems(gaps, st).map((i) => i.id);
    const batchBtn = el("button", {
      class: "ns-queue-chip ns-modelhub-batch",
      attrs: {
        type: "button",
        title: batchIds.length
          ? tf("把缺的 {0} 条一起排进队列（一次一条接力下；有断点的从断点续）", batchIds.length)
          : t("没有可批量的缺口：整仓浏览的条目要先进仓库挑文件"),
      },
      on: {
        click: () => {
          if (!batchIds.length) return;
          void hubAct(() => engine.modelHubStartBatch(batchIds));
        },
      },
    }, [el("span", { text: tf("一键补缺 {0} 条", batchIds.length) })]) as HTMLButtonElement;
    if (batchBusy(st)) {
      batchBtn.disabled = true;
      batchBtn.title = t("有下载在跑 / 在队：这一批排不进第二条队列");
    }
    const rows: HTMLElement[] = [el("div", { class: "ns-modelhub-hub-head" }, [
      el("span", { class: "ns-modelhub-sec-title", text: t("下载进度") }),
      el("span", { class: "ns-modelhub-hub-meta", text: hubSummary(st) }),
      batchBtn,
    ])];
    if (!st) {
      rows.push(el("div", { class: "ns-modelhub-hub-note", text: t("下载状态读不到：本机服务没起来，或进度接口读失败") }));
      return el("section", { class: "ns-modelhub-hub" }, rows);
    }
    if (!active) {
      rows.push(el("div", {
        class: "ns-modelhub-hub-note",
        text: t("没有进行中的下载：缺口行上点「下载」开始（一次一条，后点的排队，断点保留可续传）"),
      }));
      rows.push(hubSettings());
      return el("section", { class: "ns-modelhub-hub" }, rows);
    }
    const pct = percentOf(active);
    const fill = el("div", { class: "ns-modelhub-bar-fill" });
    fill.style.width = `${pct.toFixed(1)}%`;
    rows.push(el("div", { class: "ns-modelhub-hub-line" }, [
      el("span", { class: `ns-modelhub-hub-state is-${active.state}`, text: stateText(active.state) }),
      el("span", { class: "ns-modelhub-hub-name mono", text: active.filename }),
      el("span", { class: "ns-modelhub-hub-dir mono", text: active.dest_rel }),
      el("span", { class: "ns-modelhub-hub-pct mono", text: `${pct.toFixed(pct >= 10 ? 0 : 1)}%` }),
    ]));
    rows.push(el("div", { class: "ns-modelhub-bar-track" }, [fill]));
    rows.push(el("div", { class: "ns-modelhub-hub-line" }, [
      el("span", { class: "ns-modelhub-hub-prog", text: progressLine(active) }),
    ]));
    if (active.note || active.error) {
      rows.push(el("div", { class: "ns-modelhub-hub-note", text: [active.error, active.note].filter(Boolean).join(" · ") }));
    }
    if (active.state === "paused" || active.state === "error") {
      // 断点留没留要明说：暂停留 `.part`（续传接得上），源侧断了也留 —— 清掉的那发是取消
      rows.push(el("div", { class: "ns-modelhub-hub-meta mono", text: t("断点已保留 · 续传从断点字节接着走") }));
    }
    const actions: HTMLElement[] = [];
    if (active.state === "running") actions.push(button(t("暂停"), () => void hubAct(() => engine.modelHubPause())));
    if (active.state === "paused" || active.state === "error") {
      actions.push(button(t("续传"), () => void hubAct(() => engine.modelHubStart({ item_id: active.item_id })), "primary"));
    }
    if (active.state === "running" || active.state === "verifying" || active.state === "queued") {
      actions.push(button(t("取消这一条"), () => void hubAct(() => engine.modelHubCancel(false)), "danger"));
    }
    if ((st.queue ?? []).length) {
      actions.push(button(t("清队列"), () => void hubAct(() => engine.modelHubCancel(true)), "danger"));
    }
    for (const row of st.queue ?? []) {
      rows.push(el("div", { class: "ns-modelhub-hub-line" }, [
        el("span", { class: "ns-modelhub-hub-state is-queued", text: stateText(row.state) }),
        el("span", { class: "ns-modelhub-hub-name mono", text: row.filename }),
        el("span", { class: "ns-modelhub-hub-meta", text: t("排队") }),
        el("span", {
          class: "ns-modelhub-hub-pct mono",
          text: row.total ? bytesText(row.total) : t("估不出体积"),
        }),
      ]));
    }
    actions.push(el("span", {
      class: "ns-modelhub-hub-meta mono",
      text: tf("落点根 {0}", st.model_root),
      attrs: { title: t("模型根：下载只写这一根以内的路径，越界显式拒") },
    }));
    rows.push(el("div", { class: "ns-modelhub-actions" }, actions));
    if (!shouldPoll(hubState)) rows.push(hubSettings());   // 在跑/排队时不收设置：重画会清掉输入
    return el("section", { class: "ns-modelhub-hub" }, rows);
  }

  /** 写侧一发：POST 完直接用回执快照重画（三条写侧回的都是同一份形状，不多打一发 GET） */
  async function hubAct(run: () => Promise<HubState>): Promise<void> {
    try {
      hubState = await run();
    } catch (exc) {
      toast(`${t("下载操作失败")}：${errText(exc)}`);
      try {
        hubState = await engine.modelHubState();
      } catch {
        hubState = null;
      }
    }
    draw();
  }

  function fetchTitle(item: ModelGapItem, plan: FetchPlan): string {
    const target = `${item.category ? `${item.category}/` : ""}${item.files[0]}`;
    if (plan.kind === "browse") {
      return t("清单只认到仓库：这一发没有公开的直接文件（引擎重打包名）。进仓库挑一个能顶的档，按引擎认得的名字落位");
    }
    if (plan.kind === "resume") return tf("从断点续传：{0}（.part + Range，源 / 仓库 / 路径对得上才续）", target);
    if (plan.kind === "running") return t("这一条正在下载：进度看上方进度条（一次一条，再按是排第二发）");
    if (plan.kind === "queued") return t("这一条已排进队列：前一条落定自动接上");
    if (plan.kind === "installed") return t("这一条已落位：模型根里已有这一发（要重下先删本机那份）");
    return tf("从双源取到模型根：{0}（断点续传，暂停留断点、取消清断点）", target);
  }

  async function onFetch(item: ModelGapItem, plan: FetchPlan): Promise<void> {
    if (plan.kind === "browse") {
      openFilePicker(item);
      return;
    }
    await hubAct(() => engine.modelHubStart({
      item_id: item.id,
      source: pickSourceId(item, hubState?.settings.source ?? ""),
    }));
  }

  /** 整仓浏览条目挑文件：列实时仓库文件树，只让点「引擎认得的那个名字」 */
  function openFilePicker(item: ModelGapItem): void {
    const src = browseRepoOf(item);
    if (!src) {
      toast(t("这一条没有仓库记录，挑不了文件"));
      return;
    }
    const list = el("div", { class: "ns-modelhub-pick-list" }, [
      el("p", { class: "muted", text: t("读仓库文件清单…") }),
    ]);
    const body = el("div", { class: "ns-modelhub-pick" }, [
      el("p", {
        class: "ns-settings-hint",
        text: tf("清单只认到仓库：{0}。这一条要落成 {1}{2} —— 挑一个能顶的档，hub 按仓库路径取、按引擎认得的名字落位",
                 src.repo, item.category ? `${item.category}/` : "", item.files[0]),
      }),
      list,
    ]);
    const win = modal({ title: tf("挑文件 · {0}", src.repo), body, width: 760, storageKey: "neo_studio_modelhub_pick" });
    document.body.appendChild(win.root);
    const reaper = new MutationObserver(() => {
      if (!win.root.classList.contains("ns-hidden")) return;
      reaper.disconnect();
      win.root.remove();
    });
    reaper.observe(win.root, { attributes: true, attributeFilter: ["class"] });
    const paint = (files: HubFile[]): void => {
      clear(list);
      const rows = pickableFiles(item, files);
      if (!rows.length) {
        list.appendChild(el("p", { class: "ns-modelhub-empty", text: t("这个仓库里没有可下载的模型文件") }));
        return;
      }
      for (const f of rows) {
        const ok = itemPickable(item, f);
        list.appendChild(el("button", {
          class: `ns-modelhub-pick-row${ok ? "" : " is-off"}`,
          attrs: {
            type: "button",
            ...(ok ? {} : { disabled: "disabled" }),
            title: ok
              ? tf("取到 {0}{1} · 仓库路径 {2}", item.category ? `${item.category}/` : "", item.files[0], f.path)
              : tf("引擎认的名字里没有这一发（要的是 {0}）：这一档顶不上", item.files.join(" / ")),
          },
          on: {
            click: () => {
              if (!ok) return;
              win.close();
              void hubAct(() => engine.modelHubStart({ item_id: item.id, path: f.path }));
            },
          },
        }, [
          el("span", { class: "ns-modelhub-pick-path mono", text: f.path }),
          el("span", { class: "ns-modelhub-dir-n", text: bytesText(f.size) }),
          f.item_id === item.id
            ? el("span", { class: "ns-modelhub-badge is-ok", text: t("清单要的就是这一发") })
            : null,
        ]));
      }
    };
    win.open();
    void engine.modelHubFiles(src.repo, pickSourceId(item, hubState?.settings.source ?? ""))
      .then((d) => paint(d.files))
      .catch((exc) => {
        clear(list);
        list.appendChild(errorBox(exc instanceof EngineError ? exc.code : "unknown", errText(exc)));
      });
  }

  /** 取件设置：默认源 + HF 端点（镜像站）+ 双源 Token。只在没活儿时摆——轮询重画会清掉正在敲的输入 */
  function hubSettings(): HTMLElement {
    const settings = hubState?.settings;
    const source = select([
      { value: "modelscope", label: "ModelScope" },
      { value: "huggingface", label: "HuggingFace" },
    ], settings?.source ?? "modelscope");
    const endpoint = textInput(settings?.hf_endpoint ?? "", { placeholder: "https://hf-mirror.com" });
    const savedHint = t("受限仓库才需要");
    const tokenCell = (label: string, set: boolean): [HTMLElement, HTMLInputElement] => [
      el("span", { class: "ns-modelhub-field-label", text: label }),
      textInput("", {
        type: "password",
        autocomplete: "off",
        spellcheck: "false",
        placeholder: set ? t("已设置 · 留空不改") : savedHint,
        "aria-label": label,
      }) as HTMLInputElement,
    ];
    // 一格一发、建一次就够：保存读的是这两发格子，重建就读到空值
    const hfCell = tokenCell("HF Token", Boolean(settings?.hf_token_set));
    const msCell = tokenCell("ModelScope Token", Boolean(settings?.ms_token_set));
    const save = button(t("保存下载设置"), () => void hubAct(async () => {
      const patch: Record<string, unknown> = { source: source.value, hf_endpoint: endpoint.value.trim() };
      // 只发敲了的那一发：留空是「不改」，不是清凭证（清除走下面的显式空串）
      if (hfCell[1].value.trim()) patch.hf_token = hfCell[1].value.trim();
      if (msCell[1].value.trim()) patch.ms_token = msCell[1].value.trim();
      await engine.modelHubSettings(patch);
      toast(t("下载设置已写入"));
      return engine.modelHubState();
    }), "primary");
    const rows: HTMLElement[] = [
      el("div", { class: "ns-modelhub-hub-line" }, [
        el("span", { class: "ns-modelhub-field-label", text: t("默认源") }),
        source,
        el("span", { class: "ns-modelhub-field-label", text: t("HF 端点") }),
        endpoint,
        save,
        el("span", {
          class: "ns-modelhub-hub-meta",
          text: t("镜像站只填根地址；ModelScope 走官方站"),
          attrs: { title: t("非法端点回落到官方 huggingface.co（拼进 URL 的碎片比空值更难查）") },
        }),
      ]),
      el("div", { class: "ns-modelhub-hub-line" }, [
        ...hfCell,
        ...msCell,
        ...(settings?.hf_token_set || settings?.ms_token_set
          ? [button(t("清除 Token"), () => void hubAct(async () => {
            await engine.modelHubSettings({ hf_token: "", ms_token: "" });
            toast(t("Token 已清除"));
            return engine.modelHubState();
          }), "danger")]
          : []),
        el("span", {
          class: "ns-modelhub-hub-meta",
          text: t("Token 只写不读：保存后格子里不回显"),
          attrs: { title: t("填了才发：留空是不改，不是清除；清除要走那一发显式的空串") },
        }),
      ]),
    ];
    return el("div", { class: "ns-modelhub-hub-settings" }, rows);
  }

  /** 补齐视图（view=fill）：顶部取件进度面板，逐家摆缺的那几条（必需先）；本机已有的收成一行 */
  function drawFill(): void {
    clear(groups);
    groups.appendChild(hubPanel());
    /* 轮询只跟活儿走：有在跑 / 排队的才轮，落定了就停表 */
    if (shouldPoll(hubState)) startHubPoll(() => drawFill());
    else stopHubPoll();
    const raw = gaps;
    const g = usable(raw);   // 读不到 / 解析失败 = null：面板显式说「清单不可用」，不装没缺口
    if (!g) {
      summary.textContent = t("缺口清单读不到");
      groups.appendChild(el("p", {
        class: "ns-modelhub-empty",
        text: raw && raw.code
          ? tf("缺口清单不可用：{0}（{1}）", raw.code, raw.path ?? "")
          : t("缺口清单还没读到：稍后重进这一页"),
      }));
      return;
    }
    summary.textContent = tf("缺 {0} 项 · 必需 {1} 项 · 约 {2} GB",
      g.missing_total, g.required_missing, g.missing_gb.toFixed(1))
      + (g.warnings.length ? tf(" · 清单提示 {0} 条", g.warnings.length) : "");
    const fams = g.families.filter((f) => !family || f.family === family);
    if (!fams.length) {
      groups.appendChild(el("p", { class: "ns-modelhub-empty", text: t("没有这一家的缺口记录") }));
      return;
    }
    for (const f of fams) groups.appendChild(gapFamilyCard(f));
  }

  function gapFamilyCard(f: ModelGapFamily): HTMLElement {
    const items = gapItemsOf(gaps, f.family);
    const missing = missingItems(items);
    const have = presentItems(items);
    return el("section", { class: "ns-modelhub-family" }, [
      el("div", { class: "ns-modelhub-fam-head" }, [
        el("span", { class: "ns-modelhub-fam-name", text: summaryOf(data, f.family)?.display || f.family }),
        el("span", {
          class: "ns-modelhub-fam-meta",
          text: tf("缺 {0}/{1} 项 · 约 {2} GB", f.missing, f.total, f.missing_gb.toFixed(1)),
        }),
        f.blocking
          ? el("span", {
              class: "ns-modelhub-badge is-warn", text: tf("必需缺 {0} 项", f.required_missing),
              attrs: { title: t("必需件缺：这一家现在跑不起来") },
            })
          : el("span", { class: "ns-modelhub-badge is-ok", text: t("必需件齐") }),
        f.engine_family_ready ? null : el("span", {
          class: "ns-modelhub-badge is-warn", text: t("内核不认这一家"),
          attrs: { title: t("引擎家族表里没有这一家：补了文件也跑不起来，先确认引擎版本") },
        }),
        el("span", { class: "ns-modelhub-fam-meta", text: tf("显存门槛约 {0} GB", f.max_vram_gb) }),
      ]),
      ...(missing.length
        ? missing.map(gapItemRow)
        : [el("div", { class: "ns-modelhub-row", text: t("这一家不缺什么") })]),
      ...(have.length ? [el("div", { class: "ns-modelhub-gap-have" }, [
        el("span", { class: "ns-modelhub-fold-text", text: tf("本机已有 {0} 条", have.length) }),
        ...have.map((i) => el("span", {
          class: "ns-modelhub-gap-have-item mono",
          text: i.found?.rel || i.files[0],
          attrs: { title: tf("清单认的落点：{0}{1}", i.category, i.found?.matched === "alt" ? t("（备选档顶的）") : "") },
        })),
      ])] : []),
    ]);
  }

  /** 一条缺口：角色 + 文件名 + 该落的目录 + 体积 + 双源取件口 + 取件动作（整仓浏览给挑文件口） */
  function gapItemRow(item: ModelGapItem): HTMLElement {
    const plan = fetchPlan(item, hubState);
    const own = downloadOf(hubState, item.id);
    return el("div", { class: "ns-modelhub-row ns-modelhub-gap-row" }, [
      el("span", { class: "ns-modelhub-role", text: ROLE_LABEL[item.role] ?? item.role }),
      el("span", {
        class: "ns-modelhub-name mono", text: item.files[0],
        attrs: {
          title: [item.note, item.alt_files.length ? tf("可顶的备选：{0}", item.alt_files.join(" / ")) : ""]
            .filter(Boolean).join(" · "),
        },
      }),
      el("span", { class: `ns-modelhub-gap-kind${item.required ? " is-block" : ""}`, text: item.required ? t("必需") : t("可选") }),
      // 推荐标识：清单明账「这一族缺省档优先看它」；只是标识，不改装载/校验口径。
      ...(item.recommended ? [el("span", {
        class: "ns-modelhub-rec",
        text: t("推荐"),
        attrs: { title: t("清单推荐的这一发：缺省档与取件指引优先看它（只是标识，不改口径）") },
      })] : []),
      el("span", { class: "ns-modelhub-size", text: sizeText(item.size_gb) }),
      el("span", {
        class: "ns-modelhub-dir mono", text: item.category || "/",
        attrs: { title: t("模型根下的目标目录（下载后放这一级）") },
      }),
      ...item.sources.map((s) => el("a", {
        class: `ns-modelhub-src-link is-${s.source}`,
        text: s.source === "modelscope" ? t("ModelScope") : t("HuggingFace"),
        attrs: {
          href: isRepoBrowse(s) ? repoBrowseUrl(s) : gapUrl(s),
          target: "_blank", rel: "noreferrer noopener",
          title: isRepoBrowse(s) ? tf("清单只认到仓库：{0}（进仓库页挑文件）", s.repo) : gapUrl(s),
        },
      })),
      plan.actionable
        ? el("button", {
            class: `ns-queue-chip ns-modelhub-fetch is-${plan.kind}`,
            attrs: { type: "button", title: fetchTitle(item, plan) },
            on: { click: () => void onFetch(item, plan) },
          }, [el("span", { text: plan.label })])
        : el("span", {
            class: `ns-modelhub-fetch is-${plan.kind}`,
            text: plan.label,
            attrs: { title: fetchTitle(item, plan) },
          }),
      ...(own ? [el("span", { class: "ns-modelhub-rowpct mono", text: `${percentOf(own).toFixed(0)}%` })] : []),
    ]);
  }

  list.body.append(bar, chips, summary, groups);
  if (!data.engine_ready) {
    list.body.insertBefore(el("p", {
      class: "ns-settings-hint",
      text: t("引擎没就绪：模型清单读不到，目录规则照样能配（规则只影响展示分组，不改引擎闸门）"),
    }), bar);
  }
  search.addEventListener("input", () => { term = search.value; draw(); });
  /* 补齐视图里搜索格与胶囊条收起：它们筛的是模型列表，不是缺口清单 */
  search.hidden = fillView;
  chips.hidden = fillView;
  paintChips();
  writeHash(tag, family);
  draw();
  /* 缺口读侧独立一条 GET：读失败只让补齐视图显式报码，不挡模型列表 */
  /* 缺口与取件进度各一条 GET：读失败只让补齐视图显式报码，不挡模型列表 */
  void Promise.allSettled([engine.modelGaps(), engine.modelHubState()])
    .then(([gapRes, hubRes]) => {
      setGaps(gapRes.status === "fulfilled" ? gapRes.value : null);
      hubState = hubRes.status === "fulfilled" ? hubRes.value : null;
      draw();
    });
}



/* ================= 家族识别窗（M16 收口） =================
 * 「目录设置」那一窗（一卡三档：目录 / 名称 / 高级）整层删除 —— 规则只能给权重换家名与标签，
 * 改不动引擎的闸门：签名认不出的那批配什么规则都照样显式 `family_unsupported`。
 * 这一窗只讲三件事：模型根在哪、引擎认得多少 / 认不出的有哪些码、以及唯一能改变这件事的
 * 那一发（清签名重扫：默认只清认不出的那些，全清要按两下）。写侧只剩 POST /studio/models/scan。 */

/** 「更多标签」的展开态：隐私模式存不住就在本次会话内记住（照 TAB_KEY 那一发的写法） */
const MORE_KEY = "neo_studio_modelhub_more";
let moreMem = false;
function readMore(): boolean {
  try { return localStorage.getItem(MORE_KEY) === "1"; } catch { return moreMem; }
}
function writeMore(on: boolean): void {
  moreMem = on;
  try { localStorage.setItem(MORE_KEY, on ? "1" : "0"); } catch { /* 存不住就本次记住 */ }
}

function openSignature(seed: ModelLibrary, reload: () => void): void {
  let data = seed;
  const host = el("div", { class: "ns-modelhub-settings" });

  /** 清签名重扫：全平台唯一能改变「引擎认不认这些权重」的一发（规则那条路已删）。 */
  async function rescanIn(all: boolean): Promise<void> {
    try {
      const res = await engine.scanModels(all);
      invalidateModelLibrary();   // 清签名重扫：共用缓存里那份旧清单一起作废（弹窗与生成页同一份）
      data = res.listing;
      cache = data;
      toast(tf("已清掉 {0} 条签名（保留 {1} 条已认出的）· 重扫出 {2} 项（认出 {3} · 认不出 {4}）",
        res.cleared, res.kept, res.listing.total, res.listing.identified, res.listing.unrecognized));
      paint();
    } catch (exc) {
      toast(`${t("重扫失败")}：${errText(exc)}`);
    }
  }

  /** 全清重扫按两次（与提示词库/技能库的删除同一口径）：已认出的签名是全量扫 header 才落下的，
   *  重扫不一定认得回来 —— 第一发只点名，第二发才真清。 */
  let armedFull = false;
  async function fullRescan(btn: HTMLButtonElement): Promise<void> {
    if (!armedFull) {
      armedFull = true;
      btn.textContent = t("确认全清重扫");
      btn.title = t("再按一次：连已认出的家族签名一起清掉，重扫后家族分组可能跟着抖");
      return;
    }
    armedFull = false;
    btn.textContent = t("全清签名重扫");
    btn.title = "";
    await rescanIn(true);
  }

  function paint(): void {
    armedFull = false;   // 重画即 disarm：armed 那一发不能挂到重画后的钮上
    clear(host);
    host.appendChild(el("p", {
      class: "ns-settings-hint",
      text: tf("模型根：{0} · 家族只有一个来源 = 引擎的 header 签名。认不出的落「未分类」，要让引擎认得只能在引擎侧补这一家的签名（改目录 / 名称规则那条路已删）",
               data.model_root),
    }));
    if (!data.engine_ready) {
      host.appendChild(el("p", {
        class: "ns-modelhub-empty",
        text: t("引擎没就绪：清单读不到（重扫照样能打 —— 签名落盘后下一发扫描就认得）"),
      }));
    }
    host.appendChild(el("div", { class: "ns-modelhub-bar" }, [
      el("span", { class: "ns-modelhub-count", text: tf("共 {0} 项", data.total) }),
      el("span", { class: "ns-modelhub-badge is-ok", text: tf("引擎认出 {0} 条", data.identified) }),
      el("span", { class: "ns-modelhub-badge is-warn", text: tf("引擎认不出 {0} 条", data.unrecognized) }),
    ]));
    host.appendChild(el("div", { class: "ns-modelhub-sec-title", text: t("引擎认出的家族（签名条数）") }));
    const chips = el("div", { class: "ns-queue-chips" });
    for (const f of data.families) {
      if (!f.verified_count) continue;
      chips.appendChild(el("span", {
        class: "ns-queue-chip",
        attrs: { title: tf("这一家 {0} 条全是签名认出来的", f.count) },
      }, [
        el("span", { text: familyShortName(f.display) || f.family }),
        el("span", { class: "ns-queue-chip-n", text: String(f.verified_count) }),
      ]));
    }
    host.appendChild(chips);
    const codes = Object.entries(data.fail_codes).sort((a, b) => b[1] - a[1]);
    host.appendChild(el("div", { class: "ns-modelhub-sec-title", text: t("认不出的码（逐条显式失败）") }));
    const list = el("div", { class: "ns-modelhub-rules" });
    for (const [code, n] of codes) {
      list.appendChild(el("div", { class: "ns-modelhub-rule-row" }, [
        el("span", { class: "ns-modelhub-rule-pat mono", text: code }),
        el("span", { class: "ns-modelhub-rule-fam", text: failCodeLabel(code) }),
        el("span", { class: "ns-modelhub-count", text: String(n) }),
      ]));
    }
    if (!codes.length) {
      list.appendChild(el("p", { class: "ns-modelhub-empty", text: t("没有认不出的签名") }));
    }
    host.appendChild(list);
    const fullBtn = el("button", {
      class: "btn btn-danger", text: t("全清签名重扫"),
      on: { click: () => void fullRescan(fullBtn) },
    }) as HTMLButtonElement;
    host.appendChild(el("div", { class: "ns-modelhub-actions" }, [
      button(t("重扫认不出的签名"), () => void rescanIn(false)),
      fullBtn,
      button(t("刷新清单"), () => reload()),
    ]));
  }





  const win = modal({ title: t("家族识别"), body: host, width: 760, storageKey: "neo_studio_modelhub_sign" });
  /** 一次开一份、关一份就摘掉（同提示词库那一发）：关窗顺手把整页重铺 —— 重扫动的是每一行的家族 */
  const reaper = new MutationObserver(() => {
    if (!win.root.classList.contains("ns-hidden")) return;
    reaper.disconnect();
    win.root.remove();
    reload();
  });
  document.body.appendChild(win.root);
  reaper.observe(win.root, { attributes: true, attributeFilter: ["class"] });
  win.open();
  paint();
}

