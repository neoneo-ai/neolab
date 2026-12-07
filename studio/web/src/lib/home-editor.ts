/**
 * home-editor.ts — 首页的原地编辑控件（DOM 那一半；形状门与落位算法在 lib/home-layout.ts）。
 *
 * 首页这一页就是编辑器：卡片上长出小控件，标题区点字直接改，顶端一条细栏管列数、标题区开关与
 * 恢复默认；每一次改动经 host.onDraft 重画首页，落盘收口在细栏右端那枚「完成」（宿主调 save）。
 *
 * 版式是数据根里的一份文件（data/configs/home_layout.json）：桌面窗口、手机页、浏览器打开同一份首页。
 */
import { el, iconBtn, textarea } from "../ui";
import { icon } from "./icons";
import { attachReorder, type DropInfo } from "./drag-reorder";
import type { Manifest, ModelLibraryRow } from "../engine";
import { libraryRows, manifestOnce, warmModelLibrary } from "./model-cache";
import { genParamChips, type GenParamChips } from "../composer";
import { CARD_ICONS, FORM_TARGETS, HOME_COLS, MAX_CUSTOM, PRESET_SUB_MAX, TARGET_LABELS,
  addPresetCard, cardFormIssue, cardShapeForTarget, commitCustomCard, heroText,
  homePlacedCards, isCustomCard, loadHomeLayout, moveCard, moveCardToSection,
  newCard, isAutoCardLabel, placedTargetValues, presetCardDetail, presetCards, removeFromHome,
  resetHomeLayout, saveHomeLayout, updateCustomCard,
} from "./home-layout";
import type { HomeCard, HomeLayoutApi, LayoutState } from "./home-layout";
import { familyDisplay, setFamilyNames } from "./home-preset";
import { EDIT_MODES } from "./edit-modes";
import { GEN_PAGES } from "./registry";
import type { GenPageId } from "./registry";
import { isEmptySeed, seedSummary } from "./gen-params";
import type { GenPreset } from "./gen-params";
import { t, tf } from "./i18n";

/** 「添加卡片」下拉里的一行候选（编辑模式那一发）。 */
export interface HomeChoice { value: string; label: string }

export interface HomeEditorHost {
  /** 版式读写走宿主注入的 api（views/home.ts 交 engine.ts 的 studio 那一份）。 */
  api: HomeLayoutApi;
  toast?: (text: string) => void;
  /** 草稿一变，宿主按这份重画首页：卡上的控件改的就是这一眼下去要落盘的排法。 */
  onDraft?: (draft: LayoutState) => void;
  /** 「编辑模式」的候选：不给就落 lib/edit-modes.ts 那张表（与编辑页的模式 chip 同源同序）。 */
  editChoices?: () => HomeChoice[];
}

export interface HomeInlineEditor {
  bar: HTMLElement;
  load: () => Promise<void>;
  save: () => Promise<LayoutState>;
  setEntry: (node: HTMLElement | null) => void;
  decorateHero: (heroEl: HTMLElement) => void;
  decorateCard: (cardEl: HTMLElement, ctx: { card: HomeCard }) => void;
  decorateGrid: (gridEl: HTMLElement, sectionId: string) => void;
  addTile: (sectionId: string) => HTMLElement;
  closeDialog: () => void;
}

export function createHomeInlineEditor(host: HomeEditorHost): HomeInlineEditor {
  const bar = el("div", { class: "ns-home-edit-bar" });
  const status = el("span", { class: "ns-home-edit-status" });

  let draft: LayoutState = { sections: [], hidden_sections: [], order: {}, hidden: [], custom: [], cols: 0, hero: {} };
  let entry: HTMLElement | null = null;      // 「完成」：编辑态由宿主交进来，落进细栏右端
  let closeCardDialog: (() => void) | null = null;   // 开着的添加 / 编辑卡片这一面：再开一面时先收掉旧的，不留两层遮罩
  const grids = new Map<HTMLElement, { section: string; epoch: number; destroy: () => void }>();
  let gridEpoch = 0;

  function render(): void {
    gridEpoch += 1;
    // 清扫排在换 DOM 之前：这一刻旧网格还挂在文档里。落位实例挂在 window 上的那批事件不跟着网格走，
    // 等 replaceChildren 把旧网格摘掉再收就只剩「放手」，监听器会一直留在页上。
    for (const [node, grid] of grids) {
      if (grid.epoch >= gridEpoch) continue;
      grids.delete(node);
      if (node.isConnected) grid.destroy();
    }
    bar.replaceChildren(...barControls(), status, ...(entry ? [entry] : []));
    host.onDraft?.(draft);
  }

  /** 细栏每次重画都接回这一枚「完成」：细栏钉在首页顶缘，入口放进它这一行才滚到哪一屏都点得着。 */
  function setEntry(node: HTMLElement | null): void {
    bar.querySelector(".ns-home-edit-entry")?.remove();
    entry = node;
    if (entry) bar.appendChild(entry);
  }

  /** 细栏：列数档位、标题区与出图按钮开关、恢复默认。板块不参与——顺序与收起读旧版式，这一版不给开关。 */
  function barControls(): HTMLElement[] {
    const items: HTMLElement[] = [el("span", { class: "ns-home-edit-tag", text: t("网格列数") })];
    for (const n of HOME_COLS) {
      items.push(el("button", {
        class: `ns-btn ns-home-edit-col${draft.cols === n ? " is-on" : ""}`,
        attrs: { type: "button", title: n ? tf("{0} 列", n) : t("跟随窗口") },
        text: n ? String(n) : t("自动"),
        on: { click: () => { draft.cols = n; render(); } },
      }));
    }
    items.push(el("button", {
      class: "ns-btn ns-home-edit-hero",
      attrs: { type: "button" },
      text: draft.hero.off ? t("显示标题区") : t("隐藏标题区"),
      on: { click: () => { draft.hero.off = !draft.hero.off; render(); } },
    }));
    items.push(el("button", {
      class: "ns-btn ns-home-edit-cta",
      attrs: { type: "button" },
      text: draft.hero.cta_off ? t("显示出图按钮") : t("收起出图按钮"),
      on: { click: () => { draft.hero.cta_off = !draft.hero.cta_off; render(); } },
    }));
    items.push(el("button", {
      class: "ns-btn ns-home-edit-reset",
      attrs: { type: "button" },
      text: t("恢复默认"),
      on: { click: () => { void resetDraft(); } },
    }));
    return items;
  }

  /** 落盘这一份草稿：成功就广播（宿主收到写回已落盘版式并退出编辑），失败抛到宿主去说——
   *  页面上这份草稿原样留着，「完成」回到可点的，不让人重排一遍。 */
  async function save(): Promise<LayoutState> {
    // 板块收起是上一版控件留下的状态：这一版不给开关，落一次盘就把这一格清干净
    draft = await saveHomeLayout(host.api, { ...draft, hidden_sections: [] }, (titles) => {
      // 交出去的卡被后端那道门收了（后端比这一版前端老、认不出这一发跳转是最常见的一发）：
      // 逐张点名说在界面上——「点了完成卡就没了」不许静默
      host.toast?.(tf("后端没收下这些卡：{0}（后端的版式门认不出这一发跳转）", titles.join("、")));
    });
    window.dispatchEvent(new CustomEvent("neo:home-layout", { detail: draft }));
    return draft;
  }

  async function resetDraft(): Promise<void> {
    const btn = bar.querySelector<HTMLButtonElement>(".ns-home-edit-reset");
    if (btn) btn.disabled = true;
    try {
      draft = await resetHomeLayout(host.api);
      render();
      window.dispatchEvent(new CustomEvent("neo:home-layout", { detail: draft }));
      host.toast?.(t("已恢复默认版式"));   // 广播之后这条细栏跟着收掉：这一句要说在界面上
    } catch (exc) {
      status.textContent = tf("恢复默认失败：{0}", exc instanceof Error ? exc.message : String(exc));
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  async function load(): Promise<void> {
    const stored = await loadHomeLayout(host.api);
    if (stored) draft = stored;
    render();
  }

  /** 标题区就地改字：大标题三段、副标题、出图按钮文案直接在这页上点字编辑，失焦写进草稿。
   *  空行不落：hero 的某一行清空等于回到注册表的默认文案。 */
  function decorateHero(heroEl: HTMLElement): void {
    for (const node of Array.from(heroEl.querySelectorAll<HTMLElement>("[data-hero-key]"))) {
      const key = node.dataset.heroKey as "title" | "accent" | "suffix" | "sub" | "cta";
      node.setAttribute("contenteditable", "plaintext-only");
      node.setAttribute("spellcheck", "false");
      node.addEventListener("blur", () => {
        const text = node.textContent?.trim() ?? "";
        if (!text || text === heroText(draft)[key]) { render(); return; }
        draft.hero[key] = text;
        render();
      });
      node.addEventListener("keydown", (e) => {
        if (e.key === "Enter") { e.preventDefault(); node.blur(); }   // 每一行都是一句话，回车就是「改完了」
      });
    }
  }

  /** 卡片上长出的控件：内置卡一枚「从首页移除」，自建卡两枚——删除与编辑。
   *  编辑打开的就是添加卡片那一面（同一副表单、同一道形状门），改的是草稿里的那一张卡：
   *  自建卡的内容是版式里的一份配置，没有第二处地方存它，也就没有「去应用页改」这一说。 */
  function decorateCard(cardEl: HTMLElement, ctx: { card: HomeCard }): void {
    const isCustom = isCustomCard(draft, ctx.card.id);
    cardEl.classList.toggle("is-custom", isCustom);
    const tools: Node[] = [];
    if (isCustom) tools.push(iconBtn("pencil", tf("编辑这张卡（{0}）", ctx.card.title),
      () => cardDialog(ctx.card.section || "create", ctx.card)));
    tools.push(iconBtn("trash", isCustom ? t("删除这张卡") : t("从首页移除这张卡"), () => removeCard(ctx.card)));
    cardEl.appendChild(el("span", { class: "ns-home-card-tools" }, tools));
  }

  /** 网格的落位手势交给 lib/drag-reorder.ts。调用方（renderHome）在网格挂上文档之后才交到这里：
   *  落点要按真实矩形算，脱离文档的元素量出来全是 0。 */
  function decorateGrid(gridEl: HTMLElement, sectionId: string): void {
    grids.get(gridEl)?.destroy();   // 同一条网格被重复装饰（同一轮重画两次）：旧实例先收掉，不留两套手势
    if (!gridEl.isConnected) return;
    grids.set(gridEl, {
      section: sectionId,
      epoch: gridEpoch,
      destroy: attachReorder(gridEl, {
        section: sectionId,
        onDrop: commitDrop,
        onStart: (id) => {
          status.textContent = isCustomCard(draft, id)
            ? "" : t("内置卡只能在本板块内排序，自建卡能搬去别的板块");
        },
        canCross: (id) => isCustomCard(draft, id),
      }),
    });
  }

  /** 落位 → 草稿：同板块按格子换位置；跨板块只认自建卡——内置卡的板块是注册表定死的，
   *  落进别的板块就退回原位并说一句。 */
  function commitDrop(info: DropInfo): void {
    if (info.fromSection !== info.toSection) {
      if (!isCustomCard(draft, info.cardId)) {
        render();
        host.toast?.(t("内置卡只能在本板块内排序：自建卡能搬去别的板块"));
        return;
      }
      moveCardToSection(draft, info.cardId, info.toSection, info.toIndex);
      render();
      return;
    }
    moveCard(draft, info.fromSection, info.fromIndex, info.toIndex);
    render();
  }

  /** 内置卡从首页移除：进 hidden，order 里那一格留着，加回来就落在原来的位置。
   *  不自动弹「添加卡片」这一面——连删几张卡时一弹一弹最碍事，这里只说一句去哪儿加回来。 */
  function removeCard(card: HomeCard): void {
    const wasCustom = isCustomCard(draft, card.id);
    removeFromHome(draft, card);
    render();
    host.toast?.(wasCustom ? t("这张卡已删除") : t("这张卡已移出首页：在「添加卡片」里加回来"));
  }

  /** 网格末尾的添加卡片占位卡：点开的是这一板块的添加卡片这一面（预设卡 + 自建卡表单）。 */
  function addTile(sectionId: string): HTMLElement {
    return el("button", {
      class: "ns-home-add-tile",
      attrs: { type: "button", title: t("这板块末尾的添加卡片：预设卡片与自建卡") },
      on: { click: () => cardDialog(sectionId) },
    }, [icon("plus", 16), el("span", { class: "ns-home-add-tile-text", text: t("添加卡片") })]);
  }

  /* ---------- 添加 / 编辑卡片这一面 ----------
   * 上半是这一板块还没在首页上的预设卡（点一下就进首页），下半是自建卡——铺的就是这张卡在首页上的
   * 样子（图标 + 标题 + 副标题），标题与副标题点字直接改，图标点一下才展开候选。
   * 跳转三种落点（FORM_TARGETS，见 lib/home-layout.ts 文件头第 2 条）：外部链接给一条地址；
   * 参数预设挑一发参数（生成页与画布节点那副共用胶囊）＋一句预填提示词，点开就是 `#/<页>?preset=<卡 id>`；
   * 编辑模式从 lib/edit-modes.ts 那张表挑一发，点开就是 `#/edit?mode=<id>`。
   * 源端的「导演配方」与「技能」两发出局：目标端没有导演页、技能页没有选中链，配出来就是点了落回首页的卡。
   * 形状门（cardShapeForTarget）按这三发填。
   * 传了 existing 就是编辑一张已有的自建卡：id 不动（order 里存的就是它），上半的预设网格收掉。
   * 两条都只改草稿：预设点一下当场生效，自建卡要「保存」才落卡，落盘收口在细栏右端那枚「完成」。
   * 板块不在这一面里——卡落在点开的那张占位卡的板块，要换板块就在这页上把卡拖过去。 */
  function cardDialog(sectionId: string, existing: HomeCard | null = null): void {
    closeCardDialog?.();   // 连开两次只留最新那一面：旧的那一面带着过时的预设清单
    // 开局就把家族表与 lite 清单揽进缓存（多半已经在手）：弹窗里的参数面板不该等这一发
    warmModelLibrary();
    const editing = Boolean(existing);
    const work: HomeCard = existing
      ? { ...existing, preset: existing.preset ? { ...existing.preset } : undefined }
      : newCard(draft.custom, sectionId);
    // 自动填只动没人碰过的部分：点字改过的标题与副标题、挑过的图标都不覆盖
    const touched = { title: false, sub: false, icon: false };
    // 旧版自动填在卡面上的那两句（「出图预设 / 出片预设」与「点开钉这套参数」）换成现口径：
    // 主标题说钉的那一家、副标题说钉的那一发参数。人点字写过的字不在这一列，一个字都不动
    if (work.target === "preset") {
      const shape = cardShapeForTarget("preset", work.value, "", work.preset ?? null, familyDisplay);
      if (isAutoCardLabel(work.title)) work.title = shape.title;
      if (isAutoCardLabel(work.sub)) work.sub = shape.sub;
    }
    if (work.target === "edit" && work.preset?.seed) {
      // 编辑卡上那句模式自带的副标题是机器写的（lib/edit-modes.ts 的 spec.sub）：
      // 卡上钉了 DiT 就换成钉的那一发，人点字写过的副标题一个字都不动
      const spec = EDIT_MODES.find((m) => m.id === String(work.value || ""));
      if (spec && work.sub === spec.sub) {
        work.sub = cardShapeForTarget("edit", work.value, "", work.preset, familyDisplay).sub;
      }
    }
    const fields = el("div", { class: "ns-home-card-dialog-fields" });
    const statusEl = el("span", { class: "ns-home-card-dialog-status" });
    const presetBox = el("div", { class: "ns-home-preset-box" });
    let targetField = targetValueField();
    let previewBox = cardPreview();
    /** 参数那一发的现值（target = "preset" 时才有）：换页重铺面板、保存时取 seed 全读这一份。 */
    let presetChips: GenParamChips | null = null;
    /** 预填提示词那一个框（target = "preset" 时才有）：落盘时从这一格取值。 */
    let promptBox: HTMLTextAreaElement | null = null;

    /** 预设区重画一次：加进首页的那一张当场从这一面消失，剩下的还在等着点。
     *  编辑一张已有的卡时这一区整块收掉——上半铺的是「往首页加」的候选，编辑要加的不是这个。 */
    function paintPresets(): void {
      presetBox.hidden = editing;
      const presets = presetCards(sectionId, draft);
      presetBox.replaceChildren(
        el("span", { class: "ns-home-preset-head", text: t("预设卡片") }),
        presets.length
          ? el("div", { class: "ns-home-preset-grid" }, presets.map(presetTile))
          : el("p", { class: "ns-home-preset-empty", text: t("这一板块的预设卡片都已在首页：先在首页删掉一张，再回到这里加回来") }),
      );
    }

    /** 一张预设卡：图标 + 标题 + 副标题，右下角那一枚是 ＋ 不是 chevron——点这里是要把它加进首页。 */
    function presetTile(card: HomeCard): HTMLElement {
      return el("button", {
        class: "ns-home-preset-card",
        attrs: { type: "button", title: tf("加到首页：{0}", card.title) },
        on: { click: () => { addPresetCard(draft, card); paintPresets(); } },
      }, [
        el("span", { class: "ns-home-card-icon" }, [icon(card.icon || "sparkles", 20)]),
        el("span", { class: "ns-home-card-text" }, [
          el("span", { class: "ns-home-card-title", text: card.title }),
          el("span", { class: "ns-home-card-sub", text: card.sub }),
        ]),
        icon("plus", 16),
      ]);
    }

    /** 按这一发跳转填形状：跳转类型或目标一变，没碰过的部分就换成那一发的标题 / 副标题 / 图标。
     *  参数预设那一发：主标题就是钉的那一家（名片），副标题就是钉的那一发参数（presetCardSub）。 */
    function autoFillShape(): void {
      const shape = cardShapeForTarget(work.target,
        work.target === "url" ? (work.url || "") : work.value,
        "", currentPreset(), familyDisplay);
      for (const key of ["title", "sub", "icon"] as const) {
        if (!touched[key]) work[key] = shape[key];
      }
      const next = cardPreview();
      fields.replaceChild(next, previewBox);
      previewBox = next;
    }

    /** 自建卡铺的就是它在首页上那张卡的样子：标题与副标题点字直接改，图标这一枚点一下才展开候选——
     *  25 枚图标常驻在这一面里，整面就压成一堆格子了。 */
    function cardPreview(): HTMLElement {
      const wrap = el("div", { class: "ns-home-form-preview" });
      const iconTile = el("button", {
        class: "ns-home-form-icon",
        attrs: { type: "button", title: t("换图标"), "data-icon": work.icon || "wand" },
        on: { click: () => wrap.classList.toggle("is-open") },
      }, [icon(work.icon || "wand", 20)]);
      const line = (cls: string, placeholder: string, value: string, limit: number, key: "title" | "sub") =>
        editableLine(cls, placeholder, value, limit, (text) => { touched[key] = true; work[key] = text; });
      // 预设卡与钉了 DiT 的编辑卡把钉着的那一发摊在副标题那一行（口径 presetCardSub），
      // 悬浮那一句是完整版（含 LoRA 文件名）
      const detail = (work.target === "preset" || work.target === "edit") && work.preset?.seed
        ? presetCardDetail(work.preset.seed, familyDisplay) : "";
      wrap.append(
        el("div", {
          class: "ns-home-card ns-home-form-card",
          attrs: detail ? { title: detail } : {},
        }, [
          iconTile,
          el("div", { class: "ns-home-card-text" }, [
            line("ns-home-card-title", t("写一个名字"), work.title, 40, "title"),
            line("ns-home-card-sub", t("写一句副标题"), work.sub, PRESET_SUB_MAX, "sub"),
          ]),
        ]),
        iconGrid(CARD_ICONS, work.icon, (name) => {
          touched.icon = true;
          work.icon = name;
          iconTile.dataset.icon = name;
          iconTile.replaceChildren(icon(name, 20));
          wrap.classList.remove("is-open");   // 挑完就收起：这一面回到一张卡的样子
        }),
      );
      return wrap;
    }

    /** 这一发目标在首页上是不是已经有了：去重口径在 lib/home-layout.ts 的 placedTargetValues。
     *  读的是**首页上真出现的那一叠**（homePlacedCards）+ 草稿里的自建卡：整张卡表拿去判，
     *  默认不上首页的卡也算「已排」——应用下拉就被内置卡表占满，清单应用一行都不出来。 */
    function placedTargets(target: string): Set<string> {
      return placedTargetValues([...homePlacedCards(draft), ...draft.custom], target);
    }

    /** 这一面当前挑的预设（副标题摘要、保存门与落盘全读这一份）：面板还没铺出来时读版式里存的那一发。
     *  编辑模式卡的那一发只钉 DiT（家族这一格，编辑页的模型面板吃得下）——存成同一形状的 preset，
     *  首页卡面与深链全走预设卡那一条现成的路，不养第二份形状。 */
    function currentPreset(): GenPreset | null {
      if (work.target === "edit") {
        const seed = work.preset?.seed;
        return seed && !isEmptySeed(seed) ? { page: "image", seed, prompt: "" } : null;
      }
      if (work.target !== "preset") return null;
      return {
        page: work.value === "video" ? "video" : "image",
        seed: presetChips ? presetChips.values() : (work.preset?.seed ?? {}),
        prompt: promptBox ? promptBox.value.trim() : (work.preset?.prompt ?? ""),
      };
    }

    /** 参数预设那一发（target = "preset"）：落点页 + 参数面板 + 预填提示词。
     *  参数面板就是出图页 / 出片页与画布生成节点那一件（composer.genParamChips）——家族出厂步数、
     *  CFG 区间、采样核 / 调度器档、尺寸档、DiT 档与 LoRA 全在那一件里按家族铺，这一面不写第二份控件；
     *  存下来的就是 chips.values() 那一份（画布节点 metadata.params 同一形状，生成页原样吃得下）。
     *  引擎没起来铺不出面板：这一面明说一句，保存门（cardFormIssue）跟着拦下空预设。
     *  这里不判「本机跑不跑得起这一发」——那一家庭在不在盘上由生成页落地那一刻说（caps.py 那一张表），
     *  这一面只管把人钉的那一发存进版式：卡是用户的配置，界面不许替他收走。 */
    function presetField(): HTMLElement {
      const page: GenPageId = work.value === "video" ? "video" : "image";
      work.value = page;
      // 提示词框本体住在 promptField 那一格收起的外壳里：落盘取值始终读这一格（currentPreset），
      // 收起与展开只动它占不占这一面的高度
      const promptEl = textarea(work.preset?.prompt ?? "", 3);
      promptEl.classList.add("ns-home-preset-prompt");
      let promptWrap: HTMLElement | null = null;
      promptEl.addEventListener("input", () => {
        promptWrap?.classList.toggle("is-filled", Boolean(promptEl.value.trim()));
        paintPresetSummary();
      });
      promptBox = promptEl;
      const paramBox = el("div", { class: "ns-home-preset-params" },
        [el("p", { class: "ns-home-preset-note", text: t("读取模型家族与 LoRA 清单中…") })]);
      const summaryEl = el("span", { class: "ns-home-preset-summary" });

      /** 参数一变就重算这一行摘要与卡面预览：主标题（钉的那一家）与副标题（钉的那一发参数）
       *  全是这一发的函数，跟着走；没人点字改过的那几行才跟。 */
      function paintPresetSummary(): void {
        const seed = presetChips?.values() ?? work.preset?.seed;
        const summary = seedSummary(seed);
        summaryEl.textContent = summary ? tf("已挑：{0}", summary) : t("还没挑参数");
        const shape = cardShapeForTarget("preset", work.value, "", currentPreset(), familyDisplay);
        for (const key of ["title", "sub"] as const) {
          if (touched[key]) continue;
          work[key] = shape[key];
          const line = previewBox.querySelector<HTMLElement>(`.ns-home-card-${key}`);
          if (line) line.textContent = shape[key];
        }
        const tip = previewBox.querySelector<HTMLElement>(".ns-home-form-card");
        if (tip) tip.title = presetCardDetail(seed, familyDisplay);
      }

      /** 换落点页 / 拿到家族表就重铺面板：家族不在这一页吃得下的那一叠里就落第一颗。
       *  清单（rows）交进面板时**给在飞的那一发**：家族 / 尺寸 / 参数只吃 manifest，开局就铺得出，
       *  LoRA 与角色候选一到就补上 —— 扫一发模型清单要几秒，等它到手才铺面板就是「读取中…」干等。 */
      function rebuildPanel(m: Manifest, rows: ModelLibraryRow[] | Promise<ModelLibraryRow[]> | null): void {
        presetChips?.dispose();
        presetChips = null;
        const fams = familiesOf(m, page);
        if (!fams.length) {
          paramBox.replaceChildren(el("p", {
            class: "ns-home-preset-note", text: t("本机没有能吃这一发的家族：换一页，或等引擎装配完"),
          }));
          paintPresetSummary();
          return;
        }
        presetChips = genParamChips({
          kind: page,
          families: fams,
          manifest: m,
          seed: work.preset?.seed,
          modelRows: rows === null ? undefined : (rows instanceof Promise ? rows : rows ?? []),
          title: t("生成家族 + 各角色权重 + LoRA（这张卡只存你钉过的那几格）"),
          onChanged: paintPresetSummary,
          onLoaded: paintPresetSummary,
        });
        paramBox.replaceChildren(
          presetChips.chips.model,
          presetChips.chips.size,
          ...(presetChips.chips.duration ? [presetChips.chips.duration] : []),
          presetChips.chips.param,
        );
        presetChips.applyFamily();
        paintPresetSummary();
      }

      void manifestNames().then((m) => {
        if (!m) {
          paramBox.replaceChildren(el("p", {
            class: "ns-home-preset-note", text: t("引擎没起来：读不到模型家族，挑不出一发参数"),
          }));
          paintPresetSummary();
          return;
        }
        // 面板先开（只吃 manifest），清单在飞：LoRA 候选一到就补，扫不动也不空等
        if (fields.isConnected) rebuildPanel(m, libraryRows(true).catch(() => []));
      });

      /** 预填提示词是可选的一格，默认收起：这一张卡的本意是钉参数，多数人不需要写这一句。
       *  框本体一直挂着——currentPreset() 现值随时读得到，收起只是不占这一面的高度；
       *  写过字就摊开并点亮标题，免得人猜这一发存没存。 */
      function promptField(): HTMLElement {
        const body = el("div", { class: "ns-home-preset-prompt-body" }, [promptEl]);
        body.hidden = true;
        const wrap = el("div", { class: "ns-home-preset-prompt-field" }, [
          el("button", {
            class: "ns-home-preset-prompt-head",
            attrs: { type: "button", title: t("可选：点开这张卡时把这一句铺进提示词框") },
            on: {
              click: () => {
                body.hidden = !body.hidden;
                wrap.classList.toggle("is-open", !body.hidden);
                if (!body.hidden) promptEl.focus();
              },
            },
          }, [
            el("span", { class: "ns-home-preset-prompt-label", text: t("预填提示词（可选）") }),
            icon("chevron", 14),
          ]),
          body,
        ]);
        promptWrap = wrap;
        if (promptEl.value.trim()) {
          wrap.classList.add("is-open", "is-filled");
          body.hidden = false;
        }
        return wrap;
      }

      return el("div", { class: "ns-home-preset-field" }, [
        inlineRadio(t("打开哪一页"), GEN_PAGES.map((p) => [p, p === "video" ? t("出片页") : t("出图页")] as [string, string]),
          page, (v) => {
            // 换页 = 换一副参数面板：先把旧页那一发收进卡（面板此刻还是旧页那一副，落点页也还是旧页），
            // 再换落点重铺——不留一行「出图页的家族钉在出片页上」的假预设
            work.preset = currentPreset() ?? undefined;
            work.value = v;
            void manifestNames().then((mm) => {
              if (mm && fields.isConnected) rebuildPanel(mm, libraryRows(true).catch(() => []));
            });
            autoFillShape();
          }),
        paramBox,
        summaryEl,
        promptField(),
      ]);
    }

    const CHOICE_LABELS: Record<string, string> = {
      edit: t("要打开的编辑模式"),
    };
    /** 下拉一颗候选都没有时铺的那一行（选不中，只说为什么）：去重吃光与表里没东西是两回事。 */
    const NO_CHOICE_LABELS: Record<string, string> = {
      edit: t("编辑模式表里没有可排的那几发"),
    };

    /** 候选从宿主来；编辑模式吃 lib/edit-modes.ts 那张表（与编辑页的模式 chip 同源同序：
     *  少一发就是首页少一张直达卡）。同步的——不空等网络。 */
    function loadChoices(target: string): HomeChoice[] {
      if (target === "edit") {
        return host.editChoices?.()
          ?? EDIT_MODES.filter((spec) => spec.id !== "normal")
            .map((spec) => ({ value: spec.id, label: spec.label }));
      }
      return [];
    }

    /** 下拉那一发（编辑模式）：没有「不指定」这一行——一张不指向任何落点的卡
     *  点了只会落回首页，保存门（cardFormIssue）当场就把这句说出来。
     *  版式里存着的旧目标（认不出的模式名）照给一行，不静默丢。 */
    function selectValueField(target: string): HTMLElement {
      const label = CHOICE_LABELS[target] || t("跳转目标");
      const sel = el("select", {
        class: "ns-home-f-input",
        attrs: { "aria-label": label },
      }) as HTMLSelectElement;
      const paint = (rows: HomeChoice[]) => {
        if (!sel.isConnected) return;
        const taken = placedTargets(target);
        const choices = (rows || []).filter((row) => row.value && !taken.has(row.value));
        const keep = work.value && !choices.some((row) => row.value === work.value)
          ? [{ value: work.value, label: tf("{0}（版式里的旧目标）", work.value) }] : [];
        const list = [...keep, ...choices];
        // 一颗候选都没有就把「为什么没有」铺在这一行（灰的、选不中）：模式表里没东西与
        // 「首页上已经排满」是两回事，不能让下拉静默空着等人猜
        const options = list.length
          ? list.map((row) => el("option", { text: row.label, attrs: { value: row.value } }))
          : [el("option", {
            text: NO_CHOICE_LABELS[target] || t("这一发没有可挑的落点"),
            attrs: { value: "", disabled: "true" },
          })];
        sel.replaceChildren(...options);
        sel.value = work.value || (list[0]?.value ?? "");
        work.value = sel.value;
        autoFillShape();
      };
      paint(loadChoices(target));
      sel.addEventListener("change", () => { work.value = sel.value; autoFillShape(); });
      return el("label", { class: "ns-home-f-field" }, [
        el("span", { class: "ns-home-f-label", text: label }),
        sel,
      ]);
    }

    /** 编辑模式卡上钉的那一枚 DiT（可不钉）：编辑页的模型面板吃得下家族这一格，步数 / 尺寸 / LoRA
     *  那些格编辑页没有对应的控件，卡上就不产它们。候选 = manifest 里出图页吃得下的那一叠家族
     *  （与编辑页同一份 familiesOf 口径，名片吃家族名）。引擎没起来就铺一行「读不到家族表」，
     *  选不中——不空着一行让人猜。
     *  版式里存着的旧值（这一家不在这一页的候选里了）照给一行，不静默丢。 */
    function editFamilyField(): HTMLElement {
      const pinned = String(work.preset?.seed?.family || "");
      const sel = el("select", {
        class: "ns-home-f-input",
        attrs: { "aria-label": t("钉一枚 DiT（可不钉）") },
      }) as HTMLSelectElement;
      const paint = (rows: string[], note: string) => {
        if (!sel.isConnected) return;
        const keep = pinned && !rows.includes(pinned) ? [pinned] : [];
        const options = rows.length || keep.length
          ? [...keep, ...rows].map((f) => el("option", { text: familyDisplay(f), attrs: { value: f } }))
          : [el("option", { text: note, attrs: { value: "", disabled: "true" } })];
        sel.replaceChildren(
          el("option", { text: t("不钉（跟着编辑页现挑的）"), attrs: { value: "" } }),
          ...options,
        );
        sel.value = pinned || "";
        work.preset = sel.value ? { page: "image", seed: { family: sel.value } } : undefined;
        autoFillShape();
      };
      paint([], t("读取模型家族清单中…"));
      sel.addEventListener("change", () => {
        work.preset = sel.value ? { page: "image", seed: { family: sel.value } } : undefined;
        autoFillShape();
      });
      void manifestNames().then((m) => {
        if (!sel.isConnected) return;
        paint(m ? familiesOf(m, "image") : [], t("引擎没起来：读不到模型家族"));
      });
      return el("label", { class: "ns-home-f-field" }, [
        el("span", { class: "ns-home-f-label", text: t("钉一枚 DiT") }),
        sel,
      ]);
    }

    function targetValueField(): HTMLElement {
      if (work.target === "url") {
        return inlineField(t("链接地址"), work.url || "", (v) => { work.url = v.trim(); autoFillShape(); }, "https://…");
      }
      if (work.target === "preset") return presetField();
      return el("div", { class: "ns-home-edit-target" }, [selectValueField(work.target), editFamilyField()]);
    }

    function close(): void {
      overlay.remove();
      document.removeEventListener("keydown", onKey, true);
      // 参数面板浮在 body 上（家族/尺寸/参数那颗 chip 的浮层），这一面收了它们得跟着收
      presetChips?.dispose();
      presetChips = null;
      promptBox = null;
      if (closeCardDialog === close) closeCardDialog = null;
    }

    function onKey(e: KeyboardEvent): void {
      if (e.key === "Escape") { e.stopPropagation(); close(); }   // Esc 只关这一张弹窗，不顺手退出整页编辑
    }

    function commit(): void {
      // 自建卡的上限由后端守住（home_layout.py 的 _MAX_CUSTOM）：到顶就在这颗钮上说出来，不让人存下一张被丢掉
      if (!editing && draft.custom.length >= MAX_CUSTOM) {
        statusEl.textContent = tf("自建卡最多 {0} 张，先删一张", MAX_CUSTOM);
        return;
      }
      if (work.target === "preset") {
        const preset = currentPreset();
        // 空预设不收：一张「只是开生成页」的卡不配占一格首页，出图页的出厂档就是它的样子。
        // 这一句说在钮边上，不让人在首页上留一张点了什么参数都不会变的卡（后端 _preset() 同一条门）
        if (!preset || isEmptySeed(preset.seed)) {
          statusEl.textContent = t("至少挑一个家族、一枚权重或一颗 LoRA");
          return;
        }
        work.preset = preset;
      } else if (work.target === "edit") {
        // 编辑卡只钉 DiT 那一格（editFamilyField 直接写进 work.preset）：没钉就把这一格清干净，
        // 版式里不留一格没人吃的参数
        work.preset = work.preset && !isEmptySeed(work.preset.seed) ? work.preset : undefined;
      } else {
        work.preset = undefined;   // 换过跳转类型就把预设清干净：版式里不留一格没人吃的参数
      }
      const issue = cardFormIssue(work);
      if (issue) { statusEl.textContent = issue; return; }
      if (editing) updateCustomCard(draft, work);
      else commitCustomCard(draft, work);
      close();
      render();
      host.toast?.(editing ? tf("已更新卡片「{0}」：点「完成」落版式", work.title) : tf("已加上卡片「{0}」：点「完成」落版式", work.title));
    }

    const typeRadios = inlineRadio(t("跳转类型"), FORM_TARGETS.map((k) => [k, TARGET_LABELS[k] ?? k]),
      work.target, (v) => {
        work.target = v as typeof work.target;
        work.value = "";
        work.url = "";
        // 换跳转类型 = 换一具落点：前一发的预设与外链都不跟着过去（面板浮层也一起收）
        presetChips?.dispose();
        presetChips = null;
        promptBox = null;
        work.preset = undefined;
        const next = targetValueField();
        fields.replaceChild(next, targetField);
        targetField = next;
        autoFillShape();
      });
    fields.append(previewBox, typeRadios, targetField);
    autoFillShape();   // 开局按这一发的落点填好这一张卡，省掉九成空格
    paintPresets();

    const overlay = el("div", {
      class: "ns-libmodal ns-home-card-dialog",
      attrs: { role: "dialog", "aria-modal": "true" },
    }, [
      el("div", { class: "ns-libmodal-box" }, [
        el("div", { class: "ns-libmodal-titlebar" }, [
          el("span", { class: "ns-libmodal-title", text: editing ? tf("编辑卡片「{0}」", work.title) : t("添加卡片") }),
          el("button", {
            class: "ns-libmodal-btn ns-libmodal-close",
            attrs: { type: "button", title: t("关闭（Esc）") },
            on: { click: () => close() },
          }, [icon("cross", 14)]),
        ]),
        el("div", { class: "ns-home-card-dialog-body" }, [
          presetBox,
          el("span", { class: "ns-home-form-head", text: editing ? t("卡片内容") : t("自建卡片") }),
          fields,
        ]),
        el("div", { class: "ns-home-card-dialog-foot" }, [
          statusEl,
          el("button", { class: "ns-btn btn-primary ns-home-card-dialog-save", attrs: { type: "button" }, text: t("保存"), on: { click: () => commit() } }),
          el("button", { class: "ns-btn ns-home-card-dialog-cancel", attrs: { type: "button" }, text: t("取消"), on: { click: () => close() } }),
        ]),
      ]),
    ]);
    overlay.addEventListener("pointerdown", (e) => { if (e.target === overlay) close(); });
    document.addEventListener("keydown", onKey, true);
    document.body.appendChild(overlay);
    closeCardDialog = close;
  }

  render();
  return {
    bar, load, save, setEntry, decorateHero, decorateCard, decorateGrid, addTile,
    closeDialog: () => { closeCardDialog?.(); },   // 退出编辑态收掉这一面：它浮在页上，切了页还留着就是块遮罩
  };
}

/* ---------- 参数预设面板的共用件（弹窗里那一副胶囊的原料） ---------- */

/** 家族表 + 名片：读一份 manifest（`lib/model-cache` 的共用缓存，并发开弹窗只打一发），
 *  顺手把家族名片灌进名片表（卡面那一行参数标签要说「钉的是哪一家」，不是内核签名）。
 *  读不到（引擎没起）不缓存死 —— 缓存件自己撤掉那一发，下次开这一面重读。 */
function manifestNames(): Promise<Manifest | null> {
  const job = manifestOnce();
  void job.then((m) => { if (m) setFamilyNames(m); });
  return job;
}

/** 这一页吃得下的家族：出图页只收带 t2i 的（与 views/image.ts 同一条门），出片页只收 media=video 的。
 *  家族表由 manifest 给，这一面不写家族名。 */
function familiesOf(m: Manifest, page: GenPageId): string[] {
  return Object.keys(m.families).filter((id) =>
    m.media[id] === page && (page !== "image" || m.capabilities[id]?.t2i === true));
}

/* ---------- 弹窗里的三枚控件 ---------- */

function inlineField(label: string, value: string, onChange: (v: string) => void, placeholder: string): HTMLElement {
  const input = el("input", {
    class: "ns-home-f-input",
    attrs: { type: "text", value: value ?? "", placeholder: placeholder ?? "" },
  }) as HTMLInputElement;
  input.addEventListener("change", () => onChange(input.value));
  return el("label", { class: "ns-home-f-field" }, [
    el("span", { class: "ns-home-f-label", text: label }),
    input,
  ]);
}

/** 跳转类型铺成一排 radio：几种落点一眼看全，选中的那颗圆点点实。排进下拉时换一次类型要点两下，
 *  另外两种落点长成什么样还得先选上才看得见。 */
function inlineRadio(
  label: string,
  options: [string, string][],
  value: string,
  onChange: (v: string) => void,
): HTMLElement {
  const box = el("div", { class: "ns-home-f-radios", attrs: { role: "radiogroup" } });
  let current = value;
  const paint = () => {
    for (const node of Array.from(box.children) as HTMLElement[]) {
      const on = node.dataset.value === current;
      node.classList.toggle("is-on", on);
      node.setAttribute("aria-checked", on ? "true" : "false");
    }
  };
  for (const [v, text] of options) {
    box.appendChild(el("button", {
      class: "ns-home-f-radio",
      attrs: { type: "button", role: "radio", "data-value": v },
      on: { click: () => { current = v; paint(); onChange(v); } },
    }, [el("span", { class: "ns-home-f-radio-dot" }), el("span", { class: "ns-home-f-radio-text", text })]));
  }
  paint();
  return el("div", { class: "ns-home-f-field ns-home-f-radios-field" }, [
    el("span", { class: "ns-home-f-label", text: label }),
    box,
  ]);
}

/** 图标候选铺成一块板，收在卡片预览手里：默认不露，点卡上那枚图标才展开。
 *  图标名是给写版式的人看的标识，拿它当选择面等于让用户在「pencil / maximize」里自己认图形。 */
function iconGrid(names: string[], value: string, onPick: (name: string) => void): HTMLElement {
  const box = el("div", { class: "ns-home-f-icons ns-home-form-icons" });
  let current = value;
  const paint = () => {
    for (const node of Array.from(box.children) as HTMLElement[]) {
      const on = node.dataset.icon === current;
      node.classList.toggle("is-on", on);
      node.setAttribute("aria-pressed", on ? "true" : "false");
    }
  };
  for (const name of names) {
    box.appendChild(el("button", {
      class: "ns-home-icon-swatch",
      attrs: { type: "button", title: name, "data-icon": name },
      on: { click: () => { current = name; paint(); onPick(name); } },
    }, [icon(name, 18)]));
  }
  paint();
  return box;
}

/** 就地改一行字：点字直接改，失焦落进这张卡——首页标题区那五行就是这一套。
 *  落回来的永远是清洗后的那一行：越界的字当场收掉，不让人打完 60 个字才发现只留 40 个。 */
function editableLine(
  className: string,
  placeholder: string,
  value: string,
  limit: number,
  onCommit: (text: string) => void,
): HTMLElement {
  const node = el("span", {
    class: className,
    text: value ?? "",
    attrs: { "data-placeholder": placeholder },
  });
  node.setAttribute("contenteditable", "plaintext-only");
  node.setAttribute("spellcheck", "false");
  node.addEventListener("blur", () => {
    const text = (node.textContent ?? "").replace(/\s+/g, " ").trim().slice(0, limit);
    node.textContent = text;
    onCommit(text);
  });
  node.addEventListener("keydown", (e) => {
    if (e.key === "Enter") { e.preventDefault(); node.blur(); }   // 一行就是一句话，回车就是「改完了」
  });
  return node;
}



