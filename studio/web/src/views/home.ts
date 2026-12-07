/**
 * 首页：意图卡片页 —— 大字标题 + 板块卡片，点卡直达对应页；右上角入口把这一页切进原地编辑。
 *
 * 卡表、板块表与版式形状在 lib/home-layout.ts，「这一张卡落哪一屏」认的是 lib/registry.ts 里那一名页；
 * 编辑态长在这份 DOM 上：每张卡长出一枚删除，板块末尾一枚「添加卡片」开预设卡与自建卡表单，标题区直接
 * 点字改，细栏只管列数与开关；落盘在细栏右端那枚「完成」。
 *
 * 版式是数据根里的一份文件（data/configs/home_layout.json）：桌面窗口、手机页、浏览器打开同一份首页。
 * 引擎健康与能力矩阵不在这一页（M8 之前这里就是那两块面板）——首页说的是「我要做什么」，能力矩阵说的是
 * 「这台机器能做什么」，后者搬到设置页去。
 */
import { engine, studio } from "../engine";
import { el, toast } from "../ui";
import { icon } from "../lib/icons";
import { openExternalUrl } from "../lib/shell";
import { createHomeInlineEditor } from "../lib/home-editor";
import type { HomeInlineEditor } from "../lib/home-editor";
import {
  HOME_SECTIONS, TARGET_LABELS, cardLanding, heroText, isAutoCardLabel, isAutoCardSub, layoutSections,
  loadHomeLayout, normalizeLayout, presetCardDetail, presetCardSub, presetFamilyName,
  sectionOrder, visibleCards,
} from "../lib/home-layout";
import type { HomeCard, HomeSection, LayoutState } from "../lib/home-layout";
import { familyDisplay, loadFamilyNames } from "../lib/home-preset";
import { warmModelLibrary } from "../lib/model-cache";
import { isEmptySeed } from "../lib/gen-params";
import { t, tf } from "../lib/i18n";

const QUICK_LEAVE_MS = 260;   // 指针从「首页」那一格跨进面板这几像素的宽限：不留宽限就是跨一步闪收
const QUICK_EDGE = 8;         // 面板夹进窗口的边距，与 styles.css 的 8px 同一份常量
const QUICK_GAP = 10;         // 面板顶沿离顶栏底沿的间距：页签自己的矩形只到那一格，贴着它画就是把面板压在页签那一行上
const QUICK_COLS = 2;         // 面板固定两列：列数随窗口高度起落就是在宽窗口里拉出一条伸出屏外的长条
const QUICK_MIN_H = 120;      // 面板封顶的最小高：窗口矮到顶沿以下放不下时也不把这块控件压成零高
// 「资源」整块不进这一列：设置在顶栏右端那枚齿轮、素材库在编辑页的素材方块里都有直达，
// 快捷入口只留创作与编辑那两板块的路（首页本身照旧铺这三块）
const QUICK_SKIP_SECTIONS = ["material"];

let homeViewEl: HTMLElement | null = null;
let homeLayout: LayoutState = normalizeLayout({});   // 首页按这一份画：编辑期间是草稿，平时是已落盘的版式
let homeStored: LayoutState = homeLayout;            // 已落盘的版式：退出编辑落回它，页面上未保存的草稿不留
let homeEditing = false;
let homeSaving = false;                              // 「完成」在飞的这一发：不让人连点成两次 POST
let homeEditor: HomeInlineEditor | null = null;
let quickEl: HTMLElement | null = null;
let quickPanel: HTMLElement | null = null;
let quickTimer: number | null = null;
let wired = false;                                   // 切页 / 版式广播的监听只装一次：buildHome 会被反复调用

export async function renderHome(host: HTMLElement): Promise<void> {
  homeViewEl = host;
  host.classList.add("ns-home");
  if (!homeEditor) {
    homeEditor = createHomeInlineEditor({
      api: studio,
      toast,
      onDraft: (draft) => { if (!homeEditing) return; homeLayout = draft; paint(); },
    });
  }
  if (!wired) {
    wired = true;
    document.addEventListener("keydown", (e) => {
      // Esc 弃草稿退出：落盘只有「完成」这一条路，切页也一样丢草稿
      if (e.key === "Escape" && homeEditing) stopHomeEdit();
    });
    window.addEventListener("neo:page-leave", () => {
      closeQuick();
      stopHomeEdit();   // 切页丢草稿：未保存的排法不能跟着人到别的页上去
    });
    window.addEventListener("neo:home-layout", (e) => {
      // 保存与恢复默认交回来的就是已落盘的版式：编辑态到此结束
      homeLayout = normalizeLayout((e as CustomEvent<unknown>).detail);
      homeStored = homeLayout;
      homeEditing = false;
      paint();
    });
  }
  paint();
  // 启动读一次版式（不挡启动链：先出默认版式，版式到了再重画）
  void loadHomeLayout(studio).then((stored) => {
    if (!stored) return;   // 后端读不到（服务没起 / 路由不存在）：首页停在注册表默认版式
    homeStored = stored;
    if (homeEditing) return;   // 编辑期间晚到的这一份读回不能盖掉页面上那份草稿
    homeLayout = stored;
    paint();
  });
  // 家族名片（预设卡的参数标签行要说「钉的是哪一家」，卡上的家族 id 是内核签名）：
  // 读到了重画一次卡面，读不到标签行就落 id —— 首页出画不等这一发
  void loadFamilyNames(engine).then(() => paint());
}

function startHomeEdit(): void {
  if (homeEditing) return;
  // 进编辑态就预热家族表与 lite 清单：点开卡片弹窗那一下不该等第一发扫描
  warmModelLibrary();
  homeStored = homeLayout;
  homeEditing = true;
  paint();
  void homeEditor?.load();
}

function stopHomeEdit(): void {
  if (!homeEditing) return;
  homeEditing = false;
  homeEditor?.closeDialog();   // 添加卡片这一面浮在页上：退出编辑态不能留一块遮罩
  homeLayout = homeStored;
  paint();
}

/** 「完成」= 保存版式并退出：保存收口在这枚入口上，细栏不再管落盘。
 *  保存没成就留在编辑态——页面上这份草稿不能随着一次失败的 POST 消失。 */
async function finishHomeEdit(): Promise<void> {
  if (homeSaving) return;
  homeSaving = true;
  paint();
  try {
    await homeEditor?.save();
    toast(t("已保存：桌面窗口、手机页与浏览器的首页同步生效"));
  } catch (exc) {
    toast(tf("保存失败：{0}", exc instanceof Error ? exc.message : String(exc)));
  } finally {
    homeSaving = false;
    paint();
  }
}

function paint(): void {
  const host = homeViewEl;
  if (!host || !homeEditor) return;   // 首页还没建：renderHome 建的时候直接按当前版式铺
  const kids: Node[] = [];
  if (homeEditing) kids.push(homeEditor.bar);
  if (homeEditing || !homeLayout.hero.off) {
    const hero = homeHeroEl();
    if (homeEditing) homeEditor.decorateHero(hero);   // 编辑态连收起的标题区一起出：不出就点不回来
    kids.push(hero);
  }
  const blocks: Node[] = [];
  for (const section of homeSections()) {
    const part = homeSectionBlock(section);
    if (part) blocks.push(...part);
  }
  kids.push(el("div", { class: "ns-home-inner" }, blocks.length ? blocks : [
    el("p", { class: "ns-home-empty", text: t("首页卡片已全部移除，在「编辑首页」的添加卡片里加回来。") }),
  ]));
  const entry = el("button", {
    class: "ns-btn ns-home-edit-entry",
    attrs: {
      type: "button",
      title: homeEditing
        ? t("完成首页编辑：保存版式并退出")
        : t("编辑首页：卡片顺序、删除与添加卡片、标题区文案、网格列数"),
    },
    on: { click: () => { void (homeEditing ? finishHomeEdit() : startHomeEdit()); } },
  }, [
    icon(homeEditing ? "save" : "gear", 14),
    el("span", { text: homeEditing ? t("完成") : t("编辑首页") }),
  ]) as HTMLButtonElement;
  entry.disabled = homeSaving;
  // 编辑态的「完成」交进细栏右端：细栏钉在首页顶缘，滚到哪一屏都点得着完成；
  // 浏览态入口自己站在首页右上角，跟着页面滚
  if (homeEditing) homeEditor.setEntry(entry);
  else kids.push(entry);
  host.replaceChildren(...kids);
  host.classList.toggle("ns-home-editing", homeEditing);
  // 落位手势要交在已挂载的网格上：落点按真实矩形算，脱离文档的元素量出来全是 0。
  // replaceChildren 之后元素才在文档里。
  if (homeEditing) {
    for (const grid of Array.from(host.querySelectorAll<HTMLElement>(".ns-home-grid"))) {
      homeEditor.decorateGrid(grid, grid.dataset.section || "");
    }
  }
}

/* ====== 板块 / 标题区 / 网格 / 卡片 ====== */

/** 旧版式里收起的板块在编辑态连卡一起铺回来：这一版不给板块收起开关，收起状态在「完成」落盘时被清成展开。 */
function homeSections(): HomeSection[] {
  const ids = homeEditing ? sectionOrder(homeLayout) : layoutSections(homeLayout).map((s) => s.id);
  return ids
    .map((id) => HOME_SECTIONS.find((s) => s.id === id))
    .filter((s): s is HomeSection => Boolean(s));
}

function homeSectionBlock(section: HomeSection): Node[] | null {
  const off = homeLayout.hidden_sections.includes(section.id);
  // 编辑态铺的也是这一叠：移出首页的卡在添加卡片弹窗里等着
  const cards = visibleCards(section.id, homeLayout);
  if (!homeEditing && (off || !cards.length)) return null;   // 收起的板块与没有卡的板块整块不出，不留空标题
  const title = el("h2", { class: `ns-home-section${off ? " is-off" : ""}` }, [el("span", { text: section.label })]);
  if (off) title.appendChild(el("span", { class: "ns-home-off-tag", text: t("已收起") }));
  return [title, homeGrid(cards, section.id)];
}

function homeHeroEl(): HTMLElement {
  const hero = heroText(homeLayout);
  const off = homeLayout.hero.off;
  const kids: Node[] = [
    el("h1", {}, [
      el("span", { text: hero.title, attrs: { "data-hero-key": "title" } }),
      el("span", { class: "ns-home-accent", text: hero.accent, attrs: { "data-hero-key": "accent" } }),
      el("span", { text: hero.suffix, attrs: { "data-hero-key": "suffix" } }),
    ]),
    el("p", { text: hero.sub, attrs: { "data-hero-key": "sub" } }),
  ];
  if (homeEditing || !homeLayout.hero.cta_off) {
    kids.push(el("button", {
      class: "ns-home-cta",
      attrs: { type: "button", "data-hero-key": "cta" },
      text: hero.cta,
      on: { click: () => { if (!homeEditing) location.hash = "/image"; } },
    }));
  }
  return el("div", { class: `ns-home-hero${off ? " is-off" : ""}` }, kids);
}

function homeGrid(cards: HomeCard[], sectionId: string): HTMLElement {
  const grid = el("div", { class: "ns-home-grid", attrs: { "data-section": sectionId } });
  cards.forEach((card) => { grid.appendChild(homeCard(card)); });
  if (homeEditing && homeEditor) grid.appendChild(homeEditor.addTile(sectionId));
  // 落位手势不在这里交：这一会儿网格还没挂上文档，paint 挂载完再交（见 paint 末尾）
  if (homeLayout.cols) grid.style.setProperty("--ns-home-cols", String(homeLayout.cols));
  return grid;
}

/** 一张卡在界面上说的那三样（主标题 / 副标题 / 悬浮那一句）：
 *  参数预设卡——主标题 = 钉的那一家，副标题 = 钉的那一发参数（家族上了标题就不在副标题里重复一遍），
 *  钉住了什么就要说什么：DiT 模型文件名、LoRA 颗数都在这行里，只铺 seed 里真存着的键；
 *  编辑模式卡钉了 DiT（`preset.seed.family`）——主标题保持那张台的名字，副标题说开这一发用的是哪一家，
 *  一排「打开剪辑台」的卡全靠这一格分脸；没钉参数就交 null，卡上存着的那两行字照原样显示。
 *  旧版式里那两句机器写的「出图预设 / 出片预设」「点开钉这套参数」与旧口径的那一行参数标签
 *  在这里换成现口径显示（钉住的 DiT 模型名由此写上面）——版式里存着的字不动（人是编辑那张卡才落盘），
 *  人点字写过的字照原样显示。首页卡与悬浮快速入口共用这一份：两处必须是同一张脸。口径全在 lib/home-layout.ts。 */
function cardFace(card: HomeCard, displayOf: (fam: string) => string): { title: string; sub: string; detail: string } | null {
  const seed = card.preset?.seed;
  // 版式里存着的副标题是机器写的标签行（旧口径、模式说明）才按现口径重铺；人点字写过的一字不动
  const autoSub = isAutoCardLabel(card.sub) || isAutoCardSub(card.sub);
  if (card.target === "preset") {
    const famName = presetFamilyName(seed, displayOf);
    const title = famName && isAutoCardLabel(card.title) ? famName : card.title;
    const sub = presetCardSub(seed, displayOf, title !== famName);
    return {
      title,
      sub: (autoSub && sub) || card.sub,
      detail: presetCardDetail(seed, displayOf),
    };
  }
  if (card.target === "edit" && seed && !isEmptySeed(seed)) {
    const sub = presetCardSub(seed, displayOf, true);
    return {
      title: card.title,
      sub: (autoSub && sub) || card.sub,
      detail: presetCardDetail(seed, displayOf),
    };
  }
  return null;
}

function homeCard(card: HomeCard): HTMLElement {
  // 编辑期间这张卡上的控件改的是草稿：卡面本身不跳屏——跳到别的页，页面上这份未保存的草稿就没了
  // data-card-id 是给落位手势认卡用的：影子与落点都按这张卡的 id 找位置
  // 参数预设卡的脸就是钉的那一套（见 presetFace）；悬浮那一句是完整版，含副标题为了一行收掉的尺寸与 LoRA 文件名
  const face = cardFace(card, familyDisplay);
  const node = el("button", {
    class: "ns-home-card",
    attrs: { type: "button", "data-card-id": card.id, ...(face?.detail ? { title: face.detail } : {}) },
    on: { click: () => { if (!homeEditing) openHomeCard(card); } },
  }, [
    el("span", { class: "ns-home-card-icon" }, [icon(card.icon || "sparkles", 22)]),
    el("span", { class: "ns-home-card-text" }, [
      el("span", { class: "ns-home-card-title", text: face ? face.title : card.title }),
      el("span", { class: "ns-home-card-sub", text: face ? face.sub : card.sub }),
    ]),
    icon("chevron", 16),
  ]) as HTMLElement;
  // 编辑态在卡上长出控件：自建卡一枚铅笔（改这一张）+ 一枚删除，内置卡一枚「从首页移除」——
  // 这一发只长在已建好的卡 DOM 上（装饰要认 data-card-id，落位手势与草稿里的卡都按它找）。
  // 不在这里铺就是「首页卡不能删除和编辑」：控件只在这一处交，别处没有第二份。
  if (homeEditing && homeEditor) homeEditor.decorateCard(node, { card });
  return node;
}

/** 一张卡的落地：跳转全按卡上的 target / value 这份数据走，落点由 lib/home-layout.cardLanding 派生
 *  （判据跑那一发）——参数预设卡落它声明的生成页 + `?preset=<卡 id>`，编辑模式卡带 mode 深链，
 *  外链开浏览器。旧版式里的配方卡 / 技能卡 / 旧应用卡认不出落点，落回首页并说清楚为什么：
 *  静默落回首页就是「点了没反应」那一类最难查的 bug。 */
function openHomeCard(card: HomeCard): void {
  const landing = cardLanding(card);
  if (landing.kind === "url") {
    openExternalUrl(landing.url);
    return;
  }
  if (landing.kind === "missing") {
    const label = card.value || card.title;
    toast(landing.reason === "unready"
      ? tf("{0}卡要点的那一页（{1}）", TARGET_LABELS[card.target] ?? card.target, label) + t("还没落地，先落回首页")
      : tf("这一张卡要点的那一页（{0}）不在这台机器的页面表里了，先落回首页", label));
    location.hash = "/home";
    return;
  }
  location.hash = landing.hash;
}

/* ====== 悬浮快速入口 ======
 * 鼠标落在顶栏「首页」那一格上（当前不在首页时）浮出的直达面板。条目读的就是首页那一叠
 * （layoutSections 的板块序 + visibleCards 的卡序），跳转落在 openHomeCard——浮窗不养第二套卡表，
 * 也不给一张首页上没有、点了只会失败的入口。
 * 列数固定两块（一块板块一列）：列数随窗口高度起落就是在宽窗口里拉出一条一路伸出屏外的长条；整块不滚。
 * 根钉在 body 上、left 由那一格的矩形写、top 由顶栏整条的底沿写：顶栏横滚、右侧控件吃掉宽度时
 * 它照旧落在那一行之下。 */

function quickRoot(): HTMLElement {
  if (quickEl) return quickEl;
  quickPanel = el("div", { class: "ns-home-quick-panel" });
  quickEl = el("div", { class: "ns-home-quick ns-hidden" }, [quickPanel]);
  document.body.appendChild(quickEl);
  return quickEl;
}

/** 分列：一块板块占一列，整块不劈开、每块自带列头，列数固定两列。
 *  没有板块带条目时返回空表，调用方不浮出。 */
function quickColumns(): { label: string; cards: HomeCard[] }[][] {
  return layoutSections(homeLayout)
    .filter((s) => !QUICK_SKIP_SECTIONS.includes(s.id))
    .map((s) => ({ label: s.label, cards: visibleCards(s.id, homeLayout) }))
    .filter((g) => g.cards.length)
    .slice(0, QUICK_COLS)   // 旧版式里板块多于两块：第三块起不进这一列
    .map((group) => [group]);
}

/** 画面板：一列一块，列数交给 CSS 的 grid（grid-template-columns 读这个自定义属性，宽度 = 列数 × 单列宽）。 */
function renderQuick(columns: { label: string; cards: HomeCard[] }[][]): HTMLElement {
  const root = quickRoot();
  quickPanel?.replaceChildren(...columns.map((blocks) => el("div", { class: "ns-home-quick-col" },
    blocks.flatMap((group) => [
      el("div", { class: "ns-home-quick-label", text: group.label }),
      ...group.cards.map(quickItem),
    ]))));
  root.style.setProperty("--ns-home-quick-cols", String(columns.length));
  return root;
}

/** 图标与两行字就是首页那张卡的形状，跳转是 openHomeCard 那一条现成的路：这一列不认第二套目标。
 *  保活与收起挂在条目上——面板本体不吃指针事件，落在空白处的事件穿到浮窗下面那一页。 */
function quickItem(card: HomeCard): HTMLElement {
  const keepAlive = () => { if (quickTimer !== null) window.clearTimeout(quickTimer); };
  const face = cardFace(card, familyDisplay);
  return el("button", {
    class: "ns-home-quick-item",
    attrs: { type: "button", "data-card-id": card.id },
    on: {
      click: () => { closeQuick(); openHomeCard(card); },
      pointerenter: keepAlive,
      pointerleave: scheduleHomeQuickClose,
      focus: keepAlive,
      blur: scheduleHomeQuickClose,
    },
  }, [
    el("span", { class: "ns-home-quick-icon" }, [icon(card.icon || "sparkles", 18)]),
    el("span", { class: "ns-home-quick-text" }, [
      el("span", { class: "ns-home-quick-name", text: face ? face.title : card.title }),
      // 参数预设卡这一行说钉的那一发参数（与首页那张卡同一份 presetFace，浮窗不写第二套判据）
      el("span", { class: "ns-home-quick-sub", text: face ? face.sub : card.sub }),
    ]),
  ]);
}

/** 浮出：鼠标落上与键盘 Tab 落上同一条路。已经站在首页上就不浮——那一页不缺这一列。 */
export function openHomeQuick(): void {
  if (quickTimer !== null) window.clearTimeout(quickTimer);
  if (location.hash.replace(/^#\/?/, "").split("?")[0] === "home") return;
  // 触屏档没有 hover：点那一格就是进首页。不在这里闪一列浮窗，tap 的 pointerenter 会让它闪一下
  if (!window.matchMedia("(hover: hover)").matches) return;
  const tab = document.querySelector<HTMLElement>('#nav [data-page="home"]');
  const bar = document.getElementById("topbar");
  if (!tab || !bar) return;
  const rect = tab.getBoundingClientRect();
  const barBottom = bar.getBoundingClientRect().bottom;
  const columns = quickColumns();
  if (!columns.length) return;
  const root = renderQuick(columns);
  root.classList.remove("ns-hidden");   // 先上屏才量得出面板宽；位置在同一个 task 里钉好，中间不落地
  const left = Math.max(QUICK_EDGE, Math.min(rect.left, window.innerWidth - root.offsetWidth - QUICK_EDGE));
  // 顶沿只钉在顶栏底沿之下：窗口再矮也不把面板顶到页签那一行上去——压住页签的浮窗没人点得准
  const top = barBottom + QUICK_GAP;
  // 面板按顶沿以下的剩余高度封顶（CSS 的 max-height 是静态底线，这里按当次落点算准）：
  // 整块进窗口，装不下的尾部裁在面板里
  const panel = root.querySelector<HTMLElement>(".ns-home-quick-panel");
  if (panel) panel.style.maxHeight = `${Math.max(QUICK_MIN_H, window.innerHeight - top - QUICK_EDGE)}px`;
  root.style.left = `${left}px`;
  root.style.top = `${top}px`;
}

/** 指针离开那一格或面板就收起；这一段宽限是给「从页签跨进面板」那几步指针留的，跨过去不算离开。 */
export function scheduleHomeQuickClose(): void {
  if (quickTimer !== null) window.clearTimeout(quickTimer);
  quickTimer = window.setTimeout(closeQuick, QUICK_LEAVE_MS);
}

export function closeHomeQuick(): void {
  closeQuick();
}

function closeQuick(): void {
  if (quickTimer !== null) window.clearTimeout(quickTimer);
  quickTimer = null;
  quickEl?.classList.add("ns-hidden");
}


