import { t } from "./i18n";
import { EDIT_MODES } from "./edit-modes";
import type { GenPreset } from "./gen-params";
/**
 * registry.ts — Neo Studio 应用注册表（源 studio/web/studio/app-registry.js 移植，只留落地页）。
 *
 * 一条描述符 = 首页上的一个应用页。首页卡、路由与顶栏页签的可见性都从这一张表派生。
 * 以前加一页要在三处各点一次名——route 的 if/else 链、卡表、页签——漏一处就是
 * 「卡点下去停在空白页」或「页签在、卡不在」。
 *
 * 静态常量表：加一页只在这张表点一次名，运行时不接收注册。
 * 首页上的卡分两类：直连本页的卡与编辑模式卡由这张表派生；用户自建的卡是**版式里的一份配置**
 * （data/configs/home_layout.json 的 custom，见 lib/home-layout.ts）——配置不是应用，
 * 它不进这张表，也不占页签与路由的槽位。
 *
 * id 与 cardId 存在用户版式 data/configs/home_layout.json 的 order/hidden 里：改名等于把
 * 用户排好的首页拖散，所以这两枚与 hash 路由名是锁死的。cardId 只在与页名不同处写。
 *
 * ready = 这一页的实现到位了没有：没到位的不出页签、不出卡、路由落回首页。
 * 迁移期（M7–M12）靠它把「后端有路由、前端还没页」的中间态说清楚，不留空白页。
 */

export type PageSection = "create" | "material" | "edit";

/** 顶栏页签的分组：两组之间那一条 `.nav-sep` 细线由 main.ts 落（线里不写字，参考端
 *  `.ns-settings-sep` 同一条语言）。不出页签的页没有这一位——首页卡走 `section`，与页签无关。 */
export type TabGroup = "core" | "media" | "system";

/** 路由递给页的上下文：深链的查询串（`deep` 声明的那一键）由页自己认，路由不替页解释它。 */
export interface PageContext {
  query: Record<string, string>;
}

/** 参数预设能落的那两页（后端 home_layout.py 的 GEN_PAGES 同值）：带一副生成参数面板
 *  （composer.genParamChips）的页就是这两页。首页自建卡的 `target: "preset"` 落点认这一份。 */
export type GenPageId = "image" | "video";
export const GEN_PAGES: GenPageId[] = ["image", "video"];

export interface StudioApp {
  id: string;
  /** 顶栏页签文字：没有这一项就不出页签（板块卡照样出）。 */
  tab?: string;
  /** 页签落在哪一组（与 `tab` 同进退）：见 TabGroup。 */
  tabGroup?: TabGroup;
  /** 首页板块归属：有这一项才出一张直连卡。 */
  section?: PageSection;
  icon?: string;
  title?: string;
  sub?: string;
  /** 只在与页名不同处写（旧版式里存过的那两名）。 */
  cardId?: string;
  defaultHidden?: boolean;
  /** 深链吃的查询键：#/director?recipe=xxx、#/settings?tab=mcp、#/image?preset=custom_1。 */
  deep?: string;
  ready: boolean;
}

/** 这一条描述符是哪一页：认不出（旧版式里的页名、别的构建里删掉的页）就交回 null，路由落回首页。 */
export function appById(id: string): StudioApp | null {
  return STUDIO_APPS.find((app) => app.id === id) ?? null;
}

/* ---------- 动态覆盖层：扩展页（lib/ext-pages.ts 登记；静态表不动） ----------
 * 扩展描述符供给的页 id 与首页卡进这两份覆盖表：页名门与首页卡表读「静态 + 覆盖」的合成结果。
 * 卸载扩展 = 浏览器刷新一发（覆盖表随模块图重建），宿主侧无残留。 */
const EXT_PAGE_IDS = new Set<string>();
const EXT_CARDS: Record<string, StudioCard> = {};

export function registerExtPage(id: string): void {
  EXT_PAGE_IDS.add(id);
}

/** 这一枚页 id 是不是扩展页（覆盖层认的那一份；cardLanding 与路由同口径）。 */
export function isExtPage(id: string): boolean {
  return EXT_PAGE_IDS.has(id);
}

export function registerExtCard(card: StudioCard): void {
  EXT_CARDS[card.id] = card;
}

/** 首页板块的显示名（顺序 = 首页从上到下：创作 → 编辑 → 资源）。
 *  「素材」这一板块改名「资源」——里面住的不止素材库，还有提示词库 / 技能 / 模型库 / 设置。
 *  屏上的字是 label，用户版式 data/configs/home_layout.json 里存的是 id：改名不动旧版式的
 *  order/hidden，也不动卡上的 section，所以 id 与页名一样锁死。 */
export const SECTIONS: { id: PageSection; label: string }[] = [
  { id: "create", label: t("创作") },
  { id: "edit", label: t("编辑") },
  { id: "material", label: t("资源") },
];

/** 顶栏页签的顺序 = 这一张表里带 `tab` 的那几条的顺序（画布排在核心链里，紧跟出片）。
 *  页签文字是页的短名（「绘图 / 视频 / 模型」），首页卡上的 title 才是完整说法（「生成图片 / 生成视频 / 模型库」）：
 *  页签条是最窄的那一行，长名字挤的是画布与技能那两格。 */
export const STUDIO_APPS: StudioApp[] = [
  { id: "home", tab: t("首页"), tabGroup: "core", ready: true },   // 首页不是一张直连卡：它就是这一页本身
  {
    id: "image", tab: t("绘图"), tabGroup: "core", section: "create", icon: "sparkles",
    title: t("生成图片"), sub: t("描述画面，直接出图"),
    deep: "preset",   // 深链 #/image?preset=<卡 id>：首页自建参数预设卡点的就是这一发
    ready: true,
  },
  {
    id: "edit", tab: t("编辑"), tabGroup: "core", section: "edit", icon: "pencil",
    title: t("图片编辑"), sub: t("原图加指令，九发编辑模式"),
    deep: "mode",     // 深链 #/edit?mode=blend：首页那一叠编辑模式卡点的就是这一发
    ready: true,      // M9a 五发 + M14 四发（扩图 / 换头 / 换身 / 删除）
  },
  {
    id: "video", tab: t("视频"), tabGroup: "core", section: "create", icon: "film",
    title: t("生成视频"), sub: t("一句话加首帧，出一段视频"),
    deep: "preset",   // 深链 #/video?preset=<id>：出片版的参数预设
    ready: true,
  },
  {
    id: "canvas", tab: t("画布"), tabGroup: "core", section: "create", icon: "image",
    title: t("画布编排"), sub: t("图片与提示词，铺在一张画布上"),
    ready: true,      // M10：出图与出片两条链；LLM 三条链要等 M11
  },
  {
    id: "reverse", section: "create", icon: "eye",
    title: t("图片反推"), sub: t("挑一张图，把画面写成一段提示词"),
    ready: true,      // M15：逐 token 上屏（/studio/llm/stream task=reverse）+ 旁车 .txt
  },
  {
    id: "reverse-video", section: "create", icon: "camera",
    title: t("视频反推"), sub: t("时间窗上抽几帧，把一段视频写成提示词"),
    ready: true,      // M15：前端抽帧带时间戳 + 旁车 .rp.txt（不覆盖生成参数的 .txt）
  },
  {
    id: "director", tab: t("导演"), section: "create", icon: "play",
    title: t("导演视频"), sub: t("多段配方，生成整片视频"),
    deep: "recipe",   // 深链 #/director?recipe= 开那一份配方
    ready: false,     // M12（前置 = 引擎侧 E1 锚点原语，见 docs/director-continuity-spike.md）
  },
  {
    id: "assets", tab: t("素材"), tabGroup: "media", section: "material", icon: "folder",
    title: t("素材库"), sub: t("浏览与管理全部生成素材"),
    ready: true,      // M9b：素材库页与「挑素材」取用链（编辑页 M9a 已就位）
  },
  {
    id: "prompts", tab: t("提示词"), tabGroup: "media", section: "material", icon: "list",
    title: t("提示词库"), sub: t("一条提示词一张卡，点一下拿去生图生视频"),
    ready: true,      // M9e 读侧：词库页 + 生图/生视频交接（写侧与 LLM 链照旧排 M11）
  },
  {
    id: "skills", tab: t("技能"), tabGroup: "media", section: "material", icon: "wand",
    title: t("技能"), sub: t("一段系统提示词加一套默认参数"),
    ready: true,      // M11：两池清单 + 编辑面板（预设池只读，写侧只认自定义池）
  },
  // 模型库在页签那一排只有短名「模型」（页签条是最窄的一行），在首页资源板块出一张说全的直连卡
  {
    id: "models", tab: t("模型"), tabGroup: "media", section: "material", icon: "cube",
    title: t("模型库"), sub: t("权重与 LoRA 的盘：家族 · 角色 · 引擎签名"),
    deep: "family / tag", ready: true,
  },
  {
    // 监控页：诊断页，**不给首页卡**（没有 `section`）—— 它不是「创作 / 资源」入口，
    // 顶栏最右那一组（系统）里占一格就够；设置仍在右端图标位，不吃页签宽度。
    id: "monitor", tab: t("监控"), tabGroup: "system", icon: "gauge",
    title: t("监控"), sub: t("引擎 · 显存 · 驻留 · 作业"),
    ready: true,
  },
  {
    // 生成预设引导页：选模型 → 缺口一键补（取件）→ 挑参数 → 存成一发预设（试装载探针同款口径）。
    // 2026-12-19 起吸收原「开机向导」页（引擎健康 / 缺口 / 取件 / 预装载探针都在这一条流程里：
    // 引擎没起来第 1 步显式说破，缺口补缺与向导同款，探针 = 第 3 步试装载）。
    // 入口：生成页「我的预设」chip + 顶栏系统组一格（不给首页卡 —— 它是生成页的配套流程）。
    id: "preset-guide", tab: t("预设"), tabGroup: "system", icon: "sliders",
    title: t("预设引导"), sub: t("选模型 → 挑参数 → 存成一发预设"),
    deep: "kind", ready: true,
  },
  {
    // Agent 循环（程序内自主）：系统组，不给首页卡 —— 与监控 / 向导同一档（顶栏占一格就够）。
    id: "agent", tab: t("Agent"), tabGroup: "system", icon: "cpu",
    title: t("Agent 循环"), sub: t("目标驱动自主循环：LLM 规划 · 引擎出图出片 · 看结果迭代"),
    deep: "session", ready: true,
  },
  {
    // 参考端口径（app-registry.js:49）：设置**不给 tab** —— 顶栏右端那枚图标位与首页这张卡就是入口，
    // 页签条不吃这一格宽度。图标与首页卡同一枚 gear，字形由 main.ts 的 initSettingsEntry 注入。
    id: "settings", section: "material", icon: "gear",
    title: t("设置"), sub: t("路径与界面 · 手机连接 · 本机能力 · 模型（LLM）"),
    deep: "tab",
    ready: true,
  },
];

/** 实现到位的页：路由与页签只认这一份，未落地的页不出入口（点了没页面是最难查的 bug）。 */
export function readyApps(): StudioApp[] {
  return STUDIO_APPS.filter((app) => app.ready);
}

/** 编辑模式卡默认不上首页的那几发（局部重绘 / 删除要涂遮罩，扩图 / 换头 / 换身要 LoRA）：
 *  出厂首页只铺三发要用的（融合 / 机位 / 姿势），其余在「添加卡片」的预设里等着点。
 *  口径照源端 home-layout.js:40-41。 */
export const EDIT_MODE_HIDDEN: string[] = ["local", "remove", "outpaint", "head_swap", "body_swap"];

/** 编辑板块那一叠卡：逐字吃 lib/edit-modes.ts 那张表（图标 / 标题 / 副标题 / 默认上不上首页）。
 *  `normal` 不出卡 —— 上面「图片编辑」那张直连卡就是它（编辑页默认落 normal）。
 *  target=edit、value=模式 id：点开就是 `#/edit?mode=<id>`；模式表加一发这里多一张，不两处点名。
 *  为什么在注册表里派生：首页卡表只有 `homeCards()` 这一份，卡不在这一份里就是
 *  「版式里排过的格子被 normalizeLayout 当幽灵丢掉」。 */
export const EDIT_MODE_CARDS: StudioCard[] = EDIT_MODES
  .filter((spec) => spec.id !== "normal")
  .map((spec) => ({
    id: `edit-${spec.id}`,
    section: "edit",
    icon: spec.icon,
    title: spec.label,
    sub: spec.sub,
    target: "edit",
    value: spec.id,
    ...(EDIT_MODE_HIDDEN.includes(spec.id) ? { defaultHidden: true } : {}),
  }));

/** 首页上直连本页的那一叠卡：带 section 的描述符各出一张，形状与后端内置卡表同字段。
 *  target 定 page、value 就是页 id——卡与页在注册表里是同一条描述符，不再两处点名。
 *  末尾补编辑板块那一叠模式卡：首页卡表只有这一份，谁要卡就在这一份里派生。 */
export function homeCards(): Record<string, StudioCard> {
  const cards: Record<string, StudioCard> = {};
  for (const app of STUDIO_APPS) {
    if (!app.section || !app.ready) continue;
    const cardId = app.cardId || app.id;
    cards[cardId] = {
      id: cardId,
      section: app.section,
      icon: app.icon ?? "",
      title: app.title ?? app.id,
      sub: app.sub ?? "",
      target: "page",
      value: app.id,
      ...(app.defaultHidden ? { defaultHidden: true } : {}),
    };
  }
  for (const card of EDIT_MODE_CARDS) cards[card.id] = card;
  // 扩展页的首页卡（描述符带 section 的）：覆盖层那一份合进来，与内置卡同一形状。
  for (const card of Object.values(EXT_CARDS)) cards[card.id] = card;
  return cards;
}

/** 首页卡的后端形状（app/neostudio/home_layout.py 的 custom 项同字段）。
 *  target 认这几种落点：page = 注册表那一页（内置卡与旧直连卡）；preset = **一枚参数预设**
 *  （值 = 落点的生成页，`preset` 那一份就是要点开钉进参数面板的那一发，见 lib/gen-params.ts 的 GenPreset）；
 *  edit = 编辑页的一发模式（值 = 模式 id，深链 #/edit?mode=）；url = 外部链接；
 *  recipe / skill 是源端那两类落点（读门照收，弹窗不再产出——导演页没落地、技能页没有选中链）。
 *
 *  `app` 是 M18 那一版（A 档应用清单）留下的旧落点：读门照收、版式里照存，点开落回首页并说一句
 *  「这一枚是旧版的应用卡」——界面不再产出它，也没有第二处真值要养。 */
export interface StudioCard {
  id: string;
  section: string;
  icon: string;
  title: string;
  sub: string;
  target: "page" | "preset" | "app" | "url" | "recipe" | "skill" | "edit";
  value: string;
  url?: string;
  preset?: GenPreset;
  defaultHidden?: boolean;
}

/** 顶栏出页签的那一撮页 id：页签的 DOM 与顺序由 main.ts 按这一份生成（冷启动不等模块图）。 */
export function tabAppIds(): string[] {
  return STUDIO_APPS.filter((app) => app.tab && app.ready).map((app) => app.id);
}

/** 页签的分组显示名（顺序就是页签条从左到右的组序）：组名**不上屏**——两组之间只落一条
 *  `.nav-sep` 细线（参考端 `.ns-settings-sep` 同一条语言：线里不写字）。这张表留着是给 main.ts
 *  认组序，以及给以后的第三组留位。 */
export const TAB_GROUPS: { id: TabGroup; label: string }[] = [
  { id: "core", label: t("创作") },
  { id: "media", label: t("素材") },
  { id: "system", label: t("系统") },
];

export interface TabApp {
  id: string;
  label: string;
  group: TabGroup;
}

/** 顶栏页签的完整一份（id + 文字 + 组）：main.ts 按这一份铺页签，组与组之间落那条线。
 *  没有 `tabGroup` 的页签落进第一组——页签要分组就在注册表点这一次名，不在 main.ts 里写名单。 */
export function tabApps(): TabApp[] {
  const first = TAB_GROUPS[0].id;
  return STUDIO_APPS
    .filter((app) => app.tab && app.ready)
    .map((app) => ({ id: app.id, label: app.tab as string, group: app.tabGroup ?? first }));
}

/** 路由认页名：未落地的页落回首页，不铺空白页。扩展页认覆盖层那一份。 */
export function pageId(raw: string): string {
  const app = appById(raw);
  if (app && app.ready) return app.id;
  return EXT_PAGE_IDS.has(raw) ? raw : "home";
}

/**
 * 深链解析：`#/director?recipe=xxx` → `{ page: "home", query: { recipe: "xxx" } }`。
 *
 * 页名走 pageId 那一道门（未落地与认不出的都落回首页），查询串原样交回——导演页 M12 接
 * `recipe`、设置页接 `tab`。首页卡跳转与手敲地址栏同一条路：解析只有一份。
 * 前导的 `#` 与 `/` 都吃：location.hash 带着 `#`，手敲与外部递进来的链接可能只给 `/image` 那一形。
 */
export function parseHash(raw: string): { page: string; query: Record<string, string> } {
  const body = decodeURIComponent(String(raw ?? "").replace(/^#?\/?/, ""));
  const cut = body.indexOf("?");
  const page = pageId(cut < 0 ? body : body.slice(0, cut));
  const query: Record<string, string> = {};
  if (cut >= 0) {
    for (const [k, v] of new URLSearchParams(body.slice(cut + 1))) query[k] = v;
  }
  return { page, query };
}
