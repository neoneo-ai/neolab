/**
 * settings-view.ts — 设置页的档表与深链解析（M11 改版）。
 *
 * 设置页早就不止一张表单：路径与目录、手机连接、本机能力、模型（LLM）都堆在一页里，
 * 靠上下滚找那一发。这一层把「档」定成一张表：页签导航、深链 `#/settings?tab=xxx`、
 * 每一档要渲染哪几块面板，三处共用同一份定义——写三处就会漂成「页签在、面板不在」。
 *
 * 深链口径：认不出的 tab 落第一档（注册表注释里的 `?tab=mcp` 就是这种历史链接），
 * 不空屏、不报错——这一页没有「打不开的档」这回事。
 */
import { t } from "./i18n";

export type SettingsTabId = "startup" | "pair" | "llm" | "providers" | "caps" | "dirs" | "agent" | "theme" | "lang" | "about";

export interface SettingsTab {
  id: SettingsTabId;
  label: string;
  /** 档下那一行说明：页签下方直接说清这一档管什么。 */
  hint: string;
  /** 左栏 tab 的段名（参考端 `.ns-settings-sep` 的出处）：同段连着排，换段插一条细线。
   *  线里不写字——界面上的行数就等于设定项的数目。 */
  group: string;
  /** 这一档要渲染的面板 DOM id（渲染与显隐都按这一份点名）。 */
  panels: string[];
}

/** 面板 DOM id：渲染与显隐都吃这一份，页里不再散着写字符串。 */
export const SETTINGS_PANELS = {
  form: "settings-form",
  readonly: "settings-readonly",
  pair: "settings-pair",
  caps: "settings-caps",
  llm: "settings-llm",
  providers: "settings-providers",
  agent: "settings-agent",
  theme: "settings-theme",
  lang: "settings-language",
  about: "settings-about",
} as const;

/**
 * 档表照参考端 `studio/web/studio/studio-app.js` 的 buildSettings：四段、档随段走。
 *
 * 段与参考端一一对应：启动与连接（启动设置 / 手机连接）· 生成（模型 LLM）·
 * 本机（本机能力 / 目录）· 界面（界面主题 / 界面语言 / 关于）。
 * 主题与语言原先埋在「常规」一张表单里，这里各拆成一档（参考端就是三档）；
 * 「关于」是新增的一档，吃 `GET /studio/info` 的版本与目录。
 */
export const SETTINGS_TABS: SettingsTab[] = [
  {
    id: "startup",
    label: t("启动设置"),
    group: t("启动与连接"),
    hint: t("引擎路径、端口与数据目录：改完点保存，路径类改动要重启服务才生效。"),
    panels: [SETTINGS_PANELS.form],
  },
  {
    id: "pair",
    label: t("手机连接"),
    group: t("启动与连接"),
    hint: t("局域网配对：手机扫码即在手机浏览器里打开这一台，不需要装 App。"),
    panels: [SETTINGS_PANELS.pair],
  },
  {
    id: "llm",
    label: t("模型（LLM）"),
    group: t("生成"),
    hint: t("增强 / 反推 / 逐格描述三条链的接口与密钥：密钥只写进数据目录，不出本机。"),
    panels: [SETTINGS_PANELS.llm],
  },
  {
    id: "providers",
    label: t("外部提供方"),
    group: t("生成"),
    hint: t("tela / ComfyUI 两家外部引擎的接入配置：只作客户端连接，零 import、零随包分发；第三方为独立进程/服务，坏了可整体停用回 neolab。"),
    panels: [SETTINGS_PANELS.providers],
  },
  {
    id: "caps",
    label: t("本机能力"),
    group: t("本机"),
    hint: t("这台机器能做什么：引擎健康与家族能力位，界面每一发的可见性都从这一份派生。"),
    panels: [SETTINGS_PANELS.caps],
  },
  {
    id: "dirs",
    label: t("目录"),
    group: t("本机"),
    hint: t("当前生效的那一套路径：只读，迁移就是挪数据目录。"),
    panels: [SETTINGS_PANELS.readonly],
  },
  {
    id: "agent",
    label: t("Agent"),
    group: t("Agent"),
    hint: t("写闸与终端子闸管着 agent 能改本机什么；工具调用每一次都进审计（只读的也记）。"),
    panels: [SETTINGS_PANELS.agent],
  },
  {
    id: "theme",
    label: t("界面主题"),
    group: t("界面"),
    hint: t("深浅色当场生效（标题栏与边框色跟着换）；无边框开关由桌面壳执行。"),
    panels: [SETTINGS_PANELS.theme],
  },
  {
    id: "lang",
    label: t("界面语言"),
    group: t("界面"),
    hint: t("切语言当场生效：写进设置并整页刷新（模块级常量要重建）。"),
    panels: [SETTINGS_PANELS.lang],
  },
  {
    id: "about",
    label: t("关于"),
    group: t("界面"),
    hint: t("版本与目录：路径可复制，也能直接在资源管理器打开。"),
    panels: [SETTINGS_PANELS.about],
  },
];

export function settingsTabIds(): SettingsTabId[] {
  return SETTINGS_TABS.map((tab) => tab.id);
}

/** 深链里的 tab：认不出（含空与历史遗留名）一律落第一档。 */
export function resolveSettingsTab(raw: string | null | undefined): SettingsTabId {
  const hit = SETTINGS_TABS.find((tab) => tab.id === String(raw ?? ""));
  return hit ? hit.id : SETTINGS_TABS[0].id;
}

export function settingsTabLabel(id: string): string {
  return SETTINGS_TABS.find((tab) => tab.id === id)?.label ?? String(id ?? "");
}

export function settingsTabHint(id: string): string {
  return SETTINGS_TABS.find((tab) => tab.id === id)?.hint ?? "";
}

/** 这一档的面板：认不出的档落第一档，永远给得出至少一块面板。 */
export function settingsTabPanels(id: string): string[] {
  const hit = SETTINGS_TABS.find((tab) => tab.id === id);
  return hit ? hit.panels : [...SETTINGS_TABS[0].panels];
}

/** 所有面板 id：渲染完要把不属于当前档的那几块收起来。 */
export function settingsAllPanelIds(): string[] {
  return SETTINGS_TABS.flatMap((tab) => tab.panels);
}

/** 页签点下去写进地址栏的那一形：main.ts 的 parseHash 认这一形（注册表 deep = "tab"）。 */
export function settingsTabHash(id: string): string {
  return `#/settings?tab=${resolveSettingsTab(id)}`;
}

/** 左栏 tab 的排布：换段的那一格前面插一条细线（参考端 `.ns-settings-sep`，线里不写字）。
 *  首组顶部不落线（参考端 `if (tabs.children.length)` 同口径）——条首悬一条线就是半截空栏。 */
export function settingsTabRows(): { tab: SettingsTab; sepBefore: boolean }[] {
  let prev = "";
  return SETTINGS_TABS.map((tab) => {
    const sepBefore = prev !== "" && tab.group !== prev;
    prev = tab.group;
    return { tab, sepBefore };
  });
}
