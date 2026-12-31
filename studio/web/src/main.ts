/** 路由与顶栏：六页共用一份构建，桌面壳与浏览器直连打同一个服务。
 *  页的可见性与顺序由 lib/registry.ts 那一张表派生——加一页只在注册表点一次名。 */
import { EngineError, engine, studio, type Caps } from "./engine";
import { clear, el, setEngineState, toast } from "./ui";
import { setIcon } from "./lib/icons";
import { parseHash, registerExtCard, registerExtPage, STUDIO_APPS, tabApps, type PageContext } from "./lib/registry";
import { shellInvoke, tauriCore } from "./lib/shell";
import { initLang } from "./lib/i18n";
import { installExtApi } from "./lib/ext-api";
import { fetchExtCanvas, fetchExtPages, renderExtPage } from "./lib/ext-pages";
import { registerExtNodeTypes } from "./lib/canvas-store";
import { warmModelLibrary } from "./lib/model-cache";
import { openHomeQuick, renderHome, scheduleHomeQuickClose } from "./views/home";
import { renderImage } from "./views/image";
import { renderEdit } from "./views/edit";
import { renderVideo } from "./views/video";
import { renderReverse } from "./views/reverse";
import { renderReverseVideo } from "./views/reverse-video";
import { installMaterialPicker, renderAssets } from "./views/assets";
import { renderPrompts } from "./views/prompts";
import { renderSkills } from "./views/skills";
import { renderModels } from "./views/models";
import { renderMonitor } from "./views/monitor";
import { renderSettings } from "./views/settings";
import { initQueuePanel, type QueuePanelHandle } from "./lib/queue-panel";
import { initNotifications } from "./lib/notifications";
import { installGlobalShortcuts, shortcuts } from "./lib/shortcuts";
import { openPalette, openShortcutHelp } from "./lib/palette";
import { applyThemeChoice, cachedThemeChoice, effectiveTheme, mirrorThemeChoice, watchSystemTheme } from "./lib/theme";
import { renderCanvas } from "./views/canvas/page";
import { renderAgent } from "./views/agent";
import { renderPresetGuide } from "./lib/preset-guide";
import { checkEngineEnvGate } from "./lib/engine-env";
import { maybeToastUpdate } from "./lib/update";
import { t, tf } from "./lib/i18n";

/** 页实现按 id 点名：注册表里 ready 的页必须有这里的一项，缺一项就是「页签在、页不在」。
 *  第二发是路由递下去的上下文（深链的查询串）：页自己认，认不出就落自己的第一档。 */
const RENDERERS: Record<string, (host: HTMLElement, ctx: PageContext) => Promise<void>> = {
  home: renderHome,
  image: renderImage,
  edit: renderEdit,
  video: renderVideo,
  reverse: renderReverse,
  "reverse-video": renderReverseVideo,
  assets: renderAssets,
  prompts: renderPrompts,
  skills: renderSkills,
  models: renderModels,
  monitor: renderMonitor,
  "preset-guide": renderPresetGuide,
  canvas: renderCanvas,
  agent: renderAgent,
  settings: renderSettings,
};

/** 顶栏页签那一排（注册表 tabApps() 派生）：`group` 是页签条里那一条 `.nav-sep` 的落点——
 *  核心链（首页 / 绘图 / 编辑 / 视频 / 画布）在左，系统组（监控 / 预设 / Agent）在右；
 *  资源页（素材 / 提示词 / 技能 / 模型）不出页签，入口是首页「资源」板块的直连卡。
 *  页的实现在 RENDERERS 里按 id 点名，注册表点名而实现没挂上的页不出页签（照旧由 ROUTES 兜底）。 */
const PAGES = tabApps()
  .filter((app) => Boolean(RENDERERS[app.id]))
  .map((app) => ({ id: app.id, label: app.label, group: app.group, render: RENDERERS[app.id] }));

/** 路由表：注册表里实现到位的页**全**在这一张表上 —— 含不出顶栏页签的那几页（首页一张直连卡，
 *  顶栏没有它那一格）。扩展页由 lib/ext-pages.ts 开机登记进同一张表（覆盖层，静态表不动）。
 *  顶栏页签只是路由表的一个子集，拿页签那张表去查页，卡点下去与队列面板的「到该页」都会查成
 *  undefined —— 那一发就是「Cannot read properties of undefined (reading 'render')」。
 *  查页只走这一张表，出页签才走 PAGES。 */
const ROUTES = new Map<string, (host: HTMLElement, ctx: PageContext) => Promise<void>>(
  STUDIO_APPS.filter((app) => app.ready && Boolean(RENDERERS[app.id]))
    .map((app) => [app.id, RENDERERS[app.id]]),
);

type PageId = string;

const appHost = document.getElementById("app")!;
const navHost = document.getElementById("nav")!;
/** 顶栏右端的「设置」图标位（不在页签条里）：换页时点亮它，参考端 showView 同一条。 */
const settingsBtn = document.getElementById("ns-settings-btn");
let current: PageId | null = null;
/** 顶栏「队列」面板的把手：引擎进出与提交后的展开都走它（lib/queue-panel.ts）。 */
let queue: QueuePanelHandle | null = null;

function pageFromHash(): PageId {
  // 深链解析只有一份（lib/registry.ts 的 parseHash）：页名走 pageId 那道门，查询串留给页自己认
  return parseHash(location.hash).page;
}

/** 路由递给页的那一发上下文：查询串以前解析出来就丢在路由里，页签声明的深链没有落点。 */
function ctxFromHash(): PageContext {
  return { query: parseHash(location.hash).query };
}

async function show(id: PageId, ctx: PageContext = { query: {} }): Promise<void> {
  if (current) window.dispatchEvent(new CustomEvent("neo:page-leave", { detail: current }));
  current = id;
  for (const node of Array.from(navHost.children)) {
    node.classList.toggle("active", (node as HTMLElement).dataset.page === id);
  }
  // 「设置」不在页签条里（注册表不给 tab）：点亮右端那枚图标位，参考端 showView 同一条
  settingsBtn?.classList.toggle("ns-head-btn-on", id === "settings");
  clear(appHost);
  appHost.appendChild(el("div", { class: "page" }));
  const target = appHost.firstElementChild as HTMLElement;
  const render = ROUTES.get(id);
  if (!render) {
    // 认不出页名在 parseHash 那道门就落回首页了，走到这里只剩「注册表说 ready、实现没挂上」这一种
    target.appendChild(el("div", { class: "errbox" }, [
      el("code", { class: "errbox-code", text: "page_not_found" }),
      el("span", { class: "errbox-msg", text: tf("这一页还没有实现：{0}", id) }),
    ]));
    return;
  }
  try {
    await render(target, ctx);
  } catch (exc) {
    const err = exc instanceof EngineError ? exc : null;
    target.appendChild(el("div", { class: "errbox" }, [
      el("code", { class: "errbox-code", text: err?.code ?? "unknown" }),
      el("span", { class: "errbox-msg", text: err?.message ?? String(exc) }),
    ]));
  }
}

function buildNav(): void {
  clear(navHost);
  // 组与组之间那一条细线：线里不写字（参考端设置页 .ns-settings-sep 同一条语言）。
  // 组序照注册表的表序走，中间那条线只认组与组的边界，页签一多也不会各自画框。
  let group: string | null = null;
  for (const page of PAGES) {
    if (group && page.group !== group) navHost.appendChild(el("div", { class: "nav-sep" }));
    group = page.group;
    navHost.appendChild(el("button", {
      class: "nav-btn",
      text: page.label,
      attrs: { "data-page": page.id },
      on: {
        click: () => { location.hash = `/${page.id}`; },
        // 顶栏「首页」那一格：鼠标落上（当前不在首页时）浮出直达面板，键盘 Tab 落上同一条路。
        // 面板本体钉在 body 上，收起与保活由 views/home 管——顶栏只交这一格的矩形与进出事件。
        ...(page.id === "home"
          ? {
            pointerenter: () => openHomeQuick(),
            pointerleave: () => scheduleHomeQuickClose(),
            focus: () => openHomeQuick(),
            blur: () => scheduleHomeQuickClose(),
          }
          : {}),
      },
    }));
  }
}

/** 顶栏「设置」图标位（参考端 studio-app.js 的 initSettingsEntry 同口径）：字形在启动这一轮注入，
 *  与窗口控件同一轮上屏，不等页模块图 —— 顶栏先空一格、过几秒才长出齿轮，就是「刚开窗口少一个入口」。
 *  入口是 index.html 里那枚 `<a href="#/settings">`：路由由 hashchange 接管，页签条不吃这一格宽度。
 *  标题在这里写：切语言走整页刷新，静态那枚中文只是 JS 跑不动时的落点。 */
function initSettingsEntry(): void {
  if (!settingsBtn) return;
  settingsBtn.title = t("设置");
  setIcon(settingsBtn, "gear", 15);
}

/* ---------- 桌面壳窗口层 ----------
 * 自绘标题栏的四个钮 + 顶栏拖动。口径照源桌面端：按下交回壳里的拖动循环（跨 SM_CXDRAG 阈值才算拖动，
 * 最大化 / 全屏不会被单击顶栏打掉）；最大化铺的是当前显示器的工作区矩形（不盖任务栏），状态由壳记，
 * 图标跟着状态走。每一次 invoke 的失败都要看得见 —— 静默失败就是「点了没反应」，最难查。 */

type WinState = { frameless: boolean; maximized: boolean; fullscreen: boolean };

let winState: WinState | null = null;

function wireWindowChrome(): void {
  const core = tauriCore();
  if (!core) {
    // 浏览器直连：没有壳，自绘控件没有落点，整条收起。
    document.body.classList.add("shell-none");
    return;
  }
  const topbar = document.getElementById("topbar")!;
  const controls = document.getElementById("win-controls");
  if (!controls) return;

  const btnMin = el("button", {
    class: "win-btn", text: "—", attrs: { title: t("最小化") },
    on: { click: () => { void shellInvoke(core, "win_minimize"); } },
  });
  const btnMax = el("button", {
    class: "win-btn", text: "□", attrs: { title: t("最大化") },
    on: { click: () => { void shellInvoke(core, "win_maximize").then(applyState); } },
  });
  const btnFull = el("button", {
    class: "win-btn", text: "⛶", attrs: { title: t("全屏（F11）") },
    on: { click: () => { void shellInvoke(core, "win_fullscreen").then(applyState); } },
  });
  const btnClose = el("button", {
    class: "win-btn win-close", text: "×", attrs: { title: t("关闭（退出 Neo Studio）") },
    on: { click: () => { void shellInvoke(core, "quit"); } },
  });
  controls.append(btnMin, btnMax, btnFull, btnClose);

  function applyState(got: unknown): void {
    const state = got as WinState | null;
    if (!state || typeof state.frameless !== "boolean") return;
    winState = state;
    // 装回系统标题栏：自绘控件让位 —— 最小化 / 最大化 / 关闭系统那套都有。
    document.body.classList.toggle("shell-native", !state.frameless);
    document.body.classList.toggle("shell-fullscreen", state.fullscreen);
    btnMax.textContent = state.maximized ? "❐" : "□";
    btnMax.setAttribute("title", state.maximized ? t("还原") : t("最大化"));
    btnFull.classList.toggle("is-on", state.fullscreen);
    btnFull.setAttribute("title", state.fullscreen ? t("退出全屏（F11）") : t("全屏（F11）"));
  }

  void shellInvoke(core, "win_state").then(applyState);

  topbar.addEventListener("mousedown", (e) => {
    if (e.button !== 0) return;
    const target = e.target as HTMLElement;
    if (target.closest("button, input, select, textarea, a, .nav-btn")) return;
    // 壳在窗口线程里跟完整个拖动循环才返回：promise 落地就是松手。
    void shellInvoke(core, "win_start_drag")
      .then(applyState)
      .finally(() => {
        // 拖动期间页面收不到 mouseup：补一发，别让「按下」的状态卡在页面里。
        document.dispatchEvent(new MouseEvent("mouseup", {
          bubbles: true, button: 0, clientX: e.clientX, clientY: e.clientY,
        }));
      });
  });

  topbar.addEventListener("dblclick", (e) => {
    const target = e.target as HTMLElement;
    if (target.closest("button, input, select, textarea, a, .nav-btn")) return;
    // 全屏时双击顶栏 = 退出全屏（源桌面端口径）；其余走最大化 / 还原。
    void shellInvoke(core, winState?.fullscreen ? "win_fullscreen" : "win_maximize").then(applyState);
  });

  window.addEventListener("keydown", (e) => {
    if (e.key !== "F11") return;
    e.preventDefault();
    void shellInvoke(core, "win_fullscreen").then(applyState);
  });
}

/** 页面生效的深浅回报给壳：标题栏与那圈缩放边框跟着换，并落盘给下次开机（源桌面端 set_theme 同口径）。 */
export function reportTheme(theme: string): void {
  const core = tauriCore();
  if (!core) return;
  void shellInvoke(core, "set_theme", { scheme: theme === "light" ? "light" : "dark" });
}

/** 开机把设置里的那档选择落到页面与窗口：引擎没起来就用第一帧那一套（缓存 / 壳注入的深浅），不空等。 */
async function syncTheme(): Promise<void> {
  try {
    const settings = await engine.settings();
    const choice = String(settings.theme ?? "dark");
    mirrorThemeChoice(choice);   // 镜像给浏览器直连的下一发开机
    applyThemeChoice(choice);
  } catch {
    reportTheme(effectiveTheme());
  }
}

/** 装配中的快轮询计时器：只挂一条，就绪即停（常规 5s 轮询由下面的 setInterval 顶着）。 */
let startingPoll: number | null = null;

async function probeEngine(): Promise<void> {
  try {
    const health = await engine.health();
    // 顶栏状态灯只报状态：显存数字不标占用还是空闲反而误导，明细去监控页看。
    setEngineState(health.cuda
      ? t("● 引擎在线")
      : t("● 引擎在线 · CUDA 不可用"), "ok");
    // 顶栏「队列」跟着引擎进出：在线才浮出，离线整块收起（参考端 setQueueOnline 同口径）
    queue?.setOnline(true);
    void refreshCaps();
    // 引擎一在线就把家族表与 lite 清单揽进共用缓存：首页卡片弹窗与生成页开局就有候选，
    // 不用等人点开弹窗才发第一发扫描（那一发在真机是几十秒）
    warmModelLibrary();
  } catch (exc) {
    const err = exc instanceof EngineError ? exc : null;
    // 装配窗口（端口已就绪、引擎在后台线程装）与「已停止」是两件事：阶段话原样上屏，
    // 并用 600ms 的快轮询接住就绪那一发 —— 5 秒一发的常规轮询会让人对着「启动中」干等。
    if (err?.code === "engine_starting") {
      setEngineState(`● ${err.message}`, "warn");
      queue?.setOnline(false);
      if (startingPoll === null) {
        startingPoll = window.setTimeout(() => { startingPoll = null; void probeEngine(); }, 600);
      }
      return;
    }
    // 离线只报状态，不弹错误框：桌面端口径。
    setEngineState(err?.code === "service_unreachable" ? t("● 引擎已停止")
      : `● ${err?.code ?? t("异常")}`, "warn");
    queue?.setOnline(false);
  }
}

/** 能力表的一份缓存：顶栏队列那一行「家族 → 人话」要吃它，页各自有自己那一份读取。 */
let capsCache: Caps | null = null;
async function refreshCaps(): Promise<void> {
  try {
    capsCache = await studio.caps();
  } catch {
    /* 能力表读不到就沿用上一份：队列的家族标签认不出时落回原名，不空屏 */
  }
}

/** 扩展动态页覆盖层：开机拉 /studio/ext/pages，把描述符登记进路由 / 页名门 / 首页卡。
 *  静态注册表不动；拉不到（服务没起 / 没有扩展）什么都不发生，静态页照旧。 */
async function loadExtPages(): Promise<void> {
  const pages = await fetchExtPages();
  if (!pages.length) return;
  for (const page of pages) {
    ROUTES.set(page.id, (host, ctx) => renderExtPage(page, host, ctx));
    registerExtPage(page.id);
    if (page.section) {
      registerExtCard({
        id: page.id,
        section: page.section,
        icon: page.icon || "",
        title: page.title || page.id,
        sub: "",
        target: "page",
        value: page.id,
      });
    }
  }
  // 首页卡变了 / 当前正落在某个扩展页上：重发一次当前页（启动期还没人编辑版式，重画无成本）。
  if (current === "home" || pages.some((page) => page.id === current)) {
    void show(pageFromHash(), ctxFromHash());
  }
}

// 壳注入的深浅先落地：引擎设置到达之前，第一帧就与窗口同色（启动配置里那一套，auto 已由壳按系统落值）。
// 浏览器直连没有这座桥：吃上次选择的缓存 —— index.html 的内联脚本已经钉好底色，这里补齐 data-neo-theme-resolved。
applyThemeChoice(window.__NEO_THEME__ === "light" || window.__NEO_THEME__ === "dark"
  ? window.__NEO_THEME__
  : cachedThemeChoice());

// 语言先解析：顶栏与第一发的页面都按这一套渲染（源端口径：切语言走整页刷新，不在运行时换文案）。
initLang();
// 扩展 API 面先装上：扩展页模块求值时就要摸 __NEO_EXT__（早于 fetchExtPages 的异步落点）。
installExtApi();
buildNav();

/** 画布节点登记：开机拉扩展的节点模块（与页同一枚回包），登记进覆盖层。
 *  登记落在画布页开着的时候：重发一次当前页（菜单与卡面读合成结果，重画即见）。 */
async function loadExtCanvas(): Promise<void> {
  const canvas = await fetchExtCanvas();
  if (!canvas.length) return;
  for (const item of canvas) {
    try {
      const mod = (await import(/* @vite-ignore */ item.module)) as { default?: unknown };
      const report = registerExtNodeTypes(Array.isArray(mod.default) ? mod.default : [], item.id);
      for (const rejected of report.rejected) {
        console.error(`[ext-canvas] ${item.id}: ${rejected}`);
      }
    } catch (exc) {
      console.error(`[ext-canvas] node module failed: ${item.module}`, exc);
    }
  }
  if (current === "canvas") void show("canvas", ctxFromHash());
}
void loadExtCanvas();
initSettingsEntry();
wireWindowChrome();
// 顶栏「队列」：一颗钮 + 弹出面板（参考端 queue-panel 同形态）。离线由 probeEngine 收掉入口。
// 「到该页」交回壳里换页：面板只交页 id，路由怎么落由这里认。
queue = initQueuePanel({
  caps: () => capsCache,
  go: (page) => { location.hash = `/${page}`; },
});
// 顶栏「完成通知」（B3）：铃铛 + 下拉列表；自带 5s 慢轮兜住面板收起时的终态（agent 驱动的作业也在内）。
initNotifications({
  caps: () => capsCache,
  go: (page) => { location.hash = `/${page}`; },
});
/* 命令面板 + 快捷键表（B2）：Ctrl+K 开面板、? 开快捷键表、g 前缀跳页。
   全局动作进注册表（打开队列 / 跳页三发）；页面动作（生成 / 取消 / 停止全部）由各页自己登记，
   重渲染同 id 替换不叠。g 前缀三发标 noPalette：面板里的页面跳转由 registry 的 STUDIO_APPS
   派生（带全名与副题、去当前页），同一目的地不再摆两行 —— g 序列只喂键落与快捷键表。 */
shortcuts.register([
  { id: "palette.open", title: t("命令面板"), keys: "ctrl+k", page: "", run: () => openPalette() },
  { id: "help.shortcuts", title: t("快捷键表"), keys: "?", page: "", run: () => openShortcutHelp() },
  { id: "queue.open", title: t("打开队列"), page: "", run: () => queue?.open() },
  { id: "nav.home", title: t("去首页"), keys: "g h", page: "", noPalette: true, run: () => { location.hash = "/home"; } },
  { id: "nav.image", title: t("去绘图"), keys: "g i", page: "", noPalette: true, run: () => { location.hash = "/image"; } },
  { id: "nav.video", title: t("去视频"), keys: "g v", page: "", noPalette: true, run: () => { location.hash = "/video"; } },
]);
installGlobalShortcuts(shortcuts);
// 输入卡上的「素材库」入口在启动时就接好：编辑页先渲染、素材库页一次没进过也不影响挑素材。
installMaterialPicker();
// 设置页换了深浅：页面、标题栏与那圈缩放边框一起跟上（壳里落盘给下次开机）。
window.addEventListener("neo:theme", (e) => reportTheme((e as CustomEvent<string>).detail ?? "dark"));
// 选了「跟随系统」：系统翻面时页面与窗口一起翻（选死深浅时这里不动）。
watchSystemTheme();
window.addEventListener("hashchange", () => void show(pageFromHash(), ctxFromHash()));
void show(pageFromHash(), ctxFromHash());
void loadExtPages();
void probeEngine();
void syncTheme();
// 首跑引擎环境门（A1）：missing / failed 摆 setup 入口；读不到不拦启动（引擎失败码照旧上屏）。
void checkEngineEnvGate();
// 版本静检（host 驱动更新机制）：有新版本落一条 toast 指路「关于」档；离线 / 查不动静默。
void maybeToastUpdate();
window.setInterval(() => void probeEngine(), 5000);
window.addEventListener("error", (e) => toast(tf("前端异常：{0}", e.message)));
