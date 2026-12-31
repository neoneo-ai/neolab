/** 设置页：GET/POST /studio/settings。未知键由服务层显式拒绝，不静默吞。
 *  「手机连接」一栏的类名与文案对齐原桌面端 js/core/pair-access.js + style.css 的 .ns-pair-*。 */
import QRCode from "qrcode";
import {
  agent,
  type AgentAuditEntry,
  EngineError,
  engine,
  openDir,
  studio,
  type DirKind,
  type PairInfo,
  type PairToken,
  type StudioInfo,
} from "../engine";

import { button, checkbox, clear, el, errorBox, field, kv, panel, row, select, textInput, toast, type El } from "../ui";
import { setLang, t, tf } from "../lib/i18n";
import { llmSettingsForm } from "../lib/llm-settings";
import { providerSettingsForm } from "../lib/provider-settings";
import { updateSection } from "../lib/update";
import {
  SETTINGS_PANELS, resolveSettingsTab, settingsAllPanelIds,
  settingsTabHash, settingsTabHint, settingsTabPanels, settingsTabRows,
} from "../lib/settings-view";
import { THEMES, applyThemeChoice, effectiveTheme, mirrorThemeChoice } from "../lib/theme";
import type { PageContext } from "../lib/registry";

/* ---------- 根类设置的「生效来源」与「重启才生效」 ----------
 * 后端逐格给 `*_source`（env / config / packaged / probe / default）：从 0 起步的机器上，
 * 「引擎仓库根 = 本机默认那条」必须看得见它是兜底，不是自己钉过的（源端口径：说清是谁让它生效的）。 */
const ROOT_SOURCE_TEXT: Record<string, string> = {
  env: t("环境变量"),
  config: t("设置里填的"),
  packaged: t("随包目录"),
  probe: t("自动探测"),
  default: t("本机默认"),
};

const RESTART_LABEL: Record<string, string> = {
  data_dir: t("数据目录"),
  model_root: t("模型根"),
  engine_repo: t("引擎仓库根"),
  python: t("引擎解释器"),
  port: t("端口"),
  listen: t("监听"),
};

function rootSourceLine(cur: Record<string, unknown>, key: string): string {
  const src = String(cur[`${key}_source`] ?? "");
  return src ? tf("生效来源：{0}", ROOT_SOURCE_TEXT[src] ?? src) : "";
}

/** 引擎包目录那一行：`<仓库根>/src` 在不在，装配阶段直接吃这一发，缺了就是启动页那条红项。 */
function engineSrcLine(cur: Record<string, unknown>): string {
  return cur.engine_src_ready
    ? tf("引擎包目录：{0}", String(cur.engine_src ?? ""))
    : t("引擎包目录缺失（装配会失败）");
}

/** 与启动快照比对的「改了要重启」清单：后端给键，界面翻成人话；空清单不出这一行。 */
function restartLine(keys: unknown): string {
  const list = Array.isArray(keys) ? keys.map(String) : [];
  if (!list.length) return "";
  return tf("以下改动需重启服务才生效：{0}", list.map((k) => RESTART_LABEL[k] ?? k).join(" / "));
}

export async function renderSettings(host: HTMLElement, ctx?: PageContext): Promise<void> {
  clear(host);

  /* 一张卡：左栏 tab + 右栏内容（参考端 studio/web/studio/style.css 的 .ns-settings 同形态）。
   * 档表在 lib/settings-view.ts —— tab、深链 #/settings?tab=xxx、每一档渲染哪几块面板，
   * 三处共用同一份定义。面板一次全渲染（数据只读一遍），切档只切显隐。
   * 段间那一条细线（.ns-settings-sep）由档表的 group 派生：线里不写字，行数就等于设定项的数目。 */
  let tab = resolveSettingsTab(ctx?.query?.tab);
  const card = el("div", { class: "ns-settings" });
  const strip = el("nav", { class: "ns-settings-tabs" });
  const panels = el("div", { class: "ns-settings-content" });
  const hint = el("p", { class: "ns-settings-hint" });
  panels.appendChild(hint);
  card.append(strip, panels);
  host.appendChild(card);

  for (const row of settingsTabRows()) {
    if (row.sepBefore) strip.appendChild(el("div", { class: "ns-settings-sep" }));
    strip.appendChild(el("button", {
      class: "ns-settings-tab",
      attrs: { type: "button", "data-tab": row.tab.id },
      text: row.tab.label,
      on: { click: () => applyTab(row.tab.id, true) },
    }));
  }

  /** 切档：tab 亮、面板按档显隐、地址栏跟着写深链。
   *  replaceState 不触发 hashchange：写链接不会把这一页重绘一遍，也就不会自循环。 */
  function applyTab(id: string, writeHash: boolean): void {
    tab = resolveSettingsTab(id);
    const want = settingsTabPanels(tab);
    for (const node of Array.from(strip.querySelectorAll<HTMLElement>(".ns-settings-tab"))) {
      node.classList.toggle("active", node.dataset.tab === tab);
    }
    for (const panelId of settingsAllPanelIds()) {
      const node = document.getElementById(panelId);
      if (node) node.hidden = !want.includes(panelId);
    }
    hint.textContent = settingsTabHint(tab);
    if (writeHash) window.history.replaceState(null, "", settingsTabHash(tab));
  }

  /** 面板落位：同一块面板重绘只留一份，落位就按当前档显隐（新渲染的不能漏在档外亮着）。 */
  function mountPanel(node: HTMLElement, id: string): void {
    document.getElementById(id)?.remove();
    node.id = id;
    panels.appendChild(node);
    applyTab(tab, false);
  }

  const form = panel(t("设置"), t("引擎路径、端口与界面深浅 · 改完点保存"));
  mountPanel(form.root, SETTINGS_PANELS.form);
  form.body.appendChild(el("p", { class: "muted", text: t("读取中…") }));

  let cur: Record<string, unknown>;
  try {
    cur = await engine.settings();
  } catch (exc) {
    const err = exc instanceof EngineError ? exc : null;
    clear(form.body);
    form.body.appendChild(errorBox(err?.code ?? "unknown", err?.message ?? String(exc)));
    return;
  }

  const modelRoot = textInput(String(cur.model_root ?? ""));
  const dataDir = textInput(String(cur.data_dir ?? ""), {
    placeholder: t("留空 = 安装目录默认（<安装目录>\\data）"),
  });
  const engineRepo = textInput(String(cur.engine_repo ?? ""));
  const python = textInput(String(cur.python ?? ""), { placeholder: t("留空 = 用桌面壳默认解释器") });
  const port = textInput(String(cur.port ?? 8765), { type: "number" });
  const listen = select([
    { value: "loopback", label: t("仅本机（127.0.0.1）") },
    { value: "lan", label: t("全部网卡（局域网可访问）") },
  ], String(cur.listen ?? "loopback"));
  // 主题与语言不在这一张表单里：参考端各成一档（界面主题 / 界面语言），选完即生效，见 buildTheme / buildLanguage。

  clear(form.body);
  // 根类设置（模型根 / 数据目录 / 引擎仓库根 / 引擎解释器）默认收起：新机器上这四格全是自动探测
  // 或默认兜底，摆四行路径框会让人以为设置页要先填路径才走得通。钉过值（来源 config/env，或
  // 数据目录 / 解释器有值）就自动展开，并在摘要里点名是哪几格——用户钉过的东西必须看得见。
  const pinnedRoots = (s: Record<string, unknown>): string[] => [
    s.model_root_source === "config" || s.model_root_source === "env" ? t("模型根") : null,
    String(s.config_data_dir ?? "") ? t("数据目录") : null,
    s.engine_repo_source === "config" || s.engine_repo_source === "env" ? t("引擎仓库根") : null,
    String(s.python ?? "") ? t("引擎解释器") : null,
  ].filter((v): v is string => Boolean(v));
  const advSummary = el("summary");
  const paintAdvSummary = (s: Record<string, unknown>): void => {
    const pinned = pinnedRoots(s);
    advSummary.textContent = pinned.length
      ? tf("路径与根目录 · 已自定义：{0}", pinned.join(" / "))
      : t("路径与根目录 · 默认自动");
  };
  // 生效来源写进各格提示：用户钉的 / 环境变量钉的 / 探测出来的 / 纯默认兜底，四种情形在界面要分得开
  // 模型库入口（可移植模型根计划 T7c）：模型根指到哪，权重与取件就在模型库页管 ——
  // 设置页给一条直连，新机器从「模型根是默认兜底」一路走到「缺口一键补齐」不用找页签。
  const modelHubEntry = el("div", { class: "ns-settings-modelhub-entry" }, [
    el("span", { class: "muted", text: t("权重与取件在模型库页：缺口一键补齐。") }),
    button(t("去模型库"), () => { location.hash = "#/models"; }),
  ]);
  const advanced = el("details", { class: "ns-settings-adv" }, [
    advSummary,
    el("div", { class: "ns-settings-adv-body" }, [
      field(t("模型根"), modelRoot,
        [t("引擎扫描的模型库根目录"), rootSourceLine(cur, "model_root")].filter(Boolean).join(" · ")),
      modelHubEntry,
      field(
        t("数据目录"),
        dataDir,
        t("输入 / 输出 / 日志 / 配置 / 窗口位置全在这一个目录里；迁移就是挪这个目录。留空 = 安装目录默认（便携 exe 放哪个盘，数据就跟哪个盘）"),
      ),
      dirButtons(),
      field(t("引擎仓库根"), engineRepo,
        [t("引擎仓库位置"), rootSourceLine(cur, "engine_repo"), engineSrcLine(cur)]
          .filter(Boolean).join(" · ")),
      field(t("引擎解释器"), python,
        t("填某个环境的 python.exe 绝对路径（其下要有引擎依赖 torch）；留空 = 桌面壳按 环境变量 → 设置 → .venv → PATH 探测")),
    ]),
  ]) as HTMLDetailsElement;
  paintAdvSummary(cur);
  advanced.open = pinnedRoots(cur).length > 0;
  form.body.appendChild(advanced);
  form.body.appendChild(row([field(t("端口"), port), field(t("监听"), listen)]));
  // 改了要重启的那几格：保存后由后端逐格点名（与启动快照比对），界面不假装当场生效
  const restartBar = el("p", { class: "ns-restart-bar" });
  const paintRestartBar = (keys: unknown): void => {
    const line = restartLine(keys);
    restartBar.textContent = line;
    restartBar.hidden = !line;
  };
  paintRestartBar(cur.restart_required);
  form.body.appendChild(restartBar);
  form.body.appendChild(row([
    button(t("保存"), async () => {
      const patch = {
        model_root: modelRoot.value,
        data_dir: dataDir.value,
        engine_repo: engineRepo.value,
        python: python.value,
        port: Number(port.value),
        listen: listen.value,
      };
      try {
        const res = await engine.saveSettings(patch);
        const need = Array.isArray(res.settings.restart_required) ? res.settings.restart_required : [];
        toast(need.length
          ? tf("已保存 · {0} 需重启服务生效", need.map((k) => RESTART_LABEL[k] ?? k).join(" / "))
          : t("已保存"));
        paintRestartBar(res.settings.restart_required);
        paintAdvSummary(res.settings);
        renderReadonly(res.settings, mountPanel);
        void renderPair(mountPanel);
      } catch (exc) {
        const err = exc instanceof EngineError ? exc : null;
        toast(`${err?.code ?? "unknown"} · ${err?.message ?? String(exc)}`);
      }
    }, "primary"),
  ]));

  renderReadonly(cur, mountPanel);
  void renderPair(mountPanel);
  void renderCaps(mountPanel);
  renderLlm(mountPanel);
  buildProviders(cur, mountPanel);
  buildAgent(cur, mountPanel);
  buildTheme(cur, mountPanel);
  buildLanguage(cur, mountPanel);
  void buildAbout(mountPanel);
  applyTab(tab, false);
}

/* ---------- 界面主题 / 界面语言 / 关于（M11 改版：从「常规」里拆出来各成一档） ----------
 * 形态照参考端：主题 = js/core/theme.js 的 initThemeControl（.ns-theme 单选行 + .ns-theme-status
 * 当前生效 + .ns-theme-hint）；语言 = settings-page.js 的 createLangPanel（.ns-lang 单选行 +
 * .ns-lang-hint，选完即落盘并整页刷新）；关于 = studio-app.js 的 aboutRow（.ns-about-version +
 * .ns-about-rows，一行一路径：标签 / 值 / 复制 / 打开）。参考端这三档都没有保存按钮——选完即生效。 */

/** 单选一行（参考端 .ns-theme-row / .ns-lang-row 同形态）：radio + 文案，选完即生效。 */
function radioRows(
  name: string,
  rowClass: string,
  options: { value: string; label: string }[],
  current: string,
  onChange: (value: string) => void,
): HTMLElement[] {
  return options.map((opt) => {
    const input = el("input", { attrs: { type: "radio", name, value: opt.value } }) as HTMLInputElement;
    input.checked = opt.value === current;
    input.addEventListener("change", () => onChange(opt.value));
    return el("label", { class: rowClass }, [input, el("span", { text: opt.label })]);
  });
}

function buildTheme(cur: Record<string, unknown>, mount: MountPanel): void {
  const box = panel(t("界面主题"), t("深浅色当场生效 · 无边框开关由桌面壳执行"));
  // 这一档选择（auto/light/dark）：后端设置里存的就是它，生效深浅由 applyThemeChoice 落。
  let choice = String(cur.theme ?? "dark");
  const status = el("div", { class: "ns-theme-status" });
  const paintStatus = (): void => {
    status.textContent = tf("当前生效：{0}{1}",
      effectiveTheme() === "light" ? t("浅色") : t("深色"),
      choice === "auto" ? t("（跟随系统）") : "");
  };
  const rows = radioRows("ns-theme", "ns-theme-row",
    THEMES.map((opt) => ({ value: opt.value, label: opt.label })),
    choice, (value) => void saveTheme(value));
  // 无边框开关由桌面壳执行（set_decorations）：浏览器直连没有壳，这一档在那边没有落点，点了说清楚。
  const frameless = select([
    { value: "true", label: t("无边框（自绘标题栏）") },
    { value: "false", label: t("系统标题栏") },
  ], String(cur.frameless ?? true));
  frameless.addEventListener("change", () => void saveFrameless(frameless.value === "true"));
  box.body.append(
    el("div", { class: "ns-theme" }, [
      ...rows,
      status,
      el("div", { class: "ns-theme-hint", text: t("选择后立即生效，不需要刷新；标题栏与边框色跟着换。「跟随系统」= 系统换深浅时页面与窗口一起跟上。") }),
    ]),
    field(
      t("窗口边框"),
      frameless,
      t("无边框 = 顶栏自绘标题栏（拖动 / 最小化 / 最大化 / 全屏）；系统标题栏 = 交回 Windows 那套。改动当场生效"),
    ),
  );
  mount(box.root, SETTINGS_PANELS.theme);
  paintStatus();

  async function saveTheme(value: string): Promise<void> {
    choice = value;
    applyThemeChoice(value);      // 先落视觉：页面与窗口当场翻面
    mirrorThemeChoice(value);     // 浏览器直连的下一发开机吃这一份
    paintStatus();
    try {
      await engine.saveSettings({ theme: value });
      toast(t("已保存 · 界面主题已生效"));
    } catch (exc) {
      const err = exc instanceof EngineError ? exc : null;
      toast(`${err?.code ?? "unknown"} · ${err?.message ?? String(exc)}`);
    }
  }

  async function saveFrameless(on: boolean): Promise<void> {
    try {
      await engine.saveSettings({ frameless: on });
    } catch (exc) {
      const err = exc instanceof EngineError ? exc : null;
      toast(`${err?.code ?? "unknown"} · ${err?.message ?? String(exc)}`);
      return;
    }
    await applyShellFrameless(on);
  }
}

/** 外部提供方一档（P2 双家）：tela / ComfyUI 各成一 tab（预设引导页步内 tab 同一形态：
 *  ns-guide-tabs / ns-guide-tab），各吃共用件的拆格档（only）—— 只摆那家的格、保存只写那家的键、
 *  状态行只说自己那家。改了一处另一处不会旧；保存即落盘（热生效：provider 缝每请求读设置）。 */
function buildProviders(cur: Record<string, unknown>, mount: MountPanel): void {
  const box = panel(t("外部提供方"), t("tela / ComfyUI 两家外部引擎：只作客户端连接 · 用户自装前置"));
  const PROVIDER_TABS = ["tela", "comfyui"] as const;
  const tabBar = el("div", { class: "ns-guide-tabs" });
  const bodies = new Map<string, HTMLElement>();
  const select = (id: string): void => {
    for (const key of PROVIDER_TABS) {
      const tab = tabBar.querySelector<HTMLElement>(`[data-provider="${key}"]`);
      tab?.classList.toggle("on", key === id);
      const body = bodies.get(key);
      if (body) body.hidden = key !== id;
    }
  };
  for (const id of PROVIDER_TABS) {
    tabBar.appendChild(el("button", {
      class: id === PROVIDER_TABS[0] ? "ns-guide-tab on" : "ns-guide-tab",
      attrs: { type: "button", "data-provider": id },
      text: id === "tela" ? "tela" : "ComfyUI",
      on: { click: () => select(id) },
    }));
    const body = el("div", {});
    body.appendChild(providerSettingsForm(cur, id).el);
    bodies.set(id, body);
  }
  box.body.appendChild(tabBar);
  for (const id of PROVIDER_TABS) box.body.appendChild(bodies.get(id) as HTMLElement);
  // 初始落第一档：不先收一次的话两家 body 都摆着（hidden 只在 select 里设）——
  // 「拆 tab」变「两家叠着摆」，正是用户报的那一反。
  select(PROVIDER_TABS[0]);
  box.body.appendChild(el("p", { class: "muted", text: t("许可红线：第三方 = 独立进程/HTTP 服务，neolab 零 import、零源码复制、零随包分发；tela BUSL-1.1（个人/非商业允许，2030 转 Apache），ComfyUI GPL-3.0（HTTP 客户端连接不构成衍生）。详见 docs/third-party-providers.md。") }));
  mount(box.root, SETTINGS_PANELS.providers);
}

/* ---------- Agent 档（3.4 设置卡）：写闸 / 终端子闸 + 审计入口 ----------
 * 两道闸都是热生效的安全开关（每请求读设置）：勾选即落盘，不用重启、也不用走启动设置那张
 * 表单的保存钮。审计 = `<数据根>/logs/agent-audit.jsonl` 的尾（新在前）：agent 调了什么、
 * 成没成、带的什么码一眼可见——写闸关着的显式拒（agent_writes_disabled）也在账上。 */
function buildAgent(cur: Record<string, unknown>, mount: MountPanel): void {
  const box = panel(t("Agent"), t("写闸与终端子闸 · 工具调用审计"));

  let writesOn = Boolean(cur.agent_writes);
  let shellOn = Boolean(cur.agent_shell);
  const status = el("div", { class: "ns-agent-status" });
  const paintStatus = (): void => {
    status.textContent = tf("当前：写闸{0} · 终端子闸{1}",
      writesOn ? t("开") : t("关"), shellOn ? t("开") : t("关"));
  };
  paintStatus();

  /** 一道闸一行：勾选即落盘（热生效）；存失败把勾退回去、显式码上屏（不假装开关拨过去了）。
   *  checkbox() 交回的是 label 壳，勾选状态在壳里那枚 input 上（llm-settings 同口径）。 */
  const gateRow = (
    checkLabel: string,
    hint: string,
    initial: boolean,
    key: "agent_writes" | "agent_shell",
    apply: (on: boolean) => void,
  ): El => {
    let input: HTMLInputElement | null = null;
    const check = checkbox(checkLabel, initial, (on) => {
      apply(on);
      paintStatus();
      engine.saveSettings({ [key]: on }).then(
        () => toast(t("已保存")),
        (exc: unknown) => {
          apply(!on);
          paintStatus();
          if (input) input.checked = !on;
          const err = exc instanceof EngineError ? exc : null;
          toast(`${err?.code ?? "unknown"} · ${err?.message ?? String(exc)}`);
        },
      );
    });
    input = check.querySelector(".ns-checkbox") as HTMLInputElement | null;
    return el("div", { class: "ns-agent-gate" }, [
      check,
      el("span", { class: "field-hint", text: hint }),
    ]);
  };

  box.body.appendChild(gateRow(
    t("允许 agent 写操作（保存 / 删除 / 取件等写工具）"),
    t("缺省关：关着时写工具显式拒 agent_writes_disabled（只读工具不受影响）。热生效：勾选即落盘。"),
    writesOn, "agent_writes",
    (on) => { writesOn = on; },
  ));
  box.body.appendChild(gateRow(
    t("允许 agent 跑本机命令（studio_shell）"),
    t("写闸的子闸：写闸与本闸都开才收命令，任一关着显式拒。缺省关。"),
    shellOn, "agent_shell",
    (on) => { shellOn = on; },
  ));
  box.body.appendChild(status);

  /* 审计入口：尾一条 GET（新在前），刷新钮重读；落点路径原样上屏（找全量去那个文件）。 */
  const auditCount = el("span", { class: "muted" });
  const auditPathLine = el("div", { class: "ns-agent-audit-path" });
  const auditList = el("div", { class: "ns-agent-audit" });
  box.body.appendChild(el("div", { class: "ns-agent-audit-head" }, [
    el("strong", { text: t("最近工具调用审计") }),
    auditCount,
    button(t("刷新"), () => void loadAudit()),
  ]));
  box.body.appendChild(auditPathLine);
  box.body.appendChild(auditList);
  mount(box.root, SETTINGS_PANELS.agent);

  async function loadAudit(): Promise<void> {
    clear(auditList);
    auditList.appendChild(el("p", { class: "muted", text: t("读取中…") }));
    try {
      const res = await agent.audit(50);
      auditPathLine.textContent = tf("审计文件：{0}", res.path);
      auditCount.textContent = res.skipped > 0
        ? tf("共 {0} 条 · 显示 {1} · 跳过坏行 {2}", res.total, res.entries.length, res.skipped)
        : tf("共 {0} 条 · 显示 {1}", res.total, res.entries.length);
      clear(auditList);
      if (!res.entries.length) {
        auditList.appendChild(el("p", { class: "muted", text: t("还没有审计记录") }));
        return;
      }
      for (const entry of res.entries) auditList.appendChild(auditRow(entry));
    } catch (exc) {
      clear(auditList);
      const err = exc instanceof EngineError ? exc : null;
      auditList.appendChild(errorBox(err?.code ?? "unknown", err?.message ?? String(exc)));
    }
  }
  void loadAudit();
}

/** 审计一行：时间 / 工具名 / 成败 / 结果码 / 耗时；detail 补遗进悬浮 title（不当面铺）。 */
function auditRow(entry: AgentAuditEntry): El {
  const ts = String(entry.ts ?? "");
  const tool = String(entry.tool ?? "");
  const ok = entry.ok === true;
  const code = String(entry.code ?? "");
  const ms = Number(entry.ms ?? 0);
  const detail = entry.detail !== undefined ? JSON.stringify(entry.detail) : "";
  return el("div", { class: "ns-agent-audit-row", attrs: { title: detail || tool } }, [
    el("code", { class: "ns-agent-audit-ts", text: ts.slice(0, 19).replace("T", " ") }),
    el("code", { class: "ns-agent-audit-tool", text: tool }),
    el("span", { class: ok ? "chip chip-on" : "chip chip-off", text: ok ? t("成功") : t("失败") }),
    el("code", { class: "ns-agent-audit-code", text: code }),
    el("span", { class: "ns-agent-audit-ms", text: tf("{0} ms", ms) }),
  ]);
}

function buildLanguage(cur: Record<string, unknown>, mount: MountPanel): void {
  const box = panel(t("界面语言"), t("切语言当场生效 · 写进设置并整页刷新"));
  const rows = radioRows("ns-lang", "ns-lang-row", [
    { value: "zh-CN", label: t("简体中文") },
    { value: "en", label: "English" },
  ], String(cur.language ?? "zh-CN"), (value) => void applyLang(value));
  box.body.appendChild(el("div", { class: "ns-lang" }, [
    ...rows,
    el("div", { class: "ns-lang-hint", text: t("选择后立即落盘并整页刷新，界面文案按新语言重建。") }),
  ]));
  mount(box.root, SETTINGS_PANELS.lang);

  /** 先落盘再刷新：刷新会清掉这一页，保存排在后面就是永远存不上。 */
  async function applyLang(value: string): Promise<void> {
    try {
      await engine.saveSettings({ language: value });
    } catch (exc) {
      const err = exc instanceof EngineError ? exc : null;
      toast(`${err?.code ?? "unknown"} · ${err?.message ?? String(exc)}`);
    }
    await setLang(value === "en" ? "en" : "zh");
  }
}

/** 关于里的目录行：值来自 /studio/info，空值那行不出（参考端 renderAboutRows 同口径）。 */
const ABOUT_ROWS: [keyof StudioInfo, string][] = [
  ["data_dir", t("数据目录")],
  ["input_root", t("输入目录")],
  ["out_root", t("输出目录")],
  ["uploads_root", t("上传目录")],
  ["logs_dir", t("日志目录")],
  ["configs_dir", t("配置目录")],
  ["model_root", t("模型根")],
  ["install_root", t("安装目录")],
  ["engine_repo", t("引擎仓库根")],
];

/** 哪几枚目录能从资源管理器打开：桌面壳的 open_dir 只认 data / input / output / logs（浏览器直连没有这座桥，点了说明白），其余只给复制。 */
const ABOUT_OPEN: Partial<Record<keyof StudioInfo, DirKind>> = {
  data_dir: "data",
  input_root: "input",
  out_root: "output",
  logs_dir: "logs",
};

function aboutRow(label: string, value: string, dirKind: DirKind | null): HTMLElement {
  const copy = el("button", {
    class: "ns-about-copy", attrs: { type: "button", title: t("复制") }, text: "⧉",
  });
  copy.addEventListener("click", () => {
    void copyText(value).then((ok) => toast(ok ? t("已复制") : t("复制失败")));
  });
  const kids = [
    el("span", { class: "ns-about-label", text: label }),
    el("code", { class: "ns-about-value", text: value, attrs: { title: value } }),
    copy,
  ];
  if (dirKind) {
    const open = el("button", { class: "ns-about-open", attrs: { type: "button" }, text: t("打开") });
    open.addEventListener("click", () => {
      void openDir(dirKind)
        .then((path) => toast(tf("已在资源管理器打开：{0}", path)))
        .catch((exc: unknown) => {
          const err = exc instanceof EngineError ? exc : null;
          toast(`${err?.code ?? "unknown"} · ${err?.message ?? String(exc)}`);
        });
    });
    kids.push(open);
  }
  return el("div", { class: "ns-about-row" }, kids);
}

/** 桌面壳在不在：与 main.ts 同一判据（壳注入的 __TAURI_INTERNALS__ 在不在）。 */
function inShell(): boolean {
  return typeof (window as unknown as Record<string, unknown>).__TAURI_INTERNALS__ !== "undefined";
}

async function buildAbout(mount: MountPanel): Promise<void> {
  const box = panel(t("关于"), t("版本与目录 · 路径可复制，也能直接在资源管理器打开"));
  const version = el("div", { class: "ns-about-version", text: t("读取中…") });
  const rows = el("div", { class: "ns-about-rows" });
  box.body.append(version, rows);
  // 版本更新段（host 驱动更新机制）：检查 / 下载 / 壳内安装编排都在这段收口。
  box.body.appendChild(updateSection());
  mount(box.root, SETTINGS_PANELS.about);

  try {
    const info = await studio.info();
    // 壳型别前端自己知道（isTauri），后端只报版本与目录
    version.textContent = `Neo Studio ${info.version} · ${inShell() ? t("桌面壳") : t("浏览器直连")}`
      + (info.engine_version ? ` · ${t("引擎")} ${info.engine_version}` : "");
    clear(rows);
    for (const [key, label] of ABOUT_ROWS) {
      const value = String(info[key] ?? "");
      if (!value) continue;
      rows.appendChild(aboutRow(label, value, ABOUT_OPEN[key] ?? null));
    }
  } catch (exc) {
    const err = exc instanceof EngineError ? exc : null;
    version.textContent = "";
    clear(rows);
    rows.appendChild(errorBox(err?.code ?? "unknown", err?.message ?? String(exc)));
  }
}

/* ---------- 本机能力矩阵 ----------
 * M8 之前这一份在首页（首页 = 引擎健康 + 能力矩阵）。首页改成意图卡片页之后搬到这里：
 * 首页说的是「我要做什么」，这一份说的是「这台机器能做什么」。manifest 是 UI 唯一真值，不写死能力。 */

/** 面板落位：由 renderSettings 交出——面板归页签管，谁渲染都要走这一发，新面板不会漏在档外亮着。 */
type MountPanel = (node: HTMLElement, id: string) => void;

const CAP_LABEL: Record<string, string> = {
  t2i: t("文生图"),
  edit_multi_ref: t("多图编辑"),
  img2img: t("图生图"),
  negative_cfg: t("负向提示"),
  lora: "LoRA",
  tae_preview: t("TAE 预览"),
  controlnet: "ControlNet",
  outpaint: t("扩图"),
  mask_edit: t("蒙版编辑"),
  video: t("视频"),
  audio: t("音频"),
  t2va: t("文生视频带声"),
  keyframe_anchors: t("首尾帧锚点"),
  references: t("参考驱动"),
  ref_images: t("参考图"),
  ref_videos: t("参考视频"),
  ref_audios: t("参考音频"),
  latent_upscale: t("潜空间放大"),
};

async function renderCaps(mount: MountPanel): Promise<void> {
  const box = panel(t("本机能力"), t("这台机器能做什么：引擎健康与各家族能力位"));
  box.body.appendChild(el("p", { class: "muted", text: t("读取中…") }));
  mount(box.root, SETTINGS_PANELS.caps);

  try {
    const health = await engine.health();
    box.body.appendChild(kv([
      [t("设备"), health.device],
      ["CUDA", health.cuda ? t("可用") : t("不可用")],
      [t("空闲显存"), `${Math.round(health.vram_free_mib)} MiB`],
      [t("已加载"), String(health.session?.loaded ?? t("无（惰性加载）"))],
      [t("家族"), health.families.join(" / ")],
    ]));
  } catch (exc) {
    const err = exc instanceof EngineError ? exc : null;
    box.body.appendChild(errorBox(err?.code ?? "unknown", err?.message ?? String(exc)));
  }

  try {
    const manifest = await engine.manifest();
    for (const [id, fam] of Object.entries(manifest.families)) {
      const caps = Object.entries(manifest.capabilities[id] ?? {});
      const on = caps.filter(([, v]) => v).map(([k]) => CAP_LABEL[k] ?? k);
      const off = caps.filter(([, v]) => !v).map(([k]) => CAP_LABEL[k] ?? k);
      box.body.appendChild(el("div", { class: "fam" }, [
        el("div", { class: "fam-head" }, [
          el("strong", { text: fam.display }),
          el("span", { class: "tag", text: fam.media === "video" ? t("视频") : t("图片") }),
        ]),
        el("div", { class: "chips" }, [
          ...on.map((label) => el("span", { class: "chip chip-on", text: label })),
          ...off.map((label) => el("span", { class: "chip chip-off", text: label })),
        ]),
      ]));
    }
    box.body.appendChild(el("p", {
      class: "muted",
      text: tf("manifest v{0} · 参考上限 图{1}", manifest.version, manifest.ref_limits.ref_images)
        + tf(" / 视频{0} / 音频{1}", manifest.ref_limits.ref_videos, manifest.ref_limits.ref_audios),
    }));
  } catch (exc) {
    const err = exc instanceof EngineError ? exc : null;
    box.body.appendChild(errorBox(err?.code ?? "unknown", err?.message ?? String(exc)));
  }
}

/** 无边框开关交桌面壳执行（set_decorations）：浏览器直连没有壳，这一档在那边没有落点，明说不装。 */
async function applyShellFrameless(on: boolean): Promise<void> {
  const tauri = (window as unknown as {
    __TAURI__?: { core?: { invoke?: (c: string, a?: object) => Promise<unknown> } };
  }).__TAURI__;
  if (!tauri?.core?.invoke) {
    toast(t("无边框开关只在桌面壳里生效：浏览器直连请用浏览器自己的窗口"));
    return;
  }
  try {
    const res = await tauri.core.invoke("set_frameless", { on }) as { msg?: string };
    toast(res?.msg ?? (on ? t("无边框窗口已开启") : t("已恢复系统标题栏")));
  } catch (exc) {
    const msg = exc instanceof Error ? exc.message : String(exc);
    toast(tf("桌面壳调用失败 set_frameless：{0}", msg));
  }
}

/** 目录快捷入口：桌面壳里开资源管理器；浏览器直连点了就说清楚为什么点不开。 */
function dirButtons(): HTMLElement {
  const kinds: { kind: DirKind; label: string }[] = [
    { kind: "data", label: t("打开数据目录") },
    { kind: "input", label: t("打开输入目录") },
    { kind: "output", label: t("打开输出目录") },
    { kind: "logs", label: t("打开日志目录") },
  ];
  return row(kinds.map(({ kind, label }) => button(label, async () => {
    try {
      toast(tf("已在资源管理器打开：{0}", await openDir(kind)));
    } catch (exc) {
      const err = exc instanceof EngineError ? exc : null;
      toast(`${err?.code ?? "unknown"} · ${err?.message ?? String(exc)}`);
    }
  })));
}

/* ---------- 手机连接 ----------
 * 面板结构照原桌面端 pair-access.js：hint / .ns-pair-qr / .ns-pair-row(.ns-pair-url + 复制) /
 * .ns-pair-refresh / .ns-pair-status。二维码内容 = 一次性令牌链接（5 分钟过期、用过即作废），
 * 倒计时到零自动换码；长期握手直链只作为「扫不了码」的兜底单列一行，不进二维码。 */

let pairTimer: number | null = null;

/** 桌面窗口的页面跑在 http://127.0.0.1（非安全上下文），navigator.clipboard 可能整个不存在；
 *  WebView2 这边 execCommand("copy") 走得通，是复制的兜底出口。 */
async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch { /* 非安全上下文：走 execCommand 兜底 */ }
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.appendChild(ta);
  ta.select();
  let ok = false;
  try { ok = document.execCommand("copy"); } catch { ok = false; }
  ta.remove();
  return ok;
}

function stopPairTimer(): void {
  if (pairTimer !== null) {
    window.clearTimeout(pairTimer);
    pairTimer = null;
  }
}

async function renderPair(mount: MountPanel): Promise<void> {
  stopPairTimer();

  const box = panel(t("手机连接"), t("局域网配对：二维码里是一次性令牌，5 分钟过期"));

  const hint = el("div", {
    class: "ns-pair-hint",
    text: t("手机与电脑连同一个 WiFi，扫码即在手机浏览器里打开 Neo Studio，不需要装 App。"),
  });
  const qrBox = el("div", { class: "ns-pair-qr" });
  const linkIn = el("input", {
    class: "ns-pair-url",
    attrs: { readonly: "true", spellcheck: "false" },
  }) as HTMLInputElement;
  const copyBtn = button(t("复制"), async () => {
    if (!linkIn.value) { toast(t("还没有可复制的配对链接")); return; }
    toast(await copyText(linkIn.value)
      ? t("配对链接已复制，发到手机浏览器地址栏即可打开")
      : t("复制失败，请长按上方链接手动复制"));
  });
  const linkRow = el("div", { class: "ns-pair-row" }, [linkIn, copyBtn]);
  const refreshBtn = button(t("立即刷新二维码"), () => void issue());
  refreshBtn.classList.add("ns-pair-refresh");
  const status = el("div", { class: "ns-pair-status", text: t("读取中…") });
  box.body.append(hint, qrBox, linkRow, refreshBtn, status);
  mount(box.root, SETTINGS_PANELS.pair);

  /** 用 native hidden 收起当前用不了的控件：复制与刷新在没有可复制内容时点了只会失败。 */
  function show({ qr, link, refresh }: { qr: boolean; link: boolean; refresh: boolean }): void {
    qrBox.hidden = !qr;
    linkRow.hidden = !link;
    refreshBtn.hidden = !refresh;
    if (!link) linkIn.value = "";
    if (!qr) clear(qrBox);
  }

  async function issue(): Promise<void> {
    stopPairTimer();
    show({ qr: true, link: true, refresh: true });
    clear(qrBox);
    qrBox.appendChild(el("div", { class: "muted", text: t("出码中…") }));
    status.textContent = t("出码中…");

    let token: PairToken;
    try {
      token = await engine.pairToken();
    } catch (exc) {
      const err = exc instanceof EngineError ? exc : null;
      clear(qrBox);
      qrBox.appendChild(errorBox(err?.code ?? "unknown", err?.message ?? String(exc)));
      status.textContent = t("出码失败，点「立即刷新二维码」重试。");
      return;
    }

    clear(qrBox);
    try {
      // 黑白底写死：跟随主题换色会让手机扫不出来（浅色档 --ns-fg-strong 是近黑，黑底黑码）。
      qrBox.innerHTML = await QRCode.toString(token.pair_url, {
        type: "svg",
        margin: 2,
        width: 190,
        color: { dark: "#000000ff", light: "#ffffffff" },
      });
    } catch (exc) {
      clear(qrBox);
      qrBox.appendChild(errorBox("qr_render_failed", String(exc)));
      status.textContent = t("二维码渲染失败，点「立即刷新二维码」重试。");
      return;
    }

    linkIn.value = token.pair_url;
    tick(token);
  }

  function tick(token: PairToken): void {
    const left = Math.max(0, Math.round(token.expires_at - Date.now() / 1000));
    status.textContent = left > 0
      ? tf("二维码将在 {0} 秒后自动刷新；手机与电脑需保持同一 WiFi。出码地址 {1}。", left, token.lan_ip)
      : t("二维码已过期，点「立即刷新二维码」换一张。");
    if (left <= 0) { void issue(); return; }
    pairTimer = window.setTimeout(() => tick(token), 1000);
  }

  let info: PairInfo;
  try {
    info = await engine.pair();
  } catch (exc) {
    const err = exc instanceof EngineError ? exc : null;
    show({ qr: false, link: false, refresh: false });
    status.textContent = `${err?.code ?? "unknown"} · ${err?.message ?? String(exc)}`;
    return;
  }

  if (info.listen !== "lan" || !info.lan_ip) {
    show({ qr: false, link: false, refresh: false });
    status.textContent = t("未放开局域网监听，手机连不到这台电脑。到「设置 → 监听」选「全部网卡」并保存重启后，这里才会出二维码。");
    return;
  }

  const direct = el("input", {
    class: "ns-pair-url",
    attrs: { readonly: "true", spellcheck: "false" },
  }) as HTMLInputElement;
  direct.value = info.direct_url;
  box.body.appendChild(el("div", { class: "ns-pair-row" }, [
    direct,
    button(t("复制长期直链"), async () => {
      toast(await copyText(info.direct_url)
        ? t("长期直链已复制 · 内含握手令牌，等同本机凭据，别外发")
        : t("复制失败，请长按上方链接手动复制"));
    }),
  ]));
  box.body.appendChild(el("div", {
    class: "ns-pair-status",
    text: t("长期直链带长期握手令牌，扫不了码时手工粘贴用；二维码里只放 5 分钟一次性令牌。"),
  }));

  void issue();
}

function renderReadonly(cur: Record<string, unknown>, mount: MountPanel): void {
  const box = panel(t("当前生效值"), t("安装目录 / 数据目录 / 握手 / 桌面壳"));
  const legacy = Array.isArray(cur.legacy_dirs)
    ? (cur.legacy_dirs as { name: string; path: string; entries: number }[])
    : [];
  box.body.appendChild(kv([
    [t("安装目录"), String(cur.install_root ?? "-")],
    [t("数据目录"), String(cur.data_dir ?? "-")],
    [t("输入目录"), String(cur.input_root ?? "-")],
    [t("输出目录"), String(cur.out_root ?? "-")],
    [t("日志目录"), String(cur.logs_dir ?? "-")],
    [t("配置目录"), String(cur.configs_dir ?? "-")],
    [t("模型根"), String(cur.model_root ?? "-")],
    [t("监听"), String(cur.listen ?? "loopback")],
    [t("端口"), String(cur.port ?? "-")],
  ]));
  // 回落与旧版遗留目录：发生了才占行，不占行就是没发生。
  const notes: [string, string][] = [];
  if (cur.data_dir_note) notes.push([t("目录回落"), String(cur.data_dir_note)]);
  if (legacy.length > 0) {
    notes.push([t("旧版遗留目录"), legacy.map((d) => tf("{0}（{1} 项）", d.path, d.entries)).join(" · ")]);
  }
  if (notes.length > 0) box.body.appendChild(kv(notes));
  const tauri = (window as unknown as { __TAURI__?: { core?: { invoke?: (c: string, a?: object) => Promise<unknown> } } }).__TAURI__;
  if (tauri?.core?.invoke) {
    tauri.core.invoke("studio_status").then((value) => {
      const v = value as {
        backend_pid?: number;
        port?: number;
        install_dir?: string;
        data_root?: string;
        data_root_note?: string;
      };
      box.body.appendChild(kv([
        [t("桌面壳 · 引擎 PID"), v.backend_pid ?? t("未拉起")],
        [t("桌面壳 · 握手端口"), v.port ?? t("未就绪")],
        [t("桌面壳 · 安装目录"), v.install_dir ?? "-"],
        [t("桌面壳 · 数据目录"), v.data_root ?? "-"],
      ]));
    }).catch(() => toast(t("桌面壳状态读取失败（浏览器直连模式属正常）")));
  }
  mount(box.root, SETTINGS_PANELS.readonly);
}


/* ---------- 模型（LLM）：三条链的接口配置（M11） ----------
 * 表单本体在 lib/llm-settings.ts —— 预设引导页「LLM」步吃同一份（不写第二份）；
 * 这一页只落外壳：panel + 档表落位。密钥只进不出、只发改过的那几格等口径见共用件头注。 */

function renderLlm(mount: MountPanel): void {
  const box = panel(t("模型（LLM）"), t("三条链的接口与密钥 · 密钥只写进数据目录，不出本机"));
  box.body.appendChild(llmSettingsForm());
  mount(box.root, SETTINGS_PANELS.llm);
}
