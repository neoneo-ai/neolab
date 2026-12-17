/** 设置页：GET/POST /studio/settings。未知键由服务层显式拒绝，不静默吞。
 *  「手机连接」一栏的类名与文案对齐原桌面端 js/core/pair-access.js + style.css 的 .ns-pair-*。 */
import QRCode from "qrcode";
import {
  EngineError,
  engine,
  openDir,
  studio,
  type Caps,
  type DirKind,
  type LlmConfigView,
  type LlmModelRow,
  type PairInfo,
  type PairToken,
  type StudioInfo,
} from "../engine";

import { button, checkbox, clear, el, errorBox, field, kv, numberInput, panel, row, select, textInput, toast } from "../ui";
import { setLang, t, tf } from "../lib/i18n";
import {
  LLM_REASONING_OPTIONS, llmAdvancedState, llmConfigPatch, llmEnabled, llmGateNote, llmKeyPlaceholder,
  llmKeyWarn, llmModelMode, llmModelOptions, llmModelsAutoNote, llmModelsSkipNote, llmModelsStatus,
  llmProviderDefaults, llmProviderNote, llmProviderOptions, llmShowApiKey, llmVisionNote,
  pickModelName, shouldFetchModels,
} from "../lib/llm-view";
import {
  SETTINGS_PANELS, resolveSettingsTab, settingsAllPanelIds,
  settingsTabHash, settingsTabHint, settingsTabPanels, settingsTabRows,
} from "../lib/settings-view";
import { THEMES, applyThemeChoice, effectiveTheme, mirrorThemeChoice } from "../lib/theme";
import type { PageContext } from "../lib/registry";

/** 地址边打字边取列表的去抖：逐字打地址就是逐字发请求，停手 700ms 才发那一发。 */
const MODELS_DEBOUNCE_MS = 700;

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
  const advanced = el("details", { class: "ns-settings-adv" }, [
    advSummary,
    el("div", { class: "ns-settings-adv-body" }, [
      field(t("模型根"), modelRoot,
        [t("引擎扫描的模型库根目录"), rootSourceLine(cur, "model_root")].filter(Boolean).join(" · ")),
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
  void renderLlm(mountPanel);
  void buildProviders(cur, mountPanel);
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

/** 外部提供方一档（P2 双家）：ComfyUI 地址 / tela 形态与路径 / serve 端口 + 注册表状态。
 *  保存即落盘（热生效：provider 缝每请求读设置，不进重启族）；状态行只读探测、不假装。 */
async function buildProviders(cur: Record<string, unknown>, mount: MountPanel): Promise<void> {
  const box = panel(t("外部提供方"), t("tela / ComfyUI 两家外部引擎：只作客户端连接 · 用户自装前置"));
  const comfyUrl = textInput(String(cur.comfyui_base_url ?? ""), {
    placeholder: "http://127.0.0.1:8188",
  });
  const comfyWf = textInput(String(cur.comfyui_workflow_path ?? ""), {
    placeholder: "D:\\...\\workflow.api.json",
  });
  const comfyUnet = textInput(String(cur.comfyui_unet ?? ""), {
    placeholder: "MiniMaxH3\\minimax_h3_fl2va_pruned_int8_convrot.safetensors",
  });
  const comfyClip = textInput(String(cur.comfyui_clip ?? ""), {
    placeholder: "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
  });
  const comfyVae = textInput(String(cur.comfyui_vae ?? ""), {
    placeholder: "minimax_h3_video_vae_fp16.safetensors",
  });
  const comfyAudioVae = textInput(String(cur.comfyui_audio_vae ?? ""), {
    placeholder: "minimax_h3_audio_vae_fp32.safetensors",
  });
  const telaExe = textInput(String(cur.tela_exe ?? ""), {
    placeholder: t("留空 = %LOCALAPPDATA%\\tela\\bin\\tela.exe"),
  });
  const telaMode = select([
    { value: "cli", label: t("CLI 一次性（缺省）") },
    { value: "serve", label: t("serve 常驻") },
  ], String(cur.tela_mode ?? "cli"));
  const telaPort = textInput(String(cur.tela_serve_port ?? ""), { type: "number" });
  const status = el("div", { class: "ns-providers-status", text: t("读取中…") });
  box.body.append(
    field(t("ComfyUI 地址"), comfyUrl,
      t("用户自管实例（缺省 8188）；Studio 永不 bind 该端口，只作客户端连接")),
    field(t("ComfyUI 工作流模板"), comfyWf,
      t("ComfyUI 界面导出 API 格式 JSON（Workflow → Export（API））；Studio 按节点类型填格提交（latent / KSampler / 提示词文本格 / 保存格），多命中或缺命中点名拒；留空 = 缺省图（台架同源 H3 t2v 出厂链）")),
    field(t("ComfyUI unet 名"), comfyUnet,
      t("实例 extra_model_paths 平面下的相对名；留空 = 台架基线缺省")),
    field(t("ComfyUI 文本编码器名"), comfyClip, t("同上；CLIPLoader 的 clip_name")),
    field(t("ComfyUI 视频 VAE 名"), comfyVae, t("同上；VAELoader 的 vae_name")),
    field(t("ComfyUI 音频 VAE 名"), comfyAudioVae, t("同上；音频 VAELoader 的 vae_name")),
    field(t("tela 形态"), telaMode,
      t("cli = 一次性进程（简单可靠）；serve = 常驻热态（快，需自管进程）")),
    field(t("tela 路径"), telaExe, t("tela.exe 绝对路径；留空走默认安装位")),
    field(t("tela serve 端口"), telaPort,
      t("serve 形态的监听端口段基准（缺省 18890，避开引擎 18866+ 与 Studio 8765）")),
    status,
    row([button(t("保存"), async () => {
      try {
        await engine.saveSettings({
          comfyui_base_url: comfyUrl.value,
          comfyui_workflow_path: comfyWf.value,
          comfyui_unet: comfyUnet.value,
          comfyui_clip: comfyClip.value,
          comfyui_vae: comfyVae.value,
          comfyui_audio_vae: comfyAudioVae.value,
          tela_mode: telaMode.value,
          tela_exe: telaExe.value,
          tela_serve_port: telaPort.value,
        });
        toast(t("已保存 · 外部提供方配置生效"));
        void renderProviderStatus(status);
      } catch (exc) {
        const err = exc instanceof EngineError ? exc : null;
        toast(`${err?.code ?? "unknown"} · ${err?.message ?? String(exc)}`);
      }
    }, "primary")]),
    el("p", { class: "muted", text: t("许可红线：第三方 = 独立进程/HTTP 服务，neolab 零 import、零源码复制、零随包分发；tela BUSL-1.1（个人/非商业允许，2030 转 Apache），ComfyUI GPL-3.0（HTTP 客户端连接不构成衍生）。详见 docs/third-party-providers.md。") }),
  );
  mount(box.root, SETTINGS_PANELS.providers);
  void renderProviderStatus(status);
}

/** 注册表状态行：各家可用性 + 降级明账（探测失败如实上屏，不装绿）。 */
async function renderProviderStatus(status: HTMLElement): Promise<void> {
  try {
    const res = await engine.providers();
    const lines = res.providers.map((p) => {
      const ok = p.available ? t("可用") : t("不可用");
      const note = p.available ? "" : describeProviderDetail(p.detail);
      return `${p.id}（${p.mode || "-"}）· ${ok}${note}`;
    });
    status.textContent = lines.join(" · ")
      + (res.external_in_flight ? tf(" · {0}", t("外部作业在途")) : "");
  } catch (exc) {
    status.textContent = `${t("探测失败")}: ${exc instanceof Error ? exc.message : String(exc)}`;
  }
}

function describeProviderDetail(detail: unknown): string {
  const d = detail as { message?: string; code?: string } | null;
  if (!d || typeof d !== "object") return "";
  return ` · ${d.message || d.code || ""}`;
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
 * 面板不受能力闸门限制：闸门关着的时候，这一页正是把密钥填进去的地方。
 * 密钥只进不出 —— 读侧只有掩码（api_key_masked），写侧「留空 = 保留原值」由后端认（llm.py 的 save_config）。
 * 只发改过的那几格（lib/llm-view.ts 的 llmConfigPatch）：整份交回会把没动的档一起钉死。
 *
 * 表单形态照参考端 llm-setting.js：这一档摆哪几格由后端下发的元数据决定 ——
 * 本机服务（LM Studio / Ollama）不鉴权，密钥格收起；model_mode=dropdown 的档模型名只出下拉
 * （本机端点自己管模型装载，让人手填一发列表里没有的名字是让人猜）；有预设端点的把地址折进
 * 「自定义端点」，用户改过的自动展开，不把自定义端点藏起来。 */

async function renderLlm(mount: MountPanel): Promise<void> {
  const box = panel(t("模型（LLM）"), t("三条链的接口与密钥 · 密钥只写进数据目录，不出本机"));
  box.body.appendChild(el("p", { class: "muted", text: t("读取中…") }));
  mount(box.root, SETTINGS_PANELS.llm);

  let cfg: LlmConfigView;
  try {
    cfg = await studio.llmConfig();
  } catch (exc) {
    const err = exc instanceof EngineError ? exc : null;
    box.body.appendChild(errorBox(err?.code ?? "unknown", err?.message ?? String(exc)));
    return;
  }

  const gate = el("div", { class: "ns-llm-gate" });
  const providerSel = select(llmProviderOptions(cfg), cfg.provider);
  // 自定义提供商一排（参考 Kilo 的具名 provider 表）：增 / 改名 / 删 / 切，写侧整份一次交回。
  const customBox = el("div", { class: "ns-llm-custom" });
  const urlIn = textInput(cfg.base_url, { placeholder: "https://api.openai.com/v1" });
  const keyIn = textInput("", { type: "password", autocomplete: "new-password" });
  // 模型名两枚控件（参考端 model_input + model_select）：下拉以列表为准、手填是拉不通时的回退，
  // 同一时刻只显一枚 —— 手填框在列表到了之后还亮着，是让人填一发端点不认的名字
  const modelSel = select([], cfg.model);
  const modelIn = textInput(cfg.model);
  const modelBox = el("div", { class: "ns-llm-model" }, [modelSel, modelIn]);
  // 供应商那句能力说明 + 视觉能力那一行（只上报，不校验）：端点声明了才说得出，没声明是常态。
  // 参考端同样没有单独的视觉那一格：模型多是文本与视觉一体，反推直接吃上面那发模型名。
  const providerNote = el("p", { class: "ns-llm-note", text: llmProviderNote(cfg) });
  const visionNote = el("p", { class: "ns-llm-vision", text: llmVisionNote(null) });
  const tempIn = numberInput(cfg.temperature, { min: "0", max: String(cfg.limits.temperature_max), step: "0.05" });
  const maxIn = numberInput(cfg.max_tokens, { min: "1", max: String(cfg.limits.max_tokens_max), step: "1" });
  const timeoutIn = numberInput(cfg.timeout, { min: "5", max: String(cfg.limits.timeout_max), step: "1" });
  const proxyIn = textInput(cfg.proxy, { placeholder: t("留空 = 走系统代理") });
  // ui.checkbox 交回的是 label 壳：勾选状态在壳里那枚 input 上，读值要认这一位
  const thinkingIn = checkbox(t("思考模式"), cfg.thinking);
  const thinkingBox = thinkingIn as HTMLElement;
  const thinkingChecked = (): boolean =>
    (thinkingBox.querySelector(".ns-checkbox") as HTMLInputElement | null)?.checked ?? cfg.thinking;
  const effortSel = select(LLM_REASONING_OPTIONS, cfg.reasoning_effort);
  const status = el("div", { class: "ns-llm-status" });
  /** 端点取回的列表：换档与保存后重铺形态时要知道「列表在不在手上」（声明在 applyProviderShape 之前 ——
   *  声明晚于调用就是 TDZ，M10 那一刀的同类）。 */
  let modelRows: LlmModelRow[] = [];

  /** 分组（参考端 formGroup）：组标题压在整组上方，整组收起时标题随行一起收起 ——
   *  两行都藏起来的供应商不剩一个孤零零挂在空组上的标题。 */
  const group = (label: string, rows: Node[]): HTMLElement => el("div", { class: "rs-form-group" }, [
    el("div", { class: "rs-form-group-title", text: label }),
    ...rows,
  ]);

  // 端点栏折进「自定义端点」（参考端 .rs-remote-advanced）：有预设端点的默认收起、点标题展开改写；
  // 无预设的（自定义档）端点必须手填，常显且不给收起入口
  const advSummary = el("summary", { text: t("自定义端点") });
  const advanced = el("details", { class: "rs-remote-advanced" }, [
    advSummary,
    el("div", { class: "rs-remote-adv-content" }, [field(t("接口地址"), urlIn)]),
  ]) as HTMLDetailsElement;
  const keyRow = field(t("API 密钥"), keyIn);

  box.body.append(gate, el("div", { class: "ns-llm-form" }, [
    group(t("服务商与模型"), [
      row([field(t("供应商"), providerSel), field(t("模型名"), modelBox)]),
      field(t("自定义提供商"), customBox),
      providerNote,
      visionNote,
    ]),
    group(t("远程连接"), [keyRow, advanced]),
    group(t("生成参数"), [
      row([
        field(t("温度"), tempIn),
        field(t("最大输出"), maxIn),
        field(t("超时（秒）"), timeoutIn),
      ]),
      row([
        field(t("推理强度"), effortSel),
        field(t("代理"), proxyIn),
        el("div", { class: "field" }, [el("span", { class: "field-label", text: t("思考") }), thinkingIn]),
      ]),
    ]),
  ]));

  /** 当前生效的模型名：下拉可见时以下拉为准（参考端 getModelValue）。 */
  function modelValue(): string {
    return modelSel.style.display !== "none" ? modelSel.value : modelIn.value;
  }

  /** 换档就换形态（参考端 handleProviderChange）：密钥格显不显、端点栏折不折叠、模型名出不出下拉、
   *  占位语写「必填 / 可选 / 已存沿用」，全看后端那一档的元数据，前端不写死供应商名单。
   *  hybrid 档列表在手上时也跟着出下拉 —— 保存之后把刚选好的那一发翻回手填框（还显示旧值）是界面在跟人抢键盘。 */
  function applyProviderShape(): void {
    const id = providerSel.value;
    const showKey = llmShowApiKey(cfg, id);
    keyRow.style.display = showKey ? "" : "none";
    keyIn.placeholder = llmKeyPlaceholder(cfg, id);
    const adv = llmAdvancedState(cfg, id);
    advanced.style.display = "flex";
    advanced.open = adv.open;
    advSummary.style.display = adv.preset ? "" : "none";
    const dropdown = llmModelMode(cfg, id) === "dropdown"
      || (llmModelMode(cfg, id) === "hybrid" && modelRows.length > 0);
    modelSel.style.display = dropdown ? "" : "none";
    modelIn.style.display = dropdown ? "none" : "";
  }
  applyProviderShape();
  paintCustom();

  // 换档就是换接口：两格跟着供应商档走（自定义档跟档里存着的值），能力说明跟着换，
  // 铺好新档的形态再去新端点取一发列表
  providerSel.addEventListener("change", () => pickProvider(providerSel.value));

  /** 换档：表单三格跟着新档走，自定义行的选中态跟着亮。 */
  function pickProvider(id: string): void {
    providerSel.value = id;
    const preset = llmProviderDefaults(cfg, id);
    urlIn.value = preset.base_url;
    modelIn.value = preset.model;
    modelSel.value = preset.model;
    providerNote.textContent = preset.note;
    paintVisionNote();
    applyProviderShape();
    paintCustom();
    scheduleModels();
  }

  /** 供应商下拉重铺：自定义档跟后端下发走（增 / 改名 / 删之后重铺选项）。 */
  function repaintProviderOptions(): void {
    const options = llmProviderOptions(cfg);
    clear(providerSel);
    for (const opt of options) {
      providerSel.appendChild(el("option", { text: opt.label, attrs: { value: opt.value } }));
    }
    if (!options.some((opt) => opt.value === providerSel.value)) providerSel.value = cfg.provider;
  }

  /** 自定义提供商一排：名称 / 用这枚 / 删（按两次）+ 一枚添加。
   *  base_url / api_key / model 三格走上面主表单（后端落进生效那一枚），这里只管名单。 */
  function paintCustom(): void {
    clear(customBox);
    const list = cfg.custom_providers || [];
    for (const entry of list) {
      const id = `custom:${entry.id}`;
      const nameIn = textInput(entry.label, { placeholder: t("名称") });
      nameIn.addEventListener("change", () => {
        void saveCustom(list.map((r) => (r.id === entry.id ? { ...r, label: nameIn.value.trim() || r.id } : r)), id);
      });
      const useBtn = button(t("用"), () => pickProvider(id), id === cfg.provider ? "primary" : "ghost");
      let armed = false;
      const delBtn = button("✕", () => {
        if (!armed) {
          armed = true;
          delBtn.textContent = t("确认删除");
          return;
        }
        void saveCustom(list.filter((r) => r.id !== entry.id));
      }, "danger");
      customBox.appendChild(el("div", { class: "ns-llm-custom-row" }, [nameIn, useBtn, delBtn]));
    }
    customBox.appendChild(button(t("添加自定义提供商"), () => {
      const used = new Set(list.map((r) => r.id));
      let n = 1;
      while (used.has(`p${n}`)) n += 1;
      void saveCustom(
        [...list, { id: `p${n}`, label: tf("自定义 {0}", n), base_url: "", model: "", api_key: "" }],
        `custom:p${n}`,
      );
    }, "ghost"));
  }

  /** 名单写侧：整份一次交回；删掉生效那枚后端会落回出厂档，表单跟着换。 */
  async function saveCustom(list: unknown[], selectId = ""): Promise<void> {
    try {
      const res = await studio.llmSaveConfig({ custom_providers: list });
      cfg = res.config;
      repaintProviderOptions();
      if (selectId || !llmProviderOptions(cfg).some((opt) => opt.value === providerSel.value)) {
        pickProvider(selectId || cfg.provider);
      } else {
        paintCustom();
      }
      status.textContent = t("已保存自定义提供商");
    } catch (exc) {
      const err = exc instanceof EngineError ? exc : null;
      status.textContent = `${err?.code ?? "unknown"} · ${err?.message ?? String(exc)}`;
    }
  }

  const save = button(t("保存"), () => void doSave(), "primary") as HTMLButtonElement;
  const test = button(t("测通一发"), () => void doTest()) as HTMLButtonElement;
  const models = button(t("重新取列表"), () => void doModels(false)) as HTMLButtonElement;
  box.body.append(row([save, test, models]), status);
  box.body.appendChild(el("p", {
    class: "ns-panel-hint",
    text: tf("温度上限 {0} · 最大输出上限 {1} · 超时上限 {2} 秒 · 提示词上限 {3} 字（后端夹取，超了不报错）",
      cfg.limits.temperature_max, cfg.limits.max_tokens_max, cfg.limits.timeout_max, cfg.limits.prompt_chars),
  }));



  /** 闸门那一行：把「三条链现在通不通」写在配置之上，保存之后立刻重读一次。 */
  async function paintGate(): Promise<void> {
    gate.textContent = "";
    let caps: Caps | null = null;
    try { caps = await studio.caps(); } catch { /* 读不到就当没这一发：下面那句把去哪填说明白 */ }
    gate.appendChild(el("span", {
      class: "ns-llm-gate-dot",
      attrs: { "data-on": String(llmEnabled(caps)) },
    }));
    gate.appendChild(el("span", {
      class: "ns-llm-gate-text",
      text: llmEnabled(caps)
        ? t("已就位：生图与生视频页的「增强」「反推」可用")
        : llmGateNote(caps),
    }));
  }
  void paintGate();

  async function doSave(): Promise<void> {
    // 模型名只能从端点列表选的档：列表这一发没取回来时不发模型名（参考端 saveForm 里 dropdown 那一条）
    // —— 服务没起、拉取失败都不该把已保存的那一发覆盖成空
    const modelLocked = llmModelMode(cfg, providerSel.value) === "dropdown" && modelSel.options.length === 0;
    const patch = llmConfigPatch(cfg, {
      provider: providerSel.value,
      base_url: urlIn.value,
      api_key: keyIn.value,
      model: modelValue(),
      temperature: Number(tempIn.value),
      max_tokens: Number(maxIn.value),
      thinking: thinkingChecked(),
      reasoning_effort: effortSel.value,
      timeout: Number(timeoutIn.value),
      proxy: proxyIn.value,
    }, { modelLocked });
    if (!Object.keys(patch).length) { toast(t("没有要保存的改动")); return; }
    save.disabled = true;
    try {
      const res = await studio.llmSaveConfig(patch);
      cfg = res.config;
      keyIn.value = "";
      applyProviderShape();
      paintCustom();
      toast(t("已保存 LLM 配置"));
      // 云厂商必填密钥、表单没填、服务端也没存过才说（参考端 saveForm 末尾那句黄字）：
      // 留空 = 沿用已存，两处都没有才是真缺，不能误报
      const warn = llmKeyWarn(cfg, "");
      status.classList.toggle("ns-llm-warn", Boolean(warn));
      status.textContent = warn || t("密钥只写进数据目录的配置文件：读侧只回掩码");
      void paintGate();
    } catch (exc) {
      const err = exc instanceof EngineError ? exc : null;
      status.classList.remove("ns-llm-warn");
      status.textContent = `${err?.code ?? "unknown"} · ${err?.message ?? String(exc)}`;
    } finally {
      save.disabled = false;
    }
  }

  async function doTest(): Promise<void> {
    test.disabled = true;
    status.textContent = t("正在请求一发…");
    try {
      const res = await studio.llmTest(t("用一句话回答：你是什么模型？"));
      status.textContent = tf("{0} · {1} ms · {2}", res.model, res.latency_ms, res.reply.slice(0, 120));
      void paintGate();
    } catch (exc) {
      const err = exc instanceof EngineError ? exc : null;
      status.textContent = `${err?.code ?? "unknown"} · ${err?.message ?? String(exc)}`;
    } finally {
      test.disabled = false;
    }
  }

  /* 自动取模型列表（M15）：地址一改就去取一发，模型名那格空着（或填着端点里没有的名字）就自动
   * 填上第一发 —— 参考端 llm-setting.js 同形态：拉得到列表就下拉、已存的认不出落第一发，拉不到才手填。
   * 地址与密钥随这一发走（表单里改过地址就能取，不必先保存；密钥只吃这一发，后端不落盘、不回显）。
   * 只认最后一发的结果：地址连改过几回，先发的那一发后到会把列表铺成上一个端点的。 */
  let modelsSeq = 0;
  let modelsTimer: number | null = null;

  function scheduleModels(): void {
    if (modelsTimer !== null) window.clearTimeout(modelsTimer);
    modelsTimer = window.setTimeout(() => void doModels(true), MODELS_DEBOUNCE_MS);
  }

  /** 列表到了就铺两枚控件（参考端 fetchModelsFromUrl + applyRemoteSavedModel）：下拉照参考端文案铺满
   *  （名字 / 大小 / ● 已加载 / 视觉），已存的认得出保住、认不出落第一发（已加载优先）；
   *  hybrid 档拉通了切下拉、拉不通回手填（参考端 refreshOpenAIModelUI）。 */
  function paintModelControls(rows: LlmModelRow[], keep: string): void {
    clear(modelSel);
    for (const opt of llmModelOptions(keep, rows)) {
      modelSel.appendChild(el("option", { text: opt.label, attrs: { value: opt.value } }));
    }
    modelSel.value = rows.length ? pickModelName(rows, keep) : "";
    if (llmModelMode(cfg, providerSel.value) === "hybrid") {
      modelSel.style.display = rows.length ? "" : "none";
      modelIn.style.display = rows.length ? "none" : "";
    }
    paintVisionNote();
  }

  /** 视觉能力那一行（只上报，不校验）：列表里认得出当前这一发就照端点的声明写，
   *  认不出（或还没列表）就是「未声明」—— 未声明不代表不支持，这一行不联动任何钮的可用状态。 */
  function paintVisionNote(): void {
    const id = modelValue().trim();
    const row = modelRows.find((item) => item.id === id);
    visionNote.textContent = llmVisionNote(row ? row.vision ?? null : null);
  }

  async function doModels(auto: boolean): Promise<void> {
    const url = urlIn.value.trim();
    const hasKey = Boolean(keyIn.value.trim() || cfg.api_key_set);
    if (!shouldFetchModels(url, hasKey)) {
      status.textContent = llmModelsSkipNote(url, hasKey);
      return;
    }
    const seq = ++modelsSeq;
    models.disabled = true;
    status.textContent = t("取模型列表…");
    try {
      const res = await studio.llmModels({ base_url: url, api_key: keyIn.value.trim() });
      if (seq !== modelsSeq) return;
      const rows = res.models || [];
      const keep = modelValue().trim();
      const notes = [llmModelsStatus(rows, res.source)];
      if (auto) {
        // 模型名：认得出已存的保住，认不出落第一发（参考端 applyRemoteSavedModel）
        const chosen = rows.length ? pickModelName(rows, keep) : keep;
        const pickedModel = chosen && chosen !== keep ? chosen : "";
        const note = llmModelsAutoNote(pickedModel);
        if (note) notes.push(note);
      }
      modelRows = rows;
      paintModelControls(rows, keep);
      status.textContent = notes.join(" · ");
    } catch (exc) {
      if (seq !== modelsSeq) return;
      const err = exc instanceof EngineError ? exc : null;
      status.textContent = `${err?.code ?? "unknown"} · ${err?.message ?? String(exc)}`;
    } finally {
      if (seq === modelsSeq) models.disabled = false;
    }
  }

  // 进页就取一发；地址边打字边取（停手 700ms 才发，逐字打地址就是逐字发请求）；
  // 密钥改动也重拉一发 —— 参考端同口径：云厂商鉴权接口，换档时首次拉取通常还没有密钥
  urlIn.addEventListener("input", scheduleModels);
  urlIn.addEventListener("change", scheduleModels);
  keyIn.addEventListener("change", scheduleModels);
  keyIn.addEventListener("blur", scheduleModels);
  // 手填改了模型名就重报一次视觉能力：列表里认得出这一发才说得出，认不出落「未声明」
  modelIn.addEventListener("input", paintVisionNote);
  modelSel.addEventListener("change", paintVisionNote);
  void doModels(true);
}
