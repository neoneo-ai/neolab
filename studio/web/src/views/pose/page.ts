/**
 * page.ts — 3D 姿势页装配（M13）：画布 = 姿势包自带的 index.html，界面 = 宿主自己铺的两条透明工具条。
 *
 * 形态照参考端 studio/web/pose/pose.js 的宿主面板档（caps.hostUi=true）：姿势包自带的 demo 控件全收起，
 * 画布左上三条（姿势库 / 角色与外观 / 道具）、右上三条（保存姿势 / 导出图组 / 画布状态），弹层一次只留
 * 一扇，Esc / 点弹层外 / 再点同一条钮都关；「姿势库」与「道具」开的是整屏那扇共用弹窗（lib-modal）。
 * 每个动作都经 pose:call 落进页面 —— 桥的名单与后端 pose.py 的 BRIDGE_MESSAGES 逐字同名。
 *
 * 分层（与画布页同一形态）：context.ts 是共享上下文，widgets.ts 是小件工厂，chrome.ts 是两条工具条与
 * 那一叠弹层，library.ts 是姿势库弹窗，props.ts 是道具弹窗，meta.ts 是 meta/list 与画布状态，
 * export.ts 是导出图组与送进编辑页。本页只装配：桥、门禁、状态闸门、生命周期。
 *
 * 三条闸门（「UI 乱七八糟」与「要人工重启/重点」那两件的落点）：
 *   1) 状态回复的形状闸（isPoseStatusShape）：旧后端进程没有这条路由，请求落进 SPA 兜底拿回首页 HTML，
 *      engine.call 把非 JSON 落成 {} —— 200 + {} 一路走下去就是「未安装」。缺包与旧进程两条药方不同，
 *      先过形状闸再谈缺包。
 *   2) 自动重查：缺包 / 后端未就绪 / 旧进程每 4 秒自动重查，重启完自己接上，不靠人工点「重新检查」。
 *   3) 桥看门狗：画布挂上后 15 秒没有 pose:ready 就重载画布一次（只一次），控件不会灰着等死。
 *
 * 姿势库是只读资产：Neo-Studio 用 tools/sync_pose_lib.ps1 把「随包预设 + 本机 pose-lab」并成一份合并
 * 索引（data/pose/lib/index.json），页面只读它；未同步时弹窗出同步指引，不出一个空浏览器。
 * 道具表只有页面 meta/list 那一份，宿主不复刻定义。
 */
import {
  engine,
  type PoseStatus,
} from "../../engine";
import { onPageLeave } from "../../composer";
import { t, tf } from "../../lib/i18n";
import { el, toast } from "../../ui";
import {
  BRIDGE, CALL_TIMEOUT_MS, PHOTO3D_ENGINE_KEY, PHOTO3D_ENGINE_STATIC,
  POSE_DIST_URL, POSE_SANDBOX, PROP_PAGE_KEY, acceptBridgeMessage, isPoseStatusShape,
  parsePoseCaps, requestViaChannel, sceneNameOk, unwrapCallReply,
} from "../../lib/pose-bridge";
import type { PageContext } from "../../lib/registry";
import {
  POSE_BRIDGE_WATCHDOG_MS, POSE_STATUS_POLL_MS, type GateEl, type PoseCtx, type PoseDom, type PoseState,
} from "./context";
import { btn, field, group, row, sel } from "./widgets";
import { createChrome } from "./chrome";
import { createLibraryPanel } from "./library";
import { createPropsPanel } from "./props";
import { applyDefaultLook, paintMeta, paintState } from "./meta";
import { createExportCtl } from "./export";

export async function renderPose(host: HTMLElement, _ctx?: PageContext): Promise<void> {
  host.className = "ns-page ns-pose";
  host.replaceChildren();

  /* ---- 页面状态 ---- */
  let propPageIdx = 0;
  try { propPageIdx = Math.max(0, parseInt(localStorage.getItem(PROP_PAGE_KEY) || "0", 10) || 0); } catch { /* 隐私模式读不到偏好就从第一页开 */ }
  const state: PoseState = {
    canvas: {},
    caps: {},
    metaModels: [],
    propChoices: [],
    sceneNames: [],
    libIndex: null,
    libShown: 0,
    libListShown: 0,
    propPageIdx,
    libCharKey: "",
    libOriginKey: "",
    libGroupKey: "",
    propSourceKey: "",
    pickedProp: "",
    lastExport: null,
    libOn: false,
    panelOn: false,
  };

  /* ---- 共用 DOM：两条工具条由 chrome.ts 造，这一张表装弹层与弹窗共用的控件 ---- */
  const stage = el("div", { class: "ns-pose-stage" });
  const notice = el("div", {
    class: "ns-pose-notice",
    text: t("画布没进宿主面板档（caps.hostUi=false）：后端进程是旧版就重启 Neo-Studio，姿势包是旧版就运行 tools\\sync_pose_dist.ps1 同步最新构建产物。"),
  });
  notice.hidden = true;
  const libGate: GateEl[] = [];
  const panelGate: GateEl[] = [];
  const dom: PoseDom = {
    host,
    stage,
    notice,
    stateBox: el("div", { class: "ns-pose-state" }),
    formatBox: el("div", { class: "ns-pose-formats" }),
    propList: el("div", { class: "ns-pose-list" }),
    modelSel: sel(t("素体"), panelGate),
    lookSel: sel(t("外观"), panelGate),
    viewSel: sel(t("视角"), panelGate),
    sizeSel: sel(t("尺寸"), panelGate),
    poseName: field(t("姿势名")),
    exportLabelInput: field(t("标签（默认 pose）")),
    propName: field(t("道具名（例：椅子 · 回车添加）")),
    btnSavePose: btn(t("存为姿势"), "copy", libGate),
    btnAddMember: btn(t("加素体"), "plus", panelGate),
    btnDelMember: btn(t("删当前素体"), "cross", panelGate),
    btnResetPose: btn(t("重置姿态"), "history", panelGate),
    btnGroundProp: btn(t("落地"), "target", panelGate),
    btnDelProp: btn(t("删道具"), "trash", panelGate),
    btnExportSet: btn(t("导出图组到素材库"), "send", panelGate, " ns-pose-btn-primary"),
    btnShot: btn(t("画布截图"), "image", panelGate),
    btnSendEdit: btn(t("送进图片编辑"), "sparkles", panelGate),
  };

  /* ---- 桥：发 / 请求 / 动作 ---- */
  let frame: HTMLIFrameElement | null = null;
  let renderSeq = 0;

  function postToFrame(type: string, payload: Record<string, unknown> = {}, port?: unknown): void {
    const win = frame?.contentWindow;
    if (!win) return;
    if (port) win.postMessage({ type, ...payload }, window.location.origin, [port as MessagePort]);
    else win.postMessage({ type, ...payload }, window.location.origin);
  }
  /** 向页面要一份回复（动作结果 / 存档内容）：页面不回就超时，面板不被一次点击锁死。 */
  function request(type: string, payload: Record<string, unknown> = {}): Promise<unknown> {
    if (!frame?.contentWindow) return Promise.reject(new Error(t("画布还没就绪")));
    const ch = new MessageChannel();
    return requestViaChannel({
      post: (tp, p, port) => postToFrame(tp, p, port),
      channel: { port1: ch.port1, port2: ch.port2 },
      timeout: (fn, ms) => window.setTimeout(fn, ms),
      clear: (id) => window.clearTimeout(id),
      type,
      payload,
      timeoutMs: CALL_TIMEOUT_MS,
    });
  }
  /** 一个面板动作 → 页面：{ok:false, error} 在这变成异常，调用处只写成功路径。 */
  async function action(name: string, args: Record<string, unknown> = {}): Promise<Record<string, unknown>> {
    return unwrapCallReply(await request(BRIDGE.call, { action: name, args }));
  }

  /* ---- 门禁：libGate 管「读得到本机文件」，panelGate 管「姿势动作打得进画布」 ----
     两层分开：旧姿势包没有宿主命令层，控件摆出来只会在页面里空转（能力不可用就不出控件） */
  function setLib(on: boolean): void {
    state.libOn = on;
    libGate.forEach((n) => { n.disabled = !on; });
    ctx.repaintLibChips();   // chip 每筛一遍重造一颗，门禁翻了要主动补一遍（灰掉的 chip 自己点不动）
  }
  function setPanel(on: boolean): void {
    state.panelOn = on;
    panelGate.forEach((n) => { n.disabled = !on; });
    ctx.paintSendEdit();
  }
  /** 一次动作期间锁控件：桥是异步的，连点会在页面里排成一队；跑完按能力位恢复 */
  async function run(fn: () => Promise<unknown>): Promise<void> {
    setLib(false);
    setPanel(false);
    try { await fn(); } catch (e) { toast(tf("失败：{0}", (e as Error).message)); }
    setLib(true);
    setPanel(state.caps.hostUi === true);
  }
  function refreshScenes(): Promise<void> {
    return engine.poseScenes().then((d) => {
      state.sceneNames = (d.scenes || []).map((s) => s.name);
      ctx.paintPoseList();
    }).catch(() => { state.sceneNames = []; ctx.paintPoseList(); });
  }

  /* ---- 装配：五个模块只认上下文这一张表，跨模块重画由下面这批函数槽接上 ---- */
  const ctx: PoseCtx = {
    dom, state, libGate, panelGate,
    request, action, run, setLib, setPanel,
    paintPropGrid: () => {}, paintLibGrid: () => {}, paintPoseList: () => {},
    paintState: (s) => paintState(ctx, s), paintSendEdit: () => {}, repaintLibChips: () => {},
    libCharRows: () => [], refreshProps: async () => {}, refreshScenes,
    closeLibModal: () => {}, closePropModal: () => {},
  };
  const chrome = createChrome(host);
  const lib = createLibraryPanel(ctx, chrome);
  const props = createPropsPanel(ctx, chrome);
  const exportCtl = createExportCtl(ctx);
  ctx.paintPropGrid = props.paintGrid;
  ctx.paintLibGrid = lib.paintGrid;
  ctx.paintPoseList = lib.paintList;
  ctx.paintSendEdit = exportCtl.paintSendEdit;
  ctx.repaintLibChips = lib.repaintChips;
  ctx.libCharRows = lib.charRows;
  ctx.refreshProps = props.refresh;
  ctx.closeLibModal = () => { if (lib.isOpen()) lib.close(); };
  ctx.closePropModal = () => { if (props.isOpen()) props.close(); };


  /* ---- 弹层里的控件与两条工具条：左边是「看东西」的入口（姿势库与道具直接开整屏弹窗），
     右边是「出东西」的入口。弹层钮是布局入口，不进 libGate/panelGate —— 页面没 ready 时也要
     看得见本机存档清单与画布状态；缺包时两条工具条连弹层一起不出 ---- */
  const popChar = chrome.popPanel({ key: "char", label: t("角色与外观"), iconKey: "user", side: "left" });
  const popSave = chrome.popPanel({ key: "save", label: t("保存姿势"), iconKey: "save", side: "right" });
  const popExport = chrome.popPanel({ key: "export", label: t("导出图组"), iconKey: "send", side: "right" });
  const popState = chrome.popPanel({ key: "state", label: t("画布状态"), iconKey: "info", side: "right" });
  popChar.append(
    group(t("素体"), [row([dom.modelSel, dom.btnAddMember]), row([dom.btnDelMember, dom.btnResetPose])]),
    group(t("外观"), [row([dom.lookSel])]),
  );
  popSave.append(group(t("保存姿势"), [row([dom.poseName, dom.btnSavePose])]));
  popExport.append(group(t("ControlNet 导出"), [
    row([dom.viewSel, dom.sizeSel]),
    dom.formatBox,
    row([dom.exportLabelInput]),
    row([dom.btnExportSet, dom.btnShot]),
    row([dom.btnSendEdit]),
  ]));
  popState.append(notice, dom.stateBox);
  // 顺序照参考端：画布在最前，两条工具条压在画布上，弹层再压一层（弹窗外壳与导入入口挂在最后）
  host.append(stage, chrome.dockL, chrome.dockR, popChar, popSave, popExport, popState,
    lib.modal.el, props.modal.el, lib.fileInput);

  /* ---- 面板动作 → 画布 ---- */
  dom.btnSavePose.onclick = () => void run(async () => {
    const typed = dom.poseName.value.trim();
    if (!typed) { toast(t("请先写姿势名")); dom.poseName.focus(); return; }
    if (!sceneNameOk(typed)) { toast(t("姿势名不能含这些字符：<>:\"/\\|?*，也不能以点号收尾")); return; }
    const reply = await request(BRIDGE.saveScene);
    const scene = (reply as Record<string, unknown>)?.scene ?? reply;
    await engine.poseSceneSave(typed, scene as Record<string, unknown>);
    dom.poseName.value = "";
    await refreshScenes();
    toast(tf("姿势已保存：{0}", typed));
  });
  dom.btnAddMember.onclick = () => void run(() => action("member/add", dom.modelSel.value ? { key: dom.modelSel.value } : {}).then(paintState.bind(null, ctx)));
  dom.btnDelMember.onclick = () => void run(() => action("member/remove").then(paintState.bind(null, ctx)));
  dom.btnResetPose.onclick = () => void run(() => action("scene/reset").then(paintState.bind(null, ctx)));
  dom.lookSel.onchange = () => void run(() => action("look/set", { key: dom.lookSel.value }));
  // 素体下拉就是「换当前素体」：换完基座筛选跟着走，库里显示的始终是套得进当前素体的那一批
  dom.modelSel.onchange = () => void run(async () => {
    if (!dom.modelSel.value) return;
    await action("model/set", { key: dom.modelSel.value });
    // 库里没有挂在这一具基座上的姿态时不动筛选：挑一个 chip 行里没有的 key 等于把筛选清成「全部基座」
    if (lib.charRows().some((r) => r.key === dom.modelSel.value)) state.libCharKey = dom.modelSel.value;
    state.canvas.model = dom.modelSel.value;
    lib.paintGrid();
  });

  /** 本机 pose/scenes/ 的 JSON 读进来直接套上画布：文件选择器只吃 .json，读失败说清楚是哪一发 */
  lib.fileInput.onchange = () => void run(async () => {
    const file = lib.fileInput.files?.[0];
    if (!file) return;
    const text = await new Promise<string>((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result || ""));
      reader.onerror = () => reject(new Error(t("读文件失败")));
      reader.readAsText(file);
    });
    lib.fileInput.value = "";
    await action("scene/apply", { scene: JSON.parse(text) as Record<string, unknown> });
    toast(t("已套用本机姿势文件"));
  });

  /* ---- 自动重查与桥看门狗 ---- */
  let pollTimer = 0;
  let watchdogTimer = 0;
  let watchdogFired = false;
  let readySeen = false;

  function startPoll(): void {
    if (pollTimer) return;
    pollTimer = window.setTimeout(() => { pollTimer = 0; void render(); }, POSE_STATUS_POLL_MS);
  }
  function stopPoll(): void {
    if (pollTimer) window.clearTimeout(pollTimer);
    pollTimer = 0;
  }
  function armWatchdog(): void {
    window.clearTimeout(watchdogTimer);
    watchdogTimer = window.setTimeout(() => {
      if (readySeen || watchdogFired || !frame) return;
      watchdogFired = true;
      frame.src = frame.src;   // 桥没接上：重载画布一次，控件不该灰着等死
    }, POSE_BRIDGE_WATCHDOG_MS);
  }
  function stopWatchdog(): void {
    window.clearTimeout(watchdogTimer);
    watchdogTimer = 0;
  }
  /** 主题与语言镜像给画布（画布自带的那点文案跟着宿主走）。 */
  function sendTheme(): void {
    postToFrame(BRIDGE.theme, {
      caps: state.caps,
      lang: document.documentElement.lang || "zh-CN",
      theme: document.documentElement.getAttribute("data-neo-theme") || "dark",
    });
  }


  /* ---- 桥的入站：只认本页这张 iframe 的同源消息，桥外的 postMessage 一律丢 ---- */
  const onMessage = (event: MessageEvent): void => {
    if (!acceptBridgeMessage(
      { source: event.source, origin: event.origin, data: event.data },
      frame?.contentWindow ?? null, window.location.origin,
    )) return;
    if (event.data?.type === BRIDGE.ready) {
      readySeen = true;
      stopWatchdog();
      setLib(true);
      sendTheme();
      if (state.caps.hostUi !== true) {
        // 旧姿势包没有宿主命令层：面板说明缺什么，不摆点了只会空转的控件
        notice.hidden = false;
        return;
      }
      notice.hidden = true;
      setPanel(true);
      action("meta/list").then(async (m) => {
        paintMeta(ctx, m);
        await applyDefaultLook(ctx, m);
      }).catch((e: Error) => toast(tf("读取姿势元数据失败：{0}", e.message)));
      void props.refresh();
      return;
    }
    if (event.data?.type === BRIDGE.state) paintState(ctx, event.data.state as Record<string, unknown>);
  };
  window.addEventListener("message", onMessage);

  async function render(): Promise<void> {
    const seq = ++renderSeq;
    stage.replaceChildren(el("div", { class: "ns-pose-hint", text: t("读取姿势状态…") }));
    setLib(false);
    setPanel(false);
    chrome.setChrome(false);
    frame = null;
    readySeen = false;
    stopWatchdog();
    let got: PoseStatus | null = null;
    try { got = await engine.poseStatus(); } catch { got = null; }
    if (seq !== renderSeq) return;   // 轮询与手动重查会排出一队渲染：旧回复不许把画布盖回提示卡
    // 形状闸：旧后端进程没有这条路由，请求落进 SPA 兜底拿回首页 HTML，engine.call 把非 JSON 落成 {}。
    // 200 + {} 一路走下去就是「未安装」——那一发真该说的是「后端进程是旧版，重启它」，两条药方不许混
    if (!got || !isPoseStatusShape(got)) {
      chrome.setChrome(false);
      startPoll();
      stage.replaceChildren(el("div", { class: "ns-pose-empty" }, [
        el("h3", { text: t("姿势状态读不到") }),
        el("p", { text: t("后端进程是旧版（没有这条状态路由）或未就绪：重启 Neo-Studio 后端，重启后端后每 4 秒自动重查，页面自己会接上。") }),
      ]));
      return;
    }
    state.caps = parsePoseCaps(got);
    if (!got.installed) {
      // 缺包要说清楚缺什么、怎么装：iframe 直接指向不存在的入口页只剩白屏
      chrome.setChrome(false);
      startPoll();
      stage.replaceChildren(el("div", { class: "ns-pose-empty" }, [
        el("h3", { text: t("3D 姿势未安装") }),
        el("p", { text: got.hint || t("未找到姿势包：运行 tools\\sync_pose_dist.ps1 同步构建产物。") }),
      ]));
      return;
    }
    chrome.setChrome(true);
    // 挂帧之前钉引擎偏好：页面 iframe 与宿主页同源，这条偏好就是它开局要读的那一条
    try { localStorage.setItem(PHOTO3D_ENGINE_KEY, PHOTO3D_ENGINE_STATIC); } catch { /* 隐私模式写不进，页面按自己的默认档开局 */ }
    frame = el("iframe", {
      class: "ns-pose-frame",
      attrs: { title: t("3D 姿势"), src: POSE_DIST_URL, sandbox: POSE_SANDBOX },
    }) as HTMLIFrameElement;
    stage.replaceChildren(frame);
    armWatchdog();
    void refreshScenes();
    void lib.loadIndex();
  }

  setPanel(false);
  void render();

  /* ---- 离开本页就收干净：桥的监听、两条定时器、两条弹层的全局监听与两扇弹窗全落回原样，
     画布里的 WebGL 上下文不留在后台吃显存 ---- */
  onPageLeave(() => {
    stopPoll();
    stopWatchdog();
    window.removeEventListener("message", onMessage);
    chrome.detach();
    lib.close();
    props.close();
    chrome.closePop();
    frame = null;
    renderSeq++;   // 在途的状态请求回来不再改这一页的版面
  });
}

