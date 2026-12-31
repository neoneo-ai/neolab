/**
 * provider-settings.ts — 外部提供方（tela / ComfyUI）引擎设置表单：设置页与预设引导页同一份。
 *
 * 六格就是 settings.ts 的 provider 白名单（comfyui_base_url / comfyui_workflow_path /
 * comfyui_exe / tela_mode / tela_exe / tela_serve_port），全部热生效 —— provider 缝每请求
 * 读设置，不进重启族；保存即落盘，存完状态行重探测（可用性只读探测、不假装）。
 * 两处各写一份就是「改了一处另一处旧」：表单与状态行只此一份实现。
 */
import { engine, EngineError } from "../engine";
import { button, clear, el, field, row, select, textInput, toast } from "../ui";
import { t, tf } from "./i18n";

export interface ProviderSettingsForm {
  /** 表单壳（六格 + 状态行 + ComfyUI 进程控制 + 保存 / 重新探测）。 */
  el: HTMLElement;
  /** 保存六格（落盘 + 状态行重探测）；成功 true，失败 toast 显式码。 */
  save(): Promise<boolean>;
  /** 状态行重探测（注册表面：各家可用性 + 降级明账 + ComfyUI 进程态）。 */
  refresh(): void;
}

/** 注册表 comfyui 行上的常驻管理腿态（host 同一份判据）。 */
interface ComfyProc {
  running: boolean;
  ready: boolean | null;
  port: number;
  started_at: number;
  exe_set: boolean;
}

export function providerSettingsForm(
  cur: Record<string, unknown>,
  only?: "tela" | "comfyui",
): ProviderSettingsForm {
  /* 按引擎拆分（2026-12-20 用户口径：配置按不同的引擎拆）—— 选中哪家只摆那家的格，
   * 保存也只写那家的键（不拿空输入清掉另一家的配置）；设置页不传 only = 六格全摆。 */
  const showComfy = only !== "tela";
  const showTela = only !== "comfyui";
  const comfyUrl = textInput(String(cur.comfyui_base_url ?? ""), {
    placeholder: "http://127.0.0.1:8188",
  });
  const comfyWf = textInput(String(cur.comfyui_workflow_path ?? ""), {
    placeholder: t("workflow.api.json path"),
  });
  const comfyExe = textInput(String(cur.comfyui_exe ?? ""), {
    placeholder: t("留空 = 未设（agent start 显式拒）"),
  });
  const telaExe = textInput(String(cur.tela_exe ?? ""), {
    placeholder: t("留空 = %LOCALAPPDATA%\\tela\\bin\\tela.exe"),
  });
  const telaMode = select([
    { value: "cli", label: t("CLI 一次性（缺省）") },
    { value: "serve", label: t("serve 常驻") },
  ], String(cur.tela_mode ?? "cli"));
  const telaPort = textInput(String(cur.tela_serve_port ?? ""), { type: "number" });
  // serve 只吃 t2va 的警告（2026-12-20 用户口径：直接加警告说明）：形态选 serve 时显式
  // 说破素材模式走 cli，不藏到提交时才吃 provider_mode_unsupported
  const telaServeWarn = el("div", {
    class: "ns-wizard-bad",
    text: t("tela serve 首版只吃文生视频（t2va）：素材模式（首尾帧 / 全参考）走 cli 形态 —— 把上面「tela 形态」切回 cli 并保存再用。"),
  });
  const syncTelaWarn = (): void => { telaServeWarn.hidden = telaMode.value !== "serve"; };
  telaMode.addEventListener("change", syncTelaWarn);
  const status = el("div", { class: "ns-providers-status", text: t("读取中…") });
  // ComfyUI 进程控制行：未启动可以主动起（拉用户点名的启动入口），起了可以停（杀我们拉起的进程树）
  const procRow = el("div", { class: "ns-providers-proc" });

  const comfyFields = showComfy ? [
    field(t("ComfyUI 地址"), comfyUrl,
      t("用户自管实例（缺省 8188）；Studio 永不 bind 该端口，只作客户端连接")),
    field(t("ComfyUI 工作流模板"), comfyWf,
      t("ComfyUI 界面导出 API 格式 JSON（Workflow → Export（API））；Studio 按节点类型填格提交（latent / KSampler / 提示词文本格 / 保存格），多命中或缺命中点名拒；留空 = 缺省图（台架同源 H3 t2v 出厂链）")),
    field(t("ComfyUI 启动入口"), comfyExe,
      t("用户实例启动入口绝对路径（python.exe / launcher）；设了之后 agent 才能 studio_comfyui 起 / 停")),
  ] : [];
  const telaFields = showTela ? [
    field(t("tela 形态"), telaMode,
      t("cli = 一次性进程（简单可靠）；serve = 常驻热态（快，需自管进程）")),
    field(t("tela 路径"), telaExe, t("tela.exe 绝对路径；留空走默认安装位")),
    field(t("tela serve 端口"), telaPort,
      t("serve 形态的监听端口段基准（缺省 18890，避开引擎 18866+ 与 Studio 8765）")),
  ] : [];

  const box = el("div", {}, [
    ...comfyFields,
    ...telaFields,
    ...(showTela ? [telaServeWarn] : []),
    status,
    procRow,
    row([
      button(t("保存"), () => void save(), "primary"),
      button(t("重新探测"), () => refresh()),
    ]),
  ]);
  syncTelaWarn();

  async function save(): Promise<boolean> {
    // 只写摆出来的那几家：拆开后拿空输入清掉另一家的配置就是丢数据
    const patch: Record<string, unknown> = {};
    if (showComfy) Object.assign(patch, {
      comfyui_base_url: comfyUrl.value,
      comfyui_workflow_path: comfyWf.value,
      comfyui_exe: comfyExe.value,
    });
    if (showTela) Object.assign(patch, {
      tela_mode: telaMode.value,
      tela_exe: telaExe.value,
      tela_serve_port: telaPort.value,
    });
    try {
      await engine.saveSettings(patch);
      toast(t("已保存 · 外部提供方配置生效"));
      refresh();
      return true;
    } catch (exc) {
      const err = exc instanceof EngineError ? exc : null;
      toast(`${err?.code ?? "unknown"} · ${err?.message ?? String(exc)}`);
      return false;
    }
  }

  /** 注册表状态行：各家可用性 + 降级明账（探测失败如实上屏，不装绿）。
   *  连不上 = 「未启动」不叫「不可用」—— 只是没起，下面控制行给主动起。
   *  拆格档（only）只说自己那家：设置页按家分 tab 后，别家的状态不在这档噪声。 */
  function refresh(): void {
    status.textContent = t("读取中…");
    engine.providers().then((res) => {
      const rows = only ? res.providers.filter((p) => p.id === only) : res.providers;
      const lines = rows.map((p) => {
        const proc = p.proc;
        const ok = p.available ? t("可用")
          : proc && !proc.running ? t("未启动")
            : proc?.running ? t("启动中…")
              : t("不可用");
        const note = p.available ? "" : describeProviderDetail(p.detail);
        return `${p.id}（${p.mode || "-"}）· ${ok}${note}`;
      });
      status.textContent = lines.join(" · ")
        + (res.external_in_flight ? tf(" · {0}", t("外部作业在途")) : "");
      renderProc(res.providers);
    }).catch((exc) => {
      status.textContent = `${t("探测失败")}: ${exc instanceof Error ? exc.message : String(exc)}`;
    });
  }

  const procBtns = new Map<string, HTMLButtonElement>();
  let procPoll: ReturnType<typeof setInterval> | null = null;

  /** 进程控制行：有 proc 的一家一行（comfyui 恒有；tela 只有 serve 形态有 —— cli 一发
   *  一个进程、没有常驻可起，行上没 proc 就不摆这家）。未启动 → 启动钮（入口 / 件缺就说破，
   *  不点亮按不动的钮）；Studio 拉起的 → 停止（杀我们拉起的整棵进程树）；用户自起的
   *  实例已应答 → 不摆钮。 */
  function renderProc(rows: Array<{ id: string; available: boolean; proc?: ComfyProc }>): void {
    clear(procRow);
    procBtns.clear();
    // 拆开后控制行也只摆选中那家（tela 选中时不摆 ComfyUI 的起 / 停）
    const shown = only ? rows.filter((x) => x.id === only) : rows;
    for (const row of shown) {
      const proc = row.proc;
      if (!proc) continue;
      const tx = procText(row.id);
      const wrap = el("div", { class: "ns-providers-proc-row" });
      if (row.available) {
        if (proc.running) {
          wrap.appendChild(el("span", {
            class: "ns-wizard-note",
            text: proc.ready ? tx.startedReady : tx.startedWaiting,
          }));
          wrap.appendChild(button(t("停止"), () => void doStop(row.id), "ghost"));
        }
        procRow.appendChild(wrap);
        continue;
      }
      if (proc.running) {
        wrap.appendChild(el("span", { class: "ns-wizard-note", text: tx.aliveNotProbe(proc.port) }));
        wrap.appendChild(button(t("停止"), () => void doStop(row.id), "ghost"));
        procRow.appendChild(wrap);
        continue;
      }
      if (!proc.exe_set) {
        wrap.appendChild(el("span", { class: "ns-wizard-note", text: tx.noExe }));
        procRow.appendChild(wrap);
        continue;
      }
      wrap.appendChild(el("span", { class: "ns-wizard-note", text: tx.notStarted }));
      const btn = button(tx.start, () => void doStart(row.id), "primary") as HTMLButtonElement;
      procBtns.set(row.id, btn);
      wrap.appendChild(btn);
      procRow.appendChild(wrap);
    }
  }

  /** 起：第一发等就绪 10 秒（有界）；没就绪就每 2 秒轮询注册表（行上带 proc）盯到就绪
   *  或 90 秒放弃 —— 冷启动常超一发 HTTP 的等待，状态明账上屏，不装。 */
  function doStart(id: string): void {
    if (procPoll !== null) return;
    const btn = procBtns.get(id) ?? null;
    if (btn !== null) { btn.disabled = true; btn.textContent = t("启动中…"); }
    const tx = procText(id);
    const deadline = Date.now() + 90_000;
    let launched = false;
    const finish = (ok: boolean, msg?: string): void => {
      if (procPoll !== null) { clearInterval(procPoll); procPoll = null; }
      if (btn !== null) { btn.disabled = false; btn.textContent = tx.start; }
      if (!ok && msg) toast(msg);
      refresh();
    };
    const tick = async (): Promise<void> => {
      try {
        if (!launched) {
          launched = true;
          const res = id === "tela" ? await engine.telaStart(10_000) : await engine.comfyuiStart(10_000);
          if (res.ready) { finish(true); return; }
          // 拉起了还没就绪：接着轮询盯
        }
        const reg = await engine.providers();
        const row = reg.providers.find((p) => p.id === id);
        if (row?.available) { finish(true); return; }
        if (Date.now() > deadline) { finish(false, tx.notReady); return; }
      } catch (exc) {
        const err = exc instanceof EngineError ? exc : null;
        // 已在飞 = 它起了：接着轮询等就绪，不当错
        if (err?.code === "comfyui_already_running" || err?.code === "tela_serve_already_running") return;
        finish(false, `${err?.code ?? "unknown"} · ${err?.message ?? String(exc)}`);
      }
    };
    void tick();
    procPoll = setInterval(() => void tick(), 2_000);
  }

  async function doStop(id: string): Promise<void> {
    const tx = procText(id);
    try {
      const res = id === "tela" ? await engine.telaStop() : await engine.comfyuiStop();
      toast(res.was_running ? tx.stopped : tx.noProc);
      refresh();
    } catch (exc) {
      const err = exc instanceof EngineError ? exc : null;
      toast(`${err?.code ?? "unknown"} · ${err?.message ?? String(exc)}`);
    }
  }

  refresh();
  return { el: box, save, refresh };
}

/** 常驻进程控制的文案按家给（tela serve 与 comfyui 不是一家名，文案一家一份）。 */
function procText(id: string): {
  startedReady: string; startedWaiting: string; aliveNotProbe: (port: number) => string;
  noExe: string; notStarted: string; start: string; stopped: string; noProc: string; notReady: string;
} {
  if (id === "tela") {
    return {
      startedReady: t("tela serve 已启动（Studio 拉起）· 就绪"),
      startedWaiting: t("tela serve 启动中（Studio 拉起）· 等就绪"),
      aliveNotProbe: (port: number) => tf("tela serve 进程活着但探测不通（端口 {0}）：看路径与日志", port),
      noExe: t("tela serve 未启动 · 找不到 tela.exe：先在上方填「tela 路径」并保存"),
      notStarted: t("tela serve 未启动"),
      start: t("启动 tela serve"),
      stopped: t("tela serve 已停（杀了我们拉起的整棵进程树）"),
      noProc: t("没有 Studio 拉起的 tela serve 进程"),
      notReady: t("tela serve 90 秒还没就绪：看日志与探测明细"),
    };
  }
  return {
    startedReady: t("ComfyUI 已启动（Studio 拉起）· 就绪"),
    startedWaiting: t("ComfyUI 启动中（Studio 拉起）· 等就绪"),
    aliveNotProbe: (port: number) => tf("ComfyUI 进程活着但探测不通（端口 {0}）：看启动入口与日志", port),
    noExe: t("ComfyUI 未启动 · 启动入口未设：先在上方填「ComfyUI 启动入口」并保存"),
    notStarted: t("ComfyUI 未启动"),
    start: t("启动 ComfyUI"),
    stopped: t("ComfyUI 已停（杀了我们拉起的整棵进程树）"),
    noProc: t("没有 Studio 拉起的 ComfyUI 进程"),
    notReady: t("ComfyUI 90 秒还没就绪：看日志与探测明细"),
  };
}

function describeProviderDetail(detail: unknown): string {
  const d = detail as { message?: string; code?: string } | null;
  if (!d || typeof d !== "object") return "";
  return ` · ${d.message || d.code || ""}`;
}