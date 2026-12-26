/**
 * llm-settings.ts — LLM 链接口配置表单：设置页「模型（LLM）」与预设引导页「LLM」步同一份。
 *
 * 面板不受能力闸门限制：闸门关着的时候，正是把密钥填进去的地方。
 * 密钥只进不出 —— 读侧只有掩码（api_key_masked），写侧「留空 = 保留原值」由后端认（llm.py 的 save_config）。
 * 只发改过的那几格（lib/llm-view.ts 的 llmConfigPatch）：整份交回会把没动的档一起钉死。
 *
 * 表单形态照参考端 llm-setting.js：这一档摆哪几格由后端下发的元数据决定 ——
 * 本机服务（LM Studio / Ollama）不鉴权，密钥格收起；model_mode=dropdown 的档模型名只出下拉
 * （本机端点自己管模型装载，让人手填一发列表里没有的名字是让人猜）；有预设端点的把地址折进
 * 「自定义端点」，用户改过的自动展开，不把自定义端点藏起来。
 *
 * 这里只交**内容壳**（无面板外壳）：设置页拿它进 panel 落档表，引导页拿它进引导步 ——
 * 外壳各归各页，表单与状态一份实现（两处各写一份就是「改了一处另一处旧」）。
 */
import {
  EngineError,
  studio,
  type Caps,
  type LlmConfigView,
  type LlmLocalService,
  type LlmModelRow,
} from "../engine";
import {
  button, checkbox, clear, el, errorBox, field, numberInput, row, select, textInput, toast,
} from "../ui";
import { t, tf } from "./i18n";
import {
  LLM_REASONING_OPTIONS, llmAdvancedState, llmConfigPatch, llmDetectSwitchNote, llmEnabled,
  llmGateNote, llmKeyPlaceholder, llmKeyWarn, llmModelMode, llmModelOptions, llmModelsAutoNote,
  llmModelsSkipNote, llmModelsStatus, llmProviderDefaults, llmProviderNote, llmShowApiKey,
  llmVisionNote, pickModelName, shouldFetchModels,
} from "./llm-view";

/** 地址边打字边取列表的去抖：逐字打地址就是逐字发请求，停手 700ms 才发那一发。 */
const MODELS_DEBOUNCE_MS = 700;

/** LLM 设置表单（内容壳）：起手「读取中…」，配置到手铺表单、读不到显式 errorBox。 */
export function llmSettingsForm(): HTMLElement {
  const box = el("div", { class: "ns-llm-settings" }, [
    el("p", { class: "muted", text: t("读取中…") }),
  ]);
  void build(box);
  return box;
}

async function build(box: HTMLElement): Promise<void> {
  let cfg: LlmConfigView;
  try {
    cfg = await studio.llmConfig();
  } catch (exc) {
    const err = exc instanceof EngineError ? exc : null;
    clear(box);
    box.appendChild(errorBox(err?.code ?? "unknown", err?.message ?? String(exc)));
    return;
  }
  // 读取中 placeholder 收掉再铺表单（主表单 clear-then-build 同款口径）
  clear(box);

  const gate = el("div", { class: "ns-llm-gate" });
  // 供应商列表盒（Kilo Code 口径：选 / 改名 / 删 / 添都在列表里做）：原生 select 摆不下
  // 逐行钮，自造列表盒 —— 每行名字（点了选中），自定义档行内改名 / 删，末项「添加自定义
  // 提供商」；地址 / 密钥 / 模型名仍走主表单（后端落进生效那枚），列表只管「哪枚档、怎么管档」
  let providerId = cfg.provider;
  const pickerTrigger = el("button", { class: "ns-llm-picker-trigger", attrs: { type: "button" } });
  const pickerList = el("div", { class: "ns-llm-picker-list", attrs: { hidden: "" } });
  const pickerBox = el("div", { class: "ns-llm-picker" }, [pickerTrigger, pickerList]);
  const closePicker = (): void => { pickerList.hidden = true; };
  pickerTrigger.addEventListener("click", () => {
    if (pickerList.hidden) { paintPicker(); pickerList.hidden = false; } else closePicker();
  });
  // 列表外点一下收起（表单换页重铺，监听随 detached 自摘不累积）
  const onDocClick = (e: MouseEvent): void => {
    if (!pickerBox.isConnected) { document.removeEventListener("click", onDocClick); return; }
    if (!pickerBox.contains(e.target as Node)) closePicker();
  };
  document.addEventListener("click", onDocClick);

  function createCustom(): void {
    const list = cfg.custom_providers || [];
    let n = 1;
    while (list.some((r) => r.id === `p${n}`)) n += 1;
    void saveCustom(
      [...list, { id: `p${n}`, label: tf("自定义 {0}", n), base_url: "", model: "", api_key: "" }],
      `custom:p${n}`,
    );
  }

  /** 列表重铺：预设 + 自定义（自定义行行内改名 / 删）+ 末项添加；trigger 显当前档名。 */
  function paintPicker(): void {
    clear(pickerList);
    const rows = cfg.providers ?? [];
    for (const row of rows) {
      const rowEl = el("div", {
        class: row.id === providerId ? "ns-llm-picker-row on" : "ns-llm-picker-row",
      });
      const pick = el("button", {
        class: "ns-llm-picker-pick", text: row.label, attrs: { type: "button" },
      });
      pick.addEventListener("click", () => {
        pickProvider(row.id);
        closePicker();
      });
      rowEl.appendChild(pick);
      if (row.custom) {
        const customId = row.id.startsWith("custom:") ? row.id.slice(7) : row.id;
        const rename = button(t("改名"), () => {
          const input = textInput(row.label);
          rowEl.replaceChild(input, pick);
          input.focus();
          const commit = (): void => {
            const label = input.value.trim() || row.label;
            void saveCustom(
              (cfg.custom_providers || []).map((r) => (r.id === customId ? { ...r, label } : r)),
              providerId === row.id ? row.id : "",
            );
          };
          input.addEventListener("keydown", (e) => {
            if (e.key === "Enter") { e.preventDefault(); input.blur(); }
          });
          input.addEventListener("blur", commit);
        }, "ghost");
        let armed = false;
        const del = button("✕", () => {
          if (!armed) {
            armed = true;
            del.textContent = t("确认删除");
            return;
          }
          void saveCustom((cfg.custom_providers || []).filter((r) => r.id !== customId), "");
        }, "danger");
        rowEl.append(rename, del);
      }
      pickerList.appendChild(rowEl);
    }
    const add = button(t("添加自定义提供商"), () => {
      createCustom();
      closePicker();
    }, "ghost");
    pickerList.appendChild(add);
    pickerTrigger.textContent = `${rows.find((r) => r.id === providerId)?.label ?? providerId} ▾`;
  }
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

  box.append(gate, el("div", { class: "ns-llm-form" }, [
    group(t("服务商与模型"), [
      row([
        field(t("供应商"), pickerBox),
        field(t("模型名"), modelBox),
      ]),
      providerNote,
      visionNote,
    ]),
    group(t("远程连接"), [keyRow, advanced]),
    // 生成参数默认收起（用户口径 2026-12-20：LLM 设置简化些 —— 主链就是供应商 / 模型 /
    // 密钥三格，生成参数是次级旋钮，点开才改）：折叠的 summary 就是组标题，收起时
    // 面上不剩空组标题（跟「自定义端点」同一道折叠口径）
    el("details", { class: "rs-remote-advanced" }, [
      el("summary", { text: t("生成参数") }),
      el("div", { class: "rs-remote-adv-content" }, [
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
    const id = providerId;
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
  paintPicker();

  // 换档就是换接口：两格跟着供应商档走（自定义档跟档里存着的值），能力说明跟着换，
  // 铺好新档的形态再去新端点取一发列表
  /** 换档：表单三格跟着新档走，列表选中态跟着亮。 */
  function pickProvider(id: string): void {
    providerId = id;
    const preset = llmProviderDefaults(cfg, id);
    urlIn.value = preset.base_url;
    modelIn.value = preset.model;
    modelSel.value = preset.model;
    providerNote.textContent = preset.note;
    paintVisionNote();
    applyProviderShape();
    paintPicker();
    scheduleModels();
  }

  /** 名单写侧：整份一次交回；删掉生效那枚后端会落回出厂档，列表跟着重铺。 */
  async function saveCustom(list: unknown[], selectId = ""): Promise<void> {
    try {
      const res = await studio.llmSaveConfig({ custom_providers: list });
      cfg = res.config;
      paintPicker();
      const known = (cfg.providers ?? []).some((row) => row.id === providerId);
      if (selectId || !known) {
        pickProvider(selectId || cfg.provider);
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
  box.append(row([save, test, models]), status);
  box.appendChild(el("p", {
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
    const modelLocked = llmModelMode(cfg, providerId) === "dropdown" && modelSel.options.length === 0;
    const patch = llmConfigPatch(cfg, {
      provider: providerId,
      base_url: urlIn.value,
      api_key: keyIn.value,
      model: modelValue(),
      temperature: Number(tempIn.value),
      max_tokens: maxIn.value.trim() === "" ? null : Number(maxIn.value),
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
      paintPicker();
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
    if (llmModelMode(cfg, providerId) === "hybrid") {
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

  // 自动检测本机 LLM 服务（哪几家在跑）：进页探一趟。当前档不在跑之列、而有本机服务在跑 →
  // 把表单切到那一档并去取它的模型列表。只动表单这一发，不静默落盘（按保存才写进配置）；
  // 探测失败不打扰（表单照常用当前档）。
  async function autoDetectLocal(): Promise<void> {
    let services: LlmLocalService[];
    try {
      services = (await studio.llmDetect()).services || [];
    } catch {
      return;
    }
    const alive = services.filter((row) => row.alive);
    if (!alive.length) return;
    if (alive.some((row) => row.id === providerId)) return; // 当前档就在跑：不动它
    const target = alive[0];
    pickProvider(target.id);
    status.textContent = llmDetectSwitchNote(target);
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
  void autoDetectLocal();
}