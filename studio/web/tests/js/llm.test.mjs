/**
 * LLM 链判据（纯逻辑 + 页面契约）：能力闸门 / 配置表单 / 流式帧累计 / 技能下拉。
 *
 * 钉的是 lib/llm-view.ts 那一层（请求与 DOM 在 views/settings.ts 与 composer.ts，不进 Node）：
 *   1) 闸门只认 /studio/caps 的 features.llm —— 后端那枚是「配置文件里有没有密钥」算出来的
 *      （caps.py 抄 llm.has_key()）。前端不写死、不猜：caps 读不到（服务不在）也算没这一发；
 *   2) 密钥只进不出：读侧只有掩码（api_key_masked / api_key_set），写侧「留空 = 保留原值」由后端认
 *      （llm.py 的 save_config）。表单交回的 patch 里不能有空 api_key —— 交空串等于把密钥抹了；
 *   3) 只发改过的那几格：整份交回会把没动的档一起钉死（与模型面板同一口径）；
 *   4) 流式帧分 thinking / content 两条轨：累计器把两条各自攒起来，状态行分报字数，
 *      meta 帧上的 model / usage 进累计器 —— 界面只有一行，不能把「在思考」与「卡住了」说成同一句。
 * 真打接口的三条链（增强 / 反推 / 流式）要密钥，由后端判据 tests/test_llm.py 跑（含流式帧形状与技能进系统位）；本文件只钉纯逻辑与页面契约。
 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import {
  LLM_REASONING_OPTIONS, LLM_TASK_LABEL, applyLlmFrame, createLlmAccumulator, formatModelSize,
  llmAdvancedState, llmConfigPatch, llmDetectSwitchNote, llmEnabled, llmGateNote,
  llmKeyPlaceholder, llmKeyWarn, llmModelMode, llmModelOptions, llmModelsAutoNote,
  llmModelsSkipNote, llmModelsStatus, llmProviderDefaults, llmProviderNote, llmProviderOf,
  llmProviderOptions, llmRequiresKey, llmShowApiKey, llmStreamStatus, llmThinkingVisible,
  llmVisionNote, isCustomProviderId, isLocalEndpointUrl, pickModelName, shouldFetchModels,
  skillOptions, skillSystemNote,
} from "../../.tmp-m7/lib/llm-view.js";

let n = 0;
const ok = (label, fn) => { fn(); n += 1; console.log(`  ok  ${label}`); };
const srcOf = (rel) => readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8");

const CAPS_ON = { features: { llm: true }, limits: {}, flags: {}, version: "1", engine: "neo", mode: "local" };
const CAPS_OFF = { features: { llm: false }, limits: {}, flags: {}, version: "1", engine: "neo", mode: "local" };
const PROVIDERS = [
  { id: "deepseek", label: "DeepSeek", base_url: "https://api.deepseek.com/v1",
    model: "deepseek-chat", note: "文本 + 思考，不吃图",
    show_api_key: true, requires_api_key: true, model_mode: "hybrid" },
  { id: "openai", label: "OpenAI", base_url: "https://api.openai.com/v1",
    model: "gpt-4o-mini", note: "文本 + 视觉",
    show_api_key: true, requires_api_key: true, model_mode: "hybrid" },
  // 本机档（参考端形态）：密钥格收起、模型名只能从端点列表选
  { id: "lmstudio", label: "LM Studio（本机）", base_url: "http://127.0.0.1:1234/v1",
    model: "", note: "本机 LM Studio：不用密钥",
    show_api_key: false, requires_api_key: false, model_mode: "dropdown" },
];
/** 无预设端点的那一档（自定义）：地址必须手填，折叠区不给收起入口。 */
const CUSTOM_ROW = { id: "custom", label: "自定义（OpenAI 兼容）", base_url: "", model: "",
  note: "", show_api_key: true, requires_api_key: false, model_mode: "hybrid" };
const CFG = {
  provider: "deepseek", base_url: "https://api.deepseek.com/v1", model: "deepseek-chat",
  temperature: 0.7, max_tokens: 2048, thinking: false, reasoning_effort: "",
  timeout: 60, proxy: "", title: "", api_key_masked: "sk-…3f", api_key_set: true,
  providers: PROVIDERS,
  limits: { temperature_max: 2, max_tokens_max: 32768, timeout_max: 600, prompt_chars: 8000 },
};
const FORM = {
  provider: "deepseek", base_url: "https://api.deepseek.com/v1", api_key: "", model: "deepseek-chat",
  temperature: 0.7, max_tokens: 2048, thinking: false, reasoning_effort: "",
  timeout: 60, proxy: "",
};

/* ---------------- 闸门 ---------------- */

ok("闸门只认 caps.features.llm：caps 读不到也算没这一发", () => {
  assert.equal(llmEnabled(CAPS_ON), true);
  assert.equal(llmEnabled(CAPS_OFF), false);
  assert.equal(llmEnabled(null), false);
  assert.equal(llmEnabled(undefined), false);
  assert.equal(llmEnabled({}), false);
});

ok("闸门关上那句说清去哪填，闸门开着不给文案", () => {
  assert.equal(llmGateNote(CAPS_ON), "");
  const note = llmGateNote(CAPS_OFF);
  assert.ok(note.includes("密钥"), "闸门文案要说清是密钥没填");
  assert.ok(note.includes("模型（LLM）"), "闸门文案要指到设置页那一面板");
  assert.ok(llmGateNote(null).includes("密钥"), "caps 读不到也给同一句去处");
});

ok("六条任务名都在名单里", () => {
  for (const task of ["enhance", "reverse", "reverse_video", "storyboard", "storyboard_shots", "chat"]) {
    assert.ok(LLM_TASK_LABEL[task], `缺任务名 ${task}`);
  }
});

/* ---------------- 配置表单 ---------------- */

ok("供应商下拉由后端下发的档派生，认不出的档落回第一档", () => {
  const opts = llmProviderOptions(CFG);
  assert.deepEqual(opts.map((o) => o.value), ["deepseek", "openai", "lmstudio"]);
  assert.equal(opts[1].label, "OpenAI");
  assert.deepEqual(llmProviderOptions({ ...CFG, providers: [] }), []);
  assert.equal(llmProviderOf(CFG, "no-such").id, "deepseek", "认不出要落回第一档");
  assert.equal(llmProviderOf({ ...CFG, providers: [] }, "x").id, "deepseek", "空档表也要有出厂回落");
});

ok("换档跟着换的是接口地址 / 模型名两格（加一句能力说明）：没有视觉模型名这一格", () => {
  const preset = llmProviderDefaults(CFG, "openai");
  assert.equal(preset.base_url, "https://api.openai.com/v1");
  assert.equal(preset.model, "gpt-4o-mini");
  assert.ok(preset.note.length > 0, "档上那句说明要带下来");
  assert.equal(preset.vision_model, undefined, "视觉模型名这一格已退役：反推直接吃模型名");
  assert.equal(llmProviderNote(CFG, "deepseek"), "文本 + 思考，不吃图", "能力说明要在设置页摆出来");
});

ok("密钥占位三态：存过说留空=保留，必填档说必填，本机/自建档说可留空", () => {
  const set = llmKeyPlaceholder(CFG);
  assert.ok(set.includes("sk-…3f"), "存过密钥要把掩码摆出来");
  assert.ok(set.includes("留空"), "存过密钥要说清留空是什么下场");
  const required = llmKeyPlaceholder({ ...CFG, api_key_set: false, api_key_masked: "" }, "deepseek");
  assert.ok(required.includes("必填"), "云厂商档要说清必填（留空必 401）");
  const local = llmKeyPlaceholder({ ...CFG, api_key_set: false, api_key_masked: "" }, "lmstudio");
  assert.ok(local.includes("可留空"), "本机服务不鉴权：占位不该逼用户填一格没用的");
  assert.ok(!local.includes("sk-…3f"), "没密钥不编掩码");
});

/* ---------------- 参考端形态（llm-setting.js）：元数据驱动这一档摆哪几格 ---------------- */

ok("供应商元数据驱动表单形态：本机档收密钥格、模型名只出下拉", () => {
  assert.equal(llmShowApiKey(CFG, "deepseek"), true);
  assert.equal(llmShowApiKey(CFG, "lmstudio"), false);
  assert.equal(llmShowApiKey(CFG, "no-such"), true, "认不出的档按显处理：不能把密钥格藏起来");
  assert.equal(llmModelMode(CFG, "lmstudio"), "dropdown");
  assert.equal(llmModelMode(CFG, "deepseek"), "hybrid");
  assert.equal(llmModelMode(CFG, "no-such"), "hybrid", "认不出的档按手填处理：不能出一颗空下拉");
});

ok("自定义端点折叠：有预设默认收起，改过的自动展开，无预设常显", () => {
  const preset = llmAdvancedState(CFG, "deepseek");
  assert.equal(preset.preset, true);
  assert.equal(preset.open, false, "端点与预设一致时收起：默认端点不该白占一行");
  const saved = llmAdvancedState(
    { ...CFG, base_url: "https://ws-9.cn-beijing.maas.aliyuncs.com/compatible-mode/v1" }, "deepseek");
  assert.equal(saved.open, true, "用户改过端点：折叠起来等于把自定义端点藏起来");
  const slash = llmAdvancedState({ ...CFG, base_url: "https://api.deepseek.com/v1/" }, "deepseek");
  assert.equal(slash.open, false, "尾部斜杠不算改过");
  const blank = llmAdvancedState({ ...CFG, providers: [...PROVIDERS, CUSTOM_ROW], base_url: "" }, "custom");
  assert.equal(blank.preset, false);
  assert.equal(blank.open, true, "没有预设端点：地址必须手填，不给收起入口");
});

ok("保存后那句黄字只在两处都没有密钥时说（留空 = 沿用已存，不能误报）", () => {
  assert.equal(llmKeyWarn(CFG, ""), "", "已存密钥：留空是沿用，不该报");
  assert.equal(llmKeyWarn({ ...CFG, api_key_set: false }, "sk-new"), "", "这一发填了密钥：不该报");
  const warn = llmKeyWarn({ ...CFG, api_key_set: false, api_key_masked: "" }, "");
  assert.ok(warn.includes("401"), "云厂商必填：要说清后果，不写「保存失败」");
  assert.equal(llmKeyWarn({ ...CFG, provider: "lmstudio", api_key_set: false }, ""), "", "本机档不收密钥：不该报");
});

ok("模型下拉文案照参考端：名字（id）+ 大小 + ● 已加载 + 视觉", () => {
  const rows = [
    { id: "lm-loaded", name: "Qwen2.5-7B", size: 4000000000, vision: true, loaded: true },
    { id: "lm-cold", size: 900000000, loaded: false },
  ];
  const opts = llmModelOptions("", rows);
  assert.equal(opts[0].value, "lm-loaded", "已加载的排前面");
  assert.ok(opts[0].label.includes("Qwen2.5-7B（lm-loaded）"), "名字与 id 同屏");
  assert.ok(opts[0].label.includes("GB"), "字节数要换算成人类可读");
  assert.ok(opts[0].label.includes("已加载"));
  assert.ok(opts[0].label.includes("视觉"));
  assert.ok(opts[1].label.includes("未加载"), "未加载也可选：本机服务收到请求时按需加载，这里只做状态提示");
  assert.equal(formatModelSize(0), "");
  assert.equal(formatModelSize(512), "512 B");
  assert.equal(formatModelSize(1024 * 1024), "1 MB");
});

ok("dropdown 档列表没取回来时不发模型名：拉取失败不覆盖已保存的那一发", () => {
  const base = { ...CFG, provider: "lmstudio", base_url: "http://127.0.0.1:1234/v1",
    model: "lm-loaded", api_key_set: false, api_key_masked: "" };
  const form = { ...FORM, provider: "lmstudio", base_url: "http://127.0.0.1:1234/v1", model: "" };
  assert.equal(llmConfigPatch(base, form, { modelLocked: true }).model, undefined,
    "服务没起、列表为空时不该把已保存的模型名覆盖成空");
  assert.equal(llmConfigPatch(base, form, { modelLocked: false }).model, "",
    "列表在的时候空串就是用户自己清空的：这一发要落盘");
});

ok("保存只发改过的格：整份交回会把没动的档一起钉死", () => {
  assert.deepEqual(llmConfigPatch(CFG, FORM), {});
  const patch = llmConfigPatch(CFG, {
    ...FORM, temperature: 1.2, thinking: true, model: "deepseek-reasoner", reasoning_effort: "high",
  });
  assert.deepEqual(Object.keys(patch).sort(), ["model", "reasoning_effort", "temperature", "thinking"]);
  assert.equal(patch.temperature, 1.2);
});

ok("空的 api_key 不进 patch：交空串等于把密钥抹了", () => {
  const same = llmConfigPatch(CFG, { ...FORM, base_url: "https://api.deepseek.com/v1/" });
  assert.equal(Object.prototype.hasOwnProperty.call(same, "api_key"), false);
  assert.equal(same.base_url, undefined, "尾部斜杠要洗掉再比：多一个斜杠不算改动");
  const filled = llmConfigPatch(CFG, { ...FORM, api_key: " sk-new " });
  assert.equal(filled.api_key, "sk-new", "交回的密钥要去掉首尾空白");
});

ok("模型下拉去重、不吃空名，当前填的那一发列表里没有也留得住；已加载的排前面", () => {
  const rows = [{ id: "b" }, { id: "a", loaded: true }, { id: "a" }, { id: "" }];
  const opts = llmModelOptions("mine-current", rows);
  assert.deepEqual(opts.map((o) => o.value), ["a", "mine-current", "b"]);
  assert.deepEqual(llmModelOptions("", []).map((o) => o.value), []);
});

/* ---------------- M15 自动获取模型名 ---------------- */

ok("自动填的那一发：已保存的名字在列表里就保住，认不出落已加载的第一发", () => {
  const rows = [{ id: "cold-one" }, { id: "loaded-one", loaded: true }, { id: "loaded-two", loaded: true }];
  assert.equal(pickModelName(rows, "loaded-two"), "loaded-two", "认得出就不动用户填的那一发");
  assert.equal(pickModelName(rows, "gone-model"), "loaded-one", "端点里没有的名字要换掉，不然一发必红");
  assert.equal(pickModelName(rows, ""), "loaded-one", "空框自动落已加载的第一发（冷加载要等几分钟）");
  assert.equal(pickModelName([{ id: "only" }, { id: "" }], ""), "only");
  assert.equal(pickModelName([], ""), "");
});

ok("视觉能力三态只上报：声明支持 / 声明不支持 / 未声明（未声明不等于不支持）", () => {
  assert.ok(llmVisionNote(true).includes("支持视觉"), "端点声明了要照实说");
  assert.ok(llmVisionNote(false).includes("不支持视觉"), "端点声明了不支持也要照实说");
  const undeclared = llmVisionNote(null);
  assert.ok(undeclared.includes("未声明"), "没声明要说「未声明」");
  assert.ok(undeclared.includes("不代表不支持"), "未声明不等于不支持：OpenAI 兼容端点普遍不声明");
  assert.equal(llmVisionNote(undefined), llmVisionNote(null), "缺项与 null 同一句");
});

ok("本机端点认 host（与后端 is_local_endpoint 同口径）：LM Studio / Ollama 取列表不吃密钥", () => {
  for (const url of ["http://localhost:1234/v1", "http://127.0.0.1:11434", "http://192.168.1.9:1234/v1",
                     "http://10.0.0.5:8000/v1", "http://172.20.3.4:8000/v1", "http://box.local:1234/v1",
                     "http://host.docker.internal:1234/v1"]) {
    assert.ok(isLocalEndpointUrl(url), `${url} 该算本机`);
  }
  for (const url of ["https://api.openai.com/v1", "http://172.15.0.5:8000/v1", "http://8.8.8.8/v1", ""]) {
    assert.ok(!isLocalEndpointUrl(url), `${url} 不该算本机`);
  }
});

ok("该不该自动去取：地址像端点才发；远程没密钥就不发（挡在请求前，省一次红字）", () => {
  assert.ok(shouldFetchModels("http://localhost:1234/v1", false), "本机端点没密钥也要取");
  assert.ok(shouldFetchModels("https://api.openai.com/v1", true));
  assert.ok(!shouldFetchModels("https://api.openai.com/v1", false), "远程没密钥：不发这一发");
  assert.ok(!shouldFetchModels("", true));
  assert.ok(!shouldFetchModels("localhost:1234/v1", true), "没写 http:// 的地址不发");
});

ok("状态行报来源与数量；没去取时那句人话说清缺哪一格", () => {
  assert.equal(llmModelsStatus([{ id: "a" }, { id: "b" }], "lmstudio"), "接口回了 2 发模型（LM Studio）");
  assert.equal(llmModelsStatus([], "openai"), "接口回了 0 发模型（OpenAI 兼容）");
  assert.equal(llmModelsStatus([], "who-knows"), "接口回了 0 发模型（未知来源）");
  assert.equal(llmModelsAutoNote("a"), "模型名已选 a");
  assert.equal(llmModelsAutoNote(""), "", "没改动就不报");
  assert.ok(llmModelsSkipNote("", true).includes("http://"));
  assert.ok(llmModelsSkipNote("https://api.openai.com/v1", false).includes("密钥"));
  assert.equal(llmModelsSkipNote("http://localhost:1234/v1", false), "");
});

ok("自动检测切档那句：说清切到了在跑的本机档、保存才生效；要密钥的档补一句", () => {
  const strata = { id: "strata", label: "Strata（本机）", base_url: "http://127.0.0.1:8080/v1",
    alive: true, needs_key: true, models: -1 };
  const note = llmDetectSwitchNote(strata);
  assert.ok(note.includes("Strata（本机）"), "要把在跑的那一档名报出来");
  assert.ok(note.includes("保存后生效"), "要说清这是表单切档、保存才落盘");
  assert.ok(note.includes("要密钥"), "Strata 要密钥：切过去前就说清");
  const ollama = { id: "ollama", label: "Ollama（本机）", base_url: "http://127.0.0.1:11434/v1",
    alive: true, needs_key: false, models: 2 };
  const plain = llmDetectSwitchNote(ollama);
  assert.ok(!plain.includes("要密钥"), "不要密钥的档不报密钥");
  assert.ok(plain.includes("Ollama（本机）"));
});

ok("设置页自动那一发：进页就取、地址改过就取、只认最后一发、取回就自动填（表单住共用件，两处同一份）", () => {
  const settings = srcOf("../../src/lib/llm-settings.ts");
  assert.ok(settings.includes("void doModels(true)"), "进页不自动取，模型名就得手填");
  assert.ok(settings.includes("scheduleModels()"), "换档 / 改地址不去取列表");
  assert.ok(settings.includes("seq !== modelsSeq"), "地址连改几回时，旧端点的回包会把列表铺错");
  assert.ok(settings.includes("base_url: url"), "取列表吃的是表单里那一格地址，不是已保存的");
  assert.ok(settings.includes("pickModelName"), "取回列表不自动填模型名");
  assert.ok(!settings.includes("vision_model"), "设置页不再有视觉模型名这一格（参考端同样没有）");
  assert.ok(!settings.includes("视觉模型名"), "设置页不出现「视觉模型名」这句文案");
  assert.ok(settings.includes("llmVisionNote"), "视觉能力要在设置页上报（只上报不校验）");
  // 设置页与引导页「LLM 设置」步落同一份共用件（不写第二份）
  assert.ok(srcOf("../../src/views/settings.ts").includes("llmSettingsForm()"), "设置页 LLM 档要落共用件");
  assert.ok(srcOf("../../src/lib/preset-guide.ts").includes("llmSettingsForm()"), "引导页 LLM 设置步要落共用件");
});

ok("设置页自动检测本机服务：进页探一趟、当前档不在跑之列就切过去、探测失败不打扰", () => {
  const settings = srcOf("../../src/lib/llm-settings.ts");
  assert.ok(settings.includes("studio.llmDetect("), "设置页要去探测本机服务");
  assert.ok(settings.includes("autoDetectLocal"), "探测落进 autoDetectLocal");
  assert.ok(settings.includes("void autoDetectLocal()"), "进页就探一趟");
  assert.ok(settings.includes("pickProvider(target.id)"), "探到在跑的就切到那一档");
  assert.ok(settings.includes("llmDetectSwitchNote"), "切档要说清（保存后生效）");
  // 当前档就在跑时不动它；只切表单这一发，不静默落盘
  assert.ok(/alive\.some\(\(row\) => row\.id === providerId\)/.test(settings), "当前档在跑就不动");
  assert.ok(!/autoDetectLocal[\s\S]*llmSaveConfig\(/.test(settings), "自动检测不静默落盘（保存才写）");
});

ok("推理强度第一档是「不送这一位」：空串 = 请求体不带这一字段", () => {
  assert.equal(LLM_REASONING_OPTIONS[0].value, "");
  assert.deepEqual(LLM_REASONING_OPTIONS.map((o) => o.value), ["", "low", "medium", "high"]);
});

/* ---------- 多个自定义提供商（参考 Kilo 的具名 provider 表） ---------- */

const CUSTOM_ROW_SPEC = { id: "custom:vllm", label: "My vLLM", base_url: "http://127.0.0.1:9000/v1",
  model: "qwen", note: "", show_api_key: true, model_mode: "hybrid", custom: true };

ok("自定义档进供应商下拉：选项带 custom: 前缀，切档跟着档里存着的值", () => {
  const cfg = { ...CFG, providers: [...PROVIDERS, CUSTOM_ROW_SPEC], provider: "custom:vllm" };
  assert.ok(llmProviderOptions(cfg).some((o) => o.value === "custom:vllm"));
  assert.equal(llmProviderDefaults(cfg, "custom:vllm").base_url, "http://127.0.0.1:9000/v1");
  assert.equal(llmProviderDefaults(cfg, "custom:vllm").model, "qwen");
  assert.ok(isCustomProviderId("custom:vllm"));
  assert.ok(!isCustomProviderId("deepseek"));
});

ok("自定义档必填密钥按本机 / 远程启发式：本机不要、远程要；出厂档不受影响", () => {
  const local = { ...CFG, providers: [CUSTOM_ROW_SPEC], provider: "custom:vllm" };
  const remote = { ...CFG, providers: [{ ...CUSTOM_ROW_SPEC, base_url: "https://gw.example/v1" }], provider: "custom:vllm" };
  assert.equal(llmRequiresKey(local, "custom:vllm"), false);
  assert.equal(llmRequiresKey(remote, "custom:vllm"), true);
  assert.equal(llmRequiresKey(CFG, "openai"), true);
  assert.equal(llmRequiresKey(CFG, "lmstudio"), false);
});

/* ---------------- 流式帧累计 ---------------- */

ok("思考与正文分两条轨攒，空 delta 与未知 kind 不吞字", () => {
  const acc = createLlmAccumulator();
  applyLlmFrame(acc, { kind: "thinking", text: "先想" });
  applyLlmFrame(acc, { kind: "thinking", text: "一下" });
  applyLlmFrame(acc, { kind: "content", text: "正" });
  applyLlmFrame(acc, { kind: "content", text: "文" });
  applyLlmFrame(acc, { text: "没带 kind" });
  applyLlmFrame(acc, { kind: "content", text: "" });
  assert.equal(acc.thinking, "先想一下");
  assert.equal(acc.content, "正文没带 kind", "kind 缺项按正文算（与后端默认一致）");
  assert.equal(llmThinkingVisible(acc), true);
  assert.equal(llmThinkingVisible(createLlmAccumulator()), false, "没思考内容不占位");
});

ok("meta 帧只带 model / usage，不吃成正文", () => {
  const acc = createLlmAccumulator();
  applyLlmFrame(acc, { meta: { model: "deepseek-reasoner", usage: { total_tokens: 42 } } });
  assert.equal(acc.model, "deepseek-reasoner");
  assert.equal(acc.usage.total_tokens, 42);
  assert.equal(acc.content, "");
  assert.equal(acc.thinking, "");
});

ok("流式状态行分报思考与正文字数，收尾带接口回的模型名", () => {
  const acc = createLlmAccumulator();
  assert.ok(llmStreamStatus(acc).includes("正文 0 字"), "起手也要有一句，不能空着让人以为卡住");
  applyLlmFrame(acc, { kind: "thinking", text: "想" });
  applyLlmFrame(acc, { kind: "content", text: "文" });
  const mid = llmStreamStatus(acc);
  assert.ok(mid.includes("思考 1 字") && mid.includes("正文 1 字"));
  applyLlmFrame(acc, { meta: { model: "deepseek-reasoner" } });
  assert.ok(llmStreamStatus(acc).includes("deepseek-reasoner"));
});

/* ---------------- 技能下拉 ---------------- */

const srow = (over = {}) => ({
  id: "skill-a", title: "写实", desc: "", source: "custom", defaults: {}, size: 10, chars: 10,
  modified: 1, read_only: false, category: "custom", tags: [], inputs: [], max_tokens: 0,
  result_key: "", ...over,
});

ok("技能下拉按分类分组：档名作分隔项（选不中），顺序照分类表", () => {
  const rows = [
    srow({ id: "v1", title: "视频增强", category: "video_enhance" }),
    srow({ id: "realistic", title: "写实", category: "image_enhance" }),
    srow({ id: "preset-a", title: "preset-a", source: "presets", read_only: true, category: "image_enhance" }),
    srow({ id: "mine", title: "我的", category: "custom" }),
  ];
  const opts = skillOptions(rows);
  assert.deepEqual(opts.map((o) => o.value), ["", "realistic", "preset-a", "", "v1", "", "mine"],
    "每一组前面一枚档名，顺序照分类表（image_enhance → video_enhance → custom）");
  assert.deepEqual(opts.filter((o) => o.disabled).map((o) => o.label),
    ["图像提示词增强", "视频提示词增强", "自定义"]);
  assert.equal(opts[1].label, "写实（realistic）");
  assert.equal(opts[2].label, "preset-a", "标题就是 id 时不写两遍");
});

ok("隐藏的三类不进技能下拉（本引擎没有模板执行层），认不出的档落 image_enhance 不消失", () => {
  const rows = [
    srow({ id: "gen", title: "生图", category: "image_gen" }),
    srow({ id: "vgen", title: "生视频", category: "video_gen" }),
    srow({ id: "agen", title: "语音", category: "audio_gen" }),
    srow({ id: "odd", title: "怪", category: "made_up" }),
  ];
  const opts = skillOptions(rows);
  assert.deepEqual(opts.filter((o) => !o.disabled).map((o) => o.value), ["odd"],
    "image_gen / video_gen / audio_gen 选了也跑不出东西，不进下拉");
  assert.equal(opts[0].label, "图像提示词增强", "认不出的档落 fallback 那一组，不给一条技能在列表里消失");
  assert.deepEqual(skillOptions([]), []);
});

ok("技能正文取不到时说明白「系统位只剩任务模板」", () => {
  assert.ok(skillSystemNote("", 0).includes("不带技能"));
  assert.ok(skillSystemNote("gone", 0).includes("正文是空的"));
  assert.ok(skillSystemNote("realistic", 320).includes("320"));
});

/* ---------------- 页面契约 ---------------- */

ok("LLM 表单走 studio 的 LLM 四发，密钥输入框是 password 型且不回写", () => {
  const settings = srcOf("../../src/lib/llm-settings.ts");
  for (const call of ["studio.llmConfig(", "studio.llmSaveConfig(", "studio.llmTest(", "studio.llmModels("]) {
    assert.ok(settings.includes(call), `设置页缺 ${call}`);
  }
  assert.ok(settings.includes('type: "password"'), "密钥输入框必须是 password 型");
  assert.ok(settings.includes("llmConfigPatch("), "保存必须走只发改动的那一发");
  assert.ok(!/llmSaveConfig\(\s*cfg\s*\)/.test(settings), "不能把整份配置交回去");
  assert.ok(settings.includes("keyIn.value = \"\""), "保存成功之后要把密钥输入框清空（不回显掩码）");
});

ok("生成页的 LLM 入口认 caps 闸门：闸门关着不铺钮，生图页不铺增强 / 反推，存提示词不吃闸门", () => {
  const composer = srcOf("../../src/composer.ts");
  assert.ok(composer.includes("studio.caps()"), "胶囊要自己读 caps");
  assert.ok(composer.includes("llmEnabled(caps)"), "胶囊要认 llmEnabled");
  assert.ok(composer.includes('hidden: "true"'), "caps 读到之前胶囊默认收起");
  /* 生图是纯文生图：按生成之前根本没有成片可反推，写细也不该塞在写提示词的那一行里。
     这一页的提示词入口收成一副一体胶囊（文字入口 + 骰子 + 保存小钮），
     存提示词是本地动作 —— 不该被 LLM 闸门收起。 */
  const image = srcOf("../../src/views/image.ts");
  assert.ok(image.includes("chipGroup("), "生图页的提示词入口没收成一体胶囊");
  assert.ok(image.includes("studio.promptsSave("), "生图页缺存为提示词");
  assert.ok(!image.includes("llmChip("), "生图页不该吃 LLM 胶囊（存提示词不吃 LLM）");
  assert.ok(!image.includes("studio.llmEnhance("), "生图页不该接增强（写细在出片 / 编辑 / 提示词库那几页）");
  assert.ok(!image.includes("studio.llmReverse("), "生图页不该接图片反推（这一发还没有成片）");
  assert.ok(!/label: t\("增强"\)/.test(image), "生图页 chip 行里铺着增强胶囊");
  assert.ok(!/label: t\("反推"\)/.test(image), "生图页 chip 行里铺着反推胶囊");
  /* 出片页不吃「增强 / 反推」胶囊：写细归提示词库那几页，视频反推有自己的一页（逐帧上屏那一条）。
     提示词入口收成与生图页同一副一体胶囊（文字入口吃视频池 + 骰子 + 保存小钮），全是本地动作。 */
  const video = srcOf("../../src/views/video.ts");
  assert.ok(video.includes("chipGroup("), "出片页的提示词入口没收成一体胶囊");
  assert.ok(/chipGroup\(\{[^}]*label: t\("提示词"\)/.test(video), "出片页的提示词入口没有文字档");
  assert.ok(/openPresetPicker\(\{[^}]*kind: "video"/.test(video), "出片页的提示词入口不吃视频池");
  assert.ok(video.includes("studio.promptsSave("), "出片页缺存为提示词");
  assert.ok(!video.includes("llmChip("), "出片页不该吃 LLM 胶囊（存提示词不吃 LLM）");
  assert.ok(!video.includes("studio.llmEnhance("), "出片页不该接增强（写细在提示词库那几页）");
  assert.ok(!video.includes("studio.llmReverseVideo("), "出片页不该接视频反推（反推有自己的一页）");
  assert.ok(!/label: t\("增强"\)/.test(video), "出片页 chip 行里铺着增强胶囊");
  assert.ok(!/label: t\("反推"\)/.test(video), "出片页 chip 行里铺着反推胶囊");
  assert.ok(!/label: t\("存为提示词"\)/.test(video), "出片页还铺着「存为提示词」文字胶囊");
});

console.log(`\n LLM 判据：${n} 条全绿`);
