/**
 * LLM 链的纯逻辑（M11）—— 闸门、配置表单、流式帧累计都在这一层，DOM 留给 views。
 *
 * 三条口径：
 * 1. **闸门只读 `/studio/caps` 的 `features.llm`。** 后端那一枚是「配置文件里有没有密钥」算出来的
 *    （`caps.py` 抄 `llm.has_key()`），前端不写死、不猜：没密钥就不出按钮，
 *    后端同一处给 409 `llm_key_missing` —— 界面与后端挡的是同一件事。
 * 2. **密钥只进不出。** 读侧只有掩码（`api_key_masked`），写侧「留空 = 保留原值」由后端认，
 *    表单把整份配置交回去时不会顺手把密钥抹空。
 * 3. **只发改过的那几格。** 与模型面板同一口径：整份交回会把没动的档一起钉死。
 *
 * 这一层不吃 DOM、不吃 fetch —— 判据能在 Node 里跑（tests/js/m11-llm.test.mjs）。
 */
import { t, tf } from "./i18n";
import type { Caps, LlmConfigView, LlmFrame, LlmLocalService, LlmModelRow, LlmProviderSpec, SkillRow } from "../engine";
import { SKILL_GEN_CATEGORIES, groupSkillRows, skillCategoryOf } from "./skills-view";

/** 六条任务的入口名（与后端 `llm.py` 的 TASK_SYSTEMS 同名单）。 */
export type LlmTask = "enhance" | "reverse" | "reverse_video" | "storyboard" | "storyboard_shots" | "chat";

/** 本机 / 局域网主机名（与后端 `llm.py` 的 LOCAL_HOST_NAMES / PRIVATE_IPV4_RE 同一口径）：
 *  取模型列表时本机端点不吃密钥，前端挡在发请求之前，状态行才说得出「为什么没去取」。 */
const LOCAL_HOST_NAMES = new Set(["localhost", "0.0.0.0", "::1", "host.docker.internal"]);
const PRIVATE_IPV4_RE = /^(?:10\.|192\.168\.|172\.(?:1[6-9]|2\d|3[01])\.|169\.254\.|127\.)/;

/** 列表是从哪一条口取的（后端 `list_endpoints` 的 kind）。 */
export const LLM_SOURCE_LABEL: Record<string, string> = {
  lmstudio: "LM Studio",
  ollama: "Ollama",
  openai: t("OpenAI 兼容"),
};

export const LLM_TASK_LABEL: Record<LlmTask, string> = {
  enhance: t("提示词增强"),
  reverse: t("图片反推"),
  reverse_video: t("视频反推"),
  storyboard: t("故事板"),
  storyboard_shots: t("镜头表"),
  chat: t("自由对话"),
};

/** 能力闸门：`caps` 读不到（服务不在）也算没这一发 —— 不给用户一颗点了必红的钮。 */
export function llmEnabled(caps: Caps | null | undefined): boolean {
  return Boolean(caps?.features?.llm);
}

/** 闸门关上时按钮 title / 说明行上那句人话：说清去哪一项打开，不写「不可用」。 */
export function llmGateNote(caps: Caps | null | undefined): string {
  if (llmEnabled(caps)) return "";
  return t("未配置 LLM 密钥：到设置 → 模型（LLM）填接口地址与密钥");
}

/** 当前那一档供应商：认不出落回出厂档（deepseek），与后端 `_clean_config` 同一回落。 */
export function llmProviderOf(cfg: LlmConfigView, id = cfg.provider): LlmProviderSpec {
  const rows = cfg.providers || [];
  return rows.find((row) => row.id === id) || rows[0]
    || { id: "deepseek", label: "DeepSeek", base_url: "https://api.deepseek.com/v1",
         model: "deepseek-chat", note: t("没有视觉能力：图片与视频反推这一发出不了"),
         show_api_key: true, requires_api_key: true, model_mode: "hybrid" };
}

export function llmProviderOptions(cfg: LlmConfigView): { value: string; label: string }[] {
  return (cfg.providers || []).map((row) => ({ value: row.id, label: row.label }));
}

/** 换档时跟着换的两格：接口地址 / 模型名（自定义档给空，由用户填）+ 供应商那句能力说明。
 *  没有「视觉模型名」这一格（参考端同样没有）：模型多是文本与视觉一体，反推直接吃模型名。 */
export function llmProviderDefaults(cfg: LlmConfigView, id: string): {
  base_url: string; model: string; note: string;
} {
  const row = llmProviderOf(cfg, id);
  return { base_url: row.base_url, model: row.model, note: row.note };
}

/** 供应商那句能力说明（后端 PROVIDERS 的 `note`）：写在「服务商与模型」组里，换档跟着换。 */
export function llmProviderNote(cfg: LlmConfigView, id = cfg.provider): string {
  return String(llmProviderOf(cfg, id).note || "");
}

/** 视觉能力那一行（只上报，不校验）：端点声明了才说得出，没声明是常态 ——
 *  OpenAI 兼容端点普遍不带这一位，「未声明」不等于「不支持」，界面不因此挡任何操作。 */
export function llmVisionNote(vision: boolean | null | undefined): string {
  if (vision === true) return t("声明支持视觉");
  if (vision === false) return t("声明不支持视觉");
  return t("端点未声明视觉能力（不代表不支持）");
}

/** 这一档的模型名怎么填（参考端 model_mode）：dropdown 只出下拉（本机端点自己管模型，
 *  手填一发列表里没有的名字是让人猜）；hybrid 先手填，列表拉通了再切下拉。 */
export function llmModelMode(cfg: LlmConfigView, id = cfg.provider): "dropdown" | "hybrid" {
  return llmProviderOf(cfg, id).model_mode === "dropdown" ? "dropdown" : "hybrid";
}

/** 密钥格显不显（参考端 show_api_key）：LM Studio / Ollama 不鉴权，摆一格空的是误导。 */
export function llmShowApiKey(cfg: LlmConfigView, id = cfg.provider): boolean {
  return llmProviderOf(cfg, id).show_api_key !== false;
}

/** 这一档必填密钥吗（参考端 requires_api_key）：云厂商留空必 401。
 *  自定义档没有出厂声明：按端点地址走本机 / 远程启发式（与后端同一口径）。 */
export function llmRequiresKey(cfg: LlmConfigView, id = cfg.provider): boolean {
  const row = llmProviderOf(cfg, id);
  if (isCustomProviderId(id)) return !isLocalEndpointUrl(row.base_url);
  return row.requires_api_key === true;
}

/** 自定义提供商 id 前缀（与后端 `custom:` 同口径）。 */
export function isCustomProviderId(id: string): boolean {
  return id.startsWith("custom:");
}

/** 「自定义端点」那一栏怎么摆（参考端 applyAdvancedSection）：
 *  有预设端点的供应商默认收起（点标题展开改写）；无预设的常显、不给收起入口；
 *  已存端点与预设不一致（用户改过，如业务空间专属域名）时自动展开，不把自定义端点藏起来。 */
export function llmAdvancedState(cfg: LlmConfigView, id = cfg.provider): { preset: boolean; open: boolean } {
  const preset = String(llmProviderOf(cfg, id).base_url || "").trim();
  const saved = String(cfg.base_url || "").trim();
  const customized = Boolean(preset) && Boolean(saved)
    && saved.replace(/\/+$/, "") !== preset.replace(/\/+$/, "");
  return { preset: Boolean(preset), open: customized || !preset };
}

/** 密钥那一格的占位（参考端 applyApiKeyHint）：已存 → 说「留空沿用」；必填档 → 说必填；
 *  自建档 → 说可留空。把「留空是保留」写在占位里，不让人猜留空会不会把密钥抹了。 */
export function llmKeyPlaceholder(cfg: LlmConfigView, id = cfg.provider): string {
  if (cfg.api_key_set) return tf("已存 {0}（留空 = 保留原值）", cfg.api_key_masked);
  if (llmRequiresKey(cfg, id)) return t("必填：控制台创建的 API Key");
  return t("可选：本地/自建服务可留空");
}

/** 保存后那句黄字（参考端 saveForm 末尾）：必填密钥、表单没填、服务端也没存过才说 ——
 *  留空 = 沿用已存，两处都没有才是真缺，不能误报。 */
export function llmKeyWarn(cfg: LlmConfigView, typedKey: string): string {
  if (!llmRequiresKey(cfg, cfg.provider)) return "";
  if (typedKey.trim() || cfg.api_key_set) return "";
  return t("云供应商必填 API Key，否则调用会 401");
}

/** 推理强度档（与后端 REASONING_EFFORTS 同名单）：空 = 不送这一位。 */
export const LLM_REASONING_OPTIONS: { value: string; label: string }[] = [
  { value: "", label: t("默认") },
  { value: "low", label: t("低") },
  { value: "medium", label: t("中") },
  { value: "high", label: t("高") },
];

/** 表单当前值 → 只发改过的那几格：空密钥不发（后端「空 = 保留」，不发更省事）。
 *  `modelLocked`（参考端 saveForm 里 dropdown 那一条）：模型名只能从端点列表选、而列表这一发
 *  没取回来时不发模型名 —— 拉取失败不该把已保存的那一发覆盖成空。 */
export function llmConfigPatch(
  base: LlmConfigView,
  form: {
    provider: string; base_url: string; api_key: string; model: string;
    temperature: number; max_tokens: number | null; thinking: boolean; reasoning_effort: string;
    timeout: number; proxy: string;
  },
  opts: { modelLocked?: boolean } = {},
): Record<string, unknown> {
  const patch: Record<string, unknown> = {};
  const key = form.api_key.trim();
  if (key) patch.api_key = key;
  if (form.provider !== base.provider) patch.provider = form.provider;
  const url = form.base_url.trim().replace(/\/+$/, "");
  if (url !== base.base_url) patch.base_url = url;
  if (!opts.modelLocked && form.model.trim() !== base.model) patch.model = form.model.trim();
  if (form.temperature !== base.temperature) patch.temperature = form.temperature;
  if (form.max_tokens !== base.max_tokens) patch.max_tokens = form.max_tokens;
  if (form.thinking !== base.thinking) patch.thinking = form.thinking;
  if (form.reasoning_effort !== base.reasoning_effort) patch.reasoning_effort = form.reasoning_effort;
  if (form.timeout !== base.timeout) patch.timeout = form.timeout;
  if (form.proxy.trim() !== base.proxy) patch.proxy = form.proxy.trim();
  return patch;
}

/** 字节数转人类可读（模型列表那一行括号里）：参考端 `llm-setting.js` 的 formatFileSize 同口径。 */
export function formatModelSize(bytes: number): string {
  const units = ["B", "KB", "MB", "GB", "TB"];
  let size = Number(bytes);
  if (!Number.isFinite(size) || size <= 0) return "";
  let i = 0;
  while (size >= 1024 && i < units.length - 1) {
    size /= 1024;
    i += 1;
  }
  return `${i === 0 ? Math.round(size) : Math.round(size * 10) / 10} ${units[i]}`;
}

/** 模型下拉（参考端 fetchModelsFromUrl 的 option 文案）：`名字 (id) (12.3 GB) ● 已加载 视觉`。
 *  接口取回的列表 + 当前填的那一发（列表里没有也要留得住）；已加载的排前面。
 *  未加载也可选 —— 本机服务收到请求时按需加载（同 Cline），这里只做状态提示。 */
export function llmModelOptions(current: string, rows: LlmModelRow[]): { value: string; label: string }[] {
  const byId = new Map(rows.map((row) => [row.id, row] as const));
  const loaded = new Set(rows.filter((row) => row.loaded).map((row) => row.id));
  const ids = Array.from(new Set([current, ...rows.map((row) => row.id)].filter(Boolean)));
  return ids
    .sort((a, b) => Number(loaded.has(b)) - Number(loaded.has(a)))
    .map((id) => {
      const row = byId.get(id);
      const name = row?.name && row.name !== id ? `${row.name}（${id}）` : id;
      const size = (row?.size ?? 0) > 0 ? ` (${formatModelSize(Number(row?.size))})` : "";
      const state = row?.loaded === true ? t(" ● 已加载") : row?.loaded === false ? t(" ○ 未加载") : "";
      const vision = row?.vision ? t(" 视觉") : "";
      return { value: id, label: `${name}${size}${state}${vision}` };
    });
}

/** 自动填上的那一发：列表里认得出已保存的名字就保住，认不出落第一发（已加载优先）。
 *  参考端 `llm-setting.js` 的 `applyRemoteSavedModel` 同口径 —— 拉得到列表就别让用户对着空框猜模型名。 */
export function pickModelName(rows: LlmModelRow[], current = ""): string {
  const ids = rows.map((row) => row.id).filter(Boolean);
  if (current && ids.includes(current)) return current;
  const loaded = rows.find((row) => row.loaded && row.id);
  return loaded?.id || ids[0] || "";
}

/** 端点是否指向本机 / 局域网（与后端 `is_local_endpoint` 同一口径）：本机端点取列表不吃密钥。 */
export function isLocalEndpointUrl(base_url: string): boolean {
  const raw = String(base_url || "").trim();
  const matched = /^[a-z][a-z0-9+.-]*:\/\/([^/?#@]*)/i.exec(raw);
  const host = (matched ? matched[1] : raw).split("@").pop()?.split(":")[0].toLowerCase() || "";
  if (!host) return false;
  if (LOCAL_HOST_NAMES.has(host) || host.endsWith(".local")) return true;
  return PRIVATE_IPV4_RE.test(host);
}

/** 该不该自动去取列表：地址要像端点（http 打头），远程端点还得有密钥 —— 后端同一道闸门，
 *  挡在发请求之前省一次红字，也让状态行说得出「为什么没去取」。 */
export function shouldFetchModels(base_url: string, hasKey: boolean): boolean {
  const url = String(base_url || "").trim();
  if (!/^https?:\/\//i.test(url)) return false;
  return isLocalEndpointUrl(url) || hasKey;
}

/** 取回后的状态行：报数量与来源，用户知道这一份列表是从哪一条口取的。 */
export function llmModelsStatus(rows: LlmModelRow[], source: string): string {
  return tf("接口回了 {0} 发模型（{1}）", rows.length, LLM_SOURCE_LABEL[source] || t("未知来源"));
}

/** 自动填了哪一格：把「这一发的名字是刚自动挑的」说出来，不让人以为是自己填的。 */
export function llmModelsAutoNote(model: string): string {
  return model ? tf("模型名已选 {0}", model) : "";
}

/** 没去取列表时那句人话：说清缺哪一格，不写「获取失败」（与 `shouldFetchModels` 逐条对得上）。 */
export function llmModelsSkipNote(base_url: string, hasKey: boolean): string {
  if (!/^https?:\/\//i.test(String(base_url || "").trim())) {
    return t("接口地址要 http:// 打头：填好地址才去取模型列表");
  }
  if (!hasKey && !isLocalEndpointUrl(base_url)) {
    return t("远程接口要有密钥：填好密钥才去取模型列表（本机端点不用）");
  }
  return "";
}

/** 自动检测切档那句：本机有服务在跑、当前档不是它 → 把表单切过去并说清（只动表单这一发，
 *  保存后才落盘）。要密钥的档（Strata）补一句，免得用户切过去才发现缺密钥。 */
export function llmDetectSwitchNote(row: LlmLocalService): string {
  const note = tf("检测到本机 {0} 在跑，已切到这一档（保存后生效）", row.label);
  return row.needs_key ? `${note}${t("（要密钥）")}` : note;
}


/* ---------- 流式帧累计：思考与正文分两格攒，界面上一格一格长 ---------- */

export interface LlmStreamAccumulator {
  thinking: string;
  content: string;
  model: string;
  usage: Record<string, unknown> | null;
}

export function createLlmAccumulator(): LlmStreamAccumulator {
  return { thinking: "", content: "", model: "", usage: null };
}

/** 一帧一帧吃进去（就地累计并交回同一对象）：`kind` 缺项按正文算，与后端默认一致。 */
export function applyLlmFrame(acc: LlmStreamAccumulator, frame: LlmFrame): LlmStreamAccumulator {
  if (frame.meta) {
    acc.model = String(frame.meta.model ?? acc.model ?? "");
    acc.usage = (frame.meta.usage as Record<string, unknown>) ?? acc.usage;
    return acc;
  }
  const text = String(frame.text ?? "");
  if (!text) return acc;
  if (frame.kind === "thinking") acc.thinking += text;
  else acc.content += text;
  return acc;
}

/** 流式状态行：思考与正文各报字数，收尾报接口回的模型名。 */
export function llmStreamStatus(acc: LlmStreamAccumulator): string {
  const parts: string[] = [];
  if (acc.thinking) parts.push(tf("思考 {0} 字", acc.thinking.length));
  parts.push(tf("正文 {0} 字", acc.content.length));
  if (acc.model) parts.push(acc.model);
  return parts.join(" · ");
}

/** 思考那一格只在有内容时占位：空框比没有框更让人以为卡住了。 */
export function llmThinkingVisible(acc: LlmStreamAccumulator): boolean {
  return Boolean(acc.thinking);
}

/* ---------- 技能选择：LLM 链上那枚「系统位技能」下拉 ---------- */

/** 下拉里的一项：`disabled` 为真是分组标题（`ui.select` 把它锁住，选不中）。 */
export interface SkillOption {
  value: string;
  label: string;
  disabled?: boolean;
}

/** 下拉里的技能：按分类分组（源端 `skill-core.js:440` 的 optgroup 同一形态），预设池照给
 *  （正文进系统位是只读的读侧，不写就不挡）。
 *
 *  隐藏的三类（image_gen / video_gen / audio_gen）不进下拉 —— 本引擎零 ComfyUI、没有模板执行层，
 *  选了也跑不出东西；认不出分类的技能落 image_enhance，不给一条技能在列表里消失。 */
export function skillOptions(rows: SkillRow[]): SkillOption[] {
  const usable = rows.filter((row) => !SKILL_GEN_CATEGORIES.includes(skillCategoryOf(row)));
  const out: SkillOption[] = [];
  for (const group of groupSkillRows(usable)) {
    out.push({ value: "", label: group.label, disabled: true });
    for (const row of group.rows) {
      out.push({
        value: row.id,
        label: row.title && row.title !== row.id ? `${row.title}（${row.id}）` : row.id,
      });
    }
  }
  return out;
}

/** 技能正文取不到时的说明：认不出 id 后端给空串，界面要把「没带技能」说出来。 */
export function skillSystemNote(skill: string, chars: number): string {
  if (!skill) return t("不带技能：只用这一项任务的出厂模板");
  if (!chars) return tf("技能「{0}」正文是空的：系统位只剩任务模板", skill);
  return tf("技能「{0}」正文 {1} 字进系统位", skill, chars);
}
