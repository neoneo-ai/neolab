import { t, tf } from "./lib/i18n";
import { setPromptUrlToken } from "./lib/prompt-urls";
import { setAssetUrlToken, assetUrl } from "./lib/asset-urls";
import { familyShortName } from "./lib/gen-params";
import {
  RECONNECT_MAX_ATTEMPTS, makeProgressGate, reconnectDelayMs,
} from "./lib/job-stream";
import type { GenParamSeed, GenPreset } from "./lib/gen-params";
import type { StoryboardShot } from "./lib/storyboard";
/**
 * 引擎契约客户端 —— 前端唯一网络出口。
 * 契约真值：engine/docs/engine_api.md + GET /engine/manifest
 * 铁律：错误码原样上屏，UI 不粉饰、不静默降级。
 */

export interface EngineHealth {
  ok: boolean;
  device: string;
  cuda: boolean;
  vram_free_mib: number;
  session: Record<string, unknown>;
  families: string[];
}

export interface JobSnapshot {
  id: string;
  request: Record<string, unknown>;
  status: "queued" | "running" | "succeeded" | "failed" | "cancelled";
  stage: string;
  step: number;
  steps: number;
  family: string;
  kind: string;
  /** 引擎提供方（neolab 缺省 / tela / comfyui）：实时引擎作业没这枚 = neolab；
   *  历史行由 task_center 落库（providerOf 同口径）。 */
  provider?: string;
  created: number;
  started: number | null;
  finished: number | null;
  /** 末次写库时刻（task_center 行的 `updated` 列）：终态作业缺 `finished` 时的兜底结束时刻
   *  （stale_task 收标那一发）；实时引擎作业没这枚 = undefined。 */
  updated?: number | null;
  artifacts: string[];
  metrics: Record<string, unknown>;
  code: string | null;
  error: string | null;
}

/** 家族角色规格（manifest.families[].roles）：default = 家族出厂权重文件名 */
export interface RoleSpecInfo {
  role: string;
  required: boolean;
  default: string;
  quant_ok: string[];
}

/** GET /engine/models 的一行：role = 引擎角色；path 绝对路径（LoRA 注入要绝对路径） */
export interface ModelRow {
  name: string;
  path: string;
  role: string;
  engine_family: string;
  /** 文件名里的码制 hint（`..._int8_convrot...` 那串）：会骗人，事实看 quant_form */
  quant: string;
  /** header 判出来的码制形态：int8_convrot / int8_tensorwise / fp8_scaled / fp8 / nvfp4 /
   *  convrot_w4a4（打包 int4，int4 核直挂）/ w4a8_int8 / w6a8_int8（grouped 核直挂）/
   *  quantfunc（ComfyUI-QuantFunc 运行时容器，引擎显式拒绝，只有"看得见形态"这一条路）/
   *  gguf_q8（GGUF 的 Q8_0，装载期重量化成 int8_convrot 直挂）/ gguf_fp / plain */
  quant_form: string;
  /** VAE 的形状 kind（引擎 `registry.vae_kind_of` 那一发）：image / video / audio；
   *  认不出 / 非 VAE 角色 / 引擎没给 = 空串。视频 / 音频 VAE 的下拉候选与徽标都吃这一枚，
   *  文件名区分视频 / 音频 = hint 不是事实 */
  vae_kind: string;
  /** 蒸馏 adapter 的形态档（引擎 `registry.adapter_variant_of` 那一发）：phase1 / dwd 一类
   *  （词表住家族声明）；非 adapter 角色 / 认不出 / 老引擎没给 = 空串。dwd 变体替代 VAE
   *  解码路径，与 TAE / 潜空间放大不兼容（D7，引擎 validate_request 执法），前端据此预收显隐 */
  adapter_variant?: string;
  size_gb: number;
}

/* ---------- M16 · 模型库家族（GET /studio/models 那一发） ----------
 * 家族 = 引擎的 header 签名（`engine_family`）认出来的那一家。2026-12-03 起手动规则
 * （目录 / 名称 / 单文件）整层删除：规则改不动引擎的闸门，签名认不出的权重配什么规则都照样
 * 显式 `family_unsupported`。于是 `family` 与 `engine_family` 同源，认不出一律落「未分类」，
 * 卡上给的是 `fail_code`（`lora_family_unsupported` / `family_unsupported` / `container_unreadable`）。 */

/** family_source 只剩两个值：签名认出来的（engine）与认不出（none） */
export interface ModelLibraryRow extends ModelRow {
  rel: string;
  dir: string;
  family: string;
  display: string;
  family_source: string;
  /** 文件 mtime（毫秒，宿主清单 stat 出来那一枚）：列表层「按时间排」吃它 */
  mtime_ms?: number;
  /** `unsupported(code)` 里的那个 code；认得出或 `n/a` = 空串 */
  fail_code: string;
  tags: string[];
  main: boolean;
  supported: boolean;
}
export interface ModelFamilySummary {
  family: string;
  display: string;
  count: number;
  main_count: number;
  size_gb: number;
  /** 这一家被引擎签名认出来过（签名家的整家都算；「未分类」永远 false） */
  supported: boolean;
  /** 引擎签名认出来的条数（徽标上的 `已验收 3/116` 就是它） */
  verified_count: number;
  sources: Record<string, number>;
  /** 「未分类」那一家的失败码分布：认不出的东西要说清是哪一类认不出 */
  fail_codes: Record<string, number>;
}
/** 缺口清单的一条来源（双源口径照参考端 studio/model_hub.py：同一 repo 两个源各解析一次） */
export interface ModelGapSource { source: "modelscope" | "huggingface"; repo: string; path: string;
  /** 清单 pin 的校验位（`/studio/models/gaps` 出口带）：批量取件前端预对账用 */
  sha256?: string; size_bytes?: number }
export interface ModelGapFound {
  rel: string; path: string; name: string; size_gb: number;
  matched: "exact" | "alt"; quant_form: string; family_source: string;
}
/** 缺口清单的一条（引擎侧 catalog/models.json，真源）+ 本机命中结果 */
export interface ModelGapItem {
  id: string; family: string; role: string; kind: string; group: "core" | "extra";
  required: boolean; category: string; files: string[]; alt_files: string[];
  size_gb: number; vram_gb: number; note: string; sources: ModelGapSource[];
  present: boolean; found: ModelGapFound | null; engine_family_ready: boolean;
  /** 推荐标识（清单可选字段）：UI 明账「这一族缺省档优先看它」；只是标识。 */
  recommended?: boolean;
  /** 本地/标定产物（出厂默认 LoRA / Plato donor key）：扫描合成条目，取件面不碰。 */
  local_only?: boolean;
}
export interface ModelGapFamily {
  family: string; total: number; missing: number; required_missing: number;
  missing_ids: string[]; missing_gb: number; max_vram_gb: number;
  blocking: boolean; engine_family_ready: boolean;
}
export interface ModelGaps {
  success: boolean; code: string; path: string; version: number; warnings: string[];
  model_root: string; items: ModelGapItem[]; families: ModelGapFamily[];
  missing_total: number; required_missing: number; missing_gb: number;
  family_of_item: Record<string, string>;
}
/* ---- 取件 hub（P1，/studio/models/hub/*）：一条在跑的下载 + 队列 + 已补历史 ---- */
export interface HubDownload {
  item_id: string; source: string; repo: string; path: string; filename: string; category: string;
  dest_rel: string; total: number; done: number; speed: number;
  /** queued / running / verifying / paused / done / error / cancelled（后端 `_finish` 落的那几个） */
  state: string; error: string; code: string; note: string;
  started: number; updated: number; pct: number; eta_s: number | null;
}
export interface HubHistoryRow { item_id: string; rel: string; size: number; at: number }
export interface HubSettings {
  source: "modelscope" | "huggingface"; hf_endpoint: string;
  /** Token 读侧恒空：后端只回 `*_set`（面板每秒重画，明文进页面就是进 devtools） */
  hf_token: string; ms_token: string; hf_token_set: boolean; ms_token_set: boolean;
  timeout_total: number; sock_read: number;
}
export interface HubState {
  success: boolean; model_root: string; settings: HubSettings; sources: string[];
  active: HubDownload | null; queue: HubDownload[]; history: HubHistoryRow[];
  /** 已补几条（后端 `_state_payload` 的 `done_count`）：变大 = 这一轮里落位了一发权重，
   *  模型库那份旧清单（含前端共用缓存）要作废，不许"补完 2.1 GB 打开模型库还是那一发"。 */
  done_count?: number;
}
/** 整仓浏览条目的仓库文件清单（只列缺口清单里的仓库） */
export interface HubFile {
  path: string; size: number; size_gb: number; filename: string; category: string; item_id: string;
}
export interface ModelLibrary {
  success: boolean;
  model_root: string;
  engine_ready: boolean;
  models: ModelLibraryRow[];
  families: ModelFamilySummary[];
  roles: Record<string, number>;
  quants: Record<string, number>;
  /** header 码制形态的计数（文件名 hint 的计数在 quants 里） */
  quant_forms: Record<string, number>;
  sources: Record<string, number>;
  /** 全库认不出的失败码计数 + 认出/认不出两堆的条数（「家族识别」窗那一屏的真值） */
  fail_codes: Record<string, number>;
  identified: number;
  unrecognized: number;
  engine_families: string[];
  main_count: number;
  total: number;
}


export interface Manifest {
  version: string;
  families: Record<string, {
    id: string;
    display: string;
    media: string;
    capabilities: Record<string, boolean>;
    sampling: Record<string, unknown>;
    video_sampling: Record<string, unknown>;
    roles?: RoleSpecInfo[];
    quant_formats?: string[];
    /** 出厂档（引擎按出厂 DiT 文件的 header 码制事实说的）：档格子的出厂值，不是 quant_formats[0] */
    default_quant?: string;
    /** 注意力档词表（引擎按环境探测透出：缺 sageattention / sol_attn 的机器看不到那两档）；
     *  第一项 = 引擎缺省口径（attn_modes[0]，各家都是 flex） */
    attn_modes?: string[];
    /** TeaCache 步间缓存词表（off/tea）+ 家族默认阈值（0 = 请求与家族都给不出 >0 就显式拒） */
    step_cache_modes?: string[];
    step_cache_default_threshold?: number;
    latent?: Record<string, number>;
  }>;
  capabilities: Record<string, Record<string, boolean>>;
  request_fields: string[];
  video_request_fields: string[];
  ref_limits: Record<string, number>;
  media: Record<string, string>;
}

export interface PairInfo {
  listen: string;
  lan_ip: string;
  lan_ips: string[];
  loopback_url: string;
  pair_base: string;
  direct_url: string;
  ttl: number;
  note: string;
}

export interface PairToken {
  pair_token: string;
  expires_in: number;
  expires_at: number;
  single_use: boolean;
  lan_ip: string;
  pair_url: string;
}

/** 输入目录里的一份素材（GET /studio/inputs）。 */
export interface InputFile {
  name: string;
  path: string;
  size: number;
  mtime: number;
  kind: string;
}

export type DirKind = "data" | "input" | "output" | "logs";

/* ============ 3D 姿势（M13）的类型（PoseStatus / PoseLibEntry / PoseLibIndex /
   PoseExportImage / PoseExportSet）住在下面 `studio` 客户端那一段旁边 —— 一处定义，不重复。 */

/** 引擎显式错误：code 是契约里的错误码，原样交给 UI 显示。 */

export class EngineError extends Error {
  code: string;
  httpStatus: number;

  constructor(code: string, message: string, httpStatus: number) {
    super(message);
    this.code = code;
    this.httpStatus = httpStatus;
  }
}

declare global {
  interface Window {
    __NEO_TOKEN__?: string;
    /** 桌面壳建窗时注入的深浅（启动配置里的 theme）：第一帧就与窗口同色。 */
    __NEO_THEME__?: string;
  }
}

// 配对链接把令牌带在查询参数上（手机浏览器没有壳注入）；桌面壳注入优先。
const urlToken = new URLSearchParams(location.search).get("neo_token");
let token: string | null = window.__NEO_TOKEN__ ?? urlToken ?? null;
// 封面直链与素材直链那两层不吃 location，token 由这里注入（setToken 改动时同步）
setPromptUrlToken(token);
setAssetUrlToken(token);


/** 桌面壳注入 token（handoff 私有鉴权）；浏览器直连时为空。 */
export function setToken(value: string | null): void {
  token = value;
  setPromptUrlToken(value);
  setAssetUrlToken(value);
}

export function getToken(): string | null {
  return token;
}

function headers(extra: Record<string, string> = {}): Record<string, string> {
  const h: Record<string, string> = { "Content-Type": "application/json" };
  if (token) h["X-Neo-Token"] = token;
  return { ...h, ...extra };
}

/** 握手 token 的查询串：<img src> / EventSource 发不出请求头，只能走查询参数。 */
function qs(sep = "?"): string {
  return token ? `${sep}neo_token=${encodeURIComponent(token)}` : "";
}

/** 错误码取值：两种 body 形状都要认 —— 引擎侧 `{"error":{"code","message"}}`，
 *  /studio/* 那一边是平的一份 `{"success":false,"code","error":"中文文案"}`（canvas.py / media.py
 *  的 _fail 同一形状）。只认嵌套那一份会把 `canvas_not_found` 报成 `http_404`，
 *  后端给的原码与那句人话全丢了。 */
function engineErrorOf(body: unknown, status: number, fallback: string): EngineError {
  const raw = (body ?? {}) as { error?: { code?: string; message?: string } | string; code?: string };
  const err = raw.error;
  if (err && typeof err === "object") {
    return new EngineError(err.code ?? `http_${status}`, err.message ?? fallback, status);
  }
  const code = typeof raw.code === "string" && raw.code ? raw.code : `http_${status}`;
  const message = typeof err === "string" && err ? err : fallback;
  return new EngineError(code, message, status);
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, { ...init, headers: headers(init?.headers as Record<string, string>) });
  } catch (exc) {
    // 服务不在（未启动 / 已停止）：这是离线信号，不是生成失败。
    throw new EngineError("service_unreachable", tf("引擎服务不可达：{0}", String(exc)), 0);
  }
  const text = await res.text().catch(() => "");
  let body: unknown = null;
  try {
    body = JSON.parse(text);
  } catch {
    body = null;
  }
  if (!res.ok) {
    throw engineErrorOf(body ?? {}, res.status, `HTTP ${res.status}：${path}`);
  }
  /* 200 但 body 不是 JSON：SPA 兜底把**没注册的接口**发回 index.html（服务是改动前的旧进程时就是这样）。
   * 旧写法把解析失败兜成空对象交出去，页面里就剩一句「x.families is not iterable」——
   * 认出来报成接口问题，把「重启服务」这句话递到脸上，不让人对着 TypeError 猜。 */
  if (body === null) {
    throw new EngineError(
      "bad_response",
      tf("接口没有回 JSON：{0}（服务可能是改动前的旧进程，重启服务后重试）", path),
      res.status,
    );
  }
  return body as T;
}

/** 家族 display 在界面上的写法：引擎把解剖学写在名字里（`Krea2 Turbo（自研 DiT + 4B 12-tap TE + q1 VAE）`），
 *  下拉、卡面、模型库、设置页到处要把家族名并排 —— 在唯一那份 manifest 入口就把括号收掉（口径
 *  `lib/gen-params.ts` 的 familyShortName）。**只动名片，不动 id**：落进请求体的仍是家族 id。 */
function shortenManifestFamilies(m: Manifest): Manifest {
  const families: Manifest["families"] = {};
  for (const [id, spec] of Object.entries(m?.families || {})) {
    families[id] = { ...spec, display: familyShortName(spec?.display) || id };
  }
  return { ...m, families };
}

function shortenCapsFamilies(c: Caps): Caps {
  const shorten = (table: Record<string, CapsFamily>): Record<string, CapsFamily> => {
    const out: Record<string, CapsFamily> = {};
    for (const [id, spec] of Object.entries(table || {})) out[id] = { ...spec, display: familyShortName(spec?.display) || id };
    return out;
  };
  return { ...c, image_families: shorten(c?.image_families), video_families: shorten(c?.video_families) };
}

export const engine = {
  health: () => call<EngineHealth>("/engine/health"),
  manifest: async () => shortenManifestFamilies(await call<Manifest>("/engine/manifest")),
  models: () => call<{ models: Record<string, unknown>[] }>("/engine/models"),
  jobs: () => call<{ jobs: JobSnapshot[] }>("/engine/jobs"),
  job: (id: string) => call<JobSnapshot>(`/engine/jobs/${encodeURIComponent(id)}`),
  /** 成片名 → 续接记录 id（null = 没记录 / 已逐出：不摆「续接此段」死按钮）；
   *  不依赖引擎内存里的作业快照——记录在盘上不在内存里，引擎重启照查。 */
  continuationRecord: (name: string) =>
    call<{ record_id: string | null }>(`/engine/continuation/record?name=${encodeURIComponent(name)}`),
  /** `page` 只进查询串，不进请求体：引擎对未知字段是直接拒（schema.py:63 request_field_unknown），
   *  而「到该页」的落点要跟着这一发活到重启之后（task_center.py 落库）。 */
  submitImage: (payload: Record<string, unknown>, page = "") =>
    call<JobSnapshot>(`/engine/image/generate${q({ page })}`, { method: "POST", body: JSON.stringify(payload) }),
  submitVideo: (payload: Record<string, unknown>, page = "") =>
    call<JobSnapshot>(`/engine/video/generate${q({ page })}`, { method: "POST", body: JSON.stringify(payload) }),
  cancel: (id: string) =>
    call<JobSnapshot>(`/engine/jobs/${encodeURIComponent(id)}/cancel`, { method: "POST" }),
  unload: () => call<{ unloaded: boolean }>("/engine/session/unload", { method: "POST" }),
  /** 重启引擎（监控页入口）：杀旧子进程重拉；立刻回，就绪走启动面。 */
  restart: () => call<{ restarted: boolean }>("/studio/engine/restart", { method: "POST" }),
  /** 预装载（引导页试装载 / 就绪闸门）：作业快照与生成同形，kind="preload"。 */
  sessionLoad: (payload: { family: string; models: Record<string, unknown>; quant?: string }) =>
    call<JobSnapshot>("/engine/session/load", { method: "POST", body: JSON.stringify(payload) }),
  /** 设置面：GET 带 cb 破浏览器启发缓存 —— 开关热生效，翻面回来必须见新状态。 */
  settings: () => call<Record<string, unknown>>(`/studio/settings?cb=${Date.now()}`),
  /** 外部 provider 注册表状态面（可用性 + 降级明账）；探测失败不炸这一发。
   *  comfyui 行带 proc（常驻管理腿态）：界面把「未启动」与「不可用」分开说。
   *  尾部带 changes（最近的状态变化，漂移账读侧）。 */
  providers: () => call<{ providers: Array<{ id: string; available: boolean; detail: unknown; degraded: string[]; mode: string; proc?: { running: boolean; ready: boolean | null; port: number; started_at: number; exe_set: boolean } }>; external_in_flight: boolean; changes?: Array<{ ts: string; leg: string; from: string; to: string; code: string; message: string }> }>("/studio/providers"),
  /** 变化账尾（新在前 + 分页；形状照 /studio/agent/audit）：provider / 引擎状态漂移账。 */
  providerChanges: (limit = 20, offset = 0) =>
    call<{ entries: Array<{ ts: string; leg: string; from: string; to: string; code: string; message: string }>; total: number; skipped: number; limit: number; offset: number; path: string }>(
      `/studio/providers/changes${q({ limit, offset })}`),
  /** ComfyUI 常驻管理腿：起（就绪等待有界，没就绪回 ready=false，界面轮询注册表看进程态）/ 停（杀我们拉起的进程树）。 */
  comfyuiStart: (readyTimeoutMs?: number) =>
    call<{ port: number; ready: boolean; started_at: number }>("/studio/providers/comfyui/start", { method: "POST", body: JSON.stringify(readyTimeoutMs ? { ready_timeout_ms: readyTimeoutMs } : {}) }),
  comfyuiStop: () =>
    call<{ ok: true; was_running: boolean }>("/studio/providers/comfyui/stop", { method: "POST" }),
  /** tela serve 常驻管理腿（serve 形态才有常驻；cli 一发一个进程不占这格）：口径与 comfyui 同款。 */
  telaStart: (readyTimeoutMs?: number) =>
    call<{ port: number; ready: boolean; started_at: number }>("/studio/providers/tela/start", { method: "POST", body: JSON.stringify(readyTimeoutMs ? { ready_timeout_ms: readyTimeoutMs } : {}) }),
  telaStop: () =>
    call<{ ok: true; was_running: boolean }>("/studio/providers/tela/stop", { method: "POST" }),
  /** 外部 provider 模型路径解析面（预设引导的提供方步）：模型根 + 两家实际吃的模型件；
   *  tela 解析成绝对路径（缺的显式列），comfyui 给件名（实例 extra_model_paths 平面下的相对名）。 */
  providerModels: () =>
    call<{
      model_root: string;
      tela: { roles: Record<string, string>; missing: string[] };
      comfyui: { names: Record<string, string>; missing: string[] };
    }>("/studio/providers/models"),
  /** 显式选家的视频生成（neolab 缺省）；外部家在途时第二家 409 provider_busy。 */
  submitProviderVideo: (payload: Record<string, unknown>) =>
    call<{ id: string; provider: string; status: string; degraded: string[] }>("/studio/providers/video/generate", { method: "POST", body: JSON.stringify(payload) }),
  providerJob: (id: string) =>
    call<{ id: string; provider: string; status: string; stage: string; step: number; steps: number; artifacts: string[]; error: string; started: number | null; finished: number | null }>(`/studio/providers/jobs/${encodeURIComponent(id)}`),
  providerCancel: (id: string) =>
    call<{ id: string; provider: string; status: string }>(`/studio/providers/jobs/${encodeURIComponent(id)}/cancel`, { method: "POST" }),
  saveSettings: (patch: Record<string, unknown>) =>
    call<{ settings: Record<string, unknown> }>("/studio/settings", {
      method: "POST",
      body: JSON.stringify(patch),
    }),
  outputs: () =>
    call<{ outputs: Record<string, unknown>[]; uploads: Record<string, unknown>[] }>(
      "/studio/outputs",
    ),
  // 输入目录清单：素材方块「从输入目录挑」用这一条（含数据目录与回落说明）。
  inputs: () =>
    call<{ input_root: string; data_dir: string; note: string; inputs: InputFile[] }>(
      "/studio/inputs",
    ),
  pair: () => call<PairInfo>("/studio/pair"),
  // 一次性配对令牌：二维码内容用它，5 分钟过期、用过即作废（长期握手 token 不进二维码）。
  pairToken: () => call<PairToken>("/studio/pair/token", { method: "POST", body: "{}" }),
  /* ---- 3D 姿势（M13）：读侧走 pose.py 的伺服，写侧一律 POST，错误码原样上屏 ---- */
  poseStatus: () => call<PoseStatus>("/studio/pose/status"),
  poseScenes: () => call<{ success: boolean; scenes: { name: string }[] }>("/studio/pose/scenes"),
  poseScene: (name: string) =>
    call<{ success: boolean; name: string; scene: Record<string, unknown> }>(
      `/studio/pose/scene${q({ name })}`,
    ),
  poseSceneSave: (name: string, scene: Record<string, unknown>) =>
    studioPost<{ success: boolean; name: string; path: string }>("/studio/pose/scene", { name, scene }),
  // 删除走独立一条路由：把 `_delete` 混进场景对象再存一次，后端不认这个键，文件原样留在盘上
  poseSceneDelete: (name: string) =>
    studioPost<{ success: boolean; name: string; deleted: boolean }>(
      "/studio/pose/scene/delete", { name }),
  poseExportImage: (data: string, name = "pose_shot") =>
    studioPost<PoseExportImage>("/studio/pose/export_image", { data, name }),
  poseExportSet: (files: { name: string; data: string }[]) =>
    studioPost<PoseExportSet>("/studio/pose/export_set", { files }),
  // 随包姿势库是只读资产：索引与场景文件都由 pose.py 的 /pose-lib 那一级伺服（未同步时 404）。
  poseLibIndex: () => call<PoseLibIndex>("/pose-lib/index.json"),
  poseLibFile: (rel: string) =>
    call<Record<string, unknown>>(`/pose-lib/${String(rel).replace(/^\/+/, "")}`),
  /* ---- M16 模型库：清单 = 引擎行 + 签名家族；重扫走签名缓存（家族识别离线可用） ----
     `lite=true` 只要挑候选要用的那几枚字段（参数面板 / 首页卡片弹窗）：后端跳过家族汇总与
     计数，整发扫描跑在线程里。前端读这一发统一走 `lib/model-cache.ts`（共用缓存 + 在飞去重）。
     手动规则写侧（`POST /studio/models/rules`）已随规则层删除 —— 认不出要在引擎侧补签名。 */
  modelsLibrary: (lite = false) => call<ModelLibrary>(`/studio/models${lite ? "?lite=1" : ""}`),
  scanModels: (all = false) =>
    studioPost<{ success: boolean; cleared: number; kept: number; all: boolean; listing: ModelLibrary }>(
      "/studio/models/scan", { all }),
  /** 缺口清单（引擎侧 catalog × 本机清单）：引擎没就绪也回，扫描吃的是文件清单 */
  modelGaps: () => call<ModelGaps>("/studio/models/gaps"),
  /* ---- M17 取件 hub：进度读侧一条 GET，写侧全 POST（引擎没就绪照样答，取件不吃引擎） ---- */
  modelHubState: () => call<HubState>("/studio/models/hub/state"),
  modelHubSettings: (patch: Record<string, unknown>) =>
    studioPost<{ success: boolean; settings: HubSettings }>("/studio/models/hub/settings", patch),
  modelHubStart: (payload: { item_id: string; source?: string; path?: string; filename?: string }) =>
    studioPost<HubState>("/studio/models/hub/start", payload),
  /** 批量取件（一键补缺）：后端先整批解析 + 放行，任一条被拒整批不动。
   *  `family` 与 item_ids 二选一（能力面「补缺」钮走 family，与 studio_model_fetch 同一条路）。 */
  modelHubStartBatch: (itemIds: string[], family = "") =>
    studioPost<HubState>("/studio/models/hub/start_batch", family ? { family } : { item_ids: itemIds }),
  modelHubPause: () => studioPost<HubState>("/studio/models/hub/pause", {}),
  modelHubCancel: (queue = false) => studioPost<HubState>("/studio/models/hub/cancel", { queue }),
  modelHubFiles: (repo: string, source = "", refresh = false) =>
    studioPost<{ success: boolean; source: string; repo: string; files: HubFile[] }>(
      "/studio/models/hub/files", { repo, source, refresh }),
};


/** POST 一条 /studio/* 写侧：请求体是 JSON，回来的错误码原样上屏。 */
function studioPost<T>(path: string, payload: Record<string, unknown> = {}): Promise<T> {
  return call<T>(path, { method: "POST", body: JSON.stringify(payload) });
}

/** 查询串拼接：只带非空值，省得后端认一堆空参数。 */
function q(params: Record<string, string | number | undefined>): string {
  const sp = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== "") sp.set(k, String(v));
  }
  const s = sp.toString();
  return s ? `?${s}` : "";
}

/** 迁移层文件面：首页版式 / 画布 / 素材库 / 提示词 / 配方 / 能力闸门。 */
export interface StudioMemory {
  /** 服务进程读得出的实时内存（MiB）；平台读不出给 null，前端那一格收起。 */
  ram_used_mb: number | null;
  ram_total_mb: number | null;
  /** 显存（MiB）：NVML 驱动级读数（含全部进程），读不出给 null（sysinfo.py 第 2 条口径）。 */
  vram_used_mb: number | null;
  vram_total_mb: number | null;
}

/** 一张卡的读数（`/studio/telemetry` 的 `gpus[]`，后端 `sysinfo._reading` 的固定键集）：
 *  每个字段都可能为 null（老卡没有风扇 / 功耗、驱动不报 PCIe 上限），**null = 没读数**。 */
export interface StudioGpuReading {
  index: number;
  name: string;
  mem_used_mb: number | null;
  mem_total_mb: number | null;
  util_pct: number | null;
  mem_util_pct: number | null;
  temp_c: number | null;
  power_w: number | null;
  power_limit_w: number | null;
  fan_pct: number | null;
  clock_mhz: number | null;
  pcie_gen: number | null;
  pcie_width: number | null;
  pcie_gen_max: number | null;
  pcie_width_max: number | null;
  pcie_tx_kbps: number | null;
  pcie_rx_kbps: number | null;
}

/** 监控页的逐卡遥测：`source` = nvml / nvidia-smi / unavailable —— 页面上标出来，
 *  读数不对时先看它。`vram_*` 与 `/studio/memory` 同一单位口径（MiB、含全部进程）。 */
export interface StudioTelemetry {
  source: string;
  gpus: StudioGpuReading[];
  /** CPU 利用率（0-100，一位小数）：服务端差分口径（GetSystemTimes / /proc/stat），
   *  第一次没有基线给 null —— 那一格先空一拍，下一拍就有。 */
  cpu_util_pct: number | null;
  /** 逻辑核数（CPU 那格的副读数；读不出给 null）。 */
  cpu_cores: number | null;
  ram_used_mb: number | null;
  ram_total_mb: number | null;
  vram_used_mb: number | null;
  vram_total_mb: number | null;
  /** 磁盘读写速率（MB/s；Windows PowerShell 读，读不出给 null）。 */
  disk_read_mbs: number | null;
  disk_write_mbs: number | null;
}

/** 一个进程的占用（`/studio/processes` 的一枚）：主机工作集 + 显存（MiB），读不出的轴 null。 */
export interface StudioProcUsage {
  pid: number;
  name: string;
  ram_mib: number | null;
  gpu_mib: number | null;
}

/** 监控页「资源占用大户」：两轴各自明账（`ram_source` = tasklist / unavailable；
 *  `gpu_source` = perf-counter（WDDM 视图、含图形进程）/ nvidia-smi（只 CUDA 计算进程）/ unavailable）。 */
export interface StudioProcesses {
  ram_source: string;
  gpu_source: string;
  ram_top: StudioProcUsage[];
  gpu_top: StudioProcUsage[];
}

/** 诊断日志的一行（host `diag_log` 环）：引擎 stderr / 外部 provider 错误 / 链接生命周期。
 *  `source` = 引擎标识（engine / tela / comfyui / host）—— 错误认得出是哪家。 */
export interface StudioLogLine {
  ts: number;
  level: string;
  source: string;
  text: string;
}

/** `/studio/tasks` 的一行（task_center.py 的表形状）：JSON 两列由后端拆回对象。 */
export interface StudioTaskRow {
  job_id: string;
  kind: string;
  family: string;
  /** 引擎提供方（neolab 缺省 / tela / comfyui）：历史行没这枚 = neolab（providerOf 同口径）。 */
  provider?: string;
  status: string;
  stage: string;
  step: number;
  steps: number;
  label: string;
  page: string;
  request: Record<string, unknown>;
  artifacts: string[];
  count: number;
  code: string;
  error: string;
  created: number;
  updated: number;
  started: number | null;
  finished: number | null;
  /** 成片已不在磁盘上（历史行只记名字，文件被删掉行还在）：面板据此不摆破图。
   *  后端 `task_center._annotate_missing` 逐行算：产物非空且一条都不在产物根里才算 missing。 */
  missing?: boolean;
  /** 计时摘要（服务端从引擎 `timings.jsonl` 回填）：`mean_step_seconds` / `peak_bytes` /
   *  `load_seconds` / `wall_seconds` / `stage_seconds`。账本里没这一发就没有这个键。 */
  metrics?: Record<string, unknown>;
}

export interface StudioInfo {
  app: string;
  version: string;
  engine_repo: string;
  engine_version: string;
  model_root: string;
  install_root: string;
  data_dir: string;
  data_dir_note: string;
  input_root: string;
  out_root: string;
  uploads_root: string;
  logs_dir: string;
  configs_dir: string;
  gallery_dir: string;
  prompts_dir: string;
  skills_dir: string;
  recipes_dir: string;
  canvas_dir: string;
  cloud_dir: string;
  anchor_dir: string;
  engine_ready: boolean;
  engine_unavailable: Record<string, unknown> | null;
  /** 装配态：starting（后台装配中）/ ready / failed（旧版后端不给，按 engine_ready 判） */
  engine_state?: string;
  /** 装配进行到哪一段的人话（只有后端有装配句柄时给） */
  engine_stage?: string;
}

/** `/studio/engine-env` 的一发（A1 首跑分发状态机）：missing / installing / installed / failed。
 *  `error` 在失败态带码与明细（显式可重试，不静默降级）；`lines` 是装中进度尾。 */
export interface EngineEnvStatus {
  state: "missing" | "installing" | "installed" | "failed";
  env_root: string;
  python: string;
  base_python: string;
  engine_root: string;
  installed_at: number | null;
  python_version: string;
  packaged_python: string;
  packaged_python_present: boolean;
  error: Record<string, unknown> | null;
  lines: string[];
  /** 装中分段进度（只有 installing 态有）：pip 管输出口径没有字节级百分比，
   *  进度条走分段口径 —— 段序号如实，detail 是 pip 明细尾，started_at 供算已用时长。 */
  progress: {
    stage: string;
    index: number;
    total: number;
    started_at: number;
    detail: string;
  } | null;
}

/** `/studio/update` 的一发（host 驱动更新机制）：最新 release 与本机版本对比。
 *  检查失败后端给显式码（update_repo_unreachable / update_check_failed），不静默。 */
export interface UpdateInfo {
  current: string;
  latest: string;
  has_update: boolean;
  url: string;
  asset_url: string;
  asset_name: string;
  published_at: string;
  notes: string;
}

/** `/studio/update/progress` 的一发：安装包下载进度（内存态）。 */
export interface UpdateProgress {
  phase: "idle" | "downloading" | "done" | "failed";
  received: number;
  total: number;
  path: string;
  error: string;
}

/** 设置页那一份（后端 `settings.current()`）：根类设置带生效来源与「改了要重启」清单。
 *  `*_source`：env / config / packaged / probe / default —— 界面不许把默认兜底显示成用户钉的。 */
export interface StudioSettings {
  model_root: string;
  model_root_source: string;
  data_dir: string;
  data_dir_note: string;
  install_root: string;
  anchor_dir: string;
  input_root: string;
  out_root: string;
  logs_dir: string;
  configs_dir: string;
  cache_dir: string;
  config_data_dir: string;
  legacy_dirs: { name: string; path: string; entries: number }[];
  engine_repo: string;
  engine_repo_source: string;
  engine_src: string;
  engine_src_ready: boolean;
  port: number;
  listen: string;
  listen_host: string;
  theme: string;
  language: string;
  python: string;
  frameless: boolean;
  editable: string[];
  restart_keys: string[];
  restart_required: string[];
  [key: string]: unknown;
}

/* ---- 生成预设库（gen_presets.json，与首页卡的预设两库并存互不读写） ---- */

/** 引导里试装载 / 试跑通过后落的明账：mode = 试的那种；tuned = 自动降档的逐笔账 */
export interface GenPresetVerifyTuned { key: string; from?: string; to?: string; reason?: string }
export interface GenPresetVerify {
  mode: "load" | "run";
  ok: boolean;
  ms: number;
  tuned?: GenPresetVerifyTuned[];
}
/** 库里的一条（host 形状门已过）：seed 就是 GenParamSeed 同形 */
export interface GenPresetRow {
  id: string;
  name: string;
  page: "image" | "video";
  seed: GenParamSeed;
  prompt: string;
  created_ms: number;
  verify?: GenPresetVerify;
}

/** `/studio/models/fit` 的一发：本机跑得动吗（verdict 四态 + 读数明账 source） */
export interface FitVerdict {
  need_mib: number | null;
  vram_free_mib: number | null;
  host_free_mib: number | null;
  verdict: "fits" | "may_run_slower" | "won't_fit" | "unknown";
  basis: string;
  source: string;
}

export const studio = {
  caps: async () => shortenCapsFamilies(await call<Caps>("/studio/caps")),
  /** 能力开通状态面（P2，只读聚合）：tier 徽标 + 状态 + 动作（补缺 / 深链）；坏行 detail 原样。 */
  features: () =>
    call<{ features: Array<{
      id: string; kind: string; tier: string; label: string; state: string; detail: string;
      action: { kind: "fetch_family"; family: string } | { kind: "jump"; href: string } | null;
    }> }>("/studio/features"),
  info: () => call<StudioInfo>("/studio/info"),
  memory: () => call<StudioMemory>("/studio/memory"),
  /** 监控页的逐卡遥测：NVML 优先、`nvidia-smi` 兜底，都没有给 `source="unavailable"`。 */
  telemetry: () => call<StudioTelemetry>("/studio/telemetry"),
  /** 监控页「日志」面板：诊断日志环的最近几条（旧的在前）+ 落盘路径；读不到给空，不编数。 */
  logs: (tail = 80) => call<{ lines: StudioLogLine[]; path: string }>(`/studio/logs${q({ tail })}`),
  /** 监控页「资源占用大户」：内存 / 显存两轴前几枚进程；读不到空表，不编数。 */
  processes: () => call<StudioProcesses>("/studio/processes"),
  /** 任务中心的持久历史（M16）：引擎队列是进程内存的，这一发读的是 Neo-Studio 落的那份 SQLite。
   *  `page` 落点页过滤（image / video；空 = 全部）：生成页按自己那类取窗口，不被别类的行挤掉。 */
  tasks: (limit = 48, page = "") => call<{ rows: StudioTaskRow[]; limit: number }>(`/studio/tasks${q({ limit, page })}`),

  /* ---- 引擎环境（A1 首跑分发） ---- */
  engineEnv: () => call<EngineEnvStatus>("/studio/engine-env"),
  engineEnvSetup: () => studioPost<EngineEnvStatus>("/studio/engine-env/setup"),

  /* ---- 版本更新（host 驱动；安装编排在壳的 spawn_update_wrapper，见 lib/update.ts） ---- */
  updateCheck: (force = false) =>
    call<UpdateInfo>(`/studio/update${force ? "?force=1" : ""}`),
  updateInstall: () =>
    studioPost<{ started: boolean } & UpdateProgress>("/studio/update/install"),
  updateProgress: () => call<UpdateProgress>("/studio/update/progress"),

  /* ---- 首页版式 ---- */
  homeLayout: () => call<HomeLayout>("/studio/home/layout"),
  saveHomeLayout: (patch: Partial<HomeLayout>) =>
    studioPost<{ layout: HomeLayout }>("/studio/home/layout", patch as Record<string, unknown>),
  resetHomeLayout: () => studioPost<{ layout: HomeLayout }>("/studio/home/layout/reset"),

  /* ---- 生成预设库（引导式创建 → 一键钉回；上限 50 条由 host 显式拒） ---- */
  genPresets: () => call<{ presets: GenPresetRow[] }>("/studio/gen/presets"),
  genPresetSave: (payload: { name: string; page: "image" | "video"; seed: GenParamSeed; prompt?: string; verify?: GenPresetVerify }) =>
    studioPost<{ success: boolean; preset: GenPresetRow }>("/studio/gen/presets", payload as Record<string, unknown>),
  genPresetDelete: (id: string) =>
    call<{ success: boolean; ok: boolean }>(`/studio/gen/presets/${encodeURIComponent(id)}`, { method: "DELETE" }),
  /** 本机跑得动吗（引导里的 fit 徽标）：quant / dit / lora（逗号分隔路径）给了就按它精算 */
  modelsFit: (opts: { family: string; quant?: string; dit?: string; lora?: string }) =>
    call<FitVerdict>(`/studio/models/fit${q({ family: opts.family, quant: opts.quant, dit: opts.dit, lora: opts.lora })}`),

  /* ---- 画布 ---- */
  canvasList: () => call<{ projects: CanvasSummary[] }>("/studio/canvas/list"),
  canvasGet: (id: string) => call<{ project: CanvasProject }>(`/studio/canvas/project${q({ id })}`),
  canvasSave: (payload: Partial<CanvasProject>) =>
    studioPost<{ id: string; title: string; updated: number }>(
      "/studio/canvas/project", payload as Record<string, unknown>),
  canvasRename: (id: string, title: string) => studioPost("/studio/canvas/rename", { id, title }),
  canvasDelete: (id: string) => studioPost("/studio/canvas/delete", { id }),

  /* ---- 素材库（M9b：坐标只有一个 `id`，直链一律后端拼好下发） ---- */
  mediaRoots: () => call<{ roots: MediaRoot[] }>("/studio/media/roots"),
  mediaTree: (id: string, depth = 2) =>
    call<MediaTreeResponse>(`/studio/media/tree${q({ id, depth })}`),
  mediaList: (opts: { id: string; kind?: string; limit?: number; offset?: number }) =>
    call<MediaList>(`/studio/media/list${q({ ...opts })}`),
  /** 全库归类视图（虚拟维度，M9f）：`kind` 空只回计数，给了 `kind` 连条目一起回。
   *  聚合的是整个 tab 的根（素材 = 素材库 + 输入 + 云端已缓存；产物 = 产物根），
   *  不是当前这一层目录 —— 与 `mediaList` 的 `kind`（本页过滤）是两件事。 */
  mediaKind: (opts: { tab: LibraryTabId; kind?: string; limit?: number; offset?: number }) =>
    call<MediaKindResponse>(`/studio/media/kind${q({ ...opts })}`),
  mediaText: (id: string) =>
    call<{ id: string; text: string }>(`/studio/media/asset${q({ id, mode: "text" })}`),
  /** 单行元数据（含 token 化直链）：chip / 浮层按 id 认行用，不翻整棵根目录。 */
  mediaRow: (id: string) => call<MediaAsset>(`/studio/media/row${q({ id })}`),
  mediaDelete: (id: string) => studioPost<{ id: string }>(`/studio/media/delete`, { id }),
  /** 产物内嵌出处（request）：结果卡「复用参数 / 查看 request」的读侧。
   *  sidecar `.json` 已退役 —— request 就嵌在 png/mp4 自己的元数据里。 */
  mediaProvenance: (id: string) =>
    call<{ id: string; v: number; request: Record<string, unknown> }>(
      `/studio/media/provenance${q({ id })}`),
  /** 取用为引擎素材：复制进输入根，交回引擎能直接吃的 path 与全套直链。 */
  mediaTake: (id: string) => studioPost<MediaAsset>("/studio/media/take", { id }),
  /** 尾帧链锚点（故事板 P3）：成片坐标 → 尾帧 png 的媒体坐标（`gallery/.tailframes/…`，
   *  磁盘路径走 resolveDisk）。上一行续接记录缺失 / 被逐出时，尾帧当下一行的 first_frame。 */
  mediaTailFrame: (name: string) =>
    studioPost<{ name: string; id: string }>("/studio/media/tail-frame", { name }),
  /** 自定义目录（M9g）：挂进来的目录是一条真根，坐标首段是 `d-<10 hex>`。
   *  摘掉只摘配置 —— 目录里是用户自己的文件，后端不碰磁盘。 */
  mediaDirs: () => call<{ dirs: MediaRoot[]; max: number }>("/studio/media/dirs"),
  mediaDirAdd: (path: string) =>
    studioPost<{ dir: MediaRoot; dirs: MediaRoot[] }>("/studio/media/dirs", { action: "add", path }),
  mediaDirRemove: (path: string) =>
    studioPost<{ removed: string; dirs: MediaRoot[] }>("/studio/media/dirs", { action: "remove", path }),
  // 云端素材根：状态只读本地缓存，refresh 才打云端（带 dir 时连那一层目录索引一起重取）。
  cloudStatus: () => call<CloudStatus>("/studio/cloud/status"),
  cloudRefresh: (dir = "") =>
    studioPost<CloudStatus>("/studio/cloud/refresh", { dir }),

  /* ---- 提示词（读侧；写侧 M12） ---- */
  promptsList: () => studioPost<{
    prompts: PromptEntry[];
    counts: { image: number; video: number };
    prompts_dir: string;
    presets_dir: string;
    custom_dir: string;
  }>("/studio/prompts/list"),
  /** 云端提示词镜像：把带 `prompts` 标签的云端目录镜像进 `presets/` 池（云端刷新里已带这一发）。 */
  promptsMirror: () => studioPost<{
    directories: number;
    mirrored: number;
    added: number;
    removed: number;
    covers: number;
    offline: string[];
  }>("/studio/prompts/mirror"),
  promptsPreviews: (names: string[]) =>
    studioPost<{ previews: Record<string, string> }>("/studio/prompts/previews", { names }),
  promptsLoad: (name: string) =>
    studioPost<{ name: string; text: string; source?: string; path?: string }>(
      "/studio/prompts/load", { name }),
  promptsLines: (name: string, offset = 0, limit = 50, match = "") =>
    studioPost<{ name: string; total: number; texts: string[] }>(
      "/studio/prompts/lines", { name, offset, limit, query: match }),
  promptsRandom: (count = 1, kind = "") =>
    studioPost<{ texts: string[] }>("/studio/prompts/random", { count, kind }),
  /** 把素材库那张产物钉成这条提示词的封面（sidecar JPEG，512px 长边 + 带 w/h 的指针）。
   *  预设池只读（403）、条目或那张素材不在（404）由后端直说。 */
  promptsSetCover: (name: string, source: { filename: string; subfolder?: string }) =>
    studioPost<{ name: string; cover: string; cover_v: number }>(
      "/studio/prompts/set_cover", { name, filename: source.filename, subfolder: source.subfolder || "" }),
  /** 删一条提示词与它的封面（只认 custom 池，预设池 403）。 */
  promptsDelete: (name: string) =>
    studioPost<{ name: string }>("/studio/prompts/delete", { name }),
  /** 存一条提示词（M11 写侧）：同名后端追加 `-1` / `-2`，`renamed` 说清存成了哪一条。 */
  promptsSave: (name: string, text: string, source: "custom" | "video" = "custom") =>
    studioPost<{ name: string; source: string; path: string; size: number; renamed: boolean; kind: string }>(
      "/studio/prompts/save", { name, text, source }),

  /* ---- 技能（M11）：正文进 LLM 系统位，默认参数是这条技能自带的预设值 ---- */
  skillsList: () => call<{
    skills: SkillRow[];
    max: number;
    /** 分类键名表（顺序就是分组顺序），标签在前端 i18n —— 与后端 CATEGORIES 逐字一致。 */
    categories: string[];
    /** 本引擎跑不动的那三类（无模板执行层）：不进技能下拉。 */
    gen_categories: string[];
    skills_dir: string;
    presets_dir: string;
    custom_dir: string;
  }>("/studio/skills"),
  skillsLoad: (id: string) =>
    studioPost<{ skill: SkillRow & { body: string; path: string } }>("/studio/skills/load", { id }),
  skillsSave: (payload: {
    id?: string; title?: string; desc?: string; body: string; category?: string;
    defaults?: Record<string, unknown>;
  }) => studioPost<{ skill: SkillRow & { body: string; path: string } }>("/studio/skills/save", payload),
  skillsDelete: (id: string) =>
    studioPost<{ id: string; source: string; removed: boolean }>("/studio/skills/delete", { id }),

  /* ---- LLM 链（M11）：密钥只进不出，没密钥后端直说 409 ---- */
  llmConfig: () => call<LlmConfigView>("/studio/llm/config"),
  llmSaveConfig: (patch: Record<string, unknown>) =>
    studioPost<{ config: LlmConfigView }>("/studio/llm/config", patch),
  /** 取模型列表（M15 自动那一发）：地址与密钥随请求走 —— 表单里改过地址就能取，不必先保存。
   *  本机端点（LM Studio / Ollama）不吃密钥；`api_key` 只吃这一发，后端不落盘、不回显。 */
  llmModels: (req: { base_url?: string; api_key?: string } = {}) =>
    studioPost<LlmModelsResult>("/studio/llm/models", req),
  /** 自动检测本机 LLM 服务：哪几家在跑（LM Studio / Ollama / Strata / 自建本地端点）。
   *  只问「在不在」，不发 chat；设置页据此自动切到在跑的那一档。 */
  llmDetect: () => call<LlmDetectResult>("/studio/llm/detect"),
  llmTest: (prompt = "ping") =>
    studioPost<{ model: string; reply: string; usage: Record<string, unknown>; latency_ms: number }>(
      "/studio/llm/test", { prompt }),
  llmEnhance: (prompt: string, opts: { skill?: string; system?: string; model?: string } = {}) =>
    studioPost<{ text: string; model: string; usage: Record<string, unknown> }>(
      "/studio/llm/enhance", { prompt, ...opts }),
  /** 图片反推（非流式）：编辑页那颗「反推」吃这一条 —— 它要整段正文。
   *  结果由后端写进同目录的 `.txt` 旁车，旁车已存在且语言档对得上时直接吃缓存。
   *  逐 token 上屏走 llmStream({ task: "reverse", id, language })。 */
  llmReverse: (id: string, opts: { prompt?: string; skill?: string; system?: string; language?: string } = {}) =>
    studioPost<ReverseResult>("/studio/llm/reverse", { id, ...opts }),
  /** 视频反推（非流式）：`frames` 给抽好的帧（`[{t, data}]`，带时间标签）时按时间轴问模型，
   *  给整数时由后端 ffmpeg 均分取帧。结果写进视频同名的 `.rp.txt`
   *  （同名 `.txt` 是「视频再来一发」读进去的生效参数旁车，不能覆盖），缓存按「语言 + 帧数」失效。 */
  llmReverseVideo: (
    id: string,
    opts: {
      prompt?: string;
      skill?: string;
      system?: string;
      language?: string;
      frames?: number | { t: number; data: string }[];
      range?: { start: number; end: number; duration: number };
    } = {},
  ) => studioPost<ReverseVideoResult>("/studio/llm/reverse-video", { id, ...opts }),
  /** 流式生成（SSE）：逐帧交回思考与正文，收尾给 meta。参数错后端给 HTTP 400，不给空流。
   *  反推两条也走这一条（`task: "reverse"` / `"reverse_video"`）：正文收完由后端落旁车，
   *  收尾那条 meta 带 `txt_file`。`signal` 是页上的取消钮。 */
  llmStream: (payload: Record<string, unknown>, onFrame: (frame: LlmFrame) => void, signal?: AbortSignal) =>
    streamLlm(payload, onFrame, signal),
  /** 故事板镜头表（非流式，结构档）：与工具 studio_storyboard_shots 同构；
   *  UI 腿的画布故事板节点走 llmStream（task: "storyboard_shots"）逐 token 上屏。 */
  llmStoryboard: (payload: { prompt: string; skill?: string; system?: string; model?: string }) =>
    studioPost<{ shots: Array<Record<string, unknown>>; raw: string; model: string; usage: Record<string, unknown> }>(
      "/studio/llm/storyboard", payload),



  /* ---- 配方 ---- */
  recipesList: () => studioPost<{ recipes: RecipeRow[]; recipes_dir: string }>("/studio/recipes/list"),
  recipesLoad: (name: string) =>
    studioPost<{ name: string; source: string; meta: Record<string, unknown>; assets: RecipeAsset[]; samples: string[] }>(
      "/studio/recipes/load", { name }),
  recipesSave: (payload: Record<string, unknown>) =>
    studioPost<{ name: string; source: string; recipe: Record<string, unknown> }>("/studio/recipes/save", payload),
  recipesCopy: (name: string, newName = "") =>
    studioPost<{ name: string }>("/studio/recipes/copy", { name, new_name: newName }),
  recipesDelete: (name: string) => studioPost("/studio/recipes/delete", { name }),
  recipesSetHero: (name: string, hero: string) =>
    studioPost<{ hero: string }>("/studio/recipes/set_hero", { name, hero }),
  recipesDeleteSample: (name: string, file: string) =>
    studioPost("/studio/recipes/delete_sample", { name, file }),
  recipesAddResults: (name: string, index: number, results: string[]) =>
    studioPost("/studio/recipes/add_results", { name, index, results }),
  recipesSetDuration: (name: string, index: number, durationSec: number) =>
    studioPost("/studio/recipes/set_segment_duration", { name, index, duration_sec: durationSec }),
  /** 导演 spec：后端把配方素材复制进 input/，交回引擎能直接吃的相对名。 */
  recipesSpec: (name: string) => studioPost<{ spec: DirectorSpec }>("/studio/recipes/director_spec", { name }),
  /** 故事板 → 配方：整份镜头表落一条 video_director 配方（行首帧 / 行参考复制进 assets/）。 */
  recipesFromStoryboard: (payload: { name: string; title?: string; shots: StoryboardShot[] }) =>
    studioPost<{ name: string; segments: number; identity_images: number }>("/studio/recipes/from-storyboard", payload),

  /** 画布拖入素材：一次一个文件，落进输入目录（不跑队列、不吃显存）。
   *  交回 {filename, subfolder, path}：节点存的就是 filename（输入目录相对名）。 */
  canvasUpload: async (file: File): Promise<{ filename: string; subfolder: string; path: string }> => {
    // 后端把整份请求体当文件字节收（canvas.py 的 `await request.read()`），文件名在查询串上：
    // 这里发 multipart 的话落盘的是那一层信封（boundary + 头 + 图字节），预览就是一张坏图。
    const h: Record<string, string> = { "Content-Type": "application/octet-stream" };
    if (token) h["X-Neo-Token"] = token;
    let res: Response;
    try {
      res = await fetch(`/studio/canvas/upload${q({ name: file.name })}${qs("&")}`,
        { method: "POST", body: file, headers: h });
    } catch (exc) {
      throw new EngineError("service_unreachable", tf("服务不可达：{0}", String(exc)), 0);
    }
    const body = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw engineErrorOf(body, res.status, tf("上传失败 {0}", res.status));
    }
    return body as { filename: string; subfolder: string; path: string };
  },
};

/* ============ 程序内 Agent 循环（/studio/agent/*）：会话 ⊇ run，错误码原样上屏 ============ */

/** 会话记录（`sessions/<sid>.json` 的读侧形状）。 */
export interface AgentSession {
  id: string;
  title: string;
  created: string;
  updated: string;
  run_count: number;
}

/** 对话历史的一条（`sessions/<sid>.log.jsonl`）：role = user/assistant，
 *  kind = goal/action/tool_result/note/context_summary（context_summary = 压缩摘要 marker）。 */
export interface AgentLogEntry {
  ts: string;
  run_id: string;
  role: string;
  kind: string;
  text: string;
}

/** 运行记录（`runs/<rid>.json`）：status = running/succeeded/failed/cancelled/budget_exceeded/interrupted。 */
export interface AgentRun {
  run_id: string;
  session_id: string;
  goal: string;
  /** 绑定技能 id（空串 = 未绑定）。 */
  skill: string;
  /** @ 提及素材 id 表（素材坐标；空表 = 无）。 */
  mentions: string[];
  status: string;
  steps: number;
  max_steps: number;
  /** 上下文携带超上限从头截断过（明账位）。 */
  context_truncated: boolean;
  /** 上下文压缩过（丢条压成摘要写回 marker；明账位）。 */
  context_compacted: boolean;
  artifacts: string[];
  summary: string;
  code: string;
  message: string;
  config: Record<string, unknown>;
  created: string;
  updated: string;
  started: string;
  finished: string | null;
}

/** 步骤日志的一条（`runs/<rid>.steps.jsonl` / SSE `event: step`）。 */
export interface AgentStep {
  ts: string;
  step: number;
  kind: string;
  text: string;
  data?: Record<string, unknown>;
}

/** 审计记录的一条（`<数据根>/logs/agent-audit.jsonl` 的行形状；args 是摘要不是原文）。 */
export interface AgentAuditEntry {
  ts: string;
  tool: string;
  ok: boolean;
  code: string;
  ms: number;
  args: string;
  detail?: Record<string, unknown>;
}

export const agent = {
  sessions: (limit = 50, offset = 0) =>
    call<{ sessions: AgentSession[]; limit: number; offset: number }>(`/studio/agent/sessions${q({ limit, offset })}`),
  /** 全局目标历史（新在前、相邻重复折叠）：输入框 ↑↓ 召回从这里取。 */
  goalHistory: (limit = 50) =>
    call<{ history: string[]; limit: number }>(`/studio/agent/history${q({ limit })}`),
  /** 新建会话（可空，之后再发 run）。 */
  createSession: () =>
    studioPost<{ session_id: string; title: string }>("/studio/agent/sessions"),
  /** 会话记录 + 对话历史（limit 分页；未知 id 404 agent_session_not_found）。 */
  session: (id: string, limit = 500) =>
    call<{ session: AgentSession; history: AgentLogEntry[]; history_total: number; limit: number }>(
      `/studio/agent/sessions/${encodeURIComponent(id)}${q({ limit })}`),
  /** 删会话：级联删其下 run 记录与步骤日志；有运行在飞 409 agent_run_busy。 */
  deleteSession: (id: string) =>
    call<{ id: string; removed_runs: number }>(`/studio/agent/sessions/${encodeURIComponent(id)}`, { method: "DELETE" }),
  /** 发起运行：goal 空 400 agent_goal_missing；LLM 未就绪 409；全局在飞 409 agent_run_busy；skill 点名不存在 404 skills_not_found。
   *  `model` / `reasoning` 是运行级覆盖（空 = 跟配置走；reasoning 空串 = 不送这一位）。
   *  `plan_mode` = true 时运行进规划相（只读工具面 → plan 动作 → awaiting_approval）。 */
  startRun: (opts: {
    goal: string;
    sessionId?: string;
    maxSteps?: number;
    skill?: string;
    model?: string;
    reasoning?: string;
    mentions?: string[];
    planMode?: boolean;
  }) =>
    studioPost<{ session_id: string; run_id: string }>("/studio/agent/run", {
      goal: opts.goal,
      session_id: opts.sessionId ?? "",
      ...(opts.maxSteps === undefined ? {} : { max_steps: opts.maxSteps }),
      ...(opts.skill ? { skill: opts.skill } : {}),
      ...(opts.model ? { model: opts.model } : {}),
      ...(opts.reasoning === undefined ? {} : { reasoning_effort: opts.reasoning }),
      ...(opts.mentions && opts.mentions.length ? { mentions: opts.mentions } : {}),
      ...(opts.planMode ? { plan_mode: true } : {}),
    }),
  runs: (limit = 50, offset = 0) =>
    call<{ runs: AgentRun[]; limit: number; offset: number }>(`/studio/agent/runs${q({ limit, offset })}`),
  sessionRuns: (id: string, limit = 50) =>
    call<{ runs: AgentRun[]; limit: number; offset: number }>(
      `/studio/agent/sessions/${encodeURIComponent(id)}/runs${q({ limit })}`),
  /** 单份运行全记录 + 已落盘步骤；未知 id 404 agent_run_not_found。 */
  run: (id: string) =>
    call<{ run: AgentRun; steps: AgentStep[] }>(`/studio/agent/runs/${encodeURIComponent(id)}`),
  /** 取消：步间生效；在飞引擎作业同一条腿取消。 */
  cancelRun: (id: string) =>
    studioPost<{ run: AgentRun | null; cancelled: boolean }>(`/studio/agent/runs/${encodeURIComponent(id)}/cancel`),
  /** 运行中插话（P4）：排队不抢占，每步 LLM 决策之前注入。回 {queued} = 排入后的队列深度。
   *  码：运行不存在 404 / 空文本 400 agent_steer_empty / 不在飞 409 agent_run_not_running /
   *  队满 409 agent_steer_queue_full。 */
  steerRunMessage: (id: string, text: string) =>
    studioPost<{ queued: number }>(`/studio/agent/runs/${encodeURIComponent(id)}/message`, { text }),
  /** 审批（计划模式）：approve → 进执行相；reject → 回规划相带反馈。 */
  approveRun: (id: string, decision: 'approve' | 'reject', feedback = '') =>
    studioPost<{ run: AgentRun; decision: string }>(`/studio/agent/runs/${encodeURIComponent(id)}/approve`, { decision, feedback }),
  /** 审计尾（设置页 Agent 档入口）：新在前 + 分页；文件缺 = 空清单；坏行跳过并计 skipped。 */
  audit: (limit = 50, offset = 0) =>
    call<{
      entries: AgentAuditEntry[];
      total: number;
      skipped: number;
      limit: number;
      offset: number;
      path: string;
    }>(`/studio/agent/audit${q({ limit, offset })}`),
};

/** Agent 步骤流：先补发落盘历史再接 live tail；终态推 final 后收流（与作业事件流同口径）。 */
export function openAgentRunEvents(
  runId: string,
  onStep: (step: AgentStep) => void,
  onFinal: (run: AgentRun) => void,
  onError?: (message: string) => void,
): () => void {
  const source = new EventSource(`/studio/agent/runs/${encodeURIComponent(runId)}/events${qs()}`);
  source.addEventListener("step", (e: MessageEvent) => onStep(JSON.parse(e.data) as AgentStep));
  source.addEventListener("final", (e: MessageEvent) => {
    onFinal(JSON.parse(e.data) as AgentRun);
    source.close();
  });
  source.addEventListener("error", () => {
    onError?.(t("步骤流断开"));
    source.close();
  });
  return () => source.close();
}


/* ============ M13：3D 姿势页的数据形状（后端真值 app/neostudio/pose.py） ============ */

/** /studio/pose/status：姿势页开局的闸门。installed 决定出不出画布，hint 是缺包时那句人话。 */
export interface PoseStatus {
  installed: boolean;
  /** 产物来自哪一级：data（数据根，同步脚本灌的）/ package（随包副本）/ 空串（没有）。 */
  dist_source: string;
  dist_dir: string;
  models_present: boolean;
  /** 桥的能力位：hostUi=true 就是「宿主自带控件面板，页面收起自己的 demo 控件」。 */
  caps: Record<string, boolean>;
  bridge: { messages: string[]; caps: Record<string, boolean> };
  scenes: { name: string }[];
  /** 随包姿势库（`<数据根>/pose/lib`）：未同步时 lib_entries 是 0，弹窗出同步指引而不是空浏览器。 */
  lib_dir: string;
  lib_installed: boolean;
  lib_entries: number;
  export_dir: string;
  hint: string;
}

/** 一条库条目（合并库 index.json 的 entries 行）：一整场（多人 + 道具 + 视角），套上走 scene/apply。 */
export interface PoseLibEntry {
  id: string;
  label?: string;
  path?: string;
  groups?: string[];
  categories?: string[];
  tags?: string[];
  source?: string;
  origin?: string;
  charKey?: string;
  people?: number;
  props?: number;
  preview?: Record<string, string>;
  [key: string]: unknown;
}

/** 合并库索引（姿势仓库 scripts/poseLib.mjs merged 的产物）：同 id 本地胜出，每条带 origin。 */
export interface PoseLibIndex {
  count?: number;
  groups?: { key: string; label?: string; count?: number }[];
  entries?: PoseLibEntry[];
}

/** 一张导出图落进素材库的回报：id 是后端坐标（gallery/Pose/<文件>），送进编辑页吃这一条。 */
export interface PoseExportImage {
  filename: string; subfolder: string; id: string; path: string; size: number;
}

/** 一批 ControlNet 图组的回报：saved 的顺序就是请求里 files 的顺序（控制图按同下标取）。 */
export interface PoseExportSet {
  count: number; saved: string[]; subfolder: string; dir: string;
}




/* ============ M6 迁移层：/studio/* 文件层客户端 ============
 * 后端真值：app/neostudio/{home_layout,canvas,media,prompts,recipes,caps}.py。
 * 铁律不变：错误码原样上屏，UI 不粉饰、不静默降级。 */

/** GET /studio/caps 的能力闸门：页面出不出控件只认这一份，不认前端常量。 */
export interface CapsFamily {
  id: string;
  display: string;
  media: string;
  caps: Record<string, boolean>;
}

/** 一颗编辑页要用的 LoRA（app/neostudio/caps.py 的 probe_loras，M14）：
 *  `available` = 文件在 `<模型根>/loras/` 下真的存在；`abs_path` 只在存在时给（引擎吃绝对路径）。
 *  `family` = 引擎 header 键签名认出来的那一族（`registry.lora_family`，与模型面板筛 LoRA 同源）；
 *  引擎没起 / 签名零命中 = 空串，闸门落回按能力位挑家族。 */
export interface CapsLora {
  id: string;
  mode: string;
  label: string;
  path: string;
  abs_path: string;
  strength: number;
  available: boolean;
  family?: string;
}

export interface Caps {
  version: string;
  engine_ready: boolean;
  engine_version: string;
  image_families: Record<string, CapsFamily>;
  video_families: Record<string, CapsFamily>;
  frames_grid: string;
  frames_grid_note: string;
  ref_limits: Record<string, number>;
  nodes_unsupported: string[];
  features: Record<string, boolean>;
  /** 编辑页那三发 LoRA（扩图 / 换头 / 换身，M14）：旧版后端没这一键时按空表处理（全不可用） */
  loras?: Record<string, CapsLora>;
  notes: string[];
}

/** 首页版式（app/neostudio/home_layout.py 的形状，字段与后端 normalize_layout 同名）。 */
export interface HomeHero {
  /** 大标题三段 + 副标题 + 出图按钮文案：后端 _HERO_KEYS 那五行，缺一行就落注册表默认文案。 */
  title?: string;
  accent?: string;
  suffix?: string;
  sub?: string;
  cta?: string;
  off?: boolean;
  cta_off?: boolean;
}

export interface HomeLayout {
  sections: string[];
  hidden_sections: string[];
  order: Record<string, string[]>;
  hidden: string[];
  custom: StudioCardRaw[];
  cols: number;
  hero: HomeHero;
}

export interface StudioCardRaw {
  id: string;
  section: string;
  title: string;
  sub: string;
  icon: string;
  target: string;
  value: string;
  url: string;
  /** 参数预设（target = "preset"）：落点页 + 钉进参数面板的那一发 + 预填提示词。
   *  形状门在 app/neostudio/home_layout.py 的 _preset()：认不出的一律不收。 */
  preset?: GenPreset;
}

export interface CanvasViewport { x: number; y: number; k: number; }

export interface CanvasProject {
  id: string;
  title: string;
  nodes: Record<string, unknown>[];
  connections: Record<string, unknown>[];
  viewport: CanvasViewport;
  /** 背景三挡（app/neostudio/canvas.py 的 BACKGROUND_MODES）：后端归一化后必给，
   *  类型放宽到可选是防旧版写下的文件里没有这一键 */
  background_mode?: string;
  updated: number;
}

export interface CanvasSummary {
  id: string;
  title: string;
  /** 节点张数：索引里带这一位时给（canvas.py 的 _index_list 只发 id/title/updated，
   *  旧版索引文件里也没有这一位），所以类型只能是可选 */
  nodes?: number;
  updated: number;
}

/** 素材库的根名：四棵固定根，加上用户挂进来的自定义根（M9g，形状 `d-<10 hex>`）。
 *  自定义根是运行期从后端读出来的，类型只能放宽到 string —— 认根的闸在
 *  `lib/gallery-layout.ts` 的 `splitAssetId(id, extraRoots)`，不在类型里。 */
export type MediaRootId = "gallery" | "output" | "input" | "cloud" | (string & {});

/** 自定义目录根的 id 前缀（与后端 `media_dirs.ID_PREFIX` 逐字一致）。 */
export const CUSTOM_ROOT_PREFIX = "d-";

/** 素材库的两个 tab（M9f 合并根）：素材 tab 一个 tab 看三样（素材库 / 输入 / 云端）。 */
export type LibraryTabId = "material" | "output";

/** 全库归类的四个维度（这一轮只做类型维度，用途维度留后续）。 */
export type MediaKindKey = "image" | "video" | "audio" | "text";

export interface MediaRoot {
  id: MediaRootId;
  label: string;
  path: string;
  exists: boolean;
  /** 自定义根（M9g）才带这一位：固定根没有，读 `undefined`。 */
  custom?: boolean;
}

/** 一条素材（`GET /studio/media/list` 的 items 项 / `take` 与 `uploads` 的返回）。
 *  `url` 是缩略图直链，出不了图的给空串；`src` 是原文件直链 —— 两条都由后端拼好，
 *  前端不判扩展名、不拼址（token 只有服务端知道，手拼的址在配对端上就是破图）。 */
export interface MediaAsset {
  id: string;
  name: string;
  basename: string;
  kind: string;
  ext: string;
  size: number;
  modified: number;
  w: number;
  h: number;
  thumb_ok: boolean;
  url: string;
  src: string;
  /** 视频卡面的预览小片直链（M9j）：480p / 10s 静音片，进视野自动播吃这一条。
   *  空 = 这一条没有预览（本机没有 ffmpeg，或云端没压过）：卡片落静封面 + 原文件首帧。 */
  preview_url?: string;
  path?: string;
  /** 云端根专用：这一条的原文件在不在本地缓存、索引里带不带正文。 */
  cached?: boolean;
  has_text?: boolean;
}

/** 一个目录（素材库卡片的数据源）：`cover` 是这一层最新那张出得了图的图片。 */
export interface MediaDir {
  id: string;
  name: string;
  kind: "dir";
  count: number;
  modified: number;
  cover: string;
  cover_url: string;
  /** 封面自己的像素（M9h）：目录卡从此按封面的真实比例占位，不再钉死方形裁封面。
   *  云端索引不带像素 —— 给 0 时前端按竖档占位，图到位由 `load` 写真比例。 */
  cover_w?: number;
  cover_h?: number;
  /** 云端根专用：主索引给的标签、这一层的 `rev`、目录索引缓存了没有。 */
  tags?: string[];
  rev?: string;
  cached?: boolean;
  /** 跨根虚拟目录卡（M9f 合并根）：云端卡是只读根，`source` 标出它是本机还是云端来的。
   *  `custom`（M9g）= 用户挂进来的自定义目录卡，可浏览可删条目，摘掉它只摘配置。 */
  read_only?: boolean;
  source?: "local" | "oss" | "custom";
}

export interface MediaList {
  id: string;
  root: MediaRootId;
  path: string;
  dirs: MediaDir[];
  total: number;
  offset: number;
  limit: number;
  items: MediaAsset[];
  truncated: boolean;
  /** 素材库根层那几张跨根卡（云端 / 输入）：只进 `dirs`，不计进 `total`（total 是文件数）。 */
  virtual?: number;
}

/** 全库归类视图的一页（`GET /studio/media/kind`）：计数与条目同一次扫描出来，口径必须一致。 */
export interface MediaKindResponse {
  tab: LibraryTabId;
  kind: string;
  counts: Record<MediaKindKey, number>;
  total: number;
  offset: number;
  limit: number;
  items: MediaAsset[];
  truncated: boolean;
  /** 全库命中超过后端上限（400 条）：页脚要写明「只铺前 400 条」。 */
  capped: boolean;
}

export interface MediaTreeResponse {
  id: string;
  name: string;
  path: string;
  dirs: MediaTreeNode[];
}

/** 目录树节点（app/neostudio/media.py 的 _tree 形状）：`id` 就是下一层的坐标，不带尾斜杠。 */
export interface MediaTreeNode {
  id: string;
  name: string;
  dirs: MediaTreeNode[];
}

/** 云端素材根的状态（app/neostudio/cloud.py 的 status_payload）。 */
export interface CloudStatus {
  enabled: boolean;
  index_url: string;
  base_url: string;
  index_cached: boolean;
  index_path: string;
  generated_at: string;
  dirs: number;
  dirs_cached: number;
  files_cached: number;
  items_total: number;
  cache_dir: string;
  sync_interval_hours: number;
  /** 只有 `/studio/cloud/refresh` 的响应里有：这一发云端提示词镜像的净变化。 */
  mirror?: {
    directories: number;
    mirrored: number;
    added: number;
    removed: number;
    covers: number;
    offline: string[];
    error?: string;
  };
}

/** 提示词条目（app/neostudio/prompts.py 的行形状，源端 list_prompts 同口径）。
 *  三条来路都在这一份上：`media` 是镜像时记下的云端产物本体（图位 / 预览位），
 *  `cover` + `cover_media` 是正文旁边的 sidecar 与它那条指针（`src` 本体、`url` 缩略图），
 *  `dir_cover` 是随包预设没 sidecar 时补的那张云端目录封面。直链一律后端拼好下发。 */
export interface PromptEntry {
  name: string;
  tags: string[];
  /** 来源池：`presets` 是云端镜像与随包预设（只读），`custom` 是用户自己的。 */
  source?: "custom" | "presets";
  /** 文件时间（源端 `_mtime`，秒）：排序与「多久前」都吃这一位。 */
  _mtime?: number;
  /** 封面 sidecar 的文件名（源端口径：有封面就是真名，空就是没有）。 */
  cover?: string;
  cover_v?: number;
  size?: number;
  modified?: number;
  /** 列表里混进来的配方条目：提示词库不铺它（配方有导演页那一张自己的入口）。 */
  isRecipe?: boolean;
  /** 云端那条媒体本体（镜像时记下的产物）：`type` 定图位还是预览位，`preview` 带 480p 小片。 */
  media?: {
    filename: string;
    subfolder: string;
    type: "image" | "video";
    preview?: boolean;
    preview_src?: string;
    src?: string;
    url?: string;
  };
  /** 封面那条指针（`<条>.cover.json`）：卡片自动播的就是它记的那条成片。
   *  `src` / `url` 由后端翻成我们自己的云端直链（`local=1`，只吃本机缓存那份）。
   *  `cached` 只在云端来路上有：本机缓存里那一发在不在盘。直链照着铺图，没缓存就是破图。 */
  cover_media?: {
    filename: string;
    subfolder: string;
    kind: "image" | "video";
    w?: number;
    h?: number;
    src?: string;
    url?: string;
    /** 没缓存那发的原图按需下载链（local=0，路由吃云端流）：灯箱一律原图，不落 512 充数。 */
    src_cloud?: string;
    /** 视频封面对应那条成片的预览小片直链（M9j）：480p 静音片，卡片自动播吃这一条。
     *  只有云端来路且发布侧压过预览时才有；原片那条（`src`）只交给灯箱，且要本机缓存过。 */
    preview_src?: string;
    cached?: boolean;
  };
  /** 预设池条目没带封面 sidecar 时补的云端目录封面（只读本地缓存的主索引，不联网）。 */
  dir_cover?: { filename: string; subfolder?: string; cover_url: string; src?: string };
  /** 旧字段（M9e 形状）：M9f 之后由 cover / cover_v 顶上，留着给旧调用方不炸。 */
  has_cover?: boolean;
}


export interface RecipeRow {
  name: string;
  source: "custom" | "presets";
  type: string;
  title: string;
  segments: number;
  hero: string;
  cover: string;
  modified: number;
}

export interface RecipeAsset {
  file: string;
  kind: string;
  size: number;
  modified: number;
}

export interface RecipeSegment {
  prompt: string;
  duration_sec: number;
  first_frame?: string;
  last_frame?: string;
  refs?: Record<string, string[]>;
  results?: string[];
  [key: string]: unknown;
}

/** 导演 spec：后端把配方 assets/ 复制进 input/ 后交回的引擎可用相对名。 */
export interface DirectorSpec {
  shared: Record<string, unknown>;
  segments: Record<string, unknown>[];
  identity_images?: string[];
}

/** 取一条素材的直链：`mode` 必填（thumb / file / text），后端不给「默认是啥」留猜的机会。
 *
 *  清单与 take 返回里已带拼好的 `url` / `src`，优先用那两条。这里只服务「手里只有 id」
 *  的场合（灯箱换尺寸、结果卡复用素材）。token 在这里带上 —— `<img src>` 发不出请求头。 */
/** 取一条素材的直链：纯逻辑在 lib/asset-urls（token 折进参数恒一个 `?`，判据可在 Node 跑）；
 *  清单与 take 返回里已带拼好的 `url` / `src`，优先用那两条。 */
export { assetUrl, recipeAssetUrl, recipeCoverUrl } from "./lib/asset-urls";
export type { AssetMode } from "./lib/asset-urls";

/** 提示词封面直链：cover_v 进查询串当缓存键（后端 max-age=0 must-revalidate）。
 *  实现住在 lib/prompt-urls.ts —— 那一层不吃 location，判据才能在 Node 里跑。 */
export { promptCoverUrl } from "./lib/prompt-urls";


/** 产物名归一：引擎交回的产物名是**绝对路径**（`api.py` 直接给 `Path` 串），
 *  素材坐标要的是「产物根内的相对名」。产物固定平铺落产物根（`paths.out_root()`），
 *  取末段就是根内相对名。整条绝对路径塞进 `output/<绝对路径>`，后端
 *  `files.resolve_in` 一句 `path_forbidden`「文件名不允许是绝对路径」（真机实测）——
 *  缩略图、灯箱、上画布、删除四条全走这一条归一，破图只在这一处收口。 */
export function artifactName(name: string): string {
  const parts = String(name).split(/[\\/]+/).filter(Boolean);
  return parts[parts.length - 1] ?? "";
}

/** 产物的素材坐标：`output/<根内相对名>`（缩略 / 灯箱 / 上画布 / 删除同一套）。 */
export function artifactMediaId(name: string): string {
  return `output/${artifactName(name)}`;
}

/** 产物直链：给 <img src> / <video src> 用。产物落 output 根，走的就是素材那一条口。 */
export function artifactUrl(name: string): string {
  return assetUrl(artifactMediaId(name), "file");
}

/** 输入目录素材直链：与产物同一套坐标，同一条口。 */
export function inputUrl(name: string): string {
  return assetUrl(`input/${name}`, "file");
}

/** 打开目录：桌面壳里交给资源管理器（Rust 命令 open_dir）；浏览器直连没有这个能力，明说不装。 */
export async function openDir(kind: DirKind): Promise<string> {
  const tauri = (window as unknown as {
    __TAURI__?: { core?: { invoke?: (c: string, a?: object) => Promise<unknown> } };
  }).__TAURI__;
  if (!tauri?.core?.invoke) {
    throw new EngineError(
      "shell_only",
      t("打开目录只在桌面壳里可用；浏览器直连请到设置页复制路径自行打开"),
      0,
    );
  }
  return String(await tauri.core.invoke("open_dir", { kind }));
}

/** 参考素材上传：落成引擎请求体能吃的磁盘路径。 */
export async function uploadReference(file: File): Promise<{ path: string; name: string; kind: string }> {
  const form = new FormData();
  form.append("file", file);
  const h: Record<string, string> = {};
  if (token) h["X-Neo-Token"] = token;
  let res: Response;
  try {
    res = await fetch(`/engine/uploads${qs()}`, { method: "POST", body: form, headers: h });
  } catch (exc) {
    throw new EngineError("service_unreachable", tf("引擎服务不可达：{0}", String(exc)), 0);
  }
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    const err = (body as { error?: { code?: string; message?: string } }).error;
    throw new EngineError(err?.code ?? `http_${res.status}`,
      err?.message ?? tf("上传失败 {0}", res.status), res.status);
  }
  return await res.json();
}

/** 分享包下载：产物 + 参考素材 + 清单一个 zip（neolab 导入包）。打包时没收到的素材
 *  （不在盘上）宿主走 `x-package-missing` 头点名 —— 这里接住上屏，不装都收进去了。 */
export async function sharePackageDownload(id: string): Promise<{ blob: Blob; filename: string; missing: string[] }> {
  const h: Record<string, string> = {};
  if (token) h["X-Neo-Token"] = token;
  let res: Response;
  try {
    res = await fetch(`/studio/media/share-package${q({ id })}`, { headers: h });
  } catch (exc) {
    throw new EngineError("service_unreachable", tf("引擎服务不可达：{0}", String(exc)), 0);
  }
  if (!res.ok) {
    // /studio/* 那边是平的一份 {"success":false,"code","error"}（与 engineErrorOf 同口径）
    const body = await res.json().catch(() => ({}));
    const flat = body as { code?: string; error?: string };
    throw new EngineError(flat.code ?? `http_${res.status}`,
      flat.error ?? tf("分享打包失败 {0}", res.status), res.status);
  }
  const missing = res.headers.get("x-package-missing");
  const cd = res.headers.get("content-disposition") ?? "";
  const m = /filename\*=UTF-8''([^;]+)/i.exec(cd);
  return {
    blob: await res.blob(),
    filename: m ? decodeURIComponent(m[1]) : "package-neolab.zip",
    missing: missing ? decodeURIComponent(missing).split(", ").filter(Boolean) : [],
  };
}

/** 解包：neolab 分享包（multipart，与 uploadReference 同一副）—— 素材落输入根、
 *  产物落产物根、内嵌出处改写重嵌；manifest 验 app 标记，不是分享包显式拒。 */
export async function importPackageUpload(
  file: File,
): Promise<{ artifact: string; pack: string; materials: number; missing: string[]; rewritten: boolean }> {
  const form = new FormData();
  form.append("file", file);
  const h: Record<string, string> = {};
  if (token) h["X-Neo-Token"] = token;
  let res: Response;
  try {
    res = await fetch(`/studio/media/import-package${qs()}`, { method: "POST", body: form, headers: h });
  } catch (exc) {
    throw new EngineError("service_unreachable", tf("引擎服务不可达：{0}", String(exc)), 0);
  }
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    const flat = body as { code?: string; error?: string };
    throw new EngineError(flat.code ?? `http_${res.status}`,
      flat.error ?? tf("解包失败 {0}", res.status), res.status);
  }
  return await res.json();
}


/** 作业进度流的重连口径（ref: FreeVideo web/progress_connection.js，Apache-2.0）：
 *  onerror 不关流，指数退避重连（1s/2s/4s……封顶 30s，`lib/job-stream.reconnectDelayMs`），
 *  重连成功后先拉一发 `engine.job` 快照对账（终态 / 产物以快照为准），事件过
 *  `makeProgressGate` 去重（sequence 或 `(status, stage, step)` 元组）+ 终态锁 ——
 *  重连前后重复投递的同一格进度不重放，终态之后的陈旧进度不倒灌。
 *  连败 `RECONNECT_MAX_ATTEMPTS` 次才放弃（onError 报「断开 + 重连几次未恢复」），显式不静默。 */
export interface JobEventsOptions {
  /** 断线进入退避重连（attempt 从 1 起）：页面把状态行标成「重连中」，不装没事。 */
  onReconnecting?: (attempt: number) => void;
}

/** 作业进度流：终态后服务端主动收流，这里负责把订阅关掉；断线走退避重连 + 快照对账。 */
export function openJobEvents(
  jobId: string,
  onEvent: (kind: string, payload: Record<string, unknown>) => void,
  onError?: (message: string) => void,
  opts: JobEventsOptions = {},
): () => void {
  const gate = makeProgressGate();
  let source: EventSource | null = null;
  let stopped = false;   // 页面退订 / 已收口（final、timeout、放弃）：不再重连
  let backoff = 0;       // 连败次数（驱动退避时长与「重连中」标注）
  let timer: ReturnType<typeof setTimeout> | null = null;

  const stopAll = (): void => {
    stopped = true;
    if (timer !== null) { clearTimeout(timer); timer = null; }
    source?.close();
    source = null;
  };

  /** 重连成功后先对账一发全快照：终态与产物以它为准（事件只作进度）；
   *  对账失败不挡正事 —— 流自己 reconnect 后的首发 progress 就是一份快照。 */
  const reconcile = (): void => {
    engine.job(jobId)
      .then((job) => {
        if (stopped) return;
        const snap = job as unknown as Record<string, unknown>;
        if (gate.accept("snapshot", snap)) onEvent("snapshot", snap);
      })
      .catch(() => { /* 见上 */ });
  };

  const open = (): void => {
    if (stopped) return;
    const es = new EventSource(`/engine/jobs/${encodeURIComponent(jobId)}/events${qs()}`);
    source = es;
    es.addEventListener("progress", (e: MessageEvent) => {
      const payload = JSON.parse(e.data) as Record<string, unknown>;
      if (gate.accept("progress", payload)) onEvent("progress", payload);
    });
    es.addEventListener("final", (e: MessageEvent) => {
      const payload = JSON.parse(e.data) as Record<string, unknown>;
      if (gate.accept("final", payload)) onEvent("final", payload);
      stopAll();
    });
    es.addEventListener("timeout", () => {
      onError?.(t("进度流超时"));
      stopAll();
    });
    es.onopen = () => {
      if (stopped || backoff === 0) return;
      backoff = 0;
      // 放行断开前那一格的重显（状态行刷新），终态锁不受影响
      gate.rearm();
      reconcile();
    };
    es.onerror = () => {
      // 断线不关流：先掐死这条旧连接（不让浏览器内建重试跟退避抢），再按退避表重连；
      // 次数用尽放弃报错 —— 显式，不静默吞掉。
      es.close();
      if (source === es) source = null;
      if (stopped) return;
      backoff += 1;
      if (backoff > RECONNECT_MAX_ATTEMPTS) {
        onError?.(tf("进度流断开，重连 {0} 次未恢复", RECONNECT_MAX_ATTEMPTS));
        return;
      }
      opts.onReconnecting?.(backoff);
      timer = setTimeout(open, reconnectDelayMs(backoff));
    };
  };

  open();
  return stopAll;
}

/* ============ M11：LLM 链与技能（app/neostudio/llm.py · skills.py） ============ */

/** 一条技能（app/neostudio/skills.py 的 _row 形状；列表与 load 共用，load 多带 body/path）。 */
export interface SkillRow {
  id: string;
  title: string;
  desc: string;
  source: "custom" | "presets";
  /** 预设默认参数：白名单键、值已夹好，直接铺到生成参数上。 */
  defaults: Record<string, unknown>;
  /** skill.md 的字节数（列表用，正文本体要 load 那一发才有）。 */
  size: number;
  /** skill.md 的字数（剥掉 frontmatter 的正文）：写侧上限 20000 字，编辑面板照着这一位计数。 */
  chars: number;
  modified: number;
  /** 预设池只读：save / delete 那一发后端给 403，界面先把钮收掉。 */
  read_only: boolean;
  /** 分类键名（后端 CATEGORIES 那一张表，逐字照源端 CATEGORY_LABELS）；标签在前端 i18n。 */
  category: string;
  /** frontmatter 里的 tags / inputs：卡面一行小字，不参与筛选。 */
  tags: string[];
  inputs: string[];
  /** 技能声明的 max_tokens：只作展示，不改 LLM 请求（请求侧上限在 llm.py，8192）。 */
  max_tokens: number;
  /** 多段输出时的取回键（源端 multi_result 那一条），单段技能为空。 */
  result_key: string;
}

/** 出厂供应商档（app/neostudio/llm.py 的 PROVIDERS，随配置读侧一起下发）。
 *  后三枚是参考端 provider 定义的元数据（源端 studio/llm.py），前端照它铺表单：
 *  本机服务不鉴权 → 密钥格收起；模型名只能从端点列表选 → 出下拉不出空框。 */
export interface LlmProviderSpec {
  id: string;
  label: string;
  base_url: string;
  model: string;
  note: string;
  /** 密钥格显不显（参考端 show_api_key）：缺省按显处理。 */
  show_api_key?: boolean;
  /** 云厂商留密钥必 401（参考端 requires_api_key）：保存后两处都没有才给提示。 */
  requires_api_key?: boolean;
  /** dropdown：模型名只能从端点列表选；hybrid：列表拉不通回退手填（参考端 model_mode）。 */
  model_mode?: "dropdown" | "hybrid";
  /** 自定义提供商行（id 带 `custom:` 前缀）：base_url / model 是档里存着的值。 */
  custom?: boolean;
}

/** 一枚自定义提供商（读侧：密钥只有掩码，明文出不了后端）。 */
export interface LlmCustomProviderView {
  id: string;
  label: string;
  base_url: string;
  model: string;
  api_key_masked: string;
  api_key_set: boolean;
}

/** 后端交回的 LLM 配置（GET /studio/llm/config 整份）：密钥只有掩码，明文出不了后端。 */
/** 一发可选模型（后端 `parse_service_models` 归一化）：`id` 进请求体，`name` 给人看，
 *  `vision` 是端点自己声明的视觉能力（`true` / `false` 是声明过的，键缺席 = 未声明，
 *  未声明不代表不支持 —— OpenAI 兼容端点普遍不声明；只上报不校验），`loaded` 让「已加载好的」排前面。 */
export interface LlmModelRow {
  id: string;
  name?: string;
  size?: number;
  vision?: boolean;
  loaded?: boolean;
}

/** 取模型列表的交回：`source` 是列表从哪一条口取的（lmstudio / ollama / openai）。 */
export interface LlmModelsResult {
  models: LlmModelRow[];
  source: string;
  endpoint: string;
}

/** 一枚本机 LLM 服务的探测结果（GET /studio/llm/detect）：`alive` 在跑；`needs_key` 要密钥才列得出
 *  模型（Strata 本机但鉴权）；`models` 列到的条数，`-1` 是没列到。设置页据此自动切到在跑的那一档。 */
export interface LlmLocalService {
  id: string;
  label: string;
  base_url: string;
  alive: boolean;
  needs_key: boolean;
  models: number;
}

export interface LlmDetectResult {
  success?: boolean;
  services: LlmLocalService[];
}

export interface LlmConfigView {
  success?: boolean;
  provider: string;
  base_url: string;
  model: string;
  temperature: number;
  /** 输出上限：null = 不设限、由服务端自定。 */
  max_tokens: number | null;
  thinking: boolean;
  reasoning_effort: "" | "low" | "medium" | "high";
  timeout: number;
  proxy: string;
  title: string;
  /** 密钥的显示形（`sk-…abcd`）：写侧留空 = 保留原值。 */
  api_key_masked: string;
  /** 配置文件里存过密钥没有：表单靠这一位决定「留空是保留」还是「本来就没填」。 */
  api_key_set: boolean;
  providers: LlmProviderSpec[];
  /** 自定义提供商表：写侧整份一次交回（增 / 改名 / 删）。 */
  custom_providers?: LlmCustomProviderView[];
  limits: { temperature_max: number; max_tokens_max: number; timeout_max: number; prompt_chars: number };
}

/** 流式帧（app/neostudio/llm.py 的 SSE 载荷）：正文帧带 text/kind，收尾帧带 meta。
 *  反推两条的收尾 meta 多带 `txt_file`（写进去的旁车名）与 `language`（产出语言档）。 */
export interface LlmFrame {
  text?: string;
  kind?: "thinking" | "content";
  meta?: { model?: string; usage?: Record<string, unknown>; txt_file?: string; language?: string };
}

/** 反推一发（非流式）的返回：`cached` 是「吃的是旁车」，`txt_file` 是这段字在磁盘上叫什么。 */
export interface ReverseResult {
  text: string;
  model: string;
  image?: string;
  video?: string;
  frames?: number;
  language?: string;
  cached?: boolean;
  txt_file?: string;
  usage: Record<string, unknown>;
}

export type ReverseVideoResult = ReverseResult;

/**
 * 流式生成：POST + 手写 SSE 解析（EventSource 发不出 POST，也带不了请求头）。
 *
 * 后端逐帧发 `data: {...}`，收尾发 `data: [DONE]`；上游断了发 `data: [ERROR] 人话`。
 * 参数错后端直接给 HTTP 400，不给空流 —— 空流在 UI 上就是「转圈转到天荒地老」。
 */
export async function streamLlm(
  payload: Record<string, unknown>,
  onFrame: (frame: LlmFrame) => void,
  signal?: AbortSignal,
): Promise<void> {
  let res: Response;
  try {
    res = await fetch("/studio/llm/stream", {
      method: "POST",
      body: JSON.stringify(payload),
      headers: headers({ Accept: "text/event-stream" }),
      signal,
    });
  } catch (exc) {
    throw new EngineError("service_unreachable", tf("服务不可达：{0}", String(exc)), 0);
  }
  if (!res.ok || !res.body) {
    const body = await res.json().catch(() => ({}));
    throw engineErrorOf(body, res.status, tf("流式生成失败 {0}", res.status));
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  const feed = (chunk: string): boolean => {
    // 返回 false = 流已收尾（[DONE] / [ERROR]），不再读后续字节
    for (const line of chunk.split("\n")) {
      const text = line.startsWith("data:") ? line.slice(5).trim() : "";
      if (!text) continue;
      if (text === "[DONE]") return false;
      if (text.startsWith("[ERROR]")) {
        throw new EngineError("llm_stream_failed", text.slice("[ERROR]".length).trim(), 200);
      }
      try {
        onFrame(JSON.parse(text) as LlmFrame);
      } catch { /* 半截帧：等下一批字节拼齐 */ }
    }
    return true;
  };
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let cut = buf.indexOf("\n\n");
    while (cut >= 0) {
      const keepGoing = feed(buf.slice(0, cut));
      buf = buf.slice(cut + 2);
      if (!keepGoing) { reader.cancel(); return; }
      cut = buf.indexOf("\n\n");
    }
  }
  if (buf.trim()) feed(buf);
}

