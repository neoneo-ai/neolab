/**
 * ComfyUI 腿：只客户端连用户实例（缺省 8188），永不 bind —— 8188/8191 是隔离红线。
 *
 * 契约钉本地 0.44.0 实测路由：`/api/system_stats`（探测）、`/api/prompt`（提交）、
 * `/api/history/{id}`（轮询；2026-12-14 实测 0.44.0 没有 history_v2，那一发 404）、
 * `/api/view`（取件）、`/api/interrupt`（取消，POST）。
 *
 * 提交口径：/api/prompt 只吃**整幅节点图**（服务端没有参数式提交口），所以图由用户在界面
 * 备妥 —— 设置 comfyui_workflow_path 指到导出（API 格式）的 JSON；没配置就用缺省图
 * （台架同源的 H3 t2v 出厂链）。带占位符的模板走占位符填格，不带的走节点类型填格；
 * 提交前逐节点对 object_info（缺类 / 漂移点名拒，不再给一句 400 黑箱）。
 * 产物文件名由保存节点的 filename_prefix 决定，/api/view 按 (node, filename) 拉字节。
 */
import fs from 'node:fs'
import path from 'node:path'
import { httpJson } from './http.ts'
import { embedMp4Provenance } from '../provenance.ts'
import {
  ProviderError, PROVIDER_COMFYUI, comfyFailureText, DEGRADED_ITEMS,
  type ProviderAdapter, type ProviderDetail, type ProviderKind, type SubmitParams,
} from './types.ts'
import type { ProviderConfig } from './config.ts'

/** ComfyUI API 格式节点图：节点 id → { class_type, inputs }。缺省图 / 用户导出 / 填格产物都认这一形状。 */
export type ComfyGraph = Record<string, { class_type: string; inputs: Record<string, unknown> }>

/** 模板加载：没配置 / 读不到 / 不是对象 = 显式拒，绝不回落编图。 */
export function loadComfyTemplate(cfg: ProviderConfig): ComfyGraph {
  if (!cfg.comfyuiWorkflowPath) {
    throw new ProviderError({
      code: 'provider_asset_missing',
      message: 'ComfyUI 工作流模板没配置：设置 comfyui_workflow_path',
      remedy: 'ComfyUI 界面 Workflow → Export（API）导出 JSON，设置里指到绝对路径；Studio 只填格提交',
    }, PROVIDER_COMFYUI)
  }
  let parsed: unknown
  try {
    parsed = JSON.parse(fs.readFileSync(cfg.comfyuiWorkflowPath, 'utf8'))
  } catch (exc) {
    throw new ProviderError({
      code: 'provider_asset_missing',
      message: `ComfyUI 工作流模板读不到：${cfg.comfyuiWorkflowPath}`,
      remedy: `导出（API 格式）的 JSON 路径不对或文件不在：${String(exc)}`,
    }, PROVIDER_COMFYUI)
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new ProviderError({
      code: 'provider_response_invalid',
      message: 'ComfyUI 工作流模板不是对象：要 { 节点id: { class_type, inputs } } 那一幅',
    }, PROVIDER_COMFYUI)
  }
  return parsed as ComfyGraph
}

/** 填格判据（纯函数）：latent = width/height/length 三格全在的节点；sampler = KSampler；
 *  prompt = 带 text 格的节点（pos/neg 都在时认 class_type 不带 neg 的那一枚）；
 *  filename = 保存类节点（SaveVideo / SaveAnimatedWEBP / SaveImage）的 filename_prefix。
 *  每格唯一命中才填；多命中 / 缺命中点名节点号拒 —— 猜错格比拒了更难查。 */
export function fillComfyWorkflow(template: ComfyGraph, p: { prompt: string; width: number; height: number; frames: number; steps: number; cfg: number; seed: number; prefix: string }): ComfyGraph {
  const entries = Object.entries(template)
  const pick = (label: string, ids: string[]): string => {
    if (ids.length === 1) return ids[0]
    throw new ProviderError({
      code: 'provider_asset_missing',
      message: ids.length === 0
        ? `ComfyUI 工作流模板里没有${label}：填不了这一发`
        : `ComfyUI 工作流模板里${label}有多枚，猜不出填哪枚：${ids.join(' / ')}`,
    }, PROVIDER_COMFYUI)
  }
  const has = (node: Record<string, unknown> | undefined, key: string): boolean =>
    !!node && typeof node.inputs === 'object' && node.inputs !== null && key in (node.inputs as Record<string, unknown>)
  const latent = pick('latent 节点（width/height/length）',
    entries.filter(([, n]) => has(n, 'width') && has(n, 'height') && has(n, 'length')).map(([id]) => id))
  const sampler = pick('KSampler', entries.filter(([, n]) => n.class_type === 'KSampler').map(([id]) => id))
  const texts = entries.filter(([, n]) => typeof (n.inputs as Record<string, unknown> | undefined)?.text === 'string')
  const promptNode = pick('提示词文本格',
    texts.map(([id]) => id).filter((id) => !/neg/i.test(String(template[id]?.class_type ?? ''))))
  const save = pick('保存节点（filename_prefix）',
    entries.filter(([, n]) => /SaveVideo|SaveAnimatedWEBP|SaveImage/.test(String(n.class_type ?? '')) && has(n, 'filename_prefix')).map(([id]) => id))

  const out = structuredClone(template)
  const inputs = (id: string): Record<string, unknown> => {
    const node = out[id]
    if (!node || typeof node.inputs !== 'object' || node.inputs === null) node.inputs = {}
    return node.inputs as Record<string, unknown>
  }
  const li = inputs(latent)
  li.width = p.width
  li.height = p.height
  li.length = p.frames
  const si = inputs(sampler)
  si.steps = p.steps
  si.cfg = p.cfg
  si.seed = p.seed
  inputs(promptNode).text = p.prompt
  inputs(save).filename_prefix = p.prefix
  return out
}

/** 缺省图 = 台架同源的 H3 t2v 出厂链（comfyui_h3_baseline.py build_workflow 的 preset 版：
 *  skills/presets/minimax_h3_t2v/workflow.json 逐节点搬来 + 补一枚 SaveVideo —— preset 原文
 *  没有保存节点，产物落不了盘）。占位符由 submit 填：{{MODEL}}/{{TEXT_ENCODER}}/{{VAE}}/
 *  {{AUDIO_VAE}} 吃设置里的模型件名，其余吃请求参数。 */
export const COMFY_H3_T2V_TEMPLATE: ComfyGraph = {
  '1': { class_type: 'UNETLoader', inputs: { unet_name: '{{MODEL}}', weight_dtype: 'default' } },
  '2': { class_type: 'CLIPLoader', inputs: { clip_name: '{{TEXT_ENCODER}}', type: 'minimax', device: 'default' } },
  '3': { class_type: 'VAELoader', inputs: { vae_name: '{{VAE}}' } },
  '4': {
    class_type: 'MiniMaxH3ImageToVideo',
    inputs: { clip: ['2', 0], vae: ['3', 0], prompt: '{{PROMPT}}', width: '{{WIDTH}}', height: '{{HEIGHT}}', length: '{{LENGTH}}' },
  },
  '5': { class_type: 'MiniMaxH3SigmaShift', inputs: { model: ['1', 0], shift_video: 12.0, shift_audio: 3.0 } },
  '6': {
    class_type: 'KSampler',
    inputs: {
      model: ['5', 0], seed: '{{SEED}}', steps: '{{STEPS}}', cfg: 1.0,
      sampler_name: 'euler', scheduler: 'simple',
      positive: ['4', 0], negative: ['4', 0], latent_image: ['4', 1], denoise: 1.0,
    },
  },
  '7': { class_type: 'LTXVSeparateAVLatent', inputs: { av_latent: ['6', 0] } },
  '8': { class_type: 'VAEDecode', inputs: { samples: ['7', 0], vae: ['3', 0] } },
  '9': { class_type: 'VAEDecodeAudio', inputs: { samples: ['7', 1], vae: ['11', 0] } },
  '10': { class_type: 'CreateVideo', inputs: { images: ['8', 0], fps: 24, audio: ['9', 0] } },
  '11': { class_type: 'VAELoader', inputs: { vae_name: '{{AUDIO_VAE}}' } },
  '100': { class_type: 'SaveVideo', inputs: { video: ['10', 0], format: 'mp4', filename_prefix: '{{PREFIX}}' } },
}

/** 占位符填格：整格 {{KEY}} 换值（数字保持数字）；模板里有值表给不出的占位符 = 显式拒，不留半截图。 */
export function fillComfyPlaceholders(
  template: ComfyGraph,
  values: Record<string, string | number>,
): ComfyGraph {
  const out = structuredClone(template)
  const missing = new Set<string>()
  const walk = (v: unknown): unknown => {
    if (typeof v === 'string') {
      const m = /^\{\{([A-Z_]+)\}\}$/.exec(v)
      if (!m) return v
      if (!(m[1] in values)) { missing.add(m[1]); return v }
      return values[m[1]]
    }
    if (Array.isArray(v)) return v.map(walk)
    if (v && typeof v === 'object') {
      const o: Record<string, unknown> = {}
      for (const [k, x] of Object.entries(v)) o[k] = walk(x)
      return o
    }
    return v
  }
  for (const node of Object.values(out)) {
    node.inputs = walk(node.inputs) as Record<string, unknown>
  }
  if (missing.size) {
    throw new ProviderError({
      code: 'provider_asset_missing',
      message: `ComfyUI 模板占位符没有值：${[...missing].join(' / ')}`,
    }, PROVIDER_COMFYUI)
  }
  return out
}

/** object_info 逐节点校验（台架 validate_graph 同口径）：缺类 = 自定义节点没装/版本漂移；
 *  输入不在 spec = 漂移不猜；缺必填且无默认 = 显式拒；有默认就落默认（台架的 widget_default）。 */
export async function validateComfyGraph(
  base: string,
  graph: ComfyGraph,
): Promise<void> {
  for (const [nid, node] of Object.entries(graph)) {
    const { status, body } = await httpJson(`${base}/api/object_info/${encodeURIComponent(node.class_type)}`, { timeoutMs: 10_000 })
    const spec = (body && typeof body === 'object' && !Array.isArray(body)
      ? (body as Record<string, unknown>)[node.class_type]
      : undefined) as Record<string, unknown> | undefined
    if (status !== 200 || !spec) {
      throw new ProviderError({
        code: 'provider_asset_missing',
        message: `ComfyUI 实例没有节点 ${node.class_type}（节点 ${nid}：自定义节点没装或版本漂移）`,
      }, PROVIDER_COMFYUI)
    }
    const inputSpec = (spec.input && typeof spec.input === 'object' ? spec.input : {}) as Record<string, unknown>
    const required = (inputSpec.required && typeof inputSpec.required === 'object' ? inputSpec.required : {}) as Record<string, unknown>
    const optional = (inputSpec.optional && typeof inputSpec.optional === 'object' ? inputSpec.optional : {}) as Record<string, unknown>
    const known = new Set([...Object.keys(required), ...Object.keys(optional)])
    for (const name of Object.keys(node.inputs)) {
      if (!known.has(name)) {
        throw new ProviderError({
          code: 'provider_response_invalid',
          message: `ComfyUI 节点 ${nid} ${node.class_type} 的输入 ${name} 不在 spec（版本漂移，不猜）`,
        }, PROVIDER_COMFYUI)
      }
    }
    for (const [name, ispec] of Object.entries(required)) {
      if (name in node.inputs) continue
      const def = comfyWidgetDefault(ispec)
      if (def === undefined) {
        throw new ProviderError({
          code: 'provider_response_invalid',
          message: `ComfyUI 节点 ${nid} ${node.class_type} 缺必填 ${name} 且 object_info 无默认值`,
        }, PROVIDER_COMFYUI)
      }
      node.inputs[name] = def
    }
  }
}

function comfyWidgetDefault(ispec: unknown): unknown {
  if (!Array.isArray(ispec)) return undefined
  for (const part of ispec) {
    if (part && typeof part === 'object' && 'default' in (part as Record<string, unknown>)) {
      return (part as Record<string, unknown>).default
    }
  }
  return undefined
}

/**
 * 让卡门槛（MiB）：**预留给 LLM 的底线** —— 剩余显存低于这条线，LLM 可能起不来 / 一开就 OOM，
 * 那就主动让卡（ComfyUI 的驻留还出去）。
 *
 * **8192 是暂定值，不是测出来的**：真正「预留多少才够」要实测（LLM 引擎在该档位下
 * 起得来且跑得动所需的最小显存），实测完把这一枚改成实测值 —— 判据是纯函数、门槛从参数走，
 * 改这一处即可，不必动判据与调用方。**不开环境变量**（AGENTS.md：新旋钮走参数）。
 */
export const COMFY_YIELD_FREE_MIB = 8_192

/**
 * 判据（纯函数，可直打）：剩余显存低于门槛（= LLM 的预留底线）= 该让。
 * **读数缺失（null）= 不让** —— 不猜（与引擎「无读数不持有」同纪律）；
 * 非有限数同样不让，免得 NaN 比较把「读不到」误判成「该让」。
 */
export function comfyYieldNeeded(freeMib: number | null, thresholdMib: number): boolean {
  return freeMib !== null && Number.isFinite(freeMib) && freeMib < thresholdMib
}

/** 共用库模型件名解析（四角色各一格）：设置覆盖优先；否则按台架 needle 在
 *  extra_model_paths 平面目录里递归挑 .safetensors 取首命中；挑不到落 missing
 * （submit 侧点名显式拒，不静默挑别的件）。三家共用一个模型根，件名不再单独设置。 */
export function resolveComfyNames(modelRoot: string, cfg: ProviderConfig): {
  unet: string
  clip: string
  vae: string
  audioVae: string
  missing: string[]
} {
  const missing: string[] = []
  const pick = (plane: string, needle: RegExp, override: string, label: string): string => {
    if (override.trim()) return override.trim()
    const hit = walkSafetensors(path.join(modelRoot, plane)).find((rel) => needle.test(rel))
    if (hit === undefined) missing.push(`${label}: ${needle.source} 在 ${plane} 没找到`)
    return hit ?? ''
  }
  return {
    unet: pick('diffusion_models', /fl2va_pruned/i, cfg.comfyuiUnet, 'unet'),
    clip: pick('text_encoders', /qwen3vl/i, cfg.comfyuiClip, 'text_encoder'),
    vae: pick('vae', /video_vae/i, cfg.comfyuiVae, 'video vae'),
    audioVae: pick('vae', /audio_vae/i, cfg.comfyuiAudioVae, 'audio vae'),
    missing,
  }
}

function walkSafetensors(dir: string): string[] {
  const out: string[] = []
  const walk = (current: string): void => {
    let entries: string[]
    try {
      entries = fs.readdirSync(current)
    } catch {
      return
    }
    for (const name of entries) {
      const full = path.join(current, name)
      let isDir = false
      try {
        isDir = fs.statSync(full).isDirectory()
      } catch {
        continue
      }
      if (isDir) walk(full)
      else if (/\.safetensors$/i.test(name)) out.push(path.relative(dir, full))
    }
  }
  walk(dir)
  return out
}

export class ComfyUiAdapter implements ProviderAdapter {
  readonly id = PROVIDER_COMFYUI
  /** 上一次让卡时的剩余显存（MiB）：让过且卡没更紧就不重复让（巡检 5 s 一轮，不刷屏）。 */
  private lastFreeMib: number | null = null
  /** 取过件的作业：poll 会被页面轮很多次，终态取件只做一发。 */
  private readonly fetchedJobs = new Set<string>()
  /** 提交时的 request 一份：取件后补嵌出处用（收口就忘，重启不补 = 降级明账照旧）。 */
  private readonly submittedRequests = new Map<string, Record<string, unknown>>()
  /** 实例队列余数（ws status 消息）：/api/queue 只回 running/pending 列表，queue_remaining
   *  只走 /ws 推 —— 在途作业期间挂一条共享连接接住，poll 的阶段文案说「前面几发」，
   *  排队态不干等。 */
  private queueWs: WebSocket | null = null
  private queueRemaining: number | null = null

  private ensureQueueWs(): void {
    if (this.queueWs) return
    try {
      const ws = new WebSocket(this.cfg.comfyuiBaseUrl.replace(/^http/, 'ws') + '/ws')
      this.queueWs = ws
      ws.onmessage = (ev: { data: unknown }) => {
        try {
          const msg = JSON.parse(String(ev.data)) as {
            type?: string
            data?: { status?: { exec_info?: { queue_remaining?: number } } }
          }
          if (msg?.type !== 'status') return
          const n = msg.data?.status?.exec_info?.queue_remaining
          if (typeof n === 'number') this.queueRemaining = n
        } catch {
          /* 坏消息不砸：阶段文案留上一发 */
        }
      }
      ws.onclose = () => {
        if (this.queueWs === ws) {
          this.queueWs = null
          this.queueRemaining = null
        }
      }
      ws.onerror = () => { /* 连不上：阶段文案空着，下一发 submit 再挂 */ }
    } catch {
      this.queueWs = null
    }
  }

  private closeQueueWsIfIdle(): void {
    if (this.submittedRequests.size === 0 && this.queueWs) {
      this.queueWs.close()
      this.queueWs = null
      this.queueRemaining = null
    }
  }

  constructor(
    private readonly cfg: ProviderConfig,
    private readonly modelRoot: string,
    private readonly outRoot: string,
  ) {}

  async probe(): Promise<ProviderDetail | null> {
    try {
      const { status, body } = await httpJson(`${this.cfg.comfyuiBaseUrl}/api/system_stats`, { timeoutMs: 5000 })
      if (status === 200) return null
      return {
        code: 'provider_unavailable',
        message: `ComfyUI /api/system_stats HTTP ${status}`,
        detail: `地址 = ${this.cfg.comfyuiBaseUrl}`,
      }
    } catch (exc) {
      return {
        code: 'provider_unavailable',
        message: `ComfyUI 连不上：${this.cfg.comfyuiBaseUrl}`,
        detail: String(exc),
        remedy: '先起本机 ComfyUI（用户自管，缺省 8188；设置「ComfyUI 地址」可改）；Studio 永不 bind 该端口',
      }
    }
  }

  async submit(params: SubmitParams): Promise<ProviderKind> {
    const unavail = await this.probe()
    if (unavail) throw new ProviderError(unavail, PROVIDER_COMFYUI)
    // 共用库解析：设置覆盖优先，否则按台架 needle 在 extra_model_paths 平面目录里挑同件；
    // 挑不到点名缺（不静默挑别的件 —— 与缺件显式拒同一纪律）。
    const resolved = resolveComfyNames(this.modelRoot, this.cfg)
    if (resolved.missing.length) {
      throw new ProviderError({
        code: 'provider_asset_missing',
        message: `ComfyUI 共用库缺模型件：${resolved.missing.join('; ')}`,
      }, PROVIDER_COMFYUI)
    }
    // 缺省图 = 台架同源的 H3 t2v 出厂链；设置 comfyui_workflow_path 覆盖（用户自己的导出）。
    // 带占位符的模板走占位符填格，不带的走节点类型填格；保存节点缺位 = 产物落不了盘，显式拒；
    // 提交前逐节点对 object_info（缺类 / 漂移点名拒，不再给一句 400 黑箱）。
    const template = this.cfg.comfyuiWorkflowPath ? loadComfyTemplate(this.cfg) : COMFY_H3_T2V_TEMPLATE
    const width = params.width ?? 864
    const height = params.height ?? 480
    const frames = params.frames ?? 73
    const steps = params.steps ?? 20
    const prefix = (params.outPrefix || 'neo_studio').replace(/[^\w.-]/g, '_')
    const graph = /\{\{[A-Z_]+\}\}/.test(JSON.stringify(template))
      ? fillComfyPlaceholders(template, {
          MODEL: resolved.unet,
          TEXT_ENCODER: resolved.clip,
          VAE: resolved.vae,
          AUDIO_VAE: resolved.audioVae,
          PROMPT: params.prompt,
          WIDTH: width,
          HEIGHT: height,
          LENGTH: frames,
          SEED: params.seed ?? 0,
          STEPS: steps,
          PREFIX: prefix,
        })
      : fillComfyWorkflow(template, {
          prompt: params.prompt, width, height, frames, steps,
          cfg: params.cfg ?? 1.0, seed: params.seed ?? 0, prefix,
        })
    if (!Object.values(graph).some((n) => /SaveVideo|SaveAnimatedWEBP|SaveImage/.test(String(n.class_type ?? '')))) {
      throw new ProviderError({
        code: 'provider_response_invalid',
        message: 'ComfyUI 模板没有保存节点（SaveVideo / SaveAnimatedWEBP / SaveImage）：产物落不了盘',
      }, PROVIDER_COMFYUI)
    }
    await validateComfyGraph(this.cfg.comfyuiBaseUrl, graph)
    const { status, body } = await httpJson(`${this.cfg.comfyuiBaseUrl}/api/prompt`, {
      method: 'POST', body: { prompt: graph, client_id: 'neo-studio-provider' }, timeoutMs: 60_000,
    })
    if (status !== 200 || typeof (body?.prompt_id ?? '') !== 'string') {
      // 服务端拒因上屏（missing_node_type / 缺链接等原话），不再只给一句 HTTP 码
      const err = (body?.error ?? {}) as Record<string, unknown>
      const detail = typeof err.message === 'string' && err.message
        ? err.message
        : typeof err.type === 'string' && err.type ? err.type : JSON.stringify(body ?? {}).slice(0, 200)
      throw new ProviderError({
        code: 'provider_response_invalid',
        message: `ComfyUI /api/prompt HTTP ${status}${detail ? ` · ${detail}` : ''}`,
        trace: JSON.stringify(body ?? {}).slice(0, 500),
      }, PROVIDER_COMFYUI)
    }
    const now = Date.now() / 1000
    this.submittedRequests.set(String(body?.prompt_id), { ...params, provider: PROVIDER_COMFYUI })
    this.ensureQueueWs()
    return {
      id: String(body?.prompt_id), kind: 'video', family: 'minimax_h3', status: 'queued',
      step: 0, steps: params.steps ?? 20, created: now, artifacts: [],
      request: { provider: PROVIDER_COMFYUI, via: 'prompt', ...params, _degraded: [...DEGRADED_ITEMS] },
    }
  }

  async poll(id: string): Promise<ProviderKind> {
    const { status, body } = await httpJson(`${this.cfg.comfyuiBaseUrl}/api/history/${encodeURIComponent(id)}`, { timeoutMs: 30_000 })
    if (status !== 200) {
      throw new ProviderError({
        code: 'provider_response_invalid', message: `ComfyUI /api/history HTTP ${status}`,
      }, PROVIDER_COMFYUI)
    }
    const entries = body && typeof body === 'object' && !Array.isArray(body) ? Object.values(body) : []
    const entry = entries[0] as Record<string, unknown> | undefined
    if (entry === undefined) {
      return {
        id, kind: 'video', family: 'minimax_h3', status: 'queued', step: 0, steps: 0, created: 0,
        stage: this.queueRemaining == null ? '' : `实例队列前面 ${this.queueRemaining} 发`,
      }
    }
    const st = (entry.status ?? {}) as Record<string, unknown>
    const completed = st.status_str === 'success'
    const failed = st.status_str === 'error'
    const outputs = (entry.outputs ?? {}) as Record<string, Record<string, unknown>>
    let artifacts: string[] = []
    for (const node of Object.values(outputs)) {
      for (const media of [node.images, node.videos, node.gifs]) {
        if (!Array.isArray(media)) continue
        for (const item of media as Array<Record<string, unknown>>) {
          const sub = String(item?.subfolder ?? '')
          const name = String(item?.filename ?? '')
          if (name) artifacts.push(sub ? `${sub}/${name}` : name)
        }
      }
    }
    // 产物拉回 Studio 输出根：ComfyUI 落盘在它自己的 output 目录，任务卡 / 结果区只认
    // Studio 输出根里的文件 —— 终态那一发经 /api/view 逐枚拉回（只做一发）；
    // 拉不回的显式缺件（行上 missing 说真话），不编一张读不出来的破卡。
    if (completed && !this.fetchedJobs.has(id)) {
      this.fetchedJobs.add(id)
      const request = this.submittedRequests.get(id) ?? {}
      this.submittedRequests.delete(id)
      artifacts = await this.fetchArtifacts(id, artifacts, request)
    }
    if (failed) this.submittedRequests.delete(id)
    this.closeQueueWsIfIdle()
    return {
      id, kind: 'video', family: 'minimax_h3',
      status: completed ? 'completed' : failed ? 'failed' : 'running',
      step: 0, steps: 0, created: 0,
      error: failed ? comfyFailureText(st) : '',
      artifacts,
      finished: completed || failed ? Date.now() / 1000 : null,
    }
  }

  async cancel(id: string): Promise<void> {
    try {
      await httpJson(`${this.cfg.comfyuiBaseUrl}/api/interrupt`, { method: 'POST', body: {}, timeoutMs: 10_000 })
    } catch {
      /* 用户实例自己管队列：interrupt 尽力而为 */
    }
    this.closeQueueWsIfIdle()
  }

  /**
   * 卡上余量读数（`/api/system_stats` 的 `devices[]`，主卡在前 —— 服务端把主卡排在第一个）。
   * 单位换算：`vram_free` / `vram_total` 是**字节**，这里回 MiB。
   * 连不上 / 非 200 / 字段缺 = null —— 读数是让卡判据的输入，缺了不让（不猜），也不阻断调用方。
   */
  async vram(): Promise<{ freeMib: number; totalMib: number } | null> {
    const read = await this.vramRead()
    return read.ok ? read.vram : null
  }

  /**
   * vram() 的读数腿，保留「为什么读不到」：`absent` = 连不上（这家根本不在场 —— 缺省态：
   * 没选 / 没起 ComfyUI）；`unreadable` = 在场但读数缺（非 200 / 字段缺 / 超时）。
   * 两者是两本账：让卡巡检对 absent 静默（没东西可让），对 unreadable 落 warn（在场读不到）。
   * 超时算 `unreadable`（服务器可能活着只是不应答，保守）；连接级失败（ECONNREFUSED 一类）才算 `absent`。
   */
  private async vramRead(): Promise<
    | { ok: true; vram: { freeMib: number; totalMib: number } }
    | { ok: false; reason: 'absent' | 'unreadable' }
  > {
    try {
      const { status, body } = await httpJson(`${this.cfg.comfyuiBaseUrl}/api/system_stats`, { timeoutMs: 5_000 })
      if (status !== 200 || !body) return { ok: false, reason: 'unreadable' }
      const devices = Array.isArray(body.devices) ? body.devices : []
      for (const item of devices) {
        if (!item || typeof item !== 'object') continue
        const rec = item as Record<string, unknown>
        const free = Number(rec.vram_free)
        const total = Number(rec.vram_total)
        if (Number.isFinite(free) && Number.isFinite(total)) {
          return { ok: true, vram: { freeMib: Math.round(free / (1024 * 1024)), totalMib: Math.round(total / (1024 * 1024)) } }
        }
      }
      return { ok: false, reason: 'unreadable' }
    } catch (exc) {
      const timeout = exc instanceof DOMException && (exc.name === 'TimeoutError' || exc.name === 'AbortError')
      return timeout ? { ok: false, reason: 'unreadable' } : { ok: false, reason: 'absent' }
    }
  }

  /**
   * 让卡：`POST /api/free {unload_models, free_memory}`。
   *
   * **不是同步释放** —— `/free` 只往 prompt queue 置标志（`server.py:1294-1302`），
   * 标志由 prompt worker 在下一轮消费（`main.py:416-427`）：跑完一发后约 10 s 内生效
   * （worker 超时被 GC 标志收紧到 ~10 s），空转时最坏要等 worker 的 1000 s 超时。
   * 所以「让完立刻要卡」的场合别指望它；它的用处是**闲置时把卡还出去**。
   * 非 200 = 显式失败（该实例可能没这条路由 / 版本漂移），不静默当成功。
   */
  async free(): Promise<{ freed: boolean }> {
    const { status } = await httpJson(`${this.cfg.comfyuiBaseUrl}/api/free`, {
      method: 'POST', body: { unload_models: true, free_memory: true }, timeoutMs: 10_000,
    })
    if (status !== 200) {
      throw new ProviderError({
        code: 'provider_free_failed',
        message: `ComfyUI /api/free HTTP ${status}`,
        detail: `地址 = ${this.cfg.comfyuiBaseUrl}`,
        remedy: '该实例可能不带 /free 路由（或版本漂移）：让卡不可用，改走全卸载或人工腾卡',
      }, PROVIDER_COMFYUI)
    }
    return { freed: true }
  }

  /**
   * 卡紧就让（巡检用）：读剩余显存 → 低于 LLM 预留底线（`COMFY_YIELD_FREE_MIB`）才让
   * → 让过且卡没更紧就不重复让。读数缺失 = 不动（不猜）。让失败**不吞**：抛出去交调用方落账。
   *
   * `skipped` 是**为什么没让**的明账（跟踪与调门槛用）：
   *   `roomy` 卡够（不低于底线） / `unreadable` 读不到剩余显存（在场读数缺） /
   *   `already_freed` 让过了且卡没更紧 / `absent` 连不上（这家不在场：缺省态没选 / 没起，
   *   调用方据此静默 —— 没东西可让，不该出 comfyui 的日志行）。调用方据此落账，不必猜。
   */
  async freeIfTight(thresholdMib: number = COMFY_YIELD_FREE_MIB): Promise<{
    checked: boolean; freed: boolean; freeMib: number | null; skipped: string
  }> {
    const read = await this.vramRead()
    if (!read.ok) return { checked: true, freed: false, freeMib: null, skipped: read.reason }
    const freeMib = read.vram.freeMib
    if (!comfyYieldNeeded(freeMib, thresholdMib)) {
      return { checked: true, freed: false, freeMib, skipped: 'roomy' }
    }
    if (this.lastFreeMib !== null && freeMib >= this.lastFreeMib) {
      return { checked: true, freed: false, freeMib, skipped: 'already_freed' }
    }
    await this.free()
    this.lastFreeMib = freeMib
    return { checked: true, freed: true, freeMib, skipped: '' }
  }

  /** /api/view 逐枚拉件进输出根：子目录与文件名拆开喂查询参数；落盘用 basename（Studio 产物平面命名）。
   *  落盘后补嵌出处（提交时那份 request）：「查看 request / 复用参数」读得回。 */
  private async fetchArtifacts(
    id: string,
    names: string[],
    request: Record<string, unknown>,
  ): Promise<string[]> {
    const copied: string[] = []
    for (const name of names) {
      const slash = name.lastIndexOf('/')
      const sub = slash >= 0 ? name.slice(0, slash) : ''
      const base = slash >= 0 ? name.slice(slash + 1) : name
      if (!base) continue
      try {
        const res = await fetch(
          `${this.cfg.comfyuiBaseUrl}/api/view?filename=${encodeURIComponent(base)}&subfolder=${encodeURIComponent(sub)}&type=output`,
          { signal: AbortSignal.timeout(120_000) },
        )
        if (!res.ok) continue
        fs.mkdirSync(this.outRoot, { recursive: true })
        const dest = path.join(this.outRoot, base)
        fs.writeFileSync(dest, Buffer.from(await res.arrayBuffer()))
        await embedMp4Provenance(dest, { ...request, job_id: id })
        copied.push(base)
      } catch {
        /* 单枚拉不回：显式缺件，下一发 poll 不再重试（取件只做一发） */
      }
    }
    return copied
  }
}