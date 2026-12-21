/**
 * 外部 provider 路由（P2 双家：tela + ComfyUI）：
 *
 * - GET  /studio/providers            注册表状态面（各家可用性与降级明账；探测失败不炸这一发）
 * - POST /studio/providers/video/generate  显式选家的视频生成（neolab 缺省，走现成引擎代理语义）
 * - GET  /studio/providers/jobs/:job_id   外部作业轮询（neolab 作业不在这条 —— 走 /engine/jobs）
 * - POST /studio/providers/jobs/:job_id/cancel 外部作业取消
 *
 * 语义（计划 §3 + P2 决策）：
 * - 作业**显式选** provider，永不自动路由；provider 不可用 = 显式失败码（503）；
 * - 同卡不并发两 provider 重作业：外部作业在途时新外部提交显式拒（409 provider_busy）；
 * - 产物落 <数据根>/output（neolab 同款产物根，删除/打开目录沿用现成产物文件服务）；
 * - 任务卡 `provider` 列显式标注；无 metrics/出处 = 降级明账（request._degraded），不假数；
 * - neolab 分支不新开进程：转发现有 /engine/* 代理（engine_proxy 同一份 forwardEngine）。
 * - LLM 显存窗口（opt-in：设置 `llm_window`，热生效）：三条腿（neolab / tela / comfyui）
 *   都是同机同卡重作业（与同卡闸同一假设）—— 提交前开窗口、终态收账；管理器与
 *   engine_proxy 共用机器级一枚（llm_window.sharedManager），在飞计数全局一本账。
 *   外部作业的终态词表在进账处映射（completed → succeeded）—— 管理器只认引擎词表。
 */
import fs from 'node:fs'
import path from 'node:path'
import type { Context } from '@deepseek-ai/cordis'
import type { FastifyReply, FastifyRequest } from 'fastify'
import { studioOf } from '../kernel/seam.ts'
import { rawText, sendErr, sendJson } from '../kernel/http.ts'
import * as taskCenter from '../core/task_center.ts'
import * as paths from '../core/paths.ts'
import { logLine } from '../core/diag_log.ts'
import * as llmWindow from '../core/llm_window.ts'
import { forwardEngine, gateBlocked } from '../core/engine_forward.ts'
import {
  PROVIDERS, PROVIDER_NEOLAB, PROVIDER_TELA, PROVIDER_COMFYUI,
  ProviderError, ProviderBusy, ProviderGate, makeAdapter, providerConfig, providerOf, normalizeProviderId,
  providerTaggedText, forwardNeolabVideo, ComfyUiAdapter, COMFY_YIELD_FREE_MIB,
  resolveComfyNames, telaRolePaths, telaOverrides,
  type ProviderAdapter, type SubmitParams,
} from '../core/providers/index.ts'
import { comfyuiProcStatus, startComfyuiProc, stopComfyuiProc } from '../core/providers/comfyui_serve.ts'
import { startTelaServe, stopTelaServe, telaServeStatus } from '../core/providers/tela_serve.ts'

const gate = new ProviderGate()
/** 外部作业登记：job id → provider 与提交时刻（闸的 in-flight 判据与取消口共用）。 */
const externalJobs = new Map<string, { provider: string; created: number; prompt: string }>()
/** 闲置让卡的上一态（诊断日志按状态变化记，不每 5 s 刷一条）。 */
let yieldState = ''
/**
 * 适配器按 provider 共享一份（2026-12-14 实机事故）：tela CLI 的进程跟踪表是**实例字段**，
 * 每请求新建适配器 = submit 与 poll 落在两个实例上，poll 必报 provider_job_not_found。
 * 配置（comfyui 地址 / tela 形态与路径 / serve 端口）变了才重建 —— 设置热生效口径不变。
 */
const adapterCache = new Map<string, { cfgKey: string; adapter: ProviderAdapter }>()

/** 导出给判据直打：适配器共享是纯映射（同配置同实例、配置变才重建），不该等真子进程来验。 */
export function adapterFor(svc: ReturnType<typeof studioOf>, id: string): ProviderAdapter | null {
  if (id === PROVIDER_NEOLAB) return null
  const cfg = providerConfig((svc.config.current() ?? {}) as Record<string, unknown>)
  const cfgKey = JSON.stringify(cfg)
  const hit = adapterCache.get(id)
  if (hit && hit.cfgKey === cfgKey) return hit.adapter
  const adapter = makeAdapter(id as 'tela' | 'comfyui', cfg, paths.modelRoot(), paths.outRoot())
  adapterCache.set(id, { cfgKey, adapter })
  return adapter
}

/** 测试钩子：清适配器缓存（换数据根 / 换配置后不留旧实例）。 */
export function resetProviderAdapters(): void {
  adapterCache.clear()
  externalJobs.clear()
}

/**
 * 终态对账收口（轮询口、宿主巡检与判据直打共用）：落库（失败带错误码 + 引擎标识文案）
 * + 放闸 + 摘登记 + LLM 窗口进账。返回上屏文案；非终态只落库不收口（闸还占着）。
 */
export function settleExternal(
  jobId: string,
  provider: string,
  snap: Awaited<ReturnType<ProviderAdapter['poll']>>,
  prompt = '',
): string {
  const failed = snap.status === 'failed'
  // 任务行的状态说页面口径（succeeded / failed）：completed 是适配器的引擎侧词，
  // 这里不翻译，结果区恢复（只认 succeeded）与成功 / 失败 chip 就全漏它（2026-12-14 实测）。
  const status = snap.status === 'completed' ? 'succeeded' : snap.status
  const errorText = failed
    ? providerTaggedText(provider, snap.error ? String(snap.error) : '外部作业失败')
    : ''
  if (failed) logLine('error', provider, `作业 ${jobId} 失败：${errorText}`)
  taskCenter.recordSnapshot({
    id: jobId, kind: 'video', family: 'minimax_h3', provider,
    status, stage: snap.stage, step: snap.step, steps: snap.steps,
    artifacts: snap.artifacts, error: errorText,
    code: failed ? 'provider_job_failed' : '', finished: snap.finished,
    started: snap.started,
    // prompt 回进 request：任务行 label 从 request.prompt 派生（taskLabel），
    // 收口把它丢了 label 就被覆盖成空（面板上那枚「无」就是它）。
    request: { provider, job_id: jobId, prompt },
  })
  if (snap.status === 'completed' || snap.status === 'failed') {
    gate.release(provider as 'tela' | 'comfyui')
    externalJobs.delete(jobId)
    // LLM 窗口进账：completed 是适配器的引擎侧词，映到 succeeded 再进账
    // （管理器只认引擎词表 succeeded / failed / cancelled；谁先看到终态谁触发恢复）。
    void llmWindow.sharedManager.noteSnapshots({ id: jobId, status }).catch(() => undefined)
  }
  return errorText
}

export const providersPlugin = {
  name: 'studio-providers',
  inject: ['studio'],
  apply(ctx: Context): void {
    const svc = studioOf(ctx)

    // LLM 显存窗口档位（设置 llm_window，热生效）：每请求读设置；off = 不协调。
    const windowMode = (): string => {
      try {
        return String(svc.config.current().llm_window ?? 'auto')
      } catch {
        return 'auto'
      }
    }

    // ---------------- 注册表状态面 ----------------

    svc.http.get('/studio/providers', async (_req, reply) => {
      const cfg = providerConfig((svc.config.current() ?? {}) as Record<string, unknown>)
      const rows: Array<Record<string, unknown>> = []
      for (const id of PROVIDERS) {
        if (id === PROVIDER_NEOLAB) {
          rows.push({
            id, available: svc.engineHandle?.ready === true,
            detail: svc.engineHandle?.unavailable ?? null,
            degraded: [], mode: 'neolab',
          })
          continue
        }
        const adapter = adapterFor(svc, id)
        try {
          const unavail = await adapter?.probe() ?? null
          const row: Record<string, unknown> = {
            id, available: unavail === null, detail: unavail,
            degraded: ['metrics', 'provenance', 'determinism', 'session_ledger'],
            mode: id === PROVIDER_TELA ? cfg.telaMode : 'client',
          }
          // ComfyUI 行带常驻管理腿的状态：界面要把「未启动」（连不上 = 只是没起，可主动起）
          // 与「不可用」（应答了但报错 / 起不来）分开说 —— 探测码本身分不出这两态。
          if (id === PROVIDER_COMFYUI) {
            const proc = await comfyuiProcStatus(cfg)
            if (proc.ok) {
              row.proc = {
                running: proc.running, ready: proc.ready, port: proc.port,
                started_at: proc.started_at, exe_set: Boolean(cfg.comfyuiExe),
              }
            }
          }
          // tela 只有 serve 形态有常驻进程：未启动可以主动起（与 comfyui 同一管理腿口径）；
          // cli 形态一发一个进程、没有常驻可起，不占这一格（exe 缺 = 显式不可用，cli 照拒）。
          if (id === PROVIDER_TELA && cfg.telaMode === 'serve') {
            const st = await telaServeStatus(cfg)
            if (st.ok) {
              row.proc = {
                running: st.running, ready: st.ready, port: st.port,
                started_at: st.started_at, exe_set: fs.existsSync(cfg.telaExe),
              }
            }
          }
          rows.push(row)
        } catch (exc) {
          const text = providerTaggedText(id, String(exc))
          logLine('error', id, `探测失败：${text}`)
          rows.push({ id, available: false, detail: { code: 'provider_unavailable', message: text }, degraded: [], mode: '' })
        }
      }
      sendJson(reply, { providers: rows, external_in_flight: gate.inFlight })
    })

    // ---------------- 模型路径解析面（预设引导的提供方步要摆「外部引擎实际吃哪几枚件」） ----------------
    // 模型根唯一真源（R6）：tela / ComfyUI 都从模型根解析 —— tela 解析成绝对路径喂子进程，
    // ComfyUI 解析成共用库相对件名。缺的显式列出（与提交侧同一判据），不静默挑别的件。
    svc.http.get('/studio/providers/models', async (_req, reply) => {
      const cfg = providerConfig((svc.config.current() ?? {}) as Record<string, unknown>)
      const modelRoot = paths.modelRoot()
      const telaRoles: Record<string, string> = {}
      const telaMissing: string[] = []
      try {
        // 缺省 t2va 变体（fl2va / ref2va 在提交时按模式档换 DiT 件，件名口径见 telaRolePaths）；
        // 设置里的逐角色覆盖照吃（显示与提交同一判据）
        Object.assign(telaRoles, telaRolePaths(modelRoot, 't2va', telaOverrides(cfg)))
      } catch (exc) {
        telaMissing.push(exc instanceof ProviderError ? exc.message : String(exc))
      }
      const comfy = resolveComfyNames(modelRoot, cfg)
      sendJson(reply, {
        model_root: modelRoot,
        tela: { roles: telaRoles, missing: telaMissing },
        comfyui: {
          names: { unet: comfy.unet, clip: comfy.clip, vae: comfy.vae, audio_vae: comfy.audioVae },
          missing: comfy.missing,
        },
      })
    })

    // ---------------- ComfyUI 常驻管理腿（start / stop）：未启动可以主动起 ----------------
    // 红线不变：只拉用户点名的启动入口（设置 comfyui_exe），Studio 零 vendor、永不替用户 bind；
    // stop 杀的是我们拉起来的这棵进程树。start 就绪等待有界（缺省 30s、上限 300s）：
    // 没就绪回 ready=false，界面接着轮询注册表看进程态，不把 HTTP 挂成无限。
    svc.http.post('/studio/providers/comfyui/start', async (req, reply) => {
      const cfg = providerConfig((svc.config.current() ?? {}) as Record<string, unknown>)
      let readyTimeoutMs = 30_000
      try {
        const body = JSON.parse(String(req.body ?? '')) as Record<string, unknown>
        if (body.ready_timeout_ms !== undefined && body.ready_timeout_ms !== null) {
          const n = Number(body.ready_timeout_ms)
          if (!Number.isFinite(n) || n < 1 || n > 300_000) {
            sendErr(reply, 'shell_timeout_invalid', `ready_timeout_ms 须为 1..300000 的数：${String(body.ready_timeout_ms)}`, 400)
            return
          }
          readyTimeoutMs = Math.trunc(n)
        }
      } catch {
        // 空体 / 坏体 = 缺省超时：按钮照发，不逼调用方凑 JSON
      }
      const result = await startComfyuiProc(cfg, readyTimeoutMs)
      if (!result.ok) {
        const status = result.code === 'comfyui_exe_missing' ? 400
          : result.code === 'comfyui_already_running' ? 409 : 502
        sendErr(reply, result.code, result.message, status, { provider: PROVIDER_COMFYUI })
        return
      }
      sendJson(reply, result)
    })

    svc.http.post('/studio/providers/comfyui/stop', async (_req, reply) => {
      const result = stopComfyuiProc()
      if (!result.ok) {
        sendErr(reply, result.code, result.message, 502, { provider: PROVIDER_COMFYUI })
        return
      }
      sendJson(reply, result)
    })

    // ---------------- tela serve 常驻管理腿（start / stop）：serve 形态未启动可以主动起 ----------------
    // 起进程参数与台架腿同口径（tela_serve.ts）；启动时点名模型件 —— 缺件显式拒（与提交侧同一 503 纪律）。
    svc.http.post('/studio/providers/tela/start', async (req, reply) => {
      const cfg = providerConfig((svc.config.current() ?? {}) as Record<string, unknown>)
      let readyTimeoutMs = 30_000
      try {
        const body = JSON.parse(String(req.body ?? '')) as Record<string, unknown>
        if (body.ready_timeout_ms !== undefined && body.ready_timeout_ms !== null) {
          const n = Number(body.ready_timeout_ms)
          if (!Number.isFinite(n) || n < 1 || n > 300_000) {
            sendErr(reply, 'shell_timeout_invalid', `ready_timeout_ms 须为 1..300000 的数：${String(body.ready_timeout_ms)}`, 400)
            return
          }
          readyTimeoutMs = Math.trunc(n)
        }
      } catch {
        // 空体 / 坏体 = 缺省超时：按钮照发，不逼调用方凑 JSON
      }
      try {
        const result = await startTelaServe(cfg, paths.modelRoot(), paths.outRoot(), readyTimeoutMs)
        if (!result.ok) {
          const status = result.code === 'tela_serve_already_running' ? 409 : 502
          sendErr(reply, result.code, result.message, status, { provider: PROVIDER_TELA })
          return
        }
        sendJson(reply, result)
      } catch (exc) {
        // serve 启动要点名模型件：缺件 = provider_asset_missing（与提交侧同一显式拒）
        const err = exc instanceof ProviderError ? exc : null
        sendErr(reply, err?.code ?? 'tela_serve_start_failed', err?.message ?? String(exc), 503, { provider: PROVIDER_TELA })
      }
    })

    svc.http.post('/studio/providers/tela/stop', async (_req, reply) => {
      const result = stopTelaServe()
      if (!result.ok) {
        sendErr(reply, result.code, result.message, 502, { provider: PROVIDER_TELA })
        return
      }
      sendJson(reply, result)
    })

    // ---------------- 视频生成（显式选家） ----------------

    svc.http.post('/studio/providers/video/generate', async (req, reply) => {
      let body: Record<string, unknown>
      try {
        body = JSON.parse(String(req.body ?? '')) as Record<string, unknown>
      } catch {
        sendErr(reply, 'provider_body_invalid', '生成请求体不是合法 JSON', 400)
        return
      }
      // 旧名 inhouse 显式认回 neolab（2026-12-16 改名）；空 = 缺省；认不出的照旧显式拒。
      const given = String(body.provider ?? '').trim()
      const recognized = normalizeProviderId(given)
      const id: string = recognized ?? (given ? given : PROVIDER_NEOLAB)
      if (!(PROVIDERS as readonly string[]).includes(id)) {
        sendErr(reply, 'provider_unknown', `不认识 provider：${given || '(空)'}（认 neolab / tela / comfyui）`, 400)
        return
      }
      const prompt = String(body.prompt ?? '').trim()
      if (!prompt) {
        sendErr(reply, 'provider_prompt_missing', '生成请求缺 prompt', 400)
        return
      }
      const params: SubmitParams = {
        kind: 'video',
        prompt,
        width: Number(body.width) || 864,
        height: Number(body.height) || 480,
        frames: Number(body.frames) || 73,
        steps: Number(body.steps) || 20,
        seed: Number.isFinite(Number(body.seed)) ? Number(body.seed) : 0,
        cfg: Number(body.cfg) || 1.0,
      }

      if (id === PROVIDER_NEOLAB) {
        // LLM 窗口：neolab 腿同机同卡 —— 提交前开窗口（闸门拦着不抢窗）；显式失败折
        // 409 信封上屏；回执收账：有作业 id 绑窗，没有（错误形状）手动 release 不悬空。
        let opened = false
        try {
          const models = body.models
          const ditFile = models !== null && typeof models === 'object' && !Array.isArray(models)
            ? String((models as Record<string, unknown>).dit ?? '')
            : String(body.dit ?? '')
          const lora = Array.isArray(body.lora) ? llmWindow.loraPathsOf(body.lora) : []
          opened = await llmWindow.openWindowForSubmit(llmWindow.sharedManager, windowMode(),
            gateBlocked(svc.engineHandle) === null,
            { family: String(body.family ?? ''), api: svc.engine, quant: String(body.quant ?? ''), ditFile, lora })
        } catch (exc) {
          const err = exc instanceof llmWindow.LlmWindowError ? exc : null
          sendErr(reply, err?.code ?? 'llm_window_failed', err?.message ?? String(exc), 409)
          return
        }
        // 转发现有引擎代理（语义逐条对齐：闸门三态、落库、错误形状透传都在 neolab 腿）。
        const out = await forwardNeolabVideo(svc, rawText(req), 'application/json')
        llmWindow.settleSubmitOutcome(llmWindow.sharedManager, opened, out.body)
        reply.status(out.status).header('content-type', out.contentType).send(out.raw)
        return
      }

      // 模式档与素材位：按家给口径 ——
      //   comfyui 首版只有 t2v 那幅图：非 t2va 或带素材 = 显式拒（素材图没搬，不拿 t2v 图替模式）；
      //   tela 认 t2va / fl2va / ref2va（首尾帧 / 全参考走 CLI 素材位），素材缺不缺适配器点名拒；
      //   neolab 不吃这一闸（引擎原生认模式档，缺素材引擎自己显式拒）。
      const mode = String(body.mode ?? '').trim() || 't2va'
      const mats = [
        body.first_frame, body.last_frame,
        ...(Array.isArray(body.ref_images) ? body.ref_images : []),
        ...(Array.isArray(body.ref_videos) ? body.ref_videos : []),
        ...(Array.isArray(body.ref_audios) ? body.ref_audios : []),
      ].map((v) => String(v ?? '').trim()).filter(Boolean)
      if (id === PROVIDER_COMFYUI && (mode !== 't2va' || mats.length)) {
        const text = providerTaggedText(id,
          `ComfyUI 腿首版只吃文生视频（t2va）：${mode !== 't2va' ? `${mode} 的素材图` : '素材图'}没搬`)
        sendErr(reply, 'provider_mode_unsupported', text, 400, { provider: id })
        return
      }
      if (id === PROVIDER_TELA && !['t2va', 'fl2va', 'ref2va'].includes(mode)) {
        sendErr(reply, 'provider_mode_unsupported',
          providerTaggedText(id, `tela 腿不认模式档 ${mode}`), 400, { provider: id })
        return
      }
      params.mode = mode
      params.firstFrame = String(body.first_frame ?? '').trim()
      params.lastFrame = String(body.last_frame ?? '').trim()
      params.refImages = (Array.isArray(body.ref_images) ? body.ref_images : []).map((v) => String(v ?? ''))
      params.refVideos = (Array.isArray(body.ref_videos) ? body.ref_videos : []).map((v) => String(v ?? ''))
      params.refAudios = (Array.isArray(body.ref_audios) ? body.ref_audios : []).map((v) => String(v ?? ''))

      // 外部家：闸 + LLM 窗口 + 适配器。外部重作业同机同卡（与同卡闸同一假设）——
      // 闸拿到手之后、提交之前开窗口；开窗显式失败：闸放回去，409 信封上屏（不静默跳过协调）。
      try {
        gate.acquire(id as 'tela' | 'comfyui')
      } catch (exc) {
        if (exc instanceof ProviderBusy) {
          logLine('warn', id, exc.message)
          sendErr(reply, exc.code, exc.message, 409, { provider: id })
          return
        }
        throw exc
      }
      let opened = false
      if (windowMode() !== 'off') {
        try {
          await llmWindow.sharedManager.open({ mode: windowMode() })
          opened = true
        } catch (exc) {
          gate.release(id as 'tela' | 'comfyui')
          const err = exc instanceof llmWindow.LlmWindowError ? exc : null
          sendErr(reply, err?.code ?? 'llm_window_failed', err?.message ?? String(exc), 409, { provider: id })
          return
        }
      }
      // 同卡交接：外部重作业提交前先卸引擎常驻会话 —— 权重占着显存与宿主内存，
      // 不让位外部作业就同卡争用 OOM（显式落账；卸失败不拦提交）。
      if (svc.engineHandle?.ready === true) {
        try {
          await forwardEngine(svc, 'POST', 'session/unload')
          logLine('info', id, '外部提交前卸引擎会话（腾显存 / 内存）')
        } catch (exc) {
          logLine('warn', id, `外部提交前卸引擎会话失败：${String(exc)}（提交照常）`)
        }
      }
      const adapter = adapterFor(svc, id)
      let snap: Awaited<ReturnType<ProviderAdapter['submit']>> | null = null
      try {
        snap = await adapter!.submit(params)
      } catch (exc) {
        gate.release(id as 'tela' | 'comfyui')
        if (opened) void llmWindow.sharedManager.release().catch(() => undefined)
        if (exc instanceof ProviderError) {
          // 引擎标识跟着错误走：信封带 provider 字段，文案缺家名就补 `[provider]` 前缀。
          const text = providerTaggedText(exc.provider, exc.detail?.message ?? exc.message)
          logLine('error', exc.provider, `提交被拒：${text}`)
          sendErr(reply, exc.code, text, 503, { provider: exc.provider })
          return
        }
        const text = providerTaggedText(id, `提交失败：${String(exc)}`)
        logLine('error', id, text)
        sendErr(reply, 'provider_job_failed', text, 503, { provider: id })
        return
      }
      // 窗口绑到作业（id 是 submit 之后才有的）；终态由 settleExternal / 取消口收账。
      llmWindow.settleSubmitOutcome(llmWindow.sharedManager, opened, snap)
      externalJobs.set(String(snap.id), { provider: id, created: Date.now(), prompt: params.prompt })
      taskCenter.recordSnapshot({
        id: snap.id, kind: 'video', family: 'minimax_h3', provider: id,
        status: 'queued', step: 0, steps: params.steps, artifacts: [],
        created: snap.created, started: snap.started, request: { ...params, provider: id },
      })
      sendJson(reply, {
        id: snap.id, provider: id, status: 'queued', family: 'minimax_h3',
        degraded: ['metrics', 'provenance', 'determinism', 'session_ledger'],
      }, 201)
    })

    // ---------------- 外部作业读侧 ----------------

    svc.http.get('/studio/providers/jobs/:job_id', async (req, reply) => {
      const jobId = String((req.params as Record<string, string>)?.job_id ?? '')
      const reg = externalJobs.get(jobId)
      if (!reg) {
        sendErr(reply, 'provider_job_not_found', `外部 provider 无此作业：${jobId}`, 404)
        return
      }
      const adapter = adapterFor(svc, reg.provider as 'tela' | 'comfyui')
      if (!adapter) {
        const text = providerTaggedText(reg.provider, `适配器不可用：${reg.provider}`)
        logLine('error', reg.provider, text)
        sendErr(reply, 'provider_unavailable', text, 503, { provider: reg.provider })
        return
      }
      try {
        const snap = await adapter.poll(jobId)
        // 失败作业：错误码 + 带引擎标识的文案一起落库（监控页「错误码」列与提示都有出处）。
        const errorText = settleExternal(jobId, reg.provider, snap, reg.prompt)
        sendJson(reply, {
          id: jobId, provider: reg.provider, status: snap.status, stage: snap.stage ?? '',
          step: snap.step ?? 0, steps: snap.steps ?? 0,
          artifacts: snap.artifacts ?? [], error: errorText,
          started: snap.started ?? null, finished: snap.finished ?? null,
        })
      } catch (exc) {
        if (exc instanceof ProviderError) {
          if (exc.code === 'provider_job_not_found') {
            gate.release(reg.provider as 'tela' | 'comfyui')
            externalJobs.delete(jobId)
            // 作业没了 = 收口：窗口同步进账（按失败收，卡上不会再有它）。
            void llmWindow.sharedManager.noteSnapshots({ id: jobId, status: 'failed' }).catch(() => undefined)
          }
          const text = providerTaggedText(exc.provider, exc.detail?.message ?? exc.message)
          logLine('error', exc.provider, `轮询 ${jobId} 失败：${text}`)
          sendErr(reply, exc.code, text, 503, { provider: exc.provider })
          return
        }
        const text = providerTaggedText(reg.provider, `轮询失败：${String(exc)}`)
        logLine('error', reg.provider, `轮询 ${jobId} 失败：${text}`)
        sendErr(reply, 'provider_response_invalid', text, 503, { provider: reg.provider })
      }
    })

    svc.http.post('/studio/providers/jobs/:job_id/cancel', async (req, reply) => {
      const jobId = String((req.params as Record<string, string>)?.job_id ?? '')
      const reg = externalJobs.get(jobId)
      if (!reg) {
        sendErr(reply, 'provider_job_not_found', `外部 provider 无此作业：${jobId}`, 404)
        return
      }
      const adapter = adapterFor(svc, reg.provider as 'tela' | 'comfyui')
      if (adapter) {
        try {
          await adapter.cancel(jobId)
        } catch {
          /* cancel 尽力而为：状态由轮询口对账，不装成功 */
        }
      }
      logLine('info', reg.provider, `作业已取消：${jobId}`)
      gate.release(reg.provider as 'tela' | 'comfyui')
      externalJobs.delete(jobId)
      // LLM 窗口进账：取消即终态（闸同步放掉，窗口与闸同进退）。
      void llmWindow.sharedManager.noteSnapshots({ id: jobId, status: 'cancelled' }).catch(() => undefined)
      sendJson(reply, { id: jobId, provider: reg.provider, status: 'cancelled' })
    })

    // ---------------- 宿主巡检对账 ----------------

    /**
     * 外部作业的生命周期原来只靠客户端轮询推：没人轮（生成页关掉 / 队列面板轮询只吃引擎实时腿）
     * 任务卡就永远停在 queued/running（2026-12-14 实测：成片已落盘面板仍报排队中）。
     * 这一发 5s 巡检主动 poll 在途作业，终态交 settleExternal 收口（放闸 + 摘登记 + 落库）；
     * 与客户端轮询撞同一条作业是安全的：放闸与摘登记都幂等。
     */
    /** 每作业连败计数：瞬态错（网络抖）等下一发巡检；持久失败（路由缺 / 实例漂移）连败 6 发
     *  （30s）就按失败收口 —— 不让闸被僵尸作业一直占着（2026-12-14 实测：history 路由 404，
     *  巡检每 5s 空转，后续外部提交全 provider_busy，只有重启才解）。成功一发清零。 */
    const pollFails = new Map<string, { fails: number; last: string }>()
    const sweep = setInterval(() => {
      for (const [jobId, reg] of [...externalJobs]) {
        const adapter = adapterFor(svc, reg.provider as 'tela' | 'comfyui')
        if (!adapter) continue
        void adapter.poll(jobId)
          .then((snap) => {
            pollFails.delete(jobId)
            settleExternal(jobId, reg.provider, snap, reg.prompt)
          })
          .catch((exc) => {
            // 摘了登记（宿主重启过 / 从没提交过）：收口放闸；其余瞬态错留给下一发巡检。
            if (exc instanceof ProviderError && exc.code === 'provider_job_not_found') {
              pollFails.delete(jobId)
              gate.release(reg.provider as 'tela' | 'comfyui')
              externalJobs.delete(jobId)
              void llmWindow.sharedManager.noteSnapshots({ id: jobId, status: 'failed' }).catch(() => undefined)
              return
            }
            const hit = pollFails.get(jobId) ?? { fails: 0, last: '' }
            hit.fails += 1
            hit.last = exc instanceof ProviderError
              ? providerTaggedText(reg.provider, exc.detail?.message ?? exc.message)
              : providerTaggedText(reg.provider, `轮询失败：${String(exc)}`)
            pollFails.set(jobId, hit)
            if (hit.fails >= 6) {
              pollFails.delete(jobId)
              const text = `${hit.last} · 连败 30s 先按失败收口`
              logLine('error', reg.provider, `作业 ${jobId} ${text}`)
              taskCenter.recordSnapshot({
                id: jobId, kind: 'video', family: 'minimax_h3', provider: reg.provider,
                status: 'failed', stage: '', step: 0, steps: 0,
                artifacts: [], error: text, code: 'provider_job_failed',
                finished: Date.now() / 1000,
                request: { provider: reg.provider, job_id: jobId, prompt: reg.prompt },
              })
              gate.release(reg.provider as 'tela' | 'comfyui')
              externalJobs.delete(jobId)
              void llmWindow.sharedManager.noteSnapshots({ id: jobId, status: 'failed' }).catch(() => undefined)
            }
          })
      }
      // 闲置让卡（comfyui 腿）：外部作业空了 = 这一家闲置；剩余显存跌破 LLM 预留底线
      // （COMFY_YIELD_FREE_MIB）就把它的驻留让出去 —— 不让 LLM 因为卡被占满而不可用。
      // 只在空转时查（在飞作业正用着卡，不让）；判据与门槛住适配器，这里只触发与落账。
      //
      // 日志按**状态变化**记（5 s 一轮，每轮都记会刷爆环）：让了 / 没让成（带原因）/
      // 从「该让」回到「够」都各记一条 —— 跟踪与调门槛要的是「为什么没让」与「什么时候好了」，
      // 不是每 5 s 一条「够」。`absent`（连不上 = 这家不在场）静默：没东西可让，
      // 缺省态正是没选 / 没起 ComfyUI，不该出它的日志行；yieldState 照记，后续过渡带对上一态。
      if (externalJobs.size === 0) {
        const idle = adapterFor(svc, PROVIDER_COMFYUI)
        if (idle instanceof ComfyUiAdapter) {
          void idle.freeIfTight().then((out) => {
            const state = out.freed ? 'freed' : out.skipped
            if (state === yieldState) return
            const prev = yieldState
            yieldState = state
            if (out.freed) {
              logLine('info', PROVIDER_COMFYUI,
                `闲置让卡：剩余 ${out.freeMib} MiB 低于底线，已发 /api/free（上一态 ${prev}）`)
            } else if (out.skipped === 'absent') {
              // 不在场：静默不落账（见上）
            } else if (out.skipped === 'unreadable') {
              logLine('warn', PROVIDER_COMFYUI, `闲置让卡：读不到剩余显存，本轮不动（不猜）`)
            } else if (prev === 'freed' || prev === 'unreadable') {
              logLine('info', PROVIDER_COMFYUI,
                `闲置让卡：剩余 ${out.freeMib} MiB 已够（底线 ${COMFY_YIELD_FREE_MIB} MiB），停手`)
            }
          }).catch((exc) => {
            yieldState = 'error'
            logLine('warn', PROVIDER_COMFYUI, `闲置让卡失败：${String(exc)}`)
          })
        }
      }
    }, 5000)
    sweep.unref()
  },
}
