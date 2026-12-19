/**
 * 引擎口代理：参照实现 service.py 的 `/engine/*` 路由表 —— Python 栈进程内直调 EngineAPI，
 * Node 栈把同一批路由代理到引擎 HTTP 子进程（engine_link），**语义逐条对齐**：
 *
 * - 闸门三态：就绪 = 放行；装配中 = 503 `engine_starting` + 当前段；失败 = 503 + 明细码。
 * - 读侧落库：jobs / jobs/{id} / generate 三处把作业快照落进任务历史（引擎的 JobStore
 *   是进程内存的、不带回调 —— 面板轮询这一发就是历史唯一的写入时机）。
 * - 错误形状透传：引擎的 `{error:{code,message}}` 原样上屏（job_not_found→404 等由引擎定）。
 * - `/engine/jobs/{id}/events` 是 SSE 轮询流（stream.py 同口径）：快照增量推事件、
 *   终态落库 + `final`、超时 `timeout`、收流即停。
 * - `/engine/files/{name}` 吃闸门（产物服务），`/engine/inputs/{name}` 不吃（files 插件）。
 * - LLM 显存窗口（opt-in，设置 `llm_window`，热生效）：生成/提交前开窗口
 *   （core/llm_window.ts 的适配器契约：探测→能力→缩/卸，显式回落落码），作业终态后恢复；
 *   终态观察走 jobs 轮询 / jobs/{id} / SSE final 三路共用的 noteSnapshots，在飞计数归零才恢复。
 *   闸门拦着时不抢窗（开不了也不该开）；显式失败折 409 信封上屏，不静默。
 *
 * 转发与事件环的**本体在 core/engine_forward.ts**（阶段 3.2 抽出：路由与 agent 工具共用一份）；
 * 这一层只做「请求形状 → 转发缝 → 响应形状」的贴皮与落库钩子。
 *
 * 与参照实现的差异（记账）：
 * - 转发是 HTTP：引擎在闸门与转发之间死掉时给 503 `engine_unavailable` + 原因
 *   （进程内直调没有这一层）；
 * - uploads 的 multipart 解析走 @fastify/multipart（aiohttp request.multipart 的对应物）。
 */
import type { Context } from '@deepseek-ai/cordis'
import type { FastifyReply, FastifyRequest } from 'fastify'
import { studioOf, type StudioContext } from '../kernel/seam.ts'
import { rawText, sendErr, sendFile, sendJson } from '../kernel/http.ts'
import * as files from '../core/files.ts'
import * as library from '../core/library.ts'
import { assetRow } from '../core/media.ts'
import { UploadError, saveUpload } from '../core/uploads.ts'
import * as taskCenter from '../core/task_center.ts'
import * as paths from '../core/paths.ts'
import {
  fetchJobSnapshot, forwardEngine, gateBlocked, pollJobEvents,
} from '../core/engine_forward.ts'
import * as llmWindow from '../core/llm_window.ts'
import { logLine } from '../core/diag_log.ts'

function queryPage(req: FastifyRequest): string {
  const url = String(req.url ?? '')
  const query = url.includes('?') ? url.slice(url.indexOf('?') + 1) : ''
  return new URLSearchParams(query).get('page') ?? ''
}

export const engineProxyPlugin = {
  name: 'studio-engine-proxy',
  inject: ['studio'],
  apply(ctx: Context): void {
    const svc = studioOf(ctx)

    // LLM 显存窗口（opt-in：设置 llm_window，热生效）：生成提交前开窗、作业终态后恢复。
    // 终态观察走 jobs 轮询 / jobs/{id} / SSE final 三路共用的 noteSnapshots ——
    // 谁先看到终态谁触发恢复（在飞计数归零才恢复，只触发一次）。
    // 管理器是机器级共享的一枚（providers 三条腿同一本账，见 llm_window.sharedManager）。
    const windows = llmWindow.sharedManager
    const windowMode = (): string => {
      try {
        return String(svc.config.current().llm_window ?? 'auto')
      } catch {
        return 'auto'
      }
    }

    /**
     * 转发一发到引擎子进程：方法 / 查询 / 请求体原样过去，状态与响应体原样回来。
     * `onJson` 在回给调用方之前落库（参照实现是 submit → record → respond 同一序）。
     * 生成路由（image/video generate）且 llm_window 非 off 时先开窗口；显式失败折
     * 409 信封上屏（provider_ambiguous / provider_unavailable / 鉴权 / busy 等），不静默。
     */
    const forward = async (
      req: FastifyRequest, reply: FastifyReply, suffix: string,
      onJson?: (body: unknown, req: FastifyRequest) => void,
    ): Promise<void> => {
      const url = String(req.url ?? '/')
      const query = url.includes('?') ? url.slice(url.indexOf('?')) : ''
      const method = String(req.method ?? 'GET') === 'POST' ? 'POST' : 'GET'
      // 闸门拦着（503 engine_starting / unavailable）时不抢窗：那一发本来就进不了队。
      let opened = false
      if (suffix === 'image/generate' || suffix === 'video/generate') {
        // 家族 id + 请求码制 + 点名 DiT 文件 + 点名 LoRA 进窗口门槛（家族装载体量预估：
        // 用户只选文件、码制由它派生，点名件优先；LoRA 注入 DiT 加驻留）；畸形体给空 = blanket 门槛。
        let family = ''
        let quant = ''
        let ditFile = ''
        let lora: string[] = []
        try {
          const parsed: unknown = JSON.parse(rawText(req))
          if (parsed !== null && typeof parsed === 'object' && !Array.isArray(parsed)) {
            const row = parsed as Record<string, unknown>
            family = String(row.family ?? '')
            quant = String(row.quant ?? '')
            const models = row.models
            if (models !== null && typeof models === 'object' && !Array.isArray(models)) {
              ditFile = String((models as Record<string, unknown>).dit ?? '')
            }
            if (ditFile === '') ditFile = String(row.dit ?? '')
            if (Array.isArray(row.lora)) {
              lora = llmWindow.loraPathsOf(row.lora)
            }
          }
        } catch { /* 畸形体照旧往下走，引擎自己显式拒 */ }
        try {
          opened = await llmWindow.openWindowForSubmit(
            windows, windowMode(), gateBlocked(svc.engineHandle) === null,
            { family, api: svc.engine, quant, ditFile, lora })
        } catch (exc) {
          const err = exc instanceof llmWindow.LlmWindowError ? exc : null
          sendErr(reply, err?.code ?? 'llm_window_failed', err?.message ?? String(exc), 409)
          return
        }
      }
      const outcome = await forwardEngine(svc, method, suffix, {
        query,
        bodyText: rawText(req),
        contentType: String(req.headers['content-type'] ?? 'application/json'),
      })
      // 作业 id 是 submit 之后才有的：有 id 绑窗；没拿到（错误形状）手动收账，不留窗悬空。
      llmWindow.settleSubmitOutcome(windows, opened, outcome.body)
      if (onJson && outcome.body !== null) {
        try {
          onJson(outcome.body, req)
        } catch {
          /* 落库炸了不拦正事 —— 历史是锦上添花 */
        }
      }
      reply.status(outcome.status)
        .header('content-type', outcome.contentType)
        .send(outcome.raw)
    }

    // ---------------- 契约路由（形状与引擎一一对应，透传即可） ----------------

    svc.http.get('/engine/health', (req, reply) => void forward(req, reply, 'health'))
    svc.http.get('/engine/manifest', (req, reply) => void forward(req, reply, 'manifest'))
    svc.http.get('/engine/models', (req, reply) => void forward(req, reply, 'models'))
    svc.http.post('/engine/session/unload', (req, reply) => void forward(req, reply, 'session/unload'))
    // 重启引擎（监控页入口）：杀旧子进程、重挑端口、重拉一程；立刻回 200，
    // 就绪与否走启动面（/studio/startup/status 与状态条），路由不陪跑装配。
    svc.http.post('/studio/engine/restart', (_req, reply) => {
      const link = svc.engineLink
      if (link === null) {
        sendErr(reply, 'engine_unavailable', '引擎链接未建立：重启入口在服务拉起引擎前不可用', 503)
        return
      }
      void link.restart()
      sendJson(reply, { restarted: true })
    })
    svc.http.post('/engine/jobs/:job_id/cancel', (req, reply) => {
      const jobId = encodeURIComponent(String((req.params as Record<string, string>)?.job_id ?? ''))
      return void forward(req, reply, `jobs/${jobId}/cancel`)
    })

    // 生成三发：入队即落一条历史（`?page=` 是前端带的页落点，引擎请求体不吃额外字段）。
    svc.http.post('/engine/image/generate', (req, reply) => void forward(req, reply, 'image/generate', (body, r) => {
      taskCenter.recordSnapshot((body ?? {}) as Parameters<typeof taskCenter.recordSnapshot>[0], queryPage(r))
    }))
    svc.http.post('/engine/video/generate', (req, reply) => void forward(req, reply, 'video/generate', (body, r) => {
      taskCenter.recordSnapshot((body ?? {}) as Parameters<typeof taskCenter.recordSnapshot>[0], queryPage(r))
    }))
    /* 预装载明账（B5 预热）：每发一行进诊断环（监控页日志面板 + studio.log）——
     * family / quant / 点名 DiT + 作业 id 或拒绝码，英文 ASCII（日志代码页纪律）。
     * 频次有界：前端门闸 2s 节流 + 同参数不重发（web lib/preload-gate）；被门闸拦下的
     * 预热（容量 won't_fit / 节流 / 停发）到不了这一层，那边的账在面板 console 的 [preload] 行。 */
    svc.http.post('/engine/session/load', (req, reply) => void forward(req, reply, 'session/load', (body, r) => {
      taskCenter.recordSnapshot((body ?? {}) as Parameters<typeof taskCenter.recordSnapshot>[0], queryPage(r))
      let family = ''
      let quant = ''
      let dit = ''
      try {
        const parsed: unknown = JSON.parse(rawText(r))
        if (parsed !== null && typeof parsed === 'object' && !Array.isArray(parsed)) {
          const row = parsed as Record<string, unknown>
          family = String(row.family ?? '')
          quant = String(row.quant ?? '')
          const models = row.models
          if (models !== null && typeof models === 'object' && !Array.isArray(models)) {
            dit = String((models as Record<string, unknown>).dit ?? '')
          }
        }
      } catch { /* 畸形体引擎显式拒：账落拒绝码那行 */ }
      const snap = (body ?? {}) as Record<string, unknown>
      const err = snap.error as { code?: unknown } | null | undefined
      if (err !== null && typeof err === 'object') {
        logLine('warn', 'preload',
          `preload rejected: family=${family || 'n/a'} quant=${quant || 'n/a'} dit=${dit || 'n/a'} code=${String(err.code ?? 'unknown')}`)
      } else {
        logLine('info', 'preload',
          `preload submitted: family=${family || 'n/a'} quant=${quant || 'n/a'} dit=${dit || 'n/a'} job=${String(snap.id ?? 'n/a')} status=${String(snap.status ?? '')}`)
      }
    }))

    // 读侧落库：面板每 2s 轮 jobs 这一发就是历史唯一的写入时机（签名去重，没动不写库）。
    // 顺路给 LLM 窗口进账：追踪中的作业到终态 → 在飞计数减一，归零恢复（谁先看到谁触发）。
    svc.http.get('/engine/jobs', (req, reply) => void forward(req, reply, 'jobs', (body) => {
      const jobs = (body as { jobs?: unknown[] } | null)?.jobs
      if (Array.isArray(jobs)) {
        for (const snap of jobs) {
          taskCenter.recordSnapshot(snap as Parameters<typeof taskCenter.recordSnapshot>[0])
        }
      }
      void windows.noteSnapshots(body).catch(() => undefined)
    }))
    svc.http.get('/engine/jobs/:job_id', (req, reply) => {
      const jobId = encodeURIComponent(String((req.params as Record<string, string>)?.job_id ?? ''))
      return void forward(req, reply, `jobs/${jobId}`, (body) => {
        taskCenter.recordSnapshot((body ?? {}) as Parameters<typeof taskCenter.recordSnapshot>[0])
        void windows.noteSnapshots(body).catch(() => undefined)
      })
    })
    // 续接记录查询（Web 恢复卡预解析「续接此段」）：成片名原样透传，没记录引擎回 null
    svc.http.get('/engine/continuation/record',
      (req, reply) => void forward(req, reply, 'continuation/record'))

    // ---------------- SSE 作业事件流（stream.py 同口径；环本体在 engine_forward） ----------------

    svc.http.get('/engine/jobs/:job_id/events', async (req, reply) => {
      const jobId = String((req.params as Record<string, string>)?.job_id ?? '')
      const first = await fetchJobSnapshot(svc, jobId)
      if (first.kind === 'http_error') {
        reply.status(first.status).type('application/json')
          .send(first.body ?? { error: { code: 'internal', message: `引擎返回 HTTP ${first.status}` } })
        return
      }
      if (first.kind === 'transport_error') {
        sendErr(reply, 'engine_unavailable', `引擎转发失败：${first.message}`, 503)
        return
      }

      reply.hijack()
      reply.raw.writeHead(200, {
        'Content-Type': 'text/event-stream',
        'Cache-Control': 'no-store',
        'X-Accel-Buffering': 'no',
      })
      reply.raw.flushHeaders()
      reply.raw.on('error', () => { /* 客户端先断：收流即停 */ })
      const alive = (): boolean => !reply.raw.destroyed && !reply.raw.writableEnded
      await pollJobEvents(svc, jobId, first.snap, (event, payload) => {
        // SSE final 也进 LLM 窗口的账（与 jobs 轮询同一条 noteSnapshots，先到先触发）。
        if (event === 'final') void windows.noteSnapshots(payload).catch(() => undefined)
        if (!alive()) return false
        return reply.raw.write(`event: ${event}\ndata: ${JSON.stringify(payload)}\n\n`) !== false
      }, alive)
      if (alive()) reply.raw.end()
    })

    // ---------------- 产物直链（吃闸门；输入直链在 files 插件、不吃） ----------------

    svc.http.get('/engine/files/:name', (req, reply) => {
      const blocked = gateBlocked(svc.engineHandle)
      if (blocked) {
        sendErr(reply, blocked.code, blocked.message, 503)
        return
      }
      const name = String((req.params as Record<string, string>)?.name ?? '')
      try {
        const target = files.resolveIn(paths.outRoot(), name, '产物')
        sendFile(reply, target, files.mediaType(target))
      } catch (exc) {
        if (exc instanceof files.FileError) {
          sendErr(reply, exc.code, exc.message, files.fileErrorStatus(exc.code))
          return
        }
        throw exc
      }
    })

    // ---------------- 上传素材（multipart → 输入目录 → asset_row 201） ----------------

    svc.http.post('/engine/uploads', async (req, reply) => {
      // 纯文件操作（落输入目录）：参照实现这条路由**不吃引擎闸门**（service.py 直接进
      // multipart 解析）—— 上传不能被引擎状态劫持（装配中 503 / 失败后永久 503）。
      // 与 /engine/inputs 直链（在 files 插件、同样不吃闸门）同一类。
      const ctype = String(req.headers['content-type'] ?? '').toLowerCase()
      if (!ctype.startsWith('multipart/')) {
        sendErr(reply, 'upload_body_invalid', '需要 multipart 请求体', 400)
        return
      }
      let filename = ''
      let data: Buffer | null = null
      try {
        for await (const part of (req as unknown as { parts(): AsyncIterable<Record<string, unknown>> }).parts()) {
          if (part.type === 'file' && String(part.fieldname ?? '') === 'file') {
            filename = String(part.filename ?? '')
            // toBuffer 内部读 `this._buf` —— 必须挂在 part 对象上调用，拆下来 this 就丢了
            const toBuffer = part.toBuffer as (() => Promise<Buffer>) | undefined
            data = toBuffer ? await toBuffer.call(part) : null
            break
          }
        }
      } catch (exc) {
        sendErr(reply, 'upload_body_invalid', `需要 multipart 请求体：${String(exc)}`, 400)
        return
      }
      if (!filename) {
        sendErr(reply, 'upload_file_missing', 'multipart 里没有 file 字段', 400)
        return
      }
      try {
        const saved = saveUpload(paths.inputRoot(), filename, data ?? Buffer.alloc(0), library.nextUploadSeq())
        sendJson(reply, await assetRow('input', saved.path as string, svc.token), 201)
      } catch (exc) {
        if (exc instanceof UploadError) {
          sendErr(reply, exc.code, exc.message, 400)
          return
        }
        throw exc
      }
    })
  },
}