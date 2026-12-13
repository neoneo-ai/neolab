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
import type { EngineHandle } from '../core/engine_link.ts'

/** SSE 作业事件流：轮询间隔与上限（stream.py 同值）。 */
const EVENT_POLL_MS = 250
const EVENT_MAX_MS = 1800_000
const TERMINAL = new Set(['succeeded', 'failed', 'cancelled'])
/** 转发超时：submit/查询都是快调用，60s 是给「引擎卡死」兜底的。 */
const FORWARD_TIMEOUT_MS = 60_000

export interface GateBlock {
  code: string
  message: string
}

/** 闸门三态（_engine_gate 同口径）：null = 放行。 */
export function gateBlocked(handle: EngineHandle | null): GateBlock | null {
  if (handle !== null && handle.ready) return null
  if (handle !== null && handle.starting) {
    return { code: 'engine_starting', message: `引擎启动中 · ${String(handle.progress().stage)}` }
  }
  const info = handle?.unavailable ?? { code: 'engine_unavailable', message: '引擎未初始化' }
  return { code: info.code, message: info.message }
}

function blockIfNeeded(svc: StudioContext['studio'], reply: FastifyReply): GateBlock | null {
  const blocked = gateBlocked(svc.engineHandle)
  if (blocked) sendErr(reply, blocked.code, blocked.message, 503)
  return blocked
}

/** 作业快照 → progress 事件的字段集（stream.py `_snapshot_fields` 同口径）。 */
function snapshotFields(snap: Record<string, unknown>): Record<string, unknown> {
  const fields: Record<string, unknown> = {
    id: snap.id,
    status: snap.status,
    stage: snap.stage,
    step: snap.step,
    steps: snap.steps,
    kind: snap.kind,
    family: snap.family,
    metrics: snap.metrics ?? null,
  }
  const artifacts = snap.artifacts
  if (Array.isArray(artifacts) && artifacts.length) {
    fields.artifacts = [...artifacts]
  }
  return fields
}

/** 深相等（快照增量判据；键序无关，与 Python dict == 同口径）。 */
function deepEqual(a: unknown, b: unknown): boolean {
  if (a === b) return true
  if (a === null || b === null || typeof a !== 'object' || typeof b !== 'object') return false
  if (Array.isArray(a) !== Array.isArray(b)) return false
  const ka = Object.keys(a as Record<string, unknown>)
  const kb = Object.keys(b as Record<string, unknown>)
  if (ka.length !== kb.length) return false
  return ka.every((key) => deepEqual((a as Record<string, unknown>)[key], (b as Record<string, unknown>)[key]))
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms))
}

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

    /**
     * 转发一发到引擎子进程：方法 / 查询 / 请求体原样过去，状态与响应体原样回来。
     * `onJson` 在回给调用方之前落库（参照实现是 submit → record → respond 同一序）。
     */
    const forward = async (
      req: FastifyRequest, reply: FastifyReply, suffix: string,
      onJson?: (body: unknown, req: FastifyRequest) => void,
    ): Promise<void> => {
      if (blockIfNeeded(svc, reply)) return
      const handle = svc.engineHandle
      const base = handle?.base ?? ''
      const url = String(req.url ?? '/')
      const query = url.includes('?') ? url.slice(url.indexOf('?')) : ''
      const method = String(req.method ?? 'GET')
      const init: Record<string, unknown> = { method, signal: AbortSignal.timeout(FORWARD_TIMEOUT_MS) }
      if (method !== 'GET' && method !== 'HEAD') {
        init.body = rawText(req)
        init.headers = { 'content-type': String(req.headers['content-type'] ?? 'application/json') }
      }
      let res: Response
      try {
        res = await fetch(`${base}/engine/${suffix}${query}`, init as RequestInit)
      } catch (exc) {
        // 闸门与转发之间引擎没了：显式 503 + 原因（进程内参照实现没有这一层）
        sendErr(reply, 'engine_unavailable', `引擎转发失败：${String(exc)}`, 503)
        return
      }
      const buf = Buffer.from(await res.arrayBuffer())
      if (onJson) {
        try {
          onJson(JSON.parse(buf.toString('utf8')), req)
        } catch {
          /* 解析不动就不落库，透传照旧 —— 历史是锦上添花，不拦正事 */
        }
      }
      reply.status(res.status)
        .header('content-type', res.headers.get('content-type') ?? 'application/json')
        .send(buf)
    }

    // ---------------- 契约路由（形状与引擎一一对应，透传即可） ----------------

    svc.http.get('/engine/health', (req, reply) => void forward(req, reply, 'health'))
    svc.http.get('/engine/manifest', (req, reply) => void forward(req, reply, 'manifest'))
    svc.http.get('/engine/models', (req, reply) => void forward(req, reply, 'models'))
    svc.http.post('/engine/session/unload', (req, reply) => void forward(req, reply, 'session/unload'))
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
    svc.http.post('/engine/session/load', (req, reply) => void forward(req, reply, 'session/load', (body, r) => {
      taskCenter.recordSnapshot((body ?? {}) as Parameters<typeof taskCenter.recordSnapshot>[0], queryPage(r))
    }))

    // 读侧落库：面板每 2s 轮 jobs 这一发就是历史唯一的写入时机（签名去重，没动不写库）。
    svc.http.get('/engine/jobs', (req, reply) => void forward(req, reply, 'jobs', (body) => {
      const jobs = (body as { jobs?: unknown[] } | null)?.jobs
      if (Array.isArray(jobs)) {
        for (const snap of jobs) {
          taskCenter.recordSnapshot(snap as Parameters<typeof taskCenter.recordSnapshot>[0])
        }
      }
    }))
    svc.http.get('/engine/jobs/:job_id', (req, reply) => {
      const jobId = encodeURIComponent(String((req.params as Record<string, string>)?.job_id ?? ''))
      return void forward(req, reply, `jobs/${jobId}`, (body) => {
        taskCenter.recordSnapshot((body ?? {}) as Parameters<typeof taskCenter.recordSnapshot>[0])
      })
    })

    // ---------------- SSE 作业事件流（stream.py 同口径） ----------------

    svc.http.get('/engine/jobs/:job_id/events', async (req, reply) => {
      if (blockIfNeeded(svc, reply)) return
      const jobId = String((req.params as Record<string, string>)?.job_id ?? '')
      const base = svc.engineHandle?.base ?? ''
      const fetchJob = async (): Promise<Response> =>
        fetch(`${base}/engine/jobs/${encodeURIComponent(jobId)}`, { signal: AbortSignal.timeout(10_000) })

      // 第一发在开流之前：作业不存在给的是 HTTP 错误形状，不是「一条空流」。
      let first: Record<string, unknown>
      try {
        const res = await fetchJob()
        const body: unknown = await res.json().catch(() => null)
        if (!res.ok) {
          reply.status(res.status).type('application/json')
            .send(body ?? { error: { code: 'internal', message: `引擎返回 HTTP ${res.status}` } })
          return
        }
        if (body === null || typeof body !== 'object' || Array.isArray(body)) {
          sendErr(reply, 'internal', '引擎返回的不是作业快照', 502)
          return
        }
        first = body as Record<string, unknown>
      } catch (exc) {
        sendErr(reply, 'engine_unavailable', `引擎转发失败：${String(exc)}`, 503)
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
      const send = (event: string, payload: unknown): boolean => {
        if (!alive()) return false
        return reply.raw.write(`event: ${event}\ndata: ${JSON.stringify(payload)}\n\n`)
      }

      if (!send('progress', snapshotFields(first))) return
      let last = snapshotFields(first)
      const started = Date.now()
      for (;;) {
        await sleep(EVENT_POLL_MS)
        if (!alive()) break
        let snap: Record<string, unknown> | null = null
        try {
          const res = await fetchJob()
          const body: unknown = await res.json().catch(() => null)
          if (!res.ok || body === null || typeof body !== 'object' || Array.isArray(body)) {
            const code = body !== null && typeof body === 'object'
              ? String(((body as { error?: { code?: unknown } }).error?.code) ?? 'internal')
              : 'internal'
            send('final', { id: jobId, status: 'failed', code })
            break
          }
          snap = body as Record<string, unknown>
        } catch {
          send('final', { id: jobId, status: 'failed', code: 'internal' })
          break
        }
        const fields = snapshotFields(snap)
        if (!deepEqual(fields, last)) {
          if (!send('progress', fields)) break
          last = fields
        }
        if (TERMINAL.has(String(snap.status))) {
          // 终态必落库：面板没开时，这一发 SSE 是历史里唯一的终态来源。
          taskCenter.recordSnapshot(snap)
          send('final', snap)
          break
        }
        if (Date.now() - started > EVENT_MAX_MS) {
          send('timeout', { id: jobId })
          break
        }
      }
      if (alive()) reply.raw.end()
    })

    // ---------------- 产物直链（吃闸门；输入直链在 files 插件、不吃） ----------------

    svc.http.get('/engine/files/:name', (req, reply) => {
      if (blockIfNeeded(svc, reply)) return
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