import fs from 'node:fs'
import multipart from '@fastify/multipart'
import Fastify, {
  type FastifyInstance,
  type FastifyReply,
  type FastifyRequest,
} from 'fastify'

/** 请求体上限：与 Python 参照实现 service.py 的 MAX_BODY_BYTES 同源（画布 48MB / 上传 64MB）。 */
export const MAX_BODY_BYTES = 64 * 1024 * 1024

export type RouteHandler = (
  req: FastifyRequest,
  reply: FastifyReply,
) => unknown | Promise<unknown>

/**
 * 兜底处理器（静态伺服之前的一级）：返回 true = 这一发接走了。
 * 姿势包那三级前缀（/pose-dist、/models、/pose-lib）挂在 SPA 兜底之前 ——
 * 前缀撞上兜底就是 SPA 页面，与参照实现的挂载次序同口径。
 */
export type FallbackHandler = (req: FastifyRequest, reply: FastifyReply) => boolean

/** 请求体转字符串：缝层收的是原始 Buffer，JSON 路由各自转（aiohttp `request.json()` 同口径）。 */
export function rawText(req: FastifyRequest): string {
  const body = req.body
  if (Buffer.isBuffer(body)) return body.toString('utf8')
  return body === null || body === undefined ? '' : String(body)
}

/** studio 错误信封：与 service.py 的 `_err` 一致 —— `{"error":{"code","message"}}`。
 *  `extra` 并入附加标识字段（外部 provider 的错误带 `provider`：一眼认得出是哪家）。 */
export function sendErr(
  reply: FastifyReply,
  code: string,
  message: string,
  status = 400,
  extra?: Record<string, unknown>,
): void {
  reply.status(status).type('application/json').send({ error: { code, message, ...(extra ?? {}) } })
}

/** 成功响应：JSON + 状态码（与 `_json` 一致）。 */
export function sendJson(reply: FastifyReply, payload: unknown, status = 200): void {
  reply.status(status).type('application/json').send(payload as object)
}

/**
 * 出文件（`_file_response` 同口径）：内容类型 + 缓存头 + 单发 Range（视频拖动要 206）。
 * **流式**出盘（参照实现 FileResponse 同族语义）：产物视频 / GLB 是 MB 级，整文件缓冲
 * 进内存再发会把事件循环钉住整个读取过程 —— 这里一律 createReadStream。
 *
 * **不走 `reply.send(stream)`**：Fastify 实测（2026-12-13 破图事故）—— **async handler 里
 * `send(stream)` 回空响应体（content-length: 0）**，sync handler 同代码满字节；素材路由全是
 * async handler，当时整页破图。改 `writeHead` + 直接 pipe 到 `reply.raw`，出盘形状与 handler
 * 同步/异步无关（pose / 静态那几条 sync 链同走这个出口，形状不变）。
 */
function streamRaw(
  reply: FastifyReply,
  status: number,
  headers: Record<string, string | number>,
  stream: fs.ReadStream,
): void {
  reply.raw.writeHead(status, headers)
  if (reply.request.method === 'HEAD') {
    // HEAD 不许带体：写头就收（流拆掉，别白读盘）
    stream.destroy()
    reply.raw.end()
    return
  }
  stream.on('error', () => { reply.raw.destroy() })
  stream.pipe(reply.raw)
}

export function sendFile(
  reply: FastifyReply,
  target: string,
  ctype: string,
  cacheControl = 'no-store',
): void {
  const stat = fs.statSync(target)
  const base: Record<string, string | number> = {
    'Cache-Control': cacheControl,
    'Accept-Ranges': 'bytes',
    'Last-Modified': new Date(stat.mtimeMs).toUTCString(),
    'Content-Type': ctype,
  }
  const range = reply.request.headers.range
  const m = typeof range === 'string' ? /^bytes=(\d*)-(\d*)$/.exec(range.trim()) : null
  if (m && (m[1] || m[2])) {
    // 后缀区间（bytes=-N）= 末尾 N 字节；缺 end = 到文件尾
    const start = m[1] ? parseInt(m[1], 10) : Math.max(0, stat.size - parseInt(m[2], 10))
    const end = m[2] && m[1] ? parseInt(m[2], 10) : stat.size - 1
    if (!Number.isFinite(start) || !Number.isFinite(end) || start > end || start >= stat.size) {
      reply.status(416).header('Content-Range', `bytes */${stat.size}`).send('')
      return
    }
    const clampedEnd = Math.min(end, stat.size - 1)
    streamRaw(reply, 206, {
      ...base,
      'Content-Range': `bytes ${start}-${clampedEnd}/${stat.size}`,
      'Content-Length': clampedEnd - start + 1,
    }, fs.createReadStream(target, { start, end: clampedEnd }))
    return
  }
  streamRaw(reply, 200, { ...base, 'Content-Length': stat.size }, fs.createReadStream(target))
}

/**
 * HTTP 缝：域插件注册路由的唯一出口。包着 Fastify 但不向外暴露其生命周期 ——
 * listen / close 由内核与入口管；`app` 只读导出给测试注入（fastify.inject）用。
 */
export class HttpApi {
  readonly app: FastifyInstance
  /** 兜底链：setNotFound 之前按注册序问一遍（姿势包三级前缀等）。 */
  readonly fallbacks: FallbackHandler[] = []

  constructor(app?: FastifyInstance) {
    this.app = app ?? Fastify({
      bodyLimit: MAX_BODY_BYTES,
      logger: false,
      trustProxy: false,
    })
    if (!app) {
      // 上传那一路的 multipart 解析（aiohttp request.multipart 的对应物）：
      // 特定类型解析器优先于下面的 `*`，注册顺序不影响命中。
      this.app.register(multipart, { limits: { fileSize: MAX_BODY_BYTES } })
      // 请求体一律收成**原始 Buffer**、由各路由自己处置：JSON 路由转字符串解析
      // （aiohttp 的 `request.json()` 不吃 content-type 检查），画布拖放上传直接吃字节。
      // 先摘内置 JSON 解析器 —— 特定类型解析器优先于 `*`，不摘的话形同虚设。
      // multipart 那条腿批次 7 另注册。
      this.app.removeContentTypeParser('application/json')
      this.app.addContentTypeParser('*', { parseAs: 'buffer' }, (_req, body, done) => {
        done(null, body)
      })
      // 未接住的异常：500 信封（studio 契约错误一律 {error:{code,message}}；
      // aiohttp 的纯文本 500 是历史形态，不跟）。4xx 带 statusCode 的按原码走。
      this.app.setErrorHandler((err, _req, reply) => {
        const statusCode = Number((err as { statusCode?: unknown }).statusCode)
        const is4xx = Number.isFinite(statusCode) && statusCode >= 400 && statusCode < 500
        const code = is4xx ? String((err as { code?: unknown }).code || 'bad_request') : 'internal'
        const message = is4xx
          ? String((err as { message?: unknown }).message || 'Bad Request')
          : String((err as { message?: unknown }).message || err)
        if (!is4xx) console.error('[studio-host] 未接住的异常：', err)
        if (!reply.sent) sendErr(reply, code, message, is4xx ? statusCode : 500)
      })
    }
  }

  /** 注册兜底处理器（在 SPA 兜底之前按注册序执行）。 */
  addFallback(handler: FallbackHandler): void {
    this.fallbacks.push(handler)
  }

  get(path: string, handler: RouteHandler): void {
    this.app.get(path, handler)
  }

  post(path: string, handler: RouteHandler): void {
    this.app.post(path, handler)
  }

  delete(path: string, handler: RouteHandler): void {
    this.app.delete(path, handler)
  }

  /** 404 兜底接管（静态回退用）：对齐 Python 最后挂的 `/{path:.*}` 兜底。 */
  setNotFound(handler: RouteHandler): void {
    this.app.setNotFoundHandler(handler)
  }

  async listen(host: string, port: number): Promise<void> {
    await this.app.listen({ host, port })
  }

  async close(): Promise<void> {
    await this.app.close()
  }
}