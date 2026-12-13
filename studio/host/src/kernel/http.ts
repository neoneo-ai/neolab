import fs from 'node:fs'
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

/** studio 错误信封：与 service.py 的 `_err` 一致 —— `{"error":{"code","message"}}`。 */
export function sendErr(reply: FastifyReply, code: string, message: string, status = 400): void {
  reply.status(status).type('application/json').send({ error: { code, message } })
}

/** 成功响应：JSON + 状态码（与 `_json` 一致）。 */
export function sendJson(reply: FastifyReply, payload: unknown, status = 200): void {
  reply.status(status).type('application/json').send(payload as object)
}

/**
 * 出文件（`_file_response` 同口径）：no-store + 内容类型 + 单发 Range（视频拖动要 206）。
 * 参照实现吃 aiohttp FileResponse 全家族；这里先守常用面，多 Range/条件请求批次 4 再对。
 */
export function sendFile(reply: FastifyReply, target: string, ctype: string): void {
  const stat = fs.statSync(target)
  reply.header('Cache-Control', 'no-store')
    .header('Accept-Ranges', 'bytes')
    .header('Last-Modified', new Date(stat.mtimeMs).toUTCString())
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
    const chunk = Buffer.alloc(clampedEnd - start + 1)
    const fd = fs.openSync(target, 'r')
    try {
      fs.readSync(fd, chunk, 0, chunk.length, start)
    } finally {
      fs.closeSync(fd)
    }
    reply.status(206)
      .header('Content-Range', `bytes ${start}-${clampedEnd}/${stat.size}`)
      .header('Content-Length', chunk.length)
      .type(ctype)
      .send(chunk)
    return
  }
  reply.type(ctype).header('Content-Length', stat.size).send(fs.readFileSync(target))
}

/**
 * HTTP 缝：域插件注册路由的唯一出口。包着 Fastify 但不向外暴露其生命周期 ——
 * listen / close 由内核与入口管；`app` 只读导出给测试注入（fastify.inject）用。
 */
export class HttpApi {
  readonly app: FastifyInstance

  constructor(app?: FastifyInstance) {
    this.app = app ?? Fastify({
      bodyLimit: MAX_BODY_BYTES,
      logger: false,
      trustProxy: false,
    })
    if (!app) {
      // 请求体一律收成原始字符串、由各路由自己解析：aiohttp 的 `request.json()` 不吃
      // content-type 检查，畸形体的错误码也归各路由自己管（版式面是 layout_body_invalid，
      // 不是框架的 FST_ERR_*）。先摘内置 JSON 解析器 —— 特定类型解析器优先于 `*`，
      // 不摘的话 application/json 仍走框架解析、这里形同虚设。multipart 批次 7 另注册。
      this.app.removeContentTypeParser('application/json')
      this.app.addContentTypeParser('*', { parseAs: 'buffer' }, (_req, body, done) => {
        done(null, (body as Buffer).toString('utf8'))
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

  get(path: string, handler: RouteHandler): void {
    this.app.get(path, handler)
  }

  post(path: string, handler: RouteHandler): void {
    this.app.post(path, handler)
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