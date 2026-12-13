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