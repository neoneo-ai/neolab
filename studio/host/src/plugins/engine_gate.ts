/**
 * 引擎口闸门（阶段 0）：`/engine/*` 一律 503 —— 忠实参照实现「无装配句柄」分支的
 * `{"code":"engine_unavailable","message":"引擎未初始化"}`，绝不答假的 ok。
 *
 * 批次 7 的 engine_link（引擎 HTTP 子进程）会把这一层换成真代理 + starting/failed 分码。
 * 路由清单与 engine/docs/engine_api.md 对齐（显式列出，不用通配 —— 契约面是固定的）。
 */
import type { Context } from '@deepseek-ai/cordis'
import { studioOf } from '../kernel/seam.ts'
import { sendErr, type RouteHandler } from '../kernel/http.ts'

const ENGINE_ROUTES: Array<[method: 'get' | 'post', path: string]> = [
  ['get', '/engine/health'],
  ['get', '/engine/manifest'],
  ['get', '/engine/models'],
  ['post', '/engine/image/generate'],
  ['post', '/engine/video/generate'],
  ['get', '/engine/jobs'],
  ['get', '/engine/jobs/:job_id'],
  ['post', '/engine/jobs/:job_id/cancel'],
  ['get', '/engine/jobs/:job_id/events'],
  ['post', '/engine/session/load'],
  ['post', '/engine/session/unload'],
  ['get', '/engine/files/:name'],
  // /engine/inputs/:name 不在闸门里：参照实现这条不吃引擎就绪（出文件不依赖引擎），
  // 由 files 插件直接服务。
  ['post', '/engine/uploads'],
]

export const engineGatePlugin = {
  name: 'studio-engine-gate',
  inject: ['studio'],
  apply(ctx: Context): void {
    const svc = studioOf(ctx)
    const gate: RouteHandler = (_req, reply) => {
      sendErr(reply, 'engine_unavailable', '引擎未初始化', 503)
    }
    for (const [method, routePath] of ENGINE_ROUTES) {
      svc.http[method](routePath, gate)
    }
  },
}