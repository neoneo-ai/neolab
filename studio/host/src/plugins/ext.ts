/**
 * 扩展插件：把 core/ext.ts 的加载器挂起来 —— 初始扫描 + 三条读/写路由。
 *
 * - `GET /studio/ext/list`   账目面（id/name/version/来源目录/错误账/加载代）
 * - `GET /studio/ext/pages`  页描述符（解析后的 module URL 与 css 列表；web 开机拉它）
 * - `POST /studio/ext/reload` 热重载（体 `{id?}`，空 = 全量重扫）：新增挂载 / 变更换账 / 移除收账
 *
 * 加载失败 per-ext 记账（console.error + list 可见），不带崩别的扩展与宿主。
 */
import type { Context } from '@deepseek-ai/cordis'
import { studioOf } from '../kernel/seam.ts'
import { sendErr, sendJson } from '../kernel/http.ts'
import { ExtLoader } from '../core/ext.ts'

export const extPlugin = {
  name: 'studio-ext',
  inject: ['studio'],
  apply(ctx: Context): void {
    const svc = studioOf(ctx)
    const loader = new ExtLoader(svc)
    svc.ext = loader
    // 初始扫描后台跑（cordis 不 await inject 插件的 async apply）：入口 listen 前 await
    // loader.ready，测试直接 await 它 —— 启动确定性由这一枚显式交出去，不赌时序。
    void loader.start()
    ctx.effect(() => () => loader.disposeAll(), 'studio-ext-dispose')

    svc.http.get('/studio/ext/list', (_req, reply) => {
      sendJson(reply, { success: true, ...loader.list() })
    })

    svc.http.get('/studio/ext/pages', (_req, reply) => {
      sendJson(reply, { success: true, pages: loader.pages(), canvas: loader.canvasDescriptors() })
    })

    svc.http.post('/studio/ext/reload', async (req, reply) => {
      let body: Record<string, unknown> = {}
      const raw = String(req.body ?? '')
      if (raw.trim()) {
        try {
          const parsed: unknown = JSON.parse(raw)
          if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) {
            sendErr(reply, 'ext_reload_body_invalid', 'reload body must be an object', 400)
            return
          }
          body = parsed as Record<string, unknown>
        } catch {
          sendErr(reply, 'ext_reload_body_invalid', 'reload body is not valid JSON', 400)
          return
        }
      }
      const one = body.id === undefined || body.id === null || String(body.id).trim() === ''
        ? undefined
        : String(body.id).trim()
      try {
        sendJson(reply, await loader.reload(one))
      } catch (exc) {
        sendErr(reply, 'ext_reload_failed', exc instanceof Error ? exc.message : String(exc), 500)
      }
    })
  },
}