/**
 * 首页版式路由：GET/POST `/studio/home/layout` + POST `/studio/home/layout/reset`。
 * 参照实现 home_layout.py 的对应三条 —— 错误面是扁平形状（success/code/error），
 * 不是 studio 主信封，逐字照搬。
 */
import type { Context } from '@deepseek-ai/cordis'
import { studioOf } from '../kernel/seam.ts'
import { sendJson } from '../kernel/http.ts'
import {
  getLayout, resetLayout, saveLayout,
} from '../core/home_layout.ts'

export const homeLayoutPlugin = {
  name: 'studio-home-layout',
  inject: ['studio'],
  apply(ctx: Context): void {
    const svc = studioOf(ctx)

    svc.http.get('/studio/home/layout', (_req, reply) => {
      sendJson(reply, getLayout())
    })

    svc.http.post('/studio/home/layout', (req, reply) => {
      // 请求体已在缝层收成原始字符串：解析失败照参照实现回 layout_body_invalid，
      // 不是框架的 JSON 错误码。
      let body: unknown
      try {
        body = JSON.parse(String(req.body ?? ''))
      } catch {
        sendJson(reply, { success: false, code: 'layout_body_invalid', error: '版式数据读不出来' }, 400)
        return
      }
      if (body === null || typeof body !== 'object' || Array.isArray(body)) {
        sendJson(reply, { success: false, code: 'layout_body_invalid', error: '版式数据不是一个对象' }, 400)
        return
      }
      sendJson(reply, { success: true, layout: saveLayout(body as Record<string, unknown>) })
    })

    svc.http.post('/studio/home/layout/reset', (_req, reply) => {
      sendJson(reply, { success: true, layout: resetLayout() })
    })
  },
}