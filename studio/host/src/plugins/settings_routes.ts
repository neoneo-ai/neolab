/**
 * 设置路由：GET/POST `/studio/settings`。参照实现 service.py 的对应两发；
 * 白名单校验与错误码全在 core/settings.ts。
 */
import type { Context } from '@deepseek-ai/cordis'
import { studioOf } from '../kernel/seam.ts'
import { sendErr, sendJson } from '../kernel/http.ts'
import { SettingError } from '../core/settings.ts'

export const settingsPlugin = {
  name: 'studio-settings',
  inject: ['studio'],
  apply(ctx: Context): void {
    const svc = studioOf(ctx)

    svc.http.get('/studio/settings', (_req, reply) => {
      sendJson(reply, svc.config.current())
    })

    svc.http.post('/studio/settings', (req, reply) => {
      // 请求体已在缝层收成原始字符串：解析失败照参照实现是未接住异常（500 信封），
      // 不是框架的 JSON 错误码 —— 各路由自己管自己的畸形体口径。
      let body: unknown
      try {
        body = JSON.parse(String(req.body ?? ''))
      } catch {
        throw new Error('设置请求体不是合法 JSON')
      }
      try {
        svc.config.update((body ?? {}) as Record<string, unknown>)
      } catch (exc) {
        if (exc instanceof SettingError) {
          sendErr(reply, exc.code, exc.message, 400)
          return
        }
        throw exc
      }
      // ext_watch 是热生效键：翻面后立刻同步扩展目录监听（加载器在 = 同步，不在 = 没挂扩展机制）。
      svc.ext?.syncWatch()
      sendJson(reply, { settings: svc.config.current() })
    })
  },
}