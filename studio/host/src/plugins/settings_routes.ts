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
      try {
        svc.config.update((req.body ?? {}) as Record<string, unknown>)
      } catch (exc) {
        if (exc instanceof SettingError) {
          sendErr(reply, exc.code, exc.message, 400)
          return
        }
        throw exc
      }
      sendJson(reply, { settings: svc.config.current() })
    })
  },
}