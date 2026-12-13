/**
 * 系统读数路由：`/studio/memory`（顶栏队列面板）+ `/studio/telemetry`（监控页逐卡）。
 * 参照实现 service.py 的对应两发；读数口径全在 core/sysinfo.ts。
 */
import type { Context } from '@deepseek-ai/cordis'
import { studioOf } from '../kernel/seam.ts'
import { sendJson } from '../kernel/http.ts'
import { memoryPayload, telemetryPayload } from '../core/sysinfo.ts'

export const sysinfoPlugin = {
  name: 'studio-sysinfo',
  inject: ['studio'],
  apply(ctx: Context): void {
    const svc = studioOf(ctx)

    // 浏览器直连拿不到实时内存，读数只能出自服务进程；读不出给 null，前端那一格收起。
    svc.http.get('/studio/memory', async (_req, reply) => {
      sendJson(reply, await memoryPayload())
    })

    svc.http.get('/studio/telemetry', async (_req, reply) => {
      sendJson(reply, await telemetryPayload())
    })
  },
}