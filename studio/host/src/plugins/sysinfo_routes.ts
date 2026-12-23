/**
 * 系统读数路由：`/studio/memory`（顶栏队列面板）+ `/studio/telemetry`（监控页逐卡）
 * + `/studio/processes`（监控页资源占用大户：内存 / 显存两轴前几枚进程）
 * + `/studio/logs`（监控页日志面板：诊断日志环的最近几条）。
 * 参照实现 service.py 的对应几发；读数口径全在 core/sysinfo.ts，日志口径在 core/diag_log.ts。
 */
import type { Context } from '@deepseek-ai/cordis'
import { studioOf } from '../kernel/seam.ts'
import { sendJson } from '../kernel/http.ts'
import { memoryPayload, processesPayload, telemetryPayload } from '../core/sysinfo.ts'
import { logFilePath, logTail } from '../core/diag_log.ts'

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

    // 监控页「资源占用大户」面板：主机内存 / 显存两轴的前几枚进程。读不出空表，不编数。
    svc.http.get('/studio/processes', async (_req, reply) => {
      sendJson(reply, await processesPayload())
    })

    // 监控页「日志」面板：诊断日志环的最近 N 条（旧的在前）+ 落盘路径（设置 → 打开日志目录同一根）。
    svc.http.get('/studio/logs', async (req, reply) => {
      const raw = Number((req.query as Record<string, unknown>)?.tail)
      const tail = Number.isFinite(raw) ? Math.max(1, Math.min(500, Math.trunc(raw))) : 80
      sendJson(reply, { lines: logTail(tail), path: logFilePath() })
    })
  },
}