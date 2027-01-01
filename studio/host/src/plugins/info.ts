/**
 * 信息面路由：`/studio/version`（壳的就绪判据，刻意做轻）+ `/studio/info`
 * + `/studio/caps` + `/studio/startup/status` + `/studio/features`。
 * 参照实现 service.py 的对应四发；features 是能力开通状态面（P2，只读聚合）。
 */
import type { Context } from '@deepseek-ai/cordis'
import { studioOf } from '../kernel/seam.ts'
import { sendJson } from '../kernel/http.ts'
import { APP_NAME, APP_VERSION } from '../core/version.ts'
import * as paths from '../core/paths.ts'
import { buildCaps } from '../core/caps.ts'
import { buildFeatureRows } from '../core/features.ts'
import { cloudStatusPayload } from '../core/cloud.ts'
import { statusPayload } from '../core/startup.ts'
import { engineVersion } from '../core/engine_version.ts'
import { isReady as llmReady } from '../core/llm.ts'

export const infoPlugin = {
  name: 'studio-info',
  inject: ['studio'],
  apply(ctx: Context): void {
    const svc = studioOf(ctx)
    const listenUrl = (): string => `http://${svc.host}:${svc.port}/`
    // 能力闸门的 manifest 源：引擎数据缝就绪才有（没就绪 = 显式空表，不假装有家族）。
    const capsPayload = async (): Promise<ReturnType<typeof buildCaps>> =>
      buildCaps(svc.engine ? await svc.engine.manifest() : null, llmReady())

    // 壳与启动页的就绪判据：服务 bind 完就答，绝不等引擎装配。
    svc.http.get('/studio/version', (_req, reply) => {
      sendJson(reply, { app: APP_NAME, version: APP_VERSION })
    })

    // 启动状态快照：句柄在就是句柄的 progress() + listen（SSE 同源）。
    svc.http.get('/studio/startup/status', (_req, reply) => {
      sendJson(reply, statusPayload(svc.engineHandle, listenUrl()))
    })

    // 启动进度 SSE（startup.py 同口径）：变化判据 = 态 + 段数 + 失败明细码；
    // 收流条件 = 装配终态（ready / failed）；引擎就绪后这条流自己关，页上转常规轮询。
    svc.http.get('/studio/startup/progress', async (_req, reply) => {
      const TERMINAL = new Set(['ready', 'failed'])
      const signature = (payload: Record<string, unknown>): string => {
        const unavailable = payload.engine_unavailable as Record<string, unknown> | null
        return `${String(payload.state)}|${(payload.stages as unknown[]).length}|${String(unavailable?.code ?? '')}`
      }
      reply.hijack()
      reply.raw.writeHead(200, {
        'Content-Type': 'text/event-stream',
        'Cache-Control': 'no-store',
        'X-Accel-Buffering': 'no',
      })
      reply.raw.flushHeaders()
      reply.raw.on('error', () => { /* 客户端先断：收流即停 */ })
      const alive = (): boolean => !reply.raw.destroyed && !reply.raw.writableEnded
      const send = (event: string, payload: unknown): boolean => {
        if (!alive()) return false
        return reply.raw.write(`event: ${event}\ndata: ${JSON.stringify(payload)}\n\n`)
      }
      let last = statusPayload(svc.engineHandle, listenUrl())
      if (!send('progress', last)) return
      if (TERMINAL.has(String(last.state))) {
        send('final', last)
      } else {
        const started = Date.now()
        while (alive()) {
          await new Promise((resolve) => setTimeout(resolve, 200))
          const payload = statusPayload(svc.engineHandle, listenUrl())
          if (signature(payload) !== signature(last)) {
            if (!send('progress', payload)) return
            last = payload
          }
          if (TERMINAL.has(String(payload.state))) {
            send('final', payload)
            break
          }
          if (Date.now() - started > 900_000) {
            send('timeout', { state: payload.state })
            break
          }
        }
      }
      if (alive()) reply.raw.end()
    })

    // 能力闸门单独一条：前端启动时先取这张表，再决定各页出不出控件。
    svc.http.get('/studio/caps', async (_req, reply) => {
      sendJson(reply, await capsPayload())
    })

    // 能力开通状态面（P2，只读聚合）：与 caps 档是两个维度 —— 本面管功能开通与好坏，
    // caps 档管机器能力位。模型家族缺件行摆「补缺」钮（fetch_family，走现有 hub 路由）。
    svc.http.get('/studio/features', async (_req, reply) => {
      sendJson(reply, { features: await buildFeatureRows(svc) })
    })

    svc.http.get('/studio/info', async (_req, reply) => {
      // 引擎那几位与 /studio/startup/status 同源：前端只有一份真值可读
      const progress = statusPayload(svc.engineHandle, listenUrl())
      sendJson(reply, {
        app: APP_NAME,
        version: APP_VERSION,
        engine_repo: paths.engineLabRoot(),
        engine_version: await engineVersion(),
        model_root: paths.modelRoot(),
        install_root: paths.installRoot(),
        data_dir: paths.dataDir(),
        input_root: paths.inputRoot(),
        out_root: paths.outRoot(),
        uploads_root: paths.uploadsRoot(),
        logs_dir: paths.logsDir(),
        configs_dir: paths.configsDir(),
        gallery_dir: paths.galleryDir(),
        prompts_dir: paths.promptsDir(),
        skills_dir: paths.skillsDir(),
        recipes_dir: paths.recipesDir(),
        canvas_dir: paths.canvasDir(),
        cloud_dir: paths.cloudDir(),
        cloud: cloudStatusPayload(),
        anchor_dir: paths.anchorDir(),
        note: paths.dataDirNote(),
        // 前端（设置页「关于」）按 data_dir_note 读这一份：与 /studio/settings 同名字，note 是旧名，留着不拆桥。
        data_dir_note: paths.dataDirNote(),
        engine_ready: progress.engine_ready,
        engine_unavailable: progress.engine_unavailable,
        engine_state: progress.state,
        engine_stage: progress.stage,
        caps: await capsPayload(),
      })
    })
  },
}