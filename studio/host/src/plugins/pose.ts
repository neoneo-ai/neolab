/**
 * 姿势路由：status / scenes / scene（读+存+删）/ export_image / export_set
 * + 三级静态前缀（/pose-dist、/models、/pose-lib —— 挂在前端 SPA 兜底之前的兜底链上）。
 * 参照实现 pose.py 的对应七条 + 三条静态。错误面是扁平形状（success/code/error）。
 */
import type { Context } from '@deepseek-ai/cordis'
import type { FastifyReply } from 'fastify'
import { studioOf } from '../kernel/seam.ts'
import { rawText, sendJson } from '../kernel/http.ts'
import {
  PoseError, deleteScene, exportImage, exportSet, loadScene, poseStatic,
  saveScene, sceneNames, statusPayload,
} from '../core/pose.ts'

function fail(reply: FastifyReply, text: string, status = 400, code = 'pose_bad_request'): void {
  sendJson(reply, { success: false, code, error: text }, status)
}

/** 请求体：读不出来抛「不是 JSON」（照参照实现），不是对象由核心层显式拒。 */
function jsonBody(req: { body: unknown }): Record<string, unknown> {
  try {
    const data: unknown = JSON.parse(rawText(req as never))
    return (data ?? {}) as Record<string, unknown>
  } catch {
    throw new PoseError('请求体不是 JSON')
  }
}

export const posePlugin = {
  name: 'studio-pose',
  inject: ['studio'],
  apply(ctx: Context): void {
    const svc = studioOf(ctx)

    // 三级静态前缀挂兜底链：SPA 兜底之前问一遍（前缀撞上兜底就是 SPA 页面）。
    svc.http.addFallback((req, reply) => poseStatic(req, reply))

    svc.http.get('/studio/pose/status', (_req, reply) => {
      sendJson(reply, statusPayload())
    })

    svc.http.get('/studio/pose/scenes', (_req, reply) => {
      sendJson(reply, { success: true, scenes: sceneNames().map((name) => ({ name })) })
    })

    svc.http.get('/studio/pose/scene', (req, reply) => {
      const query = (req.query ?? {}) as Record<string, unknown>
      try {
        sendJson(reply, loadScene(query.name))
      } catch (exc) {
        if (exc instanceof PoseError) return fail(reply, exc.message, exc.status, exc.code)
        throw exc
      }
    })

    svc.http.post('/studio/pose/scene', (req, reply) => {
      try {
        sendJson(reply, saveScene(jsonBody(req)))
      } catch (exc) {
        if (exc instanceof PoseError) return fail(reply, exc.message, exc.status, exc.code)
        throw exc
      }
    })

    svc.http.post('/studio/pose/scene/delete', (req, reply) => {
      try {
        sendJson(reply, deleteScene(jsonBody(req)))
      } catch (exc) {
        if (exc instanceof PoseError) return fail(reply, exc.message, exc.status, exc.code)
        throw exc
      }
    })

    svc.http.post('/studio/pose/export_image', (req, reply) => {
      try {
        sendJson(reply, exportImage(jsonBody(req)))
      } catch (exc) {
        if (exc instanceof PoseError) return fail(reply, exc.message, exc.status, exc.code)
        throw exc
      }
    })

    svc.http.post('/studio/pose/export_set', (req, reply) => {
      try {
        sendJson(reply, exportSet(jsonBody(req)))
      } catch (exc) {
        if (exc instanceof PoseError) return fail(reply, exc.message, exc.status, exc.code)
        throw exc
      }
    })
  },
}