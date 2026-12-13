/**
 * 画布路由：list / project（读+存）/ rename / delete / upload。
 * 参照实现 canvas.py 的对应五条。错误面是扁平形状（success/code/error），逐字照搬。
 * upload 的请求体是**原始字节**（缝层收的就是 Buffer），不是 JSON。
 */
import type { Context } from '@deepseek-ai/cordis'
import type { FastifyReply } from 'fastify'
import { studioOf } from '../kernel/seam.ts'
import { rawText, sendJson } from '../kernel/http.ts'
import {
  CanvasError, canvasDelete, canvasList, canvasProject, canvasRename,
  canvasSave, canvasUpload,
} from '../core/canvas.ts'

function fail(reply: FastifyReply, text: string, status = 400, code = 'canvas_bad_request'): void {
  sendJson(reply, { success: false, code, error: text }, status)
}

/** 请求体解析：缝层已收原始 Buffer；坏 JSON 与非对象各说各的（照参照实现）。 */
function bodyObject(req: { body: unknown }): Record<string, unknown> | null {
  let data: unknown
  try {
    data = JSON.parse(rawText(req as never))
  } catch {
    throw new CanvasError('请求体不是 JSON', 400, 'canvas_body_invalid')
  }
  return data !== null && typeof data === 'object' && !Array.isArray(data) ? data as Record<string, unknown> : null
}

export const canvasPlugin = {
  name: 'studio-canvas',
  inject: ['studio'],
  apply(ctx: Context): void {
    const svc = studioOf(ctx)

    svc.http.get('/studio/canvas/list', (_req, reply) => {
      sendJson(reply, { success: true, projects: canvasList() })
    })

    svc.http.get('/studio/canvas/project', (req, reply) => {
      const query = (req.query ?? {}) as Record<string, unknown>
      try {
        sendJson(reply, { success: true, project: canvasProject(query.id) })
      } catch (exc) {
        if (exc instanceof CanvasError) return fail(reply, exc.message, exc.status, exc.code)
        throw exc
      }
    })

    svc.http.post('/studio/canvas/project', (req, reply) => {
      try {
        const payload = bodyObject(req)
        if (payload === null) {
          fail(reply, '请求体不是对象', 400, 'canvas_body_invalid')
          return
        }
        sendJson(reply, canvasSave(payload))
      } catch (exc) {
        if (exc instanceof CanvasError) return fail(reply, exc.message, exc.status, exc.code)
        throw exc
      }
    })

    svc.http.post('/studio/canvas/rename', (req, reply) => {
      try {
        const payload = bodyObject(req)
        sendJson(reply, canvasRename(payload ?? {}))
      } catch (exc) {
        if (exc instanceof CanvasError) return fail(reply, exc.message, exc.status, exc.code)
        throw exc
      }
    })

    svc.http.post('/studio/canvas/delete', (req, reply) => {
      try {
        const payload = bodyObject(req)
        sendJson(reply, canvasDelete(payload ?? {}))
      } catch (exc) {
        if (exc instanceof CanvasError) return fail(reply, exc.message, exc.status, exc.code)
        throw exc
      }
    })

    // 拖进画布的素材：一次请求一个文件，交回落盘后的文件名（201）。
    svc.http.post('/studio/canvas/upload', (req, reply) => {
      const query = (req.query ?? {}) as Record<string, unknown>
      try {
        const body = Buffer.isBuffer(req.body) ? req.body : Buffer.alloc(0)
        sendJson(reply, canvasUpload(query.name, body), 201)
      } catch (exc) {
        if (exc instanceof CanvasError) return fail(reply, exc.message, exc.status, exc.code)
        throw exc
      }
    })
  },
}