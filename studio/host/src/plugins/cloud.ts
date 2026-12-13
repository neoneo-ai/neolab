/**
 * 云端素材根路由：GET `/studio/cloud/status`（不打云端，只报本地缓存）
 * + POST `/studio/cloud/refresh`（强制重取主索引 / 目录索引 + 镜像云端提示词目录）。
 *
 * 网络腿批次 5 才接：现在 refresh 走「缓存为准」语义 —— 有缓存照常走完
 * （与参照实现的离线回落分支逐位一致），没缓存显式 cloud_offline。
 */
import type { Context } from '@deepseek-ai/cordis'
import { studioOf } from '../kernel/seam.ts'
import { rawText, sendJson } from '../kernel/http.ts'
import * as cloud from '../core/cloud.ts'
import { syncPromptMirror } from '../core/prompt_mirror.ts'

export const cloudPlugin = {
  name: 'studio-cloud',
  inject: ['studio'],
  apply(ctx: Context): void {
    const svc = studioOf(ctx)

    // 云端根状态：不打云端，只报本地缓存那一份（进页面就读这一条）。
    svc.http.get('/studio/cloud/status', (_req, reply) => {
      sendJson(reply, { success: true, ...cloud.cloudStatusPayload() })
    })

    // 强制重取主索引（带 dir 时连那一层的目录索引一起重取），并镜像云端提示词目录。
    // 镜像坏了不把刷新判失败 —— 索引已经换新，素材页照常用。
    svc.http.post('/studio/cloud/refresh', async (req, reply) => {
      let payload: Record<string, unknown> = {}
      try {
        const data: unknown = JSON.parse(rawText(req))
        payload = data !== null && typeof data === 'object' && !Array.isArray(data)
          ? data as Record<string, unknown>
          : {}
      } catch {
        payload = {}
      }
      const name = String(payload.dir ?? '').trim().replace(/^\/+|\/+$/g, '')
      let index: Record<string, unknown>
      try {
        index = await cloud.mainIndex(true)
        if (name) await cloud.dirIndex(name, true)
      } catch (exc) {
        const shape = cloud.errorShape(exc)
        sendJson(reply, shape.payload, shape.status)
        return
      }
      let mirror: Record<string, unknown>
      try {
        mirror = await syncPromptMirror(index) as unknown as Record<string, unknown>
      } catch (exc) {
        console.warn(`[cloud] 云端提示词镜像失败：${String(exc)}`)
        mirror = { error: `${exc instanceof Error ? exc.constructor.name : 'Error'}: ${String(exc)}` }
      }
      sendJson(reply, {
        success: true,
        dirs: cloud.dirsOf(index).length,
        mirror,
        ...cloud.cloudStatusPayload(),
      })
    })
  },
}