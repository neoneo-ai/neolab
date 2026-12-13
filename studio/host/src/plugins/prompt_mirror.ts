/**
 * 云端提示词镜像路由：POST `/studio/prompts/mirror` —— 手动触发一次镜像
 * （云端刷新里已带这一发；这一条给导入脚本与排障用）。
 */
import type { Context } from '@deepseek-ai/cordis'
import { studioOf } from '../kernel/seam.ts'
import { sendJson } from '../kernel/http.ts'
import * as cloud from '../core/cloud.ts'
import { syncPromptMirror } from '../core/prompt_mirror.ts'

export const promptMirrorPlugin = {
  name: 'studio-prompt-mirror',
  inject: ['studio'],
  apply(ctx: Context): void {
    const svc = studioOf(ctx)

    svc.http.post('/studio/prompts/mirror', async (_req, reply) => {
      try {
        const data = await syncPromptMirror()
        sendJson(reply, { success: true, ...data })
      } catch (exc) {
        const shape = cloud.errorShape(exc)
        sendJson(reply, shape.payload, shape.status)
      }
    })
  },
}