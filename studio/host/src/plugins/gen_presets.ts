/**
 * 生成预设库路由：GET / POST `/studio/gen/presets` + DELETE `/studio/gen/presets/<id>`。
 *
 * 存储与形状门在 core/gen_presets.ts（形状门复用 core/home_layout.ts 的 genSeed ——
 * 两库形状同，门只有一份）。错误面是扁平形状（success/code/error），与 home_layout 同口径。
 */
import type { Context } from '@deepseek-ai/cordis'
import { studioOf } from '../kernel/seam.ts'
import { sendJson } from '../kernel/http.ts'
import { deletePreset, listPresets, savePreset } from '../core/gen_presets.ts'

export const genPresetsPlugin = {
  name: 'studio-gen-presets',
  inject: ['studio'],
  apply(ctx: Context): void {
    const svc = studioOf(ctx)

    svc.http.get('/studio/gen/presets', (_req, reply) => {
      sendJson(reply, { presets: listPresets() })
    })

    svc.http.post('/studio/gen/presets', (req, reply) => {
      // 请求体已在缝层收成原始字符串：坏体显式拒，不当空对象吃（预设是一条条钉的参数，猜不得）
      let body: unknown
      try {
        body = JSON.parse(String(req.body ?? ''))
      } catch {
        sendJson(reply, { success: false, code: 'preset_body_invalid', error: '预设数据读不出来' }, 400)
        return
      }
      const result = savePreset(body)
      if ('code' in result) {
        // 满了是状态冲突（409），其余是形状 / 取值不合法（400）——都是显式拒，不静默丢
        const status = result.code === 'preset_limit_reached' ? 409 : 400
        sendJson(reply, { success: false, code: result.code, error: result.message }, status)
        return
      }
      sendJson(reply, { success: true, preset: result.preset })
    })

    svc.http.delete('/studio/gen/presets/:id', (req, reply) => {
      const id = String((req.params as Record<string, unknown>).id ?? '')
      if (!deletePreset(id)) {
        sendJson(reply, { success: false, code: 'preset_not_found', error: `预设不在库里：${id || '(空)'}` }, 404)
        return
      }
      sendJson(reply, { success: true, ok: true })
    })
  },
}