/**
 * 素材库清单路由：GET `/studio/outputs` + GET `/studio/inputs`。
 * 参照实现 service.py 的对应两发 —— 纯文件层，不吃引擎闸门。
 */
import type { Context } from '@deepseek-ai/cordis'
import { studioOf } from '../kernel/seam.ts'
import { sendJson } from '../kernel/http.ts'
import * as paths from '../core/paths.ts'
import * as library from '../core/library.ts'

/** limit 查询参数：参照实现吃 int()，坏值当场炸（500）—— 这里同口径抛给错误信封。 */
function parseLimit(req: { query?: unknown }): number {
  const query = (req.query ?? {}) as Record<string, unknown>
  const text = String(query.limit ?? '60').trim()
  if (!/^[+-]?\d+$/.test(text)) {
    throw new Error(`limit 不是整数：${text}`)
  }
  return parseInt(text, 10)
}

export const libraryPlugin = {
  name: 'studio-library',
  inject: ['studio'],
  apply(ctx: Context): void {
    const svc = studioOf(ctx)

    svc.http.get('/studio/outputs', (req, reply) => {
      const limit = parseLimit(req)
      sendJson(reply, {
        out_root: paths.outRoot(),
        outputs: library.outputs(limit),
        uploads_root: paths.uploadsRoot(),
        uploads: library.inputs(limit),
      })
    })

    // 输入目录清单 + 数据目录与回落说明：素材方块「从输入目录挑」用这一条。
    svc.http.get('/studio/inputs', (req, reply) => {
      const limit = parseLimit(req)
      sendJson(reply, {
        input_root: paths.inputRoot(),
        data_dir: paths.dataDir(),
        note: paths.dataDirNote(),
        inputs: library.inputs(limit),
      })
    })
  },
}