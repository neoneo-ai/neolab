/**
 * 输入素材直链：GET `/engine/inputs/{name}` —— 参照实现里这条**不吃引擎闸门**
 * （出文件不依赖引擎就绪），所以不在 engine_gate 的清单里；产物直链
 * `/engine/files/{name}` 仍吃闸门（批次 7 引擎链接入后照参照实现放行）。
 */
import type { Context } from '@deepseek-ai/cordis'
import { studioOf } from '../kernel/seam.ts'
import { sendErr, sendFile } from '../kernel/http.ts'
import { FileError, fileErrorStatus, mediaType, resolveIn } from '../core/files.ts'
import * as paths from '../core/paths.ts'

export const filesPlugin = {
  name: 'studio-files',
  inject: ['studio'],
  apply(ctx: Context): void {
    const svc = studioOf(ctx)

    svc.http.get('/engine/inputs/:name', (req, reply) => {
      const params = (req.params ?? {}) as Record<string, string>
      const name = String(params.name ?? '')
      try {
        const target = resolveIn(paths.inputRoot(), name, '输入素材')
        sendFile(reply, target, mediaType(target))
      } catch (exc) {
        if (exc instanceof FileError) {
          sendErr(reply, exc.code, exc.message, fileErrorStatus(exc.code))
          return
        }
        throw exc
      }
    })
  },
}