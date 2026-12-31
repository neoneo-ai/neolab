/**
 * 引擎环境面路由（A1 首跑分发）：
 *   GET  /studio/engine-env        —— 状态机快照（missing / installing / installed / failed + 明细）。
 *   POST /studio/engine-env/setup  —— 发一发安装（装中再发 = 回当前态，不叠发）；不 await 装完，
 *                                     进度由 GET 轮询吃（lines 尾 + 状态翻转）。
 * 显式失败口径：缺环境 / 装失败都带码上屏，不静默降级；重试 = 再发一发 setup。
 * 装好即恢复：installed 且引擎 failed → 自动重启一发（recoverEngineAfterSetup），
 * 用户点完安装不必重启应用；引擎已就绪 / 装配中不打扰。
 */
import type { Context } from '@deepseek-ai/cordis'
import { studioOf } from '../kernel/seam.ts'
import { sendJson } from '../kernel/http.ts'
import { engineEnvStatus, runEngineSetup, recoverEngineAfterSetup } from '../core/engine_env.ts'

export const engineEnvPlugin = {
  name: 'studio-engine-env',
  inject: ['studio'],
  apply(ctx: Context): void {
    const svc = studioOf(ctx)

    svc.http.get('/studio/engine-env', (_req, reply) => {
      sendJson(reply, engineEnvStatus())
    })

    svc.http.post('/studio/engine-env/setup', (_req, reply) => {
      const status = engineEnvStatus()
      if (status.state === 'installing') {
        sendJson(reply, status)
        return
      }
      if (status.state === 'installed') {
        sendJson(reply, status)
        return
      }
      // 不 await：装一发是分钟级（~3GB 下载），先回 installing 态，进度走 GET 轮询。
      sendJson(reply, { ...status, state: 'installing' })
      void runEngineSetup().then((final) => {
        if (final.state === 'installed') {
          recoverEngineAfterSetup(svc.engineLink)
        }
      })
    })
  },
}