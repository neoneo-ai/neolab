/**
 * 版本更新面路由（2026-12-31 UI 轮（六），host 驱动）：
 *   GET  /studio/update            —— 查最新 release 与本机版本对比（缓存 1 小时；?force=1 破缓存）。
 *   GET  /studio/update/progress   —— 安装包下载进度（内存态；壳的安装编排不在这条里）。
 *   POST /studio/update/install    —— 发下载（不 await 装完；进度走 GET 轮询）。幂等：装中/装好再发回当前态。
 * 安装编排（等应用退出 → 静装 → 重启）由壳的 spawn_update_wrapper 命令做（host 在 job 里，
 * 拉起的壳会被 job 连坐杀掉；壳不在 job 里，拉起的壳存活）。显式失败码上屏，不静默。
 */
import type { Context } from '@deepseek-ai/cordis'
import { studioOf } from '../kernel/seam.ts'
import { sendJson, sendErr } from '../kernel/http.ts'
import { checkUpdate, downloadInstaller, downloadProgress } from '../core/update.ts'

export const updatePlugin = {
  name: 'studio-update',
  inject: ['studio'],
  apply(ctx: Context): void {
    const svc = studioOf(ctx)

    svc.http.get('/studio/update', async (req, reply) => {
      const force = String((req.query as { force?: string } | undefined)?.force ?? '') === '1'
      try {
        sendJson(reply, await checkUpdate(force))
      } catch (exc) {
        const err = exc as { code?: string; message?: string; remedy?: string }
        sendErr(reply, err.code ?? 'update_check_failed', err.message ?? String(exc), 502, { remedy: err.remedy ?? '' })
      }
    })

    svc.http.get('/studio/update/progress', (_req, reply) => {
      sendJson(reply, downloadProgress())
    })

    svc.http.post('/studio/update/install', async (_req, reply) => {
      try {
        const info = await checkUpdate(false)
        if (!info.has_update) {
          sendErr(reply, 'update_not_available', `本机已是最新（${info.current}）`, 409)
          return
        }
        if (!info.asset_url) {
          sendErr(reply, 'update_asset_missing', 'Release 上没有安装包资产（.exe）；手动打开 Release 页下载', 409, { url: info.url })
          return
        }
        // 不 await 装完：下载是几十 MB 级，先回 downloading 态，进度走 GET 轮询。
        sendJson(reply, { started: true, ...downloadProgress() })
        void downloadInstaller(info)
      } catch (exc) {
        const err = exc as { code?: string; message?: string; remedy?: string }
        sendErr(reply, err.code ?? 'update_check_failed', err.message ?? String(exc), 502, { remedy: err.remedy ?? '' })
      }
    })
  },
}