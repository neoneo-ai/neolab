/**
 * 模型取件 hub 路由：GET `/studio/models/hub/state` + POST
 * settings / start / start_batch / pause / cancel / files。
 * 参照实现 model_hub.py 的 routes 表。错误面是扁平形状（success/code/error）。
 */
import type { Context } from '@deepseek-ai/cordis'
import type { FastifyReply, FastifyRequest } from 'fastify'
import { studioOf } from '../kernel/seam.ts'
import { rawText, sendJson } from '../kernel/http.ts'
import * as fsutil from '../core/fsutil.ts'
import * as paths from '../core/paths.ts'
import {
  HubError, SOURCES, cancelActive, catalogIndex, enrichRepoFiles, loadSettings,
  pauseActive, publicSettings, repoFiles, resolveFamilyGapIds, saveSettings, snapshot,
  startBatch, startDownload, validateRepo,
} from '../core/model_hub.ts'

function hubFail(reply: FastifyReply, exc: unknown): void {
  if (exc instanceof HubError) {
    sendJson(reply, { success: false, code: exc.code, error: exc.message }, exc.status)
    return
  }
  if (exc instanceof fsutil.FsError) {
    sendJson(reply, { success: false, code: exc.code, error: exc.message }, 403)
    return
  }
  // 路由层兜底：异常一律翻成 code，不让它掀翻服务
  sendJson(reply, { success: false, code: 'hub_internal', error: String(exc) }, 500)
}

/** 请求体：空体给空对象；坏 JSON 显式 hub_body_invalid。 */
function hubBody(req: FastifyRequest): Record<string, unknown> {
  const raw = rawText(req)
  if (!raw.trim()) return {}
  let data: unknown
  try {
    data = JSON.parse(raw)
  } catch (exc) {
    throw new HubError('hub_body_invalid', `请求体不是 JSON：${String(exc)}`, 400)
  }
  return data !== null && typeof data === 'object' && !Array.isArray(data) ? data as Record<string, unknown> : {}
}

export const modelHubPlugin = {
  name: 'studio-model-hub',
  inject: ['studio'],
  apply(ctx: Context): void {
    const svc = studioOf(ctx)

    // 取件快照 + 设置：补齐面板每 ~1s 轮这一发（引擎没就绪照样答 —— 取件不吃引擎）。
    svc.http.get('/studio/models/hub/state', (_req, reply) => {
      sendJson(reply, {
        success: true,
        model_root: paths.modelRoot(),
        settings: publicSettings(loadSettings()),
        sources: [...SOURCES],
        ...snapshot(),
      })
    })

    svc.http.post('/studio/models/hub/settings', (req, reply) => {
      try {
        const body = hubBody(req)
        const saved = saveSettings(body)
        sendJson(reply, { success: true, settings: publicSettings(saved) })
      } catch (exc) {
        hubFail(reply, exc)
      }
    })

    svc.http.post('/studio/models/hub/start', async (req, reply) => {
      try {
        const body = hubBody(req)
        const state = await startDownload(body, loadSettings())
        sendJson(reply, { success: true, ...state }, 202)
      } catch (exc) {
        hubFail(reply, exc)
      }
    })

    // 批量取件（向导一键补缺）：整批解析 + 放行 + 磁盘对账都在入队前，任一条被拒整批不动。
    // `family` 入参与 `item_ids` 二选一（与 studio_model_fetch 同语义：item_ids 非空时优先）：
    // 解析共用 resolveFamilyGapIds（单份）；解析为空照工具侧文案显式回 note，不静默。
    svc.http.post('/studio/models/hub/start_batch', async (req, reply) => {
      try {
        const body = hubBody(req)
        const family = String(body.family ?? '').trim().toLowerCase()
        const explicitIds = Array.isArray(body.item_ids) ? body.item_ids.length : 0
        if (family !== '' && explicitIds === 0) {
          const ids = await resolveFamilyGapIds(svc.engine, family)
          if (ids.length === 0) {
            sendJson(reply, {
              success: true, fetched: [],
              note: '没有可入队的缺件（未给 item_ids / family，或该家族缺的条目都无精确源）',
            })
            return
          }
          body.item_ids = ids
        }
        const state = await startBatch(body, loadSettings())
        sendJson(reply, { success: true, ...state }, 202)
      } catch (exc) {
        hubFail(reply, exc)
      }
    })

    svc.http.post('/studio/models/hub/pause', (_req, reply) => {
      const hit = pauseActive()
      sendJson(reply, { success: true, paused: hit, ...snapshot() })
    })

    svc.http.post('/studio/models/hub/cancel', (req, reply) => {
      try {
        const body = hubBody(req)
        const hit = cancelActive(Boolean(body.queue))
        sendJson(reply, { success: true, cancelled: hit, ...snapshot() })
      } catch (exc) {
        hubFail(reply, exc)
      }
    })

    // 整仓浏览条目的文件清单（只列缺口清单里的仓库）：挑一个文件，再点取件。
    svc.http.post('/studio/models/hub/files', async (req, reply) => {
      try {
        const body = hubBody(req)
        const settings = loadSettings()
        const source = String(body.source ?? '') || settings.source
        if (!(SOURCES as readonly string[]).includes(source)) {
          throw new HubError('source_unknown', `未知取件源：${source}`, 400)
        }
        const repo = validateRepo(body.repo)
        if (!catalogIndex().repos.get(source)?.has(repo.toLowerCase())) {
          throw new HubError('repo_not_allowed', `仓库不在缺口清单里，不代为列取：${repo}`, 403)
        }
        const files = await repoFiles(source, repo, settings, Boolean(body.refresh))
        sendJson(reply, {
          success: true, source, repo,
          files: enrichRepoFiles(files.map((f) => ({ ...f, repo }))),
        })
      } catch (exc) {
        hubFail(reply, exc)
      }
    })
  },
}