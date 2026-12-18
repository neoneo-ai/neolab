/**
 * 模型库路由：GET `/studio/models`（含 `?lite=1`）+ GET `/studio/models/gaps`
 * + POST `/studio/models/scan`。参照实现 model_families.py 的对应三条。
 *
 * 引擎数据走 `ctx.studio.engine` 缝：批次 7 的 engine_link 接入前恒 null ——
 * 清单如实给空（engine_ready=false），缺口扫描照扫（吃文件清单不吃引擎），
 * 清签名是纯文件刀（落点候选 Node 侧自行解析，见 core/model_families.ts 头注）。
 */
import type { Context } from '@deepseek-ai/cordis'
import { studioOf } from '../kernel/seam.ts'
import { sendJson } from '../kernel/http.ts'
import {
  clearFamilyCache, invalidateListing, listingCached,
} from '../core/model_families.ts'
import { scan } from '../core/model_catalog.ts'

export const modelsPlugin = {
  name: 'studio-models',
  inject: ['studio'],
  apply(ctx: Context): void {
    const svc = studioOf(ctx)

    svc.http.get('/studio/models', async (req, reply) => {
      const query = (req.query ?? {}) as Record<string, unknown>
      const lite = ['1', 'true', 'yes'].includes(String(query.lite ?? '').toLowerCase())
      sendJson(reply, await listingCached(svc.engine, lite))
    })

    // 缺口清单：引擎侧 catalog × 本机清单。引擎没就绪也回 —— 缺口扫描吃的是文件清单。
    svc.http.get('/studio/models/gaps', async (_req, reply) => {
      const listingPayload = await listingCached(svc.engine, false)
      // 加速依赖合成要 manifest 家族表（default_lora / plato_keys 能力位）；引擎没就绪 = 不合成。
      const manifest = svc.engine === null
        ? null
        : await svc.engine.manifest().catch(() => null) as { families?: Record<string, unknown> } | null
      sendJson(reply, scan(listingPayload, undefined, manifest?.families ?? null))
    })

    svc.http.post('/studio/models/scan', async (req, reply) => {
      // 请求体已在缝层收成原始字符串：坏体照参照实现当空对象吃（不炸这一发）
      const raw = String(req.body ?? '')
      let body: unknown = {}
      if (raw.trim()) {
        try {
          body = JSON.parse(raw)
        } catch {
          body = {}
        }
      }
      const allEntries = body !== null && typeof body === 'object' && !Array.isArray(body)
        && Boolean((body as Record<string, unknown>).all)
      const cleared = clearFamilyCache(null, allEntries)
      if (cleared.code) {
        // 参照实现 _fail 的扁平形状（success/code/error），不是主信封
        sendJson(reply, { success: false, code: cleared.code, error: cleared.message ?? '' }, 409)
        return
      }
      invalidateListing()
      const listingPayload = await listingCached(svc.engine, false)
      sendJson(reply, {
        success: true,
        cleared: cleared.cleared,
        kept: cleared.kept,
        all: allEntries,
        listing: listingPayload,
      })
    })
  },
}