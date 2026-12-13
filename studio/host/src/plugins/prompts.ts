/**
 * 提示词库路由：七条 POST + 一条 GET（cover 直链）。
 * 参照实现 prompts.py 的对应八条。错误面是扁平形状（success/code/error）。
 *
 * 直链一律由 media 层出（token 只有服务端知道）：token 缝批次 6 接 handoff，
 * 在那之前恒空串 —— 回环对端不吃 token 校验（参照实现同口径）。
 */
import type { Context } from '@deepseek-ai/cordis'
import type { FastifyReply } from 'fastify'
import { studioOf } from '../kernel/seam.ts'
import { rawText, sendFile, sendJson } from '../kernel/http.ts'
import * as files from '../core/files.ts'
import * as fsutil from '../core/fsutil.ts'
import * as media from '../core/media.ts'
import {
  LINES_LIMIT_MAX, PREVIEW_MAX_NAMES, RANDOM_MAX, PromptError, coverOf, deletePrompt,
  listPromptEntries, migratePrompts, poolCounts, poolDir, poolOfPrompt,
  promptPreviewTexts, promptsRoot, readPromptText, resolvePromptFile,
  sampleRuntimePrompts, savePrompt, setPromptCover, splitLines,
} from '../core/prompts.ts'

function fail(reply: FastifyReply, text: string, status = 400, code = 'prompts_bad_request'): void {
  sendJson(reply, { success: false, code, error: text }, status)
}

/** 请求体：读不出来返回 null（各路由按自己的码报），不是对象给空对象。 */
function jsonBodyOrNull(req: { body: unknown }): Record<string, unknown> | null {
  try {
    const data: unknown = JSON.parse(rawText(req as never))
    return data !== null && typeof data === 'object' && !Array.isArray(data) ? data as Record<string, unknown> : {}
  } catch {
    return null
  }
}

function strictInt(value: unknown): number | null {
  if (typeof value === 'number') return Number.isFinite(value) ? Math.trunc(value) : null
  if (typeof value === 'boolean') return value ? 1 : 0
  if (typeof value === 'string') {
    const t = value.trim()
    return /^[+-]?\d+$/.test(t) ? parseInt(t, 10) : null
  }
  return null
}

function scanName(value: unknown): string {
  return fsutil.text(value ?? '', 200).replace(/^\/+|\/+$/g, '')
}

export const promptsPlugin = {
  name: 'studio-prompts',
  inject: ['studio'],
  apply(ctx: Context): void {
    const svc = studioOf(ctx)
    // 握手 token 缝：批次 6 接 handoff；直链一律由 media 层出。
    const token = (): string => media.requestToken(svc.token)

    svc.http.post('/studio/prompts/list', (_req, reply) => {
      // 读取前先跑两步迁移：旧平铺与旧索引不会一直躺在根层当「界面看不见的条目」。
      migratePrompts()
      const rows = listPromptEntries(token())
      sendJson(reply, {
        success: true,
        prompts: rows,
        counts: poolCounts(rows),
        prompts_dir: promptsRoot(),
        presets_dir: poolDir('presets'),
        custom_dir: poolDir('custom'),
      })
    })

    svc.http.post('/studio/prompts/previews', (req, reply) => {
      const body = jsonBodyOrNull(req)
      if (body === null) return fail(reply, '请求体不是 JSON', 400, 'prompts_body_invalid')
      const names = (Array.isArray(body.names) ? body.names : [])
        .map((n) => String(n ?? ''))
        .filter((n) => n.trim())
        .slice(0, PREVIEW_MAX_NAMES)
      sendJson(reply, { success: true, previews: promptPreviewTexts(names) })
    })

    svc.http.post('/studio/prompts/load', (req, reply) => {
      const body = jsonBodyOrNull(req)
      if (body === null) return fail(reply, '请求体不是 JSON', 400, 'prompts_body_invalid')
      const name = scanName(body.name)
      if (!name) return fail(reply, 'name 不能为空', 400, 'prompts_name_missing')
      const target = resolvePromptFile(name)
      if (target === null) return fail(reply, `提示词不存在：${name}`, 404, 'prompts_not_found')
      sendJson(reply, {
        success: true,
        name,
        text: readPromptText(name),
        source: poolOfPrompt(target),
        path: target,
      })
    })

    svc.http.post('/studio/prompts/lines', (req, reply) => {
      const body = jsonBodyOrNull(req)
      if (body === null) return fail(reply, '请求体不是 JSON', 400, 'prompts_body_invalid')
      const name = scanName(body.name)
      if (!name) return fail(reply, 'name 不能为空', 400, 'prompts_name_missing')
      const offsetRaw = strictInt(body.offset ?? 0)
      const limitRaw = strictInt(body.limit ?? 200)
      if (offsetRaw === null || limitRaw === null) {
        return fail(reply, 'offset / limit 必须是整数', 400, 'prompts_paging_invalid')
      }
      const offset = Math.max(offsetRaw, 0)
      const limit = Math.min(Math.max(limitRaw, 1), LINES_LIMIT_MAX)
      const query = String(body.query ?? '').trim().toLowerCase()
      const text = readPromptText(name)
      if (text === null) return fail(reply, `提示词不存在：${name}`, 404, 'prompts_not_found')
      // 分段口径在核心层（splitLines），这里只做筛选与分页
      let blocks = splitLines(text)
      if (query) blocks = blocks.filter((block) => block.toLowerCase().includes(query))
      sendJson(reply, {
        success: true,
        name,
        total: blocks.length,
        offset,
        limit,
        texts: blocks.slice(offset, offset + limit),
      })
    })

    svc.http.post('/studio/prompts/random', (req, reply) => {
      // 这一条的坏体照参照实现吞掉当空对象（骰子不该因请求体炸）
      const body = jsonBodyOrNull(req) ?? {}
      const countRaw = strictInt(body.count ?? 1) ?? 1
      const count = Math.max(1, Math.min(countRaw || 1, RANDOM_MAX))
      const kind = String(body.kind ?? '').trim().toLowerCase()
      sendJson(reply, { success: true, texts: sampleRuntimePrompts(count, kind) })
    })

    // 卡片封面直链：缓存口径照搬源端 —— max-age=0 + must-revalidate，
    // 一年期 immutable 会把「重启窗口里那一次失败响应」钉死在 URL 上。
    svc.http.get('/studio/prompts/cover', (req, reply) => {
      const query = (req.query ?? {}) as Record<string, unknown>
      const name = scanName(query.name)
      if (!name) return fail(reply, 'name 不能为空', 400, 'prompts_name_missing')
      const entry = resolvePromptFile(name)
      if (entry === null) return fail(reply, `提示词不存在：${name}`, 404, 'prompts_not_found')
      const cover = coverOf(entry)
      if (cover === null) return fail(reply, '这条提示词没有封面', 404, 'prompts_cover_missing')
      let ctype = 'application/octet-stream'
      try {
        ctype = files.mediaType(cover)
      } catch {
        /* 表外类型照 FileResponse 的缺省走 */
      }
      sendFile(reply, cover, ctype, 'public, max-age=0, must-revalidate')
    })

    svc.http.post('/studio/prompts/set_cover', async (req, reply) => {
      const body = jsonBodyOrNull(req)
      if (body === null) return fail(reply, '请求体不是 JSON', 400, 'prompts_body_invalid')
      const name = scanName(body.name)
      if (!name) return fail(reply, 'name 不能为空', 400, 'prompts_name_missing')
      // 写侧照读侧先跑两步迁移：旧平铺还躺在根层时它是「界面看不见的条目」。
      migratePrompts()
      try {
        const row = await setPromptCover(name, body.filename, body.subfolder)
        sendJson(reply, { success: true, ...row }, 201)
      } catch (exc) {
        if (exc instanceof PromptError) return fail(reply, exc.message, exc.status, exc.code)
        throw exc
      }
    })

    svc.http.post('/studio/prompts/delete', (req, reply) => {
      const body = jsonBodyOrNull(req)
      if (body === null) return fail(reply, '请求体不是 JSON', 400, 'prompts_body_invalid')
      const name = scanName(body.name)
      if (!name) return fail(reply, 'name 不能为空', 400, 'prompts_name_missing')
      migratePrompts() // 同 set_cover：旧平铺先落进 custom/ 才删得动
      try {
        sendJson(reply, { success: true, ...deletePrompt(name) })
      } catch (exc) {
        if (exc instanceof PromptError) return fail(reply, exc.message, exc.status, exc.code)
        throw exc
      }
    })

    svc.http.post('/studio/prompts/save', (req, reply) => {
      const body = jsonBodyOrNull(req)
      if (body === null) return fail(reply, '请求体不是 JSON', 400, 'prompts_body_invalid')
      const name = scanName(body.name)
      const text = String(body.text ?? body.prompt ?? '')
      const source = String(body.source ?? 'custom').trim().toLowerCase()
      migratePrompts()
      try {
        const row = savePrompt(name, text, source)
        sendJson(reply, { success: true, ...row }, 201)
      } catch (exc) {
        if (exc instanceof PromptError) return fail(reply, exc.message, exc.status, exc.code)
        throw exc
      }
    })
  },
}