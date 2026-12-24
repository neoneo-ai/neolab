/**
 * 配方路由：十一条 POST 写侧 + 两条 GET 直链（asset / thumbnail）。
 * 参照实现 recipes.py 的对应十一条，另加自研的一条 from-storyboard（画布故事板 → 配方桥）。
 * 错误面是扁平形状（success/code/error）。
 */
import path from 'node:path'
import type { Context } from '@deepseek-ai/cordis'
import type { FastifyReply } from 'fastify'
import { studioOf } from '../kernel/seam.ts'
import { rawText, sendFile, sendJson } from '../kernel/http.ts'
import * as files from '../core/files.ts'
import * as fsutil from '../core/fsutil.ts'
import * as paths from '../core/paths.ts'
import {
  RecipeError, THUMB_SIZE, addResults, assetPath, copyRecipe, deleteRecipe,
  deleteSample, directorSpec, findRecipeDir, fromStoryboard, listRecipes, loadRecipe,
  makeThumb, saveRecipe, setHero, setSegmentDuration,
} from '../core/recipes.ts'

function fail(reply: FastifyReply, text: string, status = 400, code = 'recipes_bad_request'): void {
  sendJson(reply, { success: false, code, error: text }, status)
}

/** 取 JSON 请求体：读不出来或不是对象都给空对象（写侧一律按缺字段回落处理）。 */
function jsonBody(req: { body: unknown }): Record<string, unknown> {
  try {
    const data: unknown = JSON.parse(rawText(req as never))
    return data !== null && typeof data === 'object' && !Array.isArray(data) ? data as Record<string, unknown> : {}
  } catch {
    return {}
  }
}

export const recipesPlugin = {
  name: 'studio-recipes',
  inject: ['studio'],
  apply(ctx: Context): void {
    const svc = studioOf(ctx)

    svc.http.post('/studio/recipes/list', (_req, reply) => {
      sendJson(reply, { success: true, recipes: listRecipes(), recipes_dir: paths.recipesDir() })
    })

    svc.http.post('/studio/recipes/load', (req, reply) => {
      try {
        sendJson(reply, { success: true, ...loadRecipe(String(jsonBody(req).name ?? '')) })
      } catch (exc) {
        if (exc instanceof RecipeError) return fail(reply, exc.message, 404, 'recipes_not_found')
        throw exc
      }
    })

    svc.http.post('/studio/recipes/save', (req, reply) => {
      try {
        sendJson(reply, { success: true, ...saveRecipe(jsonBody(req)) })
      } catch (exc) {
        if (exc instanceof RecipeError) return fail(reply, exc.message, 400, 'recipes_save_rejected')
        throw exc
      }
    })

    svc.http.post('/studio/recipes/copy', (req, reply) => {
      const body = jsonBody(req)
      try {
        sendJson(reply, { success: true, ...copyRecipe(String(body.name ?? ''), String(body.new_name ?? '')) }, 201)
      } catch (exc) {
        if (exc instanceof RecipeError) return fail(reply, exc.message, 400, 'recipes_copy_rejected')
        throw exc
      }
    })

    svc.http.post('/studio/recipes/delete', (req, reply) => {
      try {
        const name = deleteRecipe(String(jsonBody(req).name ?? ''))
        sendJson(reply, { success: true, name })
      } catch (exc) {
        if (exc instanceof RecipeError) {
          // 预设只读：409 说清楚为什么删不掉（照参照实现的判词）
          const readonly = exc.message.includes('只读')
          return fail(reply, exc.message, readonly ? 409 : 404, readonly ? 'recipes_readonly' : 'recipes_not_found')
        }
        throw exc
      }
    })

    svc.http.post('/studio/recipes/set_hero', (req, reply) => {
      const body = jsonBody(req)
      try {
        sendJson(reply, { success: true, hero: setHero(String(body.name ?? ''), body.file) })
      } catch (exc) {
        if (exc instanceof RecipeError) return fail(reply, exc.message, 400, 'recipes_hero_rejected')
        throw exc
      }
    })

    svc.http.post('/studio/recipes/delete_sample', (req, reply) => {
      const body = jsonBody(req)
      try {
        sendJson(reply, { success: true, file: deleteSample(String(body.name ?? ''), body.file) })
      } catch (exc) {
        if (exc instanceof RecipeError) return fail(reply, exc.message, 400, 'recipes_sample_rejected')
        throw exc
      }
    })

    svc.http.post('/studio/recipes/add_results', (req, reply) => {
      const body = jsonBody(req)
      try {
        const count = addResults(String(body.name ?? ''), body.index, body.results ?? [])
        sendJson(reply, { success: true, index: body.index, results: count })
      } catch (exc) {
        if (exc instanceof RecipeError) return fail(reply, exc.message, 400, 'recipes_results_rejected')
        throw exc
      }
    })

    svc.http.post('/studio/recipes/set_segment_duration', (req, reply) => {
      const body = jsonBody(req)
      try {
        const seconds = setSegmentDuration(String(body.name ?? ''), body.index, body.duration_sec)
        sendJson(reply, { success: true, index: body.index, duration_sec: seconds })
      } catch (exc) {
        if (exc instanceof RecipeError) return fail(reply, exc.message, 400, 'recipes_duration_rejected')
        throw exc
      }
    })

    svc.http.post('/studio/recipes/director_spec', (req, reply) => {
      try {
        sendJson(reply, { success: true, spec: directorSpec(String(jsonBody(req).name ?? '')) })
      } catch (exc) {
        if (exc instanceof RecipeError) return fail(reply, exc.message, 400, 'recipes_spec_rejected')
        throw exc
      }
    })

    // 画布故事板 → 配方：整份镜头表落一条 video_director（行首帧 / 行参考复制进 assets/）。
    svc.http.post('/studio/recipes/from-storyboard', (req, reply) => {
      try {
        sendJson(reply, { success: true, ...fromStoryboard(jsonBody(req)) }, 201)
      } catch (exc) {
        if (exc instanceof RecipeError) return fail(reply, exc.message, 400, 'recipes_save_rejected')
        throw exc
      }
    })

    // 配方资产直链：assets 优先、samples 兜底，dir=samples 时只读示例结果。
    svc.http.get('/studio/recipes/asset', (req, reply) => {
      const query = (req.query ?? {}) as Record<string, unknown>
      const recipeDir = findRecipeDir(query.name)
      if (recipeDir === null) return fail(reply, '配方不存在', 404, 'recipes_not_found')
      const target = assetPath(recipeDir, query.file, String(query.dir ?? ''))
      if (target === null) return fail(reply, '配方资产不存在', 404, 'recipes_asset_missing')
      try {
        sendFile(reply, target, files.mediaType(target))
      } catch (exc) {
        if (exc instanceof files.FileError) return fail(reply, exc.message, 400, exc.code)
        throw exc
      }
    })

    // 配方素材缩略图：只有图片出，缓存键含体积与 mtime。
    svc.http.get('/studio/recipes/thumbnail', async (req, reply) => {
      const query = (req.query ?? {}) as Record<string, unknown>
      const recipeDir = findRecipeDir(query.name)
      if (recipeDir === null) return fail(reply, '配方不存在', 404, 'recipes_not_found')
      const target = assetPath(recipeDir, query.file, String(query.dir ?? ''))
      if (target === null) return fail(reply, '配方资产不存在', 404, 'recipes_asset_missing')
      const ext = path.extname(target).toLowerCase()
      if (!fsutil.IMAGE_EXT.has(ext)) {
        return fail(reply, '这一类素材不出缩略图', 404, 'recipes_thumb_unavailable')
      }
      const sizeText = String(query.size ?? String(THUMB_SIZE)).trim()
      const sizeRaw = /^[+-]?\d+$/.test(sizeText) ? parseInt(sizeText, 10) : THUMB_SIZE
      const size = Math.max(32, Math.min(sizeRaw, 1024))
      try {
        const cached = await makeThumb(target, size)
        sendFile(reply, cached, 'image/jpeg')
      } catch (exc) {
        console.warn(`[recipes] thumbnail failed ${path.basename(target)}: ${String(exc)}`)
        return fail(reply, `缩略图生成失败：${exc instanceof Error ? exc.constructor.name : 'Error'}: ${String(exc)}`, 500, 'recipes_thumb_failed')
      }
    })
  },
}