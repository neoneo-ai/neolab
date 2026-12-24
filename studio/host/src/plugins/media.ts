/**
 * 素材库路由：kind / roots / dirs（读+挂摘）/ tree / list / asset / provenance /
 * share-package / import-package / delete / take。
 * 参照实现 media.py 的 routes 表。错误面是扁平形状（success/code/error）。
 *
 * 云端腿的网络取件批次 5 才接：现在按「缓存为准」语义走（cloud.ts 的桩），
 * 有缓存与参照逐位一致，没缓存显式 cloud_offline / cloud_download_failed。
 */
import fs from 'node:fs'
import path from 'node:path'
import type { Context } from '@deepseek-ai/cordis'
import type { FastifyReply, FastifyRequest } from 'fastify'
import { studioOf } from '../kernel/seam.ts'
import { rawText, sendFile, sendJson } from '../kernel/http.ts'
import * as cloud from '../core/cloud.ts'
import * as files from '../core/files.ts'
import * as fsutil from '../core/fsutil.ts'
import { strictInt } from '../core/fsutil.ts'
import * as mediaDirs from '../core/media_dirs.ts'
import * as paths from '../core/paths.ts'
import * as preview from '../core/preview.ts'
import * as provenance from '../core/provenance.ts'
import * as share from '../core/share-package.ts'
import * as uploads from '../core/uploads.ts'
import {
  KIND_KEYS, KIND_MAX_ITEMS, KIND_TAB_ROOTS, LIST_LIMIT_MAX, MODES, ROOTS, ROOT_LABELS,
  THUMB_SIZE, THUMB_SIZE_MAX, TEXT_BYTES_MAX,   assetRow, cloudItemCached, kindRow, kindScan,
  listDir, makeThumb, materialRootCards, parseId, resolveId, rootDirStrict,
  splitCloud, thumbOk, tree, withUrls,
} from '../core/media.ts'

type Query = Record<string, unknown>

function fail(reply: FastifyReply, text: string, status = 400, code = 'media_bad_request'): void {
  sendJson(reply, { success: false, code, error: text }, status)
}

function q(req: FastifyRequest): Query {
  return (req.query ?? {}) as Query
}

function isDir(p: string): boolean {
  try {
    return fs.statSync(p).isDirectory()
  } catch {
    return false
  }
}

/** 云端 / 文件层错误 → 响应（状态码在 cloud.errorShape 里定一次）。 */
function respondError(reply: FastifyReply, exc: unknown): void {
  const shape = cloud.errorShape(exc)
  sendJson(reply, shape.payload, shape.status)
}

function jsonReply(reply: FastifyReply, payload: Record<string, unknown>): void {
  sendJson(reply, { success: true, ...payload })
}

/** JPEG 出图：内容类型钉死 image/jpeg + no-store（与参照实现 `_jpeg` 逐字一致）。 */
function jpegReply(reply: FastifyReply, target: string): void {
  sendFile(reply, target, 'image/jpeg')
}

/** 原文件出图：media_type 表内才给，表外显式拒（与参照实现 `_serve` 一致）。 */
function fileReply(reply: FastifyReply, target: string): void {
  try {
    sendFile(reply, target, files.mediaType(target))
  } catch (exc) {
    if (exc instanceof files.FileError) return fail(reply, exc.message, 400, exc.code)
    throw exc
  }
}

/** 云端素材取文件（云端为准）：thumb 取云端缩略图、file 下载原文件、text 吃索引正文。 */
async function cloudAssetLeg(rel: string, mode: string, reply: FastifyReply): Promise<void> {
  const [name, filename] = splitCloud(rel)
  if (!name) {
    fail(reply, '云端坐标要指到 cloud/<目录>/<文件名>', 400, 'media_id_invalid')
    return
  }
  try {
    if (mode === 'text') {
      const data = await cloud.dirIndex(name)
      jsonReply(reply, { id: `cloud/${rel}`, text: cloud.itemTextIn(data, name, filename) })
      return
    }
    if (mode === 'thumb') {
      const data = await cloud.dirIndex(name)
      const item = cloud.itemsOf(data).find((i) => String(i.filename ?? '') === filename)
      if (!item) {
        fail(reply, `云端目录索引里没有这一条：${rel}`, 404, 'cloud_item_unknown')
        return
      }
      const thumbRel = String(item.thumbnail ?? '')
      if (!thumbRel) {
        fail(reply, '这一条云端素材没有缩略图，改走 mode=file', 404, 'media_thumb_unavailable')
        return
      }
      jpegReply(reply, await cloud.ensureThumb(thumbRel, String(data.rev ?? '')))
      return
    }
    if (mode === 'preview') {
      // 预览小片是发布侧压好的那一片：按需下载，本机不重压。
      let [item, rev] = cloudItemCached(name, filename)
      if (!item) {
        const data = await cloud.dirIndex(name)
        item = cloud.itemsOf(data).find((i) => String(i.filename ?? '') === filename) ?? null
        rev = String(data.rev ?? '')
      }
      if (!item) {
        fail(reply, `云端目录索引里没有这一条：${rel}`, 404, 'cloud_item_unknown')
        return
      }
      const previewRel = String(item.preview ?? '')
      if (!previewRel) {
        fail(reply, '这一条云端素材没有预览小片（发布侧没压过），改走 mode=file', 404, 'media_preview_unavailable')
        return
      }
      fileReply(reply, await cloud.ensurePreview(previewRel, rev))
      return
    }
    if (mode === 'cover') {
      fail(reply, '云端行的静封面走 mode=thumb（发布侧生成好的那张缩略图）', 400, 'media_cover_mode_unsupported')
      return
    }
    fileReply(reply, await cloud.ensureFile(name, filename))
  } catch (exc) {
    respondError(reply, exc)
  }
}

/** 云端素材取本机缓存那一份（缓存为准）：不联网、不下载。 */
async function cloudLocalLeg(rel: string, mode: string, size: number, reply: FastifyReply, token: string): Promise<void> {
  const [name, filename] = splitCloud(rel)
  if (!name) {
    fail(reply, '云端坐标要指到 cloud/<目录>/<文件名>', 400, 'media_id_invalid')
    return
  }
  if (mode === 'preview') {
    const [item, rev] = cloudItemCached(name, filename)
    const previewRel = String((item ?? {}).preview ?? '')
    const hit = previewRel ? cloud.cachedPreview(previewRel, rev) : null
    if (hit === null) {
      fail(reply, `这一条本机没缓存预览：${rel}（联网进它的目录看一眼就会落盘）`, 404, 'media_cloud_not_cached')
      return
    }
    fileReply(reply, hit)
    return
  }
  if (mode === 'cover') {
    fail(reply, '云端行的静封面走 mode=thumb（发布侧生成好的那张缩略图）', 400, 'media_cover_mode_unsupported')
    return
  }
  const cached = cloud.cachedFile(name, filename)
  if (cached === null) {
    fail(reply, `这一条本机没缓存：${rel}（联网进它的目录看一眼就会落盘）`, 404, 'media_cloud_not_cached')
    return
  }
  if (mode === 'text') {
    const ext = path.extname(cached).toLowerCase()
    if (!fsutil.TEXT_EXT.has(ext)) {
      fail(reply, '这一类素材不是文本', 400, 'media_text_type_unsupported')
      return
    }
    jsonReply(reply, { id: `cloud/${rel}`, text: fs.readFileSync(cached, 'utf8') })
    return
  }
  if (mode === 'thumb') {
    const ext = path.extname(cached).toLowerCase()
    if (!thumbOk(ext)) {
      fail(reply, `这一类素材出不了缩略图：${ext || '(无扩展名)'}，改走 mode=file`, 404, 'media_thumb_unavailable')
      return
    }
    try {
      jpegReply(reply, await makeThumb('cloud', cached, `cloud/${rel}`, Math.max(32, Math.min(size || THUMB_SIZE, THUMB_SIZE_MAX))))
    } catch (exc) {
      console.warn(`[media] cloud local thumb failed ${rel}: ${String(exc)}`)
      fail(reply, `缩略图生成失败：${exc instanceof Error ? exc.constructor.name : 'Error'}: ${String(exc)}`, 500, 'media_thumb_failed')
    }
    return
  }
  fileReply(reply, cached)
}

/** 云端取用：下载原文件进缓存，再复制进输入根，交回与本地取用逐位一致的那一行。 */
async function cloudTakeLeg(rel: string, reply: FastifyReply, token: string): Promise<void> {
  const [name, filename] = splitCloud(rel)
  if (!name) {
    fail(reply, '云端坐标要指到 cloud/<目录>/<文件名>', 400, 'media_id_invalid')
    return
  }
  try {
    const target = await cloud.ensureFile(name, filename)
    const ext = path.extname(target).toLowerCase()
    if (!uploads.ALLOWED_EXT.has(ext)) {
      fail(reply, `引擎不收这一类素材：${ext || '(无扩展名)'}`, 400, 'media_copy_type_unsupported')
      return
    }
    const [stem, safeExt] = fsutil.dropName(path.basename(target))
    const dest = fsutil.uniquePath(paths.inputRoot(), stem, safeExt)
    fs.copyFileSync(target, dest)
    sendJson(reply, { success: true, ...(await assetRow('input', dest, token)) }, 201)
  } catch (exc) {
    respondError(reply, exc)
  }
}

function bodyJson(req: FastifyRequest): Record<string, unknown> | null {
  try {
    const data: unknown = JSON.parse(rawText(req))
    return data !== null && typeof data === 'object' && !Array.isArray(data) ? data as Record<string, unknown> : {}
  } catch {
    return null
  }
}

export const mediaPlugin = {
  name: 'studio-media',
  inject: ['studio'],
  apply(ctx: Context): void {
    const svc = studioOf(ctx)
    const token = (): string => svc.token

    // 全库归类视图（虚拟维度）：kind 空只回计数，给了 kind 连条目一起回（分页）。
    svc.http.get('/studio/media/kind', async (req, reply) => {
      const query = q(req)
      const tab = String(query.tab ?? 'material')
      if (!(tab in KIND_TAB_ROOTS)) {
        fail(reply, `tab 只认 ${Object.keys(KIND_TAB_ROOTS).join(' / ')}`, 400, 'media_tab_invalid')
        return
      }
      const kind = String(query.kind ?? '')
      if (kind && !(KIND_KEYS as readonly string[]).includes(kind)) {
        fail(reply, `kind 只认 ${KIND_KEYS.join(' / ')}`, 400, 'media_kind_invalid')
        return
      }
      const limitRaw = strictInt(query.limit ?? '60')
      const offsetRaw = strictInt(query.offset ?? '0')
      if (limitRaw === null || offsetRaw === null) {
        fail(reply, 'limit / offset 必须是整数', 400, 'media_paging_invalid')
        return
      }
      const { counts, items, scanned } = await kindScan(tab, kind, token())
      if (!kind) {
        sendJson(reply, {
          success: true, tab, kind: '', counts,
          total: 0, offset: 0, limit: 0, items: [], truncated: false, capped: false,
        })
        return
      }
      const limit = Math.max(0, Math.min(limitRaw, LIST_LIMIT_MAX))
      const offset = Math.max(0, offsetRaw)
      sendJson(reply, {
        success: true, tab, kind, counts,
        total: items.length, offset, limit,
        items: items.slice(offset, offset + limit),
        truncated: offset + limit < items.length,
        capped: scanned > KIND_MAX_ITEMS,
      })
    })

    // 单行元数据（含 token 化直链）：chip / 浮层按 id 认行用 —— id 已知，缺的只是
    // 直链与排版位；翻整棵根目录找一行是浪费（前端不拼 token 化址）。
    svc.http.get('/studio/media/row', async (req, reply) => {
      const query = q(req)
      const id = String(query.id ?? '')
      const parsed = parseId(id)
      if (parsed === null) {
        fail(reply, `id 形状不认识：${id}`, 400, 'media_id_invalid')
        return
      }
      const [rootId, rel] = parsed
      try {
        if (rootId === 'cloud') {
          sendJson(reply, await kindRow('cloud', { name: rel }, token()))
          return
        }
        // 本地根：assetRow 吃绝对路径（kindScan 同口径），resolveId 认坐标并挡越界
        const resolved = resolveId(id)
        if (!resolved.ok) {
          fail(reply, resolved.message, resolved.status, resolved.code)
          return
        }
        sendJson(reply, await assetRow(resolved.rootId, resolved.target, token()))
      } catch (exc) {
        respondError(reply, exc)
      }
    })

    // 固定四棵根 + 自定义根的落点与在不在。
    svc.http.get('/studio/media/roots', (_req, reply) => {
      const cloudReady = Boolean(cloud.cloudStatusPayload().index_cached)
      const roots = Object.entries(ROOTS).map(([rid, getter]) => ({
        id: rid,
        label: ROOT_LABELS[rid] as string,
        path: getter(),
        exists: rid === 'cloud' ? cloudReady : isDir(getter()),
      }))
      sendJson(reply, { success: true, roots: [...roots, ...mediaDirs.dirsPayload()] })
    })

    svc.http.get('/studio/media/dirs', (_req, reply) => {
      sendJson(reply, { success: true, dirs: mediaDirs.dirsPayload(), max: mediaDirs.DIRS_MAX })
    })

    // 挂 / 摘一条自定义目录：摘掉只摘配置，目录里是用户自己的文件。
    svc.http.post('/studio/media/dirs', (req, reply) => {
      const body = bodyJson(req)
      if (body === null) {
        fail(reply, '请求体不是 JSON', 400, 'media_body_invalid')
        return
      }
      const action = String(body.action ?? '').trim().toLowerCase()
      if (action !== 'add' && action !== 'remove') {
        fail(reply, `action 只认 add / remove：${action || '(空)'}`, 400, 'media_dir_action_invalid')
        return
      }
      const raw = String(body.path ?? '')
      if (action === 'add') {
        const [entry, error] = mediaDirs.addDir(raw)
        if (error) {
          fail(reply, error, 400, 'media_dir_add_failed')
          return
        }
        sendJson(reply, { success: true, dir: entry, added: true, dirs: mediaDirs.dirsPayload() })
        return
      }
      const [removed, error] = mediaDirs.removeDir(raw)
      if (error) {
        fail(reply, error, 404, 'media_dir_remove_failed')
        return
      }
      sendJson(reply, { success: true, removed, added: false, dirs: mediaDirs.dirsPayload() })
    })

    // 目录树：只给目录，深度封顶。id 认根，也认根内任一目录。
    svc.http.get('/studio/media/tree', async (req, reply) => {
      const query = q(req)
      const parsed = parseId(query.id ?? 'gallery')
      if (parsed === null) {
        fail(reply, 'id 形状不认识：要 gallery / output / input / d-… 打头', 400, 'media_id_invalid')
        return
      }
      const [rootId, rel] = parsed
      if (rootId === 'cloud') {
        // 云端只有一层目录，树由主索引给（本地缓存的目录树不是云端的形状）。
        try {
          const index = await cloud.mainIndex()
          sendJson(reply, {
            success: true,
            path: cloud.cloudDir(),
            id: 'cloud',
            name: 'cloud',
            dirs: cloud.dirsOf(index).map((name) => ({ id: `cloud/${name}`, name, dirs: [] })),
          })
        } catch (exc) {
          respondError(reply, exc)
        }
        return
      }
      let root: string
      try {
        root = rootDirStrict(rootId)
      } catch (exc) {
        if (exc instanceof files.FileError) {
          fail(reply, exc.message, 404, exc.code)
          return
        }
        throw exc
      }
      const depthRaw = strictInt(query.depth ?? '2')
      if (depthRaw === null) {
        fail(reply, 'depth 必须是整数', 400, 'media_depth_invalid')
        return
      }
      const depth = Math.max(0, Math.min(depthRaw, 4))
      const base = path.join(root, rel)
      if (!isDir(base)) {
        fail(reply, `目录不存在：${String(query.id ?? 'gallery')}`, 404, 'dir_not_found')
        return
      }
      sendJson(reply, { success: true, path: base, ...tree(base, root, rootId, depth) })
    })

    // 一层清单：目录在前（带封面与计数）、文件按修改时间倒序，支持 kind 过滤与分页。
    svc.http.get('/studio/media/list', async (req, reply) => {
      const query = q(req)
      const parsed = parseId(query.id ?? 'gallery')
      if (parsed === null) {
        fail(reply, 'id 形状不认识：要 gallery/… | output/… | input/… | d-…/… 打头', 400, 'media_id_invalid')
        return
      }
      const [rootId, rel] = parsed
      const limitRaw = strictInt(query.limit ?? '60')
      const offsetRaw = strictInt(query.offset ?? '0')
      if (limitRaw === null || offsetRaw === null) {
        fail(reply, 'limit / offset 必须是整数', 400, 'media_paging_invalid')
        return
      }
      const limit = limitRaw
      const offset = offsetRaw
      if (rootId === 'cloud') {
        try {
          const payload = !rel
            ? cloud.rootDirsPayload(await cloud.mainIndex(), token())
            : cloud.listCloud(rel, await cloud.dirIndex(rel), limit, offset, String(query.kind ?? ''))
          sendJson(reply, { success: true, ...withUrls(payload, token()) })
        } catch (exc) {
          respondError(reply, exc)
        }
        return
      }
      let root: string
      try {
        root = rootDirStrict(rootId)
      } catch (exc) {
        if (exc instanceof files.FileError) {
          fail(reply, exc.message, 404, exc.code)
          return
        }
        throw exc
      }
      let payload: Record<string, unknown>
      try {
        payload = await listDir(root, rootId, rel, limit, offset, String(query.kind ?? ''))
      } catch (exc) {
        if (exc instanceof files.FileError) {
          const status = exc.code === 'dir_not_found' ? 404 : exc.code === 'path_forbidden' ? 403 : 400
          fail(reply, exc.message, status, exc.code)
          return
        }
        throw exc
      }
      const cards = await materialRootCards(rootId, rel, token())
      if (cards.length) {
        // 合并根层（M9f）：云端 / 输入两张跨根卡铺在目录卡之前。
        // 卡进 `dirs` 不进 `items` —— `total` 是文件数，掺进卡数前端接页游标就会多跑空页。
        payload.dirs = [...cards, ...(payload.dirs as unknown[])]
        payload.virtual = cards.length
      }
      sendJson(reply, { success: true, ...withUrls(payload, token()) })
    })

    // 取一条素材的唯一入口：mode 必填（thumb / file / text / preview / cover）。
    svc.http.get('/studio/media/asset', async (req, reply) => {
      const query = q(req)
      const mode = String(query.mode ?? '')
      if (!(MODES as readonly string[]).includes(mode)) {
        fail(reply, `mode 必填，只认 ${MODES.join(' / ')}`, 400, 'media_mode_required')
        return
      }
      const sizeRaw = strictInt(query.w ?? String(THUMB_SIZE))
      const size = sizeRaw === null ? THUMB_SIZE : sizeRaw
      if (String(query.root ?? '') === 'cloud' && query.thumb) {
        // 按云端缩略图路径出图（目录卡封面走这一条：它没有 cloud/… 坐标）。
        try {
          jpegReply(reply, await cloud.ensureThumb(String(query.thumb ?? ''), String(query.rev ?? '')))
        } catch (exc) {
          respondError(reply, exc)
        }
        return
      }
      const cloudParsed = parseId(query.id ?? '')
      if (cloudParsed !== null && cloudParsed[0] === 'cloud') {
        // local=1：只吃本机缓存那份（归类视图的云端条目、离线回落）。不联网，缺了就显式说。
        if (['1', 'true', 'yes'].includes(String(query.local ?? ''))) {
          await cloudLocalLeg(cloudParsed[1], mode, size, reply, token())
        } else {
          await cloudAssetLeg(cloudParsed[1], mode, reply)
        }
        return
      }
      const resolved = resolveId(query.id ?? '')
      if (!resolved.ok) {
        fail(reply, resolved.message, resolved.status, resolved.code)
        return
      }
      const { rootId, rel, target } = resolved
      const ext = path.extname(target).toLowerCase()
      if (mode === 'thumb') {
        if (!thumbOk(ext)) {
          fail(reply, `这一类素材出不了缩略图：${ext || '(无扩展名)'}，改走 mode=file`, 404, 'media_thumb_unavailable')
          return
        }
        try {
          jpegReply(reply, await makeThumb(rootId, target, rel, Math.max(32, Math.min(size, THUMB_SIZE_MAX))))
        } catch (exc) {
          console.warn(`[media] thumbnail failed ${path.basename(target)}: ${String(exc)}`)
          fail(reply, `缩略图生成失败：${exc instanceof Error ? exc.constructor.name : 'Error'}: ${String(exc)}`, 500, 'media_thumb_failed')
        }
        return
      }
      if (mode === 'text') {
        if (!fsutil.TEXT_EXT.has(ext)) {
          fail(reply, '这一类素材不是文本', 400, 'media_text_type_unsupported')
          return
        }
        if (fs.statSync(target).size > TEXT_BYTES_MAX) {
          fail(reply, `文本超过 ${TEXT_BYTES_MAX / 1024}KB 上限`, 413, 'media_text_too_large')
          return
        }
        sendJson(reply, { success: true, id: `${rootId}/${rel}`, text: fs.readFileSync(target, 'utf8') })
        return
      }
      if (mode === 'preview' || mode === 'cover') {
        if (!fsutil.VIDEO_EXT.has(ext)) {
          fail(reply, `预览与首帧封面只认视频：${ext || '(无扩展名)'}`, 400, 'media_preview_type_unsupported')
          return
        }
        try {
          const cached = await preview.generate(mode, rootId, target, rel)
          sendFile(reply, cached, mode === 'preview' ? 'video/mp4' : 'image/jpeg')
        } catch (exc) {
          if (exc instanceof preview.PreviewError) {
            console.warn(`[media] ${mode} failed ${path.basename(target)}: ${exc.message}`)
            fail(reply, exc.message, exc.code === 'preview_unavailable' ? 404 : 500, exc.code)
            return
          }
          throw exc
        }
        return
      }
      fileReply(reply, target)
    })

    // 故事板尾帧链锚点（P3）：成片名 → 尾帧 png（ffmpeg 单帧，缓存与 preview/cover 同政策）。
    // 续接行的上一行续接记录缺失 / 被逐出时，尾帧当下一行的 first_frame —— 引擎只吃磁盘
    // 路径，路由把磁盘路径与媒体坐标一起交回（坐标随画布落盘，换机器按根表归一）。
    svc.http.post('/studio/media/tail-frame', async (req, reply) => {
      let body: Record<string, unknown> = {}
      try {
        const data: unknown = JSON.parse(rawText(req as never))
        if (data !== null && typeof data === 'object' && !Array.isArray(data)) body = data as Record<string, unknown>
      } catch { /* 坏体按缺 name 走 */ }
      const name = String(body.name ?? '').trim()
      if (!name) {
        fail(reply, 'name 必填（成片坐标，如 output/<名>）', 400, 'media_name_required')
        return
      }
      const resolved = resolveId(name)
      if (!resolved.ok) {
        fail(reply, resolved.message, resolved.status, resolved.code)
        return
      }
      const { rootId, rel, target } = resolved
      const ext = path.extname(target).toLowerCase()
      if (!fsutil.VIDEO_EXT.has(ext)) {
        fail(reply, `尾帧只认视频：${ext || '(无扩展名)'}`, 400, 'media_tailframe_type_unsupported')
        return
      }
      try {
        const cached = await preview.makeTailFrame(rootId, target, rel)
        sendJson(reply, { success: true, name, id: `${rootId}/${preview.TAILFRAME_DIRNAME}/${path.basename(cached)}` })
      } catch (exc) {
        if (exc instanceof preview.PreviewError) {
          console.warn(`[media] tail-frame failed ${path.basename(target)}: ${exc.message}`)
          fail(reply, exc.message, exc.code === 'preview_unavailable' ? 404 : 500, exc.code)
          return
        }
        throw exc
      }
    })

    // 产物出处：读产物内嵌的 request（PNG 文本 chunk / MP4 moov/udta 的 uuid box）——
    // 结果卡「复用参数 / 查看 request」的读侧。产物旁的 sidecar `.json` 已退役。
    svc.http.get('/studio/media/provenance', async (req, reply) => {
      const id = q(req).id ?? ''
      const parsed = parseId(id)
      if (parsed !== null && parsed[0] === 'cloud') {
        fail(reply, '云端产物没有本地出处可读：先把那一份取到本机', 403, 'media_root_readonly')
        return
      }
      const resolved = resolveId(id)
      if (!resolved.ok) {
        fail(reply, resolved.message, resolved.status, resolved.code)
        return
      }
      const ext = path.extname(resolved.target).toLowerCase()
      if (!provenance.SUPPORTED_EXTS.has(ext)) {
        fail(reply, `出处只认内嵌过元数据的产物（.png / .mp4 / .mov / .m4v）：${ext || '(无扩展名)'}`, 400, 'media_provenance_type_unsupported')
        return
      }
      const env = await provenance.readProvenance(resolved.target)
      if (env === null) {
        fail(reply, `产物没有可读出的出处（未内嵌或载体读不回）：${resolved.rel}`, 404, 'provenance_unavailable')
        return
      }
      jsonReply(reply, { id: `${resolved.rootId}/${resolved.rel}`, v: env.v, request: env.request })
    })

    // 分享打包：产物 + 参考素材 + manifest 一个 zip（neolab 导入包，`<名>-neolab.zip`）。
    // 素材收不到的（不在盘上）走 x-package-missing 响应头点名 —— 不装都收进去了。
    // 云端坐标显式拒：本地没落盘，素材无从收起。
    svc.http.get('/studio/media/share-package', async (req, reply) => {
      const id = q(req).id ?? ''
      const parsed = parseId(id)
      if (parsed !== null && parsed[0] === 'cloud') {
        fail(reply, '云端产物不打包：本地没落盘，素材无从收起', 403, 'media_root_readonly')
        return
      }
      const resolved = resolveId(id)
      if (!resolved.ok) {
        fail(reply, resolved.message, resolved.status, resolved.code)
        return
      }
      const ext = path.extname(resolved.target).toLowerCase()
      if (!provenance.SUPPORTED_EXTS.has(ext)) {
        fail(reply, `分享打包只认嵌得住出处的产物（.png / .mp4 / .mov / .m4v）：${ext || '(无扩展名)'}`, 400, 'media_provenance_type_unsupported')
        return
      }
      let built
      try {
        built = await share.buildSharePackage(resolved.target, {
          // 「id 形」素材值（`input/x.png` 这一族）的兜底归一：根表在这一层手里
          resolve: async (value) => {
            const p = parseId(value)
            if (p === null) return null
            const r = resolveId(value)
            return r.ok ? r.target : null
          },
        })
      } catch (exc) {
        if (exc instanceof share.ShareError) {
          fail(reply, exc.message, exc.status, exc.code)
          return
        }
        fail(reply, `分享打包失败：${String(exc)}`, 400, 'share_package_failed')
        return
      }
      if (built.manifest.missing.length) {
        reply.header('x-package-missing',
          encodeURIComponent(built.manifest.missing.map((m) => m.name).join(', ')))
      }
      reply.header('content-type', 'application/zip')
      reply.header('content-disposition',
        `attachment; filename*=UTF-8''${encodeURIComponent(built.filename)}`)
      return reply.send(built.zip)
    })

    // 解包：multipart 的 zip → 素材落输入根 <包名>、产物落产物根（撞名加后缀）、
    // 内嵌出处改写重嵌（素材路径换成新本机路径）。manifest 验 app 标记 —— 不是
    // neolab 分享包显式拒；manifest 用完即弃（契约在产物里）。
    svc.http.post('/studio/media/import-package', async (req, reply) => {
      const ctype = String(req.headers['content-type'] ?? '').toLowerCase()
      if (!ctype.startsWith('multipart/')) {
        fail(reply, '需要 multipart 请求体', 400, 'upload_body_invalid')
        return
      }
      let filename = ''
      let data: Buffer | null = null
      try {
        for await (const part of (req as unknown as { parts(): AsyncIterable<Record<string, unknown>> }).parts()) {
          if (part.type === 'file' && String(part.fieldname ?? '') === 'file') {
            filename = String(part.filename ?? '')
            // toBuffer 内部读 `this._buf` —— 必须挂在 part 对象上调用（engine_proxy 同一发）
            const toBuffer = part.toBuffer as (() => Promise<Buffer>) | undefined
            data = toBuffer ? await toBuffer.call(part) : null
            break
          }
        }
      } catch (exc) {
        fail(reply, `需要 multipart 请求体：${String(exc)}`, 400, 'upload_body_invalid')
        return
      }
      if (!filename) {
        fail(reply, 'multipart 里没有 file 字段', 400, 'upload_file_missing')
        return
      }
      try {
        const report = await share.importSharePackage(data ?? Buffer.alloc(0), filename, {
          input: paths.inputRoot(),
          output: paths.outRoot(),
        })
        jsonReply(reply, { ...report })
      } catch (exc) {
        if (exc instanceof share.ShareError) {
          fail(reply, exc.message, exc.status, exc.code)
          return
        }
        fail(reply, `解包失败：${String(exc)}`, 400, 'share_package_failed')
      }
    })

    // 删一条素材：只删文件，目录留着 —— 三棵根里都是用户自己铺的层级。
    svc.http.post('/studio/media/delete', (req, reply) => {
      const body = bodyJson(req)
      if (body === null) {
        fail(reply, '请求体不是 JSON', 400, 'media_body_invalid')
        return
      }
      const parsed = parseId(body.id ?? '')
      if (parsed !== null && parsed[0] === 'cloud') {
        fail(reply, '云端素材是只读根：本机缓存的那份不删（要腾空间就清缓存目录）', 403, 'media_root_readonly')
        return
      }
      const resolved = resolveId(body.id ?? '')
      if (!resolved.ok) {
        fail(reply, resolved.message, resolved.status, resolved.code)
        return
      }
      try {
        fs.unlinkSync(resolved.target)
      } catch (exc) {
        fail(reply, `删除失败：${String(exc)}`, 500, 'media_delete_failed')
        return
      }
      sendJson(reply, { success: true, id: `${resolved.rootId}/${resolved.rel}`, path: resolved.target })
    })

    // 取用为引擎素材：复制进输入根，交回引擎能直接吃的 path 与全套直链（201）。
    svc.http.post('/studio/media/take', async (req, reply) => {
      const body = bodyJson(req)
      if (body === null) {
        fail(reply, '请求体不是 JSON', 400, 'media_body_invalid')
        return
      }
      const parsed = parseId(body.id ?? '')
      if (parsed !== null && parsed[0] === 'cloud') {
        await cloudTakeLeg(parsed[1], reply, token())
        return
      }
      const resolved = resolveId(body.id ?? '')
      if (!resolved.ok) {
        fail(reply, resolved.message, resolved.status, resolved.code)
        return
      }
      const ext = path.extname(resolved.target).toLowerCase()
      if (!uploads.ALLOWED_EXT.has(ext)) {
        fail(reply, `引擎不收这一类素材：${ext || '(无扩展名)'}`, 400, 'media_copy_type_unsupported')
        return
      }
      const [stem, safeExt] = fsutil.dropName(path.basename(resolved.target))
      const dest = fsutil.uniquePath(paths.inputRoot(), stem, safeExt)
      fs.copyFileSync(resolved.target, dest)
      sendJson(reply, { success: true, ...(await assetRow('input', dest, token())) }, 201)
    })
  },
}