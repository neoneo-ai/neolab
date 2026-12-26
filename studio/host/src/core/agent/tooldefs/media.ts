/**
 * 素材域工具定义块（studio_media_list / studio_media_text / studio_media_take /
 * studio_media_delete / studio_media_upload）：media / files / uploads 缝住这里，
 * 闸与 stripToken 住 ../toolkit.ts —— 注册表（../tools.ts）只挂 MEDIA_TOOLS。
 */
import fs from 'node:fs'
import path from 'node:path'
import * as cloud from '../../cloud.ts'
import * as files from '../../files.ts'
import * as fsutil from '../../fsutil.ts'
import { nextUploadSeq } from '../../library.ts'
import * as media from '../../media.ts'
import * as paths from '../../paths.ts'
import { ALLOWED_EXT, MAX_BYTES as UPLOAD_MAX_BYTES, UploadError, saveUpload } from '../../uploads.ts'
import { AgentToolError, type AgentTool, requireWrites, stripToken } from '../toolkit.ts'

/** 素材 id → (rootId, rel)；形状闸与路由同码。 */
function mediaId(args: Record<string, unknown>): [string, string] {
  const parsed = media.parseId(String(args.id ?? 'gallery'))
  if (parsed === null) {
    throw new AgentToolError('media_id_invalid', 'id 形状不认识：要 gallery/… | output/… | input/… | d-…/… 打头')
  }
  return parsed
}

function paging(args: Record<string, unknown>): [number, number] {
  const limitRaw = fsutil.strictInt(args.limit ?? 60)
  const offsetRaw = fsutil.strictInt(args.offset ?? 0)
  if (limitRaw === null || offsetRaw === null) {
    throw new AgentToolError('media_paging_invalid', 'limit / offset 必须是整数')
  }
  return [limitRaw, offsetRaw]
}

export const MEDIA_TOOLS: AgentTool[] = [
  {
    name: 'studio_media_list',
    description: '素材库列目录 / 列文件：id = 根或根内目录（gallery/… output/… input/… d-…/… cloud/…），limit / offset 分页（与 GET /studio/media/list 同构，剥 token、不带 success 位）。',
    inputSchema: {
      type: 'object',
      properties: {
        id: { type: 'string', description: '根或根内目录 id，缺省 gallery' },
        limit: { type: 'integer', description: '分页条数，缺省 60' },
        offset: { type: 'integer', description: '分页偏移，缺省 0' },
        kind: { type: 'string', description: 'kind 视图过滤（image/video/audio/text），缺省空' },
      },
    },
    resultMaxChars: 8000,
    run: async (svc, args) => {
      const [rootId, rel] = mediaId(args)
      const [limit, offset] = paging(args)
      const kind = String(args.kind ?? '')
      if (rootId === 'cloud') {
        const payload = !rel
          ? cloud.rootDirsPayload(await cloud.mainIndex(), '')
          : cloud.listCloud(rel, await cloud.dirIndex(rel), limit, offset, kind)
        // 直链补全与路由同一步（withUrls 空 token = 不带 neo_token 的 url/src/cover_url）。
        return stripToken(media.withUrls(payload, '')) as Record<string, unknown>
      }
      let root: string
      try {
        root = media.rootDirStrict(rootId)
      } catch (exc) {
        if (exc instanceof files.FileError) throw new AgentToolError(exc.code, exc.message)
        throw exc
      }
      let payload: Record<string, unknown>
      try {
        payload = await media.listDir(root, rootId, rel, limit, offset, kind)
      } catch (exc) {
        if (exc instanceof files.FileError) throw new AgentToolError(exc.code, exc.message)
        throw exc
      }
      const cards = await media.materialRootCards(rootId, rel, '')
      if (cards.length) {
        // 合并根层（M9f）与路由同序：卡进 dirs 不进 items（total 是文件数）。
        payload.dirs = [...cards, ...(payload.dirs as unknown[])]
        payload.virtual = cards.length
      }
      return stripToken(media.withUrls(payload, '')) as Record<string, unknown>
    },
  },
  {
    name: 'studio_media_text',
    description: '取文本素材正文（.txt/.md/.json，256KB 上限）：与 /studio/media/asset?mode=text 同码同限。',
    inputSchema: { type: 'object', properties: { id: { type: 'string', description: '素材 id（根内相对）' } }, required: ['id'] },
    run: async (_svc, args) => {
      const resolved = media.resolveId(args.id)
      if (!resolved.ok) throw new AgentToolError(resolved.code, resolved.message)
      const ext = path.extname(resolved.target).toLowerCase()
      if (!fsutil.TEXT_EXT.has(ext)) throw new AgentToolError('media_text_type_unsupported', '这一类素材不是文本')
      if (fs.statSync(resolved.target).size > media.TEXT_BYTES_MAX) {
        throw new AgentToolError('media_text_too_large', `文本超过 ${media.TEXT_BYTES_MAX / 1024}KB 上限`)
      }
      return { id: `${resolved.rootId}/${resolved.rel}`, text: fs.readFileSync(resolved.target, 'utf8') }
    },
  },
  {
    name: 'studio_media_take',
    description: '取用为引擎素材（写闸；复制进输入根交回 path 与全套直链）：与 POST /studio/media/take 同构；云端取件腿是 reply 耦合的，agent 面只收本地根（显式拒，不静默）。',
    inputSchema: { type: 'object', properties: { id: { type: 'string' } }, required: ['id'] },
    run: async (svc, args) => {
      requireWrites(svc)
      const parsed = media.parseId(String(args.id ?? ''))
      if (parsed === null) throw new AgentToolError('media_id_invalid', 'id 形状不认识')
      if (parsed[0] === 'cloud') {
        throw new AgentToolError('media_cloud_take_unsupported', '云端取件走 UI（取件腿是 reply 耦合的）；agent 面只取本地根')
      }
      const resolved = media.resolveId(args.id)
      if (!resolved.ok) throw new AgentToolError(resolved.code, resolved.message)
      const ext = path.extname(resolved.target).toLowerCase()
      if (!ALLOWED_EXT.has(ext)) {
        throw new AgentToolError('media_copy_type_unsupported', `引擎不收这一类素材：${ext || '(无扩展名)'}`)
      }
      const [stem, safeExt] = fsutil.dropName(path.basename(resolved.target))
      const dest = fsutil.uniquePath(paths.inputRoot(), stem, safeExt)
      fs.copyFileSync(resolved.target, dest)
      return (await media.assetRow('input', dest, '')) as unknown as Record<string, unknown>
    },
    auditDetail: (result) => ({ id: result.id, dest: result.path ?? '' }),
  },
  {
    name: 'studio_media_delete',
    description: '删一条素材（写闸；云端只读根显式拒）：与 POST /studio/media/delete 同构；审计带删除前后在场性。',
    inputSchema: { type: 'object', properties: { id: { type: 'string' } }, required: ['id'] },
    run: async (svc, args) => {
      requireWrites(svc)
      const parsed = media.parseId(String(args.id ?? ''))
      if (parsed !== null && parsed[0] === 'cloud') {
        throw new AgentToolError('media_root_readonly', '云端素材是只读根：本机缓存的那份不删（要腾空间就清缓存目录）')
      }
      const resolved = media.resolveId(args.id)
      if (!resolved.ok) throw new AgentToolError(resolved.code, resolved.message)
      const existedBefore = fs.existsSync(resolved.target)
      try {
        fs.unlinkSync(resolved.target)
      } catch (exc) {
        throw new AgentToolError('media_delete_failed', `删除失败：${String(exc)}`)
      }
      return {
        id: `${resolved.rootId}/${resolved.rel}`,
        path: resolved.target,
        existed_before: existedBefore,
        exists_after: fs.existsSync(resolved.target),
      }
    },
    auditDetail: (result) => ({
      id: result.id, path: result.path,
      existed_before: result.existed_before, exists_after: result.exists_after,
    }),
  },
  {
    name: 'studio_media_upload',
    description: '传素材进输入根（写闸；base64 字节，64MiB 上限与路由同闸）：与 POST /engine/uploads 同落点同序列号。',
    inputSchema: {
      type: 'object',
      properties: {
        filename: { type: 'string', description: '文件名（带扩展名；扩展名白名单同引擎素材表）' },
        data_base64: { type: 'string', description: '文件字节 base64' },
      },
      required: ['filename', 'data_base64'],
    },
    run: async (svc, args) => {
      requireWrites(svc)
      const filename = String(args.filename ?? '')
      const data = Buffer.from(String(args.data_base64 ?? ''), 'base64')
      if (!filename) throw new AgentToolError('upload_file_missing', 'filename 不能为空')
      if (data.length > UPLOAD_MAX_BYTES) {
        throw new AgentToolError('upload_too_large', `上传超过 ${UPLOAD_MAX_BYTES / (1024 * 1024)} MiB 上限`)
      }
      try {
        const saved = saveUpload(paths.inputRoot(), filename, data, nextUploadSeq())
        return (await media.assetRow('input', saved.path as string, '')) as unknown as Record<string, unknown>
      } catch (exc) {
        if (exc instanceof UploadError) throw new AgentToolError(exc.code, exc.message)
        throw exc
      }
    },
    auditDetail: (result, args) => ({
      id: result.id,
      filename: String(args.filename ?? ''),
      base64_chars: String(args.data_base64 ?? '').length,
    }),
  },
]