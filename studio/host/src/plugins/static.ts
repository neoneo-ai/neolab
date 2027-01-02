/**
 * 静态托管：参照实现 service.py `_serve_static` 的忠实移植 ——
 * 路径穿越一律拒、dist 缺失显式 503、无扩展名路径 SPA 回退 index.html、
 * 响应带 no-store（旧 JS 被缓存会与新模块拼成 ES 模块图后链接错误、整页只剩顶栏）。
 *
 * 挂法对齐参照实现：显式路由先匹配（/engine/* 与 /studio/* 各有主），其余落兜底。
 */
import fs from 'node:fs'
import path from 'node:path'
import type { Context } from '@deepseek-ai/cordis'
import type { FastifyReply, FastifyRequest } from 'fastify'
import { studioOf } from '../kernel/seam.ts'
import { sendErr } from '../kernel/http.ts'
import * as paths from '../core/paths.ts'

// 常见资产的内容类型（参照实现吃 Python mimetypes 全表；这里覆盖前端构建产物会出的那些，
// 认不出的一律 application/octet-stream —— 浏览器按嗅探走，不断页）。
const MIME: Record<string, string> = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json',
  '.map': 'application/json',
  '.txt': 'text/plain; charset=utf-8',
  '.md': 'text/markdown; charset=utf-8',
  '.xml': 'application/xml',
  '.csv': 'text/csv',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.gif': 'image/gif',
  '.webp': 'image/webp',
  '.avif': 'image/avif',
  '.ico': 'image/x-icon',
  '.bmp': 'image/bmp',
  '.tif': 'image/tiff',
  '.tiff': 'image/tiff',
  '.woff': 'font/woff',
  '.woff2': 'font/woff2',
  '.ttf': 'font/ttf',
  '.otf': 'font/otf',
  '.eot': 'application/vnd.ms-fontobject',
  '.wasm': 'application/wasm',
  '.mp4': 'video/mp4',
  '.webm': 'video/webm',
  '.mov': 'video/quicktime',
  '.mp3': 'audio/mpeg',
  '.wav': 'audio/wav',
  '.m4a': 'audio/mp4',
  '.pdf': 'application/pdf',
}

function contentType(file: string): string {
  return MIME[path.extname(file).toLowerCase()] || 'application/octet-stream'
}

function statOrNull(p: string): fs.Stats | null {
  try {
    return fs.statSync(p)
  } catch {
    return null
  }
}

function inside(root: string, target: string): boolean {
  if (target === root) return true
  if (target.startsWith(root + path.sep)) return true
  return process.platform === 'win32'
    && target.toLowerCase().startsWith(root.toLowerCase() + path.sep)
}

export const staticPlugin = {
  name: 'studio-static',
  inject: ['studio'],
  apply(ctx: Context): void {
    const svc = studioOf(ctx)

    const serve = (raw: string, reply: FastifyReply): void => {
      const dist = paths.webDist()
      const rel = raw.replace(/^\/+/, '') || 'index.html'
      const root = path.resolve(dist)
      const target = path.resolve(root, rel)
      // 路径穿越（.. / 绝对路径）一律拒；只允许 dist 内的文件。
      if (!inside(root, target)) {
        sendErr(reply, 'path_forbidden', '静态资源路径越界', 403)
        return
      }
      const distStat = statOrNull(dist)
      if (distStat === null || !distStat.isDirectory()) {
        sendErr(reply, 'web_dist_missing', `前端未构建：${dist}（npm --prefix web run build）`, 503)
        return
      }
      let file = target
      const st = statOrNull(target)
      if (st === null || !st.isFile()) {
        // SPA 回退：无扩展名的路径交回 index.html，由前端路由接管。
        const index = path.join(dist, 'index.html')
        const idx = statOrNull(index)
        if (idx === null || !idx.isFile() || path.basename(rel).includes('.')) {
          sendErr(reply, 'not_found', `资源不存在：/${rel}`, 404)
          return
        }
        file = index
      }
      // 流式出盘（sendFile 同口径）：前端 chunk 是 MB 级且全 no-store，每次加载重读，
      // 整文件缓冲进内存纯属给事件循环添堵。
      reply.header('Cache-Control', 'no-store').type(contentType(file)).send(fs.createReadStream(file))
    }

    const decode = (req: FastifyRequest): string | null => {
      const urlPath = (req.url || '/').split('?')[0] || '/'
      try {
        return decodeURIComponent(urlPath)
      } catch {
        return null
      }
    }

    svc.http.get('/', (req, reply) => {
      serve(decode(req) ?? '/', reply)
    })

    // 兜底放最后：/engine/* 与 /studio/* 的显式路由先匹配，其余先问兜底链
    // （姿势包三级前缀等，参照实现把静态伺服挂在 `/` 兜底之前），再落前端。
    // 兜底链不分方法先问一遍：扩展热重载新增的路由（含 POST）挂在兜底分发位上，
    // 非 GET 直接拒会把热路由整条掐死（ext 加载器的热路由兜底本就支持 POST）。
    svc.http.setNotFound((req, reply) => {
      for (const handler of svc.http.fallbacks) {
        if (handler(req, reply)) return
      }
      // 非 GET/HEAD 的不给 SPA（参照实现只挂 web.get）：照 aiohttp 默认回纯文本 404。
      if (req.method !== 'GET' && req.method !== 'HEAD') {
        reply.status(404).type('text/plain').send('404: Not Found')
        return
      }
      const decoded = decode(req)
      if (decoded === null) {
        sendErr(reply, 'not_found', `资源不存在：${req.url || '/'}`, 404)
        return
      }
      serve(decoded, reply)
    })
  },
}