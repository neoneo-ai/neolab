/**
 * @ 提及素材：独立模块 —— 后续逻辑（视频参考图位、更多本地文件来源等）都在这儿长，
 * 循环与路由保持薄壳。
 *
 * 来源口径：本机磁盘根（gallery / output / input / 自定义挂载）；云端不算本机，
 * text 档不进拾取器（提及的是真实文件，不是文本内容）。
 * id 解析走 `media.resolveId`：认不出 / 不存在显式拒，与素材路由同码。
 */
import fs from 'node:fs'
import path from 'node:path'
import * as media from '../media.ts'

/** 一发运行最多带几枚 @ 提及素材：超限显式拒（不静默丢）。 */
export const MENTION_RUN_MAX = 12

/** 一枚提及的明账行：id · 名称 · 类型 · 真文件路径。 */
export interface MentionRow {
  id: string
  name: string
  kind: string
  path: string
}

export interface MentionFailure {
  code: string
  message: string
  status: number
}

/** 解析 + 去重 id 表；非数组 / 全空当没有提及。 */
export function mentionIdsOf(raw: unknown): string[] {
  return (Array.isArray(raw) ? raw : [])
    .map((item) => String(item ?? '').trim())
    .filter(Boolean)
    .filter((item, index, all) => all.indexOf(item) === index)
}

/** 桌面端系统对话框回的那种绝对本地路径：盘符或根斜杠开头。 */
function isLocalPath(raw: string): boolean {
  return /^[A-Za-z]:[\\/]/.test(raw) || raw.startsWith('/') || raw.startsWith('\\\\')
}

/** 逐枚解析成真文件；第一枚失败整份显式回（不给半份名单）。
 *  素材坐标走 `media.resolveId`；坐标认不出但已是存在的绝对本地路径就照收
 *  —— 引擎吃磁盘路径，桌面端系统对话框挑的就是这种。 */
export function resolveMentions(raw: unknown): { rows: MentionRow[]; failure: MentionFailure | null } {
  const ids = mentionIdsOf(raw)
  if (ids.length > MENTION_RUN_MAX) {
    return {
      rows: [],
      failure: {
        code: 'agent_mentions_too_many',
        message: `@ 提及素材一发最多 ${MENTION_RUN_MAX} 枚`,
        status: 400,
      },
    }
  }
  const rows: MentionRow[] = []
  for (const id of ids) {
    const resolved = media.resolveId(id)
    if (resolved.ok) {
      rows.push({
        id,
        name: path.basename(resolved.target),
        kind: media.kindOf(path.extname(resolved.target)),
        path: resolved.target,
      })
      continue
    }
    if (isLocalPath(id) && fs.existsSync(id)) {
      rows.push({
        id,
        name: path.basename(id),
        kind: media.kindOf(path.extname(id)),
        path: id,
      })
      continue
    }
    return { rows: [], failure: { code: resolved.code, message: resolved.message, status: resolved.status } }
  }
  return { rows, failure: null }
}

/** 系统位明账：一条一行，id · 名称 · 类型 · 路径。 */
export function mentionLedgerLines(rows: MentionRow[]): string[] {
  return rows.map((row) => `- ${row.id} · ${row.name} · ${row.kind} · ${row.path}`)
}