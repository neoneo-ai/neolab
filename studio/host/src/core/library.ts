/**
 * 素材库列表：Python 参照实现 `library.py` 的逐条移植（产物与上传素材的目录清单）。
 */
import fs from 'node:fs'
import path from 'node:path'
import * as fsutil from './fsutil.ts'
import * as paths from './paths.ts'

export const ARTIFACT_EXT = new Set(['.png', '.jpg', '.jpeg', '.webp', '.mp4', '.mov', '.json'])
export const UPLOAD_EXT = new Set(['.png', '.jpg', '.jpeg', '.webp', '.bmp', '.mp4', '.mov',
  '.webm', '.wav', '.mp3', '.m4a', '.flac'])

export interface ListingItem {
  name: string
  size: number
  modified: number
  ext: string
}

function listing(root: string, allowed: Set<string>, limit: number): ListingItem[] {
  let stat: fs.Stats
  try {
    stat = fs.statSync(root)
  } catch {
    return []
  }
  if (!stat.isDirectory()) return []
  const items: ListingItem[] = []
  for (const name of fs.readdirSync(root)) {
    const p = path.join(root, name)
    let st: fs.Stats
    try {
      st = fs.statSync(p)
    } catch {
      continue
    }
    if (!st.isFile()) continue
    const ext = path.extname(name).toLowerCase()
    if (!allowed.has(ext)) continue
    items.push({
      name,
      size: st.size,
      modified: fsutil.mtimeSeconds(st),
      ext,
    })
  }
  // 参照实现按 modified 降序（stable sort：同秒的保持枚举序）
  items.sort((a, b) => b.modified - a.modified)
  return items.slice(0, Math.max(0, limit))
}

export function outputs(limit = 60): ListingItem[] {
  return listing(paths.outRoot(), ARTIFACT_EXT, limit)
}

/** 输入目录清单：上传落点 + 素材方块的挑选来源。 */
export function inputs(limit = 60): ListingItem[] {
  return listing(paths.inputRoot(), UPLOAD_EXT, limit)
}

/** 旧名：上传清单 = 输入目录清单。 */
export function uploads(limit = 60): ListingItem[] {
  return inputs(limit)
}

/** 上传序号：按现有文件名的序号前缀顺延，同名不覆盖。 */
export function nextUploadSeq(): number {
  const root = paths.inputRoot()
  let highest = 0
  try {
    if (fs.statSync(root).isDirectory()) {
      for (const name of fs.readdirSync(root)) {
        const head = name.split('-', 1)[0] as string
        if (/^\d+$/.test(head)) highest = Math.max(highest, parseInt(head, 10))
      }
    }
  } catch {
    /* 根不在：从 1 起 */
  }
  return highest + 1
}

export function freshDirMarker(): number {
  return Date.now() / 1000
}