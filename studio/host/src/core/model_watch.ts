/**
 * model_watch.ts —— 模型根加删改监听（清单刷新口径补最后一块）。
 *
 * 现状：hub 取件 / 重扫 / 手动刷新走写侧点名作废（立刻）；自己在磁盘上挪文件
 * 只能等两端 30 秒 TTL。这枚 watcher 补上「挪完立刻看见」：
 * 只认加删改（fs.watch 的 rename 事件 = add / unlink / rename），内容写（change）
 * 忽略——下载连写多文件不炸扫；事件防抖 1.5 秒合并成一次作废。
 * watch 不起来（根不存在 / 平台不支持）就落回 TTL 口径，不炸宿主。
 */
import fs from 'node:fs'
import * as paths from './paths.ts'
import { invalidateListing } from './model_families.ts'
import { logLine } from './diag_log.ts'

const DEBOUNCE_MS = 1500

let watcher: fs.FSWatcher | null = null
let timer: NodeJS.Timeout | null = null

export function startModelWatch(): void {
  if (watcher !== null) return
  const root = paths.modelRoot()
  try {
    watcher = fs.watch(root, { recursive: true }, (event, filename) => {
      // 内容写忽略：加删改才值一次重扫
      if (event !== 'rename') return
      if (timer !== null) clearTimeout(timer)
      timer = setTimeout(() => {
        timer = null
        invalidateListing()
        logLine('info', 'model', `model root changed (${String(filename ?? '?')}) → listing invalidated`)
      }, DEBOUNCE_MS)
    })
    watcher.on('error', () => {
      // watch 断 = 落回 TTL 口径，不炸宿主也不重试（重试风暴比漏扫更糟）
      logLine('warn', 'model', 'model root watcher stopped → falling back to TTL refresh')
      watcher = null
    })
  } catch {
    /* 根不存在 / 平台不支持：TTL 口径照旧 */
  }
}

export function stopModelWatch(): void {
  if (timer !== null) clearTimeout(timer)
  timer = null
  try {
    watcher?.close()
  } catch { /* 已关 */ }
  watcher = null
}