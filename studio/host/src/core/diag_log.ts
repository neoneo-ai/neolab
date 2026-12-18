/**
 * 诊断日志环：监控页「日志」面板的数据源。
 *
 * 两条腿（口径照 task_center：日志是诊断，炸了只丢诊断，不把正事带崩）：
 * - 内存环（最近 `LOG_RING` 条）：读侧（`GET /studio/logs`）直接走这里，不碰盘；
 * - 落盘 `<数据根>/logs/studio.log`（追加；超过 `FILE_MAX_BYTES` 掐头留尾重写）：
 *   服务重启之后还能翻上一程（设置 → 打开日志目录）。
 *
 * 进环的内容：引擎子进程 stderr（engine_link）、外部 provider 的错误与作业失败
 * （providers 路由）、引擎链接的生命周期（就绪 / 退出 / 失败）。
 * 行内文自带引擎标识（source 列 + 文案里的 `[tela]` 一类前缀）—— 排查时一眼认得出是哪家。
 */
import fs from 'node:fs'
import path from 'node:path'
import * as paths from './paths.ts'

export type DiagLogLevel = 'info' | 'warn' | 'error'

export interface DiagLogLine {
  /** epoch 毫秒（前端按本地时:分:秒显示）。 */
  ts: number;
  level: DiagLogLevel;
  /** 来源标识：engine / tela / comfyui / host。 */
  source: string;
  text: string;
}

/** 非 ASCII 转义成 \uXXXX：进环 / 落盘文案一律英文 ASCII（cp936 管道把中文变乱码）。 */
export function asciiOnly(text: string): string {
  return text.replace(/[^\x20-\x7E]/g, (ch) => `\\u${ch.codePointAt(0)!.toString(16).padStart(4, '0')}`)
}

/** 内存环上限：3s 一拍的监控页不会连翻几百条，500 条够复盘一程作业。 */
export const LOG_RING = 500
/** 落盘上限：超了就掐头留尾（保留 FILE_KEEP_BYTES），日志文件不许无限长。 */
const FILE_MAX_BYTES = 2 * 1024 * 1024
const FILE_KEEP_BYTES = 1024 * 1024
/** 单行截断：stderr 里一坨 traceback 不该把环撑爆（截断处标 …）。 */
const TEXT_MAX_CHARS = 4000

let ring: DiagLogLine[] = []

export function logFilePath(): string {
  return path.join(paths.logsDir(), 'studio.log')
}

/** 行内文归一：换行折成空格（面板一行一条）、掐超长。 */
function normalizeText(text: string): string {
  const flat = String(text ?? '').replace(/\s*\r?\n\s*/g, ' ').trim()
  return flat.length > TEXT_MAX_CHARS ? `${flat.slice(0, TEXT_MAX_CHARS)}…` : flat
}

function appendFile(line: DiagLogLine): void {
  try {
    const file = logFilePath()
    fs.mkdirSync(path.dirname(file), { recursive: true })
    try {
      if (fs.statSync(file).size > FILE_MAX_BYTES) {
        const raw = fs.readFileSync(file, 'utf8')
        fs.writeFileSync(file, raw.slice(-FILE_KEEP_BYTES), 'utf8')
      }
    } catch {
      /* 文件还不存在：不用掐头 */
    }
    const stamp = new Date(line.ts).toISOString()
    fs.appendFileSync(file, `${stamp} [${line.level}] [${line.source}] ${line.text}\n`, 'utf8')
  } catch (exc) {
    console.warn(`[diag-log] 落盘失败（不影响正事）：${String(exc)}`)
  }
}

/** 记一条（环 + 盘）：监控页与 studio.log 同一份内容，不再造第二个账。 */
export function logLine(level: DiagLogLevel, source: string, text: string): void {
  const line: DiagLogLine = {
    ts: Date.now(),
    level,
    source: String(source ?? '').trim() || 'host',
    text: normalizeText(text),
  }
  if (!line.text) return
  ring = [...ring, line].slice(-LOG_RING)
  appendFile(line)
}

/**
 * 只进盘、不进环：请求流水这类「不是诊断、但要留痕」的行。
 *
 * 环是面板的实时诊断面（500 条），流水刷进去会把诊断挤出去（2026-12-16 实测：
 * 引擎 access_log 每秒一条，几分钟就把环刷满，面板只剩 GET 流水）；
 * 盘是完整记录，出事后照样翻得回去。
 */
export function logFileOnly(level: DiagLogLevel, source: string, text: string): void {
  const line: DiagLogLine = {
    ts: Date.now(),
    level,
    source: String(source ?? '').trim() || 'host',
    text: normalizeText(text),
  }
  if (!line.text) return
  appendFile(line)
}

/** 最近 `count` 条（旧的在前 —— 面板按时间序铺，新的落在底部）。 */
export function logTail(count = 80): DiagLogLine[] {
  const n = Number.isFinite(count) ? Math.max(1, Math.min(LOG_RING, Math.trunc(count))) : 80
  return ring.slice(-n).map((line) => ({ ...line }))
}

/** 测试钩子：清环（换数据根后不留上一程的内存账；盘上那份由数据根换走自然隔离）。 */
export function resetDiagLog(): void {
  ring = []
}