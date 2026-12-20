/**
 * ComfyUI 常驻进程管理腿（studio_comfyui 工具的执行侧）：start / stop / status。
 *
 * 用户自管实例红线不变：Studio 零 vendor、零随包分发、永不替用户 bind —— 这里只拉起
 * 用户点名的启动入口（设置 `comfyui_exe`：python.exe / launcher 均可），stop 杀的是
 * 我们拉起来的这棵进程树；status = /system_stats 探针 + 活没活 + 日志尾。
 * 日志落文件**加**进环（source `comfyui-proc`）：监控页日志面板读环看得见。
 */
import fs from 'node:fs'
import path from 'node:path'
import { spawn, type ChildProcess } from 'node:child_process'
import * as paths from '../paths.ts'
import { asciiOnly, logLine } from '../diag_log.ts'
import { httpJson } from './http.ts'
import { PROVIDER_COMFYUI } from './types.ts'
import type { ProviderConfig } from './config.ts'

export type ComfyuiProcStartResult =
  | { ok: true; port: number; ready: boolean; started_at: number }
  | { ok: false; code: string; message: string }

export type ComfyuiProcStatusResult =
  | { ok: true; running: boolean; port: number; ready: boolean | null; started_at: number; log_tail: string }
  | { ok: false; code: string; message: string }

export type ComfyuiProcStopResult =
  | { ok: true; was_running: boolean }
  | { ok: false; code: string; message: string }

const READY_POLL_MS = 2000

let procChild: ChildProcess | null = null
let procPort = 0
let procStartedAt = 0
let procLogFile = ''

function logTailText(): string {
  if (procLogFile === '') return ''
  try {
    const raw = fs.readFileSync(procLogFile, 'utf8')
    return raw.slice(-2000)
  } catch {
    return ''
  }
}

/** 端口段从 base_url 解析（缺省 8188）：--port 与探针同一出处，不另开旋钮。 */
export function comfyuiPortOf(cfg: ProviderConfig): number {
  const matched = /^https?:\/\/[^:/]+:(\d+)/.exec(cfg.comfyuiBaseUrl)
  return matched === null ? 8188 : Number(matched[1])
}

/** 就绪探针：/system_stats 200 算就绪（ComfyUI 无 /readyz 口径）。 */
async function probeReady(port: number): Promise<boolean | null> {
  try {
    const { status } = await httpJson(`http://127.0.0.1:${port}/system_stats`, { timeoutMs: 3000 })
    return status === 200
  } catch {
    return null
  }
}

export async function startComfyuiProc(
  cfg: ProviderConfig, readyTimeoutMs: number,
): Promise<ComfyuiProcStartResult> {
  if (procChild !== null && procChild.exitCode === null) {
    return { ok: false, code: 'comfyui_already_running', message: `ComfyUI 已在飞：端口 ${procPort}` }
  }
  if (!cfg.comfyuiExe) {
    return {
      ok: false, code: 'comfyui_exe_missing',
      message: 'comfyui_exe 未设：指到用户实例的启动入口（python.exe / launcher 绝对路径）再 start',
    }
  }
  procPort = comfyuiPortOf(cfg)
  procLogFile = path.join(paths.logsDir(), 'comfyui-proc.log')
  fs.mkdirSync(paths.logsDir(), { recursive: true })
  const logStream = fs.createWriteStream(procLogFile, { flags: 'a' })
  let child: ChildProcess
  try {
    child = spawn(cfg.comfyuiExe, ['--port', String(procPort)], {
      cwd: path.dirname(cfg.comfyuiExe), windowsHide: true,
      stdio: ['ignore', 'pipe', 'pipe'],
    })
  } catch (exc) {
    procChild = null
    logStream.end()
    return { ok: false, code: 'comfyui_spawn_failed', message: `ComfyUI 拉不起来：${String(exc)}` }
  }
  procChild = child
  procStartedAt = Date.now()
  let pendingLine = ''
  const forward = (chunk: Buffer): void => {
    logStream.write(chunk)
    pendingLine += chunk.toString('utf8')
    const lines = pendingLine.split(/\r?\n/)
    pendingLine = lines.pop() ?? ''
    for (const line of lines) {
      const trimmed = line.trim()
      if (trimmed) logLine('info', 'comfyui-proc', asciiOnly(trimmed))
    }
  }
  child.stdout?.on('data', forward)
  child.stderr?.on('data', forward)
  // win32 的 ENOENT 走 error 事件（close 还带负退出码）：拉不起归拉不起，不冒充「起了又退」。
  let spawnError = ''
  child.on('error', (exc) => {
    spawnError = String(exc)
    logLine('error', PROVIDER_COMFYUI, `ComfyUI 子进程错误：${spawnError}`)
  })
  child.on('close', (code) => {
    logLine('info', PROVIDER_COMFYUI, `ComfyUI 子进程退出：exit=${code}`)
    logStream.end()
  })
  const deadline = Date.now() + readyTimeoutMs
  let ready = false
  while (Date.now() < deadline) {
    const probe = await probeReady(procPort)
    if (probe === true) { ready = true; break }
    if (child.exitCode !== null) break
    await new Promise((resolve) => setTimeout(resolve, READY_POLL_MS))
  }
  if (!ready && spawnError !== '') {
    // 拉不起不留僵尸账：死进程不该被 stop / 下一发 start 当成在飞
    procChild = null
    return { ok: false, code: 'comfyui_spawn_failed', message: `ComfyUI 拉不起来：${spawnError}` }
  }
  if (!ready && child.exitCode !== null) {
    procChild = null
    return {
      ok: false, code: 'comfyui_exited_early',
      message: `ComfyUI 没就绪就退了（exit=${child.exitCode}）；日志尾见 ${procLogFile}`,
    }
  }
  logLine('info', PROVIDER_COMFYUI, `ComfyUI 起 ${child.pid ?? ''} 端口 ${procPort} ready=${ready}`)
  return { ok: true, port: procPort, ready, started_at: procStartedAt }
}

export function stopComfyuiProc(): ComfyuiProcStopResult {
  if (procChild === null || procChild.exitCode !== null) {
    procChild = null
    return { ok: true, was_running: false }
  }
  if (process.platform === 'win32' && typeof procChild.pid === 'number') {
    const killer = spawn('taskkill', ['/pid', String(procChild.pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore' })
    killer.on('error', () => undefined)
  }
  procChild.kill('SIGKILL')
  logLine('info', PROVIDER_COMFYUI, 'ComfyUI 停（杀我们拉起的整棵进程树）')
  procChild = null
  return { ok: true, was_running: true }
}

export async function comfyuiProcStatus(cfg: ProviderConfig): Promise<ComfyuiProcStatusResult> {
  const running = procChild !== null && procChild.exitCode === null
  const ready = running ? await probeReady(procPort || comfyuiPortOf(cfg)) : null
  return {
    ok: true, running, port: running ? procPort : comfyuiPortOf(cfg),
    ready, started_at: procStartedAt, log_tail: logTailText(),
  }
}

/** 测试缝：清常驻跟踪（换临时数据根后不留旧进程账）。 */
export function resetComfyuiProc(): void {
  stopComfyuiProc()
  procPort = 0
  procStartedAt = 0
  procLogFile = ''
}