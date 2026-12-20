/**
 * tela serve 常驻进程管理腿（studio_tela_serve 工具的执行侧）：start / stop / status。
 *
 * 起进程参数与台架腿同口径（engine/scripts/perf/provider_ab.py leg_tela_serve）：
 * `tela.exe serve --models <根> --checkpoint <dit> --text-encoder <te> --quant dit=int8
 * --quant text=int8 --lora none --spark off --steps 20 --shift 12/3 --sampler euler
 * --cfg 1.0 --listen 127.0.0.1:<port>`；就绪读 /readyz（容错读 /health）。
 *
 * 宿主侧只跟踪一枚常驻进程：start 重显式拒、stop 杀整棵进程树（win32 taskkill /T /F）、
 * status = 探针 + 子进程活没活 + 日志尾。日志落 <数据根>/logs/tela-serve.log。
 */
import fs from 'node:fs'
import path from 'node:path'
import { spawn, type ChildProcess } from 'node:child_process'
import * as paths from '../paths.ts'
import { asciiOnly, logLine } from '../diag_log.ts'
import { httpJson } from './http.ts'
import { telaChildEnv, telaRolePaths, telaOverrides } from './tela.ts'
import { PROVIDER_TELA } from './types.ts'
import type { ProviderConfig } from './config.ts'

export type TelaServeStartResult =
  | { ok: true; port: number; ready: boolean; started_at: number }
  | { ok: false; code: string; message: string }

export type TelaServeStatusResult =
  | { ok: true; running: boolean; port: number; ready: boolean | null; started_at: number; log_tail: string }
  | { ok: false; code: string; message: string }

export type TelaServeStopResult =
  | { ok: true; was_running: boolean }
  | { ok: false; code: string; message: string }

const READY_POLL_MS = 2000

let serveChild: ChildProcess | null = null
let servePort = 0
let serveStartedAt = 0
let serveLogFile = ''

function logTailText(): string {
  if (serveLogFile === '') return ''
  try {
    const raw = fs.readFileSync(serveLogFile, 'utf8')
    return raw.slice(-2000)
  } catch {
    return ''
  }
}

/** 就绪探针：/readyz 与 /health 容错读，任一枚 200+ready 算就绪。 */
async function probeReady(port: number): Promise<boolean | null> {
  const base = `http://127.0.0.1:${port}`
  for (const readyPath of ['/readyz', '/health']) {
    try {
      const { status, body } = await httpJson(`${base}${readyPath}`, { timeoutMs: 3000 })
      if (status === 200 && body && body.ready === true) return true
    } catch {
      /* 换下一枚口径 */
    }
  }
  return null
}

export async function startTelaServe(
  cfg: ProviderConfig, modelRoot: string, outRoot: string, readyTimeoutMs: number,
): Promise<TelaServeStartResult> {
  if (serveChild !== null && serveChild.exitCode === null) {
    return { ok: false, code: 'tela_serve_already_running', message: `tela serve 已在飞：端口 ${servePort}` }
  }
  const jobs = telaRolePaths(modelRoot, 't2va', telaOverrides(cfg))
  servePort = cfg.telaServePort
  serveLogFile = path.join(paths.logsDir(), 'tela-serve.log')
  fs.mkdirSync(paths.logsDir(), { recursive: true })
  const logStream = fs.createWriteStream(serveLogFile, { flags: 'a' })
  const cmd = [
    cfg.telaExe, 'serve',
    '--models', modelRoot,
    '--checkpoint', jobs.dit,
    '--text-encoder', jobs.text_encoder,
    '--quant', 'dit=int8', '--quant', 'text=int8',
    '--lora', 'none', '--spark', 'off',
    '--steps', '20', '--shift', '12/3', '--sampler', 'euler', '--cfg', '1.0',
    '--listen', `127.0.0.1:${servePort}`,
  ]
  let child: ChildProcess
  try {
    child = spawn(cmd[0]!, cmd.slice(1), {
      cwd: outRoot, env: telaChildEnv(), windowsHide: true,
      stdio: ['ignore', 'pipe', 'pipe'],
    })
  } catch (exc) {
    serveChild = null
    logStream.end()
    return { ok: false, code: 'tela_serve_spawn_failed', message: `tela serve 拉不起来：${String(exc)}` }
  }
  serveChild = child
  serveStartedAt = Date.now()
  // 日志落文件**加**进环：监控页日志面板读环（logTail），只落文件面板看不见；
  // 按行转（英文 ASCII 口径），serve 输出稀疏（作业进度为主），不刷爆环。
  let pendingLine = ''
  const forward = (chunk: Buffer): void => {
    logStream.write(chunk)
    pendingLine += chunk.toString('utf8')
    const lines = pendingLine.split(/\r?\n/)
    pendingLine = lines.pop() ?? ''
    for (const line of lines) {
      const trimmed = line.trim()
      if (trimmed) logLine('info', 'tela-serve', asciiOnly(trimmed))
    }
  }
  child.stdout?.on('data', forward)
  child.stderr?.on('data', forward)
  // win32 的 ENOENT 走 error 事件（close 还带负退出码）：拉不起归拉不起，不冒充「起了又退」。
  let spawnError = ''
  child.on('error', (exc) => {
    spawnError = String(exc)
    logLine('error', PROVIDER_TELA, `serve 子进程错误：${spawnError}`)
  })
  child.on('close', (code) => {
    logLine('info', PROVIDER_TELA, `serve 子进程退出：exit=${code}`)
    logStream.end()
  })
  // 就绪等待：ready / 子进程先退 / 超时三口收口，不干等。
  const deadline = Date.now() + readyTimeoutMs
  let ready = false
  while (Date.now() < deadline) {
    const probe = await probeReady(servePort)
    if (probe === true) { ready = true; break }
    if (child.exitCode !== null) break
    await new Promise((resolve) => setTimeout(resolve, READY_POLL_MS))
  }
  if (!ready && spawnError !== '') {
    // 拉不起不留僵尸账：死进程不该被 stop / 下一发 start 当成在飞
    serveChild = null
    return { ok: false, code: 'tela_serve_spawn_failed', message: `tela serve 拉不起来：${spawnError}` }
  }
  if (!ready && child.exitCode !== null) {
    serveChild = null
    return {
      ok: false, code: 'tela_serve_exited_early',
      message: `tela serve 没就绪就退了（exit=${child.exitCode}）；日志尾见 ${serveLogFile}`,
    }
  }
  logLine('info', PROVIDER_TELA, `serve 起 ${child.pid ?? ''} 端口 ${servePort} ready=${ready}`)
  return { ok: true, port: servePort, ready, started_at: serveStartedAt }
}

export function stopTelaServe(): TelaServeStopResult {
  if (serveChild === null || serveChild.exitCode !== null) {
    serveChild = null
    return { ok: true, was_running: false }
  }
  if (process.platform === 'win32' && typeof serveChild.pid === 'number') {
    const killer = spawn('taskkill', ['/pid', String(serveChild.pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore' })
    killer.on('error', () => undefined)
  }
  serveChild.kill('SIGKILL')
  logLine('info', PROVIDER_TELA, 'serve 停（杀整棵进程树）')
  serveChild = null
  return { ok: true, was_running: true }
}

export async function telaServeStatus(cfg: ProviderConfig): Promise<TelaServeStatusResult> {
  const running = serveChild !== null && serveChild.exitCode === null
  const ready = running ? await probeReady(servePort || cfg.telaServePort) : null
  return {
    ok: true, running, port: running ? servePort : cfg.telaServePort,
    ready, started_at: serveStartedAt, log_tail: logTailText(),
  }
}

/** 测试缝：清常驻跟踪（换临时数据根后不留旧进程账）。 */
export function resetTelaServe(): void {
  stopTelaServe()
  servePort = 0
  serveStartedAt = 0
  serveLogFile = ''
}