/**
 * agent 终端缝（studio_shell 的执行腿）：直 spawn 不过 shell 的一发命令执行。
 *
 * 纪律：
 * - 不过 shell：无管道 / glob / 重定向，参数数组每项一个参数（注册表侧校验形状）；
 * - 双流各带截顶（SHELL_OUT_MAX）：agent 上下文不吃流水账，截断标 truncated；
 * - 超时 SIGKILL 子进程回 timed_out（不挂死循环腿）；
 * - win32 裸名（npm / npx / pnpm 是 .cmd shim）ENOENT 补 .cmd 重试一次，仍不过 shell。
 *
 * 闸（agent_writes / agent_shell）与 cwd 校验在注册表侧；这里只管「怎么跑」。
 */
import { spawn, type ChildProcess } from 'node:child_process'
import path from 'node:path'

/** 单流输出上限：超出截断并标 truncated。 */
export const SHELL_OUT_MAX = 64 * 1024
export const SHELL_TIMEOUT_DEFAULT_MS = 120_000
export const SHELL_TIMEOUT_MAX_MS = 600_000

/** 非 ASCII 转义成 \uXXXX：诊断日志一律英文 ASCII（cp936 管道把中文变乱码）。 */
export function asciiOnly(text: string): string {
  return text.replace(/[^\x20-\x7E]/g, (ch) => `\\u${ch.codePointAt(0)!.toString(16).padStart(4, '0')}`)
}

export interface ShellRunOutcome {
  exit_code: number | null
  signal: string | null
  timed_out: boolean
  stdout: string
  stderr: string
  truncated: boolean
  spawn_error: string | null
}

/** 一发 spawn 的目标：shell 关 = 直 spawn 字面 argv；shell 开 = win32 走 pwsh/powershell
 *  `-NoProfile -NonInteractive -Command`（Kilo 同方言；pwsh 缺了 ENOENT 回落 powershell），
 *  POSIX 交 Node 的 shell:true（/bin/sh）。命令串在 shell 模式是整段脚本，argv 不参与。 */
export interface SpawnSpec { exe: string; argv: string[]; shell: boolean }

export function spawnSpec(command: string, args: string[], shell: boolean, alt: boolean): SpawnSpec {
  if (!shell) return { exe: command, argv: args, shell: false }
  if (process.platform !== 'win32') return { exe: command, argv: args, shell: true }
  return {
    exe: alt ? 'powershell' : 'pwsh',
    argv: ['-NoProfile', '-NonInteractive', '-Command', command],
    shell: false,
  }
}

function runSpec(spec: SpawnSpec, cwd: string, timeoutMs: number): Promise<ShellRunOutcome> {
  return new Promise((resolve) => {
    let child: ChildProcess
    try {
      child = spawn(spec.exe, spec.argv, { cwd, windowsHide: true, shell: spec.shell })
    } catch (exc) {
      resolve({ exit_code: null, signal: null, timed_out: false, stdout: '', stderr: '', truncated: false, spawn_error: String(exc) })
      return
    }
    const outChunks: Buffer[] = []
    const errChunks: Buffer[] = []
    let outBytes = 0
    let errBytes = 0
    let truncated = false
    child.stdout?.on('data', (chunk: Buffer) => {
      if (outBytes >= SHELL_OUT_MAX) { truncated = true; return }
      const take = chunk.length <= SHELL_OUT_MAX - outBytes ? chunk : chunk.subarray(0, SHELL_OUT_MAX - outBytes)
      if (take.length < chunk.length) truncated = true
      outChunks.push(take)
      outBytes += take.length
    })
    child.stderr?.on('data', (chunk: Buffer) => {
      if (errBytes >= SHELL_OUT_MAX) { truncated = true; return }
      const take = chunk.length <= SHELL_OUT_MAX - errBytes ? chunk : chunk.subarray(0, SHELL_OUT_MAX - errBytes)
      if (take.length < chunk.length) truncated = true
      errChunks.push(take)
      errBytes += take.length
    })
    let timedOut = false
    let settled = false
    // 超时杀整棵进程树：win32 上 child.kill 只杀直接子进程，npm 一类再 spawn 的孙进程会留孤儿。
    const timer = setTimeout(() => {
      timedOut = true
      if (process.platform === 'win32' && typeof child.pid === 'number') {
        const killer = spawn('taskkill', ['/pid', String(child.pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore' })
        killer.on('error', () => undefined)
      }
      child.kill('SIGKILL')
    }, timeoutMs)
    child.on('error', (exc) => {
      if (settled) return
      settled = true
      clearTimeout(timer)
      resolve({ exit_code: null, signal: null, timed_out: timedOut, stdout: '', stderr: '', truncated: false, spawn_error: String(exc) })
    })
    child.on('close', (code, signal) => {
      if (settled) return
      settled = true
      clearTimeout(timer)
      resolve({
        exit_code: code, signal, timed_out: timedOut,
        stdout: Buffer.concat(outChunks).toString('utf8'),
        stderr: Buffer.concat(errChunks).toString('utf8'),
        truncated, spawn_error: null,
      })
    })
  })
}

/** 一发命令执行（含 win32 .cmd 重试）：闸 / cwd / 超时校验在调用方，这里只跑。 */
export async function runShellCommand(
  command: string, args: string[], cwd: string, timeoutMs: number, shell: boolean,
): Promise<ShellRunOutcome> {
  let outcome = await runSpec(spawnSpec(command, args, shell, false), cwd, timeoutMs)
  const enoent = outcome.spawn_error !== null && process.platform === 'win32' && outcome.spawn_error.includes('ENOENT')
  if (!enoent) return outcome
  if (shell) {
    // pwsh 不在 PATH：回落 powershell（5.1 随系统必在）。
    const alt = await runSpec(spawnSpec(command, args, true, true), cwd, timeoutMs)
    if (alt.spawn_error === null || !alt.spawn_error.includes('ENOENT')) return alt
    return outcome
  }
  // 直 spawn 的 win32 裸名（npm / npx 是 .cmd shim）：补 .cmd 重试一次。
  if (path.extname(command) === '') {
    const retried = await runSpec(spawnSpec(`${command}.cmd`, args, false, false), cwd, timeoutMs)
    if (!(retried.spawn_error !== null && retried.spawn_error.includes('ENOENT'))) return retried
  }
  return outcome
}

// ---------------- 后台进程腿（start / status / logs / stop） ----------------

/** 在飞后台进程上限：防漏（start 前先收已退出的位）。 */
export const SHELL_BG_MAX = 16
/** 单流缓冲上限：超出截断标 truncated（logs 只回 tail）。 */
const BG_STREAM_MAX = 256 * 1024
/** logs 缺省 tail。 */
export const SHELL_BG_LOGS_DEFAULT_BYTES = 8192

export interface ShellBgHandle {
  id: string
  command: string
  args: string[]
  cwd: string
  startedAt: number
  child: ChildProcess
  out: Buffer[]
  err: Buffer[]
  outBytes: number
  errBytes: number
  truncated: boolean
  exited: boolean
  exitCode: number | null
  signal: string | null
  spawnError: string | null
}

export type ShellBgStartResult =
  | { ok: true; id: string; ready: boolean; pid: number | null; started_at: number; tail: string }
  | { ok: false; code: string; message: string }

export type ShellBgStatusResult =
  | { ok: true; id: string; running: boolean; pid: number | null; exit_code: number | null; signal: string | null; started_at: number; truncated: boolean }
  | { ok: false; code: string; message: string }

export type ShellBgLogsResult =
  | {
    ok: true; id: string; running: boolean; exit_code: number | null; signal: string | null; truncated: boolean
    stdout: string; stderr: string; stdout_bytes: number; stderr_bytes: number
  }
  | { ok: false; code: string; message: string }

export type ShellBgStopResult =
  | { ok: true; id: string; already_exited: boolean; exit_code: number | null }
  | { ok: false; code: string; message: string }

let bgSeq = 0
const bgHandles = new Map<string, ShellBgHandle>()

function reapExited(): void {
  for (const [id, handle] of bgHandles) {
    if (handle.exited) bgHandles.delete(id)
  }
}

function bgTailText(handle: ShellBgHandle, chars = 2000): string {
  const text = Buffer.concat([...handle.out, ...handle.err]).toString('utf8')
  return text.length > chars ? text.slice(-chars) : text
}

function launchBg(spec: SpawnSpec, cwd: string): ShellBgHandle {
  const id = `bg${++bgSeq}`
  const handle: ShellBgHandle = {
    id, command: spec.exe, args: spec.argv, cwd, startedAt: Date.now(),
    child: null as unknown as ChildProcess,
    out: [], err: [], outBytes: 0, errBytes: 0,
    truncated: false, exited: false, exitCode: null, signal: null, spawnError: null,
  }
  bgHandles.set(id, handle)
  try {
    handle.child = spawn(spec.exe, spec.argv, { cwd, windowsHide: true, shell: spec.shell })
  } catch (exc) {
    bgHandles.delete(id)
    handle.spawnError = String(exc)
    handle.exited = true
    return handle
  }
  handle.child.stdout?.on('data', (chunk: Buffer) => {
    if (handle.outBytes >= BG_STREAM_MAX) { handle.truncated = true; return }
    const take = chunk.length <= BG_STREAM_MAX - handle.outBytes ? chunk : chunk.subarray(0, BG_STREAM_MAX - handle.outBytes)
    if (take.length < chunk.length) handle.truncated = true
    handle.out.push(take)
    handle.outBytes += take.length
  })
  handle.child.stderr?.on('data', (chunk: Buffer) => {
    if (handle.errBytes >= BG_STREAM_MAX) { handle.truncated = true; return }
    const take = chunk.length <= BG_STREAM_MAX - handle.errBytes ? chunk : chunk.subarray(0, BG_STREAM_MAX - handle.errBytes)
    if (take.length < chunk.length) handle.truncated = true
    handle.err.push(take)
    handle.errBytes += take.length
  })
  handle.child.on('error', (exc) => {
    if (handle.spawnError === null) handle.spawnError = String(exc)
  })
  handle.child.on('close', (code, signal) => {
    handle.exited = true
    handle.exitCode = code
    handle.signal = signal
  })
  return handle
}

/** start：spawn 即回；ready_pattern 给了就等它进输出（缺省超时由调用方给），没给 spawn 成就算 ready。 */
export async function startShellBg(
  command: string, args: string[], cwd: string, readyPattern: string, readyTimeoutMs: number, shell: boolean,
): Promise<ShellBgStartResult> {
  reapExited()
  if (bgHandles.size >= SHELL_BG_MAX) {
    return { ok: false, code: 'shell_bg_limit', message: `后台进程数上限 ${SHELL_BG_MAX}：先 stop 旧的再 start 新的` }
  }
  let spec = spawnSpec(command, args, shell, false)
  for (let attempt = 0; ; attempt++) {
    const handle = launchBg(spec, cwd)
    if (handle.spawnError !== null) {
      bgHandles.delete(handle.id)
      const enoent = attempt === 0 && process.platform === 'win32' && handle.spawnError.includes('ENOENT')
      // shell 模式 pwsh 缺了回落 powershell；直 spawn 的 win32 裸名补 .cmd 重试一次。
      if (enoent && shell) { spec = spawnSpec(command, args, true, true); continue }
      if (enoent && !shell && path.extname(spec.exe) === '') { spec = spawnSpec(`${spec.exe}.cmd`, args, false, false); continue }
      return { ok: false, code: 'shell_spawn_failed', message: handle.spawnError }
    }
    let ready = readyPattern === ''
    const deadline = Date.now() + readyTimeoutMs
    while (Date.now() < deadline && !handle.exited && !ready) {
      if (bgTailText(handle).includes(readyPattern)) { ready = true; break }
      await new Promise((resolve) => setTimeout(resolve, 200))
    }
    if (handle.spawnError !== null) {
      bgHandles.delete(handle.id)
      return { ok: false, code: 'shell_spawn_failed', message: handle.spawnError }
    }
    return {
      ok: true, id: handle.id, ready,
      pid: handle.child.pid ?? null, started_at: handle.startedAt,
      tail: bgTailText(handle),
    }
  }
}

export function shellBgStatus(id: string): ShellBgStatusResult {
  const handle = bgHandles.get(id)
  if (handle === undefined) return { ok: false, code: 'shell_bg_unknown', message: `没有这个后台进程：${id}` }
  return {
    ok: true, id, running: !handle.exited, pid: handle.child.pid ?? null,
    exit_code: handle.exitCode, signal: handle.signal,
    started_at: handle.startedAt, truncated: handle.truncated,
  }
}

export function shellBgLogs(id: string, tailBytes: number): ShellBgLogsResult {
  const handle = bgHandles.get(id)
  if (handle === undefined) return { ok: false, code: 'shell_bg_unknown', message: `没有这个后台进程：${id}` }
  const tail = (chunks: Buffer[], bytes: number): string => {
    const all = Buffer.concat(chunks)
    const slice = all.length > bytes ? all.subarray(all.length - bytes) : all
    return slice.toString('utf8')
  }
  return {
    ok: true, id, running: !handle.exited,
    exit_code: handle.exitCode, signal: handle.signal, truncated: handle.truncated,
    stdout: tail(handle.out, tailBytes), stderr: tail(handle.err, tailBytes),
    stdout_bytes: handle.outBytes, stderr_bytes: handle.errBytes,
  }
}

export function stopShellBg(id: string): ShellBgStopResult {
  const handle = bgHandles.get(id)
  if (handle === undefined) return { ok: false, code: 'shell_bg_unknown', message: `没有这个后台进程：${id}` }
  if (handle.exited) return { ok: true, id, already_exited: true, exit_code: handle.exitCode }
  // 杀整棵进程树（同超时口径）：win32 taskkill /T /F，再补一发 SIGKILL 收直接子进程。
  if (process.platform === 'win32' && typeof handle.child.pid === 'number') {
    const killer = spawn('taskkill', ['/pid', String(handle.child.pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore' })
    killer.on('error', () => undefined)
  }
  handle.child.kill('SIGKILL')
  return { ok: true, id, already_exited: false, exit_code: null }
}