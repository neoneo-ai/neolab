/**
 * 终端域工具定义块（studio_shell / studio_shell_bg）：执行腿住 ../shell.ts，
 * 闸与形状闸住 ../toolkit.ts —— 这里只持工具定义（schema + run + 审计补遗）。
 */
import { logLine } from '../../diag_log.ts'
import {
  asciiOnly, runShellCommand, shellBgLogs, shellBgStatus, startShellBg, stopShellBg,
  SHELL_BG_LOGS_DEFAULT_BYTES, SHELL_TIMEOUT_DEFAULT_MS, SHELL_TIMEOUT_MAX_MS,
} from '../shell.ts'
import {
  AgentToolError, type AgentTool, requireNoArgsWithShell, requireShellGate, shellArgs, shellCwd, shellFlag,
} from '../toolkit.ts'

export const SHELL_TOOLS: AgentTool[] = [
  {
    name: 'studio_shell',
    description: '跑一条本机命令（写闸 + agent_shell 子闸都开才收；关 = 显式拒）：缺省直 spawn 不过 shell（argv 字面、无管道 / glob / 重定向）；shell=true 过 shell（win32 pwsh / powershell -Command，POSIX /bin/sh），命令串即整段脚本、args 不收（win32 带空格路径要 & call operator）。cwd 限项目根内，超时杀整棵进程树回 timed_out。装包 / 跑脚本都给可执行文件全路径（win32 直 spawn 裸名按 .cmd shim 重试一次）。',
    inputSchema: {
      type: 'object',
      properties: {
        command: { type: 'string', description: '可执行文件（建议绝对路径）；shell=true 时是整段命令串' },
        args: { type: 'array', items: { type: 'string' }, description: '参数数组（每项一个参数，不经 shell 分词）；shell=true 时不收' },
        shell: { type: 'boolean', description: '过 shell（缺省 false = 直 spawn）；开时命令串写整段脚本' },
        cwd: { type: 'string', description: '工作目录：相对路径按项目根解析，逃出根显式拒' },
        timeout_ms: { type: 'number', description: `超时毫秒（缺省 ${SHELL_TIMEOUT_DEFAULT_MS}，上限 ${SHELL_TIMEOUT_MAX_MS}）` },
      },
      required: ['command'],
    },
    run: async (svc, args) => {
      requireShellGate(svc)
      const shell = shellFlag(args)
      const command = String(args.command ?? '').trim()
      if (!command) throw new AgentToolError('shell_command_missing', 'command 不能为空')
      const cmdArgs = shellArgs(args)
      requireNoArgsWithShell(shell, cmdArgs)
      const cwd = shellCwd(args)
      let timeoutMs = SHELL_TIMEOUT_DEFAULT_MS
      if (args.timeout_ms !== undefined && args.timeout_ms !== null) {
        const n = Number(args.timeout_ms)
        if (!Number.isFinite(n) || n < 1 || n > SHELL_TIMEOUT_MAX_MS) {
          throw new AgentToolError('shell_timeout_invalid', `timeout_ms 须为 1..${SHELL_TIMEOUT_MAX_MS} 的数：${String(args.timeout_ms)}`)
        }
        timeoutMs = Math.trunc(n)
      }
      const started = Date.now()
      const outcome = await runShellCommand(command, cmdArgs, cwd, timeoutMs, shell)
      if (outcome.spawn_error !== null) throw new AgentToolError('shell_spawn_failed', `命令启动失败：${outcome.spawn_error}`)
      const durationMs = Date.now() - started
      logLine(outcome.exit_code === 0 ? 'info' : 'warn', 'agent.shell',
        asciiOnly(`shell=${shell} ${command} ${cmdArgs.join(' ')} cwd=${cwd} exit=${outcome.exit_code} timed_out=${outcome.timed_out} ${durationMs}ms`))
      return {
        ok: outcome.exit_code === 0,
        exit_code: outcome.exit_code,
        signal: outcome.signal,
        timed_out: outcome.timed_out,
        duration_ms: durationMs,
        command, args: cmdArgs, cwd,
        stdout: outcome.stdout, stderr: outcome.stderr, truncated: outcome.truncated,
      }
    },
    auditDetail: (result) => ({
      command: result.command, args: result.args, cwd: result.cwd,
      exit_code: result.exit_code, timed_out: result.timed_out,
    }),
  },
  {
    name: 'studio_shell_bg',
    description: '后台进程腿（与 studio_shell 同闸同 shell 旗标）：action = start / stop / logs / status。start 即回不占循环腿（ready_pattern 给了就等它进输出，缺省等 15s）；logs / status 读在飞进程的截顶缓冲；stop 杀整棵进程树。长驻服务 / watcher 走这条，一发即回的脚本走 studio_shell。',
    inputSchema: {
      type: 'object',
      properties: {
        action: { type: 'string', description: 'start / stop / logs / status（缺省 start）' },
        id: { type: 'string', description: 'start 回的 id（stop / logs / status 必填）' },
        command: { type: 'string', description: '可执行文件（建议绝对路径）；shell=true 时是整段命令串' },
        args: { type: 'array', items: { type: 'string' }, description: '参数数组（每项一个参数）；shell=true 时不收' },
        shell: { type: 'boolean', description: '过 shell（缺省 false = 直 spawn）；开时命令串写整段脚本' },
        cwd: { type: 'string', description: '工作目录：相对按项目根解析，逃根显式拒' },
        ready_pattern: { type: 'string', description: '就绪标记：等它进输出（stdout+stderr）；不给 = spawn 成就算 ready' },
        ready_timeout_ms: { type: 'number', description: `就绪等待毫秒（缺省 15000，上限 ${SHELL_TIMEOUT_MAX_MS}）` },
        tail_bytes: { type: 'number', description: `logs 尾部字节（缺省 ${SHELL_BG_LOGS_DEFAULT_BYTES}）` },
      },
    },
    run: async (svc, args) => {
      requireShellGate(svc)
      const action = String(args.action ?? 'start').trim() || 'start'
      if (action === 'start') {
        const shell = shellFlag(args)
        const command = String(args.command ?? '').trim()
        if (!command) throw new AgentToolError('shell_command_missing', 'command 不能为空')
        const cmdArgs = shellArgs(args)
        requireNoArgsWithShell(shell, cmdArgs)
        const cwd = shellCwd(args)
        let readyTimeoutMs = 15_000
        if (args.ready_timeout_ms !== undefined && args.ready_timeout_ms !== null) {
          const n = Number(args.ready_timeout_ms)
          if (!Number.isFinite(n) || n < 1 || n > SHELL_TIMEOUT_MAX_MS) {
            throw new AgentToolError('shell_timeout_invalid', `ready_timeout_ms 须为 1..${SHELL_TIMEOUT_MAX_MS} 的数：${String(args.ready_timeout_ms)}`)
          }
          readyTimeoutMs = Math.trunc(n)
        }
        const pattern = String(args.ready_pattern ?? '')
        const result = await startShellBg(command, cmdArgs, cwd, pattern, readyTimeoutMs, shell)
        if (!result.ok) throw new AgentToolError(result.code, result.message)
        logLine('info', 'agent.shell',
          asciiOnly(`bg start ${result.id} shell=${shell} ${command} ${cmdArgs.join(' ')} cwd=${cwd} ready=${result.ready} pid=${result.pid ?? ''}`))
        return result
      }
      const id = String(args.id ?? '').trim()
      if (!id) throw new AgentToolError('shell_bg_id_missing', 'id 不能为空')
      if (action === 'stop') {
        const result = stopShellBg(id)
        if (!result.ok) throw new AgentToolError(result.code, result.message)
        logLine('info', 'agent.shell', asciiOnly(`bg stop ${id} already_exited=${result.already_exited}`))
        return result
      }
      if (action === 'logs') {
        let tailBytes = SHELL_BG_LOGS_DEFAULT_BYTES
        if (args.tail_bytes !== undefined && args.tail_bytes !== null) {
          const n = Number(args.tail_bytes)
          if (!Number.isFinite(n) || n < 1) {
            throw new AgentToolError('shell_bg_tail_invalid', `tail_bytes 须为正数：${String(args.tail_bytes)}`)
          }
          tailBytes = Math.trunc(n)
        }
        const result = shellBgLogs(id, tailBytes)
        if (!result.ok) throw new AgentToolError(result.code, result.message)
        return result
      }
      if (action === 'status') {
        const result = shellBgStatus(id)
        if (!result.ok) throw new AgentToolError(result.code, result.message)
        return result
      }
      throw new AgentToolError('shell_bg_action_invalid', `action 只认 start / stop / logs / status：${action}`)
    },
    auditDetail: (result, args) => ({
      action: String(args.action ?? 'start'),
      id: String(args.id ?? (result.id ?? '')),
      ok: result.ok !== false,
    }),
  },
]