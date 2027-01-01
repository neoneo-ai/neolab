/**
 * agent 工具定义的共用工具包：错误形状、闸与形状闸、进程内路由直打。
 *
 * 分家纪律：tools.ts 持注册表与引擎 / 生成族的薄壳；各域定义块住 tooldefs/（一家一文件），
 * 共用闸与直打缝住这里 —— 新增域加一个 tooldefs 文件挂进注册表即可，不动已有域。
 */
import fs from 'node:fs'
import path from 'node:path'
import * as paths from '../paths.ts'
import type { ForwardOutcome, JobFirst } from '../engine_forward.ts'
import type { StudioService } from '../../kernel/studio.ts'

/** 工具失败：code 与对应路由的错误码逐字同源。 */
export class AgentToolError extends Error {
  readonly code: string

  constructor(code: string, message: string) {
    super(message)
    this.code = code
    this.name = 'AgentToolError'
  }
}

/**
 * 工具家族（运行级工具范围，P3）：read / gen / write / shell / ext。
 * 每枚工具恰好一个家族 —— 家族表是运行级 scope 闸的判据（loop.ts 执行点闸），
 * 也是系统提示词向模型声明的范围。扩展工具缺省 ext（加载器收账处定）。
 */
export type ToolFamily = 'read' | 'gen' | 'write' | 'shell' | 'ext'
export const TOOL_FAMILIES: ToolFamily[] = ['read', 'gen', 'write', 'shell', 'ext']

export interface AgentTool {
  name: string
  description: string
  /** JSON Schema（MCP 工具入参）。 */
  inputSchema: Record<string, unknown>
  /** 工具家族（恰好一枚）：运行级 scope 闸的判据；缺省按 read 兜（最窄）。 */
  family?: ToolFamily
  run(svc: StudioService, args: Record<string, unknown>): Promise<Record<string, unknown>>
  /** 写工具的事后审计补遗（删除前后快照等）；只读工具不给。 */
  auditDetail?(result: Record<string, unknown>, args: Record<string, unknown>): Record<string, unknown>
  /** Per-tool result truncation limit (chars); omitted = use global TOOL_RESULT_MAX. */
  resultMaxChars?: number
}

/** 3.3 写闸：agent_writes 不为 true 时写工具一律显式拒（不静默放行；只读工具不受此闸）。 */
export function requireWrites(svc: StudioService): void {
  if (svc.config.current().agent_writes !== true) {
    throw new AgentToolError(
      'agent_writes_disabled',
      'Agent 写闸未开：设置页把 agent_writes 打开（用户动作）后才收写工具；只读工具不受此闸',
    )
  }
}

/** studio_shell / studio_shell_bg 共用闸：写闸 + agent_shell 子闸（任一关 = 显式拒）。 */
export function requireShellGate(svc: StudioService): void {
  requireWrites(svc)
  if (svc.config.current().agent_shell !== true) {
    throw new AgentToolError(
      'agent_shell_disabled',
      'Agent 终端开关未开：设置页把 agent_shell 打开（用户动作）后才收 shell 命令',
    )
  }
}

/** args 形状闸（两枚共用）：字符串数组，每项一个参数（不过 shell 分词）。 */
export function shellArgs(args: Record<string, unknown>): string[] {
  const raw = args.args
  if (raw !== undefined && raw !== null && !Array.isArray(raw)) {
    throw new AgentToolError('shell_args_invalid', 'args 形状须为字符串数组')
  }
  return (Array.isArray(raw) ? raw : []).map((v) => String(v))
}

/** cwd 形状闸（两枚共用）：相对按项目根解析，逃根显式拒；须是存在的目录。 */
export function shellCwd(args: Record<string, unknown>): string {
  const root = paths.installRoot()
  const cwd = path.resolve(root, String(args.cwd ?? '').trim() || '.')
  if (cwd !== root && !cwd.startsWith(root + path.sep)) {
    throw new AgentToolError('shell_cwd_outside_root', `cwd 逃出项目根：${cwd}`)
  }
  if (!fs.existsSync(cwd) || !fs.statSync(cwd).isDirectory()) {
    throw new AgentToolError('shell_cwd_missing', `cwd 不存在或不是目录：${cwd}`)
  }
  return cwd
}

/** shell 旗标闸（两枚共用）：只认 true / false / 缺省；其余显式拒，不静默当关。 */
export function shellFlag(args: Record<string, unknown>): boolean {
  if (args.shell === undefined || args.shell === false) return false
  if (args.shell === true) return true
  throw new AgentToolError('shell_flag_invalid', `shell 只认 true / false：${String(args.shell)}`)
}

/** shell 开时 args 不收：命令串即整段脚本（管道 / 链 / 重定向进串）；传 args 显式拒，不静默丢。 */
export function requireNoArgsWithShell(shell: boolean, cmdArgs: string[]): void {
  if (shell && cmdArgs.length > 0) {
    throw new AgentToolError(
      'shell_args_with_shell',
      'shell 开时不收 args：命令串写整段脚本（管道 / 链 / 重定向进串）',
    )
  }
}

/** 引擎转发结果 → 显式工具失败：4xx/5xx 的 `{error:{code,message}}` 原样上抛（与路由同码）。 */
export function engineErrorOf(outcome: ForwardOutcome): AgentToolError | null {
  if (outcome.status < 400) return null
  const body = outcome.body as { error?: { code?: unknown; message?: unknown } } | null
  return new AgentToolError(
    String(body?.error?.code ?? 'engine_error'),
    String(body?.error?.message ?? `引擎返回 HTTP ${outcome.status}`),
  )
}

/** 事件环第一发的非快照结局 → 显式工具失败（形状与 SSE 路由同源）。 */
export function jobFirstError(first: JobFirst): AgentToolError {
  if (first.kind === 'http_error') {
    const body = first.body as { error?: { code?: unknown; message?: unknown } } | null
    return new AgentToolError(
      String(body?.error?.code ?? 'internal'),
      String(body?.error?.message ?? `引擎返回 HTTP ${first.status}`),
    )
  }
  if (first.kind === 'transport_error') {
    return new AgentToolError('engine_unavailable', `引擎转发失败：${first.message}`)
  }
  return new AgentToolError('internal', '引擎返回的不是作业快照')
}

/** 深度剥 neo_token 查询参数：agent 输出里不留凭据（路由直链回环不带 token 也通）。 */
export function stripToken(value: unknown): unknown {
  if (typeof value === 'string') {
    if (!value.includes('neo_token=')) return value
    const q = value.indexOf('?')
    if (q < 0) return value
    const params = new URLSearchParams(value.slice(q + 1))
    if (!params.has('neo_token')) return value
    params.delete('neo_token')
    const rest = params.toString()
    return rest ? `${value.slice(0, q + 1)}${rest}` : value.slice(0, q)
  }
  if (Array.isArray(value)) return value.map((item) => stripToken(item))
  if (value !== null && typeof value === 'object') {
    const out: Record<string, unknown> = {}
    for (const [key, item] of Object.entries(value as Record<string, unknown>)) {
      out[key] = stripToken(item)
    }
    return out
  }
  return value
}

/** 进程内直打 studio 路由（与真客户端同信封：错误 = {error:{code,message}}）。 */
export async function injectRoute(
  svc: StudioService, method: 'GET' | 'POST', url: string, body?: Record<string, unknown>,
): Promise<{ status: number; body: Record<string, unknown> }> {
  const res = await svc.http.app.inject({
    method,
    url,
    ...(body === undefined ? {} : { payload: JSON.stringify(body), headers: { 'content-type': 'application/json' } }),
  })
  const parsed = res.body ? (JSON.parse(res.body) as Record<string, unknown>) : {}
  return { status: res.statusCode, body: parsed }
}

