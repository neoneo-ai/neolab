/**
 * provider 域工具定义块（studio_providers / studio_tela_serve / studio_comfyui）：
 * 管理腿住 ../../providers/{tela_serve,comfyui}.ts，闸住 ../toolkit.ts —— 这里只持定义。
 */
import * as settings from '../../settings.ts'
import { providerConfig } from '../../providers/config.ts'
import { comfyuiProcStatus, startComfyuiProc, stopComfyuiProc } from '../../providers/comfyui_serve.ts'
import { startTelaServe, stopTelaServe, telaServeStatus } from '../../providers/tela_serve.ts'
import * as paths from '../../paths.ts'
import { SHELL_TIMEOUT_MAX_MS } from '../shell.ts'
import { AgentToolError, type AgentTool, injectRoute, requireWrites } from '../toolkit.ts'

export const PROVIDER_TOOLS: AgentTool[] = [
  {
    name: 'studio_providers',
    description: 'provider 注册表状态面（neolab / tela / comfyui 各家可用性与降级明账）：与 GET /studio/providers 同构。生成选家是显式的（studio_gen_video 的 provider 位），永不自动路由；不可用 = 显式失败码。',
    inputSchema: { type: 'object', properties: {} },
    run: async (svc) => {
      const out = await injectRoute(svc, 'GET', '/studio/providers')
      if (out.status >= 400) {
        throw new AgentToolError('providers_status_failed', `provider 状态面失败：HTTP ${out.status}`)
      }
      return out.body
    },
  },
  {
    name: 'studio_tela_serve',
    description: 'tela serve 常驻进程管理腿（写闸）：action = start / stop / status / set。start 按台架腿同口径参数起常驻进程并等就绪（/readyz 容错读 /health）；stop 杀整棵进程树；status = 探针 + 活没活 + 日志尾；set 写 tela_mode / tela_exe / tela_serve_port（破口径：这三格原是人写）。',
    inputSchema: {
      type: 'object',
      properties: {
        action: { type: 'string', description: 'start / stop / status / set（缺省 status）' },
        ready_timeout_ms: { type: 'number', description: `start 就绪等待毫秒（缺省 300000，上限 ${SHELL_TIMEOUT_MAX_MS}）` },
        tela_mode: { type: 'string', description: 'set：tela 形态（cli / serve）' },
        tela_exe: { type: 'string', description: 'set：tela.exe 绝对路径' },
        tela_serve_port: { type: 'integer', description: 'set：tela serve 端口' },
      },
    },
    run: async (svc, args) => {
      requireWrites(svc)
      const action = String(args.action ?? 'status').trim() || 'status'
      if (action === 'set') {
        const patch: Record<string, unknown> = {}
        if (args.tela_mode !== undefined && args.tela_mode !== null) patch.tela_mode = args.tela_mode
        if (args.tela_exe !== undefined && args.tela_exe !== null) patch.tela_exe = args.tela_exe
        if (args.tela_serve_port !== undefined && args.tela_serve_port !== null) patch.tela_serve_port = args.tela_serve_port
        if (Object.keys(patch).length === 0) {
          throw new AgentToolError('tela_serve_set_empty', 'set 至少给 tela_mode / tela_exe / tela_serve_port 之一')
        }
        try {
          settings.update(patch)
        } catch (exc) {
          const err = exc as { code?: string; message?: string }
          throw new AgentToolError(err.code ?? 'settings_update_failed', err.message ?? String(exc))
        }
        return { set: Object.keys(patch) }
      }
      const cfg = providerConfig((svc.config.current() ?? {}) as Record<string, unknown>)
      if (action === 'start') {
        let readyTimeoutMs = 300_000
        if (args.ready_timeout_ms !== undefined && args.ready_timeout_ms !== null) {
          const n = Number(args.ready_timeout_ms)
          if (!Number.isFinite(n) || n < 1 || n > SHELL_TIMEOUT_MAX_MS) {
            throw new AgentToolError('shell_timeout_invalid', `ready_timeout_ms 须为 1..${SHELL_TIMEOUT_MAX_MS} 的数：${String(args.ready_timeout_ms)}`)
          }
          readyTimeoutMs = Math.trunc(n)
        }
        const result = await startTelaServe(cfg, paths.modelRoot(), paths.outRoot(), readyTimeoutMs)
        if (!result.ok) throw new AgentToolError(result.code, result.message)
        return result
      }
      if (action === 'stop') {
        const result = stopTelaServe()
        if (!result.ok) throw new AgentToolError(result.code, result.message)
        return result
      }
      if (action === 'status') {
        return telaServeStatus(cfg)
      }
      throw new AgentToolError('tela_serve_action_invalid', `action 只认 start / stop / status / set：${action}`)
    },
    auditDetail: (result, args) => ({ action: String(args.action ?? 'status'), ok: result.ok !== false }),
  },
  {
    name: 'studio_comfyui',
    description: 'ComfyUI 常驻进程管理腿（写闸；用户自管实例红线不变：只拉用户点名的启动入口，Studio 零 vendor、永不替用户 bind）：action = start / stop / status / set。start 按 comfyui_exe 拉起（--port 跟 base_url 端口段）并等就绪（/system_stats）；stop 杀我们拉起的进程树；status = 探针 + 活没活 + 日志尾；set 写 comfyui_exe。',
    inputSchema: {
      type: 'object',
      properties: {
        action: { type: 'string', description: 'start / stop / status / set（缺省 status）' },
        ready_timeout_ms: { type: 'number', description: `start 就绪等待毫秒（缺省 300000，上限 ${SHELL_TIMEOUT_MAX_MS}）` },
        comfyui_exe: { type: 'string', description: 'set：启动入口绝对路径（python.exe / launcher）' },
      },
    },
    run: async (svc, args) => {
      requireWrites(svc)
      const action = String(args.action ?? 'status').trim() || 'status'
      if (action === 'set') {
        const exe = args.comfyui_exe === undefined || args.comfyui_exe === null ? null : String(args.comfyui_exe).trim()
        if (exe === null) {
          throw new AgentToolError('comfyui_set_empty', 'set 要收 comfyui_exe')
        }
        try {
          settings.update({ comfyui_exe: exe })
        } catch (exc) {
          const err = exc as { code?: string; message?: string }
          throw new AgentToolError(err.code ?? 'settings_update_failed', err.message ?? String(exc))
        }
        return { set: ['comfyui_exe'] }
      }
      const cfg = providerConfig((svc.config.current() ?? {}) as Record<string, unknown>)
      if (action === 'start') {
        let readyTimeoutMs = 300_000
        if (args.ready_timeout_ms !== undefined && args.ready_timeout_ms !== null) {
          const n = Number(args.ready_timeout_ms)
          if (!Number.isFinite(n) || n < 1 || n > SHELL_TIMEOUT_MAX_MS) {
            throw new AgentToolError('shell_timeout_invalid', `ready_timeout_ms 须为 1..${SHELL_TIMEOUT_MAX_MS} 的数：${String(args.ready_timeout_ms)}`)
          }
          readyTimeoutMs = Math.trunc(n)
        }
        const result = await startComfyuiProc(cfg, readyTimeoutMs)
        if (!result.ok) throw new AgentToolError(result.code, result.message)
        return result
      }
      if (action === 'stop') {
        const result = stopComfyuiProc()
        if (!result.ok) throw new AgentToolError(result.code, result.message)
        return result
      }
      if (action === 'status') {
        return comfyuiProcStatus(cfg)
      }
      throw new AgentToolError('comfyui_action_invalid', `action 只认 start / stop / status / set：${action}`)
    },
    auditDetail: (result, args) => ({ action: String(args.action ?? 'status'), ok: result.ok !== false }),
  },
]