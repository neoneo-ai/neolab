/**
 * MCP server 插件（阶段 3.1）：把 agent 工具注册表挂成 Streamable HTTP 服务。
 *
 * 形态定夺（设计稿 §2）：宿主内嵌、路径 `/mcp`、鉴权走现成 onRequest 闸门
 * （`API_PATHS` 含 `/mcp`，非回环对端必须带 token）；会话进程内 Map 管
 * （一会话一 McpServer + transport，`mcp-session-id` 头认会话）。
 * **dsh 只是客户端之一** —— studio 依赖图不进 dsh 系包，MCP 是唯一契约。
 */
import type { Context } from '@deepseek-ai/cordis'
import { randomUUID } from 'node:crypto'
import type { IncomingMessage, ServerResponse } from 'node:http'
import { Server } from '@modelcontextprotocol/sdk/server/index.js'
import { StreamableHTTPServerTransport } from '@modelcontextprotocol/sdk/server/streamableHttp.js'
import { CallToolRequestSchema, ListToolsRequestSchema } from '@modelcontextprotocol/sdk/types.js'
import { AgentToolError, auditToolCall, listAgentTools } from '../core/agent/tools.ts'
import { APP_NAME, APP_VERSION } from '../core/version.ts'
import { studioOf } from '../kernel/seam.ts'
import type { StudioService } from '../kernel/studio.ts'

type Transport = StreamableHTTPServerTransport

/**
 * 一会话一台 server：工具清单从注册表现映（注册表是唯一真源，不手工编排第二份）。
 * 走低层 `Server` 而不是 `McpServer`：后者的 registerTool 只吃 zod schema，
 * 注册表的入参是纯 JSON Schema（MCP 线上的形状），低层 handler 直收直发。
 */
function buildServer(svc: StudioService): Server {
  const server = new Server(
    { name: `${APP_NAME}-agent`, version: APP_VERSION },
    { capabilities: { tools: {} } },
  )
  server.setRequestHandler(ListToolsRequestSchema, () => ({
    tools: listAgentTools().map(({ name, description, inputSchema }) => ({ name, description, inputSchema })),
  }))
  server.setRequestHandler(CallToolRequestSchema, async (req) => {
    const { name, arguments: args } = req.params
    const tool = listAgentTools().find((candidate) => candidate.name === name)
    if (!tool) {
      return {
        content: [{ type: 'text', text: JSON.stringify({ code: 'tool_not_found', error: `没有这个工具：${name}` }) }],
        isError: true,
      }
    }
      const params = (args ?? {}) as Record<string, unknown>
      const started = Date.now()
      try {
        const payload = await tool.run(svc, params)
        auditToolCall(tool.name, true, 'ok', Date.now() - started, params, tool.auditDetail?.(payload, params))
        return {
          content: [{ type: 'text', text: JSON.stringify(payload) }],
          structuredContent: payload,
        }
      } catch (exc) {
      // 显式工具失败 = isError + 与路由同源的 code；未接住的异常照旧抛（500 信封口径）。
      if (!(exc instanceof AgentToolError)) throw exc
      auditToolCall(tool.name, false, exc.code, Date.now() - started, params)
      return {
        content: [{ type: 'text', text: JSON.stringify({ code: exc.code, error: exc.message }) }],
        isError: true,
      }
    }
  })
  return server
}

function rpcError(res: ServerResponse, status: number, code: number, message: string): void {
  if (res.headersSent) {
    res.end()
    return
  }
  res.writeHead(status, { 'content-type': 'application/json; charset=utf-8' })
  res.end(JSON.stringify({ jsonrpc: '2.0', error: { code, message }, id: null }))
}

export const mcpPlugin = {
  name: 'studio-mcp',
  inject: ['studio'],
  apply(ctx: Context): void {
    const svc = studioOf(ctx)
    const transports = new Map<string, Transport>()

    const sessionOf = (req: IncomingMessage): Transport | null => {
      const id = String(req.headers['mcp-session-id'] ?? '')
      return id ? (transports.get(id) ?? null) : null
    }

    const newSession = async (): Promise<Transport> => {
      // 会话 id 预生成并立刻入 Map：SDK 的 sessionIdGenerator 是 initialize 时才回调，
      // 拿构造期的 transport.sessionId 入表会拿到空 —— 第二发（notifications/initialized）
      // 带着 mcp-session-id 进来就找不到会话。
      const sid = randomUUID()
      const transport = new StreamableHTTPServerTransport({ sessionIdGenerator: () => sid })
      transports.set(sid, transport)
      transport.onclose = () => {
        transports.delete(sid)
      }
      await buildServer(svc).connect(transport)
      return transport
    }

    // POST：initialize 建会话；其余请求认 mcp-session-id 进对应 transport。
    svc.http.app.post('/mcp', (req, reply) => {
      reply.hijack() // 响应体由 transport 直写 reply.raw，Fastify 不再插手
      void (async () => {
        let body: unknown = {}
        const raw = String(req.body ?? '')
        if (raw.trim()) {
          try {
            body = JSON.parse(raw)
          } catch {
            rpcError(reply.raw, 400, -32700, 'parse error')
            return
          }
        }
        const existing = sessionOf(req.raw)
        if (existing) {
          await existing.handleRequest(req.raw, reply.raw, body)
          return
        }
        const method = (body as { method?: unknown } | null)?.method
        if (method !== 'initialize') {
          rpcError(reply.raw, 400, -32000, 'Bad Request: Session not initialized')
          return
        }
        const transport = await newSession()
        await transport.handleRequest(req.raw, reply.raw, body)
      })().catch((exc: unknown) => {
        rpcError(reply.raw, 500, -32603, String(exc))
      })
    })

    // GET：会话内 SSE 流（server→client 消息）；DELETE：收会话。
    svc.http.app.get('/mcp', (req, reply) => {
      reply.hijack()
      const transport = sessionOf(req.raw)
      if (!transport) {
        rpcError(reply.raw, 400, -32000, 'Bad Request: Session not initialized')
        return
      }
      void transport.handleRequest(req.raw, reply.raw).catch((exc: unknown) => {
        rpcError(reply.raw, 500, -32603, String(exc))
      })
    })

    svc.http.app.delete('/mcp', (req, reply) => {
      reply.hijack()
      const transport = sessionOf(req.raw)
      if (!transport) {
        rpcError(reply.raw, 400, -32000, 'Bad Request: Session not initialized')
        return
      }
      void transport.handleRequest(req.raw, reply.raw).catch((exc: unknown) => {
        rpcError(reply.raw, 500, -32603, String(exc))
      })
    })
  },
}