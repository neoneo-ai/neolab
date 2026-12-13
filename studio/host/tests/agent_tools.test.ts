/**
 * Agent 工具判据（阶段 3.1）：MCP 协议面（SDK 客户端直驱）+ 与 HTTP 路由的同构对照。
 *
 * 对照口径（设计稿 §5「阶段 3 的 parity」）：同一输入下，工具输出与对应路由输出
 * 结构 / 错误码逐字一致 —— 路由侧剥 `success` 位与 neo_token 查询参数后深度相等。
 * 环境隔离同 routes.test：数据根与锚点都钉进临时目录。
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import type { AddressInfo } from 'node:net'
import fs from 'node:fs'
import path from 'node:path'
import { Client } from '@modelcontextprotocol/sdk/client/index.js'
import { StreamableHTTPClientTransport } from '@modelcontextprotocol/sdk/client/streamableHttp.js'
import * as paths from '../src/core/paths.ts'
import { AGENT_TOOLS, stripToken } from '../src/core/agent_tools.ts'
import { createStudioHost, type StudioHost } from '../src/app.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

const TOOL_NAMES = [
  'studio_info', 'studio_caps', 'studio_media_list', 'studio_media_text',
  'studio_prompts_list', 'studio_prompts_load', 'studio_recipes_list',
  'studio_canvas_list', 'studio_canvas_get', 'studio_tasks_list',
  'studio_models_list', 'studio_settings_get',
]

describe('agent 工具（MCP 3.1 只读批）', () => {
  let env: EnvSnapshot
  let tmp: string
  let host: StudioHost | null = null
  let client: Client | null = null
  let port = 0

  beforeEach(async () => {
    env = snapshotEnv()
    tmp = makeTmpDir('agent-')
    process.env.NEO_STUDIO_DATA = tmp
    process.env.APPDATA = path.join(tmp, 'anchor')
    paths.resetPathCache()
    host = await createStudioHost({})
    await host.studio.http.listen('127.0.0.1', 0)
    port = (host.studio.http.app.server.address() as AddressInfo).port
  })

  afterEach(async () => {
    // 客户端的 SSE GET 流不关，host.close() 会挂在活连接上（hook 超时）。
    await client?.close().catch(() => {})
    client = null
    await host?.close()
    host = null
    restoreEnv(env)
    paths.resetPathCache()
    rmTmp(tmp)
  })

  async function connectClient(): Promise<Client> {
    const next = new Client({ name: 'agent-tools-test', version: '0.0.0' })
    await next.connect(new StreamableHTTPClientTransport(new URL(`http://127.0.0.1:${port}/mcp`)))
    client = next
    return next
  }

  function inject(method: 'GET' | 'POST', url: string) {
    return host!.studio.http.app.inject({ method, url })
  }

  /** callTool 的返回在 SDK 类型上是宽口径：取 isError + 内容里的 code 走这一发。 */
  function toolFailure(res: unknown): { isError: boolean; code: string } {
    const typed = res as { isError?: boolean; content?: Array<{ text?: string }> }
    const first = typed.content?.[0]?.text ?? '{}'
    return { isError: Boolean(typed.isError), code: (JSON.parse(first) as { code?: string }).code ?? '' }
  }

  it('注册表：12 枚只读工具、名字不重、入参都是 object schema', () => {
    expect(AGENT_TOOLS.map((tool) => tool.name).sort()).toEqual([...TOOL_NAMES].sort())
    for (const tool of AGENT_TOOLS) {
      expect(tool.inputSchema.type, tool.name).toBe('object')
      expect(tool.description.length, tool.name).toBeGreaterThan(0)
    }
  })

  it('tools/list 与注册表逐字一致；studio_info 与 /studio/info 同构', async () => {
    const client = await connectClient()
    const listed = await client.listTools()
    expect(listed.tools.map((tool) => tool.name).sort()).toEqual([...TOOL_NAMES].sort())

    const info = await client.callTool({ name: 'studio_info', arguments: {} })
    const payload = info.structuredContent as Record<string, unknown>
    const route = await inject('GET', '/studio/info')
    const routeBody = route.json() as Record<string, unknown>
    delete routeBody.success
    expect(payload.engine_state).toBe('failed')
    expect(payload.data_dir).toBe(path.resolve(tmp))
    expect(payload.caps).toBeTruthy()
    expect(Object.keys(payload).sort()).toEqual(Object.keys(routeBody).sort())
    await client.close()
  })

  it('studio_media_list 与 GET /studio/media/list 同构（剥 success 与 neo_token 后深度相等）', async () => {
    fs.mkdirSync(paths.outRoot(), { recursive: true })
    fs.writeFileSync(path.join(paths.outRoot(), 'a.png'), Buffer.from([0x89, 0x50, 0x4e, 0x47]))
    fs.writeFileSync(path.join(paths.outRoot(), 'note.txt'), 'hello agent')
    const client = await connectClient()
    const res = await client.callTool({ name: 'studio_media_list', arguments: { id: 'output', limit: 10 } })
    const route = await inject('GET', '/studio/media/list?id=output&limit=10')
    const routeBody = stripToken(route.json()) as Record<string, unknown>
    delete routeBody.success
    expect(res.structuredContent).toEqual(routeBody)
    await client.close()
  })

  it('显式失败 = isError + 与路由同源 code（media_text 类型闸 / prompts_load 空名）', async () => {
    fs.mkdirSync(paths.outRoot(), { recursive: true })
    fs.writeFileSync(path.join(paths.outRoot(), 'a.png'), Buffer.from([0x89, 0x50, 0x4e, 0x47]))
    const client = await connectClient()
    const badText = toolFailure(await client.callTool({ name: 'studio_media_text', arguments: { id: 'output/a.png' } }))
    expect(badText.isError).toBe(true)
    expect(badText.code).toBe('media_text_type_unsupported')
    const emptyName = toolFailure(await client.callTool({ name: 'studio_prompts_load', arguments: { name: '  ' } }))
    expect(emptyName.isError).toBe(true)
    expect(emptyName.code).toBe('prompts_name_missing')
    const unknown = toolFailure(await client.callTool({ name: 'studio_no_such_tool', arguments: {} }))
    expect(unknown.isError).toBe(true)
    expect(unknown.code).toBe('tool_not_found')
    await client.close()
  })

  it('审计落盘：每次调用一行（tool / ok / code / ms / 参数摘要）', async () => {
    const client = await connectClient()
    await client.callTool({ name: 'studio_tasks_list', arguments: {} })
    await client.callTool({ name: 'studio_prompts_load', arguments: { name: '' } })
    const lines = fs.readFileSync(path.join(paths.logsDir(), 'agent-audit.jsonl'), 'utf8').trim().split('\n')
    expect(lines.length).toBe(2)
    const first = JSON.parse(lines[0] as string) as Record<string, unknown>
    expect(first.tool).toBe('studio_tasks_list')
    expect(first.ok).toBe(true)
    expect(first.code).toBe('ok')
    const second = JSON.parse(lines[1] as string) as Record<string, unknown>
    expect(second.tool).toBe('studio_prompts_load')
    expect(second.ok).toBe(false)
    expect(second.code).toBe('prompts_name_missing')
    await client.close()
  })

  it('studio_settings_get 与 GET /studio/settings 同构（只读子集，不含密钥位）', async () => {
    const client = await connectClient()
    const res = await client.callTool({ name: 'studio_settings_get', arguments: {} })
    const route = await inject('GET', '/studio/settings')
    const routeBody = route.json() as Record<string, unknown>
    delete routeBody.success
    expect(res.structuredContent).toEqual(routeBody)
    expect(JSON.stringify(res.structuredContent)).not.toContain('api_key')
    await client.close()
  })
})