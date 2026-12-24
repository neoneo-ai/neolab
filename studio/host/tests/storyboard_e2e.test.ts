/**
 * storyboard_e2e.test.ts — 故事板链的端到端判据（进程内宿主 + 本地假 LLM 端点）：
 * 一段想法文本进 → 镜头表出 → 落画布 → 存成配方读回，六条腿全真跑：
 *
 * 1. 非流式路由：POST /studio/llm/storyboard —— 假端点回 canned JSON → shots 归一；
 *    回散文 → 显式 llm_storyboard_invalid（不静默回落散文）；
 * 2. SSE 路由（UI 腿进料）：POST /studio/llm/stream task=storyboard_shots ——
 *    收帧累计 → 解析 → shots 与非流式腿逐位一致；
 * 3. 画布往返：POST /studio/canvas/project（文本 + 故事板节点 + 连线 + shots）→
 *    GET 读回 —— shots / shotsRaw / 连线逐位落盘（metadata 整份透传）；
 * 4. MCP 工具：studio_storyboard_shots 回 items；studio_canvas_save 写画布 → project 读回；
 * 5. agent 会话全路径：__setLoopDeps 脚本化大脑（storyboard_shots → canvas_save → finish）
 *    → awaitTerminal succeeded → 画布有 shots + 会话日志序列 + 步骤账 + 审计账；
 * 6. 配方桥：POST /studio/recipes/from-storyboard 存配方（行首帧进 assets/）→
 *    director_spec 读回（帧复制进 input/）→ MCP studio_recipes_load 与路由同构（好名 + 坏名）。
 *
 * 确定性：大脑走 chatScript 注入（loop 的测试缝），工具内部的 chat 打本地假端点
 * （配置档 base_url 指它）——零真模型、零引擎。harness 三件套照抄：宿主引导
 * agent_loop.test、MCP 客户端 agent_tools.test、假端点 llm.test。
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import { createServer, type Server } from 'node:http'
import type { AddressInfo } from 'node:net'
import { Client } from '@modelcontextprotocol/sdk/client/index.js'
import { StreamableHTTPClientTransport } from '@modelcontextprotocol/sdk/client/streamableHttp.js'
import * as paths from '../src/core/paths.ts'
import * as sessions from '../src/core/agent/sessions.ts'
import * as agentRuns from '../src/core/agent/runs.ts'
import { __setLoopDeps, activeRunBusy, type LoopDeps } from '../src/core/agent/loop.ts'
import { readAudit } from '../src/core/agent/tools.ts'
import { parseStoryboardShots } from '../src/core/llm-tasks.ts'
import { createStudioHost, type StudioHost } from '../src/app.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

/** 镜头表 fixture：与 web lib/storyboard.ts / llm-tasks.test 同一份（parity 口径）。 */
const SHOTS = [
  { plot: '站台上，女孩回头。', size: '中景', camera: '缓推', duration_sec: 5 },
  { plot: '她的眼睛特写。', size: '特写', camera: '手持', duration_sec: 4 },
]
const SHOTS_JSON = JSON.stringify(SHOTS)
const PROSE = '好的，以下是镜头表：站台上，女孩回头。她的眼睛特写。'

/** 1×1 PNG（腿 6 的行首帧要一份盘上真文件）——recipes.test.ts 同一份。 */
const PNG_1X1 = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
  'base64',
)

/** 假端点的回文档：shots（canned JSON）/ prose（坏形状显式拒用）。 */
let fakeMode: 'shots' | 'prose' = 'shots'

interface FakeEndpoint {
  base: string
  close: () => Promise<void>
}

/** 本地假 LLM 端点：chat（JSON）与 streamChat（SSE）按请求体的 stream 位分档。 */
async function startFake(): Promise<FakeEndpoint> {
  const server: Server = createServer((req, res) => {
    const chunks: Buffer[] = []
    req.on('data', (c: Buffer) => chunks.push(c))
    req.on('end', () => {
      let body: Record<string, unknown> = {}
      try {
        body = JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}') as Record<string, unknown>
      } catch { /* 坏体按非流式走 */ }
      const content = fakeMode === 'prose' ? PROSE : SHOTS_JSON
      if (body.stream) {
        res.writeHead(200, { 'content-type': 'text/event-stream' })
        const third = Math.ceil(content.length / 3)
        for (const piece of [content.slice(0, third), content.slice(third, third * 2), content.slice(third * 2)]) {
          res.write(`data: {"choices":[{"delta":{"content":${JSON.stringify(piece)}}}]}\n\n`)
        }
        res.write('data: [DONE]\n\n')
        res.end()
        return
      }
      res.writeHead(200, { 'content-type': 'application/json' })
      res.end(JSON.stringify({
        choices: [{ message: { content } }],
        model: 'fake-storyboard',
        usage: { total_tokens: 42 },
      }))
    })
  })
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve))
  const port = (server.address() as AddressInfo).port
  return {
    base: `http://127.0.0.1:${port}/v1`,
    close: () => new Promise<void>((resolve) => {
      server.closeAllConnections?.()
      server.close(() => resolve())
    }),
  }
}

/** 按序回 JSON 动作的脚本化假 LLM（agent_loop.test 同款）。 */
function chatScript(replies: string[]): LoopDeps['chat'] {
  const queue = [...replies]
  return async (_messages, onChunk) => {
    const next = queue.shift() ?? '{"action":"finish","summary":"done"}'
    onChunk(next, 'content')
    return next
  }
}

function toolCall(name: string, args: Record<string, unknown> = {}): string {
  return JSON.stringify({ action: 'tool', tool: name, args })
}

function finishAction(summary = 'done'): string {
  return JSON.stringify({ action: 'finish', summary })
}

async function awaitTerminal(rid: string, timeoutMs = 8000): Promise<agentRuns.RunRecord> {
  const started = Date.now()
  for (;;) {
    const record = agentRuns.getRun(rid)
    if (record && agentRuns.TERMINAL_STATUSES.has(record.status)) {
      await awaitGateClear(timeoutMs)
      return record
    }
    if (Date.now() - started > timeoutMs) throw new Error(`run ${rid} 未在 ${timeoutMs}ms 内落终态`)
    await new Promise((resolve) => setTimeout(resolve, 20))
  }
}

async function awaitGateClear(timeoutMs = 4000): Promise<void> {
  const started = Date.now()
  while (activeRunBusy()) {
    if (Date.now() - started > timeoutMs) throw new Error('全局运行闸未在超时内清空')
    await new Promise((resolve) => setTimeout(resolve, 10))
  }
}

/** 画布 fixture：想法文本节点 + 故事板节点（shots / shotsRaw 已在 metadata）+ 连线。 */
function sbNodes(): Array<Record<string, unknown>> {
  return [
    {
      id: 'n-text', type: 'text', title: '想法', position: { x: 0, y: 0 }, width: 320, height: 240,
      metadata: { content: '一只猫走过站台' },
    },
    {
      id: 'n-sb', type: 'storyboard', title: '故事板', position: { x: 400, y: 0 }, width: 360, height: 480,
      metadata: { shots: SHOTS, shotsRaw: SHOTS_JSON },
    },
  ]
}

describe('故事板端到端（五条腿）', () => {
  let env: EnvSnapshot
  let tmp: string
  let host: StudioHost | null = null
  let client: Client | null = null
  let port = 0
  let fake: FakeEndpoint | null = null

  beforeEach(async () => {
    env = snapshotEnv()
    tmp = makeTmpDir('sb-e2e-')
    process.env.NEO_STUDIO_DATA = tmp
    process.env.APPDATA = path.join(tmp, 'anchor')
    paths.resetPathCache()
    fake = await startFake()
    fs.mkdirSync(paths.configsDir(), { recursive: true })
    fs.writeFileSync(path.join(paths.configsDir(), 'llm_config.json'), JSON.stringify({
      provider: 'deepseek', base_url: fake.base, api_key: 'sk-e2e-0123456789', model: 'fake-storyboard',
    }), 'utf8')
    host = await createStudioHost({})
    await host.studio.http.listen('127.0.0.1', 0)
    port = (host.studio.http.app.server.address() as AddressInfo).port
  })

  afterEach(async () => {
    __setLoopDeps(null)
    // 客户端的 SSE GET 流不关，host.close() 会挂在活连接上（agent_tools.test 同账）。
    await client?.close().catch(() => {})
    client = null
    await host?.close()
    host = null
    await fake?.close()
    fake = null
    restoreEnv(env)
    paths.resetPathCache()
    rmTmp(tmp)
    fakeMode = 'shots'
  })

  interface Injected { statusCode: number; payload: unknown; json: () => Record<string, unknown> }

  function inject(method: 'GET' | 'POST' | 'DELETE', url: string, body?: unknown): Promise<Injected> {
    const opts: Record<string, unknown> = { method, url }
    if (body !== undefined) {
      opts.payload = JSON.stringify(body)
      opts.headers = { 'content-type': 'application/json' }
    }
    return (host!.studio.http.app.inject as (o: Record<string, unknown>) => Promise<Injected>)(opts)
  }

  async function connectClient(): Promise<Client> {
    const next = new Client({ name: 'storyboard-e2e', version: '0.0.0' })
    await next.connect(new StreamableHTTPClientTransport(new URL(`http://127.0.0.1:${port}/mcp`)))
    client = next
    return next
  }

  /** SSE 收帧 → 正文累计（与前端 applyLlmFrame 同口径：meta 不进正文、kind 缺项按正文）。 */
  function accumulate(sse: string): string {
    let acc = ''
    for (const line of sse.split('\n')) {
      if (!line.startsWith('data: ')) continue
      const text = line.slice(6)
      if (text === '[DONE]') continue
      const frame = JSON.parse(text) as { text?: string; kind?: string; meta?: unknown }
      if (frame.meta) continue
      if ((frame.kind ?? 'content') === 'content') acc += String(frame.text ?? '')
    }
    return acc
  }

  it('腿 1 非流式路由：JSON → shots 归一；散文 → 显式 llm_storyboard_invalid', async () => {
    const ok = await inject('POST', '/studio/llm/storyboard', { prompt: '一只猫走过站台' })
    expect(ok.statusCode).toBe(200)
    const body = ok.json()
    expect(body.success).toBe(true)
    expect(body.shots).toEqual(SHOTS)
    expect(body.raw).toBe(SHOTS_JSON)
    expect(body.model).toBe('fake-storyboard')
    expect(body.usage).toEqual({ total_tokens: 42 })
    // 散文档：坏形状显式拒（不静默回落散文）
    fakeMode = 'prose'
    const bad = await inject('POST', '/studio/llm/storyboard', { prompt: '一只猫走过站台' })
    expect(bad.statusCode).toBe(400)
    expect(bad.json().code).toBe('llm_storyboard_invalid')
  })

  it('腿 2 SSE 路由（UI 腿进料）：收帧累计 → 解析 → 与非流式腿逐位一致', async () => {
    const res = await inject('POST', '/studio/llm/stream', { task: 'storyboard_shots', prompt: '一只猫走过站台' })
    expect(res.statusCode).toBe(200)
    const acc = accumulate(String(res.payload))
    expect(acc).toBe(SHOTS_JSON)
    expect(parseStoryboardShots(acc)).toEqual(SHOTS)
  })

  it('腿 3 画布往返：shots / shotsRaw / 连线逐位落盘，列表里认得出', async () => {
    const saved = await inject('POST', '/studio/canvas/project', {
      id: 'canvas-e2e-sb', title: '故事板 E2E',
      nodes: sbNodes(), connections: [{ fromNodeId: 'n-text', toNodeId: 'n-sb' }],
    })
    expect(saved.statusCode).toBe(200)
    expect(saved.json().id).toBe('canvas-e2e-sb')

    const read = await inject('GET', '/studio/canvas/project?id=canvas-e2e-sb')
    const project = (read.json() as unknown as { project: {
      nodes: Array<{ id: string; metadata: Record<string, unknown> }>
      connections: Array<Record<string, unknown>>
    } }).project
    const meta = project.nodes.find((n) => n.id === 'n-sb')?.metadata
    expect(meta?.shots).toEqual(SHOTS)
    expect(meta?.shotsRaw).toBe(SHOTS_JSON)
    expect(project.connections).toHaveLength(1)

    const list = await inject('GET', '/studio/canvas/list')
    const projects = list.json().projects as Array<{ id: string }>
    expect(projects.some((p) => p.id === 'canvas-e2e-sb')).toBe(true)
  })

  it('腿 4 MCP 工具：storyboard_shots 回 items；canvas_save 写画布 → project 读回', async () => {
    const mcp = await connectClient()
    const shots = await mcp.callTool({ name: 'studio_storyboard_shots', arguments: { prompt: '一只猫走过站台' } })
    expect(shots.isError ?? false).toBe(false)
    const parsed = JSON.parse(
      String((shots.content as Array<{ text?: string }>)?.[0]?.text ?? '{}'),
    ) as Record<string, unknown>
    expect(parsed.shots).toEqual(SHOTS)
    expect(parsed.model).toBe('fake-storyboard')

    // 写闸打开（缺省关）：canvas_save 落画布 → project 读回逐位一致
    host!.studio.config.update({ agent_writes: true })
    const saved = await mcp.callTool({
      name: 'studio_canvas_save',
      arguments: {
        id: 'canvas-e2e-mcp', title: 'MCP 故事板',
        nodes: sbNodes(), connections: [{ fromNodeId: 'n-text', toNodeId: 'n-sb' }],
      },
    })
    expect(saved.isError ?? false).toBe(false)
    const read = await inject('GET', '/studio/canvas/project?id=canvas-e2e-mcp')
    const project = (read.json() as unknown as { project: { nodes: Array<{ id: string; metadata: Record<string, unknown> }> } }).project
    expect(project.nodes.find((n) => n.id === 'n-sb')?.metadata.shots).toEqual(SHOTS)
  })

  it('腿 5 agent 会话全路径：脚本化大脑 → 镜头表 → 画布，日志 / 步骤 / 审计全有账', async () => {
    host!.studio.config.update({ agent_writes: true })
    __setLoopDeps({
      chat: chatScript([
        toolCall('studio_storyboard_shots', { prompt: '一只猫走过站台' }),
        toolCall('studio_canvas_save', {
          id: 'canvas-e2e-agent', title: 'agent 故事板',
          nodes: sbNodes(), connections: [{ fromNodeId: 'n-text', toNodeId: 'n-sb' }],
        }),
        finishAction('故事板落画布'),
      ]),
    })
    const started = await inject('POST', '/studio/agent/run', { goal: '把「一只猫走过站台」拆成故事板落到新画布' })
    expect(started.statusCode).toBe(201)
    const { session_id, run_id } = started.json() as { session_id: string; run_id: string }
    const record = await awaitTerminal(run_id)
    expect(record.status).toBe('succeeded')
    expect(record.summary).toBe('故事板落画布')

    // 画布：shots 落了
    const read = await inject('GET', '/studio/canvas/project?id=canvas-e2e-agent')
    const project = (read.json() as unknown as { project: { nodes: Array<{ id: string; metadata: Record<string, unknown> }> } }).project
    expect(project.nodes.find((n) => n.id === 'n-sb')?.metadata.shots).toEqual(SHOTS)

    // 会话日志：goal → action → tool_result → action → tool_result → action
    expect(sessions.readLog(session_id).map((entry) => entry.kind)).toEqual(
      ['goal', 'action', 'tool_result', 'action', 'tool_result', 'action'],
    )

    // 步骤账：两枚 tool_call 都在
    const calls = agentRuns.readSteps(run_id)
      .filter((step) => step.kind === 'tool_call')
      .map((step) => step.text)
    expect(calls.some((text) => text.startsWith('studio_storyboard_shots'))).toBe(true)
    expect(calls.some((text) => text.startsWith('studio_canvas_save'))).toBe(true)

    // 审计账：MCP 与循环同一份 auditToolCall，两枚工具都有行
    const audit = readAudit(50, 0)
    expect(audit.entries.some((row) => row.tool === 'studio_storyboard_shots')).toBe(true)
    expect(audit.entries.some((row) => row.tool === 'studio_canvas_save')).toBe(true)
  })

  it('腿 6 配方桥：from-storyboard 存配方 → director_spec 读回 → MCP studio_recipes_load 同构', async () => {
    // 行首帧：output 根一份真文件，frame 坐标指它
    fs.mkdirSync(paths.outRoot(), { recursive: true })
    fs.writeFileSync(path.join(paths.outRoot(), 'f1.png'), PNG_1X1)
    const shots = [{ ...SHOTS[0], frame: 'output/f1.png' }, SHOTS[1]]

    const saved = await inject('POST', '/studio/recipes/from-storyboard', {
      name: 'sb-e2e-bridge', title: '桥', shots,
    })
    expect(saved.statusCode).toBe(201)
    expect(saved.json()).toMatchObject({ success: true, name: 'sb-e2e-bridge', segments: 2, identity_images: 0 })

    // 配方落盘：段归一（prompt = 景别 · 运镜。plot），首帧进了 assets/
    const loaded = await inject('POST', '/studio/recipes/load', { name: 'sb-e2e-bridge' })
    const recipe = (loaded.json() as Record<string, unknown>).recipe as Record<string, unknown>
    const segments = recipe.segments as Array<Record<string, unknown>>
    expect(segments).toHaveLength(2)
    expect(segments[0].prompt).toBe('中景 · 缓推。站台上，女孩回头。')
    expect(segments[0].first_frame).toBe('f1.png')

    // director_spec：帧复制进 input/，ref_input 是相对名
    const spec = await inject('POST', '/studio/recipes/director_spec', { name: 'sb-e2e-bridge' })
    expect(spec.statusCode).toBe(200)
    const specBody = (spec.json() as Record<string, unknown>).spec as Record<string, unknown>
    const specSegments = specBody.segments as Array<Record<string, unknown>>
    expect(specSegments).toHaveLength(2)
    expect(specSegments[0].ref_input).toBeTruthy()
    expect(fs.existsSync(path.join(paths.inputRoot(), String(specSegments[0].ref_input)))).toBe(true)
    expect(specSegments[1].ref_input).toBeNull()

    // MCP：studio_recipes_load 与路由同构（剥 success 后深度相等）。
    // ref_input 单独看：两次 directorSpec 各自把 assets/ 复制进 input/，uniquePath 给第二发
    // 追加序号（f1.png → f1_1.png）—— 同一份素材、两个 input 名，parity 看形状不看这一位。
    const shape = (spec: Record<string, unknown>): unknown => ({
      ...spec,
      segments: (spec.segments as Array<Record<string, unknown>>).map((seg) => ({
        ...seg, ref_input: seg.ref_input ? 'x' : null,
      })),
    })
    const mcp = await connectClient()
    const tool = await mcp.callTool({ name: 'studio_recipes_load', arguments: { name: 'sb-e2e-bridge' } })
    expect(tool.isError ?? false).toBe(false)
    const toolBody = JSON.parse(
      String((tool.content as Array<{ text?: string }>)?.[0]?.text ?? '{}'),
    ) as Record<string, unknown>
    expect(shape(toolBody.spec as Record<string, unknown>)).toEqual(shape(specBody))

    // 坏名：路由 400 recipes_spec_rejected，工具同码（mcp 层只接 AgentToolError）
    const bad = await inject('POST', '/studio/recipes/director_spec', { name: 'nope' })
    expect(bad.statusCode).toBe(400)
    expect(bad.json().code).toBe('recipes_spec_rejected')
    const badTool = await mcp.callTool({ name: 'studio_recipes_load', arguments: { name: 'nope' } })
    const badBody = JSON.parse(
      String((badTool.content as Array<{ text?: string }>)?.[0]?.text ?? '{}'),
    ) as Record<string, unknown>
    expect(badTool.isError ?? false).toBe(true)
    expect(badBody.code).toBe('recipes_spec_rejected')
  })
})