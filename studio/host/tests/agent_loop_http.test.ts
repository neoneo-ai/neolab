/**
 * Agent 循环全链路自动化判据（假 LLM 端点层）：
 *
 * 与 `agent_loop.test.ts`（注入缝直打状态机）不同，这一份**不绕过 `streamChat`** ——
 * vitest 内起一个本地 OpenAI 兼容 mock server（`node:http`，SSE 帧按 OpenAI 流式形状回），
 * `llm_config.json` 指过去，经 HTTP 路由发起运行，断言真实接线全链路：
 * 流式请求体（stream:true + 脚本帧累积成决策文本）/ 运行记录 / 步骤落盘 / SSE 补发 /
 * 取消 / 全局单运行 409 / 任务中心 provider 行 / 审计 jsonl。
 *
 * 无密钥、无 GPU、无外网 —— CI 默认可跑。
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { createServer, type Server } from 'node:http'
import type { AddressInfo } from 'node:net'
import fs from 'node:fs'
import path from 'node:path'
import * as paths from '../src/core/paths.ts'
import * as agentRuns from '../src/core/agent/runs.ts'
import { createStudioHost, type StudioHost } from '../src/app.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

interface FakeReply {
  text: string
  delayMs?: number
}

interface FakeLlm {
  url: string
  /** 收到的请求体（断言 stream:true 与 messages 形状）。 */
  requests: Array<Record<string, unknown>>
  close(): Promise<void>
}

/** 本地 OpenAI 兼容 mock：按脚本回 SSE 流式帧（`delta.content` + `[DONE]`）。 */
async function startFakeLlm(replies: FakeReply[]): Promise<FakeLlm> {
  const queue = [...replies]
  const requests: Array<Record<string, unknown>> = []
  const server: Server = createServer((req, res) => {
    let body = ''
    req.on('data', (chunk) => { body += String(chunk) })
    req.on('end', () => {
      let parsed: Record<string, unknown> = {}
      try {
        parsed = JSON.parse(body) as Record<string, unknown>
      } catch { /* 坏请求体照记，断言侧自己判 */ }
      requests.push(parsed)
      const reply = queue.shift() ?? { text: '{"action":"finish","summary":"done"}' }
      const send = (): void => {
        res.writeHead(200, { 'content-type': 'text/event-stream' })
        res.write(`data: ${JSON.stringify({ choices: [{ delta: { content: reply.text } }] })}\n\n`)
        res.write('data: [DONE]\n\n')
        res.end()
      }
      if (reply.delayMs && reply.delayMs > 0) setTimeout(send, reply.delayMs)
      else send()
    })
  })
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve))
  const port = (server.address() as AddressInfo).port
  return {
    url: `http://127.0.0.1:${port}/v1`,
    requests,
    close: () => new Promise<void>((resolve) => { server.close(() => resolve()) }),
  }
}

async function awaitTerminal(rid: string, timeoutMs = 8000): Promise<agentRuns.RunRecord> {
  const started = Date.now()
  for (;;) {
    const record = agentRuns.getRun(rid)
    if (record && agentRuns.TERMINAL_STATUSES.has(record.status)) return record
    if (Date.now() - started > timeoutMs) throw new Error(`run ${rid} 未在 ${timeoutMs}ms 内落终态`)
    await new Promise((resolve) => setTimeout(resolve, 20))
  }
}

describe('agent 循环全链路（假 LLM 端点）', () => {
  let env: EnvSnapshot
  let tmp: string
  let host: StudioHost | null = null
  let fake: FakeLlm | null = null

  beforeEach(async () => {
    env = snapshotEnv()
    tmp = makeTmpDir('agent-http-')
    process.env.NEO_STUDIO_DATA = tmp
    process.env.APPDATA = path.join(tmp, 'anchor')
    paths.resetPathCache()
    fs.mkdirSync(paths.configsDir(), { recursive: true })
    host = await createStudioHost({})
  })

  afterEach(async () => {
    await fake?.close()
    fake = null
    await host?.close()
    host = null
    restoreEnv(env)
    paths.resetPathCache()
    rmTmp(tmp)
  })

  /** 把 LLM 档钉到假端点（custom 档不收密钥，isReady 恒真）。 */
  async function pointLlmAtFake(replies: FakeReply[]): Promise<FakeLlm> {
    fake = await startFakeLlm(replies)
    fs.writeFileSync(path.join(paths.configsDir(), 'llm_config.json'), JSON.stringify({
      provider: 'custom', base_url: fake.url, api_key: '', model: 'fake-model',
    }), 'utf8')
    return fake
  }

  function inject(method: 'GET' | 'POST' | 'DELETE', url: string, body?: unknown) {
    const init: Record<string, unknown> = { method, url }
    if (body !== undefined) {
      init.payload = JSON.stringify(body)
      init.headers = { 'content-type': 'application/json' }
    }
    return (host!.studio.http.app.inject as (o: Record<string, unknown>) =>
      Promise<{ statusCode: number; json: () => unknown }>)
      (init) as Promise<{ statusCode: number; json: () => unknown }>
  }

  it('全链路：stream:true 真实接线 + 决策累积成动作 + 落盘账 + 任务中心 neolab-agent 行', async () => {
    const llm = await pointLlmAtFake([
      { text: JSON.stringify({ action: 'tool', tool: 'studio_settings_get', args: {} }) },
      { text: JSON.stringify({ action: 'finish', summary: '读完了设置' }) },
    ])
    const started = await inject('POST', '/studio/agent/run', { goal: '读一份设置并收尾' })
    expect(started.statusCode).toBe(201)
    const { session_id, run_id } = started.json() as { session_id: string; run_id: string }
    const record = await awaitTerminal(run_id)
    expect(record.status).toBe('succeeded')
    expect(record.summary).toBe('读完了设置')

    // 流式接线判据：两发都是 stream:true，messages 带系统位与目标位。
    expect(llm.requests.length).toBe(2)
    for (const request of llm.requests) {
      expect(request.stream).toBe(true)
      expect(request.model).toBe('fake-model')
      const messages = request.messages as Array<{ role: string }>
      expect(messages[0].role).toBe('system')
    }

    // 步骤落盘：收尾整段 llm 记录在（live 帧不落盘）。
    const steps = agentRuns.readSteps(run_id)
    const llmSteps = steps.filter((step) => step.kind === 'llm')
    expect(llmSteps.length).toBe(2)
    expect(llmSteps.every((step) => step.text.includes('"action"'))).toBe(true)

    // 任务中心：终态一条 provider = neolab-agent 的明账行。
    const tasks = await inject('GET', '/studio/tasks?limit=20')
    const rows = (tasks.json() as { rows: Array<Record<string, unknown>> }).rows
    const agentRow = rows.find((row) => String(row.job_id ?? '') === `agent-${run_id}`)
    expect(agentRow).toBeTruthy()
    expect(agentRow!.provider).toBe('neolab-agent')
    expect(agentRow!.status).toBe('succeeded')

    // 审计：工具调用进 agent-audit.jsonl（与 MCP 同一份账）。
    const audit = fs.readFileSync(path.join(paths.logsDir(), 'agent-audit.jsonl'), 'utf8')
      .trim().split('\n').map((line) => JSON.parse(line) as Record<string, unknown>)
    expect(audit.some((row) => row.tool === 'studio_settings_get' && row.ok === true)).toBe(true)
    expect(session_id).toBeTruthy()
  })

  it('取消：步间生效停循环（经 HTTP 取消路由）', async () => {
    await pointLlmAtFake([{ text: '{"action":"finish","summary":"late"}', delayMs: 400 }])
    const started = await inject('POST', '/studio/agent/run', { goal: '慢决策' })
    const { run_id } = started.json() as { run_id: string }
    const cancelled = await inject('POST', `/studio/agent/runs/${run_id}/cancel`)
    expect(cancelled.statusCode).toBe(200)
    const record = await awaitTerminal(run_id)
    expect(record.status).toBe('cancelled')
  })

  it('全局单运行：在飞时第二发显式 409 agent_run_busy', async () => {
    await pointLlmAtFake([
      { text: '{"action":"finish","summary":"first"}', delayMs: 350 },
      { text: '{"action":"finish","summary":"second"}' },
    ])
    const first = await inject('POST', '/studio/agent/run', { goal: '第一发' })
    expect(first.statusCode).toBe(201)
    const second = await inject('POST', '/studio/agent/run', { goal: '第二发' })
    expect(second.statusCode).toBe(409)
    expect((second.json() as { error?: { code?: string } }).error?.code).toBe('agent_run_busy')
    const record = await awaitTerminal((first.json() as { run_id: string }).run_id)
    expect(record.status).toBe('succeeded')
  })

  it('解析失败端到端：畸形回复纠错重试 ×2 用尽显式 agent_action_parse_failed', async () => {
    // 首发 + 两次纠错重试都喂畸形文本（重试上限用尽才落显式码）。
    await pointLlmAtFake([{ text: 'oops' }, { text: 'oops' }, { text: 'oops' }])
    const started = await inject('POST', '/studio/agent/run', { goal: '一直畸形' })
    const { run_id } = started.json() as { run_id: string }
    const record = await awaitTerminal(run_id)
    expect(record.status).toBe('failed')
    expect(record.code).toBe('agent_action_parse_failed')
  })

  it('SSE 补发：终态运行连 events 路由收到全部落盘步骤 + final', async () => {
    await pointLlmAtFake([
      { text: '{"action":"tool","tool":"studio_settings_get","args":{}}' },
      { text: '{"action":"finish","summary":"ok"}' },
    ])
    const started = await inject('POST', '/studio/agent/run', { goal: '连流回看' })
    const { run_id } = started.json() as { run_id: string }
    await awaitTerminal(run_id)
    const res = await host!.studio.http.app.inject({ method: 'GET', url: `/studio/agent/runs/${run_id}/events` })
    expect(res.statusCode).toBe(200)
    const body = String(res.body)
    expect(body).toContain('event: step')
    expect(body).toContain('event: final')
    // 补发里只有落盘账（llm / tool_call / tool_result），没有 live 碎片。
    expect(body).not.toContain('llm_live')
  })

  it('带技能全链路：正文进系统位（真实 streamChat 接线）；点名不存在显式 404', async () => {
    const dir = path.join(paths.skillsDir(), 'custom', 'http_probe_skill')
    fs.mkdirSync(dir, { recursive: true })
    fs.writeFileSync(path.join(dir, 'skill.md'), [
      '---', 'name: http_probe_skill', 'cn_name: HTTP 探针技能', 'category: image_enhance', '---', '', 'HTTP PROBE BODY',
    ].join('\n'), 'utf8')
    fs.writeFileSync(path.join(dir, 'config.json'), JSON.stringify({
      title: 'HTTP 探针技能', desc: '', category: 'image_enhance', defaults: { steps: 4 },
    }), 'utf8')
    await pointLlmAtFake([{ text: '{"action":"finish","summary":"ok"}' }])

    // 点名不存在：显式 404 skills_not_found（与路由同码），不进循环。
    const bad = await inject('POST', '/studio/agent/run', { goal: '试一个不存在的技能', skill: 'nope' })
    expect(bad.statusCode).toBe(404)
    expect((bad.json() as { error?: { code?: string } }).error?.code).toBe('skills_not_found')

    const started = await inject('POST', '/studio/agent/run', { goal: '绑技能收尾', skill: 'http_probe_skill' })
    expect(started.statusCode).toBe(201)
    const { run_id } = started.json() as { run_id: string }
    const record = await awaitTerminal(run_id)
    expect(record.status).toBe('succeeded')
    expect(record.skill).toBe('http_probe_skill')
    // 真实接线：假端点收到的系统位带技能正文与默认参数。
    const messages = (fake!.requests[0]?.messages ?? []) as Array<{ role: string; content: string }>
    expect(messages[0]?.role).toBe('system')
    const systemText = String(messages[0]?.content ?? '')
    expect(systemText).toContain('HTTP PROBE BODY')
    expect(systemText).toContain('"steps":4')
  })

  it('带模型 / 推理强度覆盖全链路：请求体带覆盖位', async () => {
    await pointLlmAtFake([{ text: '{"action":"finish","summary":"ok"}' }])
    const started = await inject('POST', '/studio/agent/run', {
      goal: '覆盖档位收尾', model: 'override-model', reasoning_effort: 'high',
    })
    expect(started.statusCode).toBe(201)
    const { run_id } = started.json() as { run_id: string }
    const record = await awaitTerminal(run_id)
    expect(record.status).toBe('succeeded')
    const request = fake!.requests[0] as Record<string, unknown>
    expect(request.model).toBe('override-model')
    expect(request.reasoning_effort).toBe('high')
  })
})