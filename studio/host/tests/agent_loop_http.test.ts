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
import * as sessions from '../src/core/agent/sessions.ts'
import { createStudioHost, type StudioHost } from '../src/app.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

interface FakeReply {
  text: string
  delayMs?: number
  /** ≥400：直接回这个状态码（不进 SSE / JSON 形状）—— 瞬态重试判据用。 */
  status?: number
}

interface FakeLlm {
  url: string
  /** 收到的请求体（断言 stream:true 与 messages 形状）。 */
  requests: Array<Record<string, unknown>>
  close(): Promise<void>
}

/** 本地 OpenAI 兼容 mock：流式请求回 SSE 帧；非流式请求回 JSON 完成形；
 *  `status` 档直接回状态码（重试判据）；请求逐发计数。 */
async function startFakeLlm(replies: FakeReply[]): Promise<FakeLlm> {
  const queue = [...replies]
  const requests: Array<Record<string, unknown>> = []
  const server: Server = createServer((req, res) => {
    // contextLimitOf 会取 /v1/models 拿上下文上限：回空表（主动判定因上限缺省跳过），
    // 不占聊天应答队列、不计入 requests —— 不打乱聊天断言与逐发计数。
    if (req.method === 'GET' && /\/models\/?$/.test(String(req.url ?? ''))) {
      res.writeHead(200, { 'content-type': 'application/json' })
      res.end(JSON.stringify({ data: [] }))
      return
    }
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
        if (reply.status !== undefined && reply.status >= 400) {
          res.writeHead(reply.status, { 'content-type': 'text/plain' })
          res.end('service unavailable')
          return
        }
        if (parsed.stream === false) {
          res.writeHead(200, { 'content-type': 'application/json' })
          res.end(JSON.stringify({
            model: 'fake-model',
            choices: [{ message: { content: reply.text } }],
            usage: {},
          }))
          return
        }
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

  it('streamChat 腿瞬态重试：首请求 503 → 循环退避重试 → 成功', async () => {
    const llm = await pointLlmAtFake([
      { status: 503, text: '' },
      { text: '{"action":"finish","summary":"retry ok"}' },
    ])
    const started = await inject('POST', '/studio/agent/run', { goal: '瞬态重试' })
    expect(started.statusCode).toBe(201)
    const { run_id } = started.json() as { run_id: string }
    const record = await awaitTerminal(run_id)
    expect(record.status).toBe('succeeded')
    expect(record.summary).toBe('retry ok')
    expect(llm.requests.length).toBe(2)
    const notes = agentRuns.readSteps(run_id).filter((step) => step.kind === 'note')
    expect(notes.some((step) => step.text.includes('LLM 瞬态错误（llm_http_error）'))).toBe(true)
  })

  it('request() 腿瞬态重试：摘要请求 503→200 → marker 落盘', async () => {
    const record = sessions.newSession()
    for (let i = 0; i < sessions.CONTEXT_MESSAGES_MAX + 5; i += 1) {
      sessions.appendLog(record.id, 'old-run', 'user', 'note', `历史消息 ${i}`)
    }
    const llm = await pointLlmAtFake([
      { status: 503, text: '' },
      { text: '压缩摘要 HTTP MARKER' },
      { text: '{"action":"finish","summary":"done"}' },
    ])
    const started = await inject('POST', '/studio/agent/run', {
      goal: '压缩链路', session_id: record.id,
    })
    expect(started.statusCode).toBe(201)
    const { run_id } = started.json() as { run_id: string }
    const done = await awaitTerminal(run_id)
    expect(done.status).toBe('succeeded')
    expect(done.context_compacted).toBe(true)
    const marker = sessions.readLog(record.id).find((entry) => entry.kind === 'context_summary')
    expect(marker?.text).toBe('压缩摘要 HTTP MARKER')
    // 三发：摘要（503 重试后 200）+ 决策流式 ×2（首发即成功）。
    expect(llm.requests.length).toBe(3)
    expect(llm.requests[0].stream).toBe(false)
    expect(llm.requests[1].stream).toBe(false)
    expect(llm.requests[2].stream).toBe(true)
  })

  // ---------------- 计划模式全链路判据 ----------------

  it('全链路 plan → awaiting → approve → 执行相成功', async () => {
    const planAction = JSON.stringify({ action: 'plan', steps: [{ id: 's1', title: '步骤', detail: '' }] })
    await pointLlmAtFake([
      { text: planAction },
      { text: '{"action":"finish","summary":"执行完成"}' },
    ])
    const started = await inject('POST', '/studio/agent/run', { goal: '出计划并批准', plan_mode: true })
    expect(started.statusCode).toBe(201)
    const { run_id } = started.json() as { run_id: string }
    // 等 awaiting_approval。
    const pollStarted = Date.now()
    for (;;) {
      const record = agentRuns.getRun(run_id)
      if (record && record.status === 'awaiting_approval') break
      if (Date.now() - pollStarted > 4000) throw new Error('awaiting_approval 未出现')
      await new Promise((resolve) => setTimeout(resolve, 20))
    }
    // approve → 进执行相 → finish。
    const approved = await inject('POST', `/studio/agent/runs/${run_id}/approve`, { decision: 'approve' })
    expect(approved.statusCode).toBe(200)
    const record = await awaitTerminal(run_id)
    expect(record.status).toBe('succeeded')
    expect(record.summary).toBe('执行完成')
  })

  it('approve 非 awaiting 409 agent_run_not_awaiting', async () => {
    await pointLlmAtFake([{ text: '{"action":"finish","summary":"done"}' }])
    const started = await inject('POST', '/studio/agent/run', { goal: '普通运行' })
    const { run_id } = started.json() as { run_id: string }
    await awaitTerminal(run_id)
    const bad = await inject('POST', `/studio/agent/runs/${run_id}/approve`, { decision: 'approve' })
    expect(bad.statusCode).toBe(409)
    expect((bad.json() as { error?: { code?: string } }).error?.code).toBe('agent_run_not_awaiting')
  })

  it('reject → 重规划步骤可见：plan_replans +1，反馈进对话', async () => {
    const planAction = JSON.stringify({ action: 'plan', steps: [{ id: 's1', title: '步骤', detail: '' }] })
    await pointLlmAtFake([
      { text: planAction },
      { text: '{"action":"finish","summary":"重规划完成"}' },
    ])
    const started = await inject('POST', '/studio/agent/run', { goal: '出计划并拒绝', plan_mode: true })
    const { session_id, run_id } = started.json() as { session_id: string; run_id: string }
    const pollStarted = Date.now()
    for (;;) {
      const record = agentRuns.getRun(run_id)
      if (record && record.status === 'awaiting_approval') break
      if (Date.now() - pollStarted > 4000) throw new Error('awaiting_approval 未出现')
      await new Promise((resolve) => setTimeout(resolve, 20))
    }
    const rejected = await inject('POST', `/studio/agent/runs/${run_id}/approve`, { decision: 'reject', feedback: '不要这样' })
    expect(rejected.statusCode).toBe(200)
    const record = await awaitTerminal(run_id)
    expect(record.plan_replans).toBe(1)
    expect(record.status).toBe('succeeded')
    const log = sessions.readLog(session_id)
    expect(log.some((entry) => entry.text.includes('不要这样'))).toBe(true)
  })

  // ---------------- 运行中插话全链路（P4） ----------------

  it('全链路运行中插话：第二发决策请求体带插话 user 消息（真实 streamChat 接线）', async () => {
    const llm = await pointLlmAtFake([
      { text: JSON.stringify({ action: 'tool', tool: 'studio_settings_get', args: {} }), delayMs: 300 },
      { text: '{"action":"finish","summary":"插话后收尾"}' },
    ])
    const started = await inject('POST', '/studio/agent/run', { goal: '插话全链路' })
    const { session_id, run_id } = started.json() as { session_id: string; run_id: string }
    // 等第一发决策请求在飞（排队不抢占），再插话。
    const pollStarted = Date.now()
    for (;;) {
      if (llm.requests.length >= 1) break
      if (Date.now() - pollStarted > 4000) throw new Error('第一发决策请求未到')
      await new Promise((resolve) => setTimeout(resolve, 20))
    }
    const queued = await inject('POST', `/studio/agent/runs/${run_id}/message`, { text: '插话内容' })
    expect(queued.statusCode).toBe(202)
    const record = await awaitTerminal(run_id)
    expect(record.status).toBe('succeeded')
    expect(llm.requests.length).toBe(2)
    // 第二发决策请求体带插话 user 消息（前「[用户插话]」）—— 步界注入的真实接线。
    const secondMessages = (llm.requests[1]?.messages ?? []) as Array<{ role: string; content: string }>
    expect(secondMessages.some((m) => m.role === 'user' && m.content === '[用户插话] 插话内容')).toBe(true)
    // 第一发决策请求体没有它（还没到步界 —— 不抢占）。
    const firstMessages = (llm.requests[0]?.messages ?? []) as Array<{ role: string; content: string }>
    expect(firstMessages.some((m) => m.content.startsWith('[用户插话]'))).toBe(false)
    // 会话日志：kind steer 落盘（原文）。
    const log = sessions.readLog(session_id)
    expect(log.some((entry) => entry.kind === 'steer' && entry.text === '插话内容')).toBe(true)
  })
})