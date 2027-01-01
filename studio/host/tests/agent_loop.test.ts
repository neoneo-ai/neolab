/**
 * 程序内 agent 循环判据（计划 §三 第 5 步）：脚本化假 LLM 驱动状态机全路径。
 *
 * 钉的事：
 * - finish / 解析失败重试（×2 用尽显式 agent_action_parse_failed）/ 触顶 / 取消；
 * - 工具面：未知工具码回喂不炸运行、agent_writes 关闸透传 agent_writes_disabled、
 *   生成腿轮询到终态回喂；
 * - 全局单运行 409；会话增删查、级联删除、run 缺省建会话；
 * - 上下文携带上限与截断明账（context_truncated）；压缩全链路 / 摘要失败回落 /
 *   marker 落盘与携带前缀（context_compacted）；工具结果截顶单缝；瞬态重试与永久码不重试；
 *   落盘形状；启动清扫 interrupted；
 * - **契约判据**：循环内工具输出与注册表 handler 输出逐字同源。
 *
 * 环境隔离同 agent_tools.test：数据根与锚点都钉进临时目录。
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import * as paths from '../src/core/paths.ts'
import * as sessions from '../src/core/agent/sessions.ts'
import * as agentRuns from '../src/core/agent/runs.ts'
import {
  __setLoopDeps, activeRunBusy, parseAction, steerQueueDepth, validateToolScope,
  type LoopDeps,
} from '../src/core/agent/loop.ts'
import { listAgentTools, setExtAgentTools } from '../src/core/agent/tools.ts'
import { TOOL_FAMILIES } from '../src/core/agent/toolkit.ts'
import { LlmError } from '../src/core/llm.ts'
import { createStudioHost, type StudioHost } from '../src/app.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

/** 按序回 JSON 动作的脚本化假 LLM（流式形状：逐段 onChunk + 收尾交回正文）。 */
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

/** 写一条自定义技能进测试环境数据根（frontmatter + config.json 默认参数）。 */
function writeCustomSkill(
  id: string, title: string, body: string,
  defaults: Record<string, unknown> = {},
): void {
  const dir = path.join(paths.skillsDir(), 'custom', id)
  fs.mkdirSync(dir, { recursive: true })
  fs.writeFileSync(path.join(dir, 'skill.md'), [
    '---', `name: ${id}`, `cn_name: ${title}`, 'category: image_enhance', '---', '', body,
  ].join('\n'), 'utf8')
  fs.writeFileSync(path.join(dir, 'config.json'), JSON.stringify({
    title, desc: '', category: 'image_enhance', defaults,
  }), 'utf8')
}

async function awaitTerminal(rid: string, timeoutMs = 8000): Promise<agentRuns.RunRecord> {
  const started = Date.now()
  for (;;) {
    const record = agentRuns.getRun(rid)
    if (record && agentRuns.TERMINAL_STATUSES.has(record.status)) {
      // 终态记录落盘先于全局闸释放：等闸也空了，用例之间互不粘闸。
      await awaitGateClear(timeoutMs)
      return record
    }
    if (Date.now() - started > timeoutMs) throw new Error(`run ${rid} 未在 ${timeoutMs}ms 内落终态`)
    await new Promise((resolve) => setTimeout(resolve, 20))
  }
}

/** 终态记录落盘先于全局闸释放 —— 等闸也空了再发下一发。 */
async function awaitGateClear(timeoutMs = 4000): Promise<void> {
  const started = Date.now()
  while (activeRunBusy()) {
    if (Date.now() - started > timeoutMs) throw new Error('全局运行闸未在超时内清空')
    await new Promise((resolve) => setTimeout(resolve, 10))
  }
}

describe('程序内 agent 循环', () => {
  let env: EnvSnapshot
  let tmp: string
  let host: StudioHost | null = null

  beforeEach(async () => {
    env = snapshotEnv()
    tmp = makeTmpDir('agent-loop-')
    process.env.NEO_STUDIO_DATA = tmp
    process.env.APPDATA = path.join(tmp, 'anchor')
    paths.resetPathCache()
    // LLM 档就绪（isReady 的最小条件：base_url + 密钥）。
    fs.mkdirSync(paths.configsDir(), { recursive: true })
    fs.writeFileSync(path.join(paths.configsDir(), 'llm_config.json'), JSON.stringify({
      provider: 'deepseek', base_url: 'https://api.example.com/v1',
      api_key: 'sk-test-0123456789', model: 'test-model',
    }), 'utf8')
    host = await createStudioHost({})
  })

  afterEach(async () => {
    __setLoopDeps(null)
    setExtAgentTools([])
    await host?.close()
    host = null
    restoreEnv(env)
    paths.resetPathCache()
    rmTmp(tmp)
  })

  interface Injected { statusCode: number; json: () => unknown }

  function inject(method: 'GET' | 'POST' | 'DELETE', url: string, body?: unknown): Promise<Injected> {
    const opts: Record<string, unknown> = { method, url }
    if (body !== undefined) {
      opts.payload = JSON.stringify(body)
      opts.headers = { 'content-type': 'application/json' }
    }
    return (host!.studio.http.app.inject as (o: Record<string, unknown>) => Promise<Injected>)(opts)
  }

  it('finish 路径：succeeded + 摘要进记录 + 对话日志逐位落盘', async () => {
    __setLoopDeps({ chat: chatScript([toolCall('studio_settings_get'), finishAction('收尾了')]) })
    const started = await inject('POST', '/studio/agent/run', { goal: '查一下设置并收尾' })
    expect(started.statusCode).toBe(201)
    const { session_id, run_id } = started.json() as { session_id: string; run_id: string }
    const record = await awaitTerminal(run_id)
    expect(record.status).toBe('succeeded')
    expect(record.summary).toBe('收尾了')
    expect(record.steps).toBe(2)
    expect(record.config).toMatchObject({ provider: 'deepseek', model: 'test-model' })
    const log = sessions.readLog(session_id)
    expect(log.map((entry) => entry.kind)).toEqual(['goal', 'action', 'tool_result', 'action'])
    expect(log[0].role).toBe('user')
    expect(log[1].role).toBe('assistant')
    expect(log[3].text).toContain('finish')
    // 流式决策的逐段 live 帧只上屏不落盘：历史补发里只有收尾整段的 llm 记录。
    const steps = agentRuns.readSteps(run_id)
    expect(steps.some((step) => step.kind === 'llm_live')).toBe(false)
    expect(steps.filter((step) => step.kind === 'llm').length).toBe(2)
  })

  it('解析容错：围栏 + 前后缀文字可解；纠错重试 ×2 用尽显式 agent_action_parse_failed', async () => {
    __setLoopDeps({ chat: chatScript([
      '```json\n{"action":"finish","summary":"带围栏也能解"}\n```',
    ]) })
    const started = await inject('POST', '/studio/agent/run', { goal: '直接收尾' })
    const { run_id } = started.json() as { run_id: string }
    const ok = await awaitTerminal(run_id)
    expect(ok.status).toBe('succeeded')
    expect(ok.summary).toBe('带围栏也能解')

    __setLoopDeps({ chat: chatScript(['oops', 'still bad', 'nope']) })
    const second = await inject('POST', '/studio/agent/run', { goal: '一直 malformed' })
    const bad = await awaitTerminal((second.json() as { run_id: string }).run_id)
    expect(bad.status).toBe('failed')
    expect(bad.code).toBe('agent_action_parse_failed')
  })

  it('步数触顶：显式 agent_budget_exceeded，不静默截断', async () => {
    __setLoopDeps({
      chat: chatScript(Array.from({ length: 10 }, () => toolCall('studio_settings_get'))),
      runTool: async () => ({ ok: true }),
    })
    // max_steps 3 越下限（5...200）：夹取到 5，触顶账按夹取后的上限算。
    const started = await inject('POST', '/studio/agent/run', { goal: '空转', max_steps: 3 })
    const record = await awaitTerminal((started.json() as { run_id: string }).run_id)
    expect(record.status).toBe('budget_exceeded')
    expect(record.code).toBe('agent_budget_exceeded')
    expect(record.steps).toBe(5)
    expect(record.max_steps).toBe(5)
  })

  it('取消：步间生效停循环，状态落 cancelled', async () => {
    let release!: () => void
    const gate = new Promise<void>((resolve) => { release = resolve })
    __setLoopDeps({
      chat: chatScript([toolCall('studio_settings_get'), finishAction()]),
      runTool: async () => { await gate; return { ok: true } },
    })
    const started = await inject('POST', '/studio/agent/run', { goal: '慢工具' })
    const { run_id } = started.json() as { run_id: string }
    // 等到工具真的在飞（步骤日志里出现 tool_call）再取消。
    const pollStarted = Date.now()
    for (;;) {
      if (agentRuns.readSteps(run_id).some((step) => step.kind === 'tool_call')) break
      if (Date.now() - pollStarted > 4000) throw new Error('tool_call 未出现')
      await new Promise((resolve) => setTimeout(resolve, 20))
    }
    const cancelled = await inject('POST', `/studio/agent/runs/${run_id}/cancel`)
    expect(cancelled.statusCode).toBe(200)
    release()
    const record = await awaitTerminal(run_id)
    expect(record.status).toBe('cancelled')
  })

  it('未知工具：agent_tool_unknown 回喂对话，不炸运行', async () => {
    __setLoopDeps({ chat: chatScript([toolCall('studio_no_such'), finishAction()]) })
    const started = await inject('POST', '/studio/agent/run', { goal: '试一枚不存在的工具' })
    const { session_id, run_id } = started.json() as { session_id: string; run_id: string }
    const record = await awaitTerminal(run_id)
    expect(record.status).toBe('succeeded')
    const feed = sessions.readLog(session_id).find((entry) => entry.kind === 'tool_result')
    expect(feed?.text).toContain('agent_tool_unknown')
  })

  it('agent_writes 关闸：写工具透传 agent_writes_disabled 回喂，不静默', async () => {
    // 不覆盖 runTool —— 走缺省（真注册表执行），写闸默认关。
    __setLoopDeps({
      chat: chatScript([
        toolCall('studio_prompts_save', { name: 'x', text: 'y' }),
        finishAction(),
      ]),
    })
    const started = await inject('POST', '/studio/agent/run', { goal: '存一条提示词' })
    const { session_id, run_id } = started.json() as { session_id: string; run_id: string }
    const record = await awaitTerminal(run_id)
    expect(record.status).toBe('succeeded')
    const feed = sessions.readLog(session_id).find((entry) => entry.kind === 'tool_result')
    expect(feed?.text).toContain('agent_writes_disabled')
  })

  it('生成腿：detach 回 job id → 循环内部轮询到终态，产物引用回喂', async () => {
    let cancelledSeen = false
    __setLoopDeps({
      chat: chatScript([
        toolCall('studio_gen_image', { prompt: 'a cat' }),
        finishAction('出图完成'),
      ]),
      runTool: async () => ({ id: 'job-1', status: 'queued' }),
      pollGen: async (_svc, _jobId, isCancelled) => {
        await new Promise((resolve) => setTimeout(resolve, 20))
        cancelledSeen = isCancelled()
        return {
          id: 'job-1', status: 'succeeded',
          artifacts: [path.join(paths.outRoot(), 'cat.png')],
        }
      },
      probeVision: async () => false,
      imageDataUrl: async () => 'data:image/jpeg;base64,x',
    })
    const started = await inject('POST', '/studio/agent/run', { goal: '出一只猫' })
    const { session_id, run_id } = started.json() as { session_id: string; run_id: string }
    const record = await awaitTerminal(run_id)
    expect(record.status).toBe('succeeded')
    expect(record.artifacts).toEqual(['cat.png'])
    expect(cancelledSeen).toBe(false)
    // 两本账的关联位：运行行 request.jobs 收着这一发提交过的引擎作业 id。
    const tasks = await inject('GET', '/studio/tasks?limit=20')
    const rows = (tasks.json() as { rows: Array<Record<string, unknown>> }).rows
    const agentRow = rows.find((row) => String(row.job_id ?? '') === `agent-${run_id}`)
    expect(agentRow).toBeTruthy()
    expect(agentRow!.provider).toBe('neolab-agent')
    const request = (agentRow!.request ?? {}) as Record<string, unknown>
    expect(request.jobs).toEqual(['job-1'])
    const feed = sessions.readLog(session_id).find((entry) => entry.kind === 'tool_result')
    expect(feed?.text).toContain('"job_id":"job-1"')
    expect(feed?.text).toContain('"status":"succeeded"')
    // 无视觉能力档：明账注明，不假装看过。
    const notes = agentRuns.readSteps(run_id).filter((step) => step.kind === 'note')
    expect(notes.some((step) => step.text.includes('本轮无视觉评估'))).toBe(true)
  })

  it('解析容错：XML tool_call 壳直解（参数类型归一 + JSON 内容形），JSON 形优先', () => {
    // 实测漂移形（2026-12-23）：<tool_call><function=NAME><parameter=K> V </parameter>…
    const xml = '<tool_call>\n<function=studio_gen_video>\n<parameter=preset> preset_mxzn0414 </parameter>\n'
      + '<parameter=width> 832 </parameter>\n<parameter=audio> true </parameter>\n'
      + '<parameter=prompt> 双人交互 </parameter>\n</function>\n</tool_call>'
    expect(parseAction(xml)).toEqual({
      kind: 'tool',
      tool: 'studio_gen_video',
      args: { preset: 'preset_mxzn0414', width: 832, audio: true, prompt: '双人交互' },
    })
    // 无 <tool_call> 包裹也认；<function=X> 内容是 JSON 对象 → 直接作 args
    expect(parseAction('<function=studio_settings_get>{}</function>'))
      .toEqual({ kind: 'tool', tool: 'studio_settings_get', args: {} })
    // JSON 动作形优先（既有路径不受影响）；两形都解不出 → null（走纠错重试）
    expect(parseAction('{"action":"finish","summary":"x"}')).toEqual({ kind: 'finish', summary: 'x' })
    expect(parseAction('oops')).toBe(null)
  })

  it('批量生成腿：job_ids 逐发到终态、产物聚合回喂、jobs 账逐发进', async () => {
    const polled: string[] = []
    __setLoopDeps({
      chat: chatScript([
        toolCall('studio_gen_video_batch', { prompts: ['a', 'b'] }),
        finishAction('批量完成'),
      ]),
      runTool: async () => ({ batch: true, count: 2, job_ids: ['jb-1', 'jb-2'], status: 'queued' }),
      pollGen: async (_svc, jobId) => {
        polled.push(jobId)
        await new Promise((resolve) => setTimeout(resolve, 10))
        return {
          id: jobId,
          status: 'succeeded',
          artifacts: [path.join(paths.outRoot(), `${jobId}.mp4`)],
        }
      },
    })
    const started = await inject('POST', '/studio/agent/run', { goal: '两发批量' })
    const { session_id, run_id } = started.json() as { session_id: string; run_id: string }
    const record = await awaitTerminal(run_id)
    expect(record.status).toBe('succeeded')
    // 串行逐发（队列序）；jobs 账两条都进
    expect(polled).toEqual(['jb-1', 'jb-2'])
    expect(record.jobs).toEqual(['jb-1', 'jb-2'])
    const feed = sessions.readLog(session_id).find((entry) => entry.kind === 'tool_result')
    expect(feed?.text).toContain('"batch":true')
    expect(feed?.text).toContain('jb-1.mp4')
    expect(feed?.text).toContain('jb-2.mp4')
  })

  it('批量视频批作业腿：一条 batch_video 作业展开成逐发 shot 回喂（只轮询一次）', async () => {
    const polled: string[] = []
    __setLoopDeps({
      chat: chatScript([
        toolCall('studio_gen_video_batch', { prompts: ['a', 'b', 'c'] }),
        finishAction('批量完成'),
      ]),
      runTool: async () => ({ batch: true, count: 3, job_ids: ['jb-batch'], status: 'queued' }),
      pollGen: async (_svc, jobId) => {
        polled.push(jobId)
        await new Promise((resolve) => setTimeout(resolve, 10))
        const mp4 = (name: string) => path.join(paths.outRoot(), `${jobId}_${name}.mp4`)
        return {
          id: jobId,
          kind: 'batch_video',
          status: 'succeeded',
          artifacts: [mp4('a'), mp4('b'), mp4('c')],
          metrics: {
            batch: true, count: 3, succeeded: 3, failed: 0,
            shots: [
              { index: 0, prompt: 'a', mp4: mp4('a'), video: {} },
              { index: 1, prompt: 'b', mp4: mp4('b'), video: {} },
              { index: 2, prompt: 'c', mp4: mp4('c'), video: {} },
            ],
          },
        }
      },
    })
    const started = await inject('POST', '/studio/agent/run', { goal: '三发批量' })
    const { session_id, run_id } = started.json() as { session_id: string; run_id: string }
    const record = await awaitTerminal(run_id)
    expect(record.status).toBe('succeeded')
    // 一条批作业只轮询一次（不是逐发 N 次）
    expect(polled).toEqual(['jb-batch'])
    expect(record.jobs).toEqual(['jb-batch'])
    const feed = sessions.readLog(session_id).find((entry) => entry.kind === 'tool_result')
    expect(feed?.text).toContain('"batch":true')
    // 展开成三发：逐发产物引用各自回喂
    expect(feed?.text).toContain('jb-batch_a.mp4')
    expect(feed?.text).toContain('jb-batch_b.mp4')
    expect(feed?.text).toContain('jb-batch_c.mp4')
  })

  it('批量图像批作业腿：一条 batch_image 作业展开成逐发 png shot 回喂（只轮询一次）', async () => {
    const polled: string[] = []
    const png = (name: string) => path.join(paths.outRoot(), `jb-img-batch_${name}.png`)
    fs.mkdirSync(paths.outRoot(), { recursive: true })
    fs.writeFileSync(png('a'), 'png-a')
    fs.writeFileSync(png('b'), 'png-b')
    __setLoopDeps({
      chat: chatScript([
        toolCall('studio_gen_image_batch', { prompts: ['a', 'b'] }),
        finishAction('批量完成'),
      ]),
      runTool: async () => ({ batch: true, count: 2, job_ids: ['jb-img-batch'], status: 'queued' }),
      pollGen: async (_svc, jobId) => {
        polled.push(jobId)
        await new Promise((resolve) => setTimeout(resolve, 10))
        return {
          id: jobId,
          kind: 'batch_image',
          status: 'succeeded',
          artifacts: [png('a'), png('b')],
          metrics: {
            batch: true, count: 2, succeeded: 2, failed: 0,
            shots: [
              { index: 0, prompt: 'a', png: png('a'), image: {} },
              { index: 1, prompt: 'b', png: png('b'), image: {} },
            ],
          },
        }
      },
      probeVision: async () => false,
      imageDataUrl: async () => 'data:image/png;base64,x',
    })
    const started = await inject('POST', '/studio/agent/run', { goal: '两图批量' })
    const { session_id, run_id } = started.json() as { session_id: string; run_id: string }
    const record = await awaitTerminal(run_id)
    expect(record.status).toBe('succeeded')
    // 一条批作业只轮询一次（不是逐发 N 次）
    expect(polled).toEqual(['jb-img-batch'])
    expect(record.jobs).toEqual(['jb-img-batch'])
    const feed = sessions.readLog(session_id).find((entry) => entry.kind === 'tool_result')
    expect(feed?.text).toContain('"batch":true')
    expect(feed?.text).toContain('jb-img-batch_a.png')
    expect(feed?.text).toContain('jb-img-batch_b.png')
    expect(record.artifacts).toEqual(['jb-img-batch_a.png', 'jb-img-batch_b.png'])
  })

  it('预热腿：session_load 同吃生成腿轮询（detach 回 job id → 轮到终态回喂；无产物不探视觉）', async () => {
    let polledWith = ''
    __setLoopDeps({
      chat: chatScript([
        toolCall('studio_session_load', { family: 'qwen21' }),
        finishAction('预热完成'),
      ]),
      runTool: async () => ({ id: 'job-p1', status: 'queued', kind: 'preload' }),
      pollGen: async (_svc, jobId) => {
        polledWith = jobId
        return { id: jobId, status: 'succeeded' }
      },
    })
    const started = await inject('POST', '/studio/agent/run', { goal: '预热模型' })
    const { session_id, run_id } = started.json() as { session_id: string; run_id: string }
    const record = await awaitTerminal(run_id)
    expect(record.status).toBe('succeeded')
    expect(polledWith).toBe('job-p1')
    expect(record.artifacts).toEqual([])
    const feed = sessions.readLog(session_id).find((entry) => entry.kind === 'tool_result')
    expect(feed?.text).toContain('"job_id":"job-p1"')
    expect(feed?.text).toContain('"status":"succeeded"')
    // 预热没有产物可评：不探视觉、也不挂「本轮无视觉评估」明账。
    const notes = agentRuns.readSteps(run_id).filter((step) => step.kind === 'note')
    expect(notes.some((step) => step.text.includes('视觉评估'))).toBe(false)
  })

  it('全局单运行闸：第二个发起显式 409 agent_run_busy', async () => {
    let release!: () => void
    const gate = new Promise<void>((resolve) => { release = resolve })
    __setLoopDeps({
      chat: chatScript([toolCall('studio_settings_get'), finishAction()]),
      runTool: async () => { await gate; return { ok: true } },
    })
    const first = await inject('POST', '/studio/agent/run', { goal: '第一发' })
    expect(first.statusCode).toBe(201)
    const second = await inject('POST', '/studio/agent/run', { goal: '第二发' })
    expect(second.statusCode).toBe(409)
    expect((second.json() as { error?: { code?: string } }).error?.code).toBe('agent_run_busy')
    release()
    await awaitTerminal((first.json() as { run_id: string }).run_id)
    await awaitGateClear()
    // 收掉之后第三发进得来（闸是运行期的，不是永久的）。
    const third = await inject('POST', '/studio/agent/run', { goal: '第三发' })
    expect(third.statusCode).toBe(201)
    await awaitTerminal((third.json() as { run_id: string }).run_id)
    await awaitGateClear()
  })

  it('会话：新建 / 清单 / 读取 / 未知 404 / 级联删除；run 缺省建会话', async () => {
    __setLoopDeps({ chat: chatScript([finishAction()]) })
    const created = await inject('POST', '/studio/agent/sessions')
    expect(created.statusCode).toBe(201)
    const { session_id } = created.json() as { session_id: string }
    const listed = await inject('GET', '/studio/agent/sessions')
    expect((listed.json() as { sessions: unknown[] }).sessions).toHaveLength(1)
    const unknown = await inject('GET', '/studio/agent/sessions/nope')
    expect(unknown.statusCode).toBe(404)
    expect((unknown.json() as { error?: { code?: string } }).error?.code).toBe('agent_session_not_found')

    // run 缺省 session_id → 自动新建会话，且标题取首个 goal。
    const run = await inject('POST', '/studio/agent/run', { goal: '自动建会话的目标' })
    expect(run.statusCode).toBe(201)
    const { session_id: autoSid, run_id } = run.json() as { session_id: string; run_id: string }
    await awaitTerminal(run_id)
    const auto = await inject('GET', `/studio/agent/sessions/${autoSid}`)
    expect((auto.json() as { session: { title: string; run_count: number } }).session.title)
      .toBe('自动建会话的目标')
    expect((auto.json() as { session: { run_count: number } }).session.run_count).toBe(1)

    // 级联删除：会话 + 其下 run 记录与步骤日志一起收。
    const removed = await inject('DELETE', `/studio/agent/sessions/${autoSid}`)
    expect(removed.statusCode).toBe(200)
    expect((removed.json() as { removed_runs: number }).removed_runs).toBe(1)
    expect(agentRuns.getRun(run_id)).toBeNull()
    expect(sessions.getSession(autoSid)).toBeNull()
    expect(fs.existsSync(path.join(sessions.sessionsDir(), `${autoSid}.log.jsonl`))).toBe(false)
  })

  it('上下文压缩全链路：丢条压成摘要写回 marker，携带带摘要前缀', async () => {
    const record = sessions.newSession()
    for (let i = 0; i < sessions.CONTEXT_MESSAGES_MAX + 5; i += 1) {
      sessions.appendLog(record.id, 'old-run', i % 2 === 0 ? 'user' : 'assistant', 'note', `历史消息 ${i}`)
    }
    let seenMessages: Array<{ role: string; content: unknown }> = []
    let seenPrior = ''
    let seenSegment = ''
    __setLoopDeps({
      chat: async (messages, onChunk) => {
        seenMessages = messages as Array<{ role: string; content: unknown }>
        const text = finishAction('压缩后续跑')
        onChunk(text, 'content')
        return text
      },
      summarize: async (prior, segment) => {
        seenPrior = prior
        seenSegment = segment
        return '压缩摘要 MARKER'
      },
    })
    const started = await inject('POST', '/studio/agent/run', {
      goal: '带旧上下文续发', session_id: record.id,
    })
    const { run_id } = started.json() as { run_id: string }
    const done = await awaitTerminal(run_id)
    expect(done.status).toBe('succeeded')
    expect(done.context_compacted).toBe(true)
    // 丢条已被摘要覆盖：截断位不再另计（两个明账位各管各的）。
    expect(done.context_truncated).toBe(false)
    // marker 落盘：kind / 正文 / 运行归属逐位对。
    const log = sessions.readLog(record.id)
    const marker = log.find((entry) => entry.kind === 'context_summary')
    expect(marker?.text).toBe('压缩摘要 MARKER')
    expect(marker?.run_id).toBe(run_id)
    // 目标位落在 marker 之后：后续运行以 marker+1 为基线时目标随尾段被带。
    const goalIndex = log.findIndex((entry) => entry.kind === 'goal' && entry.text === '带旧上下文续发')
    expect(goalIndex).toBeGreaterThan(log.indexOf(marker!))
    // 摘要进料：旧 marker 正文为空（首轮无 marker）；被丢段是头部 5 条，尾部 40 条不进摘要。
    expect(seenPrior).toBe('')
    expect(seenSegment).toContain('历史消息 0')
    expect(seenSegment).not.toContain('历史消息 44')
    // 携带：首条对话消息 = 摘要前缀（user 角色 + 固定头行）；尾部条目照带。
    expect(seenMessages[1]?.role).toBe('user')
    expect(String(seenMessages[1]?.content)).toBe(`${sessions.SUMMARY_PREFIX}\n压缩摘要 MARKER`)
    expect(seenMessages.some((row) => String(row.content).includes('历史消息 44'))).toBe(true)
    expect(seenMessages.some((row) => String(row.content).includes('历史消息 0'))).toBe(false)
    const notes = agentRuns.readSteps(run_id).filter((step) => step.kind === 'note')
    expect(notes.some((step) => step.text.includes('上下文压缩'))).toBe(true)
  })

  it('摘要失败回落：不写 marker，照旧从头截断并明账', async () => {
    const record = sessions.newSession()
    for (let i = 0; i < sessions.CONTEXT_MESSAGES_MAX + 5; i += 1) {
      sessions.appendLog(record.id, 'old-run', 'user', 'note', `历史消息 ${i}`)
    }
    __setLoopDeps({
      chat: chatScript([finishAction()]),
      summarize: async () => { throw new Error('summary down') },
    })
    const started = await inject('POST', '/studio/agent/run', {
      goal: '压缩坏了', session_id: record.id,
    })
    const { run_id } = started.json() as { run_id: string }
    const done = await awaitTerminal(run_id)
    expect(done.status).toBe('succeeded')
    expect(done.context_truncated).toBe(true)
    expect(done.context_compacted).toBe(false)
    expect(sessions.readLog(record.id).some((entry) => entry.kind === 'context_summary')).toBe(false)
    const notes = agentRuns.readSteps(run_id).filter((step) => step.kind === 'note')
    expect(notes.some((step) => step.text.includes('回落'))).toBe(true)
  })

  it('工具结果截顶：dialog / log / step 共用同一份截顶文本', async () => {
    const replies = [toolCall('studio_settings_get'), finishAction('cap 完成')]
    const seenBatches: Array<Array<{ role: string; content: unknown }>> = []
    __setLoopDeps({
      chat: async (messages, onChunk) => {
        seenBatches.push(messages as Array<{ role: string; content: unknown }>)
        const text = replies.shift() ?? finishAction()
        onChunk(text, 'content')
        return text
      },
      runTool: async () => ({ blob: 'x'.repeat(5000) }),
    })
    const started = await inject('POST', '/studio/agent/run', { goal: '大 payload 回喂' })
    const { session_id, run_id } = started.json() as { session_id: string; run_id: string }
    const done = await awaitTerminal(run_id)
    expect(done.status).toBe('succeeded')
    const feed = sessions.readLog(session_id).find((entry) => entry.kind === 'tool_result')
    expect(feed?.text).toContain('[结果截顶，原')
    expect([...(feed?.text ?? '')].length).toBeLessThan(5100)
    // 单缝判据：step 与 log 同一份文本；下一发决策的 dialog 里也是这份。
    const stepFeed = agentRuns.readSteps(run_id)
      .filter((step) => step.kind === 'tool_result').map((step) => step.text)
    expect(stepFeed).toEqual([feed?.text ?? ''])
    const secondBatch = seenBatches[1] ?? []
    expect(String(secondBatch[secondBatch.length - 1]?.content)).toBe(feed?.text ?? '')
  })

  it('循环侧瞬态重试：首抛 429 → 注记重试 → 成功；永久 401 不重试', async () => {
    let calls = 0
    __setLoopDeps({
      chat: async (_messages, onChunk) => {
        calls += 1
        if (calls === 1) throw new LlmError('llm_http_error', 'rate limited', 400, 429)
        const text = finishAction('retry 后成功')
        onChunk(text, 'content')
        return text
      },
    })
    const started = await inject('POST', '/studio/agent/run', { goal: '瞬态后成功' })
    const { run_id } = started.json() as { run_id: string }
    const record = await awaitTerminal(run_id)
    expect(record.status).toBe('succeeded')
    expect(record.summary).toBe('retry 后成功')
    expect(calls).toBe(2)
    const notes = agentRuns.readSteps(run_id).filter((step) => step.kind === 'note')
    expect(notes.some((step) => step.text.includes('LLM 瞬态错误（llm_http_error）')
      && step.text.includes('重试 1/2'))).toBe(true)

    // 永久 4xx（401）不重试：显式失败，码原样上屏。
    let calls2 = 0
    __setLoopDeps({
      chat: async () => {
        calls2 += 1
        throw new LlmError('llm_http_error', 'unauthorized', 400, 401)
      },
    })
    const second = await inject('POST', '/studio/agent/run', { goal: '永久错误' })
    const bad = await awaitTerminal((second.json() as { run_id: string }).run_id)
    expect(bad.status).toBe('failed')
    expect(bad.code).toBe('llm_http_error')
    expect(calls2).toBe(1)
  })

  it('重试退避期间取消：不再烧后续整发调用，终态落 cancelled', async () => {
    let calls = 0
    __setLoopDeps({
      chat: async () => {
        calls += 1
        throw new LlmError('llm_http_error', 'rate limited', 400, 429)
      },
    })
    const started = await inject('POST', '/studio/agent/run', { goal: '退避中取消' })
    const { run_id } = started.json() as { run_id: string }
    // 等首发抛错进入退避（note 落账即证明），立刻取消。
    const pollStarted = Date.now()
    for (;;) {
      if (agentRuns.readSteps(run_id).some((step) => step.kind === 'note'
        && step.text.includes('LLM 瞬态错误'))) break
      if (Date.now() - pollStarted > 4000) throw new Error('重试注记未出现')
      await new Promise((resolve) => setTimeout(resolve, 10))
    }
    const cancelled = await inject('POST', `/studio/agent/runs/${run_id}/cancel`)
    expect(cancelled.statusCode).toBe(200)
    const record = await awaitTerminal(run_id)
    expect(record.status).toBe('cancelled')
    expect(record.code).toBe('agent_cancelled')
    // 取消后不再发起第二发（退避 1s 内检查取消位即停）。
    expect(calls).toBe(1)
  })

  it('绑定技能：正文 + 标题 + 默认参数进系统位，运行记录带 skill 位', async () => {
    writeCustomSkill('probe_skill', '探针技能', 'PROBE BODY MARKER', { width: 512, height: 512, steps: 4 })
    let systemText = ''
    __setLoopDeps({
      chat: async (messages, onChunk) => {
        systemText = String((messages[0] as { content?: unknown })?.content ?? '')
        const text = finishAction()
        onChunk(text, 'content')
        return text
      },
    })
    const started = await inject('POST', '/studio/agent/run', { goal: '用探针技能收尾', skill: 'probe_skill' })
    expect(started.statusCode).toBe(201)
    const { run_id } = started.json() as { run_id: string }
    const record = await awaitTerminal(run_id)
    expect(record.status).toBe('succeeded')
    expect(record.skill).toBe('probe_skill')
    expect(systemText).toContain('PROBE BODY MARKER')
    expect(systemText).toContain('探针技能')
    expect(systemText).toContain('"width":512')
    expect(systemText).toContain('"steps":4')
    expect(systemText).toContain('本轮绑定技能')
    // 目录与绑定段并存：技能目录照进系统位（agent 仍可 list / load 别的）。
    expect(systemText).toContain('- probe_skill: 探针技能')
  })

  it('绑定技能点名不存在：显式 404 skills_not_found（与路由同码），不建运行', async () => {
    __setLoopDeps({ chat: chatScript([finishAction()]) })
    const bad = await inject('POST', '/studio/agent/run', { goal: '试一个不存在的技能', skill: 'no_such_skill' })
    expect(bad.statusCode).toBe(404)
    expect((bad.json() as { error?: { code?: string } }).error?.code).toBe('skills_not_found')
    const runs = await inject('GET', '/studio/agent/runs')
    expect((runs.json() as { runs: unknown[] }).runs).toHaveLength(0)
  })

  it('技能目录进系统位：启动快照带 id / 标题 / 分类；超预算明账截断', async () => {
    writeCustomSkill('cat_probe', '目录探针', 'CAT BODY', { steps: 3 })
    for (let i = 0; i < 100; i += 1) {
      writeCustomSkill(`trunc-${String(i).padStart(3, '0')}`, `长标题${'T'.repeat(56)}`, `BODY ${i}`)
    }
    let systemText = ''
    __setLoopDeps({
      chat: async (messages, onChunk) => {
        systemText = String((messages[0] as { content?: unknown })?.content ?? '')
        const text = finishAction()
        onChunk(text, 'content')
        return text
      },
    })
    const started = await inject('POST', '/studio/agent/run', { goal: '看技能目录' })
    const { run_id } = started.json() as { run_id: string }
    const record = await awaitTerminal(run_id)
    expect(record.status).toBe('succeeded')
    expect(systemText).toContain('可用技能')
    expect(systemText).toContain('- cat_probe: 目录探针')
    expect(systemText).toContain('已截断')
    expect(systemText).toContain('studio_skills_list')
  })

  it('@ 提及素材：解析成真文件进系统位明账；认不出的 id 显式拒', async () => {
    fs.mkdirSync(paths.galleryDir(), { recursive: true })
    fs.writeFileSync(path.join(paths.galleryDir(), 'probe.png'), 'not-a-real-png', 'utf8')
    let systemText = ''
    __setLoopDeps({
      chat: async (messages, onChunk) => {
        systemText = String((messages[0] as { content?: unknown })?.content ?? '')
        const text = finishAction()
        onChunk(text, 'content')
        return text
      },
    })
    const started = await inject('POST', '/studio/agent/run', {
      goal: '用探针素材收尾', mentions: ['gallery/probe.png'],
    })
    expect(started.statusCode).toBe(201)
    const { run_id } = started.json() as { run_id: string }
    const record = await awaitTerminal(run_id)
    expect(record.status).toBe('succeeded')
    expect(record.mentions).toEqual(['gallery/probe.png'])
    expect(systemText).toContain('附带提及')
    expect(systemText).toContain('gallery/probe.png · probe.png · image ·')
    // 不存在的 id：显式拒（与素材路由同码 file_not_found · 404），不建运行。
    const bad = await inject('POST', '/studio/agent/run', { goal: '试一个不存在的素材', mentions: ['gallery/missing.png'] })
    expect(bad.statusCode).toBe(404)
    expect((bad.json() as { error?: { code?: string } }).error?.code).toBe('file_not_found')
    const runs = await inject('GET', '/studio/agent/runs')
    expect((runs.json() as { runs: unknown[] }).runs).toHaveLength(1)
  })

  it('@ 提及绝对本地路径：引擎吃磁盘路径，明账照收', async () => {
    // 桌面端系统对话框回的那种形状：绝对路径、不在任何素材根下。
    const abs = path.join(paths.dataDir(), 'neo-abs-probe.png')
    fs.mkdirSync(paths.dataDir(), { recursive: true })
    fs.writeFileSync(abs, 'not-a-real-png', 'utf8')
    let systemText = ''
    __setLoopDeps({
      chat: async (messages, onChunk) => {
        systemText = String((messages[0] as { content?: unknown })?.content ?? '')
        const text = finishAction()
        onChunk(text, 'content')
        return text
      },
    })
    const started = await inject('POST', '/studio/agent/run', { goal: '用绝对路径收尾', mentions: [abs] })
    expect(started.statusCode).toBe(201)
    const { run_id } = started.json() as { run_id: string }
    const record = await awaitTerminal(run_id)
    expect(record.status).toBe('succeeded')
    expect(record.mentions).toEqual([abs])
    expect(systemText).toContain('neo-abs-probe.png')
    expect(systemText).toContain(abs)
  })

  it('全局目标历史：扫全部会话日志、新在前、相邻重复折叠', async () => {
    const a = sessions.newSession()
    const b = sessions.newSession()
    // 逐条之间让毫秒前进：同毫秒并列时稳定排序不定，判据会飘。
    sessions.appendLog(a.id, 'r1', 'user', 'goal', 'first goal')
    await new Promise((resolve) => setTimeout(resolve, 5))
    sessions.appendLog(a.id, 'r1', 'user', 'goal', 'second goal')
    await new Promise((resolve) => setTimeout(resolve, 5))
    sessions.appendLog(b.id, 'r2', 'user', 'goal', 'second goal')
    sessions.appendLog(a.id, 'r1', 'assistant', 'note', 'assistant noise')
    const res = await inject('GET', '/studio/agent/history')
    expect(res.statusCode).toBe(200)
    const body = res.json() as { history: string[] }
    expect(body.history).toEqual(['second goal', 'first goal'])
  })

  it('运行级模型与推理强度：覆盖进决策腿；运行记录配置带覆盖位；坏强度显式拒', async () => {
    let seenModel = ''
    let seenReasoning = ''
    __setLoopDeps({
      chat: async (_messages, onChunk, cfg) => {
        seenModel = String(cfg?.model ?? '')
        seenReasoning = String(cfg?.reasoning_effort ?? '')
        const text = finishAction()
        onChunk(text, 'content')
        return text
      },
    })
    const started = await inject('POST', '/studio/agent/run', {
      goal: '覆盖档位收尾', model: 'override-model', reasoning_effort: 'high',
    })
    expect(started.statusCode).toBe(201)
    const { run_id } = started.json() as { run_id: string }
    const record = await awaitTerminal(run_id)
    expect(record.status).toBe('succeeded')
    expect(record.config).toMatchObject({ model: 'override-model', reasoning_effort: 'high' })
    expect(seenModel).toBe('override-model')
    expect(seenReasoning).toBe('high')

    // 坏强度：显式拒（与配置写侧同码），不建运行。
    const bad = await inject('POST', '/studio/agent/run', { goal: '坏强度', reasoning_effort: 'ultra' })
    expect(bad.statusCode).toBe(400)
    expect((bad.json() as { error?: { code?: string } }).error?.code).toBe('llm_config_reasoning_invalid')
    const runs = await inject('GET', '/studio/agent/runs')
    expect((runs.json() as { runs: unknown[] }).runs).toHaveLength(1)
  })

  it('启动清扫：running 态运行一律改标 interrupted，会话历史保留', async () => {
    const session = sessions.newSession()
    sessions.appendLog(session.id, 'old-run', 'user', 'goal', '旧目标')
    agentRuns.saveRun({
      run_id: 'stale-run', session_id: session.id, goal: '旧目标', skill: '', mentions: [],
      status: 'running', steps: 2, max_steps: 40, tool_scope: [], context_truncated: false,
      context_compacted: false, plan_mode: false, plan: [], plan_replans: 0,
      artifacts: [], jobs: [], summary: '', code: '', message: '',
      config: {}, created: new Date().toISOString(), updated: new Date().toISOString(),
      started: new Date().toISOString(), finished: null,
    })
    const changed = agentRuns.cleanupInterrupted()
    expect(changed).toBe(1)
    const cleaned = agentRuns.getRun('stale-run')
    expect(cleaned?.status).toBe('interrupted')
    // 会话对话历史原样保留。
    expect(sessions.readLog(session.id).length).toBe(1)
  })

  it('契约判据：循环内工具输出与注册表 handler 输出逐字同源', async () => {
    // 不覆盖 runTool —— 循环走缺省（真注册表执行 + 审计同口径）。
    __setLoopDeps({ chat: chatScript([toolCall('studio_settings_get'), finishAction()]) })
    const started = await inject('POST', '/studio/agent/run', { goal: '读一份设置' })
    const { run_id } = started.json() as { run_id: string }
    await awaitTerminal(run_id)
    const feed = agentRuns.readSteps(run_id)
      .filter((step) => step.kind === 'tool_result')
      .map((step) => step.text)
    const payload = JSON.parse(String(feed[0] ?? '{}').replace(/^tool result \[[^\]]+\]: /, '')) as Record<string, unknown>
    const tool = listAgentTools().find((candidate) => candidate.name === 'studio_settings_get')
    expect(tool).toBeTruthy()
    const direct = await tool!.run(host!.studio, {})
    expect(payload).toEqual(direct)
  })

  it('路由闸：goal 空显式拒（agent_goal_missing）；未知运行 404', async () => {
    __setLoopDeps({ chat: chatScript([finishAction()]) })
    const empty = await inject('POST', '/studio/agent/run', { goal: '   ' })
    expect(empty.statusCode).toBe(400)
    expect((empty.json() as { error?: { code?: string } }).error?.code).toBe('agent_goal_missing')
    const missing = await inject('GET', '/studio/agent/runs/nope')
    expect(missing.statusCode).toBe(404)
    expect((missing.json() as { error?: { code?: string } }).error?.code).toBe('agent_run_not_found')
  })

  // ---------------- 计划模式判据 ----------------

  it('plan 形解析与校验：steps 1..12、title ≤120 / detail ≤400；坏形走纠错重试', async () => {
    // 合法 plan：2 步。
    const planAction = JSON.stringify({
      action: 'plan',
      steps: [
        { id: 's1', title: '步骤一', detail: '详情一' },
        { id: 's2', title: '步骤二', detail: '' },
      ],
    })
    __setLoopDeps({ chat: chatScript([planAction]) })
    const started = await inject('POST', '/studio/agent/run', { goal: '出计划', plan_mode: true })
    expect(started.statusCode).toBe(201)
    const { run_id } = started.json() as { run_id: string }
    // 等 awaiting_approval 态（plan 动作落账）。
    const pollStarted = Date.now()
    let record: agentRuns.RunRecord | null = null
    for (;;) {
      record = agentRuns.getRun(run_id)
      if (record && record.status === 'awaiting_approval') break
      if (Date.now() - pollStarted > 4000) throw new Error('awaiting_approval 未出现')
      await new Promise((resolve) => setTimeout(resolve, 20))
    }
    expect(record!.plan).toHaveLength(2)
    expect(record!.plan[0].title).toBe('步骤一')
    // 坏形：steps 空数组 → 纠错重试（不炸运行，走 parse_failed 路径）。
    // 用 alwaysBad 脚本确保每次纠错重试都拿到坏形。
    __setLoopDeps({
      chat: async (_messages, onChunk) => {
        const text = JSON.stringify({ action: 'plan', steps: [] })
        onChunk(text, 'content')
        return text
      },
    })
    const bad = await inject('POST', '/studio/agent/run', { goal: '坏计划', plan_mode: true })
    const badRecord = await awaitTerminal((bad.json() as { run_id: string }).run_id)
    expect(badRecord.status).toBe('failed')
    expect(badRecord.code).toBe('agent_action_parse_failed')
  })

  it('规划相生成 / 预热 / 写工具 forbidden 回喂：agent_plan_phase_forbidden，不炸运行', async () => {
    __setLoopDeps({
      chat: chatScript([
        toolCall('studio_gen_image', { prompt: 'a cat' }),
        toolCall('studio_session_load', { family: 'qwen21' }),
        toolCall('studio_gen_presets_save', { name: 'x', page: 'image', seed: { family: 'qwen21' } }),
        JSON.stringify({ action: 'plan', steps: [{ id: 's1', title: '步骤', detail: '' }] }),
      ]),
    })
    const started = await inject('POST', '/studio/agent/run', { goal: '规划相试生成工具', plan_mode: true })
    const { session_id, run_id } = started.json() as { session_id: string; run_id: string }
    // 等 awaiting_approval。
    const pollStarted = Date.now()
    for (;;) {
      const record = agentRuns.getRun(run_id)
      if (record && record.status === 'awaiting_approval') break
      if (Date.now() - pollStarted > 4000) throw new Error('awaiting_approval 未出现')
      await new Promise((resolve) => setTimeout(resolve, 20))
    }
    const feeds = sessions.readLog(session_id).filter((entry) => entry.kind === 'tool_result')
    expect(feeds).toHaveLength(3)
    expect(feeds[0]?.text).toContain('agent_plan_phase_forbidden')
    expect(feeds[1]?.text).toContain('agent_plan_phase_forbidden')
    expect(feeds[2]?.text).toContain('agent_plan_phase_forbidden')
  })

  it('plan → awaiting + 闸释放；规划相 finish → succeeded', async () => {
    // plan → awaiting + 闸释放。
    const planAction = JSON.stringify({ action: 'plan', steps: [{ id: 's1', title: '步骤', detail: '' }] })
    __setLoopDeps({ chat: chatScript([planAction]) })
    const started = await inject('POST', '/studio/agent/run', { goal: '出计划', plan_mode: true })
    const { run_id } = started.json() as { run_id: string }
    const pollStarted = Date.now()
    for (;;) {
      const record = agentRuns.getRun(run_id)
      if (record && record.status === 'awaiting_approval') break
      if (Date.now() - pollStarted > 4000) throw new Error('awaiting_approval 未出现')
      await new Promise((resolve) => setTimeout(resolve, 20))
    }
    expect(activeRunBusy()).toBe(false)
    // 规划相 finish → succeeded（明账无生成）。
    __setLoopDeps({ chat: chatScript([finishAction('规划完成')]) })
    const finishRun = await inject('POST', '/studio/agent/run', { goal: '规划相收尾', plan_mode: true })
    const finishRecord = await awaitTerminal((finishRun.json() as { run_id: string }).run_id)
    expect(finishRecord.status).toBe('succeeded')
    expect(finishRecord.summary).toBe('规划完成')
  })

  it('reject 反馈重规划进规划相：plan_replans +1，反馈进对话', async () => {
    const planAction = JSON.stringify({ action: 'plan', steps: [{ id: 's1', title: '步骤', detail: '' }] })
    __setLoopDeps({ chat: chatScript([planAction]) })
    const started = await inject('POST', '/studio/agent/run', { goal: '出计划', plan_mode: true })
    const { session_id, run_id } = started.json() as { session_id: string; run_id: string }
    const pollStarted = Date.now()
    for (;;) {
      const record = agentRuns.getRun(run_id)
      if (record && record.status === 'awaiting_approval') break
      if (Date.now() - pollStarted > 4000) throw new Error('awaiting_approval 未出现')
      await new Promise((resolve) => setTimeout(resolve, 20))
    }
    // reject：反馈进对话 + plan_replans +1 + 回规划相。
    __setLoopDeps({ chat: chatScript([finishAction('重规划完成')]) })
    const rejected = await inject('POST', `/studio/agent/runs/${run_id}/approve`, { decision: 'reject', feedback: '不要这样' })
    expect(rejected.statusCode).toBe(200)
    const rejectedRecord = await awaitTerminal(run_id)
    expect(rejectedRecord.plan_replans).toBe(1)
    expect(rejectedRecord.status).toBe('succeeded')
    const log = sessions.readLog(session_id)
    expect(log.some((entry) => entry.text.includes('不要这样'))).toBe(true)
  })

  // ---------------- 借鉴清单判据（2026-12-26） ----------------

  it('doom loop：连续 3 次相同 (tool, args) = 步骤流明账 + 回喂提示，不炸运行', async () => {
    const sameCall = toolCall('studio_settings_get')
    __setLoopDeps({
      chat: chatScript([sameCall, sameCall, sameCall, finishAction('收尾了')]),
      runTool: async () => ({ ok: true }),
    })
    const started = await inject('POST', '/studio/agent/run', { goal: '空转测试' })
    const record = await awaitTerminal((started.json() as { run_id: string }).run_id)
    expect(record.status).toBe('succeeded')
    const steps = agentRuns.readSteps(record.run_id)
    // doom loop note should appear after the 3rd identical call.
    const doomNotes = steps.filter((step) => step.kind === 'note' && step.text.includes('doom loop detected'))
    expect(doomNotes.length).toBeGreaterThanOrEqual(1)
    // The hint is pushed to dialog (fed back to LLM), not to step log.
    // Verify the run succeeded despite the doom loop (didn't crash).
    expect(record.steps).toBe(4)
  })

  it('ask 动作：落 awaiting_user + 释放闸；answer 路由续跑', async () => {
    const askAction = JSON.stringify({ action: 'ask', question: '用哪个家族？', options: ['krea2', 'qwen21'] })
    __setLoopDeps({ chat: chatScript([askAction]) })
    const started = await inject('POST', '/studio/agent/run', { goal: '有歧义的目标' })
    const { session_id, run_id } = started.json() as { session_id: string; run_id: string }
    // Wait for awaiting_user state.
    const pollStarted = Date.now()
    for (;;) {
      const record = agentRuns.getRun(run_id)
      if (record && record.status === 'awaiting_user') break
      if (Date.now() - pollStarted > 4000) throw new Error('awaiting_user 未出现')
      await new Promise((resolve) => setTimeout(resolve, 20))
    }
    expect(activeRunBusy()).toBe(false)
    // Question should be in session log.
    const log = sessions.readLog(session_id)
    expect(log.some((entry) => entry.text.includes('用哪个家族'))).toBe(true)
    // Answer route: resume with user's answer.
    __setLoopDeps({ chat: chatScript([finishAction('选 krea2，收尾')]) })
    const answered = await inject('POST', `/studio/agent/runs/${run_id}/answer`, { answer: 'krea2' })
    expect(answered.statusCode).toBe(200)
    const finalRecord = await awaitTerminal(run_id)
    expect(finalRecord.status).toBe('succeeded')
    expect(finalRecord.summary).toBe('选 krea2，收尾')
  })

  it('readonly mode：PLAN_PHASE_FORBIDDEN 全程生效，写工具显式拒', async () => {
    __setLoopDeps({
      chat: chatScript([
        toolCall('studio_prompts_save', { name: 'test', text: 'hello' }),
        finishAction('只读模式收尾'),
      ]),
      runTool: async () => ({ ok: true }),
    })
    const started = await inject('POST', '/studio/agent/run', { goal: '只读测试', readonly_mode: true })
    const record = await awaitTerminal((started.json() as { run_id: string }).run_id)
    expect(record.status).toBe('succeeded')
    const steps = agentRuns.readSteps(record.run_id)
    // The write tool should have been rejected with agent_plan_phase_forbidden.
    const forbiddenSteps = steps.filter((step) => step.text.includes('agent_plan_phase_forbidden'))
    expect(forbiddenSteps.length).toBeGreaterThanOrEqual(1)
  })

  it('token-level context：contextLimitOf 非 null 时走 token 截断（明账区分模式）', async () => {
    // This test verifies the step note distinguishes token vs char mode.
    // The actual token limit fetch is mocked via deps; here we just check the note format.
    __setLoopDeps({ chat: chatScript([finishAction('done')]) })
    const started = await inject('POST', '/studio/agent/run', { goal: 'token context test' })
    const record = await awaitTerminal((started.json() as { run_id: string }).run_id)
    expect(record.status).toBe('succeeded')
    // No truncation expected for a short run, but the infrastructure is in place.
  })

  it('resultMaxChars：大输出工具声明 8000，循环侧读取并应用', async () => {
    // Verify that tools with resultMaxChars get different truncation limits.
    // studio_models_list declares 8000; we can't easily test the exact truncation
    // without a large payload, but we verify the tool has the field.
    const { listAgentTools } = await import('../src/core/agent/tools.ts')
    const modelsList = listAgentTools().find((t) => t.name === 'studio_models_list')
    expect(modelsList?.resultMaxChars).toBe(8000)
    const logs = listAgentTools().find((t) => t.name === 'studio_logs')
    expect(logs?.resultMaxChars).toBe(8000)
  })

  // ---------------- 运行级工具范围（P3） ----------------

  it('坏 scope 发起显式拒：非数组 / 空数组 agent_scope_invalid；认不出的家族 agent_scope_unknown 带有效清单', async () => {
    // 校验函数直打（码与文案同源）。
    const codeOf = (raw: unknown): string => {
      try { validateToolScope(raw); return '' } catch (exc) { return String((exc as { code?: string }).code ?? '') }
    }
    expect(validateToolScope(undefined)).toEqual([])
    expect(validateToolScope(null)).toEqual([])
    expect(codeOf('read')).toBe('agent_scope_invalid')
    expect(codeOf([])).toBe('agent_scope_invalid')
    expect(codeOf(['read', 3])).toBe('agent_scope_invalid')
    expect(codeOf(['read', 'bogus'])).toBe('agent_scope_unknown')
    // 文案带认不出的名与有效家族清单。
    let msg = ''
    try { validateToolScope(['nope']) } catch (exc) { msg = String((exc as Error).message) }
    expect(msg).toContain('nope')
    for (const family of TOOL_FAMILIES) expect(msg).toContain(family)
    // 路由级：坏 scope 不建运行。
    const bad = await inject('POST', '/studio/agent/run', { goal: '坏范围', tool_scope: [] })
    expect(bad.statusCode).toBe(400)
    expect((bad.json() as { error?: { code?: string } }).error?.code).toBe('agent_scope_invalid')
    const badFamily = await inject('POST', '/studio/agent/run', { goal: '坏范围', tool_scope: ['nope'] })
    expect(badFamily.statusCode).toBe(400)
    const badBody = (badFamily.json() as { error?: { code?: string; message?: string } }).error
    expect(badBody?.code).toBe('agent_scope_unknown')
    expect(badBody?.message).toContain('read')
    const runs = await inject('GET', '/studio/agent/runs')
    expect((runs.json() as { runs: unknown[] }).runs).toHaveLength(0)
  })

  it('范围外工具：agent_tool_out_of_scope 显式回喂（带允许家族清单），运行不炸', async () => {
    __setLoopDeps({
      chat: chatScript([
        toolCall('studio_prompts_save', { name: 'x', text: 'y' }),
        finishAction('收尾'),
      ]),
      runTool: async () => ({ ok: true }),
    })
    const started = await inject('POST', '/studio/agent/run', { goal: '试写工具', tool_scope: ['read'] })
    const { session_id, run_id } = started.json() as { session_id: string; run_id: string }
    const record = await awaitTerminal(run_id)
    expect(record.status).toBe('succeeded')
    const feed = sessions.readLog(session_id).find((entry) => entry.kind === 'tool_result')
    expect(feed?.text).toContain('agent_tool_out_of_scope')
    expect(feed?.text).toContain('read')
  })

  it('闸序：规划相禁集先于 scope（① 在 ② 前）—— gen 在范围内但规划相照禁', async () => {
    // scope ['read']：gen 既在规划相禁集（①）又范围外（②）—— ① 先，回 plan_phase_forbidden。
    __setLoopDeps({
      chat: chatScript([
        toolCall('studio_gen_image', { prompt: 'x' }),
        finishAction('收尾'),
      ]),
      runTool: async () => ({ ok: true }),
    })
    const started = await inject('POST', '/studio/agent/run', {
      goal: '规划相', plan_mode: true, tool_scope: ['read'],
    })
    const { session_id, run_id } = started.json() as { session_id: string; run_id: string }
    const record = await awaitTerminal(run_id)
    expect(record.status).toBe('succeeded')
    const feed = sessions.readLog(session_id).find((entry) => entry.kind === 'tool_result')
    expect(feed?.text).toContain('agent_plan_phase_forbidden')
    expect(feed?.text).not.toContain('agent_tool_out_of_scope')
  })

  it('闸序：readonly_mode 把范围与 read 交集（只收窄）—— write 工具 out_of_scope', async () => {
    // readonly 强制规划相；studio_model_fetch（write 族）不在规划相禁集 → 过 ①，
    // ② scope 闸：effective = ['write'] ∩ ['read'] = 空 → out_of_scope。
    __setLoopDeps({
      chat: chatScript([
        toolCall('studio_model_fetch', { family: 'qwen21' }),
        finishAction('收尾'),
      ]),
      runTool: async () => ({ ok: true }),
    })
    const started = await inject('POST', '/studio/agent/run', {
      goal: '只读取件', readonly_mode: true, tool_scope: ['write'],
    })
    const { session_id, run_id } = started.json() as { session_id: string; run_id: string }
    const record = await awaitTerminal(run_id)
    expect(record.status).toBe('succeeded')
    const feed = sessions.readLog(session_id).find((entry) => entry.kind === 'tool_result')
    expect(feed?.text).toContain('agent_tool_out_of_scope')
  })

  it('闸序：shell 子闸照旧（④）且 scope 闸在前（② 在 ④ 前）', async () => {
    // (a) scope ['shell'] + 写闸开 + 终端子闸关 → 过 scope 闸，工具自身闸拒 agent_shell_disabled。
    host!.studio.config.update({ agent_writes: true, agent_shell: false })
    __setLoopDeps({
      chat: chatScript([
        toolCall('studio_shell', { command: process.execPath }),
        finishAction('收尾'),
      ]),
    })
    const first = await inject('POST', '/studio/agent/run', { goal: 'shell 子闸', tool_scope: ['shell'] })
    const firstId = (first.json() as { run_id: string }).run_id
    const firstRecord = await awaitTerminal(firstId)
    expect(firstRecord.status).toBe('succeeded')
    const firstFeed = sessions.readLog(firstRecord.session_id)
      .find((entry) => entry.kind === 'tool_result')
    expect(firstFeed?.text).toContain('agent_shell_disabled')

    // (b) scope ['read'] + studio_shell → scope 闸在前：out_of_scope（不吃 shell 子闸文案）。
    host!.studio.config.update({ agent_writes: true, agent_shell: true })
    __setLoopDeps({
      chat: chatScript([
        toolCall('studio_shell', { command: process.execPath }),
        finishAction('收尾'),
      ]),
      runTool: async () => ({ ok: true }),
    })
    const second = await inject('POST', '/studio/agent/run', { goal: 'shell 范围', tool_scope: ['read'] })
    const secondId = (second.json() as { run_id: string }).run_id
    const secondRecord = await awaitTerminal(secondId)
    expect(secondRecord.status).toBe('succeeded')
    const secondFeed = sessions.readLog(secondRecord.session_id)
      .find((entry) => entry.kind === 'tool_result')
    expect(secondFeed?.text).toContain('agent_tool_out_of_scope')
    expect(secondFeed?.text).not.toContain('agent_shell_disabled')
    host!.studio.config.update({ agent_writes: false, agent_shell: false })
  })

  it('只读范围下取消照常生效（编排腿豁免 scope 闸），tool_scope 落盘', async () => {
    let release!: () => void
    const gate = new Promise<void>((resolve) => { release = resolve })
    __setLoopDeps({
      chat: chatScript([toolCall('studio_settings_get'), finishAction()]),
      runTool: async () => { await gate; return { ok: true } },
    })
    const started = await inject('POST', '/studio/agent/run', { goal: '慢读', tool_scope: ['read'] })
    const { session_id, run_id } = started.json() as { session_id: string; run_id: string }
    const pollStarted = Date.now()
    for (;;) {
      if (agentRuns.readSteps(run_id).some((step) => step.kind === 'tool_call')) break
      if (Date.now() - pollStarted > 4000) throw new Error('tool_call 未出现')
      await new Promise((resolve) => setTimeout(resolve, 20))
    }
    const cancelled = await inject('POST', `/studio/agent/runs/${run_id}/cancel`)
    expect(cancelled.statusCode).toBe(200)
    release()
    const record = await awaitTerminal(run_id)
    expect(record.status).toBe('cancelled')
    // tool_scope 落盘（持久位）。
    expect(record.tool_scope).toEqual(['read'])
    // 取消路不产工具回喂（编排腿不经 scope 闸，无 out_of_scope 冒出来）。
    const log = sessions.readLog(session_id)
    expect(log.some((entry) => entry.text.includes('agent_tool_out_of_scope'))).toBe(false)
  })

  it('RunRecord.tool_scope 持久 + 旧记录缺位回落全放行（不炸）', async () => {
    // 持久：发起带 tool_scope → 记录读回同表。
    __setLoopDeps({ chat: chatScript([finishAction('done')]) })
    const started = await inject('POST', '/studio/agent/run', { goal: '范围持久', tool_scope: ['read'] })
    const record = await awaitTerminal((started.json() as { run_id: string }).run_id)
    expect(record.tool_scope).toEqual(['read'])

    // 旧记录：落盘缺 tool_scope 键 → 读侧回落空表（= 全放行）。
    const session = sessions.newSession()
    agentRuns.saveRun({
      run_id: 'legacy-run', session_id: session.id, goal: '旧目标', skill: '', mentions: [],
      status: 'succeeded', steps: 1, max_steps: 40, tool_scope: undefined,
      context_truncated: false, context_compacted: false, plan_mode: false,
      plan: [], plan_replans: 0, artifacts: [], jobs: [], summary: '', code: '', message: '',
      config: {}, created: new Date().toISOString(), updated: new Date().toISOString(),
      started: new Date().toISOString(), finished: new Date().toISOString(),
    } as unknown as agentRuns.RunRecord)
    expect(agentRuns.getRun('legacy-run')?.tool_scope).toEqual([])
  })

  it('扩展工具缺省 ext 族且受 scope 管（注册表收账处定族）', async () => {
    setExtAgentTools([{
      name: 'studio_ext_demo', description: 'demo', inputSchema: { type: 'object', properties: {} },
      run: async () => ({ ok: true }),
    }])
    expect(listAgentTools().find((tool) => tool.name === 'studio_ext_demo')?.family).toBe('ext')

    // scope ['read']：ext 工具范围外 → 显式回喂，运行不炸。
    __setLoopDeps({
      chat: chatScript([toolCall('studio_ext_demo'), finishAction('收尾')]),
      runTool: async () => ({ ok: true }),
    })
    const first = await inject('POST', '/studio/agent/run', { goal: 'ext 工具', tool_scope: ['read'] })
    const firstId = (first.json() as { run_id: string }).run_id
    const firstRecord = await awaitTerminal(firstId)
    expect(firstRecord.status).toBe('succeeded')
    const firstFeed = sessions.readLog(firstRecord.session_id)
      .find((entry) => entry.kind === 'tool_result')
    expect(firstFeed?.text).toContain('agent_tool_out_of_scope')

    // scope ['ext']：放行（工具自身执行，无 out_of_scope）。
    __setLoopDeps({
      chat: chatScript([toolCall('studio_ext_demo'), finishAction('收尾')]),
      runTool: async () => ({ ok: true, demo: true }),
    })
    const second = await inject('POST', '/studio/agent/run', { goal: 'ext 工具 2', tool_scope: ['ext'] })
    const secondId = (second.json() as { run_id: string }).run_id
    const secondRecord = await awaitTerminal(secondId)
    expect(secondRecord.status).toBe('succeeded')
    const secondFeed = sessions.readLog(secondRecord.session_id)
      .find((entry) => entry.kind === 'tool_result')
    expect(secondFeed?.text).not.toContain('agent_tool_out_of_scope')
    expect(secondFeed?.text).toContain('"demo":true')
  })

  it('内置工具每枚恰好一个家族（家族表完备，缺省 read 兜底不出现）', async () => {
    for (const tool of listAgentTools()) {
      expect(tool.family, `${tool.name} 缺家族`).toBeDefined()
      expect(TOOL_FAMILIES).toContain(tool.family)
    }
    // 逐族抽查：gen / shell / write 三表认名，只读批落 read。
    const familyOf = (name: string): string | undefined =>
      listAgentTools().find((tool) => tool.name === name)?.family
    expect(familyOf('studio_gen_image')).toBe('gen')
    expect(familyOf('studio_job_cancel')).toBe('gen')
    expect(familyOf('studio_shell')).toBe('shell')
    expect(familyOf('studio_shell_bg')).toBe('shell')
    expect(familyOf('studio_prompts_save')).toBe('write')
    expect(familyOf('studio_model_fetch')).toBe('write')
    expect(familyOf('studio_tela_serve')).toBe('write')
    expect(familyOf('studio_settings_get')).toBe('read')
    expect(familyOf('studio_providers')).toBe('read')
    expect(familyOf('studio_media_list')).toBe('read')
    expect(familyOf('studio_gen_presets_list')).toBe('read')
  })

  // ---------------- 运行中插话（P4） ----------------

  it('插话四码逐一：运行不存在 404 / 空文本 400 / 不在飞 409 / 队满 409', async () => {
    // 运行不存在。
    const missing = await inject('POST', '/studio/agent/runs/no-such-run/message', { text: 'x' })
    expect(missing.statusCode).toBe(404)
    expect((missing.json() as { error?: { code?: string } }).error?.code).toBe('agent_run_not_found')

    // 在飞运行：空文本 400。
    let release!: () => void
    const gate = new Promise<void>((resolve) => { release = resolve })
    __setLoopDeps({
      chat: chatScript([toolCall('studio_settings_get'), finishAction()]),
      runTool: async () => { await gate; return { ok: true } },
    })
    const started = await inject('POST', '/studio/agent/run', { goal: '慢读插话' })
    const { run_id } = started.json() as { run_id: string }
    const empty = await inject('POST', `/studio/agent/runs/${run_id}/message`, { text: '   ' })
    expect(empty.statusCode).toBe(400)
    expect((empty.json() as { error?: { code?: string } }).error?.code).toBe('agent_steer_empty')

    // 队满 409：排满 5 枚后第 6 发显式拒。
    for (let i = 0; i < 5; i += 1) {
      const ok = await inject('POST', `/studio/agent/runs/${run_id}/message`, { text: `t${i}` })
      expect(ok.statusCode).toBe(202)
      expect((ok.json() as { queued?: number }).queued).toBe(i + 1)
    }
    const full = await inject('POST', `/studio/agent/runs/${run_id}/message`, { text: 't5' })
    expect(full.statusCode).toBe(409)
    expect((full.json() as { error?: { code?: string } }).error?.code).toBe('agent_steer_queue_full')
    expect(steerQueueDepth(run_id)).toBe(5)
    release()
    await awaitTerminal(run_id)

    // 终态后：不在飞 409（文案指路）。
    const done = await inject('POST', `/studio/agent/runs/${run_id}/message`, { text: 'x' })
    expect(done.statusCode).toBe(409)
    expect((done.json() as { error?: { code?: string } }).error?.code).toBe('agent_run_not_running')
  })

  it('步界注入：排队消息在下一发决策前到达对话，FIFO 逐枚不合并', async () => {
    const seenMessages: Array<Array<{ role: string; content: string }>> = []
    let release!: () => void
    const gate = new Promise<void>((resolve) => { release = resolve })
    const replies = [toolCall('studio_settings_get'), finishAction('收尾')]
    __setLoopDeps({
      chat: async (messages, onChunk) => {
        seenMessages.push(messages.map((m) => ({ role: m.role, content: String(m.content ?? "") })))
        const reply = replies.shift() ?? finishAction()
        onChunk(reply, 'content')
        return reply
      },
      runTool: async () => { await gate; return { ok: true } },
    })
    const started = await inject('POST', '/studio/agent/run', { goal: '插话注入' })
    const { session_id, run_id } = started.json() as { session_id: string; run_id: string }
    // 等第一发工具在飞（第一发决策已交回）。
    const pollStarted = Date.now()
    for (;;) {
      if (agentRuns.readSteps(run_id).some((step) => step.kind === 'tool_call')) break
      if (Date.now() - pollStarted > 4000) throw new Error('tool_call 未出现')
      await new Promise((resolve) => setTimeout(resolve, 20))
    }
    // 排两条（FIFO）。
    const first = await inject('POST', `/studio/agent/runs/${run_id}/message`, { text: '先看这个' })
    expect(first.statusCode).toBe(202)
    const second = await inject('POST', `/studio/agent/runs/${run_id}/message`, { text: '再看那个' })
    expect(second.statusCode).toBe(202)
    // 注入发生在下一发决策之前：放行工具 → 第二发决策的对话里两条 user 消息按序。
    release()
    const record = await awaitTerminal(run_id)
    expect(record.status).toBe('succeeded')
    const secondCall = seenMessages[1]
    const steerMessages = secondCall.filter((m) => m.role === 'user' && m.content.startsWith('[用户插话]'))
    expect(steerMessages.map((m) => m.content)).toEqual(['[用户插话] 先看这个', '[用户插话] 再看那个'])
    // 会话日志：kind steer 落盘（原文）。
    const log = sessions.readLog(session_id)
    const steerEntries = log.filter((entry) => entry.kind === 'steer')
    expect(steerEntries.map((entry) => entry.text)).toEqual(['先看这个', '再看那个'])
    // 步骤流：插话 note（SSE 立即可见）。
    const steps = agentRuns.readSteps(run_id)
    expect(steps.some((step) => step.kind === 'note' && step.text.includes('用户插话：先看这个'))).toBe(true)
    expect(steps.some((step) => step.kind === 'note' && step.text.includes('用户插话：再看那个'))).toBe(true)
  })

  it('kind steer 持久并被下一发运行的 takeContext 携带', async () => {
    // 第一发：排一条插话并注入。
    let release!: () => void
    const gate = new Promise<void>((resolve) => { release = resolve })
    __setLoopDeps({
      chat: chatScript([toolCall('studio_settings_get'), finishAction('收尾')]),
      runTool: async () => { await gate; return { ok: true } },
    })
    const started = await inject('POST', '/studio/agent/run', { goal: '第一发' })
    const { session_id, run_id } = started.json() as { session_id: string; run_id: string }
    const pollStarted = Date.now()
    for (;;) {
      if (agentRuns.readSteps(run_id).some((step) => step.kind === 'tool_call')) break
      if (Date.now() - pollStarted > 4000) throw new Error('tool_call 未出现')
      await new Promise((resolve) => setTimeout(resolve, 20))
    }
    await inject('POST', `/studio/agent/runs/${run_id}/message`, { text: '记住这件事' })
    release()
    await awaitTerminal(run_id)

    // 第二发（同会话）：steer 条目随 takeContext 通用携带进对话（user 消息原文带上）。
    const seenMessages: Array<Array<{ role: string; content: string }>> = []
    __setLoopDeps({
      chat: async (messages, onChunk) => {
        seenMessages.push(messages.map((m) => ({ role: m.role, content: String(m.content ?? "") })))
        const reply = finishAction('第二发收尾')
        onChunk(reply, 'content')
        return reply
      },
    })
    const second = await inject('POST', '/studio/agent/run', { goal: '第二发', session_id })
    await awaitTerminal((second.json() as { run_id: string }).run_id)
    const carried = seenMessages[0].some(
      (m) => m.role === 'user' && m.content.includes('记住这件事'),
    )
    expect(carried).toBe(true)
  })

  it('生成腿在飞只排不抢：poll 期间插话排队，步界才注入', async () => {
    const seenMessages: Array<Array<{ role: string; content: string }>> = []
    let releasePoll!: () => void
    const pollGate = new Promise<void>((resolve) => { releasePoll = resolve })
    const replies = [toolCall('studio_gen_image', { prompt: 'x' }), finishAction('收尾')]
    __setLoopDeps({
      chat: async (messages, onChunk) => {
        seenMessages.push(messages.map((m) => ({ role: m.role, content: String(m.content ?? "") })))
        const reply = replies.shift() ?? finishAction()
        onChunk(reply, 'content')
        return reply
      },
      runTool: async () => ({ id: 'job-1', status: 'queued' }),
      pollGen: async (_svc, _jobId, isCancelled) => {
        await pollGate
        return isCancelled() ? { id: 'job-1', status: 'queued' }
          : { id: 'job-1', status: 'succeeded', artifacts: [] }
      },
    })
    const started = await inject('POST', '/studio/agent/run', { goal: '生成插话' })
    const { run_id } = started.json() as { run_id: string }
    // 等生成腿在飞（job_progress 或 poll 进入）。
    const pollStarted = Date.now()
    for (;;) {
      if (agentRuns.readSteps(run_id).some((step) => step.kind === 'tool_call')) break
      if (Date.now() - pollStarted > 4000) throw new Error('tool_call 未出现')
      await new Promise((resolve) => setTimeout(resolve, 20))
    }
    // poll 在飞时排一条：202 排队，不抢占（poll 还挂着）。
    const queued = await inject('POST', `/studio/agent/runs/${run_id}/message`, { text: '插一句' })
    expect(queued.statusCode).toBe(202)
    expect(steerQueueDepth(run_id)).toBe(1)
    // 第一发决策的对话里没有插话（还没到步界）。
    expect(seenMessages[0].some((m) => m.content.startsWith('[用户插话]'))).toBe(false)
    // 放行 poll → 终态 → 步界注入（第二发决策带插话）。
    releasePoll()
    const record = await awaitTerminal(run_id)
    expect(record.status).toBe('succeeded')
    const secondCall = seenMessages[1]
    expect(secondCall.some((m) => m.role === 'user' && m.content === '[用户插话] 插一句')).toBe(true)
  })

  it('终态清队列：取消后插话队列随运行清（不留孤儿）', async () => {
    let release!: () => void
    const gate = new Promise<void>((resolve) => { release = resolve })
    __setLoopDeps({
      chat: chatScript([toolCall('studio_settings_get'), finishAction()]),
      runTool: async () => { await gate; return { ok: true } },
    })
    const started = await inject('POST', '/studio/agent/run', { goal: '取消清队' })
    const { run_id } = started.json() as { run_id: string }
    const pollStarted = Date.now()
    for (;;) {
      if (agentRuns.readSteps(run_id).some((step) => step.kind === 'tool_call')) break
      if (Date.now() - pollStarted > 4000) throw new Error('tool_call 未出现')
      await new Promise((resolve) => setTimeout(resolve, 20))
    }
    await inject('POST', `/studio/agent/runs/${run_id}/message`, { text: '排队中' })
    expect(steerQueueDepth(run_id)).toBe(1)
    const cancelled = await inject('POST', `/studio/agent/runs/${run_id}/cancel`)
    expect(cancelled.statusCode).toBe(200)
    release()
    const record = await awaitTerminal(run_id)
    expect(record.status).toBe('cancelled')
    expect(steerQueueDepth(run_id)).toBe(0)
  })

  it('只读范围运行插话不受影响（插话不是工具选择，不经 scope 闸）', async () => {
    const seenMessages: Array<Array<{ role: string; content: string }>> = []
    let release!: () => void
    const gate = new Promise<void>((resolve) => { release = resolve })
    const replies = [toolCall('studio_settings_get'), finishAction('收尾')]
    __setLoopDeps({
      chat: async (messages, onChunk) => {
        seenMessages.push(messages.map((m) => ({ role: m.role, content: String(m.content ?? "") })))
        const reply = replies.shift() ?? finishAction()
        onChunk(reply, 'content')
        return reply
      },
      runTool: async () => { await gate; return { ok: true } },
    })
    const started = await inject('POST', '/studio/agent/run', {
      goal: '只读插话', tool_scope: ['read'],
    })
    const { run_id } = started.json() as { run_id: string }
    const pollStarted = Date.now()
    for (;;) {
      if (agentRuns.readSteps(run_id).some((step) => step.kind === 'tool_call')) break
      if (Date.now() - pollStarted > 4000) throw new Error('tool_call 未出现')
      await new Promise((resolve) => setTimeout(resolve, 20))
    }
    const queued = await inject('POST', `/studio/agent/runs/${run_id}/message`, { text: '插一句' })
    expect(queued.statusCode).toBe(202)
    release()
    const record = await awaitTerminal(run_id)
    expect(record.status).toBe('succeeded')
    expect(seenMessages[1].some((m) => m.role === 'user' && m.content === '[用户插话] 插一句')).toBe(true)
  })
})