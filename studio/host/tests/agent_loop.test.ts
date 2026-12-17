/**
 * 程序内 agent 循环判据（计划 §三 第 5 步）：脚本化假 LLM 驱动状态机全路径。
 *
 * 钉的事：
 * - finish / 解析失败重试（×2 用尽显式 agent_action_parse_failed）/ 触顶 / 取消；
 * - 工具面：未知工具码回喂不炸运行、agent_writes 关闸透传 agent_writes_disabled、
 *   生成腿轮询到终态回喂；
 * - 全局单运行 409；会话增删查、级联删除、run 缺省建会话；
 * - 上下文携带上限与截断明账（context_truncated）；落盘形状；启动清扫 interrupted；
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
import { __setLoopDeps, activeRunBusy, type LoopDeps } from '../src/core/agent/loop.ts'
import { AGENT_TOOLS } from '../src/core/agent/tools.ts'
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

  it('上下文携带：超上限从头截断，运行记录明账 context_truncated', async () => {
    const record = sessions.newSession()
    for (let i = 0; i < sessions.CONTEXT_MESSAGES_MAX + 5; i += 1) {
      sessions.appendLog(record.id, 'old-run', i % 2 === 0 ? 'user' : 'assistant', 'note', `历史消息 ${i}`)
    }
    __setLoopDeps({ chat: chatScript([finishAction()]) })
    const started = await inject('POST', '/studio/agent/run', {
      goal: '带旧上下文续发', session_id: record.id,
    })
    const { run_id } = started.json() as { run_id: string }
    const done = await awaitTerminal(run_id)
    expect(done.status).toBe('succeeded')
    expect(done.context_truncated).toBe(true)
    const notes = agentRuns.readSteps(run_id).filter((step) => step.kind === 'note')
    expect(notes.some((step) => step.text.includes('截断'))).toBe(true)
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
    expect(systemText).toContain('附带素材')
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
      status: 'running', steps: 2, max_steps: 40, context_truncated: false,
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
    const tool = AGENT_TOOLS.find((candidate) => candidate.name === 'studio_settings_get')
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
})