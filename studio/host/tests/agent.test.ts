/**
 * Agent 生成工具面 + 循环缝判据（可移植模型根计划 T7a）。
 *
 * 钉的事：
 * - studio_gen_image / studio_gen_video 参数面：family / quant / width / height / fps / frames /
 *   prompt / negative / seed / lora / out_name / models / first_frame / last_frame / ref_images /
 *   ref_videos / ref_audios 全在、类型对、prompt 必填（引擎请求契约是唯一权威，工具面不另造形状门）；
 * - 循环缝（__setLoopDeps）：工具入参逐字达执行腿（runTool）；运行级 LLM 档（cfg.base_url）
 *   达 chat 腿 —— 假执行腿收到构造载荷、假 LLM 腿收到 base URL，都落在这枚缝上。
 *
 * 环境隔离同 agent_loop.test：数据根与锚点都钉进临时目录。
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import * as paths from '../src/core/paths.ts'
import * as agentRuns from '../src/core/agent/runs.ts'
import { __setLoopDeps, activeRunBusy, buildSystemPrompt, type LoopDeps } from '../src/core/agent/loop.ts'
import { listAgentTools } from '../src/core/agent/tools.ts'
import { createStudioHost, type StudioHost } from '../src/app.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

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
      const gateStarted = Date.now()
      while (activeRunBusy()) {
        if (Date.now() - gateStarted > 4000) throw new Error('全局运行闸未在超时内清空')
        await new Promise((resolve) => setTimeout(resolve, 10))
      }
      return record
    }
    if (Date.now() - started > timeoutMs) throw new Error(`run ${rid} 未在 ${timeoutMs}ms 内落终态`)
    await new Promise((resolve) => setTimeout(resolve, 20))
  }
}

describe('Agent 生成工具参数面（schema 即唯一权威，引擎契约为口径）', () => {
  const toolOf = (name: string) => listAgentTools().find((tool) => tool.name === name)

  it('共享面全在 + 类型对：family/quant/width/height/prompt/negative/seed/lora/out_name/models', () => {
    for (const name of ['studio_gen_image', 'studio_gen_video']) {
      const props = (toolOf(name)!.inputSchema.properties ?? {}) as Record<string, { type?: string }>
      for (const key of ['family', 'quant', 'width', 'height', 'prompt', 'negative', 'seed',
        'lora', 'out_name', 'models', 'steps', 'size']) {
        expect(props[key], `${name}.${key}`).toBeTruthy()
      }
      expect(props.prompt.type).toBe('string')
      expect(props.negative.type).toBe('string')
      expect(props.family.type).toBe('string')
      expect(props.quant.type).toBe('string')
      expect(props.width.type).toBe('integer')
      expect(props.height.type).toBe('integer')
      expect(props.seed.type).toBe('integer')
      expect(props.lora.type).toBe('array')
      expect(toolOf(name)!.inputSchema.required).toEqual(['prompt'])
    }
  })

  it('视频面全在：fps/frames/mode/first_frame/last_frame/ref_images/ref_videos/ref_audios/audio', () => {
    const props = (toolOf('studio_gen_video')!.inputSchema.properties ?? {}) as Record<string, { type?: string }>
    for (const key of ['fps', 'frames', 'mode', 'first_frame', 'last_frame',
      'ref_images', 'ref_videos', 'ref_audios', 'audio', 'keyframe_noise', 'continue_from']) {
      expect(props[key], `video.${key}`).toBeTruthy()
    }
    expect(props.fps.type).toBe('integer')
    expect(props.frames.type).toBe('integer')
    expect(props.first_frame.type).toBe('string')
    expect(props.last_frame.type).toBe('string')
    expect(props.ref_images.type).toBe('array')
    expect(props.ref_videos.type).toBe('array')
    expect(props.ref_audios.type).toBe('array')
    expect(props.audio.type).toBe('boolean')
  })

  it('图像面：refs 多参考在；视频面字段不串进来', () => {
    const props = (toolOf('studio_gen_image')!.inputSchema.properties ?? {}) as Record<string, { type?: string } | undefined>
    expect(props.refs).toBeTruthy()
    expect(props.refs?.type).toBe('array')
    expect(props.mode).toBeUndefined()
    expect(props.frames).toBeUndefined()
    expect(props.fps).toBeUndefined()
    expect(props.first_frame).toBeUndefined()
    expect(props.last_frame).toBeUndefined()
  })

  it('模型库取件链在注册表上（缺件 → 查缺 → 取件 → 轮询都在）', () => {
    const names = listAgentTools().map((tool) => tool.name)
    for (const name of ['studio_models_gaps', 'studio_model_fetch', 'studio_model_hub_state']) {
      expect(names, name).toContain(name)
    }
  })
})

describe('提示词模板：模型库自动取件链规则（T7c）', () => {
  it('系统位带：缺件 → 查缺 → 取件 → 轮询 → 重试；写闸没开显式报不空转', () => {
    const prompt = buildSystemPrompt('（工具清单快照）')
    expect(prompt).toContain('model_not_found')
    expect(prompt).toContain('model_required')
    expect(prompt).toContain('studio_models_gaps')
    expect(prompt).toContain('studio_model_fetch')
    expect(prompt).toContain('studio_model_hub_state')
    expect(prompt).toContain('agent_writes_disabled')
  })

  it('混合流先编排后生成：编排做完 → 统一生成，不边编排边生成来回烧', () => {
    const prompt = buildSystemPrompt('（工具清单快照）')
    expect(prompt).toContain('混合流先编排后生成')
    expect(prompt).toContain('缺件取件 → 预检判过 → 参数定稿')
    expect(prompt).toContain('批量位优先')
    expect(prompt).toContain('编排做完 = 生成只跑一轮')
  })
})

describe('循环缝：假执行腿收载荷、假 LLM 腿收 base URL（__setLoopDeps）', () => {
  let env: EnvSnapshot
  let tmp: string
  let host: StudioHost | null = null

  beforeEach(async () => {
    env = snapshotEnv()
    tmp = makeTmpDir('agent-seam-')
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

  function inject(method: 'GET' | 'POST', url: string, body?: unknown): Promise<Injected> {
    const opts: Record<string, unknown> = { method, url }
    if (body !== undefined) {
      opts.payload = JSON.stringify(body)
      opts.headers = { 'content-type': 'application/json' }
    }
    return (host!.studio.http.app.inject as (o: Record<string, unknown>) => Promise<Injected>)(opts)
  }

  it('工具入参逐字达 runTool；运行级 LLM 档（base_url）达 chat 腿', async () => {
    const seenTools: Array<{ name: string; args: Record<string, unknown> }> = []
    let seenBaseUrl = ''
    const queue = [
      toolCall('studio_gen_image', {
        prompt: 'a cat', family: 'krea2', quant: 'int8', width: 512, height: 288, seed: 7,
      }),
      finishAction('出图完成'),
    ]
    const deps: Partial<LoopDeps> = {
      chat: async (_messages, onChunk, cfg) => {
        seenBaseUrl = String(cfg?.base_url ?? '')
        const next = queue.shift() ?? finishAction('done')
        onChunk(next, 'content')
        return next
      },
      runTool: async (_svc, name, args) => {
        seenTools.push({ name, args })
        return { id: 'job-1', status: 'queued' }
      },
      pollGen: async () => ({ id: 'job-1', status: 'succeeded', artifacts: [] }),
    }
    __setLoopDeps(deps)
    const started = await inject('POST', '/studio/agent/run', { goal: '出一发图' })
    expect(started.statusCode).toBe(201)
    const { run_id } = started.json() as { run_id: string }
    const record = await awaitTerminal(run_id)
    expect(record.status).toBe('succeeded')
    // 假执行腿收到（工具名，入参）逐字 —— 构造载荷原样进工具链，循环不加工。
    expect(seenTools).toHaveLength(1)
    expect(seenTools[0].name).toBe('studio_gen_image')
    expect(seenTools[0].args).toEqual({
      prompt: 'a cat', family: 'krea2', quant: 'int8', width: 512, height: 288, seed: 7,
    })
    // 假 LLM 腿收到运行级档：base_url 正是设置文件里那枚（客户端工厂吃 base URL 同一条缝）。
    expect(seenBaseUrl).toBe('https://api.example.com/v1')
  })
})