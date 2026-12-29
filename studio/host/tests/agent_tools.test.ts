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
import { listAgentTools, stripToken, withSizeFields, withModelField, withLoraField, withVideoModeFields, withGenPreset, resolveBatchPrompts, applySeedRoll, materialVaeRoles, fillMaterialVae, withMaterialPaths, withFactoryVideoLora } from '../src/core/agent/tools.ts'
import type { StudioService } from '../src/kernel/studio.ts'
import { expandTurbo, turboById, turboOptionOf, type TurboRow } from '../src/core/turbo.ts'
import type { GenPresetRow } from '../src/core/gen_presets.ts'
import { createStudioHost, type StudioHost } from '../src/app.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

const TOOL_NAMES = [
  'studio_info', 'studio_caps', 'studio_media_list', 'studio_media_text',
  'studio_prompts_list', 'studio_prompts_load', 'studio_recipes_list', 'studio_recipes_load',
  'studio_storyboard_shots',
  'studio_skills_list', 'studio_skills_load',
  'studio_canvas_list', 'studio_canvas_get', 'studio_tasks_list',
  'studio_models_list', 'studio_settings_get', 'studio_logs', 'studio_telemetry', 'studio_memory',
  // 3.2 生成与作业
  'studio_gen_image', 'studio_gen_video', 'studio_gen_image_batch', 'studio_gen_video_batch', 'studio_gen_preview', 'studio_job_get', 'studio_job_events', 'studio_job_cancel',
  'studio_session_unload', 'studio_session_load', 'studio_turbo',
  'studio_models_gaps', 'studio_model_hub_state', 'studio_model_fetch', 'studio_continuation_record', 'studio_artifact_request',
  // 3.3 写操作（agent_writes 总闸）
  'studio_prompts_save', 'studio_prompts_delete', 'studio_recipes_save', 'studio_recipes_delete',
  'studio_canvas_save', 'studio_canvas_delete',   'studio_media_take', 'studio_media_delete', 'studio_media_upload',
  'studio_models_scan', 'studio_engine_restart', 'studio_shell', 'studio_shell_bg', 'studio_providers',
  'studio_tela_serve', 'studio_comfyui',
  // 生成预设库（写闸同面；list 只读）
  'studio_gen_presets_list', 'studio_gen_presets_save', 'studio_gen_presets_delete',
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

  function inject(method: 'GET' | 'POST' | 'DELETE', url: string, body?: unknown) {
    const opts: Record<string, unknown> = { method, url }
    if (body !== undefined) {
      opts.payload = JSON.stringify(body)
      opts.headers = { 'content-type': 'application/json' }
    }
    return host!.studio.http.app.inject(opts)
  }

  /** callTool 的返回在 SDK 类型上是宽口径：取 isError + 内容里的 code 走这一发。 */
  function toolFailure(res: unknown): { isError: boolean; code: string } {
    const typed = res as { isError?: boolean; content?: Array<{ text?: string }> }
    const first = typed.content?.[0]?.text ?? '{}'
    return { isError: Boolean(typed.isError), code: (JSON.parse(first) as { code?: string }).code ?? '' }
  }

  it('注册表：54 枚工具、名字不重、入参都是 object schema', () => {
    expect(listAgentTools().map((tool) => tool.name).sort()).toEqual([...TOOL_NAMES].sort())
    for (const tool of listAgentTools()) {
      expect(tool.inputSchema.type, tool.name).toBe('object')
      expect(tool.description.length, tool.name).toBeGreaterThan(0)
    }
  })

  it('批量视频工具：prompts 闸 + 外部 provider 显式拒（不发出一发）', async () => {
    const client = await connectClient()
    // prompts 缺 / 全空 → 显式拒（不静默发空批）
    const missing = toolFailure(await client.callTool({
      name: 'studio_gen_video_batch', arguments: {},
    }))
    expect(missing.isError).toBe(true)
    expect(missing.code).toBe('batch_prompts_missing')
    const blank = toolFailure(await client.callTool({
      name: 'studio_gen_video_batch', arguments: { prompts: ['  ', ''] },
    }))
    expect(blank.isError).toBe(true)
    expect(blank.code).toBe('batch_prompts_missing')
    // 外部 provider 腿没搬：显式拒（不静默折回引擎）
    const external = toolFailure(await client.callTool({
      name: 'studio_gen_video_batch', arguments: { prompts: ['x'], provider: 'tela' },
    }))
    expect(external.isError).toBe(true)
    expect(external.code).toBe('batch_provider_unsupported')
    // 图像批量同一条公共腿：prompts 闸 + provider 闸同码
    const imgMissing = toolFailure(await client.callTool({
      name: 'studio_gen_image_batch', arguments: { prompts: [] },
    }))
    expect(imgMissing.isError).toBe(true)
    expect(imgMissing.code).toBe('batch_prompts_missing')
    const imgExternal = toolFailure(await client.callTool({
      name: 'studio_gen_image_batch', arguments: { prompts: ['x'], provider: 'comfyui' },
    }))
    expect(imgExternal.isError).toBe(true)
    expect(imgExternal.code).toBe('batch_provider_unsupported')
    await client.close()
  })

  it('种子滚算 applySeedRoll：缺 / ≤0 掷真种子，钉住的（>0）原样透传', () => {
    expect(applySeedRoll({ seed: 42 }).seed).toBe(42)
    for (const bad of [undefined, 0, -1, 'x', null, '']) {
      const rolled = Number(applySeedRoll({ seed: bad }).seed)
      expect(Number.isInteger(rolled) && rolled > 0, String(bad)).toBe(true)
    }
    // 多掷不同颗（批量各发同种子会同图）
    const rolls = new Set(Array.from({ length: 8 }, () => applySeedRoll({}).seed))
    expect(rolls.size).toBeGreaterThan(1)
  })

  it('生成工具参数面补齐页面契约键：采样/注意力/缓存/参考/donor 都在 schema 里', () => {
    const image = listAgentTools().find((tool) => tool.name === 'studio_gen_image')
    const video = listAgentTools().find((tool) => tool.name === 'studio_gen_video')
    const shared = ['cfg', 'sampler', 'scheduler', 'shift', 'attn', 'step_cache', 'quant', 'lora', 'steps', 'seed']
    for (const key of shared) {
      expect(Object.keys((image!.inputSchema.properties ?? {}) as object), `image.${key}`).toContain(key)
      expect(Object.keys((video!.inputSchema.properties ?? {}) as object), `video.${key}`).toContain(key)
    }
    expect(Object.keys((image!.inputSchema.properties ?? {}) as object)).toContain('refs')
    expect(Object.keys((video!.inputSchema.properties ?? {}) as object)).toContain('plato_key')
    expect(Object.keys((image!.inputSchema.properties ?? {}) as object)).toContain('models')
    expect(Object.keys((video!.inputSchema.properties ?? {}) as object)).toContain('models')
    expect(Object.keys((image!.inputSchema.properties ?? {}) as object)).toContain('turbo')
    expect(Object.keys((video!.inputSchema.properties ?? {}) as object)).toContain('turbo')
    expect(Object.keys((image!.inputSchema.properties ?? {}) as object)).toContain('preset')
    expect(Object.keys((video!.inputSchema.properties ?? {}) as object)).toContain('preset')
  })

  it('preview 工具参数面：kind + 生成共享键都在 schema、无 predict 位；无效 kind 工具面显式拒（不触引擎）', async () => {
    const preview = listAgentTools().find((tool) => tool.name === 'studio_gen_preview')
    expect(preview).toBeTruthy()
    const keys = Object.keys((preview!.inputSchema.properties ?? {}) as object)
    for (const key of ['kind', 'prompt', 'family', 'quant', 'steps', 'cfg', 'sampler',
      'scheduler', 'attn', 'lora', 'models', 'turbo', 'preset', 'frames', 'mode']) {
      expect(keys, `preview.${key}`).toContain(key)
    }
    expect(keys).not.toContain('predict')
    expect(preview!.inputSchema.required).toEqual(['prompt'])
    const client = await connectClient()
    try {
      const badKind = toolFailure(await client.callTool({
        name: 'studio_gen_preview', arguments: { prompt: 'x', kind: 'bogus' },
      }))
      expect(badKind.isError).toBe(true)
      expect(badKind.code).toBe('preview_kind_invalid')
    } finally {
      await client.close()
    }
  })

  it('preview 工具引擎缺席：与 /engine/dry-run 转发同源码（engine_unavailable，不静默吞）', async () => {
    const client = await connectClient()
    try {
      const preview = toolFailure(await client.callTool({
        name: 'studio_gen_preview', arguments: { prompt: 'x' },
      }))
      expect(preview.isError).toBe(true)
      expect(preview.code).toBe('engine_unavailable')
    } finally {
      await client.close()
    }
  })

  it('加速档：vdn 钉角色候选、清 LoRA、步数取窗口最大；摆不出显式说原因', () => {
    const rows: TurboRow[] = [
      { name: 'vdn_stage_8step.safetensors', path: 'F:\\models\\vdn\\vdn_stage_8step.safetensors', dir: 'vdn', role: 'vdn_stage', engine_family: 'n/a', family: '未分类' },
    ]
    const fam = {
      roles: [{ role: 'vdn_stage' }],
      sampling: { kernels: ['er_sde'], schedulers: ['beta'], steps_by_scheduler: { beta: [4, 8] }, shift: 3 },
    }
    const def = turboById('vdn')
    expect(def).not.toBeNull()
    expect(turboOptionOf(def!, fam, rows, true, 'h3').disabled).toBe(false)
    const patch = expandTurbo(def!, fam, rows, 'h3')
    expect(patch.models.vdn_stage).toBe('vdn_stage_8step.safetensors')
    expect(patch.models.adapter).toBe('') // 互斥角色格清回自动
    expect(patch.lora).toEqual([])
    expect(patch.scheduler).toBe('beta')
    expect(patch.steps).toBe(8) // 窗口里取最大档
    expect(patch.shift).toBe(3)
    expect(turboOptionOf(def!, null, rows, true, 'h3').reason).toBe('这一家没有声明这个角色')
  })

  it('加速档 plato：donor 投影候选裸名进请求；能力位没验收显式拒', () => {
    const rows: TurboRow[] = [
      { name: 'donor.safetensors', path: 'F:\\models\\plato_keys\\donor.safetensors', dir: 'plato_keys', role: 'plato_keys', engine_family: 'n/a', family: '未分类' },
      { name: 'snapshot.hiddens.pt', path: 'F:\\models\\plato_keys\\snapshot.hiddens.pt', dir: 'plato_keys', role: 'plato_keys', engine_family: 'n/a', family: '未分类' },
    ]
    const def = turboById('plato')
    expect(def).not.toBeNull()
    expect(turboOptionOf(def!, null, rows, true, 'h3').reason).toBe('这一家没有验收 donor 投影能力位')
    const fam = { capabilities: { plato_keys: true } }
    expect(turboOptionOf(def!, fam, rows, true, 'h3').disabled).toBe(false)
    expect(expandTurbo(def!, fam, rows, 'h3').plato_key).toBe('donor.safetensors')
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

  it('studio_storyboard_shots 与路由同码（空 prompt llm_prompt_missing；没密钥 llm_key_missing）', async () => {
    const client = await connectClient()
    try {
      const emptyTool = toolFailure(await client.callTool({ name: 'studio_storyboard_shots', arguments: {} }))
      expect(emptyTool.isError).toBe(true)
      expect(emptyTool.code).toBe('llm_prompt_missing')
      const emptyRoute = await inject('POST', '/studio/llm/storyboard', {})
      expect(emptyRoute.statusCode).toBe(400)
      expect((emptyRoute.json() as Record<string, unknown>).code).toBe('llm_prompt_missing')
      const noKeyTool = toolFailure(await client.callTool({
        name: 'studio_storyboard_shots', arguments: { prompt: '一只猫走过站台' },
      }))
      expect(noKeyTool.isError).toBe(true)
      expect(noKeyTool.code).toBe('llm_key_missing')
      const noKeyRoute = await inject('POST', '/studio/llm/storyboard', { prompt: '一只猫走过站台' })
      expect(noKeyRoute.statusCode).toBe(409)
      expect((noKeyRoute.json() as Record<string, unknown>).code).toBe('llm_key_missing')
    } finally {
      await client.close()
    }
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

  it('studio_skills_list 与 GET /studio/skills 同构；studio_skills_load 与 POST /studio/skills/load 同码', async () => {
    const customDir = path.join(paths.skillsDir(), 'custom', 'agent_probe_skill')
    fs.mkdirSync(customDir, { recursive: true })
    fs.writeFileSync(path.join(customDir, 'skill.md'), [
      '---', 'name: agent_probe_skill', 'cn_name: Agent 探针技能', 'category: image_enhance', '---', '', 'PROBE BODY',
    ].join('\n'), 'utf8')
    fs.writeFileSync(path.join(customDir, 'config.json'), JSON.stringify({
      title: 'Agent 探针技能', desc: '', category: 'image_enhance',
      defaults: { width: 512, height: 512, steps: 4 },
    }), 'utf8')
    const client = await connectClient()

    const list = await client.callTool({ name: 'studio_skills_list', arguments: {} })
    const route = await inject('GET', '/studio/skills')
    const routeBody = route.json() as Record<string, unknown>
    delete routeBody.success
    expect(list.structuredContent).toEqual(routeBody)
    const listed = (list.structuredContent as { skills: Array<{ id: string }> }).skills
    expect(listed.some((row) => row.id === 'agent_probe_skill')).toBe(true)

    const loaded = await client.callTool({ name: 'studio_skills_load', arguments: { id: 'agent_probe_skill' } })
    const routeLoad = await inject('POST', '/studio/skills/load', { id: 'agent_probe_skill' })
    const routeLoadBody = routeLoad.json() as Record<string, unknown>
    delete routeLoadBody.success
    expect(loaded.structuredContent).toEqual(routeLoadBody)
    const skill = (loaded.structuredContent as { skill: { body: string; defaults: Record<string, unknown> } }).skill
    expect(skill.body).toContain('PROBE BODY')
    expect(skill.defaults).toMatchObject({ width: 512, height: 512, steps: 4 })

    // 未知 id：工具与路由同码（skills_not_found · 404）。
    const unknown = toolFailure(await client.callTool({ name: 'studio_skills_load', arguments: { id: 'no_such_skill' } }))
    expect(unknown.isError).toBe(true)
    expect(unknown.code).toBe('skills_not_found')
    const routeBad = await inject('POST', '/studio/skills/load', { id: 'no_such_skill' })
    expect(routeBad.statusCode).toBe(404)
    expect((routeBad.json() as { code?: string }).code).toBe('skills_not_found')
    await client.close()
  })

  it('3.2 闸门与引擎缺席：gen / job 工具的 code 与 /engine/* 路由逐字同源', async () => {
    const client = await connectClient()
    const gen = toolFailure(await client.callTool({ name: 'studio_gen_image', arguments: { prompt: 'x' } }))
    const routeGen = await inject('POST', '/engine/image/generate')
    const routeGenBody = routeGen.json() as { error?: { code?: string } }
    expect(gen.isError).toBe(true)
    expect(gen.code).toBe(routeGenBody.error?.code)
    expect(gen.code).toBe('engine_unavailable')
    const jobGet = toolFailure(await client.callTool({ name: 'studio_job_get', arguments: { job_id: 'nope' } }))
    const routeJob = await inject('GET', '/engine/jobs/nope')
    const routeJobBody = routeJob.json() as { error?: { code?: string } }
    expect(jobGet.code).toBe(routeJobBody.error?.code)
    const events = toolFailure(await client.callTool({ name: 'studio_job_events', arguments: { job_id: 'nope' } }))
    expect(events.code).toBe('engine_unavailable')
    const unload = toolFailure(await client.callTool({ name: 'studio_session_unload', arguments: {} }))
    const routeUnload = await inject('POST', '/engine/session/unload')
    const routeUnloadBody = routeUnload.json() as { error?: { code?: string } }
    expect(unload.code).toBe(routeUnloadBody.error?.code)
    expect(unload.code).toBe('engine_unavailable')
    const load = toolFailure(await client.callTool({ name: 'studio_session_load', arguments: { family: 'qwen21' } }))
    const routeLoad = await inject('POST', '/engine/session/load', { family: 'qwen21' })
    const routeLoadBody = routeLoad.json() as { error?: { code?: string } }
    expect(load.code).toBe(routeLoadBody.error?.code)
    expect(load.code).toBe('engine_unavailable')
    await client.close()
  })

  it('预热工具参数面：引擎契约四键（family 必填、models / quant / attn 可选）', () => {
    const tool = listAgentTools().find((item) => item.name === 'studio_session_load')
    expect(tool).toBeTruthy()
    expect(Object.keys((tool!.inputSchema.properties ?? {}) as object).sort())
      .toEqual(['attn', 'family', 'models', 'quant'])
    expect(tool!.inputSchema.required).toEqual(['family'])
  })

  it('3.3 写闸：默认关 = 显式拒；打开后写读删闭环；审计带 detail', async () => {
    const client = await connectClient()
    const closed = toolFailure(await client.callTool({
      name: 'studio_prompts_save', arguments: { name: 'agent_probe', text: 'hello' },
    }))
    expect(closed.isError).toBe(true)
    expect(closed.code).toBe('agent_writes_disabled')

    host!.studio.config.update({ agent_writes: true })
    expect(host!.studio.config.current().agent_writes).toBe(true)

    const saved = await client.callTool({
      name: 'studio_prompts_save', arguments: { name: 'agent_probe', text: 'hello agent' },
    })
    expect(saved.isError ?? false).toBe(false)
    const loaded = await client.callTool({ name: 'studio_prompts_load', arguments: { name: 'agent_probe' } })
    const loadedText = (loaded as { content?: Array<{ text?: string }> }).content?.[0]?.text ?? '{}'
    expect((JSON.parse(loadedText) as { text?: string }).text).toBe('hello agent')
    const deleted = await client.callTool({ name: 'studio_prompts_delete', arguments: { name: 'agent_probe' } })
    expect(deleted.isError ?? false).toBe(false)

    host!.studio.config.update({ agent_writes: false })
    const lines = fs.readFileSync(path.join(paths.logsDir(), 'agent-audit.jsonl'), 'utf8').trim().split('\n')
    const savedLine = lines.map((line) => JSON.parse(line) as Record<string, unknown>)
      .find((row) => row.tool === 'studio_prompts_save' && row.ok === true)
    expect(savedLine?.detail).toBeTruthy()
    await client.close()
  })

  it('生成预设库三枚与 /studio/gen/presets 路由同构（写闸同面、码同源、审计带 detail）', async () => {
    const client = await connectClient()
    // 写闸关闭态：save 显式拒；list 只读不受此闸。
    const closedSave = toolFailure(await client.callTool({
      name: 'studio_gen_presets_save',
      arguments: { name: 'x', page: 'image', seed: { family: 'qwen21' } },
    }))
    expect(closedSave.isError).toBe(true)
    expect(closedSave.code).toBe('agent_writes_disabled')
    const listClosed = await client.callTool({ name: 'studio_gen_presets_list', arguments: {} })
    expect(listClosed.isError ?? false).toBe(false)

    host!.studio.config.update({ agent_writes: true })
    // list 同构：GET 路由无 success 位，深度相等。
    const list = await client.callTool({ name: 'studio_gen_presets_list', arguments: {} })
    const routeList = await inject('GET', '/studio/gen/presets')
    expect(list.structuredContent).toEqual(routeList.json())

    // save 同构：路由回 {success, preset}，工具剥 success 位（两发各自落库，id / 时间戳各是各的，
    // 比形状不比这两颗）。
    const body = {
      name: 'agent probe', page: 'video', prompt: 'p',
      seed: { family: 'qwen21', frames: 90, two_pass: true },
    }
    const saved = await client.callTool({ name: 'studio_gen_presets_save', arguments: body })
    expect(saved.isError ?? false).toBe(false)
    const routeSave = await inject('POST', '/studio/gen/presets', body)
    const routeSaveBody = routeSave.json() as Record<string, unknown>
    delete routeSaveBody.success
    expect(Object.keys(saved.structuredContent as object)).toEqual(Object.keys(routeSaveBody))
    const savedPreset = (saved.structuredContent as { preset: Record<string, unknown> }).preset
    const routePreset = routeSaveBody.preset as Record<string, unknown>
    expect({ ...savedPreset, id: routePreset.id, created_ms: routePreset.created_ms }).toEqual(routePreset)
    const presetId = String(savedPreset.id)

    // 坏 seed 同码：工具与路由同源 preset_seed_invalid（路由 400）。
    const badSeed = toolFailure(await client.callTool({
      name: 'studio_gen_presets_save', arguments: { name: 'bad', page: 'image', seed: { steps: 999 } },
    }))
    expect(badSeed.isError).toBe(true)
    expect(badSeed.code).toBe('preset_seed_invalid')
    const routeBad = await inject('POST', '/studio/gen/presets', { name: 'bad', page: 'image', seed: { steps: 999 } })
    expect(routeBad.statusCode).toBe(400)
    expect((routeBad.json() as { code?: string }).code).toBe('preset_seed_invalid')

    // delete 同构：工具删工具存的那条、路由删路由存的那条（各删各的，不抢同一条）；
    // 不在库同码 preset_not_found（路由 404）。
    const deleted = await client.callTool({ name: 'studio_gen_presets_delete', arguments: { id: presetId } })
    expect(deleted.isError ?? false).toBe(false)
    const routeDel = await inject('DELETE', `/studio/gen/presets/${String(routePreset.id)}`)
    const routeDelBody = routeDel.json() as Record<string, unknown>
    delete routeDelBody.success
    expect(deleted.structuredContent).toEqual(routeDelBody)
    const missing = toolFailure(await client.callTool({ name: 'studio_gen_presets_delete', arguments: { id: 'nope_1' } }))
    expect(missing.isError).toBe(true)
    expect(missing.code).toBe('preset_not_found')
    const routeMissing = await inject('DELETE', '/studio/gen/presets/nope_1')
    expect(routeMissing.statusCode).toBe(404)
    expect((routeMissing.json() as { code?: string }).code).toBe('preset_not_found')

    // 审计 detail：save 挂 {name, page, id}、delete 挂 {id, removed:true}；list（只读）不挂。
    host!.studio.config.update({ agent_writes: false })
    const lines = fs.readFileSync(path.join(paths.logsDir(), 'agent-audit.jsonl'), 'utf8').trim().split('\n')
    const auditRows = lines.map((line) => JSON.parse(line) as Record<string, unknown>)
    const savedLine = auditRows.find((row) => row.tool === 'studio_gen_presets_save' && row.ok === true)
    expect(savedLine?.detail).toMatchObject({ name: 'agent probe', page: 'video', id: presetId })
    const delLine = auditRows.find((row) => row.tool === 'studio_gen_presets_delete' && row.ok === true)
    expect(delLine?.detail).toMatchObject({ id: presetId, removed: true })
    const listLine = auditRows.find((row) => row.tool === 'studio_gen_presets_list')
    expect(listLine?.detail).toBeUndefined()
    await client.close()
  })

  it('3.3 写闸打开后：media_take / media_upload / media_delete 闭环（带前后在场性审计）', async () => {
    host!.studio.config.update({ agent_writes: true })
    const client = await connectClient()
    const png = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])
    const up = await client.callTool({
      name: 'studio_media_upload',
      arguments: { filename: 'agent_probe.png', data_base64: png.toString('base64') },
    })
    const upRow = up.structuredContent as Record<string, unknown>
    expect(upRow.id).toMatch(/^input\//)
    const outId = 'output/agent_probe.png'
    fs.mkdirSync(paths.outRoot(), { recursive: true })
    fs.writeFileSync(path.join(paths.outRoot(), 'agent_probe.png'), png)
    const taken = await client.callTool({ name: 'studio_media_take', arguments: { id: outId } })
    expect((taken.structuredContent as Record<string, unknown>).id).toMatch(/^input\//)
    const del = await client.callTool({ name: 'studio_media_delete', arguments: { id: outId } })
    const delRow = del.structuredContent as Record<string, unknown>
    expect(delRow.existed_before).toBe(true)
    expect(delRow.exists_after).toBe(false)
    host!.studio.config.update({ agent_writes: false })
    await client.close()
  })

  it('studio_shell：写闸 + agent_shell 双闸、cwd 逃根显式拒、真跑闭环带审计', async () => {
    const client = await connectClient()
    // 写闸关：先吃 agent_writes_disabled（子闸在前也不放行）。
    const closed = toolFailure(await client.callTool({
      name: 'studio_shell', arguments: { command: process.execPath, args: ['-e', 'process.exit(0)'] },
    }))
    expect(closed.isError).toBe(true)
    expect(closed.code).toBe('agent_writes_disabled')

    host!.studio.config.update({ agent_writes: true })
    // 写闸开、终端子闸关：显式拒。
    const shellClosed = toolFailure(await client.callTool({ name: 'studio_shell', arguments: { command: process.execPath } }))
    expect(shellClosed.isError).toBe(true)
    expect(shellClosed.code).toBe('agent_shell_disabled')

    host!.studio.config.update({ agent_shell: true })
    // cwd 逃出项目根：显式拒。
    const escaped = toolFailure(await client.callTool({
      name: 'studio_shell', arguments: { command: process.execPath, args: ['-e', '0'], cwd: '..' },
    }))
    expect(escaped.isError).toBe(true)
    expect(escaped.code).toBe('shell_cwd_outside_root')

    // 真跑闭环：node 自身跑一行脚本（直 spawn 不过 shell）。
    const ran = await client.callTool({
      name: 'studio_shell', arguments: { command: process.execPath, args: ['-e', 'console.log(6*7)'] },
    })
    const row = ran.structuredContent as Record<string, unknown>
    expect(ran.isError ?? false).toBe(false)
    expect(row.ok).toBe(true)
    expect(row.exit_code).toBe(0)
    expect(String(row.stdout)).toContain('42')

    // shell 模式：命令串即整段脚本（win32 pwsh/powershell，POSIX /bin/sh）。
    // pwsh 语义：带空格路径要 & call operator（裸引号串是表达式不是命令）。
    const shellCmd = process.platform === 'win32'
      ? `& "${process.execPath}" -e "console.log('SH-OK')"`
      : `'${process.execPath}' -e "console.log('SH-OK')"`
    const shellRun = await client.callTool({
      name: 'studio_shell',
      arguments: { command: shellCmd, shell: true },
    })
    const shellRow = shellRun.structuredContent as Record<string, unknown>
    expect(shellRun.isError ?? false).toBe(false)
    expect(shellRow.ok).toBe(true)
    expect(String(shellRow.stdout)).toContain('SH-OK')
    // shell 开时 args 不收：显式拒，不静默丢。
    const withArgs = toolFailure(await client.callTool({
      name: 'studio_shell', arguments: { command: 'x', shell: true, args: ['-v'] },
    }))
    expect(withArgs.isError).toBe(true)
    expect(withArgs.code).toBe('shell_args_with_shell')

    host!.studio.config.update({ agent_writes: false, agent_shell: false })
    const lines = fs.readFileSync(path.join(paths.logsDir(), 'agent-audit.jsonl'), 'utf8').trim().split('\n')
    const shellLine = lines.map((line) => JSON.parse(line) as Record<string, unknown>)
      .find((lineRow) => lineRow.tool === 'studio_shell' && lineRow.ok === true)
    expect(shellLine?.detail).toBeTruthy()
    expect((shellLine?.detail as Record<string, unknown>).exit_code).toBe(0)
    await client.close()
  })

  it('studio_shell_bg：同闸、ready 探测、logs/status/stop 闭环、未知 id 显式拒', async () => {
    const client = await connectClient()
    // 闸未开：显式拒（与 studio_shell 同闸）。
    const closed = toolFailure(await client.callTool({ name: 'studio_shell_bg', arguments: { action: 'status', id: 'bg1' } }))
    expect(closed.isError).toBe(true)
    expect(closed.code).toBe('agent_writes_disabled')

    host!.studio.config.update({ agent_writes: true, agent_shell: true })
    // ready_pattern：等脚本把标记打进输出才算 ready。
    const started = await client.callTool({
      name: 'studio_shell_bg',
      arguments: {
        action: 'start', command: process.execPath,
        args: ['-e', 'console.log("BG-READY"); setInterval(() => {}, 1000)'],
        ready_pattern: 'BG-READY', ready_timeout_ms: 5000,
      },
    })
    const startRow = started.structuredContent as Record<string, unknown>
    expect(started.isError ?? false).toBe(false)
    expect(startRow.ok).toBe(true)
    expect(startRow.ready).toBe(true)
    const id = String(startRow.id)

    const status = await client.callTool({ name: 'studio_shell_bg', arguments: { action: 'status', id } })
    expect((status.structuredContent as Record<string, unknown>).running).toBe(true)
    const logs = await client.callTool({ name: 'studio_shell_bg', arguments: { action: 'logs', id } })
    const logsRow = logs.structuredContent as Record<string, unknown>
    expect(String(logsRow.stdout)).toContain('BG-READY')

    const stopped = await client.callTool({ name: 'studio_shell_bg', arguments: { action: 'stop', id } })
    expect((stopped.structuredContent as Record<string, unknown>).already_exited).toBe(false)
    const unknown = toolFailure(await client.callTool({ name: 'studio_shell_bg', arguments: { action: 'status', id: 'bg4096' } }))
    expect(unknown.isError).toBe(true)
    expect(unknown.code).toBe('shell_bg_unknown')

    host!.studio.config.update({ agent_writes: false, agent_shell: false })
    await client.close()
  })

  it('provider 选家：状态面同构、图像位外部家显式拒、视频外部家走 providers 路由', async () => {
    const client = await connectClient()
    // 状态面：三家都在（可用性随环境，显式明账不猜）。
    const status = await client.callTool({ name: 'studio_providers', arguments: {} })
    const statusRow = status.structuredContent as { providers?: Array<{ id?: string }> }
    expect(status.isError ?? false).toBe(false)
    const ids = (statusRow.providers ?? []).map((row) => row.id)
    expect(ids).toContain('neolab')
    expect(ids).toContain('tela')
    expect(ids).toContain('comfyui')

    // 图像位给外部家：显式拒（providers 腿只视频）。
    const image = toolFailure(await client.callTool({
      name: 'studio_gen_image', arguments: { prompt: 'x', provider: 'tela' },
    }))
    expect(image.isError).toBe(true)
    expect(image.code).toBe('provider_image_unsupported')

    // 视频位给外部家：走 providers 路由（测试环境探不动 = 显式失败码，不静默）。
    // llm_window 钉 off：真 strata 在场时开窗要等它可卸（收窗的后台预热期间 strata 在
    // loading，/unload?wait=30 逐轮 409 busy 重试到 180s 截止，撑爆测试超时）。
    // 这条考的是选家路由语义，不考窗。
    host!.studio.config.update({ llm_window: 'off' })
    const video = toolFailure(await client.callTool({
      name: 'studio_gen_video', arguments: { prompt: 'x', provider: 'comfyui' },
    }))
    expect(video.isError).toBe(true)
    expect(video.code).not.toBe('')
    await client.close()
  })

  it('studio_tela_serve：写闸闸、status 不装在飞、set 写 tela_*、start 拉不起显式拒', async () => {
    const client = await connectClient()
    const closed = toolFailure(await client.callTool({ name: 'studio_tela_serve', arguments: { action: 'status' } }))
    expect(closed.isError).toBe(true)
    expect(closed.code).toBe('agent_writes_disabled')

    // 模型根钉进 tmp + 造齐 tela 角色解析要的目录与件：不依赖机器模型库（可移植判据）。
    // start 的角色解析先于 spawn —— 缺目录会抢在 spawn 之前显式拒，盖掉这一发要验的 spawn 失败。
    process.env.NEO_MODEL_ROOT = tmp
    paths.resetPathCache()
    fs.mkdirSync(path.join(tmp, 'diffusion_models', 'MiniMaxH3'), { recursive: true })
    fs.mkdirSync(path.join(tmp, 'text_encoders'), { recursive: true })
    fs.mkdirSync(path.join(tmp, 'vae'), { recursive: true })
    fs.writeFileSync(path.join(tmp, 'diffusion_models', 'MiniMaxH3',
      'minimax_h3_fl2va_pruned_int8_convrot.safetensors'), '')
    fs.writeFileSync(path.join(tmp, 'text_encoders',
      'qwen3vl_32b_minimax_h3_int8_convrot.safetensors'), '')
    fs.writeFileSync(path.join(tmp, 'vae', 'minimax_h3_video_vae_int8_convrot.safetensors'), '')
    fs.writeFileSync(path.join(tmp, 'vae', 'minimax_h3_audio_vae.safetensors'), '')

    host!.studio.config.update({ agent_writes: true, tela_exe: path.join(tmp, 'no-such-tela.exe') })
    const status = await client.callTool({ name: 'studio_tela_serve', arguments: { action: 'status' } })
    const statusRow = status.structuredContent as Record<string, unknown>
    expect(status.isError ?? false).toBe(false)
    expect(statusRow.running).toBe(false)
    expect(statusRow.ready).toBeNull()

    // exe 指到不存在的文件：start 显式拒（不装起进程成功）。
    const started = toolFailure(await client.callTool({
      name: 'studio_tela_serve', arguments: { action: 'start', ready_timeout_ms: 3000 },
    }))
    expect(started.isError).toBe(true)
    expect(started.code).toBe('tela_serve_spawn_failed')

    const set = await client.callTool({
      name: 'studio_tela_serve', arguments: { action: 'set', tela_mode: 'serve', tela_serve_port: 19991 },
    })
    const setRow = set.structuredContent as { set?: string[] }
    expect(set.isError ?? false).toBe(false)
    expect(setRow.set).toContain('tela_mode')
    expect(setRow.set).toContain('tela_serve_port')

    host!.studio.config.update({ agent_writes: false })
    await client.close()
  })

  it('studio_comfyui：写闸闸、exe 未设显式拒、拉不起显式拒、status 不装在飞', async () => {
    const client = await connectClient()
    const closed = toolFailure(await client.callTool({ name: 'studio_comfyui', arguments: { action: 'status' } }))
    expect(closed.isError).toBe(true)
    expect(closed.code).toBe('agent_writes_disabled')

    host!.studio.config.update({ agent_writes: true })
    // exe 未设：start 显式拒（不装拉起成功）。
    const missing = toolFailure(await client.callTool({
      name: 'studio_comfyui', arguments: { action: 'start', ready_timeout_ms: 3000 },
    }))
    expect(missing.isError).toBe(true)
    expect(missing.code).toBe('comfyui_exe_missing')

    const set = await client.callTool({
      name: 'studio_comfyui', arguments: { action: 'set', comfyui_exe: path.join(tmp, 'no-such-launcher.exe') },
    })
    expect(set.isError ?? false).toBe(false)
    const started = toolFailure(await client.callTool({
      name: 'studio_comfyui', arguments: { action: 'start', ready_timeout_ms: 3000 },
    }))
    expect(started.isError).toBe(true)
    expect(started.code).toBe('comfyui_spawn_failed')

    const status = await client.callTool({ name: 'studio_comfyui', arguments: { action: 'status' } })
    const statusRow = status.structuredContent as Record<string, unknown>
    expect(status.isError ?? false).toBe(false)
    expect(statusRow.running).toBe(false)

    host!.studio.config.update({ agent_writes: false })
    await client.close()
  })
})

describe('size 便利位（CLI 同口径换算，引擎契约只认 width/height）', () => {
  it('size 换算 width/height；显式 width/height 优先；坏形状显式拒 size_invalid', () => {
    expect(withSizeFields({ prompt: 'p', size: '1024x576' })).toEqual({ prompt: 'p', width: 1024, height: 576 })
    expect(withSizeFields({ prompt: 'p', size: '1024x576', width: 512, height: 288 }))
      .toEqual({ prompt: 'p', width: 512, height: 288 })
    expect(withSizeFields({ prompt: 'p' })).toEqual({ prompt: 'p' })
    let code = ''
    try {
      withSizeFields({ prompt: 'p', size: '1024*576' })
    } catch (exc) {
      code = String((exc as { code?: string }).code ?? '')
    }
    expect(code).toBe('size_invalid')
  })
})
describe('model 便利位（点名衍生模型 → models.dit，引擎契约只认 models dict）', () => {
  it('model 换算 models.dit；已给 models.dit 不覆盖；model 位摘除；与既有角色合并', () => {
    expect(withModelField({ prompt: 'p', model: 'krea2_fp8.safetensors' }))
      .toEqual({ prompt: 'p', models: { dit: 'krea2_fp8.safetensors' } })
    // 已给 models.dit 优先，model 不覆盖。
    expect(withModelField({ prompt: 'p', model: 'a.safetensors', models: { dit: 'b.safetensors' } }))
      .toEqual({ prompt: 'p', models: { dit: 'b.safetensors' } })
    // 无 model / models → 不增不改。
    expect(withModelField({ prompt: 'p' })).toEqual({ prompt: 'p' })
    // 既有 models 带其他角色 → model 并进 dit。
    expect(withModelField({ prompt: 'p', model: 'a.safetensors', models: { te: 'te.safetensors' } }))
      .toEqual({ prompt: 'p', models: { te: 'te.safetensors', dit: 'a.safetensors' } })
  })
})
describe('锚点 / 参考素材面 VAE 件自动补（video_vae / audio_vae）', () => {
  it('materialVaeRoles：首尾帧锚点与图 / 视频参考 → video_vae；音轨参考 → audio_vae；无素材 = 空表', () => {
    expect(materialVaeRoles({ prompt: 'p' })).toEqual([])
    expect(materialVaeRoles({ prompt: 'p', first_frame: 'a.png' })).toEqual(['video_vae'])
    expect(materialVaeRoles({ prompt: 'p', last_frame: 'b.png' })).toEqual(['video_vae'])
    expect(materialVaeRoles({ prompt: 'p', ref_images: ['a.png'] })).toEqual(['video_vae'])
    expect(materialVaeRoles({ prompt: 'p', ref_videos: ['b.mp4'] })).toEqual(['video_vae'])
    expect(materialVaeRoles({ prompt: 'p', ref_audios: ['c.wav'] })).toEqual(['audio_vae'])
    expect(materialVaeRoles({ prompt: 'p', first_frame: 'a.png', ref_audios: ['c.wav'] }))
      .toEqual(['video_vae', 'audio_vae'])
    // 逐段首尾帧锚点数组（批量）也算素材面 → video_vae
    expect(materialVaeRoles({ prompt: 'p', first_frames: ['a.png', ''] })).toEqual(['video_vae'])
    expect(materialVaeRoles({ prompt: 'p', last_frames: ['', 'b.png'] })).toEqual(['video_vae'])
    // 空串 / 空数组不算有素材
    expect(materialVaeRoles({ prompt: 'p', first_frame: '', ref_images: [] })).toEqual([])
  })
  it('fillMaterialVae：缺件按家族默认补；显式件优先不覆盖；无素材面原样；家族无默认不补', () => {
    const defaults = { video_vae: 'h3_vae.safetensors', audio_vae: 'h3_audio_vae.safetensors' }
    // 锚点作业缺 video_vae → 按默认补
    const r1 = fillMaterialVae({ prompt: 'p', first_frame: 'a.png' }, defaults)
    expect(r1.payload.models).toEqual({ video_vae: 'h3_vae.safetensors' })
    expect(r1.filled).toEqual({ video_vae: 'h3_vae.safetensors' })
    // 显式 video_vae 优先，不覆盖
    const r2 = fillMaterialVae(
      { prompt: 'p', first_frame: 'a.png', models: { video_vae: 'mine.safetensors' } }, defaults)
    expect(r2.payload.models).toEqual({ video_vae: 'mine.safetensors' })
    expect(r2.filled).toEqual({})
    // 音轨参考补 audio_vae
    const r3 = fillMaterialVae({ prompt: 'p', ref_audios: ['c.wav'] }, defaults)
    expect(r3.payload.models).toEqual({ audio_vae: 'h3_audio_vae.safetensors' })
    // 无素材面 → 原样、空账
    const r4 = fillMaterialVae({ prompt: 'p' }, defaults)
    expect(r4.payload).toEqual({ prompt: 'p' })
    expect(r4.filled).toEqual({})
    // 家族对该件无默认 → 不补（引擎 resolve 显式拒）
    const r5 = fillMaterialVae({ prompt: 'p', first_frame: 'a.png' }, {})
    expect(r5.payload.models).toBeUndefined()
    expect(r5.filled).toEqual({})
  })
})

describe('素材面坐标换磁盘路径（withMaterialPaths）', () => {
  it('坐标 / 裸名换回磁盘路径；绝对路径透传；空位透传；认不出显式拒', () => {
    const saved = process.env.NEO_STUDIO_DATA
    const tmp = makeTmpDir('mat-')
    process.env.NEO_STUDIO_DATA = tmp
    paths.resetPathCache()
    try {
      const probe = path.join(paths.inputRoot(), 'probe.png')
      fs.mkdirSync(path.dirname(probe), { recursive: true })
      fs.writeFileSync(probe, 'x')
      // 坐标（画布节点 / 行契约口径）换回磁盘路径
      expect(withMaterialPaths({ refs: ['input/probe.png'] }).refs).toEqual([probe])
      // 裸名按画布约定落输入根
      expect(withMaterialPaths({ ref_images: ['probe.png'] }).ref_images).toEqual([probe])
      // 绝对路径（磁盘口径）原样透传
      expect(withMaterialPaths({ first_frame: probe }).first_frame).toBe(probe)
      // 逐段首尾帧数组：逐条解析（空串透传）
      expect(withMaterialPaths({ first_frames: ['probe.png', ''] }).first_frames).toEqual([probe, ''])
      expect(withMaterialPaths({ last_frames: [probe] }).last_frames).toEqual([probe])
      // 逐段嵌套参考面（数组的数组）：逐组各自解析
      expect(withMaterialPaths({ ref_images: [['probe.png'], ['probe.png']] }).ref_images)
        .toEqual([[probe], [probe]])
      // 空串 / 空数组不算素材面，透传
      expect(withMaterialPaths({ prompt: 'p', refs: [], first_frame: '' }))
        .toEqual({ prompt: 'p', refs: [], first_frame: '' })
      // 非素材位不动
      expect(withMaterialPaths({ prompt: 'input/looks-like-coord.png' }).prompt)
        .toBe('input/looks-like-coord.png')
      // 认不出的根 = 显式拒，不把半截坐标扔进引擎
      expect(() => withMaterialPaths({ refs: ['zzz/none.png'] })).toThrow(/素材面只吃磁盘路径/)
      // 坐标在盘上不存在同样显式拒
      expect(() => withMaterialPaths({ refs: ['input/ghost.png'] })).toThrow(/素材面只吃磁盘路径/)
    } finally {
      if (saved === undefined) delete process.env.NEO_STUDIO_DATA
      else process.env.NEO_STUDIO_DATA = saved
      paths.resetPathCache()
      rmTmp(tmp)
    }
  })
})

describe('H3 出厂配对默认（withFactoryVideoLora）', () => {
  const loraPath = 'F:/models/loras/MMH3/pika_h3_flex_fl2va_v1_bf16.safetensors'
  const engineStub = {
    manifest: async () => ({
      families: {
        minimax_h3: {
          sampling: {
            default_lora: 'loras/MMH3/pika_h3_flex_fl2va_v1_bf16.safetensors',
            default_steps: 8, shift: 12,
            kernels: ['euler', 'er_sde'], schedulers: ['simple', 'beta'],
          },
        },
        krea2: { sampling: { default_lora: '', default_steps: 8, kernels: ['euler'] } },
      },
    }),
    models: async () => [{
      name: 'pika_h3_flex_fl2va_v1_bf16.safetensors', path: loraPath,
      dir: 'loras/MMH3', role: 'lora', engine_family: 'minimax_h3', family: 'minimax_h3',
    }],
  }
  const svc = { engine: engineStub } as unknown as StudioService

  it('家族有出厂 LoRA 且调用方没显式给位：补配对（lora + 出厂步数 + euler）', async () => {
    const out = await withFactoryVideoLora(svc, { prompt: 'p', family: 'minimax_h3' }, 'video')
    expect(out.lora).toEqual([{ path: loraPath, strength: 1.0 }])
    expect(out.steps).toBe(8)
    expect(out.sampler).toBe('euler')
    expect(out.shift).toBe(12)
  })

  it('显式步数优先于出厂步数；配对照补', async () => {
    const out = await withFactoryVideoLora(svc, { prompt: 'p', family: 'minimax_h3', steps: 20 }, 'video')
    expect(out.steps).toBe(20)
    expect(Array.isArray(out.lora)).toBe(true)
  })

  it('显式加速档 / 显式 LoRA / 无出厂配对家族 / 图像位：都不补', async () => {
    const turbo = await withFactoryVideoLora(svc, { prompt: 'p', family: 'minimax_h3', turbo: 'pika' }, 'video')
    expect(turbo.lora).toBeUndefined()
    const lora = await withFactoryVideoLora(svc, { prompt: 'p', family: 'minimax_h3', lora: [{ path: 'x', strength: 1 }] }, 'video')
    expect(lora.lora).toEqual([{ path: 'x', strength: 1 }])
    const krea2 = await withFactoryVideoLora(svc, { prompt: 'p', family: 'krea2' }, 'video')
    expect(krea2.lora).toBeUndefined()
    const img = await withFactoryVideoLora(svc, { prompt: 'p', family: 'minimax_h3' }, 'image')
    expect(img.lora).toBeUndefined()
  })
})
describe('lora 表归一（引擎契约 [{path, strength}]；也收 ["path"]）', () => {
  it('字符串条目补 strength 1.0；对象条目照原形归一；无 lora 不动；坏形状显式拒', () => {
    expect(withLoraField({ prompt: 'p', lora: ['F:/models/loras/a.safetensors'] }))
      .toEqual({ prompt: 'p', lora: [{ path: 'F:/models/loras/a.safetensors', strength: 1.0 }] })
    expect(withLoraField({ prompt: 'p', lora: [{ path: 'a.safetensors', strength: 0.8 }] }))
      .toEqual({ prompt: 'p', lora: [{ path: 'a.safetensors', strength: 0.8 }] })
    // 对象条目缺 strength → 缺省 1.0。
    expect(withLoraField({ prompt: 'p', lora: [{ path: 'a.safetensors' }] }))
      .toEqual({ prompt: 'p', lora: [{ path: 'a.safetensors', strength: 1.0 }] })
    // 无 lora / lora 缺省 → 不增不改。
    expect(withLoraField({ prompt: 'p' })).toEqual({ prompt: 'p' })
    let code = ''
    try {
      withLoraField({ prompt: 'p', lora: 'a.safetensors' })
    } catch (exc) {
      code = String((exc as { code?: string }).code ?? '')
    }
    expect(code).toBe('lora_invalid')
    code = ''
    try {
      withLoraField({ prompt: 'p', lora: [42] })
    } catch (exc) {
      code = String((exc as { code?: string }).code ?? '')
    }
    expect(code).toBe('lora_entry_invalid')
  })
})
describe('视频模式位（引擎契约无 mode 字段：校验与意图声明，发出前摘除）', () => {
  it('mode 摘除；fl2va / ref2va 缺素材显式拒；纯音频参考显式拒；t2va 带素材显式拒', () => {
    // 无 mode → 不动。
    expect(withVideoModeFields({ prompt: 'p' })).toEqual({ prompt: 'p' })
    // 合法组合：mode 摘除、素材照留。
    expect(withVideoModeFields({ prompt: 'p', mode: 'fl2va', first_frame: 'a.png' }))
      .toEqual({ prompt: 'p', first_frame: 'a.png' })
    expect(withVideoModeFields({ prompt: 'p', mode: 'ref2va', ref_images: ['a.png'] }))
      .toEqual({ prompt: 'p', ref_images: ['a.png'] })
    expect(withVideoModeFields({ prompt: 'p', mode: 't2va' }))
      .toEqual({ prompt: 'p' })
    // 坏 mode 值显式拒。
    let code = ''
    try {
      withVideoModeFields({ prompt: 'p', mode: 'i2v' })
    } catch (exc) {
      code = String((exc as { code?: string }).code ?? '')
    }
    expect(code).toBe('mode_invalid')
    // fl2va 缺首尾帧显式拒。
    code = ''
    try {
      withVideoModeFields({ prompt: 'p', mode: 'fl2va' })
    } catch (exc) {
      code = String((exc as { code?: string }).code ?? '')
    }
    expect(code).toBe('mode_material_missing')
    // ref2va 无参考显式拒。
    code = ''
    try {
      withVideoModeFields({ prompt: 'p', mode: 'ref2va' })
    } catch (exc) {
      code = String((exc as { code?: string }).code ?? '')
    }
    expect(code).toBe('mode_material_missing')
    // 纯音频参考显式拒（必须伴随图 / 视频）。
    code = ''
    try {
      withVideoModeFields({ prompt: 'p', mode: 'ref2va', ref_audios: ['a.wav'] })
    } catch (exc) {
      code = String((exc as { code?: string }).code ?? '')
    }
    expect(code).toBe('ref_audio_lone')
    // t2va 带素材显式拒（不静默让引擎按素材推成别的模式）。
    code = ''
    try {
      withVideoModeFields({ prompt: 'p', mode: 't2va', first_frame: 'a.png' })
    } catch (exc) {
      code = String((exc as { code?: string }).code ?? '')
    }
    expect(code).toBe('mode_material_conflict')
    // 逐段首尾帧（批量）：fl2va 认逐段锚点（任一非空即可）；t2va 带逐段锚点显式拒。
    expect(withVideoModeFields({ prompts: ['a', 'b'], mode: 'fl2va', first_frames: ['x.png', ''] }))
      .toEqual({ prompts: ['a', 'b'], first_frames: ['x.png', ''] })
    expect(withVideoModeFields({ prompts: ['a', 'b'], mode: 'fl2va', last_frames: ['', 'y.png'] }))
      .toEqual({ prompts: ['a', 'b'], last_frames: ['', 'y.png'] })
    code = ''
    try {
      withVideoModeFields({ prompts: ['a', 'b'], mode: 't2va', first_frames: ['x.png', ''] })
    } catch (exc) {
      code = String((exc as { code?: string }).code ?? '')
    }
    expect(code).toBe('mode_material_conflict')
  })
})
describe('preset 便利位（生成预设库条目 → seed 展开；纯缝直打，显式入参一律优先）', () => {
  const rowOf = (over: Partial<GenPresetRow> = {}): GenPresetRow => ({
    id: 'preset_abc', name: 'probe', page: 'image',
    seed: { family: 'qwen21', steps: 30, width: 1024, height: 576 },
    prompt: '', created_ms: 1, ...over,
  })
  const failureCode = (fn: () => unknown): string => {
    try {
      fn()
    } catch (exc) {
      return String((exc as { code?: string }).code ?? '')
    }
    return ''
  }

  it('无 preset / 空串：不动只摘键；id 命中与精确名字兜底同展开', () => {
    const rows = [rowOf()]
    expect(withGenPreset({ prompt: 'p' }, 'image', rows)).toEqual({ prompt: 'p' })
    expect(withGenPreset({ prompt: 'p', preset: '  ' }, 'image', rows)).toEqual({ prompt: 'p' })
    const expanded = withGenPreset({ prompt: 'p', preset: 'preset_abc' }, 'image', rows)
    expect(expanded).toEqual({ prompt: 'p', family: 'qwen21', steps: 30, width: 1024, height: 576 })
    expect('preset' in expanded).toBe(false)
    expect(withGenPreset({ prompt: 'p', preset: 'probe' }, 'image', rows)).toEqual(expanded)
  })

  it('显式入参优先：width 保住、缺的键才落；models 逐格合并、显式 dit 不覆盖', () => {
    const rows = [rowOf()]
    const out = withGenPreset({ prompt: 'p', preset: 'preset_abc', width: 512 }, 'image', rows)
    expect(out.width).toBe(512)
    expect(out.steps).toBe(30)
    // 显式 models.dit 优先于 seed 的 dit。
    const withModels = withGenPreset(
      { prompt: 'p', preset: 'preset_abc', models: { dit: 'mine.safetensors' } }, 'image',
      [rowOf({ seed: { family: 'qwen21', models: { dit: 'seed.safetensors', te: 'te.safetensors' } } })],
    )
    expect(withModels.models).toEqual({ dit: 'mine.safetensors', te: 'te.safetensors' })
    // 调用方显式 `model` 串优先于 seed 的 models.dit（dit 格不落，withModelField 后手换算）。
    const withModel = withGenPreset(
      { prompt: 'p', preset: 'preset_abc', model: 'explicit.safetensors' }, 'image',
      [rowOf({ seed: { family: 'qwen21', models: { dit: 'seed.safetensors', te: 'te.safetensors' } } })],
    )
    expect(withModel.models).toEqual({ te: 'te.safetensors' })
    expect(withModel.model).toBe('explicit.safetensors')
  })

  it('显式 lora 整表替换（不与 seed 合）；没给则 seed loras 整表进', () => {
    const rows = [rowOf({ seed: { family: 'qwen21', loras: [{ path: 'seed.safetensors', strength: 0.8 }] } })]
    expect(withGenPreset({ prompt: 'p', preset: 'preset_abc', lora: ['mine.safetensors'] }, 'image', rows).lora)
      .toEqual(['mine.safetensors'])
    expect(withGenPreset({ prompt: 'p', preset: 'preset_abc' }, 'image', rows).lora)
      .toEqual([{ path: 'seed.safetensors', strength: 0.8 }])
  })

  it('seed.preset（turbo id）→ turbo 位；调用方显式 turbo 不被顶', () => {
    const rows = [rowOf({ seed: { family: 'qwen21', preset: 'vdn' } })]
    expect(withGenPreset({ prompt: 'p', preset: 'preset_abc' }, 'image', rows).turbo).toBe('vdn')
    expect(withGenPreset({ prompt: 'p', preset: 'preset_abc', turbo: 'pi' }, 'image', rows).turbo).toBe('pi')
  })

  it('种子 > 0 才落：≤0 = 不固定（不发键）；显式 seed 优先', () => {
    expect(withGenPreset({ prompt: 'p', preset: 'preset_abc' }, 'image', [rowOf({ seed: { family: 'q', seed: 0 } })]).seed).toBeUndefined()
    expect(withGenPreset({ prompt: 'p', preset: 'preset_abc' }, 'image', [rowOf({ seed: { family: 'q', seed: -1 } })]).seed).toBeUndefined()
    expect(withGenPreset({ prompt: 'p', preset: 'preset_abc' }, 'image', [rowOf({ seed: { family: 'q', seed: 42 } })]).seed).toBe(42)
    expect(withGenPreset({ prompt: 'p', preset: 'preset_abc', seed: 7 }, 'image', [rowOf({ seed: { family: 'q', seed: 42 } })]).seed).toBe(7)
  })

  it('prompt 回落：入参空/缺用预设的；两处都空照发（引擎显式拒，不另造码）', () => {
    const rows = [rowOf({ prompt: '预设提示词' })]
    expect(withGenPreset({ prompt: '', preset: 'preset_abc' }, 'image', rows).prompt).toBe('预设提示词')
    expect(withGenPreset({ preset: 'preset_abc' }, 'image', rows).prompt).toBe('预设提示词')
    expect(withGenPreset({ prompt: '自己的', preset: 'preset_abc' }, 'image', rows).prompt).toBe('自己的')
    expect(withGenPreset({ prompt: '', preset: 'preset_abc' }, 'image', [rowOf({ prompt: '' })]).prompt).toBe('')
  })

  it('resolveBatchPrompts：显式 prompts[] 优先；缺省/全空回落 显式 prompt → 预设 prompt 成唯一一发；全空同码拒', () => {
    expect(resolveBatchPrompts({ prompts: ['a', ' b ', ''] }, '', '')).toEqual(['a', 'b'])
    expect(resolveBatchPrompts({ prompts: ['a'] }, 'explicit', 'preset')).toEqual(['a'])
    expect(resolveBatchPrompts({ prompts: ['  '] }, 'explicit', 'preset')).toEqual(['explicit'])
    expect(resolveBatchPrompts({}, '', 'preset')).toEqual(['preset'])
    expect(failureCode(() => resolveBatchPrompts({}, '', ''))).toBe('batch_prompts_missing')
    expect(failureCode(() => resolveBatchPrompts({ prompts: ['  '] }, '', ''))).toBe('batch_prompts_missing')
    const many = Array.from({ length: 9 }, (_, i) => `p${i}`)
    expect(failureCode(() => resolveBatchPrompts({ prompts: many }, '', ''))).toBe('batch_prompts_overflow')
  })

  it('页不符 / 零命中 / 重名：显式拒（preset_page_mismatch / preset_not_found / preset_name_ambiguous）', () => {
    expect(failureCode(() => withGenPreset({ prompt: 'p', preset: 'preset_abc' }, 'video', [rowOf()])))
      .toBe('preset_page_mismatch')
    expect(failureCode(() => withGenPreset({ prompt: 'p', preset: 'preset_abc' }, 'image', [rowOf({ page: 'video' })])))
      .toBe('preset_page_mismatch')
    expect(failureCode(() => withGenPreset({ prompt: 'p', preset: 'nope' }, 'image', [rowOf()])))
      .toBe('preset_not_found')
    const dup = [rowOf({ id: 'preset_x1', name: '同名' }), rowOf({ id: 'preset_x2', name: '同名' })]
    let dupCode = ''
    let dupMessage = ''
    try {
      withGenPreset({ prompt: 'p', preset: '同名' }, 'image', dup)
    } catch (exc) {
      dupCode = String((exc as { code?: string }).code ?? '')
      dupMessage = String((exc as Error).message)
    }
    expect(dupCode).toBe('preset_name_ambiguous')
    expect(dupMessage).toContain('preset_x1')
    expect(dupMessage).toContain('preset_x2')
  })

  it('出片 duration-only 显式拒 preset_frames_missing；钉了 frames 或调用方给了则放行', () => {
    const durationOnly = [rowOf({ page: 'video', seed: { family: 'q', duration: 5 } })]
    expect(failureCode(() => withGenPreset({ prompt: 'p', preset: 'preset_abc' }, 'video', durationOnly)))
      .toBe('preset_frames_missing')
    // 调用方显式 frames：放行（duration 只是展示键，不进请求）。
    const passed = withGenPreset({ prompt: 'p', preset: 'preset_abc', frames: 90 }, 'video', durationOnly)
    expect(passed.frames).toBe(90)
    expect('duration' in passed).toBe(false)
    // seed 自带 frames + duration：frames 进、duration 不进。
    const both = withGenPreset({ prompt: 'p', preset: 'preset_abc' }, 'video',
      [rowOf({ page: 'video', seed: { family: 'q', frames: 90, duration: 5 } })])
    expect(both.frames).toBe(90)
    expect('duration' in both).toBe(false)
  })

  it('页外键不进请求：出图 seed 带出片键只不收；出片追加键照落', () => {
    const imageRows = [rowOf({ seed: { family: 'q', frames: 90, fps: 24, two_pass: true, audio: false } })]
    const imageOut = withGenPreset({ prompt: 'p', preset: 'preset_abc' }, 'image', imageRows)
    expect(imageOut.frames).toBeUndefined()
    expect(imageOut.fps).toBeUndefined()
    expect(imageOut.two_pass).toBeUndefined()
    expect(imageOut.audio).toBeUndefined()
    expect(imageOut.family).toBe('q')
    const videoOut = withGenPreset({ prompt: 'p', preset: 'preset_abc' }, 'video',
      [rowOf({ page: 'video', seed: { family: 'q', frames: 90, fps: 24, two_pass: true, audio: false, tae: true } })])
    expect(videoOut.frames).toBe(90)
    expect(videoOut.fps).toBe(24)
    expect(videoOut.two_pass).toBe(true)
    expect(videoOut.audio).toBe(false)
    expect(videoOut.tae).toBe(true)
  })
})
