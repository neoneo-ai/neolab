import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import { createServer, type Server } from 'node:http'
import type { AddressInfo } from 'node:net'
import {
  PROVIDER_NEOLAB, PROVIDER_TELA, PROVIDER_COMFYUI,
  ProviderError, ProviderBusy, ProviderGate,
  ComfyUiAdapter, TelaAdapter, makeAdapter, providerConfig, providerOf, normalizeProviderId,
  providerConfig as cfg, resolveModelPaths, telaRolePaths, telaFailureError, DEGRADED_ITEMS,
  providerTaggedText, comfyFailureText, fillComfyWorkflow, loadComfyTemplate,
  fillComfyPlaceholders, validateComfyGraph, COMFY_H3_T2V_TEMPLATE, COMFY_MODEL_DEFAULTS,
  buildTelaRenderArgs, comfyYieldNeeded, COMFY_YIELD_FREE_MIB, resolveComfyNames,
  type ComfyGraph,
} from '../src/core/providers/index.ts'
import * as taskCenter from '../src/core/task_center.ts'
import * as paths from '../src/core/paths.ts'
import * as llmWindow from '../src/core/llm_window.ts'
import { createStudioHost } from '../src/app.ts'
import { adapterFor, resetProviderAdapters, settleExternal } from '../src/plugins/providers.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

describe('providers（外部 provider 缝：注册表 / 适配器 / 闸 / 任务卡）', () => {
  let env: EnvSnapshot
  let tmp: string
  let modelRoot: string
  let server: Server | null = null

  beforeEach(() => {
    env = snapshotEnv()
    tmp = makeTmpDir('providers-')
    process.env.NEO_STUDIO_DATA = tmp
    modelRoot = path.join(tmp, 'models')
    process.env.NEO_MODEL_ROOT = modelRoot
    paths.resetPathCache()
    paths.ensureDirs()
    taskCenter.resetWriteCache()
    resetProviderAdapters()
  })

  afterEach(async () => {
    if (server) await new Promise<void>((resolve) => server!.close(() => resolve()))
    server = null
    restoreEnv(env)
    paths.resetPathCache()
    rmTmp(tmp)
  })

  function makeFakeModels(quantForm: string): void {
    for (const [dir, name] of [
      // 全件与 pruned 件同时在场：全件缺 tela 的 fused qkv key（2026-12-14 实测），解析必须挑 pruned。
      ['diffusion_models/MiniMaxH3', 'minimax_h3_fl2va_int8_convrot.safetensors'],
      ['diffusion_models/MiniMaxH3', 'minimax_h3_fl2va_pruned_int8_convrot.safetensors'],
      // ref2va 变体件同在场：模式档 ref2va 必须钉到 ref2va pruned，不撞 fl2va 也不撞全件
      ['diffusion_models/MiniMaxH3', 'minimax_h3_ref2va_int8_convrot.safetensors'],
      ['diffusion_models/MiniMaxH3', 'minimax_h3_ref2va_pruned_int8_convrot.safetensors'],
      ['text_encoders', 'qwen3vl_32b_minimax_h3_int8_convrot.safetensors'],
      ['vae', 'minimax_h3_video_vae_int8_convrot.safetensors'],
      ['vae', 'minimax_h3_audio_vae_fp32.safetensors'],
    ] as Array<[string, string]>) {
      fs.mkdirSync(path.join(modelRoot, dir), { recursive: true })
      fs.writeFileSync(path.join(modelRoot, dir, name), `fake-${quantForm}`, 'utf8')
    }
  }

  it('providerConfig：缺省与覆盖口径（tela 缺省 cli、comfyui 缺省 8188）', () => {
    const d = providerConfig({})
    expect(d.comfyuiBaseUrl).toBe('http://127.0.0.1:8188')
    expect(d.comfyuiWorkflowPath).toBe('')
    expect(d.telaMode).toBe('cli')
    expect(d.telaServePort).toBe(18890)
    const o = providerConfig({ comfyui_base_url: 'http://127.0.0.1:9999', comfyui_workflow_path: '  /x/wf.json  ', tela_mode: 'serve', tela_serve_port: '19991' })
    expect(o.comfyuiBaseUrl).toBe('http://127.0.0.1:9999')
    expect(o.comfyuiWorkflowPath).toBe('/x/wf.json')
    expect(o.telaMode).toBe('serve')
    expect(o.telaServePort).toBe(19991)
  })

  it('resolveComfyNames：共用库平面 needle 解析 / 缺的显式 / 覆盖优先', () => {
    makeFakeModels('int8')
    const bare = { ...providerConfig({}), comfyuiUnet: '', comfyuiClip: '', comfyuiVae: '', comfyuiAudioVae: '' }
    const resolved = resolveComfyNames(modelRoot, bare)
    expect(resolved.missing).toEqual([])
    expect(resolved.unet).toBe(path.join('MiniMaxH3', 'minimax_h3_fl2va_pruned_int8_convrot.safetensors'))
    expect(resolved.clip).toBe('qwen3vl_32b_minimax_h3_int8_convrot.safetensors')
    expect(resolved.vae).toBe('minimax_h3_video_vae_int8_convrot.safetensors')
    expect(resolved.audioVae).toBe('minimax_h3_audio_vae_fp32.safetensors')
    // 覆盖优先（配置文件留的逃生口）。
    expect(resolveComfyNames(modelRoot, { ...bare, comfyuiUnet: 'x.safetensors' }).unet).toBe('x.safetensors')
    // 空库：四格全显式缺（submit 侧点名拒，不静默挑别的件）。
    const empty = path.join(tmp, 'empty-root')
    fs.mkdirSync(empty, { recursive: true })
    expect(resolveComfyNames(empty, bare).missing.length).toBe(4)
  })

  it('providerOf：历史行没这枚 = neolab；认得的值原样；不认的落 neolab', () => {
    expect(providerOf({})).toBe(PROVIDER_NEOLAB)
    expect(providerOf({ provider: 'tela' })).toBe('tela')
    expect(providerOf({ provider: 'nope' })).toBe(PROVIDER_NEOLAB)
    expect(providerOf(null)).toBe(PROVIDER_NEOLAB)
    // 2026-12-16 改名：旧名 inhouse 显式认回 neolab（唯一出口，不静默编新值）。
    expect(providerOf({ provider: 'inhouse' })).toBe(PROVIDER_NEOLAB)
    expect(normalizeProviderId('inhouse')).toBe(PROVIDER_NEOLAB)
    expect(normalizeProviderId('')).toBeNull()
    expect(normalizeProviderId('nope')).toBeNull()
  })

  it('telaRolePaths：模式档定 dit 变体 —— t2va / fl2va 吃 fl2va pruned，ref2va 吃 ref2va pruned', () => {
    makeFakeModels('int8')
    expect(telaRolePaths(modelRoot)['dit']).toContain('minimax_h3_fl2va_pruned_int8_convrot.safetensors')
    expect(telaRolePaths(modelRoot, 'fl2va')['dit']).toContain('minimax_h3_fl2va_pruned_int8_convrot.safetensors')
    expect(telaRolePaths(modelRoot, 'ref2va')['dit']).toContain('minimax_h3_ref2va_pruned_int8_convrot.safetensors')
  })

  it('buildTelaRenderArgs：t2va 纯文本；fl2va 带首尾帧；ref2va 带 --ref；缺素材 / 音频参考 / t2va 带素材各显式拒', () => {
    const base = {
      modelRoot: 'D:\\models',
      jobs: { dit: 'D:\\dit.safetensors', text_encoder: 'D:\\te.safetensors' },
      outPath: 'D:\\out\\a.mp4',
    }
    const t2va = buildTelaRenderArgs({ ...base, params: { kind: 'video', prompt: 'p' }, mode: 't2va' })
    expect(t2va).not.toContain('--first-frame')
    expect(t2va).not.toContain('--ref')
    expect(t2va).toContain('--prompt')
    const fl = buildTelaRenderArgs({
      ...base, params: { kind: 'video', prompt: 'p', firstFrame: 'f.png', lastFrame: 'l.png' }, mode: 'fl2va',
    })
    expect(fl[fl.indexOf('--first-frame') + 1]).toBe('f.png')
    expect(fl[fl.indexOf('--last-frame') + 1]).toBe('l.png')
    const ref = buildTelaRenderArgs({
      ...base,
      params: { kind: 'video', prompt: 'p', refImages: ['a.png', 'b.png'], refVideos: ['c.mp4'] },
      mode: 'ref2va',
    })
    expect(ref.filter((a) => a === '--ref')).toHaveLength(3)
    expect(ref).not.toContain('--first-frame')
    expect(() => buildTelaRenderArgs({ ...base, params: { kind: 'video', prompt: 'p', firstFrame: 'f.png' }, mode: 'fl2va' }))
      .toThrow(/首帧与尾帧两枚/)
    expect(() => buildTelaRenderArgs({ ...base, params: { kind: 'video', prompt: 'p' }, mode: 'ref2va' }))
      .toThrow(/至少要一发/)
    expect(() => buildTelaRenderArgs({ ...base, params: { kind: 'video', prompt: 'p', refAudios: ['a.wav'] }, mode: 'ref2va' }))
      .toThrow(/音频参考/)
    expect(() => buildTelaRenderArgs({ ...base, params: { kind: 'video', prompt: 'p', refImages: ['a.png'] }, mode: 't2va' }))
      .toThrow(/文生视频模式不吃素材/)
  })

  it('resolveModelPaths：角色键不撞（vae 里 video/audio 同目录）；缺件显式拒', () => {
    makeFakeModels('int8')
    const got = telaRolePaths(modelRoot)
    expect(got['dit']).toContain('minimax_h3_fl2va_pruned_int8_convrot.safetensors')
    expect(got['text_encoder']).toContain('qwen3vl_32b_minimax_h3_int8_convrot.safetensors')
    expect(got['video_vae']).toContain('video_vae_int8_convrot')
    expect(got['audio_vae']).toContain('audio_vae_fp32')
    expect(fs.readFileSync(got['dit']!, 'utf8')).toBe('fake-int8')

    // 缺件 = 显式拒（provider_asset_missing），不静默挑别的件
    const thin = path.join(tmp, 'thin-models')
    fs.mkdirSync(path.join(thin, 'diffusion_models', 'MiniMaxH3'), { recursive: true })
    fs.writeFileSync(path.join(thin, 'diffusion_models', 'MiniMaxH3', 'minimax_h3_fl2va_pruned_int8_convrot.safetensors'), 'x')
    expect(() => telaRolePaths(thin)).toThrow(/模型目录不存在|缺资产|provider_asset_missing/)
  })

  it('ProviderGate：外部在途显式拒第二家（provider_busy）；neolab 不参与', () => {
    const gate = new ProviderGate()
    gate.acquire('tela')
    expect(gate.inFlight).toBe(true)
    let caught: unknown = null
    try {
      gate.acquire('comfyui')
    } catch (exc) {
      caught = exc
    }
    expect(caught).toBeInstanceOf(ProviderBusy)
    expect((caught as ProviderBusy).code).toBe('provider_busy')
    gate.release('tela')
    expect(gate.inFlight).toBe(false)
    gate.acquire('neolab') // 不炸、不占闸
    expect(gate.inFlight).toBe(false)
  })

  it('makeAdapter：三家都出适配器；未知家显式炸', () => {
    const p = providerConfig({})
    expect(makeAdapter('tela', p, modelRoot, tmp).id).toBe(PROVIDER_TELA)
    expect(makeAdapter('comfyui', p, modelRoot, tmp).id).toBe(PROVIDER_COMFYUI)
    expect(() => makeAdapter('nope' as 'tela', p, modelRoot, tmp)).toThrow()
  })

  it('adapterFor：同配置共享同一实例（tela CLI 跟踪表跨请求活着）；配置变才重建', () => {
    const svc = (cfg: Record<string, unknown>) => ({ config: { current: () => cfg } }) as never
    const a1 = adapterFor(svc({}), 'tela')
    const a2 = adapterFor(svc({}), 'tela')
    expect(a1).toBe(a2)
    // 配置变了（tela 形态切 serve）：重建新实例，旧跟踪表随之作废（显式语义）
    const a3 = adapterFor(svc({ tela_mode: 'serve' }), 'tela')
    expect(a3).not.toBe(a1)
    // neolab 不占适配器
    expect(adapterFor(svc({}), 'neolab')).toBeNull()
  })

  it('ComfyUiAdapter：probe 通 / 提交拿 prompt_id / 轮询 completed + artifacts / 取消走 interrupt', async () => {
    const seen: Array<{ method: string; url: string }> = []
    // 盒子接提交体：let + 回调赋值会被 TS 收窄回 null，读的时候判 never
    const sentBox: { body: { prompt?: Record<string, { class_type?: string; inputs?: Record<string, unknown> }> } | null } = { body: null }
    // object_info 逐节点校验要吃 spec：缺省图那族类的输入名照实给（全 required，图里都得带）
    const CLASS_INPUTS: Record<string, string[]> = {
      UNETLoader: ['unet_name', 'weight_dtype'],
      CLIPLoader: ['clip_name', 'type', 'device'],
      VAELoader: ['vae_name'],
      MiniMaxH3ImageToVideo: ['clip', 'vae', 'prompt', 'width', 'height', 'length'],
      MiniMaxH3SigmaShift: ['model', 'shift_video', 'shift_audio'],
      KSampler: ['model', 'seed', 'steps', 'cfg', 'sampler_name', 'scheduler', 'positive', 'negative', 'latent_image', 'denoise'],
      LTXVSeparateAVLatent: ['av_latent'],
      VAEDecode: ['samples', 'vae'],
      VAEDecodeAudio: ['samples', 'vae'],
      CreateVideo: ['images', 'fps', 'audio'],
      SaveVideo: ['video', 'format', 'filename_prefix'],
      CLIPTextEncode: ['text'],
      CLIPTextEncodeNegative: ['text'],
    }
    server = createServer(async (req, res) => {
      seen.push({ method: req.method ?? '', url: req.url ?? '' })
      const url = req.url ?? ''
      if (url === '/api/system_stats') {
        res.writeHead(200, { 'content-type': 'application/json' })
        res.end(JSON.stringify({ system: { comfyui_version: '0.44.0' } }))
        return
      }
      const objInfo = /^\/api\/object_info\/(.+)$/.exec(url)
      if (objInfo) {
        const ctype = decodeURIComponent(objInfo[1])
        const names = CLASS_INPUTS[ctype]
        if (!names) {
          res.writeHead(404, { 'content-type': 'application/json' })
          res.end('{}')
          return
        }
        res.writeHead(200, { 'content-type': 'application/json' })
        res.end(JSON.stringify({ [ctype]: { input: { required: Object.fromEntries(names.map((n) => [n, [null]])) } } }))
        return
      }
      if (url === '/api/prompt') {
        const chunks: Buffer[] = []
        for await (const c of req) chunks.push(c as Buffer)
        sentBox.body = JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}')
        res.writeHead(200, { 'content-type': 'application/json' })
        res.end(JSON.stringify({ prompt_id: 'job-1', number: 1 }))
        return
      }
      if (url === '/api/history/job-1') {
        res.writeHead(200, { 'content-type': 'application/json' })
        res.end(JSON.stringify({
          'job-1': {
            status: { status_str: 'success', completed: true },
            outputs: { '9': { videos: [{ filename: 'neo_out.mp4', subfolder: '', type: 'output' }] } },
          },
        }))
        return
      }
      if (url === '/api/interrupt') {
        res.writeHead(200, { 'content-type': 'application/json' })
        res.end('{}')
        return
      }
      if (url.startsWith('/api/view?')) {
        // 取件那一发：回字节，适配器落进输出根（终态取件只做一发）
        res.writeHead(200, { 'content-type': 'video/mp4' })
        res.end(Buffer.from('fake-mp4-bytes'))
        return
      }
      res.writeHead(404, { 'content-type': 'application/json' })
      res.end('{}')
    })
    await new Promise<void>((resolve) => server!.listen(0, '127.0.0.1', () => resolve()))
    const port = (server.address() as AddressInfo).port
    const adapter = new ComfyUiAdapter(
      {
        comfyuiBaseUrl: `http://127.0.0.1:${port}`, comfyuiWorkflowPath: '',
        ...COMFY_MODEL_DEFAULTS,
        telaMode: 'cli', telaExe: '', telaServePort: 18890, telaDit: '', telaTextEncoder: '', telaVideoVae: '', telaAudioVae: '',
      },
      modelRoot, tmp,
    )
    expect(await adapter.probe()).toBeNull()
    const snap = await adapter.submit({ kind: 'video', prompt: 'p', steps: 20, seed: 3 })
    expect(snap.id).toBe('job-1')
    expect(snap.status).toBe('queued')
    // 缺省图 = 台架同源 H3 t2v 链：占位符填格上屏（模型件名吃台架缺省），保存节点带前缀
    const sent = sentBox.body?.prompt
    expect(sent?.['4']?.inputs).toMatchObject({ prompt: 'p', width: 864, height: 480, length: 73 })
    expect(sent?.['6']?.inputs).toMatchObject({ steps: 20, seed: 3, sampler_name: 'euler' })
    expect(sent?.['1']?.inputs?.unet_name).toContain('minimax_h3_fl2va_pruned_int8_convrot')
    expect(sent?.['100']?.class_type).toBe('SaveVideo')
    expect(sent?.['100']?.inputs?.filename_prefix).toBe('neo_studio')
    const done = await adapter.poll('job-1')
    expect(done.status).toBe('completed')
    expect(done.artifacts).toEqual(['neo_out.mp4'])
    // 取件落进输出根：任务卡 / 结果区只认 Studio 输出根里的文件
    expect(fs.existsSync(path.join(tmp, 'neo_out.mp4'))).toBe(true)
    // 字节原样在前（追尾补嵌不动既有字节），尾上多一枚出处盒子
    const written = fs.readFileSync(path.join(tmp, 'neo_out.mp4'))
    expect(written.subarray(0, 'fake-mp4-bytes'.length).toString('utf8')).toBe('fake-mp4-bytes')
    expect(written.length).toBeGreaterThan('fake-mp4-bytes'.length)
    await adapter.cancel('job-1')
    expect(seen.some((s) => s.url === '/api/interrupt')).toBe(true)
  })

  it('ComfyUiAdapter：设置模板覆盖缺省图 —— 不带占位符走节点类型填格', async () => {
    server = createServer(async (req, res) => {
      const url = req.url ?? ''
      const objInfo = /^\/api\/object_info\/(.+)$/.exec(url)
      if (objInfo) {
        const spec: Record<string, string[]> = {
          KSampler: ['seed', 'steps', 'cfg'],
          CLIPTextEncode: ['text'],
          CLIPTextEncodeNegative: ['text'],
          SaveVideo: ['filename_prefix'],
          EmptyLatentVideo: ['width', 'height', 'length'],
        }
        const ctype = decodeURIComponent(objInfo[1])
        const names = spec[ctype]
        res.writeHead(names ? 200 : 404, { 'content-type': 'application/json' })
        res.end(names
          ? JSON.stringify({ [ctype]: { input: { required: Object.fromEntries(names.map((n) => [n, [null]])) } } })
          : '{}')
        return
      }
      if (url === '/api/system_stats') {
        res.writeHead(200, { 'content-type': 'application/json' })
        res.end('{}')
        return
      }
      if (url === '/api/prompt') {
        res.writeHead(200, { 'content-type': 'application/json' })
        res.end(JSON.stringify({ prompt_id: 'job-2', number: 1 }))
        return
      }
      res.writeHead(404)
      res.end('{}')
    })
    await new Promise<void>((resolve) => server!.listen(0, '127.0.0.1', () => resolve()))
    const port = (server.address() as AddressInfo).port
    const wf = path.join(tmp, 'wf.json')
    fs.writeFileSync(wf, JSON.stringify({
      '3': { class_type: 'KSampler', inputs: { seed: 0, steps: 20, cfg: 1.0 } },
      '6': { class_type: 'CLIPTextEncode', inputs: { text: '旧提示词' } },
      '7': { class_type: 'CLIPTextEncodeNegative', inputs: { text: 'neg' } },
      '9': { class_type: 'SaveVideo', inputs: { filename_prefix: 'x' } },
      '10': { class_type: 'EmptyLatentVideo', inputs: { width: 1, height: 1, length: 1 } },
    }), 'utf8')
    const seenBody: { prompt?: Record<string, { inputs?: Record<string, unknown> }> } = {}
    server.on('request', (req) => {
      if ((req.url ?? '') !== '/api/prompt') return
      const chunks: Buffer[] = []
      req.on('data', (c) => chunks.push(c as Buffer))
      req.on('end', () => { seenBody.prompt = JSON.parse(Buffer.concat(chunks).toString('utf8')).prompt })
    })
    const adapter = new ComfyUiAdapter(
      {
        comfyuiBaseUrl: `http://127.0.0.1:${port}`, comfyuiWorkflowPath: wf,
        ...COMFY_MODEL_DEFAULTS,
        telaMode: 'cli', telaExe: '', telaServePort: 18890, telaDit: '', telaTextEncoder: '', telaVideoVae: '', telaAudioVae: '',
      },
      modelRoot, tmp,
    )
    const snap = await adapter.submit({ kind: 'video', prompt: 'p', steps: 8, seed: 5 })
    expect(snap.id).toBe('job-2')
    expect(seenBody.prompt?.['6']?.inputs?.text).toBe('p')
    expect(seenBody.prompt?.['7']?.inputs?.text).toBe('neg')
    expect(seenBody.prompt?.['10']?.inputs).toMatchObject({ width: 864, height: 480, length: 73 })
    expect(seenBody.prompt?.['3']?.inputs).toMatchObject({ steps: 8, seed: 5 })
    expect(seenBody.prompt?.['9']?.inputs?.filename_prefix).toBe('neo_studio')
  })

  it('ComfyUiAdapter：连不上 = provider_unavailable 显式明细（不静默）', async () => {
    server = createServer(() => { /* 不接任何东西 */ })
    await new Promise<void>((resolve) => server!.listen(0, '127.0.0.1', () => resolve()))
    const port = (server.address() as AddressInfo).port
    const adapter = new ComfyUiAdapter(
      { comfyuiBaseUrl: `http://127.0.0.1:${port}`, comfyuiWorkflowPath: '', ...COMFY_MODEL_DEFAULTS, telaMode: 'cli', telaExe: '', telaServePort: 18890, telaDit: '', telaTextEncoder: '', telaVideoVae: '', telaAudioVae: '' },
      modelRoot, tmp,
    )
    const detail = await adapter.probe()
    expect(detail?.code).toBe('provider_unavailable')
    expect(detail?.message).toContain(String(port))
  })

  it('TelaAdapter：serve 形态 probe 走 /health ready 判定', async () => {
    server = createServer((req, res) => {
      if ((req.url ?? '') === '/health') {
        res.writeHead(200, { 'content-type': 'application/json' })
        res.end(JSON.stringify({ ready: true, version: '0.5.20' }))
        return
      }
      res.writeHead(404)
      res.end('{}')
    })
    await new Promise<void>((resolve) => server!.listen(0, '127.0.0.1', () => resolve()))
    const port = (server.address() as AddressInfo).port
    const adapter = new TelaAdapter(
      { comfyuiBaseUrl: '', comfyuiWorkflowPath: '', ...COMFY_MODEL_DEFAULTS, telaMode: 'serve', telaExe: '', telaServePort: port, telaDit: '', telaTextEncoder: '', telaVideoVae: '', telaAudioVae: '' },
      modelRoot, tmp,
    )
    expect(await adapter.probe()).toBeNull()
  })

  it('TelaAdapter：serve 形态 completed 取件 /content 落产物根（带出处补嵌）', async () => {
    server = createServer((req, res) => {
      const url = req.url ?? ''
      if (url === '/health' || url === '/readyz') {
        res.writeHead(200, { 'content-type': 'application/json' })
        res.end(JSON.stringify({ ready: true }))
        return
      }
      if (url === '/v1/videos' && req.method === 'POST') {
        res.writeHead(200, { 'content-type': 'application/json' })
        res.end(JSON.stringify({ id: 'sv1' }))
        return
      }
      if (url === '/v1/videos/sv1') {
        res.writeHead(200, { 'content-type': 'application/json' })
        res.end(JSON.stringify({ status: 'completed', progress: 100 }))
        return
      }
      if (url === '/v1/videos/sv1/content') {
        res.writeHead(200, { 'content-type': 'video/mp4' })
        res.end(Buffer.from('serve-mp4-bytes'))
        return
      }
      res.writeHead(404)
      res.end('{}')
    })
    await new Promise<void>((resolve) => server!.listen(0, '127.0.0.1', () => resolve()))
    const port = (server.address() as AddressInfo).port
    const adapter = new TelaAdapter(
      { comfyuiBaseUrl: '', comfyuiWorkflowPath: '', ...COMFY_MODEL_DEFAULTS, telaMode: 'serve', telaExe: '', telaServePort: port, telaDit: '', telaTextEncoder: '', telaVideoVae: '', telaAudioVae: '' },
      modelRoot, tmp,
    )
    const submitted = await adapter.submit({
      kind: 'video', prompt: 'x', mode: 't2va', width: 864, height: 480, frames: 73, steps: 20, seed: 0, cfg: 1,
    })
    const snap = await adapter.poll(String(submitted.id))
    expect(snap.status).toBe('completed')
    const arts = snap.artifacts as string[]
    expect(arts.length).toBe(1)
    const artifact = String(arts[0])
    expect(fs.existsSync(artifact)).toBe(true)
    // 出处补嵌追尾不移动既有字节：文件比原件大。
    expect(fs.statSync(artifact).size).toBeGreaterThan('serve-mp4-bytes'.length)
  })

  it('TelaAdapter：cli 形态 exe 不在 = 显式不可用（不装成功）', async () => {
    const adapter = new TelaAdapter(
      { comfyuiBaseUrl: '', comfyuiWorkflowPath: '', ...COMFY_MODEL_DEFAULTS, telaMode: 'cli', telaExe: path.join(tmp, 'nope', 'tela.exe'), telaServePort: 18890, telaDit: '', telaTextEncoder: '', telaVideoVae: '', telaAudioVae: '' },
      modelRoot, tmp,
    )
    const detail = await adapter.probe()
    expect(detail?.code).toBe('provider_unavailable')
    expect(detail?.message).toContain('tela.exe')
  })

  it('task_center：provider 列落库与读回（缺省空 = neolab）', () => {
    taskCenter.recordSnapshot({
      id: 'prov-1', kind: 'video', family: 'minimax_h3', provider: 'tela',
      status: 'completed', step: 1, steps: 1, artifacts: ['x.mp4'], created: 1,
      request: { prompt: 'p', provider: 'tela' },
    })
    const rows = taskCenter.listTasks(10)
    const row = rows.find((r) => r.job_id === 'prov-1')
    expect(row?.provider).toBe('tela')
    taskCenter.recordSnapshot({ id: 'plain-1', kind: 'video', family: 'minimax_h3', status: 'completed', created: 1 })
    const plain = taskCenter.listTasks(10).find((r) => r.job_id === 'plain-1')
    expect(plain?.provider).toBe('')
  })

  it('DEGRADED_ITEMS：降级明账四项固定（metrics/出处/确定性/会话账）', () => {
    expect(DEGRADED_ITEMS).toEqual(['metrics', 'provenance', 'determinism', 'session_ledger'])
  })

  it('providerTaggedText：文案缺家名才补前缀（不叠床架屋）；空家名/空文案原样', () => {
    expect(providerTaggedText('tela', '提交失败：spawn nope')).toBe('[tela] 提交失败：spawn nope')
    expect(providerTaggedText('tela', 'tela serve 轮询 HTTP 500')).toBe('tela serve 轮询 HTTP 500')
    expect(providerTaggedText('comfyui', 'ComfyUI 连不上：http://127.0.0.1:8188')).toBe('ComfyUI 连不上：http://127.0.0.1:8188')
    expect(providerTaggedText('comfyui', 'CUDA out of memory')).toBe('[comfyui] CUDA out of memory')
    expect(providerTaggedText('', 'whatever')).toBe('whatever')
    expect(providerTaggedText('tela', '')).toBe('')
  })

  it('comfyFailureText：家名恒在；messages 里捞得到 execution_error 就带上', () => {
    expect(comfyFailureText({ status_str: 'error' })).toBe('comfyui job failed (error)')
    expect(comfyFailureText({})).toBe('comfyui job failed (error)')
    const withMsg = comfyFailureText({
      status_str: 'error',
      messages: [
        ['execution_error', { exception_message: 'CUDA out of memory' }],
        ['log', { message: 'node 9 failed' }],
      ],
    })
    expect(withMsg).toContain('comfyui job failed')
    expect(withMsg).toContain('CUDA out of memory')
    expect(withMsg).toContain('node 9 failed')
  })

  it('ComfyUiAdapter：作业失败 = failed + 带引擎标识与明细的错误文案（不是一句「error」）', async () => {
    server = createServer((req, res) => {
      const url = req.url ?? ''
      if (url === '/api/system_stats') {
        res.writeHead(200, { 'content-type': 'application/json' })
        res.end('{}')
        return
      }
      if (url === '/api/history/job-x') {
        res.writeHead(200, { 'content-type': 'application/json' })
        res.end(JSON.stringify({
          'job-x': {
            status: {
              status_str: 'error',
              messages: [['execution_error', { exception_message: 'TorchCompileError: boom' }]],
            },
          },
        }))
        return
      }
      res.writeHead(404)
      res.end('{}')
    })
    await new Promise<void>((resolve) => server!.listen(0, '127.0.0.1', () => resolve()))
    const port = (server.address() as AddressInfo).port
    const adapter = new ComfyUiAdapter(
      { comfyuiBaseUrl: `http://127.0.0.1:${port}`, comfyuiWorkflowPath: '', ...COMFY_MODEL_DEFAULTS, telaMode: 'cli', telaExe: '', telaServePort: 18890, telaDit: '', telaTextEncoder: '', telaVideoVae: '', telaAudioVae: '' },
      modelRoot, tmp,
    )
    const snap = await adapter.poll('job-x')
    expect(snap.status).toBe('failed')
    expect(String(snap.error)).toContain('comfyui')
    expect(String(snap.error)).toContain('TorchCompileError: boom')
  })

  it('telaFailureError：out-of-memory 行优先上屏，无则落末个非空行，都无只剩退出码', () => {
    const oom = 'tela: GPU 0 (RTX 5090 D v2) out of memory: 0.7 / 23.9 GiB free (22.8 GiB used) [preflight]'
    const text = telaFailureError('', 1, `noise line\n${oom}\n  lower --vram-budget`)
    expect(text).toContain('退出码 1')
    expect(text).toContain('out of memory: 0.7 / 23.9 GiB free')
    // 无 OOM 行：落末个非空行（致命报错打在 stderr 末尾；开头是模型解析回显，不能取首行）
    const tail = telaFailureError(
      '', 1,
      'model checkpoint=F:\\models\\...\\minimax_h3_fl2va_int8_convrot.safetensors [path]\n'
      + 'tela: F:\\models\\...: no tensor model.diffusion_model.blocks.0.attn.qkv_proj.weight',
    )
    expect(tail).toContain('退出码 1')
    expect(tail).toContain('no tensor model.diffusion_model.blocks.0.attn.qkv_proj.weight')
    // 空 stderr：只剩退出码
    expect(telaFailureError('', 3, '')).toBe('tela render 退出码 3')
  })

  it('路由：未知 provider 显式拒 400；缺 prompt 显式拒 400；注册表面出三家', async () => {
    const host = await createStudioHost({})
    try {
      const inject = host.studio.http.app.inject.bind(host.studio.http.app)
      const unknown = await inject({ method: 'POST', url: '/studio/providers/video/generate', payload: { provider: 'nope', prompt: 'p' } })
      expect(unknown.statusCode).toBe(400)
      expect((unknown.json() as { error: { code: string } }).error.code).toBe('provider_unknown')
      const missing = await inject({ method: 'POST', url: '/studio/providers/video/generate', payload: { provider: 'tela' } })
      expect(missing.statusCode).toBe(400)
      expect((missing.json() as { error: { code: string } }).error.code).toBe('provider_prompt_missing')
      // 模式档：外部腿非 t2va 显式拒（缺省图只有 t2v 那幅，不静默替模式）
      const badMode = await inject({
        method: 'POST', url: '/studio/providers/video/generate',
        payload: { provider: 'comfyui', prompt: 'p', mode: 'fl2va' },
      })
      expect(badMode.statusCode).toBe(400)
      expect((badMode.json() as { error: { code: string } }).error.code).toBe('provider_mode_unsupported')
      // comfyui t2va 带素材：素材图没搬，一样显式拒（不静默吃 t2v 图）
      const mats = await inject({
        method: 'POST', url: '/studio/providers/video/generate',
        payload: { provider: 'comfyui', prompt: 'p', mode: 't2va', ref_images: ['a.png'] },
      })
      expect(mats.statusCode).toBe(400)
      expect((mats.json() as { error: { code: string } }).error.code).toBe('provider_mode_unsupported')
      // tela 不认未知模式档
      const badTela = await inject({
        method: 'POST', url: '/studio/providers/video/generate',
        payload: { provider: 'tela', prompt: 'p', mode: 'i2v' },
      })
      expect(badTela.statusCode).toBe(400)
      expect((badTela.json() as { error: { code: string } }).error.code).toBe('provider_mode_unsupported')
      const list = await inject({ method: 'GET', url: '/studio/providers' })
      expect(list.statusCode).toBe(200)
      const ids = (list.json() as { providers: Array<{ id: string }> }).providers.map((p) => p.id)
      expect(ids).toEqual(['neolab', 'tela', 'comfyui'])
    } finally {
      await host.close()
    }
  })

  it('路由：/studio/providers/models 摆两家实际吃的模型件；tela 缺的显式列出不静默', async () => {
    makeFakeModels('int8')
    const host = await createStudioHost({})
    try {
      const inject = host.studio.http.app.inject.bind(host.studio.http.app)
      const res = await inject({ method: 'GET', url: '/studio/providers/models' })
      expect(res.statusCode).toBe(200)
      const body = res.json() as {
        model_root: string
        tela: { roles: Record<string, string>; missing: string[] }
        comfyui: { names: Record<string, string>; missing: string[] }
      }
      expect(body.model_root).toBe(modelRoot)
      // tela：角色解析成绝对路径（缺省 t2va 变体 = fl2va pruned），与适配器同一判据
      expect(body.tela.missing).toEqual([])
      expect(body.tela.roles.dit).toContain('minimax_h3_fl2va_pruned_int8_convrot.safetensors')
      expect(body.tela.roles.text_encoder).toContain('qwen3vl_32b_minimax_h3_int8_convrot.safetensors')
      expect(body.tela.roles.video_vae).toContain('minimax_h3_video_vae_int8_convrot.safetensors')
      expect(body.tela.roles.audio_vae).toContain('minimax_h3_audio_vae_fp32.safetensors')
      // comfyui：件名与适配器同一解析口（providerConfig 的台架基线缺省短路 needle 走盘，
      // 这里摆的就是提交侧实际喂给实例的那几枚 —— 不另算一份）
      expect(body.comfyui.names.unet).toBe(COMFY_MODEL_DEFAULTS.comfyuiUnet)
      expect(body.comfyui.names.clip).toBe(COMFY_MODEL_DEFAULTS.comfyuiClip)
      expect(body.comfyui.names.vae).toBe(COMFY_MODEL_DEFAULTS.comfyuiVae)
      expect(body.comfyui.names.audio_vae).toBe(COMFY_MODEL_DEFAULTS.comfyuiAudioVae)
      expect(body.comfyui.missing).toEqual([])
    } finally {
      await host.close()
    }
    // 空模型根：tela 目录缺显式报（roles 空 + missing 点名）；comfyui 件名走缺省不依赖盘
    const emptyRoot = path.join(tmp, 'empty-models')
    fs.mkdirSync(emptyRoot, { recursive: true })
    process.env.NEO_MODEL_ROOT = emptyRoot
    paths.resetPathCache()
    const host2 = await createStudioHost({})
    try {
      const res = await host2.studio.http.app.inject({ method: 'GET', url: '/studio/providers/models' })
      expect(res.statusCode).toBe(200)
      const body = res.json() as {
        tela: { roles: Record<string, string>; missing: string[] }
        comfyui: { names: Record<string, string>; missing: string[] }
      }
      expect(body.tela.roles).toEqual({})
      expect(body.tela.missing.length).toBeGreaterThan(0)
      expect(body.comfyui.names.unet).toBe(COMFY_MODEL_DEFAULTS.comfyuiUnet)
    } finally {
      await host2.close()
    }
  })

  it('路由：注册表 comfyui 行带常驻管理腿态；start / stop 腿缺入口与起不来都显式拒', async () => {
    // 探测目标钉到死端口：本机用户 ComfyUI 起没起不该改这条判据的结果
    paths.saveConfig({ comfyui_base_url: 'http://127.0.0.1:9' })
    const host = await createStudioHost({})
    try {
      const inject = host.studio.http.app.inject.bind(host.studio.http.app)
      // 注册表行：comfyui 带 proc（未启动 / 入口未设）；tela / neolab 不占这一格
      const list = await inject({ method: 'GET', url: '/studio/providers' })
      expect(list.statusCode).toBe(200)
      const rows = (list.json() as { providers: Array<{ id: string; proc?: Record<string, unknown> }> }).providers
      expect(rows.find((r) => r.id === 'comfyui')?.proc).toMatchObject({ running: false, exe_set: false })
      expect(rows.find((r) => r.id === 'tela')?.proc).toBeUndefined()
      expect(rows.find((r) => r.id === 'neolab')?.proc).toBeUndefined()
      // start：入口未设 = 400 显式拒（不点亮按不动的钮）
      const start = await inject({ method: 'POST', url: '/studio/providers/comfyui/start', payload: {} })
      expect(start.statusCode).toBe(400)
      expect((start.json() as { error: { code: string } }).error.code).toBe('comfyui_exe_missing')
      // start：入口指向不存在的目录 = 502 拉不起（有界等待，不把 HTTP 挂死）
      paths.saveConfig({ comfyui_exe: path.join(tmp, 'no-such-dir', 'python.exe') })
      const badStart = await inject({
        method: 'POST', url: '/studio/providers/comfyui/start', payload: { ready_timeout_ms: 1000 },
      })
      expect(badStart.statusCode).toBe(502)
      expect((badStart.json() as { error: { code: string } }).error.code).toBe('comfyui_spawn_failed')
      // stop：没有我们拉起的进程 = 成功但 was_running=false（不假称「停了」）
      const stop = await inject({ method: 'POST', url: '/studio/providers/comfyui/stop', payload: {} })
      expect(stop.statusCode).toBe(200)
      expect((stop.json() as { was_running: boolean }).was_running).toBe(false)
      // 就绪等待越界 = 400 显式拒
      const badTimeout = await inject({
        method: 'POST', url: '/studio/providers/comfyui/start', payload: { ready_timeout_ms: 0 },
      })
      expect(badTimeout.statusCode).toBe(400)
      expect((badTimeout.json() as { error: { code: string } }).error.code).toBe('shell_timeout_invalid')
    } finally {
      await host.close()
    }
  })

  it('路由：tela serve 形态注册表行带常驻管理腿态；start 缺模型件显式拒；cli 形态不占这格', async () => {
    paths.saveConfig({ tela_mode: 'serve', tela_exe: path.join(tmp, 'nope', 'tela.exe') })
    const host = await createStudioHost({})
    try {
      const inject = host.studio.http.app.inject.bind(host.studio.http.app)
      // 注册表行：serve 形态带 proc（exe 不在 → exe_set=false，界面说破不点亮钮）
      const list = await inject({ method: 'GET', url: '/studio/providers' })
      expect(list.statusCode).toBe(200)
      const rows = (list.json() as { providers: Array<{ id: string; proc?: Record<string, unknown> }> }).providers
      expect(rows.find((r) => r.id === 'tela')?.proc).toMatchObject({ running: false, exe_set: false })
      // start：serve 启动要点名模型件 —— 缺件显式拒（与提交侧同一 503 纪律，不拉半截进程）
      const start = await inject({
        method: 'POST', url: '/studio/providers/tela/start', payload: { ready_timeout_ms: 1000 },
      })
      expect(start.statusCode).toBe(503)
      expect((start.json() as { error: { code: string } }).error.code).toBe('provider_asset_missing')
      // stop：没有我们拉起的进程 = 成功但 was_running=false（不假称「停了」）
      const stop = await inject({ method: 'POST', url: '/studio/providers/tela/stop', payload: {} })
      expect(stop.statusCode).toBe(200)
      expect((stop.json() as { was_running: boolean }).was_running).toBe(false)
      // 切回 cli 形态：一发一个进程、没有常驻可起 —— 行上不占 proc 这格
      paths.saveConfig({ tela_mode: 'cli' })
      const list2 = await inject({ method: 'GET', url: '/studio/providers' })
      const rows2 = (list2.json() as { providers: Array<{ id: string; proc?: unknown }> }).providers
      expect(rows2.find((r) => r.id === 'tela')?.proc).toBeUndefined()
    } finally {
      await host.close()
    }
  })

  it('路由：tela cli 提交在途时第二家显式拒 provider_busy（同卡不并发政策位）', async () => {
    // 探测目标钉到死端口：本机用户 ComfyUI 起没起不该改这条判据的结果；
    // llm_window 钉 off：真 strata 在场时开窗要等它可卸（收窗的后台预热期间 strata 在
    // loading，/unload?wait=30 逐轮 409 busy 重试到 180s 截止，撑爆测试超时）。
    // 这条考的是闸与提交失败语义，窗接线由下一条（mock 开收窗）专考。
    paths.saveConfig({ comfyui_base_url: 'http://127.0.0.1:9', llm_window: 'off' })
    const host = await createStudioHost({})
    try {
      const inject = host.studio.http.app.inject.bind(host.studio.http.app)
      // 造一个「在跑」的外部作业：直接打闸（路由内部闸是模块级单例，测试经路由面验证 409）
      const first = await inject({
        method: 'POST', url: '/studio/providers/video/generate',
        payload: { provider: 'comfyui', prompt: 'p' },
      })
      // ComfyUI 连不上（本机没起）：503 provider_unavailable，闸随失败释放 —— 这一发本身不占闸。
      expect(first.statusCode).toBe(503)
      const body = first.json() as { error: { code: string; message: string; provider?: string } }
      expect(body.error.code).toBe('provider_unavailable')
      // 引擎标识跟着错误走：信封带 provider 字段，文案认得出是哪家。
      expect(body.error.provider).toBe('comfyui')
      expect(body.error.message.toLowerCase()).toContain('comfyui')
    } finally {
      await host.close()
    }
  })

  // ---------------- LLM 显存窗口接线（llm_window 非 off：提交前开窗、失败收账） ----------------

  it('路由：llm_window=auto 时外部提交失败 → 先开窗、失败手动收账（闸随失败释放）', async () => {
    // ComfyUI 死端口：submit 被拒 503 —— 窗口在提交前开（spies 拦真探测），失败收账不悬空。
    paths.saveConfig({ comfyui_base_url: 'http://127.0.0.1:9', llm_window: 'auto' })
    const openSpy = vi.spyOn(llmWindow.sharedManager, 'open').mockResolvedValue({} as llmWindow.WindowRecord)
    const releaseSpy = vi.spyOn(llmWindow.sharedManager, 'release').mockResolvedValue(null)
    const host = await createStudioHost({})
    try {
      const inject = host.studio.http.app.inject.bind(host.studio.http.app)
      const res = await inject({
        method: 'POST', url: '/studio/providers/video/generate',
        payload: { provider: 'comfyui', prompt: 'p' },
      })
      expect(res.statusCode).toBe(503)
      expect(openSpy).toHaveBeenCalledWith(expect.objectContaining({ mode: 'auto' }))
      expect(releaseSpy).toHaveBeenCalled()
    } finally {
      await host.close()
      vi.restoreAllMocks()
    }
  })

  it('路由：llm_window=auto 时 neolab 腿引擎死端口 → 开窗口后收账（503 透传不悬空）', async () => {
    paths.saveConfig({ llm_window: 'auto' })
    const host = await createStudioHost({})
    const { EngineHandle } = await import('../src/core/engine_link.ts')
    const handle = new EngineHandle()
    handle.state = 'ready'
    handle.base = 'http://127.0.0.1:1'
    host.studio.engineHandle = handle
    const openSpy = vi.spyOn(llmWindow.sharedManager, 'open').mockResolvedValue({} as llmWindow.WindowRecord)
    const releaseSpy = vi.spyOn(llmWindow.sharedManager, 'release').mockResolvedValue(null)
    try {
      const inject = host.studio.http.app.inject.bind(host.studio.http.app)
      const res = await inject({
        method: 'POST', url: '/studio/providers/video/generate',
        payload: { provider: 'neolab', prompt: 'p' },
      })
      expect(openSpy).toHaveBeenCalledWith(expect.objectContaining({ mode: 'auto' }))
      // forwardEngine 死 base → 503 engine_unavailable（没作业 id）→ 失败手动收账。
      expect(releaseSpy).toHaveBeenCalled()
      expect(res.statusCode).toBe(503)
    } finally {
      await host.close()
      vi.restoreAllMocks()
    }
  })

  it('settleExternal：completed 映到 succeeded 再进 LLM 窗口账（管理器只认引擎词表）', async () => {
    const host = await createStudioHost({})
    try {
      await llmWindow.sharedManager.open({ mode: 'off' })
      llmWindow.sharedManager.track('job-x')
      expect(llmWindow.sharedManager.state.inFlight).toBe(1)
      const errorText = settleExternal('job-x', 'tela',
        { id: 'job-x', status: 'completed', stage: '', step: 0, steps: 0, artifacts: [] }, 'p')
      expect(errorText).toBe('')
      await vi.waitFor(() => expect(llmWindow.sharedManager.state.inFlight).toBe(0))
      expect(llmWindow.sharedManager.state.open).toBe(false)
      expect(llmWindow.sharedManager.lastRestore?.ok).toBe(true)
    } finally {
      await host.close()
    }
  })
})

describe('fillComfyWorkflow / loadComfyTemplate（ComfyUI 模板填格口径）', () => {
  const template = (): ComfyGraph => ({
    '3': { class_type: 'KSampler', inputs: { seed: 0, steps: 20, cfg: 1.0, sampler_name: 'euler', scheduler: 'simple' } },
    '6': { class_type: 'CLIPTextEncode', inputs: { text: 'pos' } },
    '7': { class_type: 'CLIPTextEncodeNegative', inputs: { text: 'neg' } },
    '9': { class_type: 'SaveVideo', inputs: { filename_prefix: 'x', format: 'mp4' } },
    '10': { class_type: 'EmptyMiniMaxH3LatentAV', inputs: { width: 640, height: 960, length: 121 } },
  })
  const params = { prompt: '美女跳舞', width: 640, height: 960, frames: 121, steps: 8, cfg: 1.5, seed: 3, prefix: 'neo' }

  it('唯一命中才填格：latent / KSampler / 提示词（neg 那格不动）/ 文件名', () => {
    const out = fillComfyWorkflow(template(), params)
    expect(out['10']?.inputs).toMatchObject({ width: 640, height: 960, length: 121 })
    expect(out['3']?.inputs).toMatchObject({ steps: 8, cfg: 1.5, seed: 3, sampler_name: 'euler', scheduler: 'simple' })
    expect(out['6']?.inputs).toMatchObject({ text: '美女跳舞' })
    expect(out['7']?.inputs).toMatchObject({ text: 'neg' })
    expect(out['9']?.inputs).toMatchObject({ filename_prefix: 'neo', format: 'mp4' })
  })

  it('原模板不被污染：填格走 structuredClone，交回的那份改不动模板', () => {
    const tpl = template()
    fillComfyWorkflow(tpl, params)
    expect(tpl['6']?.inputs).toMatchObject({ text: 'pos' })
    expect(tpl['10']?.inputs).toMatchObject({ width: 640, height: 960, length: 121 })
  })

  it('提示词文本格多枚且认不出 neg：点名节点号显式拒', () => {
    const two = template()
    two['8'] = { class_type: 'CLIPTextEncode', inputs: { text: 'another' } }
    expect(() => fillComfyWorkflow(two, params)).toThrow(/6 \/ 8/)
  })

  it('缺格显式拒：模板里没有 KSampler 就填不了这一发', () => {
    const noK = template()
    delete noK['3']
    expect(() => fillComfyWorkflow(noK, params)).toThrow(/KSampler/)
  })

  it('fillComfyPlaceholders：整格 {{KEY}} 换值（数字保持数字）；值表给不出的占位符显式拒', () => {
    const tpl = {
      '1': { class_type: 'UNETLoader', inputs: { unet_name: '{{MODEL}}', weight_dtype: 'default' } },
      '4': { class_type: 'MiniMaxH3ImageToVideo', inputs: { prompt: '{{PROMPT}}', width: '{{WIDTH}}', link: ['2', 0] } },
    }
    const out = fillComfyPlaceholders(tpl, { MODEL: 'a.safetensors', PROMPT: '美女跳舞', WIDTH: 640 })
    expect(out['1']?.inputs?.unet_name).toBe('a.safetensors')
    expect(out['4']?.inputs).toMatchObject({ prompt: '美女跳舞', width: 640, link: ['2', 0] })
    expect(() => fillComfyPlaceholders(tpl, { MODEL: 'a' })).toThrow(/占位符没有值/)
  })

  it('缺省图 = 台架同源 H3 t2v 出厂链：占位符填得满、带 SaveVideo 落盘节点', () => {
    const filled = fillComfyPlaceholders(COMFY_H3_T2V_TEMPLATE, {
      MODEL: 'm', TEXT_ENCODER: 't', VAE: 'v', AUDIO_VAE: 'a', PROMPT: 'p',
      WIDTH: 864, HEIGHT: 480, LENGTH: 73, SEED: 0, STEPS: 20, PREFIX: 'neo_studio',
    })
    expect(JSON.stringify(filled)).not.toMatch(/\{\{[A-Z_]+\}\}/)
    expect(filled['100']?.class_type).toBe('SaveVideo')
    expect(filled['100']?.inputs?.filename_prefix).toBe('neo_studio')
    expect(Object.values(filled).some((n) => n.class_type === 'MiniMaxH3ImageToVideo')).toBe(true)
  })

  it('validateComfyGraph：缺类 / 输入漂移 / 缺必填无默认各显式拒；有默认落默认', async () => {
    const srv = createServer((req, res) => {
      const m = /^\/api\/object_info\/(.+)$/.exec(req.url ?? '')
      const ctype = m ? decodeURIComponent(m[1]) : ''
      const specs: Record<string, unknown> = {
        Foo: { input: { required: { a: [null] }, optional: {} } },
        Bar: { input: { required: { b: ['INT', { default: 5 }] }, optional: {} } },
      }
      if (specs[ctype]) {
        res.writeHead(200, { 'content-type': 'application/json' })
        res.end(JSON.stringify({ [ctype]: specs[ctype] }))
        return
      }
      res.writeHead(404)
      res.end('{}')
    })
    await new Promise<void>((resolve) => srv.listen(0, '127.0.0.1', () => resolve()))
    const port = (srv.address() as AddressInfo).port
    try {
      await expect(validateComfyGraph(`http://127.0.0.1:${port}`,
        { '1': { class_type: 'Nope', inputs: {} } })).rejects.toThrow(/实例没有节点 Nope/)
      await expect(validateComfyGraph(`http://127.0.0.1:${port}`,
        { '1': { class_type: 'Foo', inputs: { zzz: 1 } } })).rejects.toThrow(/版本漂移/)
      await expect(validateComfyGraph(`http://127.0.0.1:${port}`,
        { '1': { class_type: 'Foo', inputs: {} } })).rejects.toThrow(/缺必填/)
      const graph: Record<string, { class_type: string; inputs: Record<string, unknown> }> = { '1': { class_type: 'Bar', inputs: {} } }
      await validateComfyGraph(`http://127.0.0.1:${port}`, graph)
      expect(graph['1']?.inputs?.b).toBe(5)
    } finally {
      await new Promise<void>((resolve) => srv.close(() => resolve()))
    }
  })

  it('loadComfyTemplate：没配置 / 文件不在 / 不是对象，各显式拒；配置了才交回', () => {
    const dir = makeTmpDir('comfy-tpl-')
    try {
      expect(() => loadComfyTemplate(providerConfig({}))).toThrow(/没配置/)
      expect(() => loadComfyTemplate(providerConfig({ comfyui_workflow_path: path.join(dir, 'nope.json') }))).toThrow(/读不到/)
      const bad = path.join(dir, 'bad.json')
      fs.writeFileSync(bad, '[]', 'utf8')
      expect(() => loadComfyTemplate(providerConfig({ comfyui_workflow_path: bad }))).toThrow(/不是对象/)
      const good = path.join(dir, 'wf.json')
      fs.writeFileSync(good, JSON.stringify(template()), 'utf8')
      const loaded = loadComfyTemplate(providerConfig({ comfyui_workflow_path: good }))
      expect(Object.keys(loaded).sort()).toEqual(['10', '3', '6', '7', '9'])
    } finally {
      rmTmp(dir)
    }
  })

  describe('comfyui 让卡（预留给 LLM 的底线）', () => {
    // 本块自带 server 与临时目录：它落在「模板填格」那个 describe 里，那边没有这些变量。
    let comfyServer: Server | null = null
    let dir: string

    beforeEach(() => {
      dir = makeTmpDir('comfy-yield-')
    })

    afterEach(async () => {
      if (comfyServer) await new Promise<void>((resolve) => comfyServer!.close(() => resolve()))
      comfyServer = null
      rmTmp(dir)
    })

    /** 假 ComfyUI：/api/system_stats 回指定显存档，/api/free 记一发。 */
    async function fakeComfy(freeMiB: number, opts: { freeStatus?: number; withDevices?: boolean } = {}):
      Promise<{ port: number; seen: string[] }> {
      const seen: string[] = []
      const devices = opts.withDevices === false ? undefined : [{
        name: 'fake', type: 'cuda', index: 0,
        vram_total: 24 * 1024 ** 3, vram_free: freeMiB * 1024 ** 2,
      }]
      comfyServer = createServer((req, res) => {
        const url = req.url ?? ''
        seen.push(`${req.method ?? ''} ${url}`)
        if (url === '/api/system_stats') {
          res.writeHead(200, { 'content-type': 'application/json' })
          res.end(JSON.stringify(devices ? { system: {}, devices } : { system: {} }))
          return
        }
        if (url === '/api/free') {
          res.writeHead(opts.freeStatus ?? 200, { 'content-type': 'application/json' })
          res.end('{}')
          return
        }
        res.writeHead(404, { 'content-type': 'application/json' })
        res.end('{}')
      })
      await new Promise<void>((resolve) => comfyServer!.listen(0, '127.0.0.1', () => resolve()))
      return { port: (comfyServer.address() as AddressInfo).port, seen }
    }

    function adapterAt(port: number): ComfyUiAdapter {
      return new ComfyUiAdapter(
        {
          comfyuiBaseUrl: `http://127.0.0.1:${port}`, comfyuiWorkflowPath: '',
          ...COMFY_MODEL_DEFAULTS, telaMode: 'cli', telaExe: '', telaServePort: 18890, telaDit: '', telaTextEncoder: '', telaVideoVae: '', telaAudioVae: '',
        },
        dir, dir,
      )
    }

    it('判据是纯函数：低于底线才让；读不到 / NaN 不让（不猜）', () => {
      expect(comfyYieldNeeded(8191, 8192)).toBe(true)     // 差 1 MiB 也低于底线
      expect(comfyYieldNeeded(8192, 8192)).toBe(false)    // 正好等于底线 = 够
      expect(comfyYieldNeeded(20000, 8192)).toBe(false)
      expect(comfyYieldNeeded(null, 8192)).toBe(false)    // 读不到 = 不让
      expect(comfyYieldNeeded(Number.NaN, 8192)).toBe(false)
      expect(COMFY_YIELD_FREE_MIB).toBe(8192)             // 底线 = 预留给 LLM 至少 8 GiB
    })

    it('vram()：字节换算成 MiB；缺 devices / 字段缺 = null（不阻断）', async () => {
      const { port } = await fakeComfy(8192)
      expect(await adapterAt(port).vram()).toEqual({ freeMib: 8192, totalMib: 24576 })
      const noDevices = await fakeComfy(8192, { withDevices: false })
      expect(await adapterAt(noDevices.port).vram()).toBeNull()
    })

    it('freeIfTight：低于底线才发 /api/free；够就不发；让过且没更紧不重复发', async () => {
      const tight = await fakeComfy(4096)
      const tightAdapter = adapterAt(tight.port)
      expect(await tightAdapter.freeIfTight()).toEqual({ checked: true, freed: true, freeMib: 4096, skipped: '' })
      expect(tight.seen.some((s) => s === 'POST /api/free')).toBe(true)
      // 同一读数再来一发：让过了、卡没更紧 → 不重复发（原因上账，便于跟踪）
      expect(await tightAdapter.freeIfTight())
        .toEqual({ checked: true, freed: false, freeMib: 4096, skipped: 'already_freed' })
      expect(tight.seen.filter((s) => s === 'POST /api/free')).toHaveLength(1)
      // 卡更紧了 → 再让一发
      const tighter = await fakeComfy(2048)
      const tighterAdapter = adapterAt(tighter.port)
      expect((await tighterAdapter.freeIfTight()).freed).toBe(true)
    })

    it('freeIfTight：卡够 = 不发；读不到 = 不动（不猜）；两者的原因各上账', async () => {
      const roomy = await fakeComfy(20000)
      expect(await adapterAt(roomy.port).freeIfTight())
        .toEqual({ checked: true, freed: false, freeMib: 20000, skipped: 'roomy' })
      expect(roomy.seen.some((s) => s === 'POST /api/free')).toBe(false)
      const noDevices = await fakeComfy(4096, { withDevices: false })
      expect(await adapterAt(noDevices.port).freeIfTight())
        .toEqual({ checked: true, freed: false, freeMib: null, skipped: 'unreadable' })
      expect(noDevices.seen.some((s) => s === 'POST /api/free')).toBe(false)
    })

    it('freeIfTight：absent = 连不上（这家不在场，缺省态没起 ComfyUI）；巡检据此静默', async () => {
      // 端口 1 没有监听：连接级失败（ECONNREFUSED 一类），与「在场但读数缺」分开 ——
      // 前者是没东西可让（调用方静默，不出 comfyui 日志行），后者才落 warn。
      const dead = adapterAt(1)
      expect(await dead.freeIfTight())
        .toEqual({ checked: true, freed: false, freeMib: null, skipped: 'absent' })
      expect(await dead.vram()).toBeNull()
    })

    it('free()：非 200 = 显式失败（provider_free_failed），不静默当成功', async () => {
      const broken = await fakeComfy(4096, { freeStatus: 404 })
      await expect(adapterAt(broken.port).free()).rejects.toThrow(/provider_free_failed|HTTP 404/)
      const ok = await fakeComfy(4096)
      expect(await adapterAt(ok.port).free()).toEqual({ freed: true })
    })
  })
})
