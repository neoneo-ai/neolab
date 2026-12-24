/**
 * 路由判据（fastify.inject，不占端口）：阶段 0 已迁面的状态码 / 错误码 / 响应形状。
 * 环境隔离：数据目录与锚点都钉进临时目录，用例之间互不串味。
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import * as paths from '../src/core/paths.ts'
import * as llmWindow from '../src/core/llm_window.ts'
import { recordSnapshot } from '../src/core/task_center.ts'
import { createStudioHost, type StudioHost } from '../src/app.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

describe('host 路由（阶段 0 已迁面）', () => {
  let env: EnvSnapshot
  let tmp: string
  let host: StudioHost | null = null

  beforeEach(async () => {
    env = snapshotEnv()
    tmp = makeTmpDir('routes-')
    process.env.NEO_STUDIO_DATA = tmp
    process.env.APPDATA = path.join(tmp, 'anchor')
    paths.resetPathCache()
    host = await createStudioHost({})
  })

  afterEach(async () => {
    await host?.close()
    host = null
    restoreEnv(env)
    paths.resetPathCache()
    rmTmp(tmp)
  })

  function inject(method: 'GET' | 'POST', url: string, payload?: unknown) {
    const opts = {
      method,
      url,
      ...(payload !== undefined
        ? { payload: payload as object, headers: { 'content-type': 'application/json' } }
        : {}),
    }
    return host!.studio.http.app.inject(opts)
  }

  it('GET /studio/version：壳的就绪判据，bind 完就答', async () => {
    const res = await inject('GET', '/studio/version')
    expect(res.statusCode).toBe(200)
    expect(res.json()).toEqual({ app: 'neo-studio', version: '0.1.0' })
  })

  it('GET /studio/info：键集齐 + 路径字段指向临时数据根 + 引擎三位如实报未接入', async () => {
    const res = await inject('GET', '/studio/info')
    expect(res.statusCode).toBe(200)
    const body = res.json()
    for (const key of ['app', 'version', 'engine_repo', 'engine_version', 'model_root',
      'install_root', 'data_dir', 'input_root', 'out_root', 'uploads_root', 'logs_dir',
      'configs_dir', 'gallery_dir', 'prompts_dir', 'skills_dir', 'recipes_dir', 'canvas_dir',
      'cloud_dir', 'cloud', 'anchor_dir', 'note', 'data_dir_note', 'engine_ready',
      'engine_unavailable', 'engine_state', 'engine_stage', 'caps']) {
      expect(key in body, `缺键 ${key}`).toBe(true)
    }
    expect(body.data_dir).toBe(path.resolve(tmp))
    expect(body.engine_ready).toBe(false)
    expect(body.engine_state).toBe('failed')
    expect(body.engine_unavailable).toBeNull()
    expect(body.caps.engine_ready).toBe(false)
    expect(body.cloud.enabled).toBe(true) // 随包默认档：没配 oss_presets.json 就是默认值
    expect(body.app).toBe('neo-studio')
  })

  it('GET /studio/caps：能力闸门出厂形状', async () => {
    const res = await inject('GET', '/studio/caps')
    expect(res.statusCode).toBe(200)
    const body = res.json()
    expect(body.version).toBe(2)
    expect(body.frames_grid).toBe('17n+5')
    expect(body.features.task_history).toBe(true)
    expect(body.features.llm).toBe(false)
    expect(Array.isArray(body.notes)).toBe(true)
    expect(body.notes.length).toBeGreaterThan(0)
  })

  it('GET /studio/startup/status：无装配句柄形态', async () => {
    const res = await inject('GET', '/studio/startup/status')
    expect(res.statusCode).toBe(200)
    expect(res.json()).toMatchObject({ state: 'failed', engine_ready: false, stage: '' })
  })

  it('GET /studio/memory：四键固定，读不出给 null 不编数', async () => {
    const res = await inject('GET', '/studio/memory')
    expect(res.statusCode).toBe(200)
    const body = res.json()
    expect(Object.keys(body).sort()).toEqual(['ram_total_mb', 'ram_used_mb', 'vram_total_mb', 'vram_used_mb'])
    for (const value of Object.values(body)) {
      expect(value === null || typeof value === 'number').toBe(true)
    }
  })

  it('GET /studio/telemetry：source 是明账，键集固定', async () => {
    const res = await inject('GET', '/studio/telemetry')
    expect(res.statusCode).toBe(200)
    const body = res.json()
    expect(['nvml', 'nvidia-smi', 'unavailable']).toContain(body.source)
    expect(Array.isArray(body.gpus)).toBe(true)
    // 阶段 0 记账差异：Node 侧无系统级 CPU 时间腿，恒 null（前端收起那一格）
    expect(body.cpu_util_pct).toBeNull()
    expect(body.cpu_cores).toBeNull()
  })

  it('GET/POST /studio/settings：默认档 + 合并落盘 + 显式拒绝', async () => {
    const get = await inject('GET', '/studio/settings')
    expect(get.statusCode).toBe(200)
    expect(get.json()).toMatchObject({ port: 8765, listen: 'loopback', theme: 'dark' })

    const put = await inject('POST', '/studio/settings', { theme: 'light' })
    expect(put.statusCode).toBe(200)
    expect(put.json().settings.theme).toBe('light')

    const evil = await inject('POST', '/studio/settings', { evil: 1 })
    expect(evil.statusCode).toBe(400)
    expect(evil.json().error.code).toBe('settings_field_unknown')

    const port = await inject('POST', '/studio/settings', { port: 80 })
    expect(port.statusCode).toBe(400)
    expect(port.json().error.code).toBe('settings_port_invalid')
  })

  it('/engine/* 闸门：吃闸门的口一律 503 engine_unavailable，绝不答假的 ok', async () => {
    for (const [method, url] of [
      ['GET', '/engine/health'],
      ['GET', '/engine/manifest'],
      ['GET', '/engine/models'],
      ['GET', '/engine/jobs'],
      ['GET', '/engine/continuation/record'],
      ['POST', '/engine/image/generate'],
      ['POST', '/engine/video/generate'],
      ['GET', '/engine/files/x.png'],
    ] as Array<['GET' | 'POST', string]>) {
      const res = await inject(method, url, method === 'POST' ? {} : undefined)
      expect(res.statusCode, url).toBe(503)
      expect(res.json().error.code, url).toBe('engine_unavailable')
      expect(res.json().error.message, url).toBe('引擎未初始化')
    }
  })

  it('POST /engine/uploads：不吃引擎闸门（参照实现无闸），引擎未接时坏体答 400 不答 503', async () => {
    // 上传是纯文件操作（落输入目录）：与 /engine/inputs 直链同一类 —— 引擎装配中/失败
    // 不该把参照图的上传路劫持成 503。闸门偏差是审查抓回来的（parity 探针只在引擎就绪态跑过）。
    const res = await inject('POST', '/engine/uploads', {})
    expect(res.statusCode).toBe(400)
    expect(res.json().error.code).toBe('upload_body_invalid')
  })

  it('静态托管：首页 no-store；SPA 回退；缺文件 404；穿越 403', async () => {
    const dist = paths.webDist()
    const hasDist = fs.existsSync(path.join(dist, 'index.html'))

    const home = await inject('GET', '/')
    if (hasDist) {
      expect(home.statusCode).toBe(200)
      expect(home.headers['cache-control']).toBe('no-store')
    } else {
      expect(home.statusCode).toBe(503)
      expect(home.json().error.code).toBe('web_dist_missing')
    }

    if (hasDist) {
      // 无扩展名路径交回 index.html（前端路由接管）
      const spa = await inject('GET', '/studio/whatever-spa-route')
      expect(spa.statusCode).toBe(200)
      expect(spa.headers['cache-control']).toBe('no-store')
      // 有扩展名而文件不存在：显式 404，不喂 SPA
      const missing = await inject('GET', '/definitely-missing.js')
      expect(missing.statusCode).toBe(404)
      expect(missing.json().error.code).toBe('not_found')
    }

    const evil = await inject('GET', '/%2e%2e%2fwin.ini')
    expect(evil.statusCode).toBe(403)
    expect(evil.json().error.code).toBe('path_forbidden')
  })

  it('非 GET 的未知路径：纯文本 404（参照实现只挂 web.get 的同口径）', async () => {
    const res = await inject('POST', '/definitely/not/a/route', {})
    expect(res.statusCode).toBe(404)
    expect(res.body).toBe('404: Not Found')
  })

  // ---------------- 批 1：素材库 / 版式 / 输入直链 ----------------

  it('GET /studio/outputs：新数据根给空清单 + 两根路径', async () => {
    const res = await inject('GET', '/studio/outputs')
    expect(res.statusCode).toBe(200)
    const body = res.json()
    expect(body.out_root).toBe(paths.outRoot())
    expect(body.uploads_root).toBe(paths.uploadsRoot())
    expect(body.outputs).toEqual([])
    expect(body.uploads).toEqual([])
  })

  it('GET /studio/outputs?limit=abc：坏 limit 显式 500（参照实现 int() 当场炸）', async () => {
    const res = await inject('GET', '/studio/outputs?limit=abc')
    expect(res.statusCode).toBe(500)
    expect(res.json().error.code).toBe('internal')
  })

  it('GET /studio/inputs：数据目录 + 回落说明 + 清单', async () => {
    const res = await inject('GET', '/studio/inputs')
    expect(res.statusCode).toBe(200)
    const body = res.json()
    expect(body.input_root).toBe(paths.inputRoot())
    expect(body.data_dir).toBe(path.resolve(tmp))
    expect(body.note).toBe('')
    expect(body.inputs).toEqual([])
  })

  it('GET /studio/home/layout：缺文件回空版式', async () => {
    const res = await inject('GET', '/studio/home/layout')
    expect(res.statusCode).toBe(200)
    const body = res.json()
    expect(body.cols).toBe(0)
    expect(body.custom).toEqual([])
  })

  it('POST /studio/home/layout：归一化落盘（js: scheme 不落、cols 钳白名单）', async () => {
    const res = await inject('POST', '/studio/home/layout', {
      cols: 3,
      custom: [{ id: 'c1', title: '卡', target: 'url', url: 'javascript:alert(1)' }],
    })
    expect(res.statusCode).toBe(200)
    const body = res.json()
    expect(body.success).toBe(true)
    expect(body.layout.cols).toBe(3)
    expect(body.layout.custom[0].url).toBe('')
    // 读回应一致
    const got = await inject('GET', '/studio/home/layout')
    expect(got.json()).toEqual(body.layout)
  })

  it('POST /studio/home/layout：畸形体回 layout_body_invalid（不是框架错误码）', async () => {
    const res = await host!.studio.http.app.inject({
      method: 'POST', url: '/studio/home/layout',
      payload: '{oops', headers: { 'content-type': 'application/json' },
    })
    expect(res.statusCode).toBe(400)
    expect(res.json()).toEqual({
      success: false, code: 'layout_body_invalid', error: '版式数据读不出来',
    })
  })

  it('POST /studio/home/layout/reset：回空版式且文件删掉', async () => {
    await inject('POST', '/studio/home/layout', { cols: 3 })
    const res = await inject('POST', '/studio/home/layout/reset', {})
    expect(res.statusCode).toBe(200)
    expect(res.json().success).toBe(true)
    expect(res.json().layout.cols).toBe(0)
    expect(fs.existsSync(path.join(paths.configsDir(), 'home_layout.json'))).toBe(false)
  })

  it('GET /engine/inputs/{name}：不吃引擎闸门，缺文件 404 / 穿越 403', async () => {
    const missing = await inject('GET', '/engine/inputs/nope.png')
    expect(missing.statusCode).toBe(404)
    expect(missing.json().error.code).toBe('file_not_found')
    expect(missing.json().error.message).toBe('输入素材不存在：nope.png')

    const evil = await inject('GET', '/engine/inputs/%2e%2e%2fwin.ini')
    expect(evil.statusCode).toBe(403)
    expect(evil.json().error.code).toBe('path_forbidden')
  })

  it('GET /engine/inputs/{name}：在盘上的文件出 200 + 类型 + no-store + Range 206', async () => {
    const file = path.join(paths.inputRoot(), 'ref.png')
    fs.mkdirSync(paths.inputRoot(), { recursive: true })
    fs.writeFileSync(file, Buffer.from([0x89, 0x50, 0x4e, 0x47, 1, 2, 3, 4]))

    const res = await host!.studio.http.app.inject({ method: 'GET', url: '/engine/inputs/ref.png' })
    expect(res.statusCode).toBe(200)
    expect(res.headers['content-type']).toBe('image/png')
    expect(res.headers['cache-control']).toBe('no-store')
    expect(res.rawPayload.length).toBe(8)

    const ranged = await host!.studio.http.app.inject({
      method: 'GET', url: '/engine/inputs/ref.png', headers: { range: 'bytes=2-5' },
    })
    expect(ranged.statusCode).toBe(206)
    expect(ranged.headers['content-range']).toBe('bytes 2-5/8')
    expect(ranged.rawPayload.length).toBe(4)
  })

  // ---------------- 批 2：模型库（引擎数据缝未接入 = 空清单如实报） ----------------

  it('GET /studio/models：无引擎形态 —— 空清单 + engine_ready=false，不假装有模型', async () => {
    const res = await inject('GET', '/studio/models')
    expect(res.statusCode).toBe(200)
    const body = res.json()
    expect(body.success).toBe(true)
    expect(body.engine_ready).toBe(false)
    expect(body.model_root).toBe(paths.modelRoot())
    expect(body.models).toEqual([])
    expect(body.families).toEqual([])
    expect(body.total).toBe(0)
    expect(body.main_count).toBe(0)
    expect(body.identified).toBe(0)
  })

  it('GET /studio/models?lite=1：挂上假数据源后字段集 = LITE_KEYS（缝接通即出数）', async () => {
    const { LITE_KEYS } = await import('../src/core/model_families.ts')
    host!.studio.engine = {
      async models() {
        return [{ path: path.join(paths.modelRoot(), 'qwen21', 'a.safetensors'), role: 'dit', size_gb: 1, engine_family: 'qwen21' }]
      },
      async manifest() {
        return { families: { qwen21: {} } }
      },
    }
    const res = await host!.studio.http.app.inject({ method: 'GET', url: '/studio/models?lite=1' })
    expect(res.statusCode).toBe(200)
    const body = res.json()
    expect(body.engine_ready).toBe(true)
    expect(body.total).toBe(1)
    expect(Object.keys(body.models[0])).toEqual([...LITE_KEYS])
    expect(body.models[0].family).toBe('qwen21')
    expect(body.models[0].supported).toBe(true)
    host!.studio.engine = null
  })

  it('GET /studio/models/gaps：假清单 catalog × 空清单 = 全缺，按家族汇总', async () => {
    const lab = path.join(tmp, 'lab')
    fs.mkdirSync(path.join(lab, 'src', 'neolab', 'core', 'catalog'), { recursive: true })
    fs.writeFileSync(path.join(lab, 'src', 'neolab', 'core', 'catalog', 'models.json'), JSON.stringify({
      version: 1,
      items: [{
        id: 'dit-main', family: 'qwen21', role: 'dit', kind: 'main',
        category: 'diffusion_models/QwenImage2.1', files: ['main.safetensors'],
        sources: [{ source: 'modelscope', repo: 'A/B', path: 'x' }],
      }],
    }), 'utf8')
    process.env.NEO_ENGINE_LAB = lab
    paths.resetPathCache()

    const res = await inject('GET', '/studio/models/gaps')
    expect(res.statusCode).toBe(200)
    const body = res.json()
    expect(body.success).toBe(true)
    expect(body.version).toBe(1)
    expect(body.items).toHaveLength(1)
    expect(body.items[0].present).toBe(false)
    expect(body.missing_total).toBe(1)
    expect(body.families[0]).toMatchObject({ family: 'qwen21', missing: 1, blocking: true })
  })

  it('POST /studio/models/scan：默认只清负判定，重扫回空清单形态', async () => {
    // 落点全部隔离进 tmp：真 studio/reports 的签名缓存一个字节都不动
    process.env.NEO_STUDIO_INSTALL_DIR = path.join(tmp, 'install2')
    process.env.NEO_ENGINE_LAB = path.join(tmp, 'lab2')
    paths.resetPathCache()
    const cacheFile = paths.familyCachePath()
    fs.mkdirSync(path.dirname(cacheFile), { recursive: true })
    fs.writeFileSync(cacheFile, JSON.stringify({
      [`${paths.modelRoot()}/a.safetensors`]: 'unsupported(family_unsupported)',
      [`${paths.modelRoot()}/b.safetensors`]: 'qwen21',
    }), 'utf8')

    const res = await inject('POST', '/studio/models/scan', {})
    expect(res.statusCode).toBe(200)
    const body = res.json()
    expect(body.success).toBe(true)
    expect(body.cleared).toBe(1) // 只清认不出的
    expect(body.kept).toBe(1) // 已认出的留下
    expect(body.all).toBe(false)
    expect(body.listing.engine_ready).toBe(false)
    expect(JSON.parse(fs.readFileSync(cacheFile, 'utf8'))).toEqual({
      [`${paths.modelRoot()}/b.safetensors`]: 'qwen21',
    })
  })

  // ---------------- 批 3：任务 / 画布 / 技能 / 配方 / 姿势 / 词库 ----------------

  it('GET /studio/tasks：新数据根给空清单 + 默认 limit', async () => {
    const res = await inject('GET', '/studio/tasks')
    expect(res.statusCode).toBe(200)
    expect(res.json()).toEqual({ rows: [], limit: 48, page: '' })
  })

  it('GET /studio/tasks?page=video：按落点页过滤（生成页窗口不被别类行挤掉）', async () => {
    recordSnapshot({ id: 'rt-v1', kind: 'video', status: 'done', created: 1, artifacts: [] }, 'video')
    recordSnapshot({ id: 'rt-i1', kind: 'image', status: 'done', created: 2, artifacts: [] }, 'image')
    const all = await inject('GET', '/studio/tasks')
    expect(all.json().rows).toHaveLength(2)
    const vids = await inject('GET', '/studio/tasks?page=video')
    expect(vids.json().page).toBe('video')
    expect(vids.json().rows.map((r: { job_id: string }) => r.job_id)).toEqual(['rt-v1'])
  })

  it('画布五连：存 → 列 → 读 → 改名 → 删；坏 id 显式拒', async () => {
    const saved = await inject('POST', '/studio/canvas/project', { title: 'T', nodes: [{ id: 'n1', type: 'gen' }] })
    expect(saved.statusCode).toBe(200)
    const id = saved.json().id as string
    expect(id.startsWith('canvas-')).toBe(true)

    const list = await inject('GET', '/studio/canvas/list')
    expect(list.json().projects).toHaveLength(1)

    const project = await inject('GET', `/studio/canvas/project?id=${id}`)
    expect(project.statusCode).toBe(200)
    expect(project.json().project.title).toBe('T')

    const renamed = await inject('POST', '/studio/canvas/rename', { id, title: '新名' })
    expect(renamed.json()).toMatchObject({ success: true, id, title: '新名' })

    const deleted = await inject('POST', '/studio/canvas/delete', { id })
    expect(deleted.json()).toMatchObject({ success: true, id })

    const bad = await inject('GET', '/studio/canvas/project?id=..%2Fevil')
    expect(bad.statusCode).toBe(400)
    expect(bad.json()).toEqual({ success: false, code: 'canvas_id_invalid', error: 'id 不合法' })
  })

  it('画布拖拽上传：原始字节落输入目录，201 + 落盘名', async () => {
    const res = await host!.studio.http.app.inject({
      method: 'POST',
      url: '/studio/canvas/upload?name=%E7%B4%A0%E6%9D%90.png',
      payload: Buffer.from([0x89, 0x50, 0x4e, 0x47, 1, 2, 3]),
      headers: { 'content-type': 'application/octet-stream' },
    })
    expect(res.statusCode).toBe(201)
    const body = res.json()
    expect(body.success).toBe(true)
    expect(body.filename).toMatch(/素材\.png$/)
    expect(body.subfolder).toBe('')
    expect(fs.readdirSync(paths.inputRoot()).some((n) => n.endsWith('素材.png'))).toBe(true)
  })

  it('技能三连：存（201）→ 读 → 删；预设池 403', async () => {
    const saved = await inject('POST', '/studio/skills/save', { title: 'rt', body: '正文' })
    expect(saved.statusCode).toBe(201)
    expect(saved.json().skill).toMatchObject({ id: 'rt', source: 'custom', read_only: false })

    const loaded = await inject('POST', '/studio/skills/load', { id: 'rt' })
    expect(loaded.json().skill.body).toBe('正文')

    const presets = await inject('POST', '/studio/skills/save', { source: 'presets', body: 'x' })
    expect(presets.statusCode).toBe(403)
    expect(presets.json()).toEqual({ success: false, code: 'skills_readonly', error: '预设技能是只读池，不能改' })

    const removed = await inject('POST', '/studio/skills/delete', { id: 'rt' })
    expect(removed.json()).toMatchObject({ success: true, id: 'rt', removed: true })
  })

  it('配方四连：存 → 列 → 导演 spec → 删；类型不对显式拒', async () => {
    const saved = await inject('POST', '/studio/recipes/save', {
      name: 'rt', title: 'T', segments: [{ prompt: 'p', duration_sec: 5 }],
    })
    expect(saved.statusCode).toBe(200)
    expect(saved.json()).toMatchObject({ success: true, name: 'rt', source: 'custom' })

    const list = await inject('POST', '/studio/recipes/list', {})
    expect(list.json().recipes).toHaveLength(1)

    const spec = await inject('POST', '/studio/recipes/director_spec', { name: 'rt' })
    // 存的配方没写 type → 落默认 video_director → spec 出得来
    expect(spec.json().spec).toMatchObject({ name: 'rt' })

    const missing = await inject('POST', '/studio/recipes/load', { name: 'nope' })
    expect(missing.statusCode).toBe(404)
    expect(missing.json().code).toBe('recipes_not_found')

    const deleted = await inject('POST', '/studio/recipes/delete', { name: 'rt' })
    expect(deleted.json()).toMatchObject({ success: true, name: 'rt' })
  })

  // ---------------- 批 4：素材库 / 云端根 ----------------

  const PNG_1X1 = Buffer.from(
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
    'base64',
  )

  it('GET /studio/media/roots：固定四棵根的落点与在不在', async () => {
    const res = await inject('GET', '/studio/media/roots')
    expect(res.statusCode).toBe(200)
    const body = res.json()
    expect(body.success).toBe(true)
    expect(body.roots.map((r: { id: string }) => r.id)).toEqual(['gallery', 'output', 'input', 'cloud'])
    // 云端根的「在」看主索引缓存：新数据根没缓存 = 不在
    expect(body.roots[3].exists).toBe(false)
    expect(body.roots[0].exists).toBe(true)
  })

  it('GET /studio/media/kind：新数据根 → 全零计数', async () => {
    const res = await inject('GET', '/studio/media/kind?tab=material')
    expect(res.statusCode).toBe(200)
    expect(res.json()).toMatchObject({
      success: true, tab: 'material', kind: '',
      counts: { image: 0, video: 0, audio: 0, text: 0 },
      items: [], capped: false,
    })
  })

  it('GET /studio/media/list?id=gallery：根层带输入素材跨根虚拟卡', async () => {
    const res = await inject('GET', '/studio/media/list?id=gallery')
    expect(res.statusCode).toBe(200)
    const body = res.json()
    expect(body.virtual).toBe(1)
    expect(body.dirs[0]).toMatchObject({ id: 'input', kind: 'dir', count: 0, source: 'local' })
    expect(body.items).toEqual([])
    expect(body.total).toBe(0)
  })

  it('GET /studio/media/list：坏 id / 坏分页参数显式拒', async () => {
    const bad = await inject('GET', '/studio/media/list?id=bogus/x')
    expect(bad.statusCode).toBe(400)
    expect(bad.json().code).toBe('media_id_invalid')
    const paging = await inject('GET', '/studio/media/list?id=gallery&limit=abc')
    expect(paging.statusCode).toBe(400)
    expect(paging.json().code).toBe('media_paging_invalid')
  })

  it('GET /studio/media/asset：mode 必填；id 形状闸', async () => {
    const noMode = await inject('GET', '/studio/media/asset?id=output/a.png')
    expect(noMode.statusCode).toBe(400)
    expect(noMode.json().code).toBe('media_mode_required')
    const badId = await inject('GET', '/studio/media/asset?id=bogus/x&mode=file')
    expect(badId.statusCode).toBe(400)
    expect(badId.json().code).toBe('media_id_invalid')
  })

  it('POST /studio/media/tail-frame：name 闸 + 坐标闸 + 类型闸（尾帧只认视频）', async () => {
    const noName = await inject('POST', '/studio/media/tail-frame', {})
    expect(noName.statusCode).toBe(400)
    expect(noName.json().code).toBe('media_name_required')
    const badId = await inject('POST', '/studio/media/tail-frame', { name: 'bogus/x' })
    expect(badId.statusCode).toBe(400)
    expect(badId.json().code).toBe('media_id_invalid')
    fs.mkdirSync(paths.outRoot(), { recursive: true })
    fs.writeFileSync(path.join(paths.outRoot(), 'tail.png'), PNG_1X1)
    const notVideo = await inject('POST', '/studio/media/tail-frame', { name: 'output/tail.png' })
    expect(notVideo.statusCode).toBe(400)
    expect(notVideo.json().code).toBe('media_tailframe_type_unsupported')
  })

  it('GET /studio/media/asset mode=file：async handler 下流式出盘满字节（破图事故回归判据）', async () => {
    // Fastify 实测（2026-12-13）：async handler 里 reply.send(stream) 回空响应体
    // （content-length: 0），sync handler 同代码满字节 —— 素材路由全是 async handler，
    // 整页破图就是它。sendFile 改 writeHead + pipe reply.raw 后，这一条钉死「满字节 +
    // 内容类型 + Range 单发」三件事；若有人把 sendFile 改回 reply.send(stream)，这里先红。
    fs.mkdirSync(paths.outRoot(), { recursive: true })
    fs.writeFileSync(path.join(paths.outRoot(), 'stream.png'), PNG_1X1)
    const res = await inject('GET', '/studio/media/asset?id=output/stream.png&mode=file')
    expect(res.statusCode).toBe(200)
    expect(res.headers['content-type']).toBe('image/png')
    expect(res.rawPayload.length).toBe(PNG_1X1.length)
    expect(Buffer.compare(res.rawPayload, PNG_1X1)).toBe(0)
    const ranged = await host!.studio.http.app.inject({
      method: 'GET',
      url: '/studio/media/asset?id=output/stream.png&mode=file',
      headers: { range: 'bytes=0-3' },
    })
    expect(ranged.statusCode).toBe(206)
    expect(ranged.headers['content-range']).toBe(`bytes 0-3/${PNG_1X1.length}`)
    expect(ranged.rawPayload.length).toBe(4)
    fs.rmSync(path.join(paths.outRoot(), 'stream.png'), { force: true })
  })

  it('媒体取用 → 删除往返：复制进输入根、只删文件', async () => {
    fs.mkdirSync(paths.outRoot(), { recursive: true })
    fs.writeFileSync(path.join(paths.outRoot(), 'a.png'), PNG_1X1)
    const taken = await inject('POST', '/studio/media/take', { id: 'output/a.png' })
    expect(taken.statusCode).toBe(201)
    expect(taken.json().id).toMatch(/^input\/a/)
    expect(fs.existsSync(path.join(paths.inputRoot(), taken.json().name as string))).toBe(true)
    const deleted = await inject('POST', '/studio/media/delete', { id: 'output/a.png' })
    expect(deleted.json()).toMatchObject({ success: true, id: 'output/a.png' })
    expect(fs.existsSync(path.join(paths.outRoot(), 'a.png'))).toBe(false)
  })

  it('GET /studio/cloud/status：只报本地缓存（不打云端）', async () => {
    const res = await inject('GET', '/studio/cloud/status')
    expect(res.statusCode).toBe(200)
    expect(res.json()).toMatchObject({ success: true, enabled: true, index_cached: false, dirs: 0 })
  })

  it('镜像 / 刷新：云端配置钉死端口后打不通 → 显式 cloud_offline（单元测试不碰公网）', async () => {
    fs.writeFileSync(path.join(paths.configsDir(), 'oss_presets.json'),
      JSON.stringify({ enabled: true, index_url: 'http://127.0.0.1:1/index.json' }), 'utf8')
    const mirror = await inject('POST', '/studio/prompts/mirror', {})
    expect(mirror.statusCode).toBe(503)
    expect(mirror.json().code).toBe('cloud_offline')
    const refresh = await inject('POST', '/studio/cloud/refresh', {})
    expect(refresh.statusCode).toBe(503)
    expect(refresh.json().code).toBe('cloud_offline')
  })

  // ---------------- 批 5：LLM 链 ----------------

  it('GET /studio/llm/config：出厂默认 + 密钥掩码形', async () => {
    const res = await inject('GET', '/studio/llm/config')
    expect(res.statusCode).toBe(200)
    const body = res.json()
    expect(body.success).toBe(true)
    expect(body.provider).toBe('deepseek')
    expect(body.base_url).toBe('https://api.deepseek.com/v1')
    expect('api_key' in body).toBe(false) // 密钥只进不出
    expect(body.api_key_masked).toBe('')
    expect(body.api_key_set).toBe(false)
    expect(body.providers).toHaveLength(9) // 含 strata 档（本机但鉴权，实测无 key 回 401）
    expect(body.limits).toMatchObject({ prompt_chars: 8000, timeout_max: 600 })
  })

  it('POST /studio/llm/config：越界夹区间 + 未知键显式拒', async () => {
    const clamped = await inject('POST', '/studio/llm/config', { temperature: 99 })
    expect(clamped.statusCode).toBe(200)
    expect(clamped.json().config.temperature).toBe(2)
    const unknown = await inject('POST', '/studio/llm/config', { evil: 1 })
    expect(unknown.statusCode).toBe(400)
    expect(unknown.json()).toEqual({
      success: false, code: 'llm_config_field_unknown', error: '不支持的配置项：evil',
    })
  })

  it('POST /studio/llm/test：没密钥 → 409 llm_key_missing（不发网络请求）', async () => {
    const res = await inject('POST', '/studio/llm/test', {})
    expect(res.statusCode).toBe(409)
    expect(res.json()).toEqual({
      success: false, code: 'llm_key_missing',
      error: '未配置 LLM 密钥：设置 → 模型（LLM）里填接口地址与密钥',
    })
  })

  it('POST /studio/llm/stream：任务不认识与没密钥都在开流之前给错误码', async () => {
    const bogus = await inject('POST', '/studio/llm/stream', { task: 'bogus' })
    expect(bogus.statusCode).toBe(400)
    expect(bogus.json().code).toBe('llm_task_unknown')
    const noKey = await inject('POST', '/studio/llm/stream', { task: 'chat', prompt: 'x' })
    expect(noKey.statusCode).toBe(409)
    expect(noKey.json().code).toBe('llm_key_missing')
  })

  it('POST /studio/llm/storyboard：空 prompt 400 与没密钥 409 都在开火之前给码（与工具同构）', async () => {
    const noPrompt = await inject('POST', '/studio/llm/storyboard', {})
    expect(noPrompt.statusCode).toBe(400)
    expect(noPrompt.json().code).toBe('llm_prompt_missing')
    const noKey = await inject('POST', '/studio/llm/storyboard', { prompt: '一只猫走过站台' })
    expect(noKey.statusCode).toBe(409)
    expect(noKey.json().code).toBe('llm_key_missing')
  })

  it('POST /studio/llm/reverse：密钥闸在素材解析之前（没密钥连旁车缓存都不给吃）', async () => {
    const res = await inject('POST', '/studio/llm/reverse', { id: 'bogus' })
    expect(res.statusCode).toBe(409)
    expect(res.json().code).toBe('llm_key_missing')
  })

  it('caps.features.llm 接上配置：本机档一配就绪就 true', async () => {
    const before = await inject('GET', '/studio/caps')
    expect(before.json().features.llm).toBe(false)
    await inject('POST', '/studio/llm/config', { provider: 'lmstudio', base_url: 'http://127.0.0.1:1234/v1' })
    const after = await inject('GET', '/studio/caps')
    expect(after.json().features.llm).toBe(true)
  })

  // ---------------- 批 5b：模型取件 hub ----------------

  it('GET /studio/models/hub/state：默认设置 + 双源 + 空快照', async () => {
    const res = await inject('GET', '/studio/models/hub/state')
    expect(res.statusCode).toBe(200)
    const body = res.json()
    expect(body.success).toBe(true)
    expect(body.model_root).toBe(paths.modelRoot())
    expect(body.sources).toEqual(['modelscope', 'huggingface'])
    expect(body.settings.hf_token).toBe('') // token 只进不出
    expect(body.settings.hf_token_set).toBe(false)
    expect(body.active).toBeNull()
    expect(body.queue).toEqual([])
    expect(body.history).toEqual([])
  })

  it('POST hub/settings：未知源回落默认、超时钳到 ≥10（coerce 语义，不报错）', async () => {
    const res = await inject('POST', '/studio/models/hub/settings', { source: 'bogus', hf_endpoint: 'ftp://x', timeout_total: 3 })
    expect(res.statusCode).toBe(200)
    const body = res.json()
    expect(body.settings.source).toBe('modelscope')
    expect(body.settings.hf_endpoint).toBe('https://huggingface.co')
    expect(body.settings.timeout_total).toBe(10)
  })

  it('POST hub/start：清单外的条目显式拒（404 扁平，不打网络）', async () => {
    const lab = path.join(tmp, 'empty-lab')
    fs.mkdirSync(path.join(lab, 'src', 'neolab', 'core', 'catalog'), { recursive: true })
    fs.writeFileSync(path.join(lab, 'src', 'neolab', 'core', 'catalog', 'models.json'),
      JSON.stringify({ version: 1, items: [] }), 'utf8')
    process.env.NEO_ENGINE_LAB = lab
    paths.resetPathCache()
    const res = await inject('POST', '/studio/models/hub/start', { item_id: 'nope' })
    expect(res.statusCode).toBe(404)
    expect(res.json()).toEqual({ success: false, code: 'item_not_found', error: '缺口清单里没有这一条：nope' })
  })

  it('POST hub/files：清单外的仓库不代为列取（403）', async () => {
    const res = await inject('POST', '/studio/models/hub/files', { repo: 'zzz/NotInCatalog' })
    expect(res.statusCode).toBe(403)
    expect(res.json().code).toBe('repo_not_allowed')
  })

  it('POST hub/pause / hub/cancel：没有进行中任务给 false，快照照回', async () => {
    const pause = await inject('POST', '/studio/models/hub/pause', {})
    expect(pause.json()).toMatchObject({ success: true, paused: false, active: null })
    const cancel = await inject('POST', '/studio/models/hub/cancel', {})
    expect(cancel.json()).toMatchObject({ success: true, cancelled: false })
  })

  // ---------------- 批 6：配对与闸门 ----------------

  it('authGateAllows：非 API 路径 / 回环 / token 逐字相等才放行', async () => {
    const { authGateAllows } = await import('../src/kernel/studio.ts')
    expect(authGateAllows('192.168.1.5', '/pair', '', 'tok')).toBe(true) // 非 API 路径
    expect(authGateAllows('192.168.1.5', '/', '', 'tok')).toBe(true)
    expect(authGateAllows('127.0.0.1', '/studio/info', '', 'tok')).toBe(true) // 回环放行
    expect(authGateAllows('::1', '/engine/health', '', 'tok')).toBe(true)
    expect(authGateAllows('::ffff:127.0.0.1', '/studio/info', '', 'tok')).toBe(true) // IPv4-mapped 回环
    expect(authGateAllows('192.168.1.5', '/studio/info', 'wrong', 'tok')).toBe(false)
    expect(authGateAllows('192.168.1.5', '/engine/health', '', 'tok')).toBe(false)
    expect(authGateAllows('192.168.1.5', '/studio/pair', 'tok', 'tok')).toBe(true)
  })

  it('GET /studio/pair：回环档数据（出码基址 + 长期直链 + 网卡顺序）', async () => {
    host!.studio.host = '127.0.0.1'
    host!.studio.port = 18999
    host!.studio.token = 'pairtest'
    const res = await inject('GET', '/studio/pair')
    expect(res.statusCode).toBe(200)
    expect(res.json()).toEqual({
      listen: 'loopback',
      lan_ip: '',
      lan_ips: [],
      loopback_url: 'http://127.0.0.1:18999/',
      pair_base: 'http://127.0.0.1:18999/pair',
      direct_url: 'http://127.0.0.1:18999/?neo_token=pairtest',
      ttl: 300,
      note: '局域网监听未开启：只有本机能访问',
    })
  })

  it('POST /studio/pair/token：回环监听显式拒（不退回 127.0.0.1 的假码）', async () => {
    host!.studio.host = '127.0.0.1'
    const res = await inject('POST', '/studio/pair/token', {})
    expect(res.statusCode).toBe(409)
    expect(res.json()).toEqual({
      error: {
        code: 'pair_listen_disabled',
        message: '局域网监听未开启：设置里把监听切成全部网卡并保存后重开服务',
      },
    })
  })

  it('GET /pair：验中一次性令牌才交长期 token；用过的码单独报', async () => {
    host!.studio.port = 18999
    host!.studio.token = 'longtoken'
    // 没带 token：403 落地页，错误码原样上屏
    const missing = await inject('GET', '/pair')
    expect(missing.statusCode).toBe(403)
    expect(String(missing.headers['content-type'])).toContain('text/html')
    expect(missing.headers['cache-control']).toBe('no-store')
    expect(missing.body).toContain('pair_token_missing')
    expect(missing.body).toContain('二维码已过期或链接无效')
    // 验中：200 + 跳转地址带长期 token
    const issued = host!.studio.pairing.issue()
    const ok = await inject('GET', `/pair?token=${String(issued.pair_token)}`)
    expect(ok.statusCode).toBe(200)
    expect(ok.body).toContain('配对成功')
    expect(ok.body).toContain('pair_ok')
    expect(ok.body).toContain('neo_token=longtoken')
    expect(ok.body).toContain('location.replace(')
    // 用过即作废：与「从来没这枚码」分开报
    const used = await inject('GET', `/pair?token=${String(issued.pair_token)}`)
    expect(used.statusCode).toBe(403)
    expect(used.body).toContain('pair_token_used')
  })

  // ---------------- 批 7：引擎口代理（假就绪句柄 + multipart 真跑） ----------------

  it('POST /engine/uploads：multipart 落盘 → asset_row 201；白名单外与非 multipart 显式拒', async () => {
    // 假就绪句柄：闸门放行（代理转发腿不在本判据里 —— 引擎口探针由 parity 台架对真引擎打）
    const { EngineHandle } = await import('../src/core/engine_link.ts')
    const handle = new EngineHandle()
    handle.state = 'ready'
    handle.base = 'http://127.0.0.1:1'
    host!.studio.engineHandle = handle

    const png = Buffer.from(
      'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
      'base64',
    )
    const multipart = (filename: string, data: Buffer, boundary: string): Buffer => Buffer.concat([
      Buffer.from(`--${boundary}\r\nContent-Disposition: form-data; name="file"; filename="${filename}"\r\nContent-Type: application/octet-stream\r\n\r\n`),
      data,
      Buffer.from(`\r\n--${boundary}--\r\n`),
    ])

    const uploaded = await host!.studio.http.app.inject({
      method: 'POST',
      url: '/engine/uploads',
      headers: { 'content-type': 'multipart/form-data; boundary=----test-boundary' },
      payload: multipart('ref_smoke.png', png, '----test-boundary'),
    })
    expect(uploaded.statusCode).toBe(201)
    const body = uploaded.json()
    expect(body.kind).toBe('image')
    expect(body.id).toMatch(/^input\/0001-/)
    expect(fs.existsSync(path.join(paths.inputRoot(), String(body.name)))).toBe(true)

    // 白名单外扩展名：显式拒（upload_type_unsupported）
    const evil = await host!.studio.http.app.inject({
      method: 'POST',
      url: '/engine/uploads',
      headers: { 'content-type': 'multipart/form-data; boundary=----test-boundary' },
      payload: multipart('evil.exe', Buffer.from('MZ\u0090\u0000'), '----test-boundary'),
    })
    expect(evil.statusCode).toBe(400)
    expect(evil.json().error.code).toBe('upload_type_unsupported')

    // 非 multipart 请求体：400 upload_body_invalid（参照栈这里掀桌 500 —— 死分支，parity 记账）
    const notMultipart = await inject('POST', '/engine/uploads', {})
    expect(notMultipart.statusCode).toBe(400)
    expect(notMultipart.json().error.code).toBe('upload_body_invalid')
  })

  it('POST /engine/image/generate：llm_window=auto 时提交前开窗、死引擎回执收账（不悬空）', async () => {
    // 假就绪句柄 + 死 base：开窗口走共享管理器（spies 拦真探测），转发失败没作业 id → release 收账。
    paths.saveConfig({ llm_window: 'auto' })
    const { EngineHandle } = await import('../src/core/engine_link.ts')
    const handle = new EngineHandle()
    handle.state = 'ready'
    handle.base = 'http://127.0.0.1:1'
    host!.studio.engineHandle = handle
    const openSpy = vi.spyOn(llmWindow.sharedManager, 'open').mockResolvedValue({} as llmWindow.WindowRecord)
    const releaseSpy = vi.spyOn(llmWindow.sharedManager, 'release').mockResolvedValue(null)
    try {
      const res = await inject('POST', '/engine/image/generate', {})
      expect(openSpy).toHaveBeenCalledWith(expect.objectContaining({ mode: 'auto' }))
      expect(releaseSpy).toHaveBeenCalled()
      expect(res.statusCode).toBe(503)
      expect(res.json().error.code).toBe('engine_unavailable')
    } finally {
      vi.restoreAllMocks()
    }
  })

  it('词库五连：存（201）→ 列 → 读 → 行分页 → 删；无封面 404', async () => {
    const saved = await inject('POST', '/studio/prompts/save', { name: '测试', text: '内容' })
    expect(saved.statusCode).toBe(201)
    expect(saved.json()).toMatchObject({ success: true, name: '测试', source: 'custom', renamed: false })

    const list = await inject('POST', '/studio/prompts/list', {})
    expect(list.json().prompts).toHaveLength(1)
    expect(list.json().counts).toEqual({ image: 1, video: 0 })

    const loaded = await inject('POST', '/studio/prompts/load', { name: '测试' })
    expect(loaded.json()).toMatchObject({ success: true, name: '测试', text: '内容', source: 'custom' })

    const lines = await inject('POST', '/studio/prompts/lines', { name: '测试' })
    expect(lines.json()).toMatchObject({ total: 1, texts: ['内容'] })

    const cover = await inject('GET', '/studio/prompts/cover?name=测试')
    expect(cover.statusCode).toBe(404)
    expect(cover.json().code).toBe('prompts_cover_missing')

    const removed = await inject('POST', '/studio/prompts/delete', { name: '测试' })
    expect(removed.json()).toMatchObject({ success: true, removed: ['txt'] })
  })
})