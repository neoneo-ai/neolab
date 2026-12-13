/**
 * 路由判据（fastify.inject，不占端口）：阶段 0 已迁面的状态码 / 错误码 / 响应形状。
 * 环境隔离：数据目录与锚点都钉进临时目录，用例之间互不串味。
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import * as paths from '../src/core/paths.ts'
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

  it('/engine/* 闸门：阶段 0 一律 503 engine_unavailable，绝不答假的 ok', async () => {
    for (const [method, url] of [
      ['GET', '/engine/health'],
      ['GET', '/engine/manifest'],
      ['GET', '/engine/models'],
      ['GET', '/engine/jobs'],
      ['POST', '/engine/image/generate'],
      ['POST', '/engine/video/generate'],
      ['POST', '/engine/uploads'],
      ['GET', '/engine/files/x.png'],
    ] as Array<['GET' | 'POST', string]>) {
      const res = await inject(method, url, method === 'POST' ? {} : undefined)
      expect(res.statusCode, url).toBe(503)
      expect(res.json().error.code, url).toBe('engine_unavailable')
      expect(res.json().error.message, url).toBe('引擎未初始化')
    }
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
})