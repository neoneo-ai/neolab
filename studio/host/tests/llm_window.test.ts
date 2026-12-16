import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import { createServer, type Server } from 'node:http'
import type { AddressInfo } from 'node:net'
import * as lw from '../src/core/llm_window.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

/** 本地假控制口：不起公网，把探测 / 能力 / 缩卸全部真跑一遍（llm.test.ts 同纪律）。 */
interface FakeEndpoint {
  base: string
  close: () => Promise<void>
}

type Handler = (req: { url?: string; method?: string; headers: Record<string, unknown> }, res: import('node:http').ServerResponse) => void

async function startFake(handler: Handler): Promise<FakeEndpoint> {
  const server: Server = createServer((req, res) => {
    handler({ url: req.url, method: req.method, headers: req.headers as Record<string, unknown> }, res)
  })
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve))
  const port = (server.address() as AddressInfo).port
  return {
    base: `http://127.0.0.1:${port}`,
    close: () => new Promise<void>((resolve) => {
      server.closeAllConnections?.()
      server.close(() => resolve())
    }),
  }
}

function sendJson(res: import('node:http').ServerResponse, status: number, body: unknown): void {
  res.writeHead(status, { 'content-type': 'application/json' })
  res.end(JSON.stringify(body))
}

/** 按 method+pathname 分发的假服务：routes 的键是 `GET /metrics` 这种。 */
function routed(routes: Record<string, { status: number; body: unknown }>): Handler {
  return (req, res) => {
    const url = String(req.url ?? '')
    const pathname = url.includes('?') ? url.slice(0, url.indexOf('?')) : url
    const hit = routes[`${String(req.method ?? 'GET')} ${pathname}`]
    if (hit) sendJson(res, hit.status, hit.body)
    else sendJson(res, 404, { error: { message: `no route ${req.method} ${pathname}` } })
  }
}

const DEAD_BASE = 'http://127.0.0.1:1'

describe('llm_window（harness 适配器契约的产品层对应物）', () => {
  let env: EnvSnapshot
  let tmp: string
  const saved = { localAppData: process.env.LOCALAPPDATA, userProfile: process.env.USERPROFILE, path: process.env.PATH }

  beforeEach(() => {
    env = snapshotEnv()
    tmp = makeTmpDir('llmwin-')
    // findApiKey / findCli 的落点钉进临时目录：LOCALAPPDATA\Strata\launch 与 USERPROFILE 兜底位
    process.env.LOCALAPPDATA = tmp
    process.env.USERPROFILE = tmp
    process.env.PATH = tmp
    delete process.env.STRATA_API_KEY
  })

  afterEach(() => {
    restoreEnv(env)
    process.env.LOCALAPPDATA = saved.localAppData
    process.env.USERPROFILE = saved.userProfile
    process.env.PATH = saved.path
    rmTmp(tmp)
  })

  function writeLaunchJson(name: string, contents: string): void {
    const dir = path.join(tmp, 'Strata', 'launch')
    fs.mkdirSync(dir, { recursive: true })
    fs.writeFileSync(path.join(dir, name), contents, 'utf8')
  }

  // ---------------- httpJson ----------------

  it('httpJson：GET/POST、Bearer 头、传输失败折 [0]、非 JSON 折 raw', async () => {
    const seen: Array<{ url?: string; method?: string; auth?: string; ctype?: string; body?: string }> = []
    const fake = await startFake((req, res) => {
      seen.push({ url: req.url, method: req.method, auth: String(req.headers.authorization ?? ''),
        ctype: String(req.headers['content-type'] ?? ''), body: String((req as unknown as { body?: string }).body ?? '') })
      if (String(req.url ?? '') === '/empty') { res.writeHead(204); res.end(); return }
      if (String(req.url ?? '') === '/bad') { res.writeHead(200, { 'content-type': 'text/plain' }); res.end('<html>oops</html>'); return }
      sendJson(res, 200, { ok: true, method: req.method })
    })
    try {
      const [code1, body1] = await lw.httpJson(fake.base, '/probe', '', null, 5000)
      expect(code1).toBe(200)
      expect(body1).toMatchObject({ ok: true, method: 'GET' })
      expect(seen[0]?.auth).toBe('')

      const [code2, body2] = await lw.httpJson(fake.base, '/post', 'sk-x', { reserve_mib: 1 }, 5000)
      expect(code2).toBe(200)
      expect(seen[1]?.auth).toBe('Bearer sk-x')
      expect(seen[1]?.ctype).toContain('application/json')

      const [, body3] = await lw.httpJson(DEAD_BASE, '/x', '', null, 300)
      expect(body3).toMatchObject({ error: { message: expect.stringContaining(':') } })

      const [code4, body4] = await lw.httpJson(fake.base, '/bad', '', null, 5000)
      expect(code4).toBe(200)
      expect(String(body4.raw ?? '')).toContain('oops')

      const [code5] = await lw.httpJson(fake.base, '/empty', '', null, 5000)
      expect(code5).toBe(204)
    } finally {
      await fake.close()
    }
  })

  // ---------------- findApiKey ----------------

  it('findApiKey：cli > env > launch-json（port 匹配 + sk- 前缀，BOM 照吃）> none', () => {
    writeLaunchJson('match.json', '\uFEFF{"port": 8080, "api_key": "sk-strata-test"}')
    writeLaunchJson('mismatch.json', '{"port": 1234, "api_key": "sk-other-port"}')
    writeLaunchJson('noprefix.json', '{"port": 8080, "api_key": "no-prefix"}')
    writeLaunchJson('broken.json', '{not json')

    expect(lw.findApiKey('sk-cli', 'http://127.0.0.1:8080')).toEqual({ key: 'sk-cli', source: 'cli' })
    process.env.STRATA_API_KEY = 'sk-env'
    expect(lw.findApiKey('', 'http://127.0.0.1:8080')).toEqual({ key: 'sk-env', source: 'env' })
    delete process.env.STRATA_API_KEY
    expect(lw.findApiKey('', 'http://127.0.0.1:8080')).toEqual({ key: 'sk-strata-test', source: 'launch-json' })
    expect(lw.findApiKey('', 'http://127.0.0.1:9999')).toEqual({ key: '', source: 'none' })
    expect(lw.findApiKey('', 'http://127.0.0.1:8080/v1')).toEqual({ key: 'sk-strata-test', source: 'launch-json' })
  })

  it('findApiKey：launch 目录不在 = none（不抛）', () => {
    expect(lw.findApiKey('', 'http://127.0.0.1:8080')).toEqual({ key: '', source: 'none' })
  })

  // ---------------- detectProviders / resolveProvider ----------------

  it('auto 解析：strata 200/401 都算在；多家同响显式歧义；全不应显式不可用', async () => {
    const strataOk = await startFake(routed({ 'GET /metrics': { status: 200, body: { engine: {}, live: {} } } }))
    const strata401 = await startFake(routed({ 'GET /metrics': { status: 401, body: { error: { message: 'auth' } } } }))
    const ollamaUp = await startFake(routed({ 'GET /api/tags': { status: 200, body: { models: [] } } }))
    try {
      const found = await lw.detectProviders({ strata: strataOk.base, lmstudio: DEAD_BASE, ollama: DEAD_BASE })
      expect(found.map(([n]) => n)).toEqual(['strata'])
      const fourOhOne = await lw.detectProviders({ strata: strata401.base, lmstudio: DEAD_BASE, ollama: DEAD_BASE })
      expect(fourOhOne.map(([n]) => n)).toEqual(['strata'])

      const solo = await lw.resolveProvider('auto', { bases: { strata: strataOk.base, lmstudio: DEAD_BASE, ollama: DEAD_BASE } })
      expect(solo?.name).toBe('strata')

      await expect(lw.resolveProvider('auto', { bases: { strata: strataOk.base, lmstudio: DEAD_BASE, ollama: ollamaUp.base } }))
        .rejects.toMatchObject({ code: lw.CODE_PROVIDER_AMBIGUOUS })
    } finally {
      await Promise.all([strataOk.close(), strata401.close(), ollamaUp.close()])
    }
  })

  it('auto 歧义 / 不可用 / none / 坏名都是显式码', async () => {
    const strataUp = await startFake(routed({ 'GET /metrics': { status: 200, body: {} } }))
    const ollamaUp = await startFake(routed({ 'GET /api/tags': { status: 200, body: { models: [] } } }))
    try {
      const bases = { strata: strataUp.base, lmstudio: DEAD_BASE, ollama: ollamaUp.base }
      await expect(lw.resolveProvider('auto', { bases })).rejects.toMatchObject({ code: lw.CODE_PROVIDER_AMBIGUOUS })
      await expect(lw.resolveProvider('auto', { bases: { strata: DEAD_BASE, lmstudio: DEAD_BASE, ollama: DEAD_BASE } }))
        .rejects.toMatchObject({ code: lw.CODE_PROVIDER_UNAVAILABLE })
      expect(await lw.resolveProvider('none', { bases })).toBeNull()
      await expect(lw.resolveProvider('bogus', { bases })).rejects.toMatchObject({ code: lw.CODE_BAD_PROVIDER })
      const named = await lw.resolveProvider('ollama', { bases })
      expect(named?.name).toBe('ollama')
    } finally {
      await Promise.all([strataUp.close(), ollamaUp.close()])
    }
  })

  // ---------------- StrataAdapter ----------------

  it('StrataAdapter：probe 状态映射 / 401 鉴权失败', async () => {
    const fake = await startFake(routed({
      'GET /metrics': {
        status: 200,
        body: { engine: { vram_free_mib: 700, expert_cache_mib: 12420, vram_elastic: 1 }, live: { state: 'idle' } },
      },
    }))
    try {
      const adapter = new lw.StrataAdapter(fake.base)
      const probe = await adapter.probe()
      expect(probe.up).toBe(true)
      expect(probe.authFailed).toBe(false)
      expect(probe.state).toMatchObject({ state: 'idle', vramFreeMib: 700, expertCacheMib: 12420, vramElastic: 1 })
      const watch = await adapter.watch()
      expect(watch).toMatchObject({ state: 'idle', vramFreeMib: 700, busy: false })
      expect(adapter.loadProactive).toBe(false)
    } finally {
      await fake.close()
    }
  })

  it('StrataAdapter：401 = up 但鉴权失败；watch 的 busy 态', async () => {
    const fake = await startFake(routed({
      'GET /metrics': { status: 401, body: { error: { message: 'auth' } } },
    }))
    try {
      const adapter = new lw.StrataAdapter(fake.base, 'sk-x')
      const probe = await adapter.probe()
      expect(probe.up).toBe(true)
      expect(probe.authFailed).toBe(true)
      expect(await adapter.keySource()).toBe('cli')
    } finally {
      await fake.close()
    }
    const busy = await startFake(routed({
      'GET /metrics': { status: 200, body: { engine: {}, live: { state: 'generating' } } },
    }))
    try {
      const watch = await new lw.StrataAdapter(busy.base, 'sk-x').watch()
      expect(watch.busy).toBe(true)
      expect(watch.state).toBe('generating')
    } finally {
      await busy.close()
    }
  })

  it('StrataAdapter：reserve 五态（ok / insufficient / deferred / unsupported / busy）', async () => {
    const ok = await startFake(routed({
      'POST /v1/vram': { status: 200, body: { status: 'ok', vram_free_mib: 20000 } },
    }))
    expect(await new lw.StrataAdapter(ok.base, 'sk-x').reserve(20000))
      .toMatchObject({ ok: true, status: 'ok', insufficient: false })
    await ok.close()

    const short = await startFake(routed({
      'POST /v1/vram': { status: 200, body: { status: 'ok', vram_free_mib: 500 } },
    }))
    expect(await new lw.StrataAdapter(short.base, 'sk-x').reserve(20000))
      .toMatchObject({ ok: false, status: 'insufficient', insufficient: true })
    await short.close()

    const deferred = await startFake(routed({
      'POST /v1/vram': { status: 200, body: { status: 'not loaded' } },
    }))
    const deferredAdapter = new lw.StrataAdapter(deferred.base, 'sk-x')
    expect(await deferredAdapter.reserve(20000)).toMatchObject({ ok: true, status: 'deferred' })
    expect(await deferredAdapter.reserveRelease()).toMatchObject({ ok: true, status: 'not loaded' })
    await deferred.close()

    const refused = await startFake((req, res) => {
      if (String(req.method ?? '') === 'POST') {
        sendJson(res, 400, { error: { message: 'VRAM needs an engine started with --vram-elastic (NVIDIA GPU, --serve)' } })
      } else {
        sendJson(res, 404, {})
      }
    })
    expect(await new lw.StrataAdapter(refused.base, 'sk-x').reserve(20000))
      .toMatchObject({ ok: false, status: 'unsupported' })
    const capsRefused = await new lw.StrataAdapter(refused.base, 'sk-x').capabilities()
    expect(capsRefused.reserve).toBe('unsupported')
    expect(capsRefused.note).toContain('vram-elastic')
    await refused.close()

    const busyFake = await startFake(routed({
      'POST /v1/vram': { status: 409, body: { error: { message: 'model_busy' } } },
    }))
    expect(await new lw.StrataAdapter(busyFake.base, 'sk-x').reserve(20000))
      .toMatchObject({ ok: false, status: 'busy' })
    await busyFake.close()
  })

  it('StrataAdapter：capabilities 三态（supported / unknown / unsupported）与 unload 忙', async () => {
    const supported = await startFake(routed({
      'POST /v1/vram': { status: 200, body: { status: 'ok', vram_free_mib: 20000 } },
    }))
    const caps = await new lw.StrataAdapter(supported.base, 'sk-x').capabilities()
    expect(caps).toMatchObject({ unload: true, loadProactive: false, reserve: 'supported', watch: true })
    await supported.close()

    const notLoaded = await startFake(routed({
      'POST /v1/vram': { status: 200, body: { status: 'not loaded' } },
    }))
    const caps2 = await new lw.StrataAdapter(notLoaded.base, 'sk-x').capabilities()
    expect(caps2.reserve).toBe('unknown')
    await notLoaded.close()

    const unloadFake = await startFake((req, res) => {
      const url = String(req.url ?? '')
      if (url.startsWith('/unload')) sendJson(res, 409, { status: 'busy' })
      else sendJson(res, 404, {})
    })
    const adapter = new lw.StrataAdapter(unloadFake.base, 'sk-x')
    const unload = await adapter.unload()
    expect(unload).toMatchObject({ ok: false, status: 'busy', code: 409 })
    await unloadFake.close()
  })

  // ---------------- 窗口管理器（注入假适配器，不起服务） ----------------

  function fakeAdapter(name: lw.ProviderName, over: Partial<Record<string, unknown>> = {}): lw.LlmAdapter & { calls: string[] } {
    const calls: string[] = []
    const adapter = {
      name,
      loadProactive: false,
      autoLoadNote: 'fake auto-loads',
      probe: async () => {
        calls.push('probe')
        return { up: true, code: 200, authFailed: false, error: '', state: { expertCacheMib: 12000 } }
      },
      unload: async () => { calls.push('unload'); return { ok: true, status: 'unloaded', code: 200, body: {} } },
      load: async () => { calls.push('load'); return { ok: true, status: 'loaded', code: 0, body: {}, note: '' } },
      reserve: async () => {
        calls.push('reserve')
        return { ok: true, status: 'ok', code: 200,
          body: { status: 'ok', vram_free_mib: 20000, expert_cache_full_mib: 12000 }, insufficient: false }
      },
      reserveRelease: async () => {
        calls.push('reserveRelease')
        return { ok: true, status: 'ok', code: 200, body: { status: 'ok', expert_cache_mib: 12000, vram_free_mib: 700 } }
      },
      capabilities: async () => {
        calls.push('capabilities')
        return { unload: true, loadProactive: false, reserve: 'supported', watch: true, note: 'fake' }
      },
      watch: async () => { calls.push('watch'); return { state: 'idle', vramFreeMib: null, onCard: false, busy: false } },
      ...(over as Record<string, unknown>),
      calls,
    }
    return adapter as lw.LlmAdapter & { calls: string[] }
  }

  it('auto 缺省全卸载：probe → capabilities → unload，终态后恢复（无主动载回 = 记 note）', async () => {
    const adapter = fakeAdapter('strata')
    const mgr = new lw.LlmWindowManager()
    const rec = await mgr.open({ mode: 'auto', adapter, jobId: 'job-a' })
    expect(rec.modeUsed).toBe('unload')
    expect(adapter.calls).toEqual(['probe', 'capabilities', 'unload'])
    expect(rec.stateBefore).toMatchObject({ expertCacheMib: 12000 })
    expect(mgr.state).toMatchObject({ inFlight: 1, open: true, provider: 'strata', modeUsed: 'unload' })

    const report = await mgr.noteSnapshots({ id: 'job-a', status: 'succeeded' })
    expect(report?.mode).toBe('unload')
    expect(report?.ok).toBe(true)
    expect(String(report?.detail.skipped ?? '')).toContain('fake auto-loads')
    expect(mgr.state.inFlight).toBe(0)
    expect(mgr.state.open).toBe(false)
    expect(mgr.lastRestore).toBe(report)
  })

  it('loadProactive 档：终态后主动载回', async () => {
    const adapter = fakeAdapter('lmstudio', { loadProactive: true })
    const mgr = new lw.LlmWindowManager()
    await mgr.open({ mode: 'unload', adapter, jobId: 'j' })
    expect(adapter.calls).toContain('unload')
    const report = await mgr.noteSnapshots({ id: 'j', status: 'failed' })
    expect(report?.ok).toBe(true)
    expect(adapter.calls).toContain('load')
  })

  it('并发作业共用一个窗口：计数归零才恢复，只触发一次', async () => {
    const adapter = fakeAdapter('strata')
    const mgr = new lw.LlmWindowManager()
    await mgr.open({ mode: 'unload', adapter, jobId: 'a' })
    const joined = await mgr.open({ mode: 'unload', adapter, jobId: 'b' })
    expect(joined.provider).toBe('strata')
    expect(mgr.state.inFlight).toBe(2)
    expect(adapter.calls.filter((c) => c === 'probe')).toHaveLength(1)
    expect(mgr.state.jobs).toEqual(['a', 'b'])

    expect(await mgr.noteSnapshots({ id: 'a', status: 'succeeded' })).toBeNull()
    expect(mgr.state.inFlight).toBe(1)
    expect(mgr.state.open).toBe(true)
    const report = await mgr.noteSnapshots({ id: 'b', status: 'cancelled' })
    expect(report).not.toBeNull()
    expect(mgr.state.inFlight).toBe(0)
  })

  it('jobs 列表形状进账（面板轮询那一发）；没追踪的 id 不进账', async () => {
    const adapter = fakeAdapter('strata')
    const mgr = new lw.LlmWindowManager()
    await mgr.open({ mode: 'unload', adapter, jobId: 'a' })
    expect(await mgr.noteSnapshots({ id: 'other', status: 'succeeded' })).toBeNull()
    const report = await mgr.noteSnapshots({ jobs: [{ id: 'x', status: 'queued' }, { id: 'a', status: 'succeeded' }] })
    expect(report?.mode).toBe('unload')
  })

  it('track()：open 之后拿到作业 id 才绑（异步 submit 语义）', async () => {
    const adapter = fakeAdapter('strata')
    const mgr = new lw.LlmWindowManager()
    await mgr.open({ mode: 'unload', adapter })
    expect(mgr.track('late')).toBe(true)
    expect(mgr.state.jobs).toEqual(['late'])
    expect(await mgr.noteSnapshots({ id: 'late', status: 'succeeded' })).not.toBeNull()
    expect(mgr.track('nobody')).toBe(false) // 窗口已恢复
  })

  it('release()：转发失败拿不到作业 id 时手动收账，不留窗悬空', async () => {
    const adapter = fakeAdapter('strata')
    const mgr = new lw.LlmWindowManager()
    await mgr.open({ mode: 'unload', adapter })
    const report = await mgr.release()
    expect(report?.mode).toBe('unload')
    expect(mgr.state.open).toBe(false)
  })

  it('elastic 全程：缩窗 → 终态收回；cache 填回 ≥60% 才算恢复成功', async () => {
    const adapter = fakeAdapter('strata')
    const mgr = new lw.LlmWindowManager()
    const rec = await mgr.open({ mode: 'elastic', adapter, jobId: 'j', reserveMib: 12000 })
    expect(rec.modeUsed).toBe('elastic')
    expect(rec.reserveCall).toMatchObject({ result: 'ok', status: 200 })
    expect(rec.wantCacheMib).toBe(12000)
    expect(adapter.calls).toEqual(['probe', 'capabilities', 'reserve'])

    const report = await mgr.noteSnapshots({ id: 'j', status: 'succeeded' })
    expect(report?.mode).toBe('elastic')
    expect(report?.ok).toBe(true)
    expect(report?.detail).toMatchObject({ cacheGate: 'ok', cacheRefilled: true, expertCacheMibAfter: 12000 })
    expect(adapter.calls).toContain('reserveRelease')
  })

  it('elastic 恢复门：cache 没填回 ≥60% = 恢复失败（不静默）', async () => {
    const adapter = fakeAdapter('strata', {
      reserveRelease: async () => {
        return { ok: true, status: 'ok', code: 200, body: { status: 'ok', expert_cache_mib: 5000, vram_free_mib: 7000 } }
      },
    })
    const mgr = new lw.LlmWindowManager()
    await mgr.open({ mode: 'elastic', adapter, jobId: 'j' })
    const report = await mgr.noteSnapshots({ id: 'j', status: 'succeeded' })
    expect(report?.ok).toBe(false)
    expect(report?.detail).toMatchObject({ cacheGate: 'below-60%', cacheRefilled: false })
  })

  it('elastic 回落：引擎拒绝（400 = 未带 --vram-elastic 启动）→ 显式落码 + 全卸载', async () => {
    const adapter = fakeAdapter('strata', {
      reserve: async () => {
        return { ok: false, status: 'unsupported', code: 400,
          body: { error: { message: 'VRAM needs an engine started with --vram-elastic (NVIDIA GPU, --serve)' } },
          insufficient: false }
      },
    })
    const mgr = new lw.LlmWindowManager()
    const rec = await mgr.open({ mode: 'elastic', adapter, jobId: 'j' })
    expect(rec.modeUsed).toBe('unload')
    expect(rec.reserveFellBack).toBe(lw.CODE_RESERVE_UNSUPPORTED_FELL_BACK)
    expect(rec.modeNote).toContain(lw.CODE_RESERVE_UNSUPPORTED_FELL_BACK)
    expect(adapter.calls).toContain('unload')
  })

  it('elastic 回落：引擎地板不够（insufficient）→ 显式落码 + 全卸载', async () => {
    const adapter = fakeAdapter('strata', {
      reserve: async () => {
        return { ok: false, status: 'insufficient', code: 200,
          body: { status: 'ok', vram_free_mib: 500 }, insufficient: true }
      },
    })
    const mgr = new lw.LlmWindowManager()
    const rec = await mgr.open({ mode: 'elastic', adapter, jobId: 'j' })
    expect(rec.modeUsed).toBe('unload')
    expect(rec.reserveFellBack).toBe(lw.CODE_RESERVE_INSUFFICIENT_FELL_BACK)
    expect(adapter.calls).toContain('unload')
  })

  it('elastic deferred（开窗时模型未载）：预留顺延，恢复门 unavailable 不硬失败', async () => {
    const adapter = fakeAdapter('strata', {
      probe: async () => ({ up: true, code: 200, authFailed: false, error: '', state: {} }),
      reserve: async () => {
        return { ok: true, status: 'deferred', code: 200, body: { status: 'not loaded' }, insufficient: false }
      },
      reserveRelease: async () => {
        return { ok: true, status: 'not loaded', code: 200, body: { status: 'not loaded' } }
      },
    })
    const mgr = new lw.LlmWindowManager()
    const rec = await mgr.open({ mode: 'elastic', adapter, jobId: 'j' })
    expect(rec.modeUsed).toBe('elastic')
    const report = await mgr.noteSnapshots({ id: 'j', status: 'succeeded' })
    expect(report?.ok).toBe(true)
    expect(report?.detail).toMatchObject({ cacheGate: 'unavailable' })
  })

  it('off 档：不探不卸不缩，恢复记 skipped', async () => {
    const adapter = fakeAdapter('strata')
    const mgr = new lw.LlmWindowManager()
    const rec = await mgr.open({ mode: 'off', adapter, jobId: 'j' })
    expect(rec.modeUsed).toBe('off')
    expect(adapter.calls).toHaveLength(0)
    const report = await mgr.noteSnapshots({ id: 'j', status: 'succeeded' })
    expect(report?.ok).toBe(true)
    expect(String(report?.detail.skipped ?? '')).toContain('no restore step')
  })

  it('显式失败：坏 mode / 鉴权失败 / provider 不应都抛 LlmWindowError（code 上屏）', async () => {
    const mgr = new lw.LlmWindowManager()
    await expect(mgr.open({ mode: 'bogus', adapter: fakeAdapter('strata') }))
      .rejects.toMatchObject({ code: 'llm_window_mode_invalid' })

    const authed = fakeAdapter('strata', {
      probe: async () => ({ up: true, code: 401, authFailed: true, error: 'auth', state: null }),
    })
    await expect(mgr.open({ mode: 'auto', adapter: authed, jobId: 'j' }))
      .rejects.toMatchObject({ code: lw.CODE_AUTH_FAILED })

    const down = fakeAdapter('strata', {
      probe: async () => ({ up: false, code: 0, authFailed: false, error: 'transport', state: null }),
    })
    await expect(mgr.open({ mode: 'auto', adapter: down, jobId: 'j' }))
      .rejects.toMatchObject({ code: lw.CODE_PROVIDER_UNAVAILABLE })
    expect(mgr.state.open).toBe(false)
  })

  it('unload busy 重试到截止 = 显式 busy（不静默开不了窗）', async () => {
    let attempts = 0
    const adapter = fakeAdapter('strata', {
      unload: async () => {
        attempts += 1
        return { ok: false, status: 'busy', code: 409, body: { status: 'busy' } }
      },
    })
    const mgr = new lw.LlmWindowManager()
    await expect(mgr.open({ mode: 'unload', adapter, jobId: 'j', windowTimeoutMs: 100 }))
      .rejects.toMatchObject({ code: lw.CODE_BUSY })
    expect(attempts).toBeGreaterThanOrEqual(2)
  })

  it('恢复抛错也落明账（ok=false + 去处），窗口不卡死', async () => {
    const adapter = fakeAdapter('lmstudio', {
      loadProactive: true,
      load: async () => { throw new Error('lms load exploded') },
    })
    const mgr = new lw.LlmWindowManager()
    await mgr.open({ mode: 'unload', adapter, jobId: 'j' })
    const report = await mgr.noteSnapshots({ id: 'j', status: 'succeeded' })
    expect(report?.ok).toBe(false)
    expect(String(report?.detail.error ?? '')).toContain('exploded')
    expect(mgr.state.open).toBe(false)
    expect(mgr.lastRestore).toBe(report)
  })

  // ---------------- LM Studio / Ollama：CLI 腿（runner 注入） ----------------

  it('LM Studio：app-only 探测（:1234 不应但 lms 可用）→ up + serverUp false；卸载/载回按记录重放', async () => {
    const binDir = path.join(tmp, '.lmstudio', 'bin')
    fs.mkdirSync(binDir, { recursive: true })
    fs.writeFileSync(path.join(binDir, 'lms.exe'), '', 'utf8')
    const calls: string[][] = []
    const runner: lw.CliRunner = async (argv) => {
      calls.push([...argv])
      if (argv[1] === 'ps') return { returncode: 0, stdout: JSON.stringify([{ identifier: 'model-x' }]), stderr: '' }
      return { returncode: 0, stdout: '', stderr: '' }
    }
    const adapter = new lw.LmStudioAdapter(DEAD_BASE, runner)
    const probe = await adapter.probe()
    expect(probe.up).toBe(true)
    expect(probe.state).toMatchObject({ serverUp: false, lmsAvailable: true, loaded: ['model-x'] })

    const caps = await adapter.capabilities()
    expect(caps).toMatchObject({ unload: true, loadProactive: true, reserve: 'unsupported' })

    const unload = await adapter.unload()
    expect(unload.ok).toBe(true)
    expect(calls.some((c) => c[1] === 'unload' && c[2] === 'model-x')).toBe(true)

    const load = await adapter.load()
    expect(load).toMatchObject({ ok: true, status: 'loaded' })
    expect(calls.some((c) => c[1] === 'load' && c[2] === 'model-x')).toBe(true)
  })

  it('LM Studio：没记录时卸载走 --all；没记录时载回 = nothing_recorded', async () => {
    const binDir = path.join(tmp, '.lmstudio', 'bin')
    fs.mkdirSync(binDir, { recursive: true })
    fs.writeFileSync(path.join(binDir, 'lms.exe'), '', 'utf8')
    const calls: string[][] = []
    const runner: lw.CliRunner = async (argv) => {
      calls.push([...argv])
      if (argv[1] === 'ps') return { returncode: 0, stdout: '[]', stderr: '' }
      return { returncode: 0, stdout: '', stderr: '' }
    }
    const adapter = new lw.LmStudioAdapter(DEAD_BASE, runner)
    await adapter.probe()
    const unload = await adapter.unload()
    expect(unload).toMatchObject({ ok: true, status: 'unloaded' })
    expect(calls.some((c) => c[1] === 'unload' && c[2] === '--all')).toBe(true)
    const load = await adapter.load()
    expect(load).toMatchObject({ ok: true, status: 'nothing_recorded' })
  })

  it('LM Studio：CLI 不在（PATH 与兜底位都没有）→ probe 不应、capabilities 如实报', async () => {
    const runner: lw.CliRunner = async () => ({ returncode: 0, stdout: '[]', stderr: '' })
    const adapter = new lw.LmStudioAdapter(DEAD_BASE, runner)
    const probe = await adapter.probe()
    expect(probe.up).toBe(false)
    expect(probe.error).toContain('lms CLI not found')
    const caps = await adapter.capabilities()
    expect(caps).toMatchObject({ unload: false, loadProactive: false, reserve: 'unsupported' })
    expect(caps.note).toContain('lms CLI not found')
  })

  it('Ollama：probe /api/tags；卸载逐个 stop；载回 = 请求自动（不主动）', async () => {
    const exeDir = path.join(tmp, 'Programs', 'Ollama')
    fs.mkdirSync(exeDir, { recursive: true })
    fs.writeFileSync(path.join(exeDir, 'ollama.exe'), '', 'utf8')
    const fake = await startFake(routed({
      'GET /api/tags': { status: 200, body: { models: [] } },
      'GET /api/ps': { status: 200, body: { models: [{ name: 'llama-x' }, { name: 'qwen-y' }] } },
    }))
    const calls: string[][] = []
    const runner: lw.CliRunner = async (argv) => {
      calls.push([...argv])
      return { returncode: 0, stdout: '', stderr: '' }
    }
    try {
      const adapter = new lw.OllamaAdapter(fake.base, runner)
      const probe = await adapter.probe()
      expect(probe).toMatchObject({ up: true, code: 200 })
      expect(probe.state).toMatchObject({ serverUp: true })
      const unload = await adapter.unload()
      expect(unload).toMatchObject({ ok: true, status: 'unloaded' })
      expect(calls.map((c) => c.slice(1).join(' '))).toEqual(['stop llama-x', 'stop qwen-y'])
      const load = await adapter.load()
      expect(load).toMatchObject({ ok: true, status: 'auto_on_request' })
      expect(adapter.loadProactive).toBe(false)
      const caps = await adapter.capabilities()
      expect(caps).toMatchObject({ unload: true, loadProactive: false, reserve: 'unsupported', watch: true })
      const watch = await adapter.watch()
      expect(watch).toMatchObject({ state: 'loaded', onCard: true, busy: false })
    } finally {
      await fake.close()
    }
  })
})