/**
 * provider / 引擎健康漂移账判据（P1）：假注入直打，无 GPU、无外网。
 *
 * 钉的事：
 * - 状态文件往返；映射表逐腿断言（含 unknown 不入账）；
 * - ok→broken 与 broken→ok 各记一条；同态不记；
 * - 范围判据：未配置的家零探测零入账零日志；配置前后巡检集合随之换；
 *   清配置 = 静默摘账（无变化行）；重配 = 新基线不报漂移；
 * - 冷启动无漂移；坏状态文件回落重建 + warn 一次；读侧分页 / 坏行 skipped；
 * - GET /studio/providers 重构后响应形状不变（既有消费位不红）。
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import * as paths from '../src/core/paths.ts'
import * as taskCenter from '../src/core/task_center.ts'
import * as diagLog from '../src/core/diag_log.ts'
import {
  activeLegs, changesPath, healthPath, mapComfyui, mapNeolab, mapTelaCli, mapTelaServe,
  readChanges, resetHealthWarned, sweepHealth, __setHealthDeps,
  type HealthDeps, type ProcStatusRead,
} from '../src/core/providers/health.ts'
import { clearAdapterCache } from '../src/core/providers/registry.ts'
import { createStudioHost, type StudioHost } from '../src/app.ts'
import { resetProviderAdapters } from '../src/plugins/providers.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'
import type { StudioService } from '../src/kernel/studio.ts'

/** 假服务缝：sweepHealth / probeLeg 只吃 config 与 engineHandle 两枚读位。 */
function fakeSvc(cfg: Record<string, unknown>): StudioService {
  return { config: { current: () => cfg }, engineHandle: null } as unknown as StudioService }

/** 假注入：缺省全可用（neolab ok、tela / comfyui 探针 null、管理腿未跑）。 */
function fakeDeps(over: Partial<HealthDeps>): HealthDeps {
  return {
    engine: () => ({ ready: true, unavailable: null }),
    probe: async () => null,
    telaServe: async () => ({ ok: true, running: false, ready: null, port: 0, started_at: 0 }) as ProcStatusRead,
    comfyProc: async () => ({ ok: true, running: false, ready: null, port: 0, started_at: 0 }) as ProcStatusRead,
    config: () => ({}),
    ...over,
  }
}

function readStored(): Record<string, { state: string }> {
  return JSON.parse(fs.readFileSync(healthPath(), 'utf8')) as Record<string, { state: string }>
}

describe('provider health（健康漂移账）', () => {
  let env: EnvSnapshot
  let tmp: string

  beforeEach(() => {
    env = snapshotEnv()
    tmp = makeTmpDir('provider-health-')
    process.env.NEO_STUDIO_DATA = tmp
    process.env.APPDATA = path.join(tmp, 'anchor')
    paths.resetPathCache()
    paths.ensureDirs()
    taskCenter.resetWriteCache()
    resetProviderAdapters()
    clearAdapterCache()
    resetHealthWarned()
    diagLog.resetDiagLog()
    __setHealthDeps(null)
  })

  afterEach(() => {
    __setHealthDeps(null)
    restoreEnv(env)
    paths.resetPathCache()
    rmTmp(tmp)
  })

  it('activeLegs：配置过 = 被选 —— 没配置的家不进巡检集', () => {
    expect(activeLegs({})).toEqual(['neolab'])
    expect(activeLegs({ tela_exe: 'x' })).toEqual(['neolab', 'tela'])
    expect(activeLegs({ tela_mode: 'serve' })).toEqual(['neolab', 'tela'])
    expect(activeLegs({ comfyui_base_url: 'http://127.0.0.1:9' })).toEqual(['neolab', 'comfyui'])
    expect(activeLegs({ comfyui_exe: 'x' })).toEqual(['neolab', 'comfyui'])
    expect(activeLegs({ tela_exe: 'x', comfyui_base_url: 'y' })).toEqual(['neolab', 'tela', 'comfyui'])
  })

  it('映射表逐腿：neolab ready→ok / unavailable 带码→broken / starting→unknown / 句柄缺→unknown', () => {
    expect(mapNeolab({ ready: true, unavailable: null }).state).toBe('ok')
    expect(mapNeolab({ ready: false, unavailable: { code: 'engine_import_failed', message: 'boom' } }).state).toBe('broken')
    expect(mapNeolab({ ready: false, unavailable: null }).state).toBe('unknown')
    expect(mapNeolab(null).state).toBe('unknown')
  })

  it('映射表逐腿：tela cli exe 缺→missing / 在→ok', () => {
    expect(mapTelaCli(null).state).toBe('ok')
    expect(mapTelaCli({ code: 'provider_unavailable', message: 'exe missing' }).state).toBe('missing')
  })

  it('映射表逐腿：tela serve proc 未跑→not_started / 跑了探败→broken / 就绪→ok / 读不出→unknown', () => {
    const running: ProcStatusRead = { ok: true, running: true, ready: true, port: 18890, started_at: 1 }
    expect(mapTelaServe(null, running).state).toBe('ok')
    expect(mapTelaServe({ code: 'provider_unavailable', message: 'not ready' }, running).state).toBe('broken')
    expect(mapTelaServe(null, { ok: true, running: false, ready: null, port: 0, started_at: 0 }).state).toBe('not_started')
    expect(mapTelaServe(null, null).state).toBe('unknown')
    expect(mapTelaServe(null, { ok: false, running: false, ready: null, port: 0, started_at: 0 }).state).toBe('unknown')
  })

  it('映射表逐腿：comfyui 200→ok / exe 未设且探不通→missing / proc 未跑→not_started / 应答报错→broken', () => {
    const running: ProcStatusRead = { ok: true, running: true, ready: true, port: 8188, started_at: 1 }
    const stopped: ProcStatusRead = { ok: true, running: false, ready: null, port: 8188, started_at: 0 }
    const unavail = { code: 'provider_unavailable', message: 'no answer' }
    expect(mapComfyui(true, null, running).state).toBe('ok')
    expect(mapComfyui(false, unavail, stopped).state).toBe('missing')
    expect(mapComfyui(true, unavail, stopped).state).toBe('not_started')
    expect(mapComfyui(true, unavail, running).state).toBe('broken')
    expect(mapComfyui(true, unavail, null).state).toBe('unknown')
  })

  it('sweepHealth：冷启动建基线不报漂移；ok→broken 与 broken→ok 各记一条；同态不记', async () => {
    __setHealthDeps(fakeDeps({ engine: () => ({ ready: true, unavailable: null }) }))
    const svc = fakeSvc({})
    expect(await sweepHealth(svc)).toEqual([])
    expect(readStored().neolab.state).toBe('ok')
    expect(readChanges(50).total).toBe(0)

    __setHealthDeps(fakeDeps({
      engine: () => ({ ready: false, unavailable: { code: 'engine_import_failed', message: 'boom' } }),
    }))
    const toBroken = await sweepHealth(svc)
    expect(toBroken.length).toBe(1)
    expect(toBroken[0]).toMatchObject({ leg: 'neolab', from: 'ok', to: 'broken', code: 'engine_import_failed' })
    expect(readChanges(50).total).toBe(1)
    expect(readStored().neolab.state).toBe('broken')

    expect(await sweepHealth(svc)).toEqual([])
    expect(readChanges(50).total).toBe(1)

    __setHealthDeps(fakeDeps({ engine: () => ({ ready: true, unavailable: null }) }))
    const recovered = await sweepHealth(svc)
    expect(recovered.length).toBe(1)
    expect(recovered[0]).toMatchObject({ leg: 'neolab', from: 'broken', to: 'ok' })
    expect(readChanges(50).total).toBe(2)
  })

  it('unknown 不入变化账也不覆盖上一已知态（防抖动刷屏）', async () => {
    __setHealthDeps(fakeDeps({ engine: () => ({ ready: true, unavailable: null }) }))
    const svc = fakeSvc({})
    await sweepHealth(svc)
    __setHealthDeps(fakeDeps({ engine: () => ({ ready: false, unavailable: null }) }))
    expect(await sweepHealth(svc)).toEqual([])
    expect(readStored().neolab.state).toBe('ok')
    __setHealthDeps(fakeDeps({ engine: () => ({ ready: true, unavailable: null }) }))
    expect(await sweepHealth(svc)).toEqual([])
    expect(readChanges(50).total).toBe(0)
  })

  it('范围判据：未配置的家零探测零入账零日志；配置后巡检集合随之换（新腿冷启动基线）', async () => {
    const probed: string[] = []
    __setHealthDeps(fakeDeps({
      probe: async (id) => { probed.push(String(id)); return null },
    }))
    const svc = fakeSvc({})
    await sweepHealth(svc)
    expect(probed).toEqual([])
    expect(Object.keys(readStored())).toEqual(['neolab'])

    __setHealthDeps(fakeDeps({
      probe: async (id) => { probed.push(String(id)); return null },
      config: () => ({ tela_exe: 'x' }),
    }))
    const changes = await sweepHealth(svc)
    expect(probed).toEqual(['tela'])
    expect(changes).toEqual([])
    expect(Object.keys(readStored()).sort()).toEqual(['neolab', 'tela'])
    expect(readChanges(50).total).toBe(0)
  })

  it('腿离开集合 = 静默摘账（无变化行）；重配 = 新基线不报漂移', async () => {
    __setHealthDeps(fakeDeps({ config: () => ({ tela_exe: 'x' }) }))
    const svc = fakeSvc({})
    await sweepHealth(svc)
    expect(Object.keys(readStored()).sort()).toEqual(['neolab', 'tela'])

    __setHealthDeps(fakeDeps({ config: () => ({}) }))
    expect(await sweepHealth(svc)).toEqual([])
    expect(Object.keys(readStored())).toEqual(['neolab'])

    __setHealthDeps(fakeDeps({ config: () => ({ tela_exe: 'x' }) }))
    expect(await sweepHealth(svc)).toEqual([])
    expect(readChanges(50).total).toBe(0)
    expect(Object.keys(readStored()).sort()).toEqual(['neolab', 'tela'])
  })

  it('坏状态文件回落重建 + warn 一次（不静默、不刷屏）', async () => {
    diagLog.resetDiagLog()
    fs.mkdirSync(path.dirname(healthPath()), { recursive: true })
    fs.writeFileSync(healthPath(), '{ not json', 'utf8')
    resetHealthWarned()
    __setHealthDeps(fakeDeps({}))
    const svc = fakeSvc({})
    expect(await sweepHealth(svc)).toEqual([])
    expect(readStored().neolab.state).toBe('ok')
    const warns = (): number => diagLog.logTail(20)
      .filter((line) => line.level === 'warn' && line.text.includes('provider_health.json')).length
    expect(warns()).toBe(1)
    await sweepHealth(svc)
    expect(warns()).toBe(1)
  })

  it('变化账读侧：新在前 + 分页 + 坏行跳过计 skipped（明账不静默）', () => {
    fs.mkdirSync(path.dirname(changesPath()), { recursive: true })
    const lines = [
      JSON.stringify({ ts: 't1', leg: 'neolab', from: 'ok', to: 'broken', code: 'a', message: 'm1' }),
      'not json',
      JSON.stringify({ ts: 't2', leg: 'neolab', from: 'broken', to: 'ok', code: '', message: '' }),
      '[1,2]',
    ]
    fs.writeFileSync(changesPath(), lines.join('\n'), 'utf8')
    const all = readChanges(50)
    expect(all.total).toBe(2)
    expect(all.skipped).toBe(2)
    expect(all.entries.map((entry) => entry.ts)).toEqual(['t2', 't1'])
    const page = readChanges(1, 1)
    expect(page.entries.map((entry) => entry.ts)).toEqual(['t1'])
    expect(page.limit).toBe(1)
    expect(page.offset).toBe(1)
  })

  it('GET /studio/providers 重构后响应形状不变（既有消费位不红）', async () => {
    const host: StudioHost = await createStudioHost({})
    try {
      const res = await (host.studio.http.app.inject as (o: Record<string, unknown>) =>
        Promise<{ statusCode: number; body: string }>)({ method: 'GET', url: '/studio/providers' })
      expect(res.statusCode).toBe(200)
      const body = JSON.parse(res.body) as {
        providers: Array<Record<string, unknown>>
        external_in_flight: boolean
        changes: unknown[]
      }
      expect(body.providers.length).toBe(3)
      expect(body.external_in_flight).toBe(false)
      expect(Array.isArray(body.changes)).toBe(true)
      const byId = Object.fromEntries(body.providers.map((row) => [String(row.id), row]))
      // 行形状键逐枚不变：available / detail / degraded / mode（+ comfyui/tela serve 的 proc 格）。
      expect(Object.keys(byId.neolab).sort()).toEqual(['available', 'degraded', 'detail', 'id', 'mode'])
      expect(byId.neolab.mode).toBe('neolab')
      expect(byId.neolab.available).toBe(false)
      expect(byId.tela.mode).toBe('cli')
      expect(byId.comfyui.mode).toBe('client')
      expect(byId.tela.degraded).toEqual(['metrics', 'provenance', 'determinism', 'session_ledger'])
      expect(byId.comfyui.degraded).toEqual(['metrics', 'provenance', 'determinism', 'session_ledger'])
    } finally {
      await host.close()
    }
  })
})