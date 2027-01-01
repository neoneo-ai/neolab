/**
 * 能力开通状态面判据（P2）：只读聚合逐行钉死；假注入直打，无 GPU、无外网。
 *
 * 钉的事：
 * - 行形状与 tier / action 逐条断言；LLM 腿输出不含任何密钥位；
 * - 单腿探测失败 = 该行 state=broken 不炸聚合；
 * - 模型库计数与 /studio/models 同源；jump 深链全部可解析；
 * - start_batch 带 family 入队与 item_ids 逐字同账；解析为空显式 note。
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import * as paths from '../src/core/paths.ts'
import * as taskCenter from '../src/core/task_center.ts'
import * as modelFamilies from '../src/core/model_families.ts'
import * as hub from '../src/core/model_hub.ts'
import { buildFeatureRows, type FeatureRow } from '../src/core/features.ts'
import { __setHealthDeps } from '../src/core/providers/health.ts'
import { clearAdapterCache } from '../src/core/providers/registry.ts'
import { createStudioHost, type StudioHost } from '../src/app.ts'
import { resetProviderAdapters } from '../src/plugins/providers.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'
import type { StudioService } from '../src/kernel/studio.ts'

/** 设置页十档（settings-view.ts 的 SETTINGS_TABS）：jump 深链的 tab 段必须落在这份里。 */
const SETTINGS_TAB_IDS = new Set([
  'startup', 'pair', 'llm', 'providers', 'caps', 'dirs', 'agent', 'theme', 'lang', 'about',
])

function fakeSvc(over: Record<string, unknown> = {}): StudioService {
  return {
    config: { current: () => ({}) },
    engine: null,
    engineHandle: null,
    ext: null,
    ...over,
  } as unknown as StudioService
}

/** 全腿可用（neolab ok、tela / comfyui 探针 null）：行形状判据的确定基线。 */
function allHealthy(): void {
  __setHealthDeps({
    engine: () => ({ ready: true, unavailable: null }),
    probe: async () => null,
    telaServe: async () => ({ ok: true, running: false, ready: null, port: 0, started_at: 0 }),
    comfyProc: async () => ({ ok: true, running: false, ready: null, port: 0, started_at: 0 }),
    config: () => ({}),
  })
}

function writeLlmConfig(apiKey: string): void {
  fs.mkdirSync(paths.configsDir(), { recursive: true })
  fs.writeFileSync(path.join(paths.configsDir(), 'llm_config.json'), JSON.stringify({
    provider: 'deepseek', base_url: 'https://api.example.com/v1',
    api_key: apiKey, model: 'test-model',
  }), 'utf8')
}

function writeCatalog(items: Array<Record<string, unknown>>): void {
  fs.mkdirSync(path.join(process.env.NEO_ENGINE_LAB ?? '', 'src', 'neolab', 'core', 'catalog'), { recursive: true })
  fs.writeFileSync(
    path.join(process.env.NEO_ENGINE_LAB ?? '', 'src', 'neolab', 'core', 'catalog', 'models.json'),
    JSON.stringify({ version: 1, items, warnings: [] }),
    'utf8',
  )
}

function gapItem(id: string, family: string): Record<string, unknown> {
  return {
    id, family, role: 'dit', kind: 'main', group: 'core', required: true,
    category: 'diffusion_models', files: [`${id}.safetensors`], alt_files: [],
    size_gb: 1, vram_gb: 0, note: '',
    sources: [{ source: 'modelscope', repo: 'org/Repo', path: `x/${id}.safetensors`, size_bytes: 10 }],
  }
}

/** 取一行并断言在（find 的 undefined 不在判据里装看不见）。 */
function rowOf(rows: FeatureRow[], id: string): FeatureRow {
  const row = rows.find((candidate) => candidate.id === id)
  expect(row, `row ${id} missing`).toBeDefined()
  return row as FeatureRow
}

describe('features（能力开通状态面）', () => {
  let env: EnvSnapshot
  let tmp: string
  let lab: string

  beforeEach(() => {
    env = snapshotEnv()
    tmp = makeTmpDir('features-')
    process.env.NEO_STUDIO_DATA = tmp
    process.env.NEO_MODEL_ROOT = path.join(tmp, 'models')
    process.env.APPDATA = path.join(tmp, 'anchor')
    lab = path.join(tmp, 'lab')
    fs.mkdirSync(path.join(lab, 'src', 'neolab', 'core', 'catalog'), { recursive: true })
    process.env.NEO_ENGINE_LAB = lab
    paths.resetPathCache()
    paths.ensureDirs()
    taskCenter.resetWriteCache()
    resetProviderAdapters()
    clearAdapterCache()
    hub.resetHubState()
    allHealthy()
  })

  afterEach(() => {
    __setHealthDeps(null)
    hub.resetHubState()
    restoreEnv(env)
    paths.resetPathCache()
    rmTmp(tmp)
  })

  it('行形状与 tier 逐条：neolab=default，tela / comfyui / LLM=optional，扩展=experimental', async () => {
    writeLlmConfig('sk-test-0123456789')
    const rows = await buildFeatureRows(fakeSvc())
    const byId = Object.fromEntries(rows.map((row) => [row.id, row]))
    expect(byId.neolab).toBeDefined()
    expect(byId.neolab.kind).toBe('provider')
    expect(byId.neolab.tier).toBe('default')
    expect(byId.neolab.state).toBe('ok')
    expect(byId.tela.tier).toBe('optional')
    expect(byId.comfyui.tier).toBe('optional')
    expect(byId.llm.kind).toBe('llm')
    expect(byId.llm.tier).toBe('optional')
    expect(byId.models.kind).toBe('models')
    expect(byId.models.tier).toBe('default')
    // 每行七枚键一枚不缺。
    for (const row of rows) {
      expect(Object.keys(row).sort()).toEqual(['action', 'detail', 'id', 'kind', 'label', 'state', 'tier'])
    }
  })

  it('LLM 腿：就绪 = ok，密钥只进不出（输出只掩码，无原文）', async () => {
    writeLlmConfig('sk-test-0123456789')
    const rows = await buildFeatureRows(fakeSvc())
    const llmRow = rowOf(rows, 'llm')
    expect(llmRow.state).toBe('ok')
    expect(llmRow.detail).not.toContain('0123456789')
    expect(llmRow.detail).toContain('sk-…6789')
    expect(llmRow.action).toMatchObject({ kind: 'jump', href: '#/settings?tab=llm' })
  })

  it('LLM 腿：无密钥 = missing（不静默装就绪）', async () => {
    const rows = await buildFeatureRows(fakeSvc())
    const llmRow = rowOf(rows, 'llm')
    expect(llmRow.state).toBe('missing')
  })

  it('单腿探测失败 = 该行 state=broken，不炸聚合', async () => {
    __setHealthDeps({
      engine: () => ({ ready: false, unavailable: { code: 'engine_import_failed', message: 'boom' } }),
      probe: async () => null,
      telaServe: async () => ({ ok: true, running: false, ready: null, port: 0, started_at: 0 }),
      comfyProc: async () => ({ ok: true, running: false, ready: null, port: 0, started_at: 0 }),
      config: () => ({}),
    })
    const rows = await buildFeatureRows(fakeSvc())
    const neolab = rowOf(rows, 'neolab')
    expect(neolab.state).toBe('broken')
    expect(neolab.detail).toContain('engine_import_failed')
    // 聚合不炸：其余行照旧在。
    expect(rows.some((row) => row.id === 'llm')).toBe(true)
    expect(rows.some((row) => row.id === 'models')).toBe(true)
    expect(rows.some((row) => row.id === 'tela')).toBe(true)
  })

  it('扩展行：错误账原样透出（loaded + errors = broken，detail 不粉饰）', async () => {
    const svc = fakeSvc({
      ext: {
        list: () => ({
          extensions: [{
            id: 'demo', name: 'Demo', loaded: true,
            tools: 1, pages: 0, canvas: 0, static: [], errors: ['boom'],
          }],
          errors: [{ id: 'bad', dir: '/x', error: 'manifest.json missing' }],
        }),
      },
    })
    const rows = await buildFeatureRows(svc)
    const ext = rowOf(rows, 'ext:demo')
    expect(ext.kind).toBe('ext')
    expect(ext.tier).toBe('experimental')
    expect(ext.state).toBe('broken')
    expect(ext.detail).toBe('boom')
    const scanErr = rowOf(rows, 'ext:bad')
    expect(scanErr.state).toBe('broken')
    expect(scanErr.detail).toBe('manifest.json missing')
  })

  it('模型库计数与 /studio/models 同源（同一份 listingCached）', async () => {
    const listing = (await modelFamilies.listingCached(null, false)) as Record<string, unknown>
    const rows = await buildFeatureRows(fakeSvc())
    const models = rowOf(rows, 'models')
    expect(models.detail).toBe(
      `认出 ${Number(listing.identified ?? 0)} · 未分类 ${Number(listing.unrecognized ?? 0)} · 共 ${Number(listing.total ?? 0)}`,
    )
    expect(models.state).toBe('unknown')
    expect(models.action).toMatchObject({ kind: 'jump', href: '#/models' })
  })

  it('模型家族缺件行摆「补缺」钮（fetch_family，与取件同一条路）', async () => {
    writeCatalog([gapItem('qwen-dit', 'qwen21')])
    const rows = await buildFeatureRows(fakeSvc())
    const fam = rowOf(rows, 'family:qwen21')
    expect(fam.kind).toBe('family')
    expect(fam.tier).toBe('default')
    expect(fam.state).toBe('missing')
    expect(fam.detail).toContain('缺 1 项')
    expect(fam.action).toMatchObject({ kind: 'fetch_family', family: 'qwen21' })
  })

  it('jump 深链全部可解析：tab 段落认 settings 十档，其余只认 #/models', async () => {
    writeLlmConfig('sk-test-0123456789')
    writeCatalog([gapItem('qwen-dit', 'qwen21')])
    const rows = await buildFeatureRows(fakeSvc())
    for (const row of rows) {
      if (row.action === null || row.action.kind !== 'jump') continue
      const href = row.action.href
      const matched = /^#\/settings\?tab=(.+)$/.exec(href)
      if (matched !== null) {
        expect(SETTINGS_TAB_IDS.has(matched[1])).toBe(true)
      } else {
        expect(href).toBe('#/models')
      }
    }
  })

  it('start_batch 带 family 入队与 item_ids 逐字同账；解析为空显式 note', async () => {
    writeCatalog([gapItem('qwen-dit', 'qwen21')])
    // 落点先造好：startBatch 走「本机已有」分支，判据不联网。
    const dest = hub.targetFor('diffusion_models', 'qwen-dit.safetensors')
    fs.mkdirSync(path.dirname(dest), { recursive: true })
    fs.writeFileSync(dest, 'x', 'utf8')
    const host: StudioHost = await createStudioHost({})
    try {
      const app = host.studio.http.app
      // 取出来调会丢 this（fastify inject 内部读 this.ready）：经闭包保持方法调用。
      const inject = (o: Record<string, unknown>): Promise<{ statusCode: number; body: string }> =>
        (app.inject as (x: Record<string, unknown>) => Promise<{ statusCode: number; body: string }>)(o)
      const byFamily = await inject({
        method: 'POST', url: '/studio/models/hub/start_batch',
        payload: JSON.stringify({ family: 'qwen21' }),
        headers: { 'content-type': 'application/json' },
      })
      expect(byFamily.statusCode).toBe(202)
      hub.resetHubState()
      const byIds = await inject({
        method: 'POST', url: '/studio/models/hub/start_batch',
        payload: JSON.stringify({ item_ids: ['qwen-dit'] }),
        headers: { 'content-type': 'application/json' },
      })
      expect(byIds.statusCode).toBe(202)
      const famBody = JSON.parse(byFamily.body) as { history: Array<Record<string, unknown>> }
      const idsBody = JSON.parse(byIds.body) as { history: Array<Record<string, unknown>> }
      const ledger = (snap: { history: Array<Record<string, unknown>> }): Array<Array<unknown>> =>
        snap.history.map((row) => [row.item_id, row.rel, row.size])
      expect(ledger(famBody)).toEqual(ledger(idsBody))
      expect(ledger(famBody).length).toBe(1)
      expect(ledger(famBody)[0]?.[0]).toBe('qwen-dit')

      // 解析为空（认不出的家族）：显式 note，不静默。
      const empty = await inject({
        method: 'POST', url: '/studio/models/hub/start_batch',
        payload: JSON.stringify({ family: 'nope' }),
        headers: { 'content-type': 'application/json' },
      })
      expect(empty.statusCode).toBe(200)
      const emptyBody = JSON.parse(empty.body) as { success: boolean; fetched: string[]; note: string }
      expect(emptyBody.success).toBe(true)
      expect(emptyBody.fetched).toEqual([])
      expect(emptyBody.note).toBe('没有可入队的缺件（未给 item_ids / family，或该家族缺的条目都无精确源）')
    } finally {
      await host.close()
    }
  })
})