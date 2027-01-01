import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import * as paths from '../src/core/paths.ts'
import type { EngineModelEntry, EngineProvider } from '../src/core/engine_provider.ts'
import {
  LITE_KEYS, cacheCandidates, clearFamilyCache, failCode, familySummary,
  invalidateListing, listing, listingCached, metaFamily, rel, relUnder,
} from '../src/core/model_families.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

describe('model_families（参照实现 model_families.py 的判据镜像）', () => {
  let env: EnvSnapshot
  let tmp: string

  beforeEach(() => {
    env = snapshotEnv()
    tmp = makeTmpDir('families-')
    process.env.NEO_STUDIO_DATA = tmp
    process.env.NEO_MODEL_ROOT = path.join(tmp, 'models')
    process.env.NEO_STUDIO_INSTALL_DIR = path.join(tmp, 'install')
    process.env.NEO_ENGINE_LAB = path.join(tmp, 'lab')
    paths.resetPathCache()
    paths.ensureDirs()
  })

  afterEach(() => {
    restoreEnv(env)
    paths.resetPathCache()
    rmTmp(tmp)
  })

  it('rel：反斜杠归一、去 ./ 与首尾斜杠', () => {
    expect(rel('a\\b\\c.safetensors')).toBe('a/b/c.safetensors')
    expect(rel('./x/./y.bin')).toBe('x/y.bin')
    expect(rel('  /a/b/  ')).toBe('a/b')
    expect(rel(null)).toBe('')
  })

  it('metaFamily：占位值与带括号失败串一律收掉', () => {
    expect(metaFamily('qwen21')).toBe('qwen21')
    expect(metaFamily('n/a')).toBe('')
    expect(metaFamily('unsupported(family_unsupported)')).toBe('')
    expect(metaFamily('')).toBe('')
    expect(metaFamily(null)).toBe('')
    expect(metaFamily('x'.repeat(60))).toBe('x'.repeat(48))
  })

  it('failCode：unsupported(code) 里抽出 code，认得出家族给空串', () => {
    expect(failCode('unsupported(family_unsupported)')).toBe('family_unsupported')
    expect(failCode('unsupported()')).toBe('unsupported')
    expect(failCode('qwen21')).toBe('')
    expect(failCode('')).toBe('')
  })

  it('relUnder：根内给相对路径，根外退「类别目录/文件名」两级', () => {
    const root = path.join(tmp, 'models')
    expect(relUnder(root, path.join(root, 'diffusion_models', 'QwenImage2.1', 'a.safetensors')))
      .toBe('diffusion_models/QwenImage2.1/a.safetensors')
    // 根外路径：Windows 用盘符反斜杠、POSIX 用正斜杠 —— 同一口径（退两级「类别/文件名」）。
    const outside = process.platform === 'win32' ? 'E:\\elsewhere\\x\\b.safetensors' : '/elsewhere/x/b.safetensors'
    expect(relUnder(root, outside)).toBe('x/b.safetensors')
  })

  function fakeProvider(entries: EngineModelEntry[], families: string[]): EngineProvider {
    return {
      async models() { return entries },
      async manifest() { return { families: Object.fromEntries(families.map((f) => [f, {}])) } },
    }
  }

  it('listing：无引擎 = 空清单如实报，不假装有模型', async () => {
    const payload = await listing(null)
    expect(payload.success).toBe(true)
    expect(payload.engine_ready).toBe(false)
    expect(payload.models).toEqual([])
    expect(payload.families).toEqual([])
    expect(payload.total).toBe(0)
    expect(payload.main_count).toBe(0)
    expect(payload.identified).toBe(0)
    expect(payload.unrecognized).toBe(0)
  })

  it('listing：行形状逐键、排序元组、家族汇总与已验收计数', async () => {
    const api = fakeProvider([
      { path: path.join(tmp, 'models', 'qwen21', 'a.safetensors'), role: 'dit', size_gb: 12.5, engine_family: 'qwen21' },
      { path: path.join(tmp, 'models', 'qwen21', 'b.safetensors'), role: 'dit', size_gb: 8, engine_family: 'qwen21' },
      { path: path.join(tmp, 'models', 'lora', 'c.safetensors'), role: 'lora', size_gb: 0.2, engine_family: 'n/a' },
      { path: path.join(tmp, 'models', 'lora', 'd.safetensors'), role: 'lora', size_gb: 0.1, engine_family: 'unsupported(family_unsupported)' },
    ], ['qwen21'])
    const payload = await listing(api)
    expect(payload.engine_ready).toBe(true)
    expect(payload.total).toBe(4)
    const models = payload.models as Array<Record<string, unknown>>
    // 排序：家族升（qwen21 < 未分类）、角色升、体积降、名称升
    expect(models.map((m) => m.name)).toEqual(['a.safetensors', 'b.safetensors', 'c.safetensors', 'd.safetensors'])
    expect(models[0].family).toBe('qwen21')
    expect(models[2].family).toBe('未分类')
    expect(models[2].fail_code).toBe('')
    expect(models[3].fail_code).toBe('family_unsupported')
    expect(models[0].main).toBe(true)
    expect(models[0].supported).toBe(true)
    expect(models[2].supported).toBe(false) // n/a 不在 manifest 家族表
    // 行键集与参照实现一致
  expect(Object.keys(models[0])).toEqual([
    'name', 'path', 'rel', 'dir', 'role', 'quant', 'quant_form', 'vae_kind', 'adapter_variant',
    // mtime_ms 是 Node 侧加给清单层「按时间排」的字段（参照实现没有这一枚，记账差异）
    'size_gb', 'mtime_ms', 'engine_family', 'family', 'display', 'family_source', 'fail_code', 'tags', 'main', 'supported',
    ])
    expect(models[0].quant).toBe('plain') // 缺省码制
    expect(models[0].rel).toBe(path.join('qwen21', 'a.safetensors').replace(/\\/g, '/'))
    // 家族汇总：qwen21 两发已验收；未分类两发、失败码分列
    const families = payload.families as Array<Record<string, unknown>>
    const qwen = families.find((f) => f.family === 'qwen21')
    expect(qwen).toMatchObject({ count: 2, main_count: 2, supported: true, verified_count: 2 })
    expect(qwen!.size_gb).toBe(20.5)
    const unclassified = families.find((f) => f.family === '未分类')
    expect(unclassified).toMatchObject({ count: 2, verified_count: 0, supported: false })
    expect(unclassified!.fail_codes).toEqual({ 'family_unsupported': 1 })
    expect(payload.fail_codes).toEqual({ family_unsupported: 1 })
    expect(payload.roles).toEqual({ dit: 2, lora: 2 })
    expect(payload.identified).toBe(2)
    expect(payload.unrecognized).toBe(2)
  })

  it('listing lite：字段集 = LITE_KEYS，跳过汇总', async () => {
    const api = fakeProvider([
      { path: path.join(tmp, 'models', 'qwen21', 'a.safetensors'), role: 'dit', size_gb: 1, engine_family: 'qwen21' },
    ], ['qwen21'])
    const payload = await listing(api, true)
    const models = payload.models as Array<Record<string, unknown>>
    expect(Object.keys(models[0])).toEqual([...LITE_KEYS])
    expect('families' in payload).toBe(false)
    expect('roles' in payload).toBe(false)
  })

  it('listingCached：同键命中共享引用；invalidate 后重算', async () => {
    let calls = 0
    const api: EngineProvider = {
      async models() { calls += 1; return [] },
      async manifest() { return { families: {} } },
    }
    const first = await listingCached(api)
    const second = await listingCached(api)
    expect(calls).toBe(1) // TTL 内同键：第二次不再扫
    expect(second).toBe(first) // 共享引用
    invalidateListing()
    await listingCached(api)
    expect(calls).toBe(2)
  })

  it('clearFamilyCache：默认只清模型根前缀下的负判定，命名空间条目不动', () => {
    const cacheFile = paths.familyCachePath()
    fs.mkdirSync(path.dirname(cacheFile), { recursive: true })
    const modelRoot = paths.modelRoot()
    fs.writeFileSync(cacheFile, JSON.stringify({
      [`${modelRoot}/a.safetensors`]: 'unsupported(family_unsupported)',
      [`${modelRoot}/b.safetensors`]: 'qwen21',
      'te:xyz': 'unsupported(some)',
    }), 'utf8')

    const result = clearFamilyCache()
    expect(result.code).toBe('')
    expect(result.cleared).toBe(1) // 只清负判定
    expect(result.kept).toBe(2) // 正判定 + 命名空间
    const kept = JSON.parse(fs.readFileSync(cacheFile, 'utf8'))
    expect(Object.keys(kept).sort()).toEqual([`${modelRoot}/b.safetensors`, 'te:xyz'].sort())
  })

  it('clearFamilyCache：all_entries=true 连正判定一起清（命名空间仍不动）', () => {
    const cacheFile = paths.familyCachePath()
    fs.mkdirSync(path.dirname(cacheFile), { recursive: true })
    const modelRoot = paths.modelRoot()
    fs.writeFileSync(cacheFile, JSON.stringify({
      [`${modelRoot}/a.safetensors`]: 'qwen21',
      [`${modelRoot}/b.safetensors`]: 'unsupported(x)',
      'vae:q': 'vae',
    }), 'utf8')
    const result = clearFamilyCache(null, true)
    expect(result.cleared).toBe(2)
    expect(result.kept).toBe(1)
    expect(JSON.parse(fs.readFileSync(cacheFile, 'utf8'))).toEqual({ 'vae:q': 'vae' })
  })

  it('cacheCandidates：权威落点打头、按解析路径去重', () => {
    const cands = cacheCandidates()
    expect(cands[0]).toBe(path.resolve(paths.familyCachePath()))
    expect(new Set(cands.map((c) => c.toLowerCase())).size).toBe(cands.length)
    // 四个落点：数据根 cache（权威）、进程 CWD、安装目录、引擎仓库根下的 reports/
    // （CWD 那条跟着进程走，参照实现同口径 —— 只断言形状，不断言落点全在 tmp）
    expect(cands.some((c) => c.endsWith(path.join('reports', 'engine_model_families.json')))).toBe(true)
  })

  it('familySummary：排序键 (-main_count, -count, family) 与逐条 round 累加', () => {
    const rows = [
      { family: 'z', display: '', main: false, size_gb: 0.1, family_source: 'engine', supported: false, engine_family: 'z' },
      { family: 'z', display: '', main: false, size_gb: 0.2, family_source: 'engine', supported: false, engine_family: 'z' },
      { family: 'a', display: '', main: true, size_gb: 1, family_source: 'engine', supported: true, engine_family: 'a' },
    ]
    const out = familySummary(rows)
    expect(out.map((s) => s.family)).toEqual(['a', 'z'])
    expect(out[1].display).toBe('z') // display 空 → 落家族名
    expect(out[1].size_gb).toBe(0.3)
  })
})