/**
 * 生成预设库判据（fastify.inject，不占端口）：CRUD 往返、形状门显式拒、上限拒、
 * verify 非法拒 / tuned 词表拒；fit verdict 四态走纯函数（读数注入，照 gpuReader 测试缝先例）。
 * 环境隔离：数据目录钉临时目录，用例之间互不串味。
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import * as paths from '../src/core/paths.ts'
import { fitVerdict } from '../src/core/family_fit.ts'
import type { FamilyRamEstimate } from '../src/core/family_ram.ts'
import { createStudioHost, type StudioHost } from '../src/app.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

describe('生成预设库（gen_presets.json）', () => {
  let env: EnvSnapshot
  let tmp: string
  let host: StudioHost | null = null

  beforeEach(async () => {
    env = snapshotEnv()
    tmp = makeTmpDir('gen-presets-')
    process.env.NEO_STUDIO_DATA = tmp
    process.env.APPDATA = `${tmp}\\anchor`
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

  function inject(method: 'GET' | 'POST' | 'DELETE', url: string, payload?: unknown) {
    const opts = {
      method,
      url,
      ...(payload !== undefined
        ? { payload: payload as object, headers: { 'content-type': 'application/json' } }
        : {}),
    }
    return host!.studio.http.app.inject(opts)
  }

  const goodSeed = { family: 'qwen21', steps: 30, quant: 'int8', width: 1024, height: 1024 }

  it('GET 缺文件：空表', async () => {
    const res = await inject('GET', '/studio/gen/presets')
    expect(res.statusCode).toBe(200)
    expect(res.json()).toEqual({ presets: [] })
  })

  it('POST → GET → DELETE 往返；id 是 slug + 时间戳后缀', async () => {
    const post = await inject('POST', '/studio/gen/presets', {
      name: '夜间人像', page: 'image', seed: goodSeed, prompt: '  多行\n提示词  ',
    })
    expect(post.statusCode).toBe(200)
    const preset = post.json().preset
    expect(preset.id).toMatch(/^preset_[0-9a-z]+$/)
    expect(preset.page).toBe('image')
    expect(preset.seed.family).toBe('qwen21')
    expect(preset.seed.cfg).toBeUndefined()
    expect(preset.prompt).toBe('多行\n提示词') // 只剥首尾，不折行压平
    expect(preset.verify).toBeUndefined()

    const get = await inject('GET', '/studio/gen/presets')
    expect(get.json().presets).toHaveLength(1)
    expect(get.json().presets[0].id).toBe(preset.id)

    const del = await inject('DELETE', `/studio/gen/presets/${preset.id}`)
    expect(del.statusCode).toBe(200)
    expect(del.json()).toEqual({ success: true, ok: true })
    const after = await inject('GET', '/studio/gen/presets')
    expect(after.json().presets).toHaveLength(0)
  })

  it('越界显式拒：seed 超范围 / quant 认不出 / provider 认不出 / 空 seed / 落点页认不出 / 名字空', async () => {
    const cases: Array<[unknown, string]> = [
      [{ name: 'a', page: 'image', seed: { steps: 999 } }, 'preset_seed_invalid'],
      [{ name: 'a', page: 'image', seed: { quant: 'int9' } }, 'preset_seed_invalid'],
      [{ name: 'a', page: 'video', seed: { provider: 'nope' } }, 'preset_seed_invalid'],
      [{ name: 'a', page: 'image', seed: {} }, 'preset_seed_invalid'],
      [{ name: 'a', page: 'audio', seed: goodSeed }, 'preset_page_invalid'],
      [{ name: '', page: 'image', seed: goodSeed }, 'preset_name_required'],
    ]
    for (const [body, code] of cases) {
      const res = await inject('POST', '/studio/gen/presets', body)
      expect(res.statusCode, JSON.stringify(body)).toBe(400)
      expect(res.json().code, JSON.stringify(body)).toBe(code)
    }
    // 拒了的就是没落盘
    expect((await inject('GET', '/studio/gen/presets')).json().presets).toHaveLength(0)
  })

  it('provider 档随 seed 往返（外部提供方的预设钉得回提供方）', async () => {
    const post = await inject('POST', '/studio/gen/presets', {
      name: 'tela 出片', page: 'video',
      seed: { family: 'minimax_h3', provider: 'tela', steps: 20, width: 864, height: 480 },
    })
    expect(post.statusCode).toBe(200)
    expect(post.json().preset.seed.provider).toBe('tela')
    const get = await inject('GET', '/studio/gen/presets')
    expect(get.json().presets[0].seed.provider).toBe('tela')
  })

  it('two_pass 随 seed 往返（出片精修档钉得回；形状门与前端 GenParamSeed 逐字一致）', async () => {
    const post = await inject('POST', '/studio/gen/presets', {
      name: 'tp', page: 'video', seed: { family: 'qwen21', steps: 30, frames: 90, two_pass: true },
    })
    expect(post.statusCode).toBe(200)
    expect(post.json().preset.seed.two_pass).toBe(true)
    const get = await inject('GET', '/studio/gen/presets')
    expect(get.json().presets[0].seed.two_pass).toBe(true)
  })

  it('verify：合法收下（tuned 词表内）；mode / tuned key 非法整字段显式拒', async () => {
    const ok = await inject('POST', '/studio/gen/presets', {
      name: 'v', page: 'image', seed: goodSeed,
      verify: { mode: 'run', ok: true, ms: 1234, tuned: [{ key: 'quant', from: 'bf16', to: 'int8', reason: 'vram_oom' }] },
    })
    expect(ok.statusCode).toBe(200)
    expect(ok.json().preset.verify).toMatchObject({ mode: 'run', ok: true, ms: 1234 })

    const badMode = await inject('POST', '/studio/gen/presets', {
      name: 'v', page: 'image', seed: goodSeed, verify: { mode: 'guess', ok: true, ms: 1 },
    })
    expect(badMode.statusCode).toBe(400)
    expect(badMode.json().code).toBe('preset_verify_invalid')

    const badTuned = await inject('POST', '/studio/gen/presets', {
      name: 'v', page: 'image', seed: goodSeed,
      verify: { mode: 'load', ok: false, ms: 5, tuned: [{ key: 'steps', from: '1', to: '2' }] },
    })
    expect(badTuned.statusCode).toBe(400)
    expect(badTuned.json().code).toBe('preset_verify_invalid')
  })

  it('坏条目整条丢 + GET 不炸：文件里塞一条坏的', async () => {
    const post = await inject('POST', '/studio/gen/presets', { name: 'good', page: 'image', seed: goodSeed })
    expect(post.statusCode).toBe(200)
    const { presetFile } = await import('../src/core/gen_presets.ts')
    const { writeJsonAtomic } = await import('../src/core/fsutil.ts')
    writeJsonAtomic(presetFile(), {
      presets: [
        post.json().preset,
        { id: 'x', name: '坏条目', page: 'image', seed: { steps: 999 }, created_ms: 1 },
        'not-an-object',
      ],
    })
    const get = await inject('GET', '/studio/gen/presets')
    expect(get.json().presets).toHaveLength(1)
    expect(get.json().presets[0].name).toBe('good')
  })

  it('上限 50 条：满了显式 409，不静默丢最旧', async () => {
    for (let i = 0; i < 50; i += 1) {
      const res = await inject('POST', '/studio/gen/presets', { name: `p${i}`, page: 'image', seed: goodSeed })
      expect(res.statusCode).toBe(200)
    }
    const full = await inject('POST', '/studio/gen/presets', { name: 'overflow', page: 'image', seed: goodSeed })
    expect(full.statusCode).toBe(409)
    expect(full.json().code).toBe('preset_limit_reached')
    expect((await inject('GET', '/studio/gen/presets')).json().presets).toHaveLength(50)
  })

  it('DELETE 不存在：404 显式码', async () => {
    const res = await inject('DELETE', '/studio/gen/presets/nope_1')
    expect(res.statusCode).toBe(404)
    expect(res.json().code).toBe('preset_not_found')
  })

  it('GET /studio/models/fit：引擎没接 = unknown，source 明账', async () => {
    const res = await inject('GET', '/studio/models/fit?family=qwen21&quant=int8')
    expect(res.statusCode).toBe(200)
    const body = res.json()
    expect(body.verdict).toBe('unknown')
    expect(body.need_mib).toBeNull()
    expect(['nvml', 'nvidia-smi', 'unavailable']).toContain(body.source)
  })
})

describe('fit verdict（纯函数，读数注入）', () => {
  const est = (over: Partial<FamilyRamEstimate> = {}): FamilyRamEstimate => ({
    family: 'x', fileSumMib: 10000, ditMib: 8000, residentMib: 9000, floorMib: 12000,
    basis: 'test', ...over,
  })

  it('四态各一', () => {
    // 引擎没起 / 家族认不出
    expect(fitVerdict(null, 20000, 20000).verdict).toBe('unknown')
    // 读数读不出（显存 null）
    expect(fitVerdict(est(), null, 20000).verdict).toBe('unknown')
    // 池化不够：4000 + 2000 < 10000
    expect(fitVerdict(est(), 4000, 2000).verdict).toBe("won't_fit")
    // 池化够但驻留 > 显存空闲（9000 > 4000）→ 要卸内存 / 分页
    expect(fitVerdict(est(), 4000, 20000).verdict).toBe('may_run_slower')
    // 池化够且全进显存（20000 ≥ 9000）
    expect(fitVerdict(est(), 20000, 20000).verdict).toBe('fits')
  })

  it('fileSum 缺席回落 residentMib 当 need', () => {
    const noSum = est({ fileSumMib: null })
    expect(fitVerdict(noSum, 9500, 0).verdict).toBe('fits')
    expect(fitVerdict(noSum, 8000, 0).verdict).toBe("won't_fit")
  })
})