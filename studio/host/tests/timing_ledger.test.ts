import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import * as paths from '../src/core/paths.ts'
import {
  ledgerPath, metricsFor, phases, resetCache,
} from '../src/core/timing_ledger.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

describe('timing_ledger（参照实现 timing_ledger.py 的判据镜像）', () => {
  let env: EnvSnapshot
  let tmp: string

  beforeEach(() => {
    env = snapshotEnv()
    tmp = makeTmpDir('ledger-')
    process.env.NEO_STUDIO_DATA = tmp
    paths.resetPathCache()
    paths.ensureDirs()
    resetCache()
  })

  afterEach(() => {
    restoreEnv(env)
    paths.resetPathCache()
    resetCache()
    rmTmp(tmp)
  })

  function writeLedger(lines: string[]): void {
    fs.writeFileSync(ledgerPath(), lines.join('\n') + '\n', 'utf8')
    resetCache()
  }

  it('ledgerPath：默认落 <数据根>/output/timings.jsonl，NEO_TIMING_LOG 可钉', () => {
    expect(ledgerPath()).toBe(path.join(paths.outRoot(), 'timings.jsonl'))
    process.env.NEO_TIMING_LOG = path.join(tmp, 'custom.jsonl')
    expect(ledgerPath()).toBe(path.join(tmp, 'custom.jsonl'))
  })

  it('spans 路：四段墙钟按 spans 算，load.* 里 decode_load 归解码段', () => {
    writeLedger([
      JSON.stringify({
        job: 'j1',
        spans: [
          { name: 'load.dit', seconds: 1.5 },
          { name: 'load.condition', seconds: 0.5 },
          { name: 'load.decode_load', seconds: 0.25 },
          { name: 'condition', seconds: 2 },
          { name: 'sampling', seconds: 10 },
          { name: 'decode', seconds: 1 },
        ],
        mean_step_seconds: 0.5,
        peak_bytes: 12345678,
        wall_seconds: 15.25,
      }),
    ])
    const m = metricsFor('j1')
    expect(m).not.toBeNull()
    // load.* 除 load.decode_load：1.5 + 0.5
    expect(m!.load_seconds).toBe(2)
    expect(m!.phases).toEqual({ load: 2, condition: 2, sampling: 10, decode: 1.25 })
    expect(m!.mean_step_seconds).toBe(0.5)
    expect(m!.peak_bytes).toBe(12345678)
    expect(m!.wall_seconds).toBe(15.25)
    expect(m!.stage_seconds).toEqual({})
  })

  it('老行（无 spans）：退回 stage_seconds，denoiser_load 计装载、stepN 计采样', () => {
    writeLedger([
      JSON.stringify({
        job: 'j2',
        stage_seconds: {
          dit_load: 1, denoiser_load: 0.5, condition: 2,
          sampling: 5, step0: 1, step1: 1, decode_load: 0.5, decode: 1,
        },
      }),
    ])
    const m = metricsFor('j2')
    expect(m!.load_seconds).toBe(1.5) // dit_load + denoiser_load（condition 不在 LOAD_STAGES）
    expect(m!.phases).toEqual({ load: 1.5, condition: 2, sampling: 7, decode: 1.5 })
  })

  it('坏行跳过、没这一发给 null、负数不填', () => {
    writeLedger([
      'not json at all',
      JSON.stringify({ job: 'j3', mean_step_seconds: -1, wall_seconds: 'abc' }),
    ])
    expect(metricsFor('nope')).toBeNull()
    const m = metricsFor('j3')
    expect(m).not.toBeNull()
    expect(m!.mean_step_seconds).toBeNull() // 负数 → None，不编数
    expect(m!.wall_seconds).toBeNull()
  })

  it('账本不在：全空不炸', () => {
    expect(metricsFor('j1')).toBeNull()
  })

  it('驻留账回填：resident_bytes / load_counts / promote_counts 逐键取数，released 原样收', () => {
    writeLedger([
      JSON.stringify({
        job: 'j4',
        resident_bytes: { dit: 7250927616, te: '9343820256', bad: 'x' },
        file_bytes: { dit: 6000000000, bad: 'x' },
        load_counts: { dit: 1, te: 1 },
        promote_counts: { te: 2 },
        released: ['vae'],
        residency_log: [{ t: 1.2, event: 'load', role: 'dit', gib: 5.6 }, 'garbage'],
      }),
      JSON.stringify({ job: 'j5' }),
    ])
    const m = metricsFor('j4')
    expect(m!.resident_bytes).toEqual({ dit: 7250927616, te: 9343820256 })
    expect(m!.file_bytes).toEqual({ dit: 6000000000 })
    expect(m!.load_counts).toEqual({ dit: 1, te: 1 })
    expect(m!.promote_counts).toEqual({ te: 2 })
    expect(m!.released).toEqual(['vae'])
    // 流水账原样收（坏行 web 层再滤）：整形不是账本的事
    expect(m!.residency_log).toEqual([{ t: 1.2, event: 'load', role: 'dit', gib: 5.6 }])
    // 老行没这些键：空块不编数
    const old = metricsFor('j5')
    expect(old!.resident_bytes).toEqual({})
    expect(old!.released).toEqual([])
    expect(old!.file_bytes).toEqual({})
    expect(old!.residency_log).toEqual([])
  })

  it('phases：spans 与 stage_seconds 两条路的优先级', () => {
    // spans 在场就用 spans（哪怕 stage_seconds 也有）
    expect(phases({ sampling: 99 }, [{ name: 'sampling', seconds: 3 }])).toEqual({
      load: null, condition: null, sampling: 3, decode: null,
    })
    // 一段都没有：全 null（宁可空着不编数）
    expect(phases({}, [])).toEqual({ load: null, condition: null, sampling: null, decode: null })
  })
})