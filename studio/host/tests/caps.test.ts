import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import * as paths from '../src/core/paths.ts'
import {
  LORA_PRESETS, buildCaps, ffmpegExe, framesForSeconds, probeLoras, secondsForFrames,
} from '../src/core/caps.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

describe('caps（参照实现 caps.py 的判据镜像）', () => {
  let env: EnvSnapshot
  let tmp: string

  beforeEach(() => {
    env = snapshotEnv()
    tmp = makeTmpDir('caps-')
    process.env.NEO_STUDIO_DATA = tmp
    paths.resetPathCache()
  })

  afterEach(() => {
    restoreEnv(env)
    paths.resetPathCache()
    rmTmp(tmp)
  })

  it('framesForSeconds：17n+5 网格执法', () => {
    expect(framesForSeconds(22 / 24)).toBe(22)
    expect(framesForSeconds(39 / 24)).toBe(39)
    expect(framesForSeconds(1)).toBeNull() // 24 帧：越格
    expect(framesForSeconds(0.1)).toBeNull() // 2 帧：< 5
    expect(framesForSeconds('abc')).toBeNull()
    expect(framesForSeconds('')).toBeNull()
    expect(framesForSeconds(null)).toBeNull()
  })

  it('secondsForFrames：网格上给秒（三位小数），越格给 null', () => {
    expect(secondsForFrames(22)).toBe(0.917)
    expect(secondsForFrames(39)).toBe(1.625)
    expect(secondsForFrames(21)).toBeNull()
    expect(secondsForFrames('39')).toBe(1.625)
    expect(secondsForFrames('39.5')).toBeNull()
  })

  it('probeLoras：逐张探测在不在盘上，family 阶段 0 恒空串', () => {
    const modelRoot = path.join(tmp, 'models')
    const outpaintRel = LORA_PRESETS[0].path
    fs.mkdirSync(path.join(modelRoot, 'loras', path.dirname(outpaintRel)), { recursive: true })
    fs.writeFileSync(path.join(modelRoot, 'loras', outpaintRel), 'x', 'utf8')
    const loras = probeLoras(modelRoot)
    expect(loras.outpaint.available).toBe(true)
    expect(loras.outpaint.abs_path).toBe(path.join(modelRoot, 'loras', outpaintRel))
    expect(loras.outpaint.family).toBe('')
    expect(loras.head_swap.available).toBe(false)
    expect(loras.head_swap.abs_path).toBe('')
    // 模型根没挂：全部不在
    expect(probeLoras(null).outpaint.available).toBe(false)
  })

  it('buildCaps(null)：引擎未就绪档 —— 显式空表 + 自述', () => {
    // 模型根钉进临时目录：本机 F:\models 上真有扩图 LoRA，不钉就把「缺 LoRA 自述」判没
    process.env.NEO_MODEL_ROOT = path.join(tmp, 'models')
    paths.resetPathCache()
    const caps = buildCaps(null, false)
    expect(caps.version).toBe(2)
    expect(caps.engine_ready).toBe(false)
    expect(caps.image_families).toEqual({})
    expect(caps.video_families).toEqual({})
    expect(caps.frames_grid).toBe('17n+5')
    expect(caps.features.task_history).toBe(true)
    expect(caps.features.llm).toBe(false)
    expect(caps.features.outpaint).toBe(false) // 假模型根下三颗 LoRA 都不在
    expect(caps.notes[0]).toBe('引擎未就绪：生成类页面全部自述不可用，不出控件。')
    expect(caps.notes.some((n) => n.includes('扩图 / 换头 / 换身这三发要 LoRA 文件'))).toBe(true)
  })

  it('buildCaps(manifest)：家族按 media 分表、能力位逐键布尔、ref_limits 合并', () => {
    const manifest = {
      version: '9.9.9',
      families: {
        qwen21: { display: 'Qwen-Image 2.1', media: 'image', capabilities: { t2i: true, lora: true, edit_multi_ref: true } },
        minimax_h3: { display: 'H3', media: 'video', capabilities: { video: true } },
      },
      ref_limits: { images: 4 },
      nodes_unsupported: ['node-a'],
    }
    const caps = buildCaps(manifest, true)
    expect(caps.engine_ready).toBe(true)
    expect(caps.engine_version).toBe('9.9.9')
    expect(Object.keys(caps.image_families)).toEqual(['qwen21'])
    expect(Object.keys(caps.video_families)).toEqual(['minimax_h3'])
    expect(caps.image_families.qwen21.caps.t2i).toBe(true)
    expect(caps.image_families.qwen21.caps.negative_cfg).toBe(false) // 缺项按 false
    expect(caps.features.llm).toBe(true)
    expect(caps.ref_limits.images).toBe(4) // manifest 覆盖默认
    expect(caps.ref_limits.videos).toBe(3) // 默认保留
    expect(caps.nodes_unsupported).toEqual(['node-a'])
    // 视频家族无锚点位 → 导演页控件自述
    expect(caps.notes.some((n) => n.includes('视频家族未验收首/尾帧锚点'))).toBe(true)
    expect(caps.notes.some((n) => n.includes('出图家族未验收 LoRA 注入能力'))).toBe(false)
  })

  it('ffmpegExe：要么空串、要么是真存在的文件（软依赖口径）', () => {
    // 本机有没有 ffmpeg 不是判据；判据是「报出来的路径真实在盘上」
    const exe = ffmpegExe()
    if (exe !== '') {
      expect(fs.existsSync(exe)).toBe(true)
    }
    expect(typeof exe).toBe('string')
  })
})