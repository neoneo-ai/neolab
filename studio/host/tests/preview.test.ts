import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import { execFile } from 'node:child_process'
import { promisify } from 'node:util'
import * as paths from '../src/core/paths.ts'
import {
  PreviewError, cacheKey, ffmpegExe, generate, makeCover, makePreview,
} from '../src/core/preview.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

const execFileAsync = promisify(execFile)
const PNG_1X1 = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
  'base64',
)

describe('preview（参照实现 preview.py 的判据镜像）', () => {
  let env: EnvSnapshot
  let tmp: string

  beforeEach(() => {
    env = snapshotEnv()
    tmp = makeTmpDir('preview-')
    process.env.NEO_STUDIO_DATA = tmp
    paths.resetPathCache()
    paths.ensureDirs()
  })

  afterEach(() => {
    restoreEnv(env)
    paths.resetPathCache()
    rmTmp(tmp)
  })

  it('cacheKey：根 / 相对名 / mtime / 体积任何一格变了都是新键', () => {
    const st = { mtimeMs: 1000, size: 42 } as fs.Stats
    const base = cacheKey('output', 'a.mp4', st, '.mp4')
    expect(cacheKey('output', 'a.mp4', st, '.mp4')).toBe(base)
    expect(cacheKey('input', 'a.mp4', st, '.mp4')).not.toBe(base)
    expect(cacheKey('output', 'b.mp4', st, '.mp4')).not.toBe(base)
    expect(cacheKey('output', 'a.mp4', { mtimeMs: 1001, size: 42 } as fs.Stats, '.mp4')).not.toBe(base)
    expect(cacheKey('output', 'a.mp4', { mtimeMs: 1000, size: 43 } as fs.Stats, '.mp4')).not.toBe(base)
    expect(base.endsWith('.mp4')).toBe(true)
    expect(cacheKey('output', 'a.mp4', st, '.jpg')).toMatch(/^[0-9a-f]{24}\.jpg$/)
  })

  it('ffmpegExe：探测一次缓存一辈子；与 caps 同源（PATH → imageio-ffmpeg）', () => {
    const first = ffmpegExe()
    expect(ffmpegExe()).toBe(first) // 同一引用（缓存命中）
    expect(typeof first).toBe('string')
  })

  // 本机有没有 ffmpeg 不是判据；有就真跑一发编码，没有就验显式失败口径。
  const haveFfmpeg = ffmpegExe() !== ''

  it('makePreview / makeCover：真出一发（有 ffmpeg 时）或显式 preview_unavailable', async () => {
    const video = path.join(tmp, 'clip.mp4')
    if (!haveFfmpeg) {
      await expect(makePreview('output', video, 'clip.mp4')).rejects.toMatchObject({ code: 'preview_unavailable' })
      return
    }
    // 用同一枚 ffmpeg 造一条 0.2s 的测试片（lavfi 合成源）
    await execFileAsync(ffmpegExe(), [
      '-f', 'lavfi', '-i', 'testsrc=size=64x64:rate=10', '-t', '0.2',
      '-pix_fmt', 'yuv420p', '-y', video,
    ], { timeout: 60_000, windowsHide: true })

    const preview = await makePreview('output', video, 'clip.mp4')
    expect(fs.existsSync(preview)).toBe(true)
    expect(path.extname(preview)).toBe('.mp4')
    expect(fs.statSync(preview).size).toBeGreaterThan(0)
    // 命中缓存：再发一次给的是同一枚，且不重编码（mtime 不变）
    const before = fs.statSync(preview).mtimeMs
    expect(await makePreview('output', video, 'clip.mp4')).toBe(preview)
    expect(fs.statSync(preview).mtimeMs).toBe(before)

    const cover = await makeCover('output', video, 'clip.mp4')
    expect(path.extname(cover)).toBe('.jpg')
    expect(fs.statSync(cover).size).toBeGreaterThan(0)

    // generate 口：并发同键只让一发在飞，两发给同一份缓存
    const [a, b] = await Promise.all([
      generate('preview', 'output', video, 'clip.mp4'),
      generate('cover', 'output', video, 'clip.mp4'),
    ])
    expect(a).toBe(preview)
    expect(b).toBe(cover)
  })

  it('编码失败收干净 .tmp：非视频源 → preview_failed，不留半截缓存', async () => {
    const notVideo = path.join(tmp, 'fake.mp4')
    fs.writeFileSync(notVideo, PNG_1X1) // 扩展名是 mp4、内容是 png
    try {
      await makePreview('output', notVideo, 'fake.mp4')
      if (haveFfmpeg) {
        // ffmpeg 对内容不符的输入必然失败：显式 preview_failed
        expect.unreachable('应显式失败')
      }
    } catch (exc) {
      expect(exc).toBeInstanceOf(PreviewError)
      if (haveFfmpeg) {
        expect((exc as PreviewError).code).toBe('preview_failed')
      }
    }
    const previewsDir = path.join(paths.galleryDir(), '.previews')
    if (fs.existsSync(previewsDir)) {
      expect(fs.readdirSync(previewsDir).some((n) => n.includes('.tmp'))).toBe(false)
    }
  })
})