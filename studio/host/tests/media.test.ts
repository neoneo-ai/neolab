import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import { execFileSync } from 'node:child_process'
import * as paths from '../src/core/paths.ts'
import * as media from '../src/core/media.ts'
import * as preview from '../src/core/preview.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

const PNG_1X1 = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
  'base64',
)
const FIXED_MTIME = new Date(Date.UTC(2026, 0, 1, 0, 0, 0))

function stamp(p: string): void {
  fs.utimesSync(p, FIXED_MTIME, FIXED_MTIME)
}

describe('media（参照实现 media.py 的判据镜像）', () => {
  let env: EnvSnapshot
  let tmp: string

  beforeEach(() => {
    env = snapshotEnv()
    tmp = makeTmpDir('media-')
    process.env.NEO_STUDIO_DATA = tmp
    paths.resetPathCache()
    paths.ensureDirs()
    media.resetMediaCaches()
  })

  afterEach(() => {
    restoreEnv(env)
    paths.resetPathCache()
    media.resetMediaCaches()
    rmTmp(tmp)
  })

  it('parseId：固定根 + 自定义根短 id；.. / 双斜杠 / 认不出的根一律 null', () => {
    expect(media.parseId('gallery/sub/a.png')).toEqual(['gallery', 'sub/a.png'])
    expect(media.parseId('output\\x.png')).toEqual(['output', 'x.png'])
    expect(media.parseId('d-abcdef0123/素材.png')).toEqual(['d-abcdef0123', '素材.png'])
    expect(media.parseId('bogus/x')).toBeNull()
    expect(media.parseId('')).toBeNull()
    expect(media.parseId('gallery/../x')).toBeNull()
    // 参照实现只拒 tail 以 `//` 开头的：'gallery//x' 的 tail 是 '/x'（单斜杠），照收
    expect(media.parseId('gallery//x')).toEqual(['gallery', '/x'])
    expect(media.parseId('gallery///x')).toBeNull() // tail '//x' 以 // 开头
    expect(media.parseId('gallery')).toEqual(['gallery', ''])
  })

  it('sidecarBase / isSidecar：旁车族逐后缀认，长后缀在前', () => {
    expect(media.sidecarBase('x.rp.txt')).toBe('x')
    expect(media.sidecarBase('x.rp-lang')).toBe('x')
    expect(media.sidecarBase('x.txt')).toBe('x')
    expect(media.sidecarBase('x.json')).toBe('x')
    expect(media.sidecarBase('y.png')).toBe('y.png')
    const stems = new Set(['x'])
    expect(media.isSidecar(path.join(tmp, 'x.rp.txt'), stems)).toBe(true)
    expect(media.isSidecar(path.join(tmp, 'x.txt'), stems)).toBe(true)
    expect(media.isSidecar(path.join(tmp, 'y.txt'), stems)).toBe(false) // 没有同名媒体
    expect(media.isSidecar(path.join(tmp, 'x.png'), stems)).toBe(false) // 不是旁车后缀
  })

  it('assetFiles：产物根只认媒体；本机根旁车跟着媒体走', () => {
    const out = paths.outRoot()
    fs.writeFileSync(path.join(out, '样本.png'), PNG_1X1)
    fs.writeFileSync(path.join(out, '样本.json'), '{}')
    fs.writeFileSync(path.join(out, 'notes.txt'), '笔记')
    fs.writeFileSync(path.join(out, 'timings.jsonl'), '{}')
    expect(media.assetFiles(out, 'output').map((p) => path.basename(p))).toEqual(['样本.png'])

    const input = paths.inputRoot()
    fs.writeFileSync(path.join(input, '素材.png'), PNG_1X1)
    fs.writeFileSync(path.join(input, '素材.txt'), '旁车') // 有同名媒体 → 旁车
    fs.writeFileSync(path.join(input, '说明.txt'), '说明') // 无同名媒体 → 素材
    expect(media.assetFiles(input, 'input').map((p) => path.basename(p)).sort())
      .toEqual(['素材.png', '说明.txt'])
  })

  it('entry / imageSize：1×1 真图读出像素，坏图给 0', async () => {
    const file = path.join(paths.inputRoot(), 'a.png')
    fs.writeFileSync(file, PNG_1X1)
    stamp(file)
    const row = await media.entry(paths.inputRoot(), file, 'input')
    expect(row).toMatchObject({
      id: 'input/a.png', name: 'a.png', basename: 'a.png',
      kind: 'image', ext: '.png', thumb_ok: true, w: 1, h: 1,
    })
    expect(row.size).toBe(PNG_1X1.length)
    expect(row.modified).toBe(Math.trunc(FIXED_MTIME.getTime() / 1000))
    expect(await media.imageSize(file)).toEqual([1, 1])
    const junk = path.join(paths.inputRoot(), 'junk.png')
    fs.writeFileSync(junk, 'not-an-image')
    expect(await media.imageSize(junk)).toEqual([0, 0])
  })

  it('dirStats：封面 = 这一层修改时间最新的那张出得了缩略图的图片', async () => {
    const dir = paths.outRoot()
    const older = path.join(dir, 'old.png')
    const newer = path.join(dir, 'new.png')
    fs.writeFileSync(older, PNG_1X1)
    fs.writeFileSync(newer, PNG_1X1)
    fs.writeFileSync(path.join(dir, 'cover.txt'), 'x') // 不出缩略图
    const t = Date.UTC(2026, 0, 1)
    fs.utimesSync(older, new Date(t), new Date(t))
    fs.utimesSync(newer, new Date(t + 60_000), new Date(t + 60_000))
    const stats = await media.dirStats(dir, dir, 'output')
    expect(stats.count).toBe(2)
    expect(stats.cover).toBe('output/new.png')
    expect(stats.cover_w).toBe(1)
    expect(stats.modified).toBe(Math.trunc((t + 60_000) / 1000))
  })

  it('listDir：目录在前、文件倒序、kind 过滤、分页、越界与缺目录显式拒', async () => {
    const root = paths.outRoot()
    fs.mkdirSync(path.join(root, '子目录'), { recursive: true })
    fs.writeFileSync(path.join(root, '子目录', 'a.png'), PNG_1X1)
    const t = Date.UTC(2026, 0, 1)
    const a = path.join(root, 'a.png')
    const b = path.join(root, 'b.png')
    fs.writeFileSync(a, PNG_1X1)
    fs.writeFileSync(b, PNG_1X1)
    fs.utimesSync(a, new Date(t), new Date(t))
    fs.utimesSync(b, new Date(t + 60_000), new Date(t + 60_000))

    const payload = await media.listDir(root, 'output', '', 60, 0)
    expect(payload.total).toBe(2)
    expect((payload.items as Array<Record<string, unknown>>).map((i) => i.name)).toEqual(['b.png', 'a.png'])
    expect((payload.dirs as Array<Record<string, unknown>>)[0]).toMatchObject({
      id: 'output/子目录', name: '子目录', kind: 'dir', count: 1, cover: 'output/子目录/a.png',
    })
    expect(payload.truncated).toBe(false)

    const paged = await media.listDir(root, 'output', '', 1, 1)
    expect((paged.items as unknown[])).toHaveLength(1)
    expect(paged.truncated).toBe(false)
    expect(paged.offset).toBe(1)

    const filtered = await media.listDir(root, 'output', '', 60, 0, 'video')
    expect(filtered.total).toBe(0)

    await expect(media.listDir(root, 'output', '../evil', 60, 0)).rejects.toThrow(/越出根目录/)
    await expect(media.listDir(root, 'output', '不在', 60, 0)).rejects.toThrow(/目录不存在/)
  })

  it('tree：深度封顶、id 是下一层坐标', () => {
    const root = paths.outRoot()
    fs.mkdirSync(path.join(root, 'a', 'b', 'c'), { recursive: true })
    const node = media.tree(root, root, 'output', 2)
    expect(node.id).toBe('output')
    expect(node.name).toBe('output')
    const a = (node.dirs as Array<Record<string, unknown>>)[0]
    expect(a.id).toBe('output/a')
    const b = (a.dirs as Array<Record<string, unknown>>)[0]
    expect(b.id).toBe('output/a/b')
    expect(b.dirs).toEqual([]) // 深度封顶
  })

  it('kindScan：素材 tab 含输入根（旁车不进计数），产物 tab 只认媒体', async () => {
    fs.writeFileSync(path.join(paths.inputRoot(), '素材.png'), PNG_1X1)
    fs.writeFileSync(path.join(paths.inputRoot(), '说明.txt'), '说明')
    fs.writeFileSync(path.join(paths.outRoot(), '样本.png'), PNG_1X1)
    fs.writeFileSync(path.join(paths.outRoot(), 'notes.txt'), '笔记')
    const material = await media.kindScan('material')
    expect(material.counts).toEqual({ image: 1, video: 0, audio: 0, text: 1 })
    expect(material.scanned).toBe(2)
    const output = await media.kindScan('output')
    expect(output.counts).toEqual({ image: 1, video: 0, audio: 0, text: 0 })
    expect((output.items[0] as Record<string, unknown>).id).toBe('output/样本.png')
  })

  it('resolveId：形状 / 目录坐标 / 不存在 / 越界都显式', () => {
    fs.writeFileSync(path.join(paths.outRoot(), 'a.png'), PNG_1X1)
    const ok = media.resolveId('output/a.png')
    expect(ok.ok).toBe(true)
    if (ok.ok) expect(path.basename(ok.target)).toBe('a.png')

    const bad = media.resolveId('bogus/x')
    expect(bad.ok).toBe(false)
    if (!bad.ok) expect(bad.code).toBe('media_id_invalid')

    const dirId = media.resolveId('output')
    expect(dirId.ok).toBe(false) // 根坐标当文件用
    if (!dirId.ok) expect(dirId.message).toContain('指的是目录')

    const missing = media.resolveId('output/不在.png')
    expect(missing.ok).toBe(false)
    if (!missing.ok) expect(missing.code).toBe('file_not_found')
  })

  it('assetRow：坐标 + 尺寸 + 直链 + 磁盘路径（take 与 uploads 共用形状）', async () => {
    const file = path.join(paths.outRoot(), 'a.png')
    fs.writeFileSync(file, PNG_1X1)
    const row = await media.assetRow('output', file, '')
    expect(row.id).toBe('output/a.png')
    expect(row.thumb_ok).toBe(true)
    expect(row.url).toBe(media.assetUrl('output', 'a.png', 'thumb', ''))
    expect(row.src).toBe(media.assetUrl('output', 'a.png', 'file', ''))
    expect(row.path).toBe(file)
  })

  it('materialRootCards：gallery 根层铺输入卡；云端没缓存不铺；自定义根挂了才铺', async () => {
    const cards = await media.materialRootCards('gallery', '', '')
    expect(cards).toHaveLength(1)
    expect(cards[0]).toMatchObject({ id: 'input', kind: 'dir', read_only: false, source: 'local', cached: true })
    expect(await media.materialRootCards('output', '', '')).toEqual([]) // 只在 gallery 根层合并

    const dir = path.join(tmp, '挂进来的目录')
    fs.mkdirSync(dir, { recursive: true })
    const { addDir } = await import('../src/core/media_dirs.ts')
    addDir(dir)
    const withCustom = await media.materialRootCards('gallery', '', '')
    expect(withCustom.some((c) => String(c.id ?? '').startsWith('d-') && c.source === 'custom')).toBe(true)
  })

  it('splitCloud / thumbKey：坐标分段与缓存键口径', () => {
    expect(media.splitCloud('人物/a.jpg')).toEqual(['人物', 'a.jpg'])
    expect(media.splitCloud('人物')).toEqual(['', ''])
    expect(media.splitCloud('')).toEqual(['', ''])
    const st = { mtimeMs: 1000, size: 42 } as fs.Stats
    const key1 = media.thumbKey('output', 'a.png', st, 320)
    expect(media.thumbKey('output', 'a.png', st, 320)).toBe(key1) // 稳定
    expect(media.thumbKey('output', 'a.png', st, 640)).not.toBe(key1) // 尺寸在键里
    expect(media.thumbKey('input', 'a.png', st, 320)).not.toBe(key1)
    expect(path.extname(key1)).toBe('.jpg')
  })

  it('cloudKindEntries：没缓存的主索引 → 空（不联网）', () => {
    expect(media.cloudKindEntries()).toEqual([])
  })

  it('withUrls / videoUrls：图行走 thumb 直链；视频行吃 ffmpeg 探测', () => {
    const payload = {
      items: [
        { id: 'output/a.png', thumb_ok: true, kind: 'image' },
        { id: 'output/b.txt', thumb_ok: false, kind: 'text' },
      ],
      dirs: [{ cover: 'output/a.png' }],
    }
    media.withUrls(payload as unknown as Record<string, unknown>, 'tok')
    const items = payload.items as Array<Record<string, unknown>>
    expect(items[0].url).toContain('mode=thumb')
    expect(items[0].url).toContain('neo_token=tok')
    expect(items[1].url).toBe('') // 出不了缩略图 → 空串
    expect(items[1].src).toContain('mode=file')
    expect((payload.dirs[0] as Record<string, unknown>).cover_url).toContain('mode=thumb')
    // 视频行：本机 ffmpeg 探测不到时两条都空（卡片落静封面）
    const videoRow: Record<string, unknown> = { id: 'output/v.mp4', kind: 'video', thumb_ok: false }
    media.videoUrls(videoRow as never, 'output', 'v.mp4', '')
    expect(typeof videoRow.url).toBe('string') // 有/没有 ffmpeg 都必须是字符串
  })

  it('makeTailFrame：尾帧 png 落缓存（命中同路径）；没 ffmpeg 显式 preview_unavailable', async () => {
    const mp4 = path.join(paths.outRoot(), 'clip.mp4')
    if (preview.ffmpegAvailable()) {
      // ffmpeg 自造 1 秒 testsrc 真片（24 帧 → 尾帧是最后一帧的灰阶图案）
      execFileSync(preview.ffmpegExe(), [
        '-hide_banner', '-loglevel', 'error', '-y',
        '-f', 'lavfi', '-i', 'testsrc=duration=1:size=64x64:rate=24',
        '-frames:v', '24', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', mp4,
      ], { timeout: 60_000, windowsHide: true })
    } else {
      fs.writeFileSync(mp4, 'not-an-mp4')
    }
    const first = await preview.makeTailFrame('output', mp4, 'clip.mp4')
    expect(path.basename(first)).toMatch(/\.png$/)
    expect(fs.statSync(first).size).toBeGreaterThan(0)
    // 缓存命中：第二发同路径，不重抽
    const second = await preview.makeTailFrame('output', mp4, 'clip.mp4')
    expect(second).toBe(first)
    // 落在 gallery 的 .tailframes/（机器输入不浏览）
    expect(path.dirname(first)).toBe(preview.tailFrameDir())
    // 没 ffmpeg 的机器：显式 preview_unavailable（软依赖口径，不抛裸错）
    if (!preview.ffmpegAvailable()) {
      const junk = path.join(paths.outRoot(), 'junk.mp4')
      fs.writeFileSync(junk, 'not-an-mp4')
      try {
        await preview.makeTailFrame('output', junk, 'junk.mp4')
        expect.unreachable()
      } catch (exc) {
        expect(exc).toBeInstanceOf(preview.PreviewError)
        expect((exc as preview.PreviewError).code).toBe('preview_unavailable')
      }
    }
  })
})