import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import * as paths from '../src/core/paths.ts'
import {
  RecipeError, addResults, assetPath, copyRecipe, deleteRecipe, deleteSample,
  directorSpec, findRecipeDir, fromStoryboard, listRecipes, loadRecipe, makeThumb,
  normalizeSegments, normalizeShared, saveRecipe, setHero, setSegmentDuration,
  validName,
} from '../src/core/recipes.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

// 1×1 PNG（sharp 读得动的真图）
const PNG_1X1 = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
  'base64',
)

describe('recipes（参照实现 recipes.py 的判据镜像）', () => {
  let env: EnvSnapshot
  let tmp: string

  beforeEach(() => {
    env = snapshotEnv()
    tmp = makeTmpDir('recipes-')
    process.env.NEO_STUDIO_DATA = tmp
    paths.resetPathCache()
    paths.ensureDirs()
  })

  afterEach(() => {
    restoreEnv(env)
    paths.resetPathCache()
    rmTmp(tmp)
  })

  function writeRecipe(name: string, doc: Record<string, unknown>, source = 'custom'): string {
    const base = source === 'custom' ? paths.recipesCustomDir() : paths.recipesPresetsDir()
    const dir = path.join(base, name)
    fs.mkdirSync(path.join(dir, 'assets'), { recursive: true })
    fs.writeFileSync(path.join(dir, 'recipe.json'), JSON.stringify(doc), 'utf8')
    return dir
  }

  it('validName：单层安全名；斜杠 / 点开头 / 超长一律拒', () => {
    expect(validName('我的配方')).toBe(true)
    expect(validName('a/b')).toBe(false)
    expect(validName('..')).toBe(false)
    expect(validName('.hidden')).toBe(false)
    expect(validName('x'.repeat(81))).toBe(false)
    expect(validName('')).toBe(false)
  })

  it('normalizeSegments：时长钳边界、mode 白名单、refs 按面上限截、results 截 12', () => {
    const refs = {
      images: Array.from({ length: 12 }, (_, i) => `img${i}.png`),
      videos: ['v1.mp4', '../evil.mp4', ''],
    }
    const [seg] = normalizeSegments([{
      prompt: 'p', skill_id: 's', duration_sec: 99999, mode: 'nope',
      first_frame: 'f.png', last_frame: '../../evil.png', refs,
      results: Array.from({ length: 20 }, (_, i) => `r${i}.png`),
    }])
    expect(seg.duration_sec).toBe(3600)
    expect(seg.mode).toBe('')
    expect(seg.first_frame).toBe('f.png')
    expect('last_frame' in seg).toBe(false) // 穿越段被 safeAsset 挡掉
    const keptRefs = seg.refs as Record<string, string[]>
    expect(keptRefs.images).toHaveLength(9)
    expect(keptRefs.videos).toEqual(['v1.mp4'])
    expect((seg.results as unknown[])).toHaveLength(12)
  })

  it('normalizeShared：mode 白名单外落 mixed、数值键钳区间', () => {
    const shared = normalizeShared({ mode: 'nope', fps: 999, seed: -9, model: 'm' })
    expect(shared.mode).toBe('mixed')
    expect(shared.fps).toBe(120)
    expect(shared.seed).toBe(-1)
    expect(shared.model).toBe('m')
  })

  it('saveRecipe → loadRecipe → listRecipes：custom 优先、行形状', () => {
    writeRecipe('preset-one', { type: 'video_director', title: '预设', segments: [] }, 'presets')
    const saved = saveRecipe({ name: 'mine', title: '我的', segments: [{ prompt: 'p', duration_sec: 5 }] })
    expect(saved).toMatchObject({ name: 'mine', source: 'custom' })
    expect((saved.recipe as Record<string, unknown>).type).toBe('video_director')
    expect(findRecipeDir('mine')).toBe(path.join(paths.recipesCustomDir(), 'mine'))
    // 同名：custom 压住 presets
    writeRecipe('mine', { type: 'video_director', title: '撞名预设' }, 'presets')
    expect(loadRecipe('mine').source).toBe('custom')
    const rows = listRecipes()
    expect(rows.map((r) => r.name)).toContain('mine')
    expect(rows.find((r) => r.name === 'mine')!.title).toBe('我的')
    try {
      saveRecipe({ name: '../evil' })
      expect.unreachable()
    } catch (exc) {
      expect((exc as RecipeError).message).toContain('配方名不合法')
    }
  })

  it('copyRecipe：预设 → 用户配方，同名追加序号', () => {
    writeRecipe('base', { type: 'video_director', title: '底版', segments: [] }, 'presets')
    const first = copyRecipe('base')
    expect(first).toMatchObject({ name: 'base-copy', source: 'custom' })
    const second = copyRecipe('base')
    expect(second.name).toBe('base-copy-1')
    expect(fs.existsSync(path.join(paths.recipesCustomDir(), 'base-copy-1', 'recipe.json'))).toBe(true)
  })

  it('deleteRecipe：只删 custom；预设 409 口径（消息带「只读」）', () => {
    writeRecipe('base', { type: 'video_director', title: '底版' }, 'presets')
    try {
      deleteRecipe('base')
      expect.unreachable()
    } catch (exc) {
      expect((exc as RecipeError).message).toContain('只读')
    }
    saveRecipe({ name: 'gone', segments: [] })
    expect(deleteRecipe('gone')).toBe('gone')
    expect(findRecipeDir('gone')).toBeNull()
  })

  it('setHero / deleteSample：素材必须真实在盘', () => {
    const dir = writeRecipe('hero-one', { type: 'video_director', title: 'T', segments: [] })
    fs.writeFileSync(path.join(dir, 'assets', 'cover.png'), PNG_1X1)
    fs.mkdirSync(path.join(dir, 'samples'), { recursive: true })
    fs.writeFileSync(path.join(dir, 'samples', 'out.png'), PNG_1X1)
    expect(setHero('hero-one', 'cover.png')).toBe('cover.png')
    expect(loadRecipe('hero-one').recipe).toMatchObject({ hero: 'cover.png' })
    try {
      setHero('hero-one', 'nope.png')
      expect.unreachable()
    } catch (exc) {
      expect((exc as RecipeError).message).toContain('封面素材不存在')
    }
    expect(setHero('hero-one', '')).toBe('') // 清空封面
    expect(deleteSample('hero-one', 'out.png')).toBe('out.png')
    try {
      deleteSample('hero-one', 'out.png')
      expect.unreachable()
    } catch (exc) {
      expect((exc as RecipeError).message).toContain('示例结果不存在')
    }
  })

  it('addResults：按名去重、上限 12、序号显式拒', () => {
    saveRecipe({ name: 'res', segments: [{ prompt: 'p', duration_sec: 5 }] })
    // c.json 也收：配方结果引用不按扩展名过滤（任务中心那枚 sidecar 闸在 task_center）
    expect(addResults('res', 0, ['a.png', 'a.png', { name: 'b.png' }, 'c.json'])).toBe(3)
    expect(addResults('res', '0', Array.from({ length: 20 }, (_, i) => `x${i}.png`))).toBe(12)
    try {
      addResults('res', 'abc', [])
      expect.unreachable()
    } catch (exc) {
      expect((exc as RecipeError).message).toBe('段序号必须是整数')
    }
    try {
      addResults('res', 9, [])
      expect.unreachable()
    } catch (exc) {
      expect((exc as RecipeError).message).toContain('段序号越界')
    }
  })

  it('setSegmentDuration：整数秒钳边界', () => {
    saveRecipe({ name: 'dur', segments: [{ prompt: 'p', duration_sec: 5 }] })
    expect(setSegmentDuration('dur', 0, 99)).toBe(99)
    expect(setSegmentDuration('dur', 0, 'abc')).toBe(5) // 坏值回落 5.0 再钳
    expect(setSegmentDuration('dur', 0, -3)).toBe(1)
  })

  it('directorSpec：素材复制进 input、同素材同名字、身份参考上限 4', () => {
    const dir = writeRecipe('spec', {
      type: 'video_director',
      title: '导演',
      shared: { mode: 't2v', fps: 24 },
      segments: [
        { prompt: '第一段', duration_sec: 5, first_frame: 'first.png', refs: { images: ['first.png', 'ref2.png'] } },
        { prompt: '第二段', duration_sec: 6, last_frame: 'last.png' },
      ],
      identity_images: ['id1.png', 'id2.png', 'id3.png', 'id4.png', 'id5.png'],
    })
    for (const f of ['first.png', 'ref2.png', 'last.png', 'id1.png', 'id2.png', 'id3.png', 'id4.png', 'id5.png']) {
      fs.writeFileSync(path.join(dir, 'assets', f), PNG_1X1)
    }
    const spec = directorSpec('spec')
    const segments = spec.segments as Array<Record<string, unknown>>
    expect(segments).toHaveLength(2)
    // 首帧与 refs.images[0] 是同一张图 → 同一个 input 名（只复制一次）
    expect(segments[0].ref_input).toBeTruthy()
    expect((segments[0].refs as Record<string, string[]>).images[0]).toBe(segments[0].ref_input)
    expect(segments[1].last_input).toBeTruthy()
    expect(segments[1].ref_input).toBeNull()
    expect((spec.identity_images as string[])).toHaveLength(4) // 上限 4
    // 素材真的复制进了 input 目录
    for (const name of [segments[0].ref_input, segments[1].last_input] as string[]) {
      expect(fs.existsSync(path.join(paths.inputRoot(), name as string))).toBe(true)
    }
    try {
      directorSpec('nope')
      expect.unreachable()
    } catch (exc) {
      expect((exc as RecipeError).message).toContain('配方不存在')
    }
  })

  it('directorSpec：类型不对显式拒', () => {
    writeRecipe('wrong-type', { type: 'image_pack', segments: [] })
    try {
      directorSpec('wrong-type')
      expect.unreachable()
    } catch (exc) {
      expect((exc as RecipeError).message).toContain('不是 video_director 类型')
    }
  })

  it('fromStoryboard：一行一段 + 首帧进 assets/ + 身份参考上限 4 + 坏行跳过', () => {
    fs.mkdirSync(paths.outRoot(), { recursive: true })
    for (const f of ['f1.png', 'i1.png', 'i2.png', 'i3.png', 'i4.png', 'i5.png']) {
      fs.writeFileSync(path.join(paths.outRoot(), f), PNG_1X1)
    }
    const out = fromStoryboard({
      name: 'sb-bridge',
      title: '桥',
      shots: [
        { plot: '第一镜', size: '中景', camera: '推近', duration_sec: 5, frame: 'output/f1.png', mode: 'i2v' },
        { plot: '', size: '特写' }, // 缺 plot 跳过
        { plot: '第三镜', duration_sec: 99999, frame: 'output/nope.png' }, // 帧不在盘上：纯文本段
        { plot: '第四镜', refs: { images: ['output/i1.png', 'output/i2.png', 'output/i3.png', 'output/i4.png', 'output/i5.png'] } },
      ],
    })
    expect(out).toMatchObject({ name: 'sb-bridge', segments: 3, identity_images: 4 })
    const meta = (loadRecipe('sb-bridge').recipe as Record<string, unknown>)
    expect(meta.type).toBe('video_director')
    const segments = meta.segments as Array<Record<string, unknown>>
    expect(segments).toHaveLength(3)
    expect(segments[0].prompt).toBe('中景 · 推近。第一镜')
    expect(segments[0].mode).toBe('i2v')
    expect(segments[0].first_frame).toBe('f1.png')
    expect(segments[1].prompt).toBe('第三镜') // 缺 plot 的那行没进来
    expect(segments[1].duration_sec).toBe(3600) // 越界钳上界
    expect('first_frame' in segments[1]).toBe(false) // 帧不在盘上 → 纯文本段
    expect((meta.identity_images as string[])).toHaveLength(4) // 上限 4
    expect(fs.existsSync(path.join(findRecipeDir('sb-bridge')!, 'assets', 'f1.png'))).toBe(true)
  })

  it('fromStoryboard → directorSpec：存完照跑（段就是 spec 段）', () => {
    fs.mkdirSync(paths.outRoot(), { recursive: true })
    fs.writeFileSync(path.join(paths.outRoot(), 's1.png'), PNG_1X1)
    fromStoryboard({
      name: 'sb-spec',
      shots: [{ plot: '一镜', size: '全景', duration_sec: 7, frame: 'output/s1.png' }],
    })
    const spec = directorSpec('sb-spec')
    const segments = spec.segments as Array<Record<string, unknown>>
    expect(segments).toHaveLength(1)
    expect(segments[0].prompt).toBe('全景。一镜')
    expect(segments[0].duration_sec).toBe(7)
    expect(segments[0].ref_input).toBeTruthy()
    expect(fs.existsSync(path.join(paths.inputRoot(), String(segments[0].ref_input)))).toBe(true)
  })

  it('fromStoryboard：空表 / 坏名显式拒', () => {
    try {
      fromStoryboard({ name: 'sb-empty', shots: [] })
      expect.unreachable()
    } catch (exc) {
      expect((exc as RecipeError).message).toContain('没有一行能用')
    }
    try {
      fromStoryboard({ name: '../evil', shots: [{ plot: 'x' }] })
      expect.unreachable()
    } catch (exc) {
      expect((exc as RecipeError).message).toContain('配方名不合法')
    }
  })

  it('assetPath：穿越拒；dir=samples 只读示例', () => {
    const dir = writeRecipe('assets-one', { segments: [] })
    fs.writeFileSync(path.join(dir, 'assets', 'a.png'), PNG_1X1)
    fs.mkdirSync(path.join(dir, 'samples'), { recursive: true })
    fs.writeFileSync(path.join(dir, 'samples', 'a.png'), PNG_1X1)
    expect(assetPath(dir, 'a.png')).toBe(path.join(dir, 'assets', 'a.png')) // assets 优先
    expect(assetPath(dir, 'a.png', 'samples')).toBe(path.join(dir, 'samples', 'a.png'))
    expect(assetPath(dir, '../a.png')).toBeNull()
    expect(assetPath(dir, 'a/b.png')).toBeNull()
  })

  it('makeThumb：出图 + 缓存命中 + 键随覆盖写失效', async () => {
    const dir = writeRecipe('thumb', { segments: [] })
    const source = path.join(dir, 'assets', 'big.png')
    fs.mkdirSync(path.join(dir, 'assets'), { recursive: true })
    fs.writeFileSync(source, PNG_1X1)
    const first = await makeThumb(source, 256)
    expect(fs.existsSync(first)).toBe(true)
    expect(path.extname(first)).toBe('.jpg')
    // 第二次：缓存命中（同一文件）
    const second = await makeThumb(source, 256)
    expect(second).toBe(first)
    // 覆盖写（mtime 变）→ 键变 → 重新出图
    fs.writeFileSync(source, Buffer.concat([PNG_1X1, Buffer.from([0])]))
    const touched = fs.statSync(source)
    // 把 mtime 推后 2 秒，保证键变
    const later = new Date(touched.mtimeMs + 2000)
    fs.utimesSync(source, later, later)
    const third = await makeThumb(source, 256)
    expect(third).not.toBe(first)
  })
})