import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import * as paths from '../src/core/paths.ts'
import {
  DEFAULT_LAYOUT, getLayout, normalizeLayout, resetLayout, saveLayout,
} from '../src/core/home_layout.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

describe('home_layout（参照实现 home_layout.py 的判据镜像）', () => {
  let env: EnvSnapshot
  let tmp: string

  beforeEach(() => {
    env = snapshotEnv()
    tmp = makeTmpDir('layout-')
    process.env.NEO_STUDIO_DATA = tmp
    paths.resetPathCache()
    paths.ensureDirs()
  })

  afterEach(() => {
    restoreEnv(env)
    paths.resetPathCache()
    rmTmp(tmp)
  })

  it('缺文件：空版式，键集与 DEFAULT_LAYOUT 一致', () => {
    const layout = getLayout()
    expect(Object.keys(layout)).toEqual(Object.keys(DEFAULT_LAYOUT))
    expect(layout.cols).toBe(0)
    expect(layout.custom).toEqual([])
    expect(layout.order).toEqual({})
    expect(layout.hero).toEqual({})
  })

  it('坏文件：照空版式回，首页不空屏', () => {
    fs.writeFileSync(path.join(paths.configsDir(), 'home_layout.json'), '{oops', 'utf8')
    expect(getLayout().cols).toBe(0)
  })

  it('normalizeLayout：未知键丢掉、越界值钳回、id 形态守门', () => {
    const layout = normalizeLayout({
      sections: ['s1', '../evil', 's2', 's1'], // 去重 + 滤非法
      hidden: ['h1'],
      cols: 7, // 白名单外 → 0
      order: { s1: ['c1', 'c2'] },
      evil_key: 'x',
      hero: { title: '标'.repeat(50), sub: '副'.repeat(90), off: 1 },
    })
    expect(layout.sections).toEqual(['s1', 's2'])
    expect(layout.hidden).toEqual(['h1'])
    expect(layout.cols).toBe(0)
    expect((layout.order as Record<string, string[]>).s1).toEqual(['c1', 'c2'])
    expect('evil_key' in layout).toBe(false)
    const hero = layout.hero as Record<string, unknown>
    expect((hero.title as string).length).toBe(40) // 标题截 40
    expect((hero.sub as string).length).toBe(80) // 副题截 80
    expect(hero.off).toBe(true)
  })

  it('normalizeLayout：cols 白名单与字符串档', () => {
    expect(normalizeLayout({ cols: 3 }).cols).toBe(3)
    expect(normalizeLayout({ cols: '5' }).cols).toBe(5)
    expect(normalizeLayout({ cols: 'abc' }).cols).toBe(0)
    expect(normalizeLayout({ cols: 4 }).cols).toBe(4)
  })

  it('自建卡：js: scheme 不落盘；三件不齐的卡跳过；旧落点照存', () => {
    const layout = normalizeLayout({
      custom: [
        { id: 'c1', title: '卡', target: 'url', url: 'javascript:alert(1)' },
        { id: 'c2', title: '外链', target: 'url', url: 'HTTPS://Example.COM/a' },
        { id: '../evil', title: '穿越', target: 'url', url: 'http://a/' }, // id 非法 → 跳
        { title: '没 id', target: 'url', url: 'http://a/' },
        { id: 'c3', title: '旧落点', target: 'recipe', value: 'v' }, // 旧版式照存
        { id: 'c4', title: '死路', target: 'nowhere' }, // 清单外 → 跳
      ],
    })
    const custom = layout.custom as Array<Record<string, unknown>>
    expect(custom).toHaveLength(3)
    expect(custom[0].url).toBe('') // javascript: 不落
    expect(custom[1].url).toBe('HTTPS://Example.COM/a')
    expect(custom[2].target).toBe('recipe')
  })

  it('参数预设：合法收下；落点页/范围/DiT 档认不出时卡照留、预设照丢', () => {
    const good = normalizeLayout({
      custom: [{
        id: 'p1', title: '预设卡', target: 'preset',
        preset: {
          page: 'image',
          prompt: '  多行\n提示词  ',
          seed: { family: 'qwen21', steps: 30, cfg: 3.14159, loras: [{ path: 'a.safetensors', strength: 5 }] },
        },
      }],
    })
    const card = (good.custom as Array<Record<string, unknown>>)[0]
    const preset = card.preset as Record<string, unknown>
    expect(preset.page).toBe('image')
    expect(preset.prompt).toBe('多行\n提示词') // 只剥首尾、不折行压平
    const seed = preset.seed as Record<string, unknown>
    expect(seed.family).toBe('qwen21')
    expect(seed.steps).toBe(30)
    expect(seed.cfg).toBe(3.14) // round(…, 2)：cfg 的档位是两位小数
    const loras = seed.loras as Array<Record<string, unknown>>
    expect(loras[0].strength).toBe(2) // clamp 到 [0, 2]

    // 落点页认不出：卡照留、预设丢
    const badPage = normalizeLayout({
      custom: [{ id: 'p2', title: '卡', target: 'preset', preset: { page: 'audio', seed: { family: 'x' } } }],
    })
    expect((badPage.custom as Array<Record<string, unknown>>)[0].preset).toBeUndefined()

    // 数值越界：显式不收（不夹逼——静默改数等于按用户没选过的参数出图）
    const outOfRange = normalizeLayout({
      custom: [{ id: 'p3', title: '卡', target: 'preset', preset: { page: 'image', seed: { steps: 999 } } }],
    })
    expect((outOfRange.custom as Array<Record<string, unknown>>)[0].preset).toBeUndefined()

    // DiT 档认不出：不收
    const badQuant = normalizeLayout({
      custom: [{ id: 'p4', title: '卡', target: 'preset', preset: { page: 'image', seed: { quant: 'int9' } } }],
    })
    expect((badQuant.custom as Array<Record<string, unknown>>)[0].preset).toBeUndefined()

    // 空预设：不收
    const empty = normalizeLayout({
      custom: [{ id: 'p5', title: '卡', target: 'preset', preset: { page: 'image', seed: {} } }],
    })
    expect((empty.custom as Array<Record<string, unknown>>)[0].preset).toBeUndefined()

    // edit 落点吃同一道门
    const edit = normalizeLayout({
      custom: [{
        id: 'p6', title: '编辑卡', target: 'edit',
        preset: { page: 'video', seed: { fps: 24 } },
      }],
    })
    expect(((edit.custom as Array<Record<string, unknown>>)[0].preset as Record<string, unknown>).page).toBe('video')
  })

  it('two_pass 布尔随 seed 往返（形状门与前端 GenParamSeed 逐字一致，出片精修档钉得回）', () => {
    const layout = normalizeLayout({
      custom: [{
        id: 'tp1', title: '卡', target: 'preset',
        preset: { page: 'video', seed: { family: 'qwen21', frames: 90, two_pass: true } },
      }],
    })
    const seed = ((layout.custom as Array<Record<string, unknown>>)[0].preset as Record<string, unknown>).seed as Record<string, unknown>
    expect(seed.two_pass).toBe(true)
    expect(seed.frames).toBe(90)
  })

  it('saveLayout → getLayout 往返一致；resetLayout 删文件回空版式', () => {
    const saved = saveLayout({ cols: 3, hidden: ['h1'] })
    expect(saved.cols).toBe(3)
    const file = path.join(paths.configsDir(), 'home_layout.json')
    expect(fs.existsSync(file)).toBe(true)
    expect(getLayout()).toEqual(saveLayout({ cols: 3, hidden: ['h1'] }))
    expect(resetLayout().cols).toBe(0)
    expect(fs.existsSync(file)).toBe(false)
    // 再 reset 一次：文件不在也不炸
    expect(resetLayout().cols).toBe(0)
  })

  it('自建卡上限 20 张', () => {
    const custom = Array.from({ length: 30 }, (_, i) => ({
      id: `c${i}`, title: `卡${i}`, target: 'url', url: 'http://a/',
    }))
    expect((normalizeLayout({ custom }).custom as unknown[]).length).toBe(20)
  })
})