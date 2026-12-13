import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import * as paths from '../src/core/paths.ts'
import {
  PromptError, classifyPromptKind, cleanPromptName, coverOf, deletePrompt,
  isVideoPrompt, iterRandomCandidates, listPromptEntries, loadKindSplit,
  loadTagsIndex, migrateCustomPromptKinds, migrateFlatPrompts, migratePrompts,
  poolCounts, poolDir, promptPreviewTexts, readPromptText, resolvePromptFile,
  sampleRuntimePrompts, savePrompt, scanPrompts, splitLines,
} from '../src/core/prompts.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

describe('prompts（参照实现 prompts.py 的判据镜像）', () => {
  let env: EnvSnapshot
  let tmp: string

  beforeEach(() => {
    env = snapshotEnv()
    tmp = makeTmpDir('prompts-')
    process.env.NEO_STUDIO_DATA = tmp
    paths.resetPathCache()
    paths.ensureDirs()
  })

  afterEach(() => {
    restoreEnv(env)
    paths.resetPathCache()
    rmTmp(tmp)
  })

  it('cleanPromptName：段式清洗，.. / 盘符 / 前导下划线全挡', () => {
    expect(cleanPromptName('人物/武士')).toBe('人物/武士')
    // ':' 段整个丢；_x 去前导下划线
    expect(cleanPromptName('.. / a:b / _x')).toBe('x')
    expect(cleanPromptName('a/b/c/d/e/f/g')).toBe('a/b/c/d/e/f') // 6 段封顶
    expect(cleanPromptName('  ..  ')).toBe('')
  })

  it('savePrompt：正文空拒、超限拒、来源白名单、同名追加序号、video 前缀', () => {
    const saved = savePrompt('武士', '  内容  ')
    expect(saved).toMatchObject({ name: '武士', source: 'custom', renamed: false })
    expect(String(saved.path).endsWith('.txt')).toBe(true)
    const again = savePrompt('武士', '另一份')
    expect(again.name).toBe('武士-1') // 同名追加，不覆盖
    expect(again.renamed).toBe(true)
    const video = savePrompt('couple/地铁', 'x', 'video')
    expect(video.name).toBe('video/couple/地铁') // video 来源自动带池标记
    for (const [args, code] of [
      [['a', ''], 'prompts_text_empty'],
      [['a', 'x'.repeat(20001)], 'prompts_text_too_large'],
      [['a', 'x', 'presets'], 'prompts_source_invalid'],
      [['', 'x'], 'prompts_name_missing'],
    ] as Array<[unknown[], string]>) {
      try {
        savePrompt(args[0] as string, args[1] as string, args[2] as string)
        expect.unreachable(`${code} 应被拒`)
      } catch (exc) {
        expect((exc as PromptError).code).toBe(code)
      }
    }
  })

  it('scanPrompts / listPromptEntries：扫描名、_ 前缀跳过、封面 sidecar、排序', () => {
    const custom = poolDir('custom')
    fs.mkdirSync(path.join(custom, '人物'), { recursive: true })
    fs.writeFileSync(path.join(custom, '人物', '武士.txt'), '  一位\n武士  ', 'utf8')
    fs.writeFileSync(path.join(custom, '_tags_index.json'), JSON.stringify({ '人物/武士': ['古风', '人物'] }), 'utf8')
    fs.writeFileSync(path.join(custom, '_kind_split.json'), '{}', 'utf8') // _ 开头不是提示词
    const rows = scanPrompts('custom')
    expect(rows).toHaveLength(1)
    expect(rows[0].name).toBe('人物/武士')
    expect(rows[0].tags).toEqual(['古风', '人物'])
    expect(rows[0].has_cover).toBe(false)
    // 封面 sidecar：<条>.jpg 认出来
    fs.writeFileSync(path.join(custom, '人物', '武士.jpg'), 'fake-jpeg', 'utf8')
    const withCover = scanPrompts('custom')
    expect(withCover[0].has_cover).toBe(true)
    expect(withCover[0].cover).toBe('武士.jpg')
    expect(coverOf(path.join(custom, '人物', '武士.txt'))).toBe(path.join(custom, '人物', '武士.jpg'))
    // 列表：custom 在前、presets 在后
    const presets = poolDir('presets')
    fs.writeFileSync(path.join(presets, '旧.txt'), 'x', 'utf8')
    const list = listPromptEntries()
    expect(list[0].source).toBe('custom')
    expect(list.some((r) => r.source === 'presets' && r.name === '旧')).toBe(true)
  })

  it('resolvePromptFile / readPromptText / promptPreviewTexts', () => {
    savePrompt('人物/武士', '第一段\n\n第二段很长很长'.repeat(30))
    expect(resolvePromptFile('人物/武士')).toBe(path.join(poolDir('custom'), '人物', '武士.txt'))
    expect(resolvePromptFile('presets/不在')).toBeNull() // presets 前缀认预设池
    expect(resolvePromptFile('../evil')).toBeNull() // 穿越显式拒
    expect(readPromptText('人物/武士')).toContain('第一段')
    expect(readPromptText('不在')).toBeNull()
    const previews = promptPreviewTexts(['人物/武士', '不在', ''])
    expect(Object.keys(previews)).toEqual(['人物/武士'])
    expect(previews['人物/武士'].length).toBeLessThanOrEqual(221) // 220 + 省略号
    expect(previews['人物/武士']).toContain('…')
  })

  it('splitLines：空行分段、段内折行压平、Unicode 断行族', () => {
    // \u2028 也是断行（Python splitlines 口径）：'e' 与 'f' 之间没有空行 → 同段压平
    expect(splitLines('a b\n\nc\nd\r\n\r\ne\u2028f')).toEqual(['a b', 'c d', 'e f'])
    expect(splitLines('')).toEqual([])
    expect(splitLines('\n\n')).toEqual([])
  })

  it('classifyPromptKind：强标记 1 分、弱标记半分、英文词边界按 Unicode 口径', () => {
    const videoish = '镜头运镜分镜首帧尾帧关键帧转场慢动作长镜头逐帧' // 恰好 10 分
    expect(classifyPromptKind(videoish)).toBe('video')
    expect(classifyPromptKind('一位武士站在雪地里，特写，全景')).toBe('image') // 弱标记半分不够
    // 英文标记独立出现计分（10 次 = 10 分）
    expect(classifyPromptKind('video video video video video video video video video video')).toBe('video')
    // 粘在 CJK 里不算边界命中（参照实现的 \b 里 CJK 算词字符）
    expect(classifyPromptKind('视频video镜头')).toBe('image')
    expect(classifyPromptKind('videovideovideovideovideovideovideovideovideovideo')).toBe('image')
  })

  it('isVideoPrompt / poolCounts', () => {
    expect(isVideoPrompt('video/couple/地铁')).toBe(true)
    expect(isVideoPrompt('人物/武士')).toBe(false)
    expect(poolCounts([{ name: 'a' }, { name: 'video/b' }])).toEqual({ image: 1, video: 1 })
  })

  it('migratePrompts：旧平铺搬进 custom/、旧索引跟着走、分家按正文特征', () => {
    const root = paths.promptsDir()
    fs.writeFileSync(path.join(root, '旧条目.txt'), '一段镜头运镜分镜首帧尾帧关键帧转场慢动作长镜头逐帧的文字', 'utf8')
    fs.writeFileSync(path.join(root, '图像条目.txt'), '一张图里有什么', 'utf8')
    fs.writeFileSync(path.join(root, 'tags.json'), JSON.stringify({ '旧条目': ['旧标'] }), 'utf8')
    const moved = migratePrompts()
    expect(moved.flat_moved).toBe(2)
    expect(moved.video_moved).toBe(1) // 旧条目分进 video/
    expect(fs.existsSync(path.join(poolDir('custom'), '旧条目.txt'))).toBe(false)
    expect(fs.existsSync(path.join(poolDir('custom'), 'video', '旧条目.txt'))).toBe(true)
    expect(fs.existsSync(path.join(poolDir('custom'), '图像条目.txt'))).toBe(true)
    // 旧索引键跟着分家改名：'旧条目' → 'video/旧条目'
    expect(loadTagsIndex(path.join(poolDir('custom'), '_tags_index.json'))).toEqual({ 'video/旧条目': ['旧标'] })
    const again = migratePrompts()
    expect(again.flat_moved + again.video_moved).toBe(0) // 搬完不再动
  })

  it('loadKindSplit：缺标记当从没跑过；migrateCustomPromptKinds 单独跑也认标记', () => {
    expect(loadKindSplit()).toEqual({ done_at: 0, moved: [] })
    // 标记把 done_at 推到未来：新文件也不判（只判比它新的）
    const custom = poolDir('custom')
    fs.writeFileSync(path.join(custom, '新条目.txt'), '镜头运镜分镜首帧尾帧关键帧转场慢动作长镜头逐帧', 'utf8')
    const future = Math.floor(Date.now() / 1000) + 3600
    fs.writeFileSync(path.join(custom, '_kind_split.json'), JSON.stringify({ done_at: future, moved: [] }), 'utf8')
    expect(migrateCustomPromptKinds()).toEqual([])
    expect(fs.existsSync(path.join(custom, '新条目.txt'))).toBe(true)
  })

  it('deletePrompt：正文 + 封面一起收；预设池 403', () => {
    savePrompt('要删的', 'x')
    const custom = poolDir('custom')
    fs.writeFileSync(path.join(custom, '要删的.jpg'), 'x', 'utf8')
    const removed = deletePrompt('要删的') as { removed: string[] }
    expect(removed.removed).toEqual(expect.arrayContaining(['txt', 'cover']))
    expect(fs.existsSync(path.join(custom, '要删的.txt'))).toBe(false)
    expect(fs.existsSync(path.join(custom, '要删的.jpg'))).toBe(false)
    fs.mkdirSync(poolDir('presets'), { recursive: true })
    fs.writeFileSync(path.join(poolDir('presets'), '出厂.txt'), 'x', 'utf8')
    try {
      deletePrompt('出厂')
      expect.unreachable()
    } catch (exc) {
      expect((exc as PromptError).code).toBe('prompts_readonly_pool')
    }
  })

  it('iterRandomCandidates / sampleRuntimePrompts：collections 按行拆、去重、抽样不重复', () => {
    const custom = poolDir('custom')
    fs.mkdirSync(path.join(custom, 'collections'), { recursive: true })
    fs.writeFileSync(path.join(custom, 'collections', '大集合.txt'), '第一条\n\n第二条\n', 'utf8')
    fs.writeFileSync(path.join(custom, '单条.txt'), '单条内容', 'utf8')
    const pool = iterRandomCandidates()
    expect(pool).toContain('第一条')
    expect(pool).toContain('第二条')
    expect(pool).toContain('单条内容')
    const sampled = sampleRuntimePrompts(2)
    expect(sampled).toHaveLength(2)
    expect(new Set(sampled).size).toBe(2) // 不重复
    expect(sampleRuntimePrompts(99).length).toBe(pool.length) // 池子不足全量
    expect(sampleRuntimePrompts(3, 'video')).toEqual([]) // 没有视频池条目
  })
})