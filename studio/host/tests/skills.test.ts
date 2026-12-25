import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import * as paths from '../src/core/paths.ts'
import {
  SkillError, cleanDefaults, deleteSkill, findSkillDir, loadSkill, poolDir,
  saveSkill, scanSkills, splitFrontmatter, systemPrompt,
} from '../src/core/skills.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

describe('skills（参照实现 skills.py 的判据镜像）', () => {
  let env: EnvSnapshot
  let tmp: string

  beforeEach(() => {
    env = snapshotEnv()
    tmp = makeTmpDir('skills-')
    process.env.NEO_STUDIO_DATA = tmp
    process.env.NEO_STUDIO_PACKAGED_SKILLS = path.join(tmp, 'package')
    paths.resetPathCache()
    paths.ensureDirs()
  })

  afterEach(() => {
    restoreEnv(env)
    paths.resetPathCache()
    rmTmp(tmp)
  })

  it('splitFrontmatter：标量 / 同缩进块列表 / 一层嵌套 / 流式列表 / 引号串', () => {
    const content = [
      '---',
      'cn_name: 增强大师',
      'max_tokens: 16384',
      'tags:',
      '- 增强',
      '- 翻译',
      'nested:',
      '  inner: 值',
      'inline: [image, text]',
      'flag: true',
      '---',
      '正文第一行',
      '',
      '正文第二行',
    ].join('\n')
    const [meta, body] = splitFrontmatter(content)
    expect(meta.cn_name).toBe('增强大师')
    expect(meta.max_tokens).toBe(16384)
    expect(meta.tags).toEqual(['增强', '翻译']) // 块列表与键同缩进也认
    expect(meta.nested).toEqual({ inner: '值' })
    expect(meta.inline).toEqual(['image', 'text'])
    expect(meta.flag).toBe(true)
    expect(body).toBe('正文第一行\n\n正文第二行')
  })

  it('splitFrontmatter：值里含 --- 的引号串不被当闭合符', () => {
    const content = [
      '---',
      "my_variants:",
      "  separator: '''",
      '---',
      "'''",
      'other: x',
      '---',
      '正文',
    ].join('\n')
    const [meta, body] = splitFrontmatter(content)
    expect(meta.other).toBe('x')
    expect(body).toBe('正文')
  })

  it('splitFrontmatter：没有闭合 --- 就当没有 frontmatter，整篇是正文', () => {
    const [meta, body] = splitFrontmatter('直接就是正文\n没有头')
    expect(meta).toEqual({})
    expect(body).toBe('直接就是正文\n没有头')
  })

  it('cleanDefaults：白名单夹区间、cfg 三位、seed -1 特例、认不出的键忽略', () => {
    const out = cleanDefaults({
      family: 'qwen21',
      width: 99999, // 钳到 4096
      steps: 0, // 低于下限：整键不收
      cfg: 3.14159, // round 3 → 3.142
      seed: -1, // 特例保留
      evil: 1, // 白名单外忽略
    })
    expect(out).toEqual({ family: 'qwen21', width: 4096, cfg: 3.142, seed: -1 })
  })

  it('scanSkills：两池逐条扫，标题优先 frontmatter，预设只读', () => {
    // 自定义池一条
    const custom = path.join(poolDir('custom'), 'my-skill')
    fs.mkdirSync(custom, { recursive: true })
    fs.writeFileSync(path.join(custom, 'skill.md'), '---\ncn_name: 我的技能\ntags:\n- 增强\n---\n正文内容', 'utf8')
    fs.writeFileSync(path.join(custom, 'config.json'), JSON.stringify({ title: '配置题', defaults: { steps: 30 } }), 'utf8')
    // 预设池一条（随包只读）
    const preset = path.join(poolDir('presets'), 'p1')
    fs.mkdirSync(preset, { recursive: true })
    fs.writeFileSync(path.join(preset, 'skill.md'), '---\ncn_name: 预设技能\n---\n预设正文', 'utf8')
    // 没有 skill.md 的目录不算一条
    fs.mkdirSync(path.join(poolDir('custom'), 'empty-dir'), { recursive: true })

    const rows = scanSkills()
    expect(rows.map((r) => r.id).sort()).toEqual(['my-skill', 'p1'])
    const mine = rows.find((r) => r.id === 'my-skill')!
    expect(mine.title).toBe('我的技能') // frontmatter 优先于 config.title
    // 闭合 `---` 会被块列表当一项吞成 '--'：参照实现解析器实测就是这个行为
    // （.venv python 跑 split_frontmatter 同输入得 ['增强','--']）—— 逐字忠实，不替上游修
    expect(mine.tags).toEqual(['增强', '--'])
    expect(mine.defaults).toEqual({ steps: 30 })
    expect(mine.category).toBe('custom') // 自定义池没挑落 custom
    expect(mine.read_only).toBe(false)
    const presetRow = rows.find((r) => r.id === 'p1')!
    expect(presetRow.read_only).toBe(true)
    expect(presetRow.category).toBe('image_enhance') // 预设池缺省
  })

  it('saveSkill：新建落 slug、正文空拒、超限拒、分类白名单、预设池 403', () => {
    const saved = saveSkill({ title: 'My New Skill', body: '正文', defaults: { steps: 20 } })
    expect(saved.id).toBe('my-new-skill')
    expect(saved.source).toBe('custom')
    expect(saved.body).toBe('正文')
    expect(fs.existsSync(path.join(poolDir('custom'), 'my-new-skill', 'skill.md'))).toBe(true)

    for (const [payload, code] of [
      [{ body: '  ' }, 'skills_body_empty'],
      [{ body: 'x'.repeat(20001) }, 'skills_body_too_large'],
      [{ body: 'x', category: 'nope' }, 'skills_category_unknown'],
      [{ body: 'x', source: 'presets' }, 'skills_readonly'],
    ] as Array<[Record<string, unknown>, string]>) {
      try {
        saveSkill(payload)
        expect.unreachable(`${code} 应被拒`)
      } catch (exc) {
        expect((exc as SkillError).code, JSON.stringify(payload)).toBe(code)
      }
    }
  })

  it('saveSkill：点名写预设那一名 → 403；没带 category 沿用旧分类', () => {
    const preset = path.join(poolDir('presets'), 'locked')
    fs.mkdirSync(preset, { recursive: true })
    fs.writeFileSync(path.join(preset, 'skill.md'), '---\ncn_name: 锁\n---\n正文', 'utf8')
    try {
      saveSkill({ id: 'locked', body: 'x' })
      expect.unreachable()
    } catch (exc) {
      expect((exc as SkillError).code).toBe('skills_readonly')
    }
    saveSkill({ title: '分类卡', body: 'x', category: 'vision' })
    const first = saveSkill({ id: 'cat-card', title: '分类卡2', body: 'y', category: 'vision' })
    expect(first.id).toBe('cat-card')
    const again = saveSkill({ id: 'cat-card', title: '分类卡2', body: 'z' }) // 只改正文那一发
    expect(again.category).toBe('vision') // 不抹回 custom
  })

  it('loadSkill / systemPrompt / deleteSkill', () => {
    saveSkill({ id: 'sk', title: 'T', body: '---\ncn_name: X\n---\n真正文' })
    const loaded = loadSkill('sk')
    expect(loaded.body).toBe('真正文') // 系统位吃的是剥掉 frontmatter 的正文
    expect(String(loaded.path).endsWith('skill.md')).toBe(true)
    expect(systemPrompt('sk')).toBe('真正文')
    expect(systemPrompt('nope')).toBe('')
    try {
      loadSkill('nope')
      expect.unreachable()
    } catch (exc) {
      expect((exc as SkillError).code).toBe('skills_not_found')
    }
    expect(findSkillDir('sk')).not.toBeNull()
    const removed = deleteSkill('sk')
    expect(removed).toMatchObject({ id: 'sk', source: 'custom', removed: true })
    expect(fs.existsSync(poolDir('custom') + path.sep + 'sk')).toBe(false)
  })

  it('随包剧本技能守门：gen_preset_craft / storyboard_craft / director_craft 在预设池、task 类、只读、正文齐全', () => {
    // 钉到仓库随包池（studio/skills）；测试内覆盖 + finally 还原（照 beforeEach/afterEach 式样）。
    // 不断言精确条数：随包池会长，这里只守这几枚剧本的 frontmatter 与正文没坏。
    process.env.NEO_STUDIO_PACKAGED_SKILLS = path.resolve(
      path.dirname(fileURLToPath(import.meta.url)), '..', '..', 'skills',
    )
    paths.resetPathCache()
    try {
      for (const id of ['gen_preset_craft', 'storyboard_craft', 'director_craft']) {
        const row = scanSkills().find((item) => item.id === id)
        expect(row, `${id} 应在随包预设池里`).toBeTruthy()
        expect(row!.category).toBe('task')
        expect(row!.read_only).toBe(true)
        expect(row!.title).not.toBe('')
        expect(row!.desc).not.toBe('')
        expect(row!.tags.length).toBeGreaterThan(0)
        expect(row!.chars).toBeGreaterThanOrEqual(200)
      }
    } finally {
      process.env.NEO_STUDIO_PACKAGED_SKILLS = path.join(tmp, 'package')
      paths.resetPathCache()
    }
  })
})