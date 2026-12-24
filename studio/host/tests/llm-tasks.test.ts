/**
 * llm-tasks.ts 判据（纯逻辑）：从 llm.ts 拆出来的任务层——系统位装配 + 镜头表解析
 * + 反推语言位。
 *
 * 镜头表 fixture 与 web lib/storyboard.ts 共用一份（parity：同一份 fixture 两份解析器
 * 出同一 items；web 侧判据在 tests/js/storyboard.test.mjs，host 侧在这）。
 * 跑法：cd host && npm test
 */
import { describe, expect, it } from 'vitest'
import * as tasks from '../src/core/llm-tasks.ts'
import { LlmError } from '../src/core/llm.ts'

describe('llm-tasks（任务层：系统位 + 镜头表解析 + 反推语言位）', () => {
  it('systemFor / TASK_SYSTEMS：出厂模板、chat 空、镜头表档与散文档档并存', () => {
    expect(tasks.systemFor('chat')).toBe('')
    expect(tasks.systemFor('enhance')).toContain('提示词工程师')
    expect(tasks.systemFor('storyboard_shots')).toContain('JSON 数组')
    expect(tasks.TASK_SYSTEMS.storyboard).toContain('镜头脚本')
    expect(tasks.TASK_SYSTEMS.storyboard_shots).toContain('JSON 数组')
    expect(tasks.STORYBOARD_SHOTS_SYSTEM).toContain('特写')
  })

  it('parseStoryboardShots：形状闸与归一（围栏 / 前言 / 坏行 / 枚举 / 钳制 / 截断）', () => {
    const good = JSON.stringify([
      { plot: '站台上，女孩回头。', size: '中景', camera: '缓推', duration_sec: 5 },
      { plot: '她的眼睛特写。', size: '特写', camera: '手持', duration_sec: '4' },
    ])
    const shots = tasks.parseStoryboardShots(good)
    expect(shots).toHaveLength(2)
    expect(shots[0]).toEqual({ plot: '站台上，女孩回头。', size: '中景', camera: '缓推', duration_sec: 5 })
    expect(shots[1].duration_sec).toBe(4) // 字符串数字 → 整数
    // 围栏与前言：都容
    expect(tasks.parseStoryboardShots('```json\n' + good + '\n```')).toHaveLength(2)
    expect(tasks.parseStoryboardShots('好的，以下是镜头表：\n' + good)).toHaveLength(2)
    // 坏行跳过、能用的留下
    const mixed = JSON.stringify([{ plot: '' }, { plot: 'x', size: '特写' }, 'str', null])
    expect(tasks.parseStoryboardShots(mixed)).toHaveLength(1)
    // size 认不出 → 空；duration 钳 1-3600、缺省落 5
    const norm = tasks.parseStoryboardShots(JSON.stringify([
      { plot: 'x', size: '大头', camera: '', duration_sec: 9999 },
      { plot: 'y' },
      { plot: 'z', duration_sec: 0 },
    ]))
    expect(norm[0].size).toBe('')
    expect(norm[0].duration_sec).toBe(3600)
    expect(norm[1]).toEqual({ plot: 'y', size: '', camera: '', duration_sec: 5 })
    expect(norm[2].duration_sec).toBe(1)
    // 超上限截断
    expect(tasks.parseStoryboardShots(JSON.stringify(
      Array.from({ length: 40 }, (_, i) => ({ plot: `p${i}` })),
    ))).toHaveLength(tasks.SHOTS_MAX)
    // 坏形状显式（不静默回落散文）
    for (const bad of ['', 'not json', '{}', '[]', '[1,2]', '[{"plot":""}]']) {
      let code = ''
      try {
        tasks.parseStoryboardShots(bad)
      } catch (exc) {
        code = exc instanceof LlmError ? exc.code : 'other'
      }
      expect(code, bad).toBe('llm_storyboard_invalid')
    }
  })

  it('reverseSystem / normalizeReverseLang：语言位', () => {
    expect(tasks.reverseSystem('reverse', 'zh')).toContain('中文质量词')
    expect(tasks.reverseSystem('reverse_video', 'en')).toContain('cinematic')
    expect(tasks.normalizeReverseLang('EN')).toBe('en')
    expect(tasks.normalizeReverseLang('fr')).toBe('zh')
  })
})