/**
 * 审计读侧判据（`GET /studio/agent/audit` + core `readAudit`，设置页「Agent」档入口）：
 * 写读往返（字段逐字同源）、新在前、limit / offset 分页、文件缺 = 空清单、
 * 坏行跳过并计 skipped（明账，不静默）、limit 越界钳进 1..200（与 pagingOf 同源）。
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import * as paths from '../src/core/paths.ts'
import { auditPath, auditToolCall, readAudit } from '../src/core/agent/tools.ts'
import { createStudioHost, type StudioHost } from '../src/app.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

describe('agent 审计读侧（设置页 Agent 档入口）', () => {
  let env: EnvSnapshot
  let tmp: string
  let host: StudioHost | null = null

  beforeEach(async () => {
    env = snapshotEnv()
    tmp = makeTmpDir('agent-audit-')
    process.env.NEO_STUDIO_DATA = tmp
    process.env.APPDATA = path.join(tmp, 'anchor')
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

  function inject(url: string) {
    return host!.studio.http.app.inject({ method: 'GET', url })
  }

  it('文件缺 = 空清单（还没调用过，不是错）', async () => {
    const res = await inject('/studio/agent/audit')
    expect(res.statusCode).toBe(200)
    const body = res.json()
    expect(body.entries).toEqual([])
    expect(body.total).toBe(0)
    expect(body.skipped).toBe(0)
    expect(body.limit).toBe(50)
    expect(body.offset).toBe(0)
    expect(body.path).toBe(path.join(paths.logsDir(), 'agent-audit.jsonl'))
  })

  it('写读往返：auditToolCall 落的字段读侧逐字同源，新在前，args 是摘要不是原文', () => {
    auditToolCall('studio_info', true, 'ok', 12, { page: 'image' })
    auditToolCall('studio_prompts_save', false, 'agent_writes_disabled', 3, { name: 'x' })
    const res = readAudit(50)
    expect(res.total).toBe(2)
    expect(res.skipped).toBe(0)
    // 新在前：后写的那条排前
    expect(res.entries[0].tool).toBe('studio_prompts_save')
    expect(res.entries[0].ok).toBe(false)
    expect(res.entries[0].code).toBe('agent_writes_disabled')
    expect(res.entries[0].ms).toBe(3)
    expect(res.entries[1].tool).toBe('studio_info')
    expect(res.entries[1].ok).toBe(true)
    expect(res.entries[1].code).toBe('ok')
    // args 是 16 位摘要：原文（含参数值）不进审计
    expect(res.entries[1].args).toMatch(/^[0-9a-f]{16}$/)
    expect(JSON.stringify(res.entries)).not.toContain('image')
  })

  it('auditDetail 补遗原样交回（删除前后在场性那类）', () => {
    auditToolCall('studio_gen_presets_save', true, 'ok', 8, { name: 'p' }, { name: 'p', saved: true })
    const res = readAudit(50)
    expect(res.entries[0].detail).toEqual({ name: 'p', saved: true })
  })

  it('limit / offset 分页：offset 从最新那头数', () => {
    for (let i = 0; i < 5; i += 1) auditToolCall(`tool_${i}`, true, 'ok', 1, {})
    const page = readAudit(2, 2)
    expect(page.total).toBe(5)
    expect(page.limit).toBe(2)
    expect(page.offset).toBe(2)
    expect(page.entries.map((e) => e.tool)).toEqual(['tool_2', 'tool_1'])
    expect(readAudit(200, 0).entries).toHaveLength(5)
  })

  it('坏行跳过并计 skipped（明账，不静默）', async () => {
    auditToolCall('studio_info', true, 'ok', 1, {})
    fs.appendFileSync(auditPath(), '{not json\n', 'utf8')
    auditToolCall('studio_info', true, 'ok', 2, {})
    const body = (await inject('/studio/agent/audit?limit=10')).json()
    expect(body.total).toBe(2)
    expect(body.skipped).toBe(1)
    expect(body.entries).toHaveLength(2)
  })

  it('limit 越界钳进 1..200（与 pagingOf 同源）', async () => {
    for (let i = 0; i < 3; i += 1) auditToolCall(`tool_${i}`, true, 'ok', 1, {})
    const body = (await inject('/studio/agent/audit?limit=9999')).json()
    expect(body.limit).toBe(200)
    expect(body.entries).toHaveLength(3)
  })
})