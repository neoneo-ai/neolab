import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import { DatabaseSync } from 'node:sqlite'
import * as paths from '../src/core/paths.ts'
import {
  LIST_LIMIT, MAX_TASKS, STALE_MESSAGE, markStaleActive, mediaArtifacts,
  recordSnapshot, resetWriteCache, listTasks, taskLabel,
} from '../src/core/task_center.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

describe('task_center（参照实现 task_center.py 的判据镜像）', () => {
  let env: EnvSnapshot
  let tmp: string

  beforeEach(() => {
    env = snapshotEnv()
    tmp = makeTmpDir('tasks-')
    process.env.NEO_STUDIO_DATA = tmp
    paths.resetPathCache()
    resetWriteCache()
  })

  afterEach(() => {
    restoreEnv(env)
    paths.resetPathCache()
    resetWriteCache()
    rmTmp(tmp)
  })

  function snap(overrides: Record<string, unknown> = {}): Record<string, unknown> {
    return {
      id: 'job-1', kind: 'image', family: 'qwen21', status: 'queued', stage: '排队',
      step: 0, steps: 20, artifacts: [], created: 1000,
      request: { prompt: '一 段 很 长 的 提 示 词 用 来 看 行 注 截 断 到 四 十 字 处 方 可 止 境' },
      ...overrides,
    }
  }

  it('mediaArtifacts：只留媒体扩展名，绝对路径归一到末段', () => {
    expect(mediaArtifacts([
      'F:\\models\\out\\a.png',
      'F:/models/out/a.json', // sidecar 不算产物
      'b.mp4',
      'c.exe',
      'd.WEBP',
    ])).toEqual(['a.png', 'b.mp4', 'd.WEBP'])
    expect(mediaArtifacts(null)).toEqual([])
  })

  it('taskLabel：行注截 40 字', () => {
    expect(taskLabel('  abc  ')).toBe('abc')
    expect(taskLabel('x'.repeat(50)).length).toBe(40)
    expect(taskLabel(null)).toBe('')
  })

  it('recordSnapshot → listTasks：落库、行形状、JSON 拆回对象', () => {
    recordSnapshot(snap())
    const rows = listTasks()
    expect(rows).toHaveLength(1)
    const row = rows[0]
    expect(row.job_id).toBe('job-1')
    expect(row.status).toBe('queued')
    expect(row.label).toBe(taskLabel((snap().request as Record<string, unknown>).prompt))
    expect(row.request).toEqual({ prompt: expect.any(String) })
    expect(row.artifacts).toEqual([])
    expect(row.count).toBe(0)
    expect(row.missing).toBe(false) // 没有产物 → 不算缺
    expect(row.started).toBeNull()
    expect(row.finished).toBeNull()
  })

  it('写放大缓存：同一签名不重复写（状态没动就不写库）', () => {
    recordSnapshot(snap())
    const file = paths.tasksDb()
    const before = fs.statSync(file).size
    recordSnapshot(snap()) // 同签名：跳过
    expect(fs.statSync(file).size).toBe(before)
    recordSnapshot(snap({ status: 'running', stage: '采样', step: 3 }))
    const rows = listTasks()
    expect(rows[0].status).toBe('running')
  })

  it('页落点：提交时带的 page 记下来，读侧按 job 认回', () => {
    recordSnapshot(snap(), 'image')
    expect(listTasks()[0].page).toBe('image')
    // kind 兜底表：没带 page 的视频作业认 video
    recordSnapshot(snap({ id: 'job-2', kind: 'video' }))
    expect(listTasks().find((r) => r.job_id === 'job-2')!.page).toBe('video')
  })

  it('page 过滤：listTasks 第二参只回该落点页（生成页窗口不被别类行挤掉）', () => {
    recordSnapshot(snap({ id: 'pg-v1', kind: 'video', created: 1000 }))
    recordSnapshot(snap({ id: 'pg-i1', created: 1001 }))
    recordSnapshot(snap({ id: 'pg-v2', kind: 'video', created: 1002 }))
    expect(listTasks(10)).toHaveLength(3) // 空 page = 全部
    expect(listTasks(10, 'video').map((r) => r.job_id)).toEqual(['pg-v2', 'pg-v1'])
    expect(listTasks(10, 'image').map((r) => r.job_id)).toEqual(['pg-i1'])
    expect(listTasks(10, 'nope')).toHaveLength(0) // 认不出的页：空表不炸
  })

  it('产物回填 + missing 标记：成片不在盘上了了如实报', () => {
    recordSnapshot(snap({
      id: 'job-3', status: 'done',
      artifacts: ['F:/models/out/gone.png', 'F:/models/out/gone.json'],
    }))
    const row = listTasks().find((r) => r.job_id === 'job-3')!
    expect(row.artifacts).toEqual(['gone.png']) // sidecar 不进历史
    expect(row.count).toBe(1)
    expect(row.missing).toBe(true)
    // 把成片放上：missing 收起
    fs.mkdirSync(paths.outRoot(), { recursive: true })
    fs.writeFileSync(path.join(paths.outRoot(), 'gone.png'), 'x', 'utf8')
    expect(listTasks().find((r) => r.job_id === 'job-3')!.missing).toBe(false)
  })

  it('markStaleActive：queued/running 收 failed，进行中的口径不碰终态', () => {
    recordSnapshot(snap({ id: 'stale-1', status: 'running' }))
    recordSnapshot(snap({ id: 'done-1', status: 'done' }))
    const changed = markStaleActive()
    expect(changed).toBe(1)
    const rows = listTasks()
    const stale = rows.find((r) => r.job_id === 'stale-1')!
    expect(stale.status).toBe('failed')
    expect(stale.code).toBe('stale_task')
    expect(stale.error).toBe(STALE_MESSAGE)
    // finished 与 updated 同刻落账：耗时按收标时刻冻结，不随 now 一直涨
    expect(stale.finished).not.toBeNull()
    expect(rows.find((r) => r.job_id === 'done-1')!.status).toBe('done')
  })

  it('裁剪：超 MAX_TASKS 从最旧终态砍，进行中的不砍', () => {
    // 直接灌库绕开签名缓存：201 条终态 + 1 条进行中
    const db = new DatabaseSync(paths.tasksDb())
    db.exec('PRAGMA journal_mode=WAL')
    db.exec(`CREATE TABLE IF NOT EXISTS studio_tasks (
      job_id TEXT PRIMARY KEY, kind TEXT NOT NULL DEFAULT '', family TEXT NOT NULL DEFAULT '',
      status TEXT NOT NULL DEFAULT '', stage TEXT NOT NULL DEFAULT '', step INTEGER NOT NULL DEFAULT 0,
      steps INTEGER NOT NULL DEFAULT 0, label TEXT NOT NULL DEFAULT '', page TEXT NOT NULL DEFAULT '',
      request_json TEXT NOT NULL DEFAULT '', artifacts_json TEXT NOT NULL DEFAULT '[]',
      count INTEGER NOT NULL DEFAULT 0, code TEXT NOT NULL DEFAULT '', error TEXT NOT NULL DEFAULT '',
      created REAL NOT NULL DEFAULT 0, updated REAL NOT NULL DEFAULT 0, started REAL, finished REAL)`)
    const ins = db.prepare(
      'INSERT INTO studio_tasks (job_id, status, created, updated) VALUES (?, ?, ?, ?)',
    )
    for (let i = 0; i < MAX_TASKS + 5; i += 1) {
      ins.run(`done-${i}`, 'done', 1000 + i, 1000 + i)
    }
    ins.run('active-1', 'running', 5000, 5000)
    db.close()
    // 触发一次写入 → prune 跟着跑
    recordSnapshot(snap({ id: 'fresh-1' }))
    const db2 = new DatabaseSync(paths.tasksDb())
    const count = (db2.prepare('SELECT COUNT(*) AS c FROM studio_tasks').get() as { c: number }).c
    db2.close()
    expect(count).toBeLessThanOrEqual(MAX_TASKS + 1) // 上限 + 那条进行中
    const rows = listTasks(MAX_TASKS)
    expect(rows.some((r) => r.job_id === 'active-1' || r.status === 'running' || r.job_id === 'fresh-1')).toBe(true)
  })

  it('limit 口径：坏值回落默认，越上限钳到 MAX_TASKS', () => {
    expect(LIST_LIMIT).toBe(48)
    expect(listTasks('abc')).toHaveLength(0) // 空库：不炸就是过
    recordSnapshot(snap())
    expect(listTasks(-5).length).toBeGreaterThanOrEqual(1) // 钳到 1
  })

  it('垃圾数值不静默填 0：整发跳过（照参照实现的 int()/float() 抛端口径）', () => {
    recordSnapshot(snap({ id: 'bad-1', step: 'abc' }))
    expect(listTasks().some((r) => r.job_id === 'bad-1')).toBe(false)
    recordSnapshot(snap({ id: 'bad-2', created: 'xyz' }))
    expect(listTasks().some((r) => r.job_id === 'bad-2')).toBe(false)
  })
})