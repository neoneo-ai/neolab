/**
 * 阶段 0 决策门之一：内置 `node:sqlite` 在本机 Node 上可用 ——
 * 批次 3 的 task_center（tasks.db，schema 原样保留）全押在这一枚上，先验后走。
 */
import { DatabaseSync } from 'node:sqlite'
import { describe, expect, it } from 'vitest'
import path from 'node:path'
import { makeTmpDir, rmTmp } from './helpers/tmp.ts'

describe('node:sqlite（决策门）', () => {
  it('建库 / 建表 / 插入 / 查询 / 关闭全通', () => {
    const tmp = makeTmpDir('sqlite-')
    try {
      const file = path.join(tmp, 'tasks.db')
      const db = new DatabaseSync(file)
      db.exec('CREATE TABLE tasks (id INTEGER PRIMARY KEY, job_id TEXT, status TEXT)')
      const ins = db.prepare('INSERT INTO tasks (job_id, status) VALUES (?, ?)')
      ins.run('j1', 'queued')
      ins.run('j2', 'done')
      const rows = db.prepare('SELECT * FROM tasks ORDER BY id').all() as Array<Record<string, unknown>>
      expect(rows).toEqual([
        { id: 1, job_id: 'j1', status: 'queued' },
        { id: 2, job_id: 'j2', status: 'done' },
      ])
      const upd = db.prepare('UPDATE tasks SET status = ? WHERE job_id = ?')
      expect(upd.run('failed', 'j1').changes).toBe(1)
      db.close()
    } finally {
      rmTmp(tmp)
    }
  })
})