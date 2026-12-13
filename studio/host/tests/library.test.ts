import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import * as paths from '../src/core/paths.ts'
import {
  freshDirMarker, inputs, nextUploadSeq, outputs, uploads,
} from '../src/core/library.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

describe('library（参照实现 library.py 的判据镜像）', () => {
  let env: EnvSnapshot
  let tmp: string

  beforeEach(() => {
    env = snapshotEnv()
    tmp = makeTmpDir('library-')
    process.env.NEO_STUDIO_DATA = tmp
    paths.resetPathCache()
    paths.ensureDirs()
  })

  afterEach(() => {
    restoreEnv(env)
    paths.resetPathCache()
    rmTmp(tmp)
  })

  it('inputs：白名单内落清单，modified 降序，limit 截断', () => {
    const root = paths.inputRoot()
    const old = new Date(Date.now() - 7200_000)
    const now = new Date()
    fs.writeFileSync(path.join(root, '0001-a.png'), 'a', 'utf8')
    fs.writeFileSync(path.join(root, '0002-b.mp4'), 'bb', 'utf8')
    fs.writeFileSync(path.join(root, '0003-c.exe'), 'c', 'utf8') // 白名单外
    fs.writeFileSync(path.join(root, 'note.txt'), 'n', 'utf8') // 白名单外
    fs.mkdirSync(path.join(root, 'subdir'), { recursive: true }) // 目录不算
    fs.utimesSync(path.join(root, '0001-a.png'), old, old)
    fs.utimesSync(path.join(root, '0002-b.mp4'), now, now)

    const items = inputs()
    expect(items.map((i) => i.name)).toEqual(['0002-b.mp4', '0001-a.png'])
    expect(items[0].size).toBe(2)
    expect(items[0].ext).toBe('.mp4')
    expect(Number.isInteger(items[0].modified)).toBe(true)
    expect(inputs(1)).toHaveLength(1)
    expect(inputs(-5)).toEqual([])
    expect(uploads()).toEqual(items) // 旧名同口径
  })

  it('outputs：产物表白名单含 json，浏览表不含 exe', () => {
    const root = paths.outRoot()
    fs.writeFileSync(path.join(root, 'job.png'), 'p', 'utf8')
    fs.writeFileSync(path.join(root, 'job.json'), '{}', 'utf8')
    fs.writeFileSync(path.join(root, 'run.exe'), 'e', 'utf8')
    expect(outputs().map((i) => i.name).sort()).toEqual(['job.json', 'job.png'])
  })

  it('根不在：给空表不炸', () => {
    process.env.NEO_STUDIO_DATA = path.join(tmp, 'nowhere')
    paths.resetPathCache()
    expect(inputs()).toEqual([])
    expect(outputs()).toEqual([])
    expect(nextUploadSeq()).toBe(1)
  })

  it('nextUploadSeq：按现有序号前缀顺延', () => {
    const root = paths.inputRoot()
    expect(nextUploadSeq()).toBe(1)
    fs.writeFileSync(path.join(root, '0001-a.png'), 'a', 'utf8')
    fs.writeFileSync(path.join(root, '0007-b.png'), 'b', 'utf8')
    fs.writeFileSync(path.join(root, 'no-seq.png'), 'c', 'utf8')
    expect(nextUploadSeq()).toBe(8)
  })

  it('freshDirMarker：当前时刻（秒）', () => {
    const before = Date.now() / 1000 - 1
    const marker = freshDirMarker()
    expect(marker).toBeGreaterThanOrEqual(before)
    expect(marker).toBeLessThanOrEqual(Date.now() / 1000 + 1)
  })
})