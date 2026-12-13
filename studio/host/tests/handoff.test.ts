import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import crypto from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'
import * as handoff from '../src/core/handoff.ts'
import * as paths from '../src/core/paths.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

describe('handoff（参照实现 handoff.py 的判据镜像）', () => {
  let env: EnvSnapshot
  let tmp: string

  beforeEach(() => {
    env = snapshotEnv()
    tmp = makeTmpDir('handoff-')
    process.env.NEO_STUDIO_DATA = tmp
    paths.resetPathCache()
    paths.ensureDirs()
  })

  afterEach(() => {
    restoreEnv(env)
    paths.resetPathCache()
    rmTmp(tmp)
  })

  it('newToken：64 位十六进制', () => {
    const token = handoff.newToken()
    expect(token).toMatch(/^[0-9a-f]{64}$/)
    expect(handoff.newToken()).not.toBe(token)
  })

  it('writeHandoff → readHandoff：键序与 schema 逐字', () => {
    const token = handoff.newToken()
    const payload = handoff.writeHandoff(8765, 8765, token, 4242, 1)
    expect(Object.keys(payload)).toEqual([
      'schema_version', 'kind', 'token', 'token_sha256', 'app_pid',
      'backend_pid', 'generation', 'requested_port', 'port',
      'started_at_ms', 'updated_at_ms',
    ])
    expect(payload).toMatchObject({
      schema_version: handoff.SCHEMA_VERSION,
      kind: handoff.KIND,
      token,
      token_sha256: crypto.createHash('sha256').update(token).digest('hex'),
      app_pid: 1,
      backend_pid: 4242,
      generation: 1,
      requested_port: 8765,
      port: 8765,
    })
    expect(handoff.readHandoff()).toMatchObject(payload)
    // 落盘就是 run/desktop_handoff.json
    expect(fs.existsSync(paths.handoffPath())).toBe(true)
  })

  it('generation 每轮启动递增；坏文件当没有', () => {
    const token = handoff.newToken()
    expect(handoff.writeHandoff(1, 1, token).generation).toBe(1)
    expect(handoff.writeHandoff(2, 1, token).generation).toBe(2)
    expect(handoff.writeHandoff(3, 1, token).generation).toBe(3)
    fs.writeFileSync(paths.handoffPath(), '{oops', 'utf8')
    expect(handoff.readHandoff()).toEqual({})
    expect(handoff.nextGeneration()).toBe(1)
    fs.writeFileSync(paths.handoffPath(), '[1,2]', 'utf8')
    expect(handoff.readHandoff()).toEqual({})
  })

  it('clearHandoff：删掉；不在也不炸', () => {
    handoff.writeHandoff(1, 1, handoff.newToken())
    handoff.clearHandoff()
    expect(fs.existsSync(paths.handoffPath())).toBe(false)
    handoff.clearHandoff() // 再来一发不炸
  })
})