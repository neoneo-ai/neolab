import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import { LOG_RING, logFilePath, logLine, logTail, resetDiagLog } from '../src/core/diag_log.ts'
import * as paths from '../src/core/paths.ts'
import { createStudioHost } from '../src/app.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

describe('diag_log（监控页日志面板的数据源：内存环 + studio.log 落盘）', () => {
  let env: EnvSnapshot
  let tmp: string

  beforeEach(() => {
    env = snapshotEnv()
    tmp = makeTmpDir('diag-log-')
    process.env.NEO_STUDIO_DATA = tmp
    paths.resetPathCache()
    paths.ensureDirs()
    resetDiagLog()
  })

  afterEach(() => {
    restoreEnv(env)
    paths.resetPathCache()
    rmTmp(tmp)
    resetDiagLog()
  })

  it('logTail：旧的在前、只给最近 N 条；环有上限（500 条）', () => {
    for (let i = 0; i < LOG_RING + 50; i += 1) logLine('info', 'engine', `line ${i}`)
    const tail = logTail(80)
    expect(tail.length).toBe(80)
    expect(tail[0].text).toBe(`line ${LOG_RING + 50 - 80}`)
    expect(tail[tail.length - 1].text).toBe(`line ${LOG_RING + 49}`)
    expect(logTail(0).length).toBe(1)
    expect(logTail(99999).length).toBe(LOG_RING)
  })

  it('logLine：空文案不进环；来源缺省 host；换行折成一行、超长截断', () => {
    logLine('error', '', '  ')
    expect(logTail(10)).toHaveLength(0)
    logLine('warn', '', 'multi\nline   text')
    logLine('info', 'tela', 'x'.repeat(5000))
    const lines = logTail(10)
    expect(lines).toHaveLength(2)
    expect(lines[0].source).toBe('host')
    expect(lines[0].text).toBe('multi line   text')
    expect(lines[0].level).toBe('warn')
    expect(lines[1].source).toBe('tela')
    expect(lines[1].text.length).toBe(4001)
    expect(lines[1].text.endsWith('…')).toBe(true)
  })

  it('落盘：<数据根>/logs/studio.log 逐行追加（时间戳 + 档位 + 来源 + 文案）', () => {
    logLine('error', 'comfyui', 'ComfyUI 连不上：http://127.0.0.1:8188')
    logLine('info', 'engine', '引擎就绪')
    const file = logFilePath()
    expect(file).toBe(path.join(tmp, 'logs', 'studio.log'))
    const raw = fs.readFileSync(file, 'utf8')
    const rows = raw.trim().split('\n')
    expect(rows).toHaveLength(2)
    expect(rows[0]).toMatch(/^\d{4}-\d{2}-\d{2}T[\d:.]+Z \[error\] \[comfyui\] ComfyUI 连不上：http:\/\/127\.0\.0\.1:8188$/)
    expect(rows[1]).toMatch(/\[info\] \[engine\] 引擎就绪$/)
  })

  it('路由：GET /studio/logs 回环里的最近几条 + 落盘路径', async () => {
    logLine('error', 'tela', '[tela] 提交失败：nope')
    const host = await createStudioHost({})
    try {
      const inject = host.studio.http.app.inject.bind(host.studio.http.app)
      const res = await inject({ method: 'GET', url: '/studio/logs?tail=10' })
      expect(res.statusCode).toBe(200)
      const body = res.json() as { lines: Array<{ level: string; source: string; text: string }>; path: string }
      expect(body.path).toBe(logFilePath())
      const hit = body.lines.find((line) => line.source === 'tela')
      expect(hit?.text).toBe('[tela] 提交失败：nope')
      const clamped = await inject({ method: 'GET', url: '/studio/logs?tail=99999' })
      expect(clamped.statusCode).toBe(200)
    } finally {
      await host.close()
    }
  })
})