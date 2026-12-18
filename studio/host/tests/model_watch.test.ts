/**
 * model_watch.test.ts —— 模型根加删改监听判据。
 *
 * 钉三件事：加文件（rename 事件）防抖后作废清单并落诊断环一行；内容写（change）
 * 不触发；watch 不起来（根不存在）不炸宿主。
 */
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { describe, it, beforeEach, afterEach } from 'vitest'
import { makeTmpDir } from './helpers/tmp.ts'
import { startModelWatch, stopModelWatch } from '../src/core/model_watch.ts'
import { logTail, resetDiagLog } from '../src/core/diag_log.ts'

const sleep = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms))

describe('model watch', () => {
  let tmp: string
  beforeEach(() => {
    tmp = makeTmpDir()
    resetDiagLog()
    process.env.NEO_MODEL_ROOT = path.join(tmp, 'models')
    fs.mkdirSync(process.env.NEO_MODEL_ROOT as string, { recursive: true })
  })
  afterEach(() => {
    stopModelWatch()
    delete process.env.NEO_MODEL_ROOT
  })

  it('加文件 → 防抖后作废清单并落环一行', async () => {
    startModelWatch()
    fs.writeFileSync(path.join(process.env.NEO_MODEL_ROOT as string, 'new.safetensors'), 'x')
    await sleep(2500)
    const line = logTail(50).find((row) => row.text.includes('model root changed'))
    assert.ok(line !== undefined, '加文件没落作废环行')
    assert.match(String(line?.text), /new\.safetensors/)
  })

  it('内容写不触发；根不存在不炸', async () => {
    // 先放好文件（watch 前落盘，不产生 add 事件），再 watch 后只改内容
    fs.writeFileSync(path.join(process.env.NEO_MODEL_ROOT as string, 'keep.bin'), 'a')
    startModelWatch()
    fs.writeFileSync(path.join(process.env.NEO_MODEL_ROOT as string, 'keep.bin'), 'bb')
    await sleep(2000)
    assert.ok(!logTail(50).some((row) => row.text.includes('model root changed')),
      '内容写（change）不该值一次作废')
    stopModelWatch()
    process.env.NEO_MODEL_ROOT = path.join(tmp, 'missing')
    startModelWatch() // 根不存在：落回 TTL 口径，不炸
    stopModelWatch()
  })
})