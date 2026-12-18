/**
 * agent_mentions.test.ts —— @ 提及联动判据（提示词库 / 模型库进运行账）。
 *
 * 钉三件事：`prompt/<名>` 解析成本体正文进账（认不出显式拒）、`model/<家族>` 进账钉生成
 * 模型位、账行形态（提示词带正文、模型带钉位注记）。真词库文件由 env  tmp 隔离。
 */
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { describe, it, beforeEach } from 'vitest'
import { makeTmpDir } from './helpers/tmp.ts'
import { resolveMentions, mentionLedgerLines } from '../src/core/agent/mentions.ts'

describe('agent mentions', () => {
  let tmp: string
  beforeEach(() => { tmp = makeTmpDir() })

  it('prompt/<名>：正文进账（换行在账行压平）；认不出显式拒', () => {
    const promptsDir = path.join(tmp, 'prompts', 'custom')
    fs.mkdirSync(promptsDir, { recursive: true })
    fs.writeFileSync(path.join(promptsDir, '武士.txt'), '第一行正文\n第二行', 'utf8')
    process.env.NEO_STUDIO_DATA = tmp
    const ok = resolveMentions(['prompt/武士'])
    assert.equal(ok.failure, null)
    assert.equal(ok.rows[0].kind, 'prompt')
    assert.equal(ok.rows[0].text, '第一行正文\n第二行')
    assert.match(mentionLedgerLines(ok.rows)[0], /prompt · 第一行正文 第二行/)
    const miss = resolveMentions(['prompt/没有这条'])
    assert.equal(miss.failure?.code, 'agent_mention_prompt_missing')
    assert.deepEqual(miss.rows, [], '不给半份名单')
  })

  it('model/<家族>：进账钉生成模型位；空家族显式拒', () => {
    const ok = resolveMentions(['model/minimax_h3'])
    assert.equal(ok.failure, null)
    assert.equal(ok.rows[0].kind, 'model')
    assert.equal(ok.rows[0].name, 'minimax_h3')
    assert.match(mentionLedgerLines(ok.rows)[0], /model · role=\? · family=\?/)
    const bad = resolveMentions(['model/'])
    assert.equal(bad.failure?.code, 'agent_mention_model_missing')
  })

  it('混合提及：媒体坐标与联动位各归各的账行', () => {
    const out = resolveMentions(['model/minimax_h3', 'prompt/武士'])
    assert.equal(out.failure, null)
    assert.deepEqual(out.rows.map((row) => row.kind), ['model', 'prompt'])
  })
})