/** 出处写侧判据：嵌进去要读得回（读侧契约的镜像），嵌不进不抛。 */
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { describe, expect, it } from 'vitest'
import { embedMp4Provenance, readProvenance } from '../src/core/provenance.ts'

/** 最小 mp4 形状：ftyp + moov(mvhd) + mdat —— 读侧只认 moov 下的 uuid box。 */
function fakeMp4(): Buffer {
  const box = (type: string, body: Buffer = Buffer.alloc(0)): Buffer => {
    const head = Buffer.alloc(8)
    head.writeUInt32BE(8 + body.length)
    head.write(type, 4, 'latin1')
    return Buffer.concat([head, body])
  }
  return Buffer.concat([
    box('ftyp', Buffer.from('isom')),
    box('moov', box('mvhd', Buffer.alloc(8))),
    box('mdat', Buffer.from('video-bytes')),
  ])
}

describe('provenance 写侧（mp4 补嵌）', () => {
  it('嵌进去读得回：信封 request 原样，音视频字节不动', async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'prov-'))
    const file = path.join(dir, 'a.mp4')
    fs.writeFileSync(file, fakeMp4())
    expect(await readProvenance(file)).toBeNull()
    expect(await embedMp4Provenance(file, { prompt: '美女跳舞', width: 640, provider: 'tela' })).toBe(true)
    const env = await readProvenance(file)
    expect(env?.request).toMatchObject({ prompt: '美女跳舞', width: 640, provider: 'tela' })
    expect(fs.readFileSync(file).includes(Buffer.from('video-bytes'))).toBe(true)
    fs.rmSync(dir, { recursive: true, force: true })
  })

  it('坏文件不砸页面：追尾补嵌不验容器（回 true），读侧扫不出盒子照旧 null', async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'prov-'))
    const file = path.join(dir, 'b.mp4')
    fs.writeFileSync(file, Buffer.from('not-a-mp4-at-all'))
    // 写侧是追加一条顶层盒子，不解析容器：坏文件也回 true（追加成功）；
    // 读侧按盒游走扫不出信封，给 null —— 页面那侧读不出出处是事实，不编。
    expect(await embedMp4Provenance(file, { a: 1 })).toBe(true)
    expect(await readProvenance(file)).toBeNull()
    fs.rmSync(dir, { recursive: true, force: true })
  })

  it('重复嵌不叠坏：读侧认先命中的那份 uuid box（不抛、形状不坏）', async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'prov-'))
    const file = path.join(dir, 'c.mp4')
    fs.writeFileSync(file, fakeMp4())
    expect(await embedMp4Provenance(file, { round: 1 })).toBe(true)
    expect(await embedMp4Provenance(file, { round: 2 })).toBe(true)
    const env = await readProvenance(file)
    expect(env?.request).toMatchObject({ round: 1 })
    fs.rmSync(dir, { recursive: true, force: true })
  })
})