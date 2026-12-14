/**
 * provenance 读侧判据：fixture = 引擎 Python 侧真实写出的产物（PNG 文本 chunk、
 * MP4 moov/udta 的 uuid box）—— 这份测试钉住的是**跨语言契约**（键名 / UUID / 信封
 * 与 engine core/provenance.py 逐字一致，两侧各钉一边）；合成段覆盖 tEXt / zTXt /
 * iTXt 三种 chunk、uuid 直挂 moov、坏文件 / 截断 / 错信封。
 * 路由判据（GET /studio/media/provenance）走 fastify.inject，不占端口。
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import zlib from 'node:zlib'
import * as paths from '../src/core/paths.ts'
import * as provenance from '../src/core/provenance.ts'
import { createStudioHost, type StudioHost } from '../src/app.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

const FIXTURES = path.join(import.meta.dirname, 'fixtures')

const ENVELOPE = JSON.stringify({ v: 1, request: { prompt: '一只在雨里的猫，写实', seed: 7 } })

/* ---------------- 合成件工具（CRC 不校验：读侧与引擎侧都不看 CRC） ---------------- */

function box(type: string, payload: Buffer): Buffer {
  const len = Buffer.alloc(4)
  len.writeUInt32BE(8 + payload.length)
  return Buffer.concat([len, Buffer.from(type, 'latin1'), payload])
}

/** PNG chunk 与 MP4 box 不是一回事：长度字段只覆盖数据段，尾巴还有一枚 4 字节 CRC
 *  （读侧与引擎侧都不校验 CRC，合成件补零即可）。 */
function chunk(type: string, data: Buffer): Buffer {
  const len = Buffer.alloc(4)
  len.writeUInt32BE(data.length)
  return Buffer.concat([len, Buffer.from(type, 'latin1'), data, Buffer.alloc(4)])
}

function uuidBox(payload: string, uuid: Buffer = provenance.META_UUID): Buffer {
  return box('uuid', Buffer.concat([uuid, Buffer.from(payload, 'utf8')]))
}

function textData(keyword: string, text: string): Buffer {
  return Buffer.concat([Buffer.from(keyword, 'utf8'), Buffer.from([0]), Buffer.from(text, 'utf8')])
}

function synthPng(chunks: Buffer[]): Buffer {
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    ...chunks,
  ])
}

async function writeTmp(name: string, data: Buffer): Promise<string> {
  const dir = makeTmpDir('provenance-reader-')
  const file = path.join(dir, name)
  fs.writeFileSync(file, data)
  return file
}

/* ---------------- 引擎 fixture（跨语言契约） ---------------- */

describe('provenance reader：引擎写出的产物', () => {
  it('PNG：读回引擎内嵌的 request（iTXt 压缩位路径）', async () => {
    const env = await provenance.readProvenance(path.join(FIXTURES, 'provenance_demo.png'))
    expect(env).not.toBeNull()
    expect(env!.v).toBe(1)
    expect(env!.request.prompt).toBe('一只在雨里的猫，写实')
    expect(env!.request.seed).toBe(42)
  })

  it('MP4：读回引擎内嵌的 request（moov/udta 的 uuid box）', async () => {
    const env = await provenance.readProvenance(path.join(FIXTURES, 'provenance_demo.mp4'))
    expect(env).not.toBeNull()
    expect(env!.v).toBe(1)
    expect(env!.request.prompt).toBe('一只在雨里的猫，写实')
    expect(env!.request.seed).toBe(5)
  })
})

/* ---------------- PNG 合成件：三种 chunk 都认 ---------------- */

describe('provenance reader：PNG 文本 chunk', () => {
  it('tEXt（原样）', async () => {
    const f = await writeTmp('a.png', synthPng([
      chunk('IHDR', Buffer.alloc(13)),
      chunk('tEXt', textData('neolab', ENVELOPE)),
      chunk('IEND', Buffer.alloc(0)),
    ]))
    const env = await provenance.readProvenance(f)
    expect(env?.request.seed).toBe(7)
  })

  it('zTXt（zlib 压缩）', async () => {
    const f = await writeTmp('b.png', synthPng([
      chunk('tEXt', textData('other', '{"v":1,"request":{"seed":999}}')),
      chunk('zTXt', Buffer.concat([
        Buffer.from('neolab\0', 'utf8'),
        Buffer.from([0]),
        zlib.deflateSync(Buffer.from(ENVELOPE, 'utf8')),
      ])),
      chunk('IEND', Buffer.alloc(0)),
    ]))
    const env = await provenance.readProvenance(f)
    expect(env?.request.seed).toBe(7)
  })

  it('iTXt（压缩位 / 不压缩位都认）', async () => {
    const iTxt = (flag: number, body: Buffer): Buffer => Buffer.concat([
      Buffer.from('neolab\0', 'utf8'),
      Buffer.from([flag, 0]),
      Buffer.from('zh\0', 'utf8'),          // language tag
      Buffer.from([0]),                       // translated keyword（空）
      body,
    ])
    const f = await writeTmp('c.png', synthPng([
      chunk('iTXt', iTxt(1, zlib.deflateSync(Buffer.from(ENVELOPE, 'utf8')))),
      chunk('IEND', Buffer.alloc(0)),
    ]))
    expect((await provenance.readProvenance(f))?.request.seed).toBe(7)

    const g = await writeTmp('d.png', synthPng([
      chunk('iTXt', iTxt(0, Buffer.from(ENVELOPE, 'utf8'))),
      chunk('IEND', Buffer.alloc(0)),
    ]))
    expect((await provenance.readProvenance(g))?.request.seed).toBe(7)
  })

  it('没嵌过 / 坏块 / 坏形状都读不出（null，不抛）', async () => {
    const plain = await writeTmp('plain.png', synthPng([
      chunk('IHDR', Buffer.alloc(13)),
      chunk('IEND', Buffer.alloc(0)),
    ]))
    expect(await provenance.readProvenance(plain)).toBeNull()

    const badZlib = await writeTmp('bad.png', synthPng([
      chunk('zTXt', Buffer.concat([
        Buffer.from('neolab\0\0', 'utf8'),
        Buffer.from([0xff, 0xfe, 0xfd]),
      ])),
      chunk('IEND', Buffer.alloc(0)),
    ]))
    expect(await provenance.readProvenance(badZlib)).toBeNull()

    const badShape = await writeTmp('shape.png', synthPng([
      chunk('tEXt', textData('neolab', '{"foo": 1}')),
      chunk('IEND', Buffer.alloc(0)),
    ]))
    expect(await provenance.readProvenance(badShape)).toBeNull()
  })
})

/* ---------------- MP4 合成件：uuid 直挂 / udta 内 / 坏文件 ---------------- */

describe('provenance reader：MP4 盒结构', () => {
  it('uuid 在 udta 里（引擎注入的落点）与直挂 moov 都认', async () => {
    const inUdta = Buffer.concat([
      box('ftyp', Buffer.from('isom')),
      box('moov', Buffer.concat([
        box('mvhd', Buffer.alloc(8)),
        box('udta', Buffer.concat([box('meta', Buffer.alloc(4)), uuidBox(ENVELOPE)])),
      ])),
    ])
    expect((await provenance.readProvenance(await writeTmp('e.mp4', inUdta)))?.request.seed).toBe(7)

    const direct = Buffer.concat([
      box('ftyp', Buffer.from('isom')),
      box('moov', Buffer.concat([box('mvhd', Buffer.alloc(8)), uuidBox(ENVELOPE)])),
    ])
    expect((await provenance.readProvenance(await writeTmp('f.mp4', direct)))?.request.seed).toBe(7)
  })

  it('截断 / 错 UUID / 无 moov / 非媒体扩展名都读不出', async () => {
    const good = Buffer.concat([
      box('ftyp', Buffer.from('isom')),
      box('moov', box('udta', uuidBox(ENVELOPE))),
    ])
    expect(await provenance.readProvenance(await writeTmp('g.mp4', good.subarray(0, good.length - 10)))).toBeNull()
    const wrongUuid = Buffer.concat([
      box('ftyp', Buffer.from('isom')),
      box('moov', box('udta', uuidBox(ENVELOPE, Buffer.alloc(16, 0xab)))),
    ])
    expect(await provenance.readProvenance(await writeTmp('h.mp4', wrongUuid))).toBeNull()
    expect(await provenance.readProvenance(await writeTmp('i.mp4', box('ftyp', Buffer.from('isom'))))).toBeNull()
    expect(await provenance.readProvenance(await writeTmp('j.txt', good))).toBeNull()
    expect(await provenance.readProvenance(path.join(FIXTURES, 'nope.png'))).toBeNull()
  })
})

/* ---------------- 路由（fastify.inject） ---------------- */

describe('GET /studio/media/provenance（路由）', () => {
  let env: EnvSnapshot
  let tmp: string
  let host: StudioHost | null = null

  beforeEach(async () => {
    env = snapshotEnv()
    tmp = makeTmpDir('provenance-route-')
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

  it('id 指到内嵌产物 → 200 带 request（引擎 fixture 原样回）', async () => {
    const out = paths.outRoot()
    fs.mkdirSync(out, { recursive: true })
    fs.copyFileSync(path.join(FIXTURES, 'provenance_demo.png'), path.join(out, 'demo.png'))
    const res = await inject(`/studio/media/provenance?id=${encodeURIComponent('output/demo.png')}`)
    expect(res.statusCode).toBe(200)
    const body = res.json()
    expect(body.success).toBe(true)
    expect(body.id).toBe('output/demo.png')
    expect(body.v).toBe(1)
    expect(body.request.seed).toBe(42)
  })

  it('没内嵌 → 404 provenance_unavailable；非媒体扩展名 → 400', async () => {
    const out = paths.outRoot()
    fs.mkdirSync(out, { recursive: true })
    fs.writeFileSync(path.join(out, 'plain.png'), synthPng([chunk('IHDR', Buffer.alloc(13)), chunk('IEND', Buffer.alloc(0))]))
    fs.writeFileSync(path.join(out, 'note.txt'), 'x')
    const a = await inject(`/studio/media/provenance?id=${encodeURIComponent('output/plain.png')}`)
    expect([a.statusCode, a.json().code]).toEqual([404, 'provenance_unavailable'])
    const b = await inject(`/studio/media/provenance?id=${encodeURIComponent('output/note.txt')}`)
    expect([b.statusCode, b.json().code]).toEqual([400, 'media_provenance_type_unsupported'])
  })

  it('认不出的 id → 400；云端坐标显式拒', async () => {
    const a = await inject(`/studio/media/provenance?id=${encodeURIComponent('bogus/x.png')}`)
    expect([a.statusCode, a.json().code]).toEqual([400, 'media_id_invalid'])
    const b = await inject(`/studio/media/provenance?id=${encodeURIComponent('cloud/dir/x.png')}`)
    expect([b.statusCode, b.json().code]).toEqual([403, 'media_root_readonly'])
  })
})