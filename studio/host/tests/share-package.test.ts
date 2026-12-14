/**
 * share-package 判据：zip 读写 / 出处改写重嵌 / 导出收料 / 解包落盘改写 / 路由。
 *
 * PNG / MP4 的改写用引擎 Python 侧真实写出的产物当 fixture（与 provenance.test.ts
 * 同一批 —— 钉的是跨语言契约）；PNG 像素用 sharp 验：改写只动元数据 chunk，
 * 像素一个都不许变。解包的 keystone：产物落盘后内嵌出处的素材路径必须已经换成
 * 新本机路径（否则「复用参数」在新机器上必然说素材恢复不了）。
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import fsp from 'node:fs/promises'
import path from 'node:path'
import zlib from 'node:zlib'
import sharp from 'sharp'
import * as paths from '../src/core/paths.ts'
import * as provenance from '../src/core/provenance.ts'
import * as rewrite from '../src/core/provenance-rewrite.ts'
import * as share from '../src/core/share-package.ts'
import { ZipError, crc32, zipRead, zipWrite } from '../src/core/zip.ts'
import { createStudioHost, type StudioHost } from '../src/app.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

const FIXTURES = path.join(import.meta.dirname, 'fixtures')

let tmpRoot = ''
function tmp(name = ''): string {
  return path.join(tmpRoot, name)
}

beforeEach(() => {
  tmpRoot = makeTmpDir('share-pkg-')
})
afterEach(() => {
  rmTmp(tmpRoot)
})

/** 合成 mp4 盒工具（与 provenance.test.ts 同一副；CRC 不校验，读侧也不看）。 */
function box(type: string, payload: Buffer): Buffer {
  const len = Buffer.alloc(4)
  len.writeUInt32BE(8 + payload.length)
  return Buffer.concat([len, Buffer.from(type, 'latin1'), payload])
}

function uuidBox(payload: string): Buffer {
  return box('uuid', Buffer.concat([provenance.META_UUID, Buffer.from(payload, 'utf8')]))
}

/* ---------------- zip：STORE 往返 / DEFLATE 兼容读 / CRC 校验 ---------------- */

describe('zip.ts', () => {
  it('STORE 往返：条目名与内容原样（含中文文件名）', () => {
    const entries = [
      { name: 'manifest.json', data: Buffer.from('{"v":1}', 'utf8') },
      { name: 'materials/参考图-a.png', data: Buffer.alloc(300, 7) },
    ]
    const back = zipRead(zipWrite(entries))
    expect(back.map((e) => e.name)).toEqual(entries.map((e) => e.name))
    expect(back[1].data.equals(Buffer.alloc(300, 7))).toBe(true)
  })

  it('DEFLATE 条目兼容读：别家工具压出来的 zip 解得开', () => {
    // 手写一枚 method=8 的条目（写侧只产 STORE，读侧必须认 DEFLATE）
    const name = Buffer.from('a.txt', 'utf8')
    const raw = Buffer.from('hello deflate 中文', 'utf8')
    const comp = zlib.deflateRawSync(raw)
    const crc = crc32(raw)
    const local = Buffer.alloc(30)
    local.writeUInt32LE(0x04034b50, 0)
    local.writeUInt16LE(20, 4)
    local.writeUInt16LE(0x0800, 6)
    local.writeUInt16LE(8, 8)
    local.writeUInt32LE(crc, 14)
    local.writeUInt32LE(comp.length, 18)
    local.writeUInt32LE(comp.length, 22)
    local.writeUInt16LE(name.length, 26)
    const central = Buffer.alloc(46)
    central.writeUInt32LE(0x02014b50, 0)
    central.writeUInt16LE(20, 4)
    central.writeUInt16LE(20, 6)
    central.writeUInt16LE(0x0800, 8)
    central.writeUInt16LE(8, 10)
    central.writeUInt32LE(crc, 16)
    central.writeUInt32LE(comp.length, 20)
    central.writeUInt32LE(comp.length, 24)
    central.writeUInt16LE(name.length, 28)
    central.writeUInt32LE(0, 42)
    const eocd = Buffer.alloc(22)
    eocd.writeUInt32LE(0x06054b50, 0)
    eocd.writeUInt16LE(1, 8)
    eocd.writeUInt16LE(1, 10)
    eocd.writeUInt32LE(central.length + name.length, 12)
    eocd.writeUInt32LE(30 + name.length + comp.length, 16)
    const zip = Buffer.concat([local, name, comp, central, name, eocd])
    const back = zipRead(zip)
    expect(back[0].data.toString('utf8')).toBe('hello deflate 中文')
  })

  it('CRC 不符 / 不是 zip：显式抛，不静默', () => {
    const zip = zipWrite([{ name: 'a.txt', data: Buffer.from('hello') }])
    // 首条目本地头在 0，数据段从 30+5 起 —— 翻一个字节
    const broken = Buffer.from(zip)
    broken[35] ^= 0xff
    expect(() => zipRead(broken)).toThrow(ZipError)
    expect(() => zipRead(Buffer.from('not a zip at all'))).toThrow(/不是 zip/)
  })
})

/* ---------------- PNG 改写重嵌 ---------------- */

describe('provenance-rewrite：PNG', () => {
  it('改写后出处读得回、像素一个不动（sharp 验）', async () => {
    const src = path.join(FIXTURES, 'provenance_demo.png')
    const data = await fsp.readFile(src)
    const payload = JSON.stringify({ v: 1, request: { prompt: '改写·中文 payload', seed: 99 } })
    const out = rewrite.rewritePngProvenance(data, payload)
    expect(out).not.toBeNull()
    const f = tmp('rw.png')
    await fsp.writeFile(f, out!)
    const env = await provenance.readProvenance(f)
    expect(env?.v).toBe(1)
    expect(env?.request).toEqual({ prompt: '改写·中文 payload', seed: 99 })
    const before = await sharp(src).ensureAlpha().raw().toBuffer()
    const after = await sharp(f).ensureAlpha().raw().toBuffer()
    // 改写只动元数据 chunk，像素必须逐位同
    expect(after.equals(before)).toBe(true)
  })

  it('签名不对 / 畸形 / 截断 = 放弃（null，不猜）', () => {
    expect(rewrite.rewritePngProvenance(Buffer.from('nope'), '{}')).toBeNull()
    const sig = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])
    // 首块不是 IHDR
    expect(rewrite.rewritePngProvenance(Buffer.concat([sig, box('vvcb', Buffer.alloc(0))]), '{}')).toBeNull()
    // 数据段越界（IHDR 的 size 字段改爆）
    const ihdr = box('IHDR', Buffer.alloc(13))
    const bad = Buffer.concat([sig, ihdr])
    bad.writeUInt32BE(9999, sig.length)
    expect(rewrite.rewritePngProvenance(bad, '{}')).toBeNull()
  })
})

/* ---------------- MP4 改写重嵌 ---------------- */

describe('provenance-rewrite：MP4', () => {
  it('fixture 原位替换：新出处读得回', async () => {
    const src = path.join(FIXTURES, 'provenance_demo.mp4')
    const data = await fsp.readFile(src)
    const payload = JSON.stringify({ v: 1, request: { seed: 123, prompt: 'x' } })
    const out = rewrite.rewriteMp4Provenance(data, payload)
    expect(out).not.toBeNull()
    const f = tmp('rw.mp4')
    await fsp.writeFile(f, out!)
    const env = await provenance.readProvenance(f)
    expect(env?.request).toEqual({ seed: 123, prompt: 'x' })
  })

  it('没有旧出处盒：新建 udta 装进去也读得回', async () => {
    const bare = Buffer.concat([
      box('ftyp', Buffer.from('isom')),
      box('moov', Buffer.concat([box('mvhd', Buffer.alloc(8))])),
    ])
    const out = rewrite.rewriteMp4Provenance(bare, '{"v":1,"request":{"seed":1}}')
    expect(out).not.toBeNull()
    const f = tmp('bare.mp4')
    await fsp.writeFile(f, out!)
    expect((await provenance.readProvenance(f))?.request.seed).toBe(1)
  })

  it('moov 不是最后一个盒 / 64 位 size = 放弃（不写坏文件）', () => {
    const trailing = Buffer.concat([
      box('ftyp', Buffer.from('isom')),
      box('moov', box('udta', uuidBox('{"v":1,"request":{"seed":1}}'))),
      box('free', Buffer.alloc(8)),
    ])
    expect(rewrite.rewriteMp4Provenance(trailing, '{}')).toBeNull()
  })
})

/* ---------------- 打包 ---------------- */

/** 一件带素材位的产物：fixture 出处改写进 refs（两件在盘、一件不在）。 */
async function artifactWithMaterials(): Promise<{ file: string; matA: string; matB: string; gone: string }> {
  const src = path.join(FIXTURES, 'provenance_demo.png')
  const data = await fsp.readFile(src)
  const matA = tmp('ref-a.png')
  const matB = tmp('ref-b.png')
  const gone = tmp('gone.png')
  await fsp.writeFile(matA, Buffer.from('mat-a'))
  await fsp.writeFile(matB, Buffer.from('mat-b'))
  const request = { prompt: '带素材的一发', seed: 1, refs: [matA, matB, gone], first_frame: matA }
  const rewritten = rewrite.rewritePngProvenance(data, JSON.stringify({ v: 1, request }))
  expect(rewritten).not.toBeNull()
  const file = tmp('demo.png')
  await fsp.writeFile(file, rewritten!)
  return { file, matA, matB, gone }
}

describe('buildSharePackage', () => {
  it('素材收进包、不在盘上的进 missing、包标识两处（app + 文件名）', async () => {
    const { file, matA, gone } = await artifactWithMaterials()
    const built = await share.buildSharePackage(file)
    expect(built.filename).toBe('demo-neolab.zip')
    expect(built.manifest.app).toBe('neolab-studio')
    expect(built.manifest.v).toBe(1)
    expect(built.manifest.artifact.file).toBe('demo.png')
    // 素材按**原值**去重：ref-a 被 refs 与 first_frame 两处指着也只记一条 ——
    // 解包改写按 origPath 映射，一个原值换得动所有指它的格子
    expect(built.manifest.materials.length).toBe(2)
    expect(new Set(built.manifest.materials.map((m) => m.file)).size).toBe(2)
    expect(built.manifest.missing.map((m) => m.name)).toEqual(['gone.png'])
    const names = zipRead(built.zip).map((e) => e.name)
    expect(names).toContain('manifest.json')
    expect(names).toContain('demo.png')
    expect(names.filter((nm) => nm.startsWith('materials/')).length).toBe(2)
    expect(matA.endsWith('ref-a.png')).toBe(true)
  })

  it('产物没有内嵌出处 = 显式拒（不打包一个空壳）', async () => {
    const plain = tmp('plain.png')
    await sharp({ create: { width: 8, height: 8, channels: 3, background: '#888' } }).png().toFile(plain)
    await expect(share.buildSharePackage(plain)).rejects.toMatchObject({ code: 'share_package_no_provenance' })
  })
})

/* ---------------- 解包 ---------------- */

describe('importSharePackage', () => {
  it('keystone：素材落输入根、产物落产物根、内嵌出处改写成新本机路径', async () => {
    const { file, matA, gone } = await artifactWithMaterials()
    const built = await share.buildSharePackage(file)
    const input = tmp('input')
    const output = tmp('output')
    fs.mkdirSync(input, { recursive: true })
    fs.mkdirSync(output, { recursive: true })
    const report = await share.importSharePackage(built.zip, built.filename, { input, output })
    expect(report.rewritten).toBe(true)
    expect(report.materials).toBe(2)
    expect(report.missing).toEqual(['gone.png'])
    // 素材落点：输入根 <包名>/ 下
    expect(report.pack).toBe('demo-neolab')
    const packDir = path.join(input, report.pack)
    expect(fs.readdirSync(packDir).sort()).toEqual(['ref-a.png', 'ref-b.png'])
    // 内嵌出处已改写：refs 指到新本机路径；不在包里的照旧（复用时说破）
    const env = await provenance.readProvenance(path.join(output, report.artifact))
    expect(env).not.toBeNull()
    const envReq = env!.request as { refs: string[]; first_frame: string; prompt: string }
    expect(envReq.refs[0]).toBe(path.join(packDir, 'ref-a.png'))
    expect(envReq.refs[1]).toBe(path.join(packDir, 'ref-b.png'))
    expect(envReq.refs[2]).toBe(gone)
    expect(envReq.first_frame).toBe(path.join(packDir, 'ref-a.png'))
    expect(envReq.prompt).toBe('带素材的一发')
  })

  it('撞名不覆盖：二次解包素材包与产物都加序号', async () => {
    const { file } = await artifactWithMaterials()
    const built = await share.buildSharePackage(file)
    const input = tmp('input')
    const output = tmp('output')
    fs.mkdirSync(input, { recursive: true })
    fs.mkdirSync(output, { recursive: true })
    const first = await share.importSharePackage(built.zip, built.filename, { input, output })
    const second = await share.importSharePackage(built.zip, built.filename, { input, output })
    expect(second.pack).toBe(`${first.pack}-1`)
    expect(second.artifact).toBe(`${first.artifact.replace(/\.png$/, '')}-1.png`)
    expect(fs.readdirSync(output).length).toBe(2)
  })

  it('不是 neolab 分享包 / 没有 manifest：显式拒', async () => {
    const input = tmp('input')
    const output = tmp('output')
    fs.mkdirSync(input, { recursive: true })
    fs.mkdirSync(output, { recursive: true })
    const roots = { input, output }
    const foreign = zipWrite([{ name: 'readme.txt', data: Buffer.from('hi') }])
    await expect(share.importSharePackage(foreign, 'x.zip', roots)).rejects.toMatchObject({ code: 'share_package_invalid' })
    const noApp = zipWrite([
      { name: 'manifest.json', data: Buffer.from(JSON.stringify({ v: 1, artifact: { file: 'a.png' } })) },
      { name: 'a.png', data: Buffer.from('x') },
    ])
    await expect(share.importSharePackage(noApp, 'x.zip', roots)).rejects.toThrow(/不是 neolab 分享包/)
    await expect(share.importSharePackage(Buffer.from('junk'), 'x.zip', roots))
      .rejects.toMatchObject({ code: 'share_package_invalid' })
  })
})

/* ---------------- 路由（fastify.inject） ---------------- */

describe('share-package 路由', () => {
  let env: EnvSnapshot
  let dataTmp: string
  let host: StudioHost | null = null

  beforeEach(async () => {
    env = snapshotEnv()
    dataTmp = makeTmpDir('share-route-')
    process.env.NEO_STUDIO_DATA = dataTmp
    process.env.APPDATA = path.join(dataTmp, 'anchor')
    paths.resetPathCache()
    host = await createStudioHost({})
  })

  afterEach(async () => {
    await host?.close()
    host = null
    restoreEnv(env)
    paths.resetPathCache()
    rmTmp(dataTmp)
  })

  it('GET：200 出 zip（魔数 + 文件名头）；云端显式拒', async () => {
    const out = paths.outRoot()
    fs.mkdirSync(out, { recursive: true })
    fs.copyFileSync(path.join(FIXTURES, 'provenance_demo.png'), path.join(out, 'demo.png'))
    const res = await host!.studio.http.app.inject({
      method: 'GET',
      url: `/studio/media/share-package?id=${encodeURIComponent('output/demo.png')}`,
    })
    expect(res.statusCode).toBe(200)
    expect(res.headers['content-type']).toContain('application/zip')
    expect(String(res.headers['content-disposition'])).toContain('demo-neolab.zip')
    const body = res.rawPayload
    expect(body.subarray(0, 4).equals(Buffer.from([0x50, 0x4b, 0x03, 0x04]))).toBe(true)
    const manifest = JSON.parse(
      zipRead(body).find((e) => e.name === 'manifest.json')!.data.toString('utf8'),
    )
    expect(manifest.app).toBe('neolab-studio')
    const cloud = await host!.studio.http.app.inject({
      method: 'GET',
      url: `/studio/media/share-package?id=${encodeURIComponent('cloud/a.png')}`,
    })
    expect(cloud.statusCode).toBe(403)
  })

  it('POST：multipart 解包 → 报告 + 素材与产物落盘 + 出处已改写', async () => {
    const out = paths.outRoot()
    fs.mkdirSync(out, { recursive: true })
    const { file } = await artifactWithMaterials()
    const built = await share.buildSharePackage(file)
    // 手搓 multipart 体（boundary 与头逐字对齐 @fastify/multipart 的收法）
    const boundary = '----sharePkgTest'
    const head = Buffer.from(
      `--${boundary}\r\nContent-Disposition: form-data; name="file"; filename="${built.filename}"\r\n`
      + 'Content-Type: application/zip\r\n\r\n', 'utf8')
    const tail = Buffer.from(`\r\n--${boundary}--\r\n`, 'utf8')
    const payload = Buffer.concat([head, built.zip, tail])
    const res = await host!.studio.http.app.inject({
      method: 'POST',
      url: '/studio/media/import-package',
      headers: { 'content-type': `multipart/form-data; boundary=${boundary}` },
      payload,
    })
    expect(res.statusCode).toBe(200)
    const body = res.json()
    expect(body.success).toBe(true)
    expect(body.rewritten).toBe(true)
    expect(body.materials).toBe(2)
    expect(body.artifact).toBe('demo.png')
    // 落盘核验：产物在产物根、素材在输入根 <包名>、内嵌出处已改写
    const envAfter = await provenance.readProvenance(path.join(out, 'demo.png'))
    expect(envAfter).not.toBeNull()
    const packDir = path.join(paths.inputRoot(), body.pack)
    expect((envAfter!.request.refs as string[])[0]).toBe(path.join(packDir, 'ref-a.png'))
    expect(fs.existsSync(packDir)).toBe(true)
    // 不是 neolab 包 → 400 显式拒
    const foreign = await host!.studio.http.app.inject({
      method: 'POST',
      url: '/studio/media/import-package',
      headers: { 'content-type': `multipart/form-data; boundary=${boundary}` },
      payload: Buffer.concat([head, zipWrite([{ name: 'x.txt', data: Buffer.from('hi') }]), tail]),
    })
    expect(foreign.statusCode).toBe(400)
    expect(foreign.json().code).toBe('share_package_invalid')
  })
})