/**
 * provenance.ts — 产物内嵌出处的读侧（与引擎 `core/provenance.py` 同一份契约）：
 * request 进产物自己的元数据，产物旁不再有 sidecar `.json`。结果卡「复用参数 /
 * 查看 request」两枚动作的读侧走这里（路由：GET /studio/media/provenance）。
 *
 * 载体（与引擎侧写侧一一对应，常量逐字对齐）：
 * - PNG：tEXt / zTXt / iTXt 文本 chunk，keyword `neolab`（zTXt 与压缩 iTXt 走 zlib）；
 * - MP4：moov（或其 udta）下的 `uuid` user-data box，16 字节 UUID = "neolab-req"
 *   零填充，负载 UTF-8 JSON。
 * 信封 `{"v": 1, "request": {...}}`。读不出 / 没嵌过 / 信封形状不对 = null，永不抛
 * （读侧不砸页面；引擎侧的纪律是「出处是附加不是产物」，读侧同一口径）。
 */
import fs from 'node:fs/promises'
import zlib from 'node:zlib'

export const EMBED_KEY = 'neolab'
export const META_UUID = Buffer.from('6e656f6c61622d726571000000000000', 'hex')
export const SUPPORTED_EXTS = new Set(['.png', '.mp4', '.mov', '.m4v'])

export interface ProvenanceEnvelope {
  v: number
  request: Record<string, unknown>
}

const PNG_SIG = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])
/** 单块文本 chunk 的合理上限：超过当坏文件（不给它分配内存）。 */
const TEXT_CHUNK_MAX = 16 * 1024 * 1024
/** chunk 数护栏：坏文件不无限扫。 */
const CHUNK_SCAN_MAX = 8192

async function readAt(fh: fs.FileHandle, buf: Buffer, pos: number): Promise<number> {
  // Node 22 的 FileHandle.read 回 `{bytesRead, buffer}`（空原型对象，别拿它直接比大小）
  const res = await fh.read(buf, 0, buf.length, pos)
  return typeof res === 'number' ? res : res.bytesRead
}

/** 文本 chunk 按类型解出负载：tEXt 原样、zTXt 压缩、iTXt 看压缩位。不是本键 = null。 */
function decodeTextChunk(type: string, data: Buffer): string | null {
  const nul = data.indexOf(0)
  if (nul < 0) return null
  if (data.subarray(0, nul).toString('utf8') !== EMBED_KEY) return null
  if (type === 'tEXt') {
    return data.subarray(nul + 1).toString('utf8')
  }
  if (type === 'zTXt') {
    // keyword\0 + 压缩方法(1 字节) + zlib 负载
    return zlib.inflateSync(data.subarray(nul + 2)).toString('utf8')
  }
  // iTXt：keyword\0 + 压缩位(1) + 方法(1) + lang\0 + 翻译键\0 + 负载（压缩位=1 时 zlib）
  const flag = data[nul + 1]
  let cur = nul + 3 // 跳过压缩位与方法两字节，落在 lang 起点
  const langEnd = data.indexOf(0, cur)
  if (langEnd < 0) return null
  cur = langEnd + 1
  const tkeyEnd = data.indexOf(0, cur)
  if (tkeyEnd < 0) return null
  cur = tkeyEnd + 1
  const text = data.subarray(cur)
  return (flag === 1 ? zlib.inflateSync(text) : text).toString('utf8')
}

async function readPngPayload(file: string): Promise<string | null> {
  const fh = await fs.open(file, 'r')
  try {
    const size = (await fh.stat()).size
    const sig = Buffer.alloc(8)
    if ((await readAt(fh, sig, 0)) < 8 || !sig.equals(PNG_SIG)) return null
    let off = 8
    for (let guard = 0; guard < CHUNK_SCAN_MAX; guard++) {
      if (off + 8 > size) return null
      const hdr = Buffer.alloc(8)
      if ((await readAt(fh, hdr, off)) < 8) return null
      const chunkSize = hdr.readUInt32BE(0)
      const type = hdr.subarray(4, 8).toString('latin1')
      if (type === 'IEND') return null // 扫到头没找到 = 没嵌过
      if (type === 'tEXt' || type === 'zTXt' || type === 'iTXt') {
        if (chunkSize > TEXT_CHUNK_MAX || off + 12 + chunkSize > size) return null
        const data = Buffer.alloc(chunkSize)
        if ((await readAt(fh, data, off + 8)) < chunkSize) return null
        let hit: string | null = null
        try {
          hit = decodeTextChunk(type, data)
        } catch {
          hit = null // 坏块不砸整扫：接着往后走
        }
        if (hit !== null) return hit
      }
      off += 12 + chunkSize // 8 头 + 数据 + 4 CRC
    }
    return null
  } finally {
    await fh.close()
  }
}

interface Box {
  type: string
  start: number
  body: number
  end: number
}

/** [start, end) 内的连续盒：截断 / 畸形 / 64 位越界即停（与引擎侧 `_iter_file_boxes` 同纪律）。 */
async function* iterBoxes(fh: fs.FileHandle, start: number, end: number): AsyncGenerator<Box> {
  let off = start
  while (off + 8 <= end) {
    const hdr = Buffer.alloc(8)
    if ((await readAt(fh, hdr, off)) < 8) return
    let size = hdr.readUInt32BE(0)
    let head = 8
    if (size === 1) {
      const ext = Buffer.alloc(8)
      if ((await readAt(fh, ext, off + 8)) < 8) return
      const big = ext.readBigUInt64BE(0)
      if (big > BigInt(Number.MAX_SAFE_INTEGER)) return
      size = Number(big)
      head = 16
    } else if (size === 0) {
      size = end - off
    }
    if (size < head || off + size > end) return
    yield { type: hdr.subarray(4, 8).toString('latin1'), start: off, body: off + head, end: off + size }
    off += size
  }
}

async function uuidPayload(fh: fs.FileHandle, box: Box): Promise<string | null> {
  const len = box.end - box.body
  if (len <= 16) return null
  const buf = Buffer.alloc(len)
  if ((await readAt(fh, buf, box.body)) < len) return null
  if (!buf.subarray(0, 16).equals(META_UUID)) return null
  return buf.subarray(16).toString('utf8')
}

async function readMp4Payload(file: string): Promise<string | null> {
  const fh = await fs.open(file, 'r')
  try {
    const size = (await fh.stat()).size
    for await (const box of iterBoxes(fh, 0, size)) {
      // 顶层 uuid：补嵌写侧追在文件尾的那一枚（追尾不动既有字节，stco 偏移照旧）。
      if (box.type === 'uuid') {
        const hit = await uuidPayload(fh, box)
        if (hit !== null) return hit
        continue
      }
      if (box.type !== 'moov') continue
      for await (const child of iterBoxes(fh, box.body, box.end)) {
        if (child.type === 'uuid') {
          const hit = await uuidPayload(fh, child)
          if (hit !== null) return hit
        } else if (child.type === 'udta') {
          for await (const gc of iterBoxes(fh, child.body, child.end)) {
            if (gc.type !== 'uuid') continue
            const hit = await uuidPayload(fh, gc)
            if (hit !== null) return hit
          }
        }
      }
    }
    return null
  } finally {
    await fh.close()
  }
}

/** 从产物读出处信封：`.png` 走文本 chunk，`.mp4/.mov/.m4v` 走 moov/udta 的 uuid box。
 *  读不出 / 没嵌过 / 信封形状不对 = null（永不抛）。 */
export async function readProvenance(file: string): Promise<ProvenanceEnvelope | null> {
  try {
    const dot = file.lastIndexOf('.')
    const ext = dot < 0 ? '' : file.slice(dot).toLowerCase()
    if (!SUPPORTED_EXTS.has(ext)) return null
    const raw = ext === '.png' ? await readPngPayload(file) : await readMp4Payload(file)
    if (!raw) return null
    const env: unknown = JSON.parse(raw)
    if (!env || typeof env !== 'object') return null
    const rec = env as Record<string, unknown>
    if (!rec.request || typeof rec.request !== 'object') return null
    return {
      v: typeof rec.v === 'number' ? rec.v : 0,
      request: rec.request as Record<string, unknown>,
    }
  } catch {
    return null
  }
}

function u32(v: number): Buffer {
  const b = Buffer.alloc(4)
  b.writeUInt32BE(v)
  return b
}

/** 写侧（读侧契约的镜像）：信封塞成一个**顶层** uuid box 追在文件尾。
 *  追尾不移动任何既有字节 —— moov 里的 stco/co64 记的是绝对偏移，往 moov 里插盒子会把
 *  mdat 整体后移、块偏移全错（解码读错字节 = 黑屏，2026-12-14 实测四枚产物全坏）。
 *  顶层未知盒子播放器按 ISO BMFF 忽略；读侧认 moov/udta（引擎写侧）与顶层（这里）两处。
 *  形状不对 / 写盘失败回 false，永不抛；PNG 写侧不在（外部腿只出片）。 */
export async function embedMp4Provenance(file: string, request: Record<string, unknown>): Promise<boolean> {
  try {
    const payload = Buffer.from(JSON.stringify({ v: 1, request }), 'utf8')
    if (8 + 16 + payload.length >= 0xFFFFFFFF) return false
    const uuidBox = Buffer.concat([
      u32(8 + 16 + payload.length),
      Buffer.from('uuid', 'latin1'),
      META_UUID,
      payload,
    ])
    await fs.appendFile(file, uuidBox)
    return true
  } catch {
    return false
  }
}