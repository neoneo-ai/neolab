/**
 * provenance-rewrite.ts — 改写 request 素材路径后重嵌（分享包解包的另一条腿）。
 *
 * 解包到新机器时素材文件落在新位置，而产物内嵌的 request 还指着旧机器的磁盘路径 ——
 * 不改写，新机器上「复用参数」必然说「素材恢复不了」。改写 = 把重映射后的 request
 * 换回产物里重嵌：
 * - PNG：插一枚 iTXt 文本 chunk（UTF-8 + zlib，引擎侧 PIL 对非 ASCII 负载用的就是
 *   这一族容器），旧的同键文本 chunk 摘掉 —— PNG 无跨 chunk 偏移，换 chunk 即重写；
 *   别家的文本 chunk（非本键）一根手指都不动。
 * - MP4：moov/udta 下的 uuid box 原位替换，udta / moov size 同步修正（盒级手术，
 *   与引擎侧 inject_mp4_metadata 同口径：moov 不是最后一个盒 / 64 位 size 字段 =
 *   放弃返回 null —— 不写坏文件）。
 * 与 provenance.ts 同纪律：写不了就返回 null，调用方说破，不冒充成功。
 */
import zlib from 'node:zlib'
import { EMBED_KEY, META_UUID } from './provenance.ts'
import { crc32 } from './zip.ts'

interface Span {
  type: string
  start: number
  body: number
  end: number
}

const PNG_SIG = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])

/** [start, end) 内的连续盒：截断 / 畸形 / 64 位越界即停（与引擎侧 `_iter_bytes_boxes` 同纪律）。 */
function iterBoxes(data: Buffer, start: number, end: number): Span[] {
  const out: Span[] = []
  let off = start
  while (off + 8 <= end) {
    let size = data.readUInt32BE(off)
    const type = data.subarray(off + 4, off + 8).toString('latin1')
    let head = 8
    if (size === 1) {
      if (off + 16 > end) return out
      const big = data.readBigUInt64BE(off + 8)
      if (big > BigInt(Number.MAX_SAFE_INTEGER)) return out
      size = Number(big)
      head = 16
    } else if (size === 0) {
      size = end - off
    }
    if (size < head || off + size > end) return out
    out.push({ type, start: off, body: off + head, end: off + size })
    off += size
  }
  return out
}

function boxHdr(type: string, size: number): Buffer {
  const h = Buffer.alloc(8)
  h.writeUInt32BE(size, 0)
  h.write(type, 4, 'latin1')
  return h
}

/** iTXt chunk：keyword\0 + 压缩位(1) + 方法(0) + lang\0 + 翻译键\0 + zlib 负载（UTF-8）。 */
function iTxtChunk(keyword: string, text: string): Buffer {
  const type = Buffer.from('iTXt', 'latin1')
  const data = Buffer.concat([
    Buffer.from(keyword, 'utf8'),
    Buffer.from([0, 1, 0, 0, 0]),
    zlib.deflateSync(Buffer.from(text, 'utf8')),
  ])
  const tail = Buffer.alloc(4)
  tail.writeUInt32BE(crc32(Buffer.concat([type, data])), 0)
  return Buffer.concat([boxHdr('iTXt', data.length), data, tail])
}

/** 文本 chunk 的 keyword（第一个 \0 之前）：只摘本键的旧出处块，别家元数据不动。 */
function chunkKeyword(data: Buffer, at: number, size: number): string {
  const end = at + size
  for (let i = at; i + 1 < end; i += 1) {
    if (data[i] === 0) return data.subarray(at, i).toString('utf8')
  }
  return ''
}

/** PNG 重嵌：签名 / IHDR 校验后整份重组（IHDR → 新出处 chunk → 其余原样，旧本键文本块摘掉）。
 *  签名不对 / 首块不是 IHDR / 数据段越界 / 没有 IEND = null（畸形件不猜）。 */
export function rewritePngProvenance(data: Buffer, requestJson: string): Buffer | null {
  if (data.length < 8 || !data.subarray(0, 8).equals(PNG_SIG)) return null
  const out: Buffer[] = [PNG_SIG]
  let off = 8
  let inserted = false
  let sawIend = false
  while (off + 12 <= data.length) {
    const size = data.readUInt32BE(off)
    const type = data.subarray(off + 4, off + 8).toString('latin1')
    const total = 12 + size
    if (off + total > data.length) return null
    const isText = type === 'tEXt' || type === 'zTXt' || type === 'iTXt'
    const dropOld = isText && chunkKeyword(data, off + 8, size) === EMBED_KEY
    if (!inserted) {
      if (type !== 'IHDR') return null
      out.push(data.subarray(off, off + total), iTxtChunk(EMBED_KEY, requestJson))
      inserted = true
    } else if (!dropOld) {
      out.push(data.subarray(off, off + total))
    }
    if (type === 'IEND') {
      sawIend = true
      break
    }
    off += total
  }
  if (!inserted || !sawIend) return null
  return Buffer.concat(out)
}

/** MP4 重嵌：旧 uuid box 原位替换（udta 内 / 直挂 moov 都认），没有就新建 udta 装进去。
 *  moov 缺失 / 不是最后一个盒 / 64 位 size 字段 = null（同引擎侧 inject 的放弃口径）。 */
export function rewriteMp4Provenance(data: Buffer, requestJson: string): Buffer | null {
  const n = data.length
  let moov: Span | null = null
  for (const box of iterBoxes(data, 0, n)) {
    if (box.type === 'moov') moov = box
  }
  if (!moov || moov.end !== n || moov.body - moov.start !== 8) return null
  const pb = Buffer.from(requestJson, 'utf8')
  const newUuid = Buffer.concat([boxHdr('uuid', 24 + pb.length), META_UUID, pb])
  const children = iterBoxes(data, moov.body, moov.end)
  const udta = children.find((c) => c.type === 'udta') ?? null
  const scope = udta ?? moov
  let oldUuid: Span | null = null
  for (const box of iterBoxes(data, scope.body, scope.end)) {
    if (box.type !== 'uuid') continue
    const body = data.subarray(box.body, box.end)
    if (body.length > 16 && body.subarray(0, 16).equals(META_UUID)) {
      oldUuid = box
      break
    }
  }
  const bodyParts: Buffer[] = []
  let moovSize = moov.end - moov.start
  const udtaChildren = (u: Span): Span[] => iterBoxes(data, u.body, u.end)
  if (udta && oldUuid) {
    // udta 内原位替换：size 增量 udta 与 moov 一起走
    const delta = newUuid.length - (oldUuid.end - oldUuid.start)
    moovSize += delta
    for (const c of children) {
      if (c.start !== udta.start) {
        bodyParts.push(data.subarray(c.start, c.end))
        continue
      }
      const parts: Buffer[] = []
      for (const gc of udtaChildren(udta)) {
        parts.push(gc.start === oldUuid.start ? newUuid : data.subarray(gc.start, gc.end))
      }
      bodyParts.push(boxHdr('udta', udta.end - udta.start + delta), ...parts)
    }
  } else if (udta) {
    // udta 在但没有旧出处盒：追加一枚（与引擎侧新建分支同形）
    moovSize += newUuid.length
    for (const c of children) {
      if (c.start !== udta.start) {
        bodyParts.push(data.subarray(c.start, c.end))
        continue
      }
      const parts = udtaChildren(udta).map((gc) => data.subarray(gc.start, gc.end))
      bodyParts.push(boxHdr('udta', udta.end - udta.start + newUuid.length), ...parts, newUuid)
    }
  } else if (oldUuid) {
    // 没有 udta：旧盒直挂 moov —— 原位替换
    const delta = newUuid.length - (oldUuid.end - oldUuid.start)
    moovSize += delta
    for (const c of children) {
      bodyParts.push(c.start === oldUuid.start ? newUuid : data.subarray(c.start, c.end))
    }
  } else {
    // 既没有 udta 也没有旧盒：新建 udta 装进去
    moovSize += 8 + newUuid.length
    for (const c of children) bodyParts.push(data.subarray(c.start, c.end))
    bodyParts.push(Buffer.concat([boxHdr('udta', 8 + newUuid.length), newUuid]))
  }
  return Buffer.concat([data.subarray(0, moov.start), boxHdr('moov', moovSize), ...bodyParts])
}