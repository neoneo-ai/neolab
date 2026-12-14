/**
 * zip.ts — 分享包用的手搓轻量 zip 读写（宿主依赖清单里没有 zip 库，也不为这一发加）。
 *
 * 口径：
 * - 写只用 STORE（不压缩）：包里是 png/mp4（本身已压缩的格式），deflate 再压一遍是白烧 CPU；
 * - 读 STORE 与 DEFLATE（method 8，inflateRaw）都收 —— 别家工具压出来的 zip 也解得开；
 * - CRC32 读时校验：对不上就抛（破损文件不落盘、不冒充成功）；
 * - 只支持本项目产得出与常见的形状：无 zip64、无加密、无 data descriptor ——
 *   读到就显式抛（不猜、不静默截断）。
 */
import zlib from 'node:zlib'

const CRC_TABLE = (() => {
  const t = new Int32Array(256)
  for (let i = 0; i < 256; i += 1) {
    let c = i
    for (let k = 0; k < 8; k += 1) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1)
    t[i] = c
  }
  return t
})()

/** CRC-32（IEEE，zip 同款）：PNG chunk 尾与 zip 条目校验共用这一份。 */
export function crc32(buf: Buffer): number {
  let c = 0xffffffff
  for (let i = 0; i < buf.length; i += 1) {
    c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8)
  }
  return (c ^ 0xffffffff) >>> 0
}

export class ZipError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'ZipError'
  }
}

export interface ZipEntry {
  name: string
  data: Buffer
}

function dosStamp(d: Date): { time: number; date: number } {
  const year = Math.max(1980, d.getFullYear())
  const time = (d.getHours() << 11) | (d.getMinutes() << 5) | Math.floor(d.getSeconds() / 2)
  const date = ((year - 1980) << 9) | ((d.getMonth() + 1) << 5) | d.getDate()
  return { time, date }
}

/** 写一个 zip（STORE、UTF-8 文件名标志位）。条目名用 `/` 分隔，目录随条目名带出。 */
export function zipWrite(entries: ZipEntry[]): Buffer {
  const stamp = dosStamp(new Date())
  const locals: Buffer[] = []
  const centrals: Buffer[] = []
  let offset = 0
  for (const e of entries) {
    const name = Buffer.from(e.name, 'utf8')
    const crc = crc32(e.data)
    const local = Buffer.alloc(30)
    local.writeUInt32LE(0x04034b50, 0)
    local.writeUInt16LE(20, 4) // version needed
    local.writeUInt16LE(0x0800, 6) // UTF-8 文件名
    local.writeUInt16LE(0, 8) // method = STORE
    local.writeUInt16LE(stamp.time, 10)
    local.writeUInt16LE(stamp.date, 12)
    local.writeUInt32LE(crc, 14)
    local.writeUInt32LE(e.data.length, 18)
    local.writeUInt32LE(e.data.length, 22)
    local.writeUInt16LE(name.length, 26)
    local.writeUInt16LE(0, 28)
    const central = Buffer.alloc(46)
    central.writeUInt32LE(0x02014b50, 0)
    central.writeUInt16LE(20, 4) // version made by
    central.writeUInt16LE(20, 6) // version needed
    central.writeUInt16LE(0x0800, 8)
    central.writeUInt16LE(0, 10)
    central.writeUInt16LE(stamp.time, 12)
    central.writeUInt16LE(stamp.date, 14)
    central.writeUInt32LE(crc, 16)
    central.writeUInt32LE(e.data.length, 20)
    central.writeUInt32LE(e.data.length, 24)
    central.writeUInt16LE(name.length, 28)
    central.writeUInt32LE(offset, 42)
    locals.push(local, name, e.data)
    centrals.push(central, name)
    offset += local.length + name.length + e.data.length
  }
  const cd = Buffer.concat(centrals)
  const eocd = Buffer.alloc(22)
  eocd.writeUInt32LE(0x06054b50, 0)
  eocd.writeUInt16LE(entries.length, 8)
  eocd.writeUInt16LE(entries.length, 10)
  eocd.writeUInt32LE(cd.length, 12)
  eocd.writeUInt32LE(offset, 16)
  return Buffer.concat([...locals, cd, eocd])
}

/** 读一个 zip：按中央目录顺序回 [{name, data}]；畸形 / 不支持 / CRC 不符 = 抛 ZipError。 */
export function zipRead(buf: Buffer): ZipEntry[] {
  let eocd = -1
  const floor = Math.max(0, buf.length - 22 - 0xffff)
  for (let i = buf.length - 22; i >= floor; i -= 1) {
    if (i >= 0 && buf.readUInt32LE(i) === 0x06054b50) { eocd = i; break }
  }
  if (eocd < 0) throw new ZipError('不是 zip（找不到中央目录结束记录）')
  const count = buf.readUInt16LE(eocd + 10)
  const cdOffset = buf.readUInt32LE(eocd + 16)
  if (cdOffset + 46 > buf.length) throw new ZipError('中央目录偏移越界')
  const entries: ZipEntry[] = []
  let off = cdOffset
  for (let i = 0; i < count; i += 1) {
    if (off + 46 > buf.length || buf.readUInt32LE(off) !== 0x02014b50) {
      throw new ZipError('中央目录记录畸形')
    }
    const method = buf.readUInt16LE(off + 10)
    const crc = buf.readUInt32LE(off + 16)
    const compSize = buf.readUInt32LE(off + 20)
    const nameLen = buf.readUInt16LE(off + 28)
    const extraLen = buf.readUInt16LE(off + 30)
    const commentLen = buf.readUInt16LE(off + 32)
    const localOff = buf.readUInt32LE(off + 42)
    const name = buf.subarray(off + 46, off + 46 + nameLen).toString('utf8')
    if (localOff + 30 > buf.length || buf.readUInt32LE(localOff) !== 0x04034b50) {
      throw new ZipError(`${name}：本地头畸形`)
    }
    const lNameLen = buf.readUInt16LE(localOff + 26)
    const lExtraLen = buf.readUInt16LE(localOff + 28)
    const dataStart = localOff + 30 + lNameLen + lExtraLen
    if (dataStart + compSize > buf.length) throw new ZipError(`${name}：数据段越界`)
    const raw = buf.subarray(dataStart, dataStart + compSize)
    let data: Buffer
    if (method === 0) data = Buffer.from(raw)
    else if (method === 8) {
      try {
        data = zlib.inflateRawSync(raw)
      } catch (exc) {
        throw new ZipError(`${name}：DEFLATE 解不开（${String(exc)}）`)
      }
    } else {
      throw new ZipError(`${name}：不支持的压缩方式 ${method}（只收 STORE / DEFLATE）`)
    }
    if ((crc32(data) >>> 0) !== (crc >>> 0)) throw new ZipError(`${name}：CRC 不符（文件已破损）`)
    entries.push({ name, data })
    off += 46 + nameLen + extraLen + commentLen
  }
  return entries
}