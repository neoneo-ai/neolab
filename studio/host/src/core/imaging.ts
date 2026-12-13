/**
 * 图像出图腿：Pillow → sharp 的同口径封装（计划技术选型：图像走 sharp）。
 *
 * Pillow 那套 `ImageOps.exif_transpose + thumbnail + convert('RGB') + save('JPEG')`
 * 逐条对到 sharp：`rotate()` = EXIF 方向摆正；`resize(size, size, {fit:'inside'})`
 * = 只缩不放大（thumbnail 语义）；JPEG 编码时 alpha 合成到黑底（convert('RGB') 同口径）。
 */
import fs from 'node:fs'
import path from 'node:path'
import sharp from 'sharp'

/** 一张 JPEG 缩略图字节：长边 size、质量 quality。源读不动就抛（调用方显式报码）。 */
export async function jpegThumbBuffer(source: string | Buffer, size: number, quality: number): Promise<Buffer> {
  return sharp(source)
    .rotate()
    .resize(size, size, { fit: 'inside' })
    .jpeg({ quality })
    .toBuffer()
}

/**
 * 封面 sidecar 出图：`.tmp` 写完再换（半途断盘不留半张图）。
 * 返回像素 `(w, h)`；源读不动给 null —— 不落半张图，原封面留着。
 */
export async function writeJpegSidecar(
  source: string,
  cover: string,
  maxSide: number,
  quality: number,
): Promise<[number, number] | null> {
  const tmp = `${cover}.tmp`
  try {
    fs.mkdirSync(path.dirname(cover), { recursive: true })
    await sharp(source)
      .rotate()
      .resize(maxSide, maxSide, { fit: 'inside' })
      .jpeg({ quality })
      .toFile(tmp)
    const meta = await sharp(tmp).metadata()
    const w = meta.width ?? 0
    const h = meta.height ?? 0
    fs.renameSync(tmp, cover)
    return [w, h]
  } catch {
    try {
      fs.unlinkSync(tmp)
    } catch {
      /* tmp 本来就不在 */
    }
    return null
  }
}

/** 像素尺寸（只读头不解码全图由 sharp 自己做；读不动给 (0,0)）。 */
export async function imageSize(p: string): Promise<[number, number]> {
  try {
    const meta = await sharp(p).metadata()
    return [meta.width ?? 0, meta.height ?? 0]
  } catch {
    return [0, 0]
  }
}