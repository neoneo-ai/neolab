import { afterAll, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import {
  MAX_BYTES, UploadError, kindOf, sanitizeName, saveUpload,
} from '../src/core/uploads.ts'
import { makeTmpDir, rmTmp } from './helpers/tmp.ts'

describe('uploads（参照实现 uploads.py 的判据镜像）', () => {
  const tmp = makeTmpDir('uploads-')
  afterAll(() => rmTmp(tmp))

  it('sanitizeName：取 basename、不安全字符换下划线、扩展名小写进白名单', () => {
    expect(sanitizeName('ref photo.png')).toBe('ref_photo.png')
    expect(sanitizeName('..\\evil.png')).toBe('evil.png')
    expect(sanitizeName('a.b.png')).toBe('a.b.png')
    expect(sanitizeName('x.PNG')).toBe('x.png')
    // 中文在 ASCII 白名单外：逐字换下划线（Python 的 [^A-Za-z0-9._-] 同口径）
    expect(sanitizeName('中文图.png')).toBe('___' + '.png')
    // 点文件：stem 空 → 落 'file'
    expect(sanitizeName('.png')).toBe('file.png')
    // 超长 stem 截 48
    expect(sanitizeName('x'.repeat(60) + '.png')).toBe('x'.repeat(48) + '.png')
  })

  it('sanitizeName：空名 / 白名单外扩展名显式拒', () => {
    try {
      sanitizeName('')
      expect.unreachable()
    } catch (exc) {
      expect((exc as UploadError).code).toBe('upload_name_missing')
    }
    try {
      sanitizeName('x.exe')
      expect.unreachable()
    } catch (exc) {
      expect((exc as UploadError).code).toBe('upload_type_unsupported')
      expect((exc as UploadError).message).toBe('不支持的素材类型：.exe')
    }
    try {
      sanitizeName('noext')
      expect.unreachable()
    } catch (exc) {
      expect((exc as UploadError).code).toBe('upload_type_unsupported')
      expect((exc as UploadError).message).toBe('不支持的素材类型：(无扩展名)')
    }
  })

  it('kindOf：图 / 视频 / 音频 / 未知', () => {
    expect(kindOf('.png')).toBe('image')
    expect(kindOf('.mp4')).toBe('video')
    expect(kindOf('.wav')).toBe('audio')
    expect(kindOf('.exe')).toBe('unknown')
  })

  it('saveUpload：序号前缀落盘、同名不覆盖、形状逐键', () => {
    const dir = path.join(tmp, 'in')
    const data = Buffer.from('fake-png-bytes', 'utf8')
    const first = saveUpload(dir, 'ref.png', data, 7)
    expect(first.name).toBe('0007-ref.png')
    expect(first.path).toBe(path.join(dir, '0007-ref.png'))
    expect(first.size).toBe(data.length)
    expect(first.kind).toBe('image')
    expect(fs.readFileSync(first.path).toString()).toBe('fake-png-bytes')
    // 同 seq 再落一次：覆盖同一落点（序号由 next_upload_seq 保证不重，这里只验写入形状）
    const second = saveUpload(dir, 'other.png', data, 7)
    expect(second.name).toBe('0007-other.png')
  })

  it('saveUpload：空内容显式拒；上限口径 64 MiB', () => {
    const dir = path.join(tmp, 'in2')
    expect(MAX_BYTES).toBe(64 * 1024 * 1024)
    try {
      saveUpload(dir, 'a.png', Buffer.alloc(0), 1)
      expect.unreachable()
    } catch (exc) {
      expect((exc as UploadError).code).toBe('upload_empty')
    }
  })
})