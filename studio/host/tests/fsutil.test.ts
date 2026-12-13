import { afterAll, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import {
  FsError, dropName, ids, isMedia, mediaExt, num, readJson, relInside,
  safeId, text, uniquePath, writeJsonAtomic,
} from '../src/core/fsutil.ts'
import { makeTmpDir, rmTmp } from './helpers/tmp.ts'

describe('fsutil（参照实现 fsutil.py 的判据镜像）', () => {
  const tmp = makeTmpDir('fsutil-')

  it('readJson：BOM 容错 —— PowerShell 重定向写出的带 BOM 文件照样读', () => {
    const p = path.join(tmp, 'bom.json')
    fs.writeFileSync(p, '\uFEFF{"a": 1}', 'utf8')
    expect(readJson(p)).toEqual({ a: 1 })
  })

  it('readJson：缺文件 / 坏文件 / 顶层不是对象一律 null', () => {
    expect(readJson(path.join(tmp, 'missing.json'))).toBeNull()
    const bad = path.join(tmp, 'bad.json')
    fs.writeFileSync(bad, '{oops', 'utf8')
    expect(readJson(bad)).toBeNull()
    const arr = path.join(tmp, 'arr.json')
    fs.writeFileSync(arr, '[1,2]', 'utf8')
    expect(readJson(arr)).toBeNull()
  })

  it('writeJsonAtomic：原子落盘、缩进 1、不留 .tmp', () => {
    const p = path.join(tmp, 'sub', 'out.json')
    writeJsonAtomic(p, { b: 1, a: '中文' })
    const raw = fs.readFileSync(p, 'utf8')
    expect(raw).toContain('\n "b": 1')
    expect(raw).toContain('中文') // ensure_ascii=False 口径
    expect(fs.existsSync(`${p}.tmp`)).toBe(false)
    // 覆盖写
    writeJsonAtomic(p, { c: 2 })
    expect(readJson(p)).toEqual({ c: 2 })
  })

  it('safeId：只认安全形状，穿越与超长一律空串', () => {
    expect(safeId('abc-1_XY')).toBe('abc-1_XY')
    expect(safeId('../evil')).toBe('')
    expect(safeId('a/b')).toBe('')
    expect(safeId('-lead')).toBe('')
    expect(safeId('')).toBe('')
    expect(safeId(null)).toBe('')
    expect(safeId('a'.repeat(64))).toBe('a'.repeat(64))
    expect(safeId('a'.repeat(65))).toBe('')
  })

  it('num：非数 / 空串 / NaN 给默认，布尔按 1/0', () => {
    expect(num('3.5', 0)).toBe(3.5)
    expect(num('', 7)).toBe(7)
    expect(num(null, 7)).toBe(7)
    expect(num('abc', 7)).toBe(7)
    expect(num(NaN, 7)).toBe(7)
    expect(num(true, 7)).toBe(1)
    expect(num(42, 7)).toBe(42)
  })

  it('text：换行压空格、超长截断', () => {
    expect(text('a\n  b\tc', 10)).toBe('a b c')
    expect(text('abcdef', 3)).toBe('abc')
    expect(text(null, 3)).toBe('')
  })

  it('ids：去重、滤非法、按上限截断', () => {
    expect(ids(['a', 'a', '../b', 'c', 'd'], 3)).toEqual(['a', 'c', 'd'])
    expect(ids('not-a-list', 3)).toEqual([])
  })

  it('mediaExt / isMedia：扩展名小写归类', () => {
    expect(mediaExt('A.PNG')).toBe('.png')
    expect(isMedia('x.png')).toBe(true)
    expect(isMedia('x.mp4')).toBe(true)
    expect(isMedia('x.exe')).toBe(false)
    expect(isMedia('.png')).toBe(false) // 点文件无扩展名（splitext 口径）
  })

  it('dropName：取最后一段、白名单外给空、中文 stems 不碎（Unicode \\w 口径）', () => {
    expect(dropName('a b.png')).toEqual(['a_b', '.png'])
    expect(dropName('..\\evil.png')).toEqual(['evil', '.png'])
    expect(dropName('x.exe')).toEqual(['', ''])
    expect(dropName('中文图.png')).toEqual(['中文图', '.png'])
    expect(dropName('.png')).toEqual(['', ''])
    expect(dropName('  .png')).toEqual(['drop', '.png'])
    expect(dropName('x'.repeat(80) + '.png')).toEqual(['x'.repeat(64), '.png'])
  })

  it('uniquePath：同名只追加序号，不覆盖', () => {
    const dir = path.join(tmp, 'uniq')
    fs.mkdirSync(dir, { recursive: true })
    fs.writeFileSync(path.join(dir, 'a.png'), 'first', 'utf8')
    expect(uniquePath(dir, 'a', '.png')).toBe(path.join(dir, 'a_1.png'))
    fs.writeFileSync(path.join(dir, 'a_1.png'), 'second', 'utf8')
    expect(uniquePath(dir, 'a', '.png')).toBe(path.join(dir, 'a_2.png'))
  })

  it('relInside：根内给 posix 相对名，越界显式拒', () => {
    const root = path.join(tmp, 'root')
    fs.mkdirSync(root, { recursive: true })
    expect(relInside(root, path.join(root, 'sub', 'x.png'))).toBe('sub/x.png')
    expect(relInside(root, root)).toBe('')
    expect(() => relInside(root, path.join(tmp, 'evil.png'))).toThrow(FsError)
    try {
      relInside(root, path.join(tmp, 'evil.png'))
    } catch (exc) {
      expect((exc as FsError).code).toBe('path_forbidden')
    }
  })

  afterAll(() => rmTmp(tmp))
})