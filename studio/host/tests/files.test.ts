import { afterAll, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import {
  FileError, fileErrorStatus, mediaType, resolveArtifact, resolveIn,
} from '../src/core/files.ts'
import { makeTmpDir, rmTmp } from './helpers/tmp.ts'

describe('files（参照实现 files.py 的判据镜像）', () => {
  const tmp = makeTmpDir('files-')
  afterAll(() => rmTmp(tmp))

  const root = path.join(tmp, 'root')
  fs.mkdirSync(path.join(root, 'sub'), { recursive: true })
  fs.writeFileSync(path.join(root, 'a.png'), 'x', 'utf8')
  fs.writeFileSync(path.join(root, 'sub', 'b.png'), 'y', 'utf8')

  it('resolveIn：根内相对名（含子目录）解析成真实文件', () => {
    expect(resolveIn(root, 'a.png', '产物')).toBe(path.resolve(root, 'a.png'))
    expect(resolveIn(root, 'sub/b.png', '输入素材')).toBe(path.resolve(root, 'sub', 'b.png'))
    // 反斜杠统一成正斜杠再走
    expect(resolveIn(root, 'sub\\b.png')).toBe(path.resolve(root, 'sub', 'b.png'))
  })

  it('resolveIn：绝对路径 / 盘符 / UNC / .. 一律 path_forbidden', () => {
    const cases: Array<[string, string]> = [
      ['/etc/passwd', '文件名不允许是绝对路径'],
      ['//server/share/x.png', '文件名不允许是绝对路径'],
      ['C:\\windows\\win.ini', '文件名不允许是绝对路径'],
      ['../evil.png', '文件名不允许包含 ..'],
      ['sub/../../evil.png', '文件名不允许包含 ..'],
    ]
    for (const [name, message] of cases) {
      try {
        resolveIn(root, name)
        expect.unreachable(`${name} 应被拒`)
      } catch (exc) {
        expect((exc as FileError).code).toBe('path_forbidden')
        expect((exc as FileError).message).toBe(message)
      }
    }
  })

  it('resolveIn：不存在 file_not_found、空名 file_name_missing', () => {
    try {
      resolveIn(root, 'nope.png', '输入素材')
      expect.unreachable()
    } catch (exc) {
      expect((exc as FileError).code).toBe('file_not_found')
      expect((exc as FileError).message).toBe('输入素材不存在：nope.png')
    }
    try {
      resolveIn(root, '')
      expect.unreachable()
    } catch (exc) {
      expect((exc as FileError).code).toBe('file_name_missing')
    }
  })

  it('mediaType：按扩展名查表（大小写不敏感），表外显式拒', () => {
    expect(mediaType(path.join(root, 'A.PNG'))).toBe('image/png')
    expect(mediaType('x.mp4')).toBe('video/mp4')
    expect(mediaType('x.txt')).toBe('text/plain; charset=utf-8')
    try {
      mediaType('x.exe')
      expect.unreachable()
    } catch (exc) {
      expect((exc as FileError).code).toBe('file_type_unsupported')
      expect((exc as FileError).message).toBe('不支持的产物类型：.exe')
    }
  })

  it('fileErrorStatus：404 / 403 / 其余 400', () => {
    expect(fileErrorStatus('file_not_found')).toBe(404)
    expect(fileErrorStatus('path_forbidden')).toBe(403)
    expect(fileErrorStatus('file_name_missing')).toBe(400)
  })

  it('resolveArtifact：产物名的旧调用点', () => {
    expect(resolveArtifact(root, 'a.png')).toBe(path.resolve(root, 'a.png'))
  })
})