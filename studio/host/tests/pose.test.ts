import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import * as paths from '../src/core/paths.ts'
import {
  PoseError, cleanExportLabel, cleanSceneName, decodeImage, deleteScene,
  exportImage, exportSet, libEntries, loadScene, saveScene, sceneNames,
  statusPayload,
} from '../src/core/pose.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

const PNG_B64 = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=='

describe('pose（参照实现 pose.py 的判据镜像）', () => {
  let env: EnvSnapshot
  let tmp: string

  beforeEach(() => {
    env = snapshotEnv()
    tmp = makeTmpDir('pose-')
    process.env.NEO_STUDIO_DATA = tmp
    process.env.NEO_STUDIO_PACKAGED_POSE = path.join(tmp, 'package-pose')
    paths.resetPathCache()
    paths.ensureDirs()
  })

  afterEach(() => {
    restoreEnv(env)
    paths.resetPathCache()
    rmTmp(tmp)
  })

  it('cleanSceneName：Windows 禁字符 / 点号收尾 / 超长都挡掉', () => {
    expect(cleanSceneName('站姿 A')).toBe('站姿 A')
    expect(cleanSceneName('a:b.png')).toBe('')
    expect(cleanSceneName('..')).toBe('')
    expect(cleanSceneName('x'.repeat(65))).toBe('')
    expect(cleanSceneName('  空格  ')).toBe('空格')
  })

  it('cleanExportLabel：路径段只取末段，认不出落 pose', () => {
    expect(cleanExportLabel('a\\b\\图.png')).toBe('图.png')
    expect(cleanExportLabel('')).toBe('pose')
    expect(cleanExportLabel('a:b')).toBe('pose')
  })

  it('decodeImage：data URI 前缀吃不吃都行，魔数不对一律 null', () => {
    expect(decodeImage(PNG_B64)).not.toBeNull()
    expect(decodeImage(`data:image/png;base64,${PNG_B64}`)).not.toBeNull()
    expect(decodeImage(Buffer.from('#!/bin/sh').toString('base64'))).toBeNull()
    expect(decodeImage('')).toBeNull()
    // JPEG 魔数
    expect(decodeImage(Buffer.from([0xff, 0xd8, 0xff, 0xe0, 1, 2, 3, 4]).toString('base64'))).not.toBeNull()
    // WEBP 魔数
    const riff = Buffer.concat([Buffer.from('RIFF'), Buffer.from([0, 0, 0, 0]), Buffer.from('WEBP'), Buffer.from([1])])
    expect(decodeImage(riff.toString('base64'))).not.toBeNull()
  })

  it('场景存档往返：存 → 列表 → 读 → 删；内容不是对象 409', () => {
    expect(saveScene({ name: '站姿', scene: { bones: 1 } })).toMatchObject({ success: true, name: '站姿' })
    expect(sceneNames()).toEqual(['站姿'])
    expect(loadScene('站姿')).toEqual({ success: true, name: '站姿', scene: { bones: 1 } })
    try {
      saveScene({ name: '坏档', scene: 'not-an-object' })
      expect.unreachable()
    } catch (exc) {
      expect((exc as PoseError).code).toBe('pose_scene_invalid')
      expect((exc as PoseError).status).toBe(409)
    }
    expect(deleteScene({ name: '站姿' })).toMatchObject({ deleted: true })
    expect(sceneNames()).toEqual([])
    try {
      loadScene('站姿')
      expect.unreachable()
    } catch (exc) {
      expect((exc as PoseError).code).toBe('pose_scene_not_found')
    }
  })

  it('exportImage：落 gallery/Pose，重名追加序号不覆盖', () => {
    const first = exportImage({ data: PNG_B64, name: '截图' })
    expect(first.success).toBe(true)
    expect(first.subfolder).toBe('Pose')
    expect(String(first.id).startsWith('gallery/Pose/')).toBe(true)
    expect(fs.existsSync(path.join(paths.galleryDir(), 'Pose', first.filename as string))).toBe(true)
    const second = exportImage({ data: PNG_B64, name: '截图' })
    expect(second.filename).not.toBe(first.filename)
    try {
      exportImage({ data: Buffer.from('not an image').toString('base64') })
      expect.unreachable()
    } catch (exc) {
      expect((exc as PoseError).code).toBe('pose_image_invalid')
      expect((exc as PoseError).status).toBe(413)
    }
  })

  it('exportSet：整批先验完再写、顺序保持、扩展名按魔数落', () => {
    const jpg = Buffer.from([0xff, 0xd8, 0xff, 0xe0, 1, 2, 3, 4])
    const done = exportSet({
      files: [
        { data: Buffer.from(jpg).toString('base64'), name: 'c1' },
        { data: PNG_B64, name: 'c2' },
      ],
    })
    expect(done).toMatchObject({ success: true, count: 2, subfolder: 'Pose' })
    expect((done.saved as string[])[0]).toMatch(/\.jpg$/) // 魔数定扩展名
    expect((done.saved as string[])[1]).toMatch(/\.png$/)
    try {
      exportSet({ files: [{ data: 'garbage!!', name: 'x' }, { data: PNG_B64, name: 'y' }] })
      expect.unreachable()
    } catch (exc) {
      // 半批不落盘：第二张合法也不写
      expect((exc as PoseError).code).toBe('pose_image_invalid')
    }
    expect((done.saved as string[]).every((name) => fs.existsSync(path.join(paths.galleryDir(), 'Pose', name)))).toBe(true)
    try {
      exportSet({ files: [] })
      expect.unreachable()
    } catch (exc) {
      expect((exc as PoseError).message).toContain('图组是空的')
    }
  })

  it('statusPayload：没装 → installed false + 指引；装上 → package 级 + 桥契约齐', () => {
    const bare = statusPayload()
    expect(bare.installed).toBe(false)
    expect(String(bare.hint)).toContain('未找到姿势包')
    const caps = bare.caps as Record<string, boolean>
    expect(caps.pose).toBe(true)
    expect(caps.hostUi).toBe(true)
    expect((bare.bridge as Record<string, unknown>).messages).toContain('pose:ready')

    const dist = path.join(tmp, 'package-pose')
    fs.mkdirSync(path.join(dist, 'models'), { recursive: true })
    fs.writeFileSync(path.join(dist, 'index.html'), '<html></html>', 'utf8')
    const installed = statusPayload()
    expect(installed.installed).toBe(true)
    expect(installed.dist_source).toBe('package')
    expect(installed.models_present).toBe(false) // models/ 空：出画布挂不出人
    expect(String(installed.hint)).toContain('缺素体')
    fs.writeFileSync(path.join(dist, 'models', 'body.glb'), 'x', 'utf8')
    expect(statusPayload().models_present).toBe(true)
  })

  it('libEntries：缺库 0；count 照读；坏索引 0', () => {
    expect(libEntries()).toBe(0)
    const lib = paths.poseLibDir()
    fs.mkdirSync(lib, { recursive: true })
    fs.writeFileSync(path.join(lib, 'index.json'), JSON.stringify({ count: 7 }), 'utf8')
    expect(libEntries()).toBe(7)
    fs.writeFileSync(path.join(lib, 'index.json'), '{oops', 'utf8')
    expect(libEntries()).toBe(0)
    fs.writeFileSync(path.join(lib, 'index.json'), JSON.stringify({ entries: [1, 2, 3] }), 'utf8')
    expect(libEntries()).toBe(3)
  })

  it('sceneNames：只认 .json、按名排序、半成品不算', () => {
    const scenes = paths.poseScenesDir()
    fs.mkdirSync(scenes, { recursive: true })
    fs.writeFileSync(path.join(scenes, 'b.json'), '{}', 'utf8')
    fs.writeFileSync(path.join(scenes, 'a.json'), '{}', 'utf8')
    fs.writeFileSync(path.join(scenes, 'half.tmp'), 'x', 'utf8')
    expect(sceneNames()).toEqual(['a', 'b'])
  })
})