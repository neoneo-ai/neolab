import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import * as paths from '../src/core/paths.ts'
import {
  CanvasError, MAX_NODES, canvasDelete, canvasList, canvasProject, canvasRename,
  canvasSave, canvasUpload, cleanProject, indexList,
} from '../src/core/canvas.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

describe('canvas（参照实现 canvas.py 的判据镜像）', () => {
  let env: EnvSnapshot
  let tmp: string

  beforeEach(() => {
    env = snapshotEnv()
    tmp = makeTmpDir('canvas-')
    process.env.NEO_STUDIO_DATA = tmp
    paths.resetPathCache()
    paths.ensureDirs()
  })

  afterEach(() => {
    restoreEnv(env)
    paths.resetPathCache()
    rmTmp(tmp)
  })

  function node(overrides: Record<string, unknown> = {}): Record<string, unknown> {
    return { id: 'n1', type: 'gen', title: '生成', position: { x: 10, y: 20 }, width: 340, height: 240, ...overrides }
  }

  it('cleanProject：上限截断、悬空连线剔除、视口钳制、背景模式白名单', () => {
    const nodes = Array.from({ length: MAX_NODES + 10 }, (_, i) => node({ id: `n${i}` }))
    const payload = {
      nodes: [...nodes, { id: '' }, 'not-an-object', { id: 'n0', type: '' }],
      connections: [
        { fromNodeId: 'n0', toNodeId: 'n1' }, // 有效
        { fromNodeId: 'n0', toNodeId: 'n0' }, // 自己连自己
        { fromNodeId: 'n0', toNodeId: 'ghost' }, // 端点不在
        { fromNodeId: '', toNodeId: 'n1' }, // 空端点
      ],
      viewport: { x: 1, y: 2, k: 99 },
      background_mode: 'checker',
      unknown_key: 'ignored',
    }
    const cleaned = cleanProject(payload)
    expect((cleaned.nodes as unknown[]).length).toBe(MAX_NODES)
    const conns = cleaned.connections as Array<Record<string, unknown>>
    expect(conns).toHaveLength(1)
    expect(conns[0].fromNodeId).toBe('n0')
    const viewport = cleaned.viewport as Record<string, number>
    expect(viewport).toEqual({ x: 1, y: 2, k: 5 })
    expect(cleaned.background_mode).toBe('dots')
    expect('unknown_key' in cleaned).toBe(false)
  })

  it('保存 → 列表 → 读回：形状与标题口径', () => {
    const saved = canvasSave({ nodes: [node()], connections: [], viewport: {}, title: '我的画布' })
    expect(saved.success).toBe(true)
    expect(String(saved.id).startsWith('canvas-')).toBe(true) // 时间戳十六进制
    expect(saved.title).toBe('我的画布')
    const list = canvasList()
    expect(list).toHaveLength(1)
    expect(list[0].id).toBe(saved.id)
    const project = canvasProject(saved.id)
    expect(project.id).toBe(saved.id)
    expect(project.title).toBe('我的画布')
    expect(project.nodes).toHaveLength(1)
    expect(fs.existsSync(path.join(paths.canvasDir(), `${saved.id}.json`))).toBe(true)
  })

  it('索引是可删的缓存：删掉 index.json 只从文件重建', () => {
    canvasSave({ id: 'keep-me', title: '甲' })
    canvasSave({ id: 'keep-too', title: '乙' })
    expect(indexList().length).toBe(2)
    fs.unlinkSync(path.join(paths.canvasDir(), 'index.json'))
    const rebuilt = indexList()
    expect(rebuilt.map((e) => e.id).sort()).toEqual(['keep-me', 'keep-too'])
  })

  it('空标题保存：已有画布沿用旧标题，新的落「未命名画布」', () => {
    canvasSave({ id: 'titled', title: '有名字' })
    const again = canvasSave({ id: 'titled', title: '   ' })
    expect(again.title).toBe('有名字')
    const fresh = canvasSave({ title: '' })
    expect(fresh.title).toBe('未命名画布')
  })

  it('重命名：文件与索引一起换；空名字显式拒', () => {
    canvasSave({ id: 'rename-me', title: '旧名' })
    const done = canvasRename({ id: 'rename-me', title: '新名' })
    expect(done).toMatchObject({ success: true, id: 'rename-me', title: '新名' })
    expect(canvasProject('rename-me').title).toBe('新名')
    expect(indexList().find((e) => e.id === 'rename-me')!.title).toBe('新名')
    expect(() => canvasRename({ id: 'rename-me', title: '  ' })).toThrow(CanvasError)
    try {
      canvasRename({ id: 'rename-me', title: ' ' })
    } catch (exc) {
      expect((exc as CanvasError).code).toBe('canvas_title_empty')
    }
  })

  it('删除：只删当前这一张，别人的一张不碰；不存在的 id 也报不合法', () => {
    canvasSave({ id: 'a1', title: '甲' })
    canvasSave({ id: 'b1', title: '乙' })
    canvasDelete({ id: 'a1' })
    expect(canvasList().map((e) => e.id)).toEqual(['b1'])
    expect(fs.existsSync(path.join(paths.canvasDir(), 'a1.json'))).toBe(false)
    try {
      canvasDelete({ id: '../evil' })
      expect.unreachable()
    } catch (exc) {
      expect((exc as CanvasError).code).toBe('canvas_id_invalid')
    }
  })

  it('读一张不存在的画布：canvas_not_found 404', () => {
    try {
      canvasProject('nope')
      expect.unreachable()
    } catch (exc) {
      expect((exc as CanvasError).code).toBe('canvas_not_found')
      expect((exc as CanvasError).status).toBe(404)
    }
  })

  it('拖拽上传：落输入目录、白名单外拒、空体拒、同名追加序号', () => {
    const png = Buffer.from([0x89, 0x50, 0x4e, 0x47, 1, 2, 3])
    const first = canvasUpload('拖进来的图.png', png)
    expect(first.success).toBe(true)
    expect(first.filename).toMatch(/拖进来的图\.png/)
    expect(first.subfolder).toBe('')
    expect(fs.existsSync(path.join(paths.inputRoot(), first.filename as string))).toBe(true)
    const second = canvasUpload('拖进来的图.png', png)
    expect(second.filename).not.toBe(first.filename) // 同名追加序号，不覆盖
    try {
      canvasUpload('evil.exe', png)
      expect.unreachable()
    } catch (exc) {
      expect((exc as CanvasError).code).toBe('canvas_drop_type_unsupported')
    }
    try {
      canvasUpload('x.png', Buffer.alloc(0))
      expect.unreachable()
    } catch (exc) {
      expect((exc as CanvasError).code).toBe('canvas_upload_empty')
    }
  })
})