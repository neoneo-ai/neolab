import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import { createServer, type Server } from 'node:http'
import type { AddressInfo } from 'node:net'
import * as cloud from '../src/core/cloud.ts'
import * as paths from '../src/core/paths.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

const PNG = Buffer.from([0x89, 0x50, 0x4e, 0x47, 1, 2, 3])

/** 假云端：索引与文件都从本地发，取件腿真跑（不打公网）。 */
interface FakeCloud {
  base: string
  close: () => Promise<void>
}

async function startFakeCloud(routes: Record<string, unknown | Buffer>): Promise<FakeCloud> {
  const server: Server = createServer((req, res) => {
    // 中文路径在请求行里是百分号编码的：解码后再对路由表
    const url = decodeURIComponent(String(req.url ?? ''))
    const hit = Object.prototype.hasOwnProperty.call(routes, url) ? routes[url] : undefined
    if (hit === undefined) {
      res.writeHead(404)
      res.end('not found')
      return
    }
    if (Buffer.isBuffer(hit)) {
      res.writeHead(200, { 'content-type': 'image/png' })
      res.end(hit)
      return
    }
    res.writeHead(200, { 'content-type': 'application/json' })
    res.end(JSON.stringify(hit))
  })
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve))
  const port = (server.address() as AddressInfo).port
  return {
    base: `http://127.0.0.1:${port}`,
    close: () => new Promise<void>((resolve) => {
      server.closeAllConnections?.()
      server.close(() => resolve())
    }),
  }
}

const INDEX = {
  version: 2,
  generated_at: '2026-12-01T00:00:00Z',
  directories: {
    人物: { count: 1, index: '人物/index.json', rev: 'r1', tags: ['prompts'], covers: [{ filename: 'a.png', thumbnail: '人物/thumbs/a.jpg' }] },
  },
}

const DIR_INDEX = {
  version: 2,
  rev: 'r1',
  items: [{ filename: 'a.png', type: 'image', size: 7, mtime: 1800000000, thumbnail: '人物/thumbs/a.jpg' }],
}

describe('cloud 网络腿（参照实现 cloud.py 的判据镜像）', () => {
  let env: EnvSnapshot
  let tmp: string

  beforeEach(() => {
    env = snapshotEnv()
    tmp = makeTmpDir('cloud-net-')
    process.env.NEO_STUDIO_DATA = tmp
    paths.resetPathCache()
    paths.ensureDirs()
    cloud.resetCloudState()
    // 云端地址钉到假云端
    fs.mkdirSync(paths.configsDir(), { recursive: true })
    fs.writeFileSync(path.join(paths.configsDir(), 'oss_presets.json'), JSON.stringify({}), 'utf8')
  })

  afterEach(() => {
    restoreEnv(env)
    paths.resetPathCache()
    rmTmp(tmp)
  })

  async function withCloud<T>(routes: Record<string, unknown | Buffer>, fn: (base: string) => Promise<T>): Promise<T> {
    const fake = await startFakeCloud(routes)
    // 配置指向假云端：index_url 与 base_url 都换掉
    const cfgFile = path.join(paths.configsDir(), 'oss_presets.json')
    fs.writeFileSync(cfgFile, JSON.stringify({
      enabled: true,
      index_url: `${fake.base}/index.json`,
      base_url: fake.base,
      sync_interval_hours: 24,
    }), 'utf8')
    try {
      return await fn(fake.base)
    } finally {
      await fake.close()
    }
  }

  it('mainIndex：取到 → 写缓存 + 内存新鲜度（同引用命中）；reset 后重取', async () => {
    await withCloud({ '/index.json': INDEX }, async () => {
      const first = await cloud.mainIndex()
      expect(first).toMatchObject({ version: 2 })
      // 缓存落盘了
      expect(fs.existsSync(cloud.indexCachePath())).toBe(true)
      // 新鲜期内存命中：同一枚引用，不再打云端
      const again = await cloud.mainIndex()
      expect(again).toBe(first)
      // 清掉进程内新鲜度：回落缓存文件（服务器还活着，但这一发验的是缓存底座）
      cloud.resetCloudState()
      const afterReset = await cloud.mainIndex()
      expect(afterReset).toMatchObject({ version: 2 })
    })
  })

  it('mainIndex：云端挂了 → 回落缓存；连缓存都没有 → cloud_offline', async () => {
    // 先成功取一次把缓存落盘
    await withCloud({ '/index.json': INDEX }, async () => {
      await cloud.mainIndex()
    })
    // 服务器已关：清掉内存新鲜度，逼这一发走网络 → 挂 → 回落缓存那份
    cloud.resetCloudState()
    const cached = await cloud.mainIndex()
    expect(cached).toMatchObject({ version: 2 })
    // 没缓存的世界：cloud_offline
    rmTmp(tmp)
    tmp = makeTmpDir('cloud-net-off-')
    process.env.NEO_STUDIO_DATA = tmp
    paths.resetPathCache()
    paths.ensureDirs()
    cloud.resetCloudState()
    fs.mkdirSync(paths.configsDir(), { recursive: true })
    fs.writeFileSync(path.join(paths.configsDir(), 'oss_presets.json'), JSON.stringify({
      enabled: true, index_url: 'http://127.0.0.1:1/index.json',
    }), 'utf8')
    await expect(cloud.mainIndex()).rejects.toMatchObject({ code: 'cloud_offline' })
  })

  it('mainIndex：云端关了 → cloud_disabled（不拿默认地址撞公网）', async () => {
    fs.writeFileSync(path.join(paths.configsDir(), 'oss_presets.json'), JSON.stringify({ enabled: false }), 'utf8')
    await expect(cloud.mainIndex()).rejects.toMatchObject({ code: 'cloud_disabled' })
    await expect(cloud.ensurePreview('x.mp4', 'r1')).rejects.toMatchObject({ code: 'cloud_disabled' })
  })

  it('dirIndex：rev 对上吃缓存（服务器换内容也不动）；rev 不一致重取并盖新戳', async () => {
    // 预写一份 rev=r1 的目录索引缓存；服务器上的主索引与目录索引都是 rev=r2
    const dirCacheFile = cloud.dirIndexPath('人物')
    fs.mkdirSync(path.dirname(dirCacheFile), { recursive: true })
    fs.writeFileSync(dirCacheFile, JSON.stringify({ rev: 'r1', items: [{ filename: 'old.png' }] }), 'utf8')
    await withCloud({
      '/index.json': { ...INDEX, directories: { 人物: { ...INDEX.directories.人物, rev: 'r2' } } },
      '/人物/index.json': { ...DIR_INDEX, rev: 'r2' },
    }, async () => {
      const refetched = await cloud.dirIndex('人物')
      // rev 不一致 → 重取：拿到的是服务器那份（rev 被主索引盖成 r2），不是缓存里的 old.png
      expect(refetched.rev).toBe('r2')
      expect((refetched.items as Array<Record<string, unknown>>)[0].filename).toBe('a.png')
      // 盖戳落盘：缓存文件里就是 r2
      expect(fs.readFileSync(dirCacheFile, 'utf8')).toContain('"r2"')
      // rev 对上：直接吃缓存 —— 服务器上的目录索引换成别的内容也不动它
      fs.writeFileSync(dirCacheFile, JSON.stringify({ rev: 'r2', items: [{ filename: 'cached.png' }] }), 'utf8')
      const fromCache = await cloud.dirIndex('人物')
      expect((fromCache.items as Array<Record<string, unknown>>)[0].filename).toBe('cached.png')
      // 不存在的目录：cloud_dir_unknown
      await expect(cloud.dirIndex('不在')).rejects.toMatchObject({ code: 'cloud_dir_unknown' })
    })
  })

  it('ensureFile / ensureThumb：下载到缓存；第二发吃缓存不再打云端', async () => {
    await withCloud({
      '/index.json': INDEX,
      '/人物/a.png': PNG,
      '/人物/thumbs/a.jpg': PNG,
    }, async () => {
      // 服务器活着：先把原文件与缩略图都下载到位
      const file = await cloud.ensureFile('人物', 'a.png')
      expect(fs.readFileSync(file).equals(PNG)).toBe(true)
      expect(cloud.cachedFile('人物', 'a.png')).toBe(file)
      const thumb = await cloud.ensureThumb('人物/thumbs/a.jpg', 'r1')
      expect(fs.existsSync(thumb)).toBe(true)
      expect(path.extname(thumb)).toBe('.jpg')
      // 配置换成死端口：两发都必须吃缓存，一个字节都不再打云端
      fs.writeFileSync(path.join(paths.configsDir(), 'oss_presets.json'), JSON.stringify({
        enabled: true, index_url: 'http://127.0.0.1:1/index.json', base_url: 'http://127.0.0.1:1',
      }), 'utf8')
      expect(await cloud.ensureFile('人物', 'a.png')).toBe(file)
      expect(await cloud.ensureThumb('人物/thumbs/a.jpg', 'r1')).toBe(thumb)
    })
  })

  it('ensureFile：坐标不安全显式 cloud_path_forbidden', async () => {
    await expect(cloud.ensureFile('../evil', 'a.png')).rejects.toMatchObject({ code: 'cloud_path_forbidden' })
  })

  it('itemRow / listCloud：索引条 → 素材行（w/h 给 0、cached 照实）', async () => {
    const row = cloud.itemRow('人物', DIR_INDEX.items[0] as Record<string, unknown>)
    expect(row).toMatchObject({
      id: 'cloud/人物/a.png', name: '人物/a.png', basename: 'a.png',
      kind: 'image', ext: '.png', size: 7, modified: 1800000000,
      w: 0, h: 0, thumb_ok: true, has_text: false, has_preview: false, cached: false,
    })
    const listed = cloud.listCloud('人物', DIR_INDEX, 60, 0)
    expect(listed.total).toBe(1)
    expect((listed.items as unknown[])).toHaveLength(1)
    // kind 过滤
    expect(cloud.listCloud('人物', DIR_INDEX, 60, 0, 'video').total).toBe(0)
  })

  it('rootDirsPayload：目录卡带 rev 戳与缓存判定', () => {
    const payload = cloud.rootDirsPayload(INDEX, 'tok')
    expect(payload.id).toBe('cloud')
    const dirs = payload.dirs as Array<Record<string, unknown>>
    expect(dirs).toHaveLength(1)
    expect(dirs[0]).toMatchObject({
      id: 'cloud/人物', name: '人物', kind: 'dir', count: 1,
      cover: 'cloud/人物/a.png', tags: ['prompts'], rev: 'r1', cached: false,
    })
    expect(String(dirs[0].cover_url)).toContain('mode=thumb')
    expect(String(dirs[0].cover_url)).toContain('neo_token=tok')
  })
})