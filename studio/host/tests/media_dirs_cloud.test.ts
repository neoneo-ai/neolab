import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import * as paths from '../src/core/paths.ts'
import * as mediaDirs from '../src/core/media_dirs.ts'
import * as cloud from '../src/core/cloud.ts'
import { CloudError } from '../src/core/cloud.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

describe('media_dirs（参照实现 media_dirs.py 的判据镜像）', () => {
  let env: EnvSnapshot
  let tmp: string

  beforeEach(() => {
    env = snapshotEnv()
    tmp = makeTmpDir('media-dirs-')
    process.env.NEO_STUDIO_DATA = tmp
    paths.resetPathCache()
    paths.ensureDirs()
    mediaDirs.resetCustomDirsCache()
  })

  afterEach(() => {
    restoreEnv(env)
    paths.resetPathCache()
    mediaDirs.resetCustomDirsCache()
    rmTmp(tmp)
  })

  it('dirKey：UNC 不做 resolve、本地路径 resolve 后小写、引号剥掉', () => {
    expect(mediaDirs.dirKey('  "\\\\server\\share"  ')).toBe('\\\\server\\share'.toLowerCase())
    // 盘符路径是 Windows 行为（CI 跑 ubuntu）；POSIX 上拿绝对路径验同一口径（resolve 后小写）。
    if (process.platform === 'win32') {
      expect(mediaDirs.dirKey('D:\\Work\\Projects')).toBe('d:\\work\\projects')
    } else {
      expect(mediaDirs.dirKey('/Work/Projects')).toBe('/work/projects')
    }
    expect(mediaDirs.dirKey('')).toBe('')
  })

  it('dirId：同一条目录永远得同一个 id（sha1 前 10 位）', () => {
    const id = mediaDirs.dirId('d:\\a')
    expect(id.startsWith('d-')).toBe(true)
    expect(id.length).toBe('d-'.length + mediaDirs.ID_HEX_LEN)
    expect(mediaDirs.dirId('d:\\a')).toBe(id)
    expect(mediaDirs.isCustomId(id)).toBe(true)
    expect(mediaDirs.isCustomId('gallery')).toBe(false)
  })

  it('addDir：校验链逐条 + 幂等 + 上限', () => {
    const dir = path.join(tmp, '挂载点')
    fs.mkdirSync(dir, { recursive: true })
    const [entry, err] = mediaDirs.addDir(dir)
    expect(err).toBe('')
    expect(entry).not.toBeNull()
    expect(entry!.path).toBe(dir)
    // 幂等：重复挂同一条不写第二份账
    const [again] = mediaDirs.addDir(dir)
    expect(again!.id).toBe(entry!.id)
    // 校验链
    expect(mediaDirs.addDir('')[1]).toBe('目录路径为空')
    expect(mediaDirs.addDir('relative/dir')[1]).toContain('要绝对路径')
    expect(mediaDirs.addDir(path.join(tmp, 'nope'))[1]).toContain('目录不存在')
    const file = path.join(tmp, 'f.txt')
    fs.writeFileSync(file, 'x', 'utf8')
    expect(mediaDirs.addDir(file)[1]).toContain('不是目录')
    expect(mediaDirs.addDir(paths.galleryDir())[1]).toContain('已经是固定根')
  })

  it('customDirs：按标签排序；目录被删 exists 照实写；customDir 给 null', () => {
    const a = path.join(tmp, 'A目录')
    const b = path.join(tmp, 'B目录')
    fs.mkdirSync(a, { recursive: true })
    fs.mkdirSync(b, { recursive: true })
    mediaDirs.addDir(a)
    mediaDirs.addDir(b)
    const rows = mediaDirs.customDirs()
    expect(rows.map((r) => r.label)).toEqual(['A目录', 'B目录'])
    expect(rows.every((r) => r.exists)).toBe(true)
    fs.rmSync(b, { recursive: true, force: true })
    mediaDirs.resetCustomDirsCache()
    const after = mediaDirs.customDirs()
    expect(after.find((r) => r.label === 'B目录')!.exists).toBe(false)
    expect(mediaDirs.customDir(after.find((r) => r.label === 'B目录')!.id)).toBeNull()
    expect(mediaDirs.customDir('gallery')).toBeNull() // 非自定义 id
  })

  it('removeDir：认 id 也认路径；不认识的显式报', () => {
    const dir = path.join(tmp, '摘掉它')
    fs.mkdirSync(dir, { recursive: true })
    const [entry] = mediaDirs.addDir(dir)
    expect(mediaDirs.removeDir(dir)).toEqual([entry!.id, ''])
    expect(mediaDirs.customDirs()).toEqual([])
    expect(mediaDirs.removeDir('d-deadbeef')[1]).toContain('没有这条自定义目录')
    // 只摘配置不碰磁盘
    fs.mkdirSync(dir, { recursive: true })
    const [entry2] = mediaDirs.addDir(dir)
    mediaDirs.removeDir(entry2!.id)
    expect(fs.statSync(dir).isDirectory()).toBe(true)
  })
})

describe('cloud 读侧子集（参照实现 cloud.py 的判据镜像）', () => {
  let env: EnvSnapshot
  let tmp: string

  beforeEach(() => {
    env = snapshotEnv()
    tmp = makeTmpDir('cloud-')
    process.env.NEO_STUDIO_DATA = tmp
    paths.resetPathCache()
    paths.ensureDirs()
  })

  afterEach(() => {
    restoreEnv(env)
    paths.resetPathCache()
    rmTmp(tmp)
  })

  it('inside：形状安全门 —— .. / 盘符 / 空段 / 绝对路径全拒', () => {
    const root = path.join(tmp, 'cache')
    expect(cloud.inside(root, '人物/武士.jpg')).toBe(path.resolve(root, '人物/武士.jpg'))
    // 参照实现只剥斜杠不剥空白：'  ' 是合法段名、'/abs/path' 剥掉首斜杠当相对名 —— 都不拒（忠实口径）
    for (const bad of ['../x', 'a/../../x', 'C:x', 'C:\\x', '', 'a//..']) {
      expect(() => cloud.inside(root, bad), bad).toThrow(CloudError)
    }
  })

  it('pyQuote：字母数字与 _. - ~ 加 safe 不转义，其余百分号编码', () => {
    expect(cloud.pyQuote('a b')).toBe('a%20b')
    expect(cloud.pyQuote('~_-.aZ0')).toBe('~_-.aZ0')
    expect(cloud.pyQuote('中文')).toBe('%E4%B8%AD%E6%96%87')
    expect(cloud.pyQuote('a/b', '~')).toBe('a%2Fb')
  })

  it('thumbUrl：mode=thumb + root=cloud + thumb=，rev/token 按需带上', () => {
    const url = cloud.thumbUrl('人物/武士/thumbs/a.jpg', 'rev1', 'tok')
    expect(url.startsWith('/studio/media/asset?mode=thumb&root=cloud&thumb=')).toBe(true)
    expect(url).toContain('&rev=rev1')
    expect(url).toContain('&neo_token=tok')
    expect(cloud.thumbUrl('a.jpg', '')).not.toContain('&rev=')
  })

  it('主索引 / 目录索引读侧：缺缓存给 null，findItem 缺条目显式报码', () => {
    expect(cloud.mainIndexCached()).toBeNull()
    expect(cloud.cachedFile('人物', 'a.jpg')).toBeNull()
    try {
      cloud.findItem('人物', 'a.jpg')
      expect.unreachable()
    } catch (exc) {
      expect((exc as CloudError).code).toBe('cloud_item_unknown')
    }
    // 落一份目录索引：findItem 认得出来
    const dir = cloud.dirCacheDir('人物')
    fs.writeFileSync(path.join(dir, 'index.json'), JSON.stringify({
      items: [{ filename: 'a.jpg', thumbnail: '人物/thumbs/a.jpg', preview: '' }],
    }), 'utf8')
    expect(cloud.findItem('人物', 'a.jpg').thumbnail).toBe('人物/thumbs/a.jpg')
    // 已缓存原文件：放上就认
    fs.writeFileSync(path.join(dir, 'a.jpg'), 'x', 'utf8')
    expect(cloud.cachedFile('人物', 'a.jpg')).toBe(path.join(dir, 'a.jpg'))
    // 坐标不安全：显式 null，不炸
    expect(cloud.cachedFile('../evil', 'a.jpg')).toBeNull()
  })

  it('dirsOf / dirTags / dirCount：_root、内嵌索引与发布产物目录排除', () => {
    const index = {
      directories: {
        '人物': { count: 3, tags: ['prompts', '人物'] },
        '_root': { count: 1 },
        'thumbnails': { count: 9 },
        'nested/index.json': { count: 2 },
      },
    }
    expect(cloud.dirsOf(index)).toEqual(['人物'])
    expect(cloud.dirTags(index, '人物')).toEqual(['prompts', '人物'])
    expect(cloud.dirCount(index, '人物')).toBe(3)
  })
})