import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import * as cloud from '../src/core/cloud.ts'
import * as paths from '../src/core/paths.ts'
import * as prompts from '../src/core/prompts.ts'
import {
  bodyKey, coverPath, localBodyKey, mirrorFiles, mirrorIsSame, mirrorKey, mirrorName,
  pair, pools, rowTitle, sidecarSplit, syncPromptMirror, tagsApply, writeCover,
  writeCoverPointer,
} from '../src/core/prompt_mirror.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

const PNG_1X1 = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
  'base64',
)

describe('prompt_mirror（参照实现 prompt_mirror.py 的判据镜像）', () => {
  let env: EnvSnapshot
  let tmp: string

  beforeEach(() => {
    env = snapshotEnv()
    tmp = makeTmpDir('mirror-')
    process.env.NEO_STUDIO_DATA = tmp
    paths.resetPathCache()
    paths.ensureDirs()
    // 进程内主索引新鲜度是模块级的：用例之间必须清，否则上一发的索引会顶掉新写的缓存
    cloud.resetCloudState()
    // 云端地址钉死端口：镜像同步的取件腿真跑，判据全走「缓存为准 / 显式 offline」，不打公网
    fs.mkdirSync(paths.configsDir(), { recursive: true })
    fs.writeFileSync(path.join(paths.configsDir(), 'oss_presets.json'), JSON.stringify({
      enabled: true,
      index_url: 'http://127.0.0.1:1/index.json',
      base_url: 'http://127.0.0.1:1',
    }), 'utf8')
  })

  afterEach(() => {
    restoreEnv(env)
    paths.resetPathCache()
    rmTmp(tmp)
  })

  it('mirrorName：非法字符 / emoji / 变体选择符全剥，超长按词边界截', () => {
    expect(mirrorName('a/b:c*d?e"f<g>h|i')).toBe('abcdefghi')
    expect(mirrorName('🎉提示词')).toBe('提示词') // 星体 emoji 段整剥
    expect(mirrorName('x\uFE0Fy\u200Dz')).toBe('xyz') // 变体选择符与零宽连接符
    expect(mirrorName('  前后空白  ')).toBe('前后空白')
    // 60 个词截到 50 码点内、词边界收口、尾部点与空白不留
    const long = Array.from({ length: 15 }, (_, i) => `word${i}`).join(' ')
    const cut = mirrorName(long)
    expect(cut.length).toBeLessThanOrEqual(50)
    expect(cut.endsWith(' ')).toBe(false)
    expect(long.startsWith(cut.replace(/ +$/, ''))).toBe(true)
    // 码点口径：50 个汉字不截（BMP 内 UTF-16 单元 = 码点）
    expect(mirrorName('字'.repeat(50))).toBe('字'.repeat(50))
  })

  it('mirrorKey：小写、只留字母数字与汉字', () => {
    expect(mirrorKey('Hello, World! 中文')).toBe('helloworld中文')
    expect(mirrorKey('')).toBe('')
  })

  it('mirrorIsSame：整名相等就认；前缀比对有 8 位下限', () => {
    expect(mirrorIsSame('古风提示词', '古风提示词')).toBe(true)
    // 池名是标题前截（8 位下限）：短过 8 位的前缀谁都像谁，不认
    expect(mirrorIsSame('古风提示词很长很', '古风提示词很长很长的一段话')).toBe(true)
    expect(mirrorIsSame('古风提示词', '古风提示词很长很长的一段话')).toBe(false)
    expect(mirrorIsSame('Mine', 'Minefield tactics')).toBe(false) // 短名谁都像谁
    expect(mirrorIsSame('', 'x')).toBe(false)
  })

  it('rowTitle：旁车预览首行 `标题：X`，没有就退文件名 stem', () => {
    expect(rowTitle('a.b.mp4', '标题：我的标题\n正文')).toBe('我的标题')
    expect(rowTitle('a.b.mp4', '没有标题行')).toBe('a.b')
    expect(rowTitle('.png', '')).toBe('.png')
  })

  it('sidecarSplit：标题 + 提示词段 + 尾部记账行剥离，标签前置拼接', () => {
    const [title, body, tags] = sidecarSplit(
      '标题：T\n提示词：P1\nP2\n说明：S\n标签：a, b\n来源：X',
    )
    expect(title).toBe('T')
    expect(body).toBe('P1\nP2')
    expect(tags).toEqual(['a', 'b'])
    // 标签行自下而上处理、每行拼在前面：最终顺序与文档序一致
    const two = sidecarSplit('提示词：P\n标签：a\n标签：b')
    expect(two[2]).toEqual(['a', 'b'])
    // 标签上限 5 枚
    const many = sidecarSplit(`提示词：P\n标签：${['t1', 't2', 't3', 't4', 't5', 't6'].join(',')}`)
    expect(many[2]).toHaveLength(5)
  })

  it('pair：标题前缀认不出再比正文前缀（≥120 位）', () => {
    const longBody = 'x'.repeat(130)
    expect(pair('同一条提示词名字', 'k', '同一条提示词名字长尾巴', 'p')).toBe(true)
    expect(pair('池内名', longBody.slice(0, 130), '别的标题', longBody)).toBe(true)
    expect(pair('池内名', 'short', '别的标题', longBody)).toBe(false) // 正文键太短不拿前缀当依据
  })

  it('bodyKey / localBodyKey：同一份正文两把键对得上', () => {
    const content = '标题：T\n提示词：一段很长的正文'.padEnd(200, '尾')
    const file = path.join(tmp, 'x.txt')
    fs.writeFileSync(file, sidecarSplit(content)[1], 'utf8')
    expect(localBodyKey(file)).toBe(bodyKey(content))
    expect(localBodyKey(path.join(tmp, '不在.txt'))).toBe('')
  })

  it('pools / mirrorFiles / coverPath：两处落点与封面名', () => {
    const [imagePool, videoPool] = pools('人物')
    expect(imagePool).toBe(path.join(prompts.poolDir('presets'), '人物'))
    expect(videoPool).toBe(path.join(prompts.poolDir('presets'), 'video', '人物'))
    fs.mkdirSync(imagePool, { recursive: true })
    fs.writeFileSync(path.join(imagePool, '甲.txt'), 'x', 'utf8')
    fs.writeFileSync(path.join(imagePool, '_tags_index.json'), '{}', 'utf8') // 记账不算
    expect(mirrorFiles('人物').map((p) => path.basename(p))).toEqual(['甲.txt'])
    expect(path.basename(coverPath(path.join(imagePool, '甲.txt')))).toBe('甲.jpg')
  })

  it('writeCover：真图出 JPEG；源读不动落原字节；空源给 false', async () => {
    const src = path.join(tmp, 'cover_src.png')
    fs.writeFileSync(src, PNG_1X1)
    const cover = path.join(tmp, 'cover.jpg')
    expect(await writeCover(src, cover)).toBe(true)
    expect(fs.statSync(cover).size).toBeGreaterThan(0)
    // 坏源：原字节落盘（卡片照样有图位）
    const junk = path.join(tmp, 'junk.bin')
    fs.writeFileSync(junk, Buffer.from([0, 1, 2, 3]))
    const junkCover = path.join(tmp, 'junk.jpg')
    expect(await writeCover(junk, junkCover)).toBe(true)
    expect(fs.readFileSync(junkCover).equals(Buffer.from([0, 1, 2, 3]))).toBe(true)
    expect(await writeCover(path.join(tmp, '不在.png'), path.join(tmp, 'no.jpg'))).toBe(false)
  })

  it('writeCoverPointer：指针键位与 subfolder 坐标', () => {
    const cover = path.join(tmp, '甲.jpg')
    writeCoverPointer(cover, '成片.mp4', '人物', 'video', [1920, 1080])
    const pointer = JSON.parse(fs.readFileSync(path.join(tmp, '甲.cover.json'), 'utf8'))
    expect(pointer).toEqual({
      filename: '成片.mp4', subfolder: 'cloud/人物', kind: 'video', w: 1920, h: 1080,
    })
  })

  it('tagsApply：补的带标签、删的连键收；空发不写文件', () => {
    const file = prompts.tagsFile('presets')
    fs.mkdirSync(path.dirname(file), { recursive: true })
    fs.writeFileSync(file, JSON.stringify({ '人物/旧条': ['x'], '人物/新条': ['y'] }), 'utf8')
    tagsApply({ '人物/新条': ['云端标签'] }, ['人物/旧条'])
    expect(JSON.parse(fs.readFileSync(file, 'utf8'))).toEqual({ '人物/新条': ['云端标签'] })
    const before = fs.statSync(file).mtimeMs
    tagsApply({}, [])
    expect(fs.statSync(file).mtimeMs).toBe(before) // 空发不写
  })

  // ---------------- syncPromptMirror：离线口径（缓存为准） ----------------

  function writeCache(index: Record<string, unknown>, dirName: string, dirIndex: Record<string, unknown> | null): void {
    fs.mkdirSync(cloud.cloudDir(), { recursive: true })
    fs.writeFileSync(cloud.indexCachePath(), JSON.stringify(index), 'utf8')
    if (dirIndex !== null) {
      fs.mkdirSync(path.dirname(cloud.dirIndexPath(dirName)), { recursive: true })
      fs.writeFileSync(cloud.dirIndexPath(dirName), JSON.stringify(dirIndex), 'utf8')
    }
  }

  it('同步：主索引里没带 prompts 标签的目录 → 空发', async () => {
    const result = await syncPromptMirror({ directories: { '其它': { count: 1 } } })
    expect(result).toEqual({ directories: 0, mirrored: 0, added: 0, removed: 0, covers: 0, offline: [] })
  })

  it('同步：目录索引没缓存 → 这一处记 offline、不动池子', async () => {
    writeCache({ directories: { 人物: { count: 2, rev: 'r1', tags: ['prompts'] } } }, '人物', null)
    const result = await syncPromptMirror()
    expect(result.directories).toBe(1)
    expect(result.offline).toEqual(['人物'])
    expect(result.mirrored).toBe(0)
  })

  it('同步：rev 对上的缓存索引 → 扫得动；旁车没缓存 → 显式跳不补', async () => {
    writeCache(
      { directories: { 人物: { count: 1, rev: 'r1', tags: ['prompts'] } } },
      '人物',
      { rev: 'r1', items: [{ filename: '甲.png', type: 'image', txt_content: '标题：甲' }] },
    )
    const result = await syncPromptMirror()
    expect(result.directories).toBe(1)
    expect(result.mirrored).toBe(1)
    expect(result.added).toBe(0) // 旁车下载腿批次 5 才接：显式跳，不补也不炸
    expect(result.offline).toEqual([])
  })

  it('同步：rev 对不上（断网回落）→ 不删池子里的条，记 offline', async () => {
    const [imagePool] = pools('人物')
    fs.mkdirSync(imagePool, { recursive: true })
    const stale = path.join(imagePool, '旧条.txt')
    fs.writeFileSync(stale, '旧条正文', 'utf8')
    writeCache(
      { directories: { 人物: { count: 1, rev: 'r2', tags: ['prompts'] } } },
      '人物',
      { rev: 'r1', items: [{ filename: '新条.png', type: 'image' }] },
    )
    const result = await syncPromptMirror()
    expect(result.offline).toContain('人物')
    expect(result.removed).toBe(0) // 旧索引不当删条依据
    expect(fs.existsSync(stale)).toBe(true)
  })

  it('同步：rev 对上 + 池里的条对不上任何云端条 → 收掉（连封面与指针）', async () => {
    const [imagePool] = pools('人物')
    fs.mkdirSync(imagePool, { recursive: true })
    const gone = path.join(imagePool, '云端删掉的条.txt')
    fs.writeFileSync(gone, '这条云端已经删了', 'utf8')
    fs.writeFileSync(coverPath(gone), 'jpg-bytes', 'utf8')
    writeCoverPointer(coverPath(gone), 'gone.mp4', '人物', 'image')
    writeCache(
      { directories: { 人物: { count: 1, rev: 'r1', tags: ['prompts'] } } },
      '人物',
      { rev: 'r1', items: [{ filename: '新条.png', type: 'image', txt_content: '标题：新条\n提示词：全新内容' }] },
    )
    const result = await syncPromptMirror()
    expect(result.removed).toBe(1)
    expect(fs.existsSync(gone)).toBe(false)
    expect(fs.existsSync(coverPath(gone))).toBe(false)
    // 指针跟着封面收：落在封面旁边（<池>/云端删掉的条.cover.json）
    expect(fs.existsSync(path.join(imagePool, '云端删掉的条.cover.json'))).toBe(false)
  })
})