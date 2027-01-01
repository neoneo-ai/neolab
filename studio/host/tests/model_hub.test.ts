import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import crypto from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'
import { createServer, type Server } from 'node:http'
import type { AddressInfo } from 'node:net'
import * as hub from '../src/core/model_hub.ts'
import * as modelCatalog from '../src/core/model_catalog.ts'
import * as paths from '../src/core/paths.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

// ---------------- 假云端（HF 端点可经 settings.hf_endpoint 改向本地） ----------------

interface HubServer {
  base: string
  hits: () => number
  ranges: () => string[]
  close: () => Promise<void>
}

interface HubServerOpts {
  content?: Buffer
  chunks?: Array<{ body: Buffer; delayMs?: number }>
  status?: number
  hang?: boolean
}

async function startHubServer(opts: HubServerOpts = {}): Promise<HubServer> {
  const state = { hits: 0, ranges: [] as string[] }
  const content = opts.content ?? Buffer.alloc(0)
  const server: Server = createServer((req, res) => {
    state.hits += 1
    if (opts.hang) return // 挂住不应答：队列测试用（worker 卡在第一条上）
    const rangeHeader = req.headers.range
    if (rangeHeader) state.ranges.push(String(rangeHeader))
    if (opts.status) {
      res.writeHead(opts.status)
      res.end('error')
      return
    }
    if (opts.chunks) {
      res.writeHead(200, { 'content-type': 'application/octet-stream' })
      let i = 0
      const writeNext = (): void => {
        if (i >= opts.chunks!.length) {
          res.end()
          return
        }
        const { body, delayMs } = opts.chunks![i] as { body: Buffer; delayMs?: number }
        i += 1
        if (delayMs) setTimeout(() => { res.write(body); writeNext() }, delayMs)
        else { res.write(body); writeNext() }
      }
      writeNext()
      return
    }
    const range = /^bytes=(\d+)-$/.exec(String(rangeHeader ?? ''))
    if (range) {
      const start = parseInt(range[1] as string, 10)
      if (start >= content.length) {
        res.writeHead(416, { 'content-range': `bytes */${content.length}` })
        res.end()
        return
      }
      res.writeHead(206, {
        'content-type': 'application/octet-stream',
        'content-range': `bytes ${start}-${content.length - 1}/${content.length}`,
        'content-length': content.length - start,
      })
      res.end(content.subarray(start))
      return
    }
    res.writeHead(200, {
      'content-type': 'application/octet-stream',
      'content-length': content.length,
      etag: '"test-etag"',
    })
    res.end(content)
  })
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve))
  const port = (server.address() as AddressInfo).port
  return {
    base: `http://127.0.0.1:${port}`,
    hits: () => state.hits,
    ranges: () => state.ranges,
    close: () => new Promise<void>((resolve) => {
      server.closeAllConnections?.()
      server.close(() => resolve())
    }),
  }
}

async function waitUntil(cond: () => boolean, timeoutMs = 10_000, stepMs = 25): Promise<void> {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline) {
    if (cond()) return
    await new Promise((resolve) => setTimeout(resolve, stepMs))
  }
  throw new Error('waitUntil 超时')
}

// ---------------- 假清单 ----------------

const CONTENT = Buffer.from('weights-bytes-for-hub-download-test'.repeat(8))
const SHA256 = crypto.createHash('sha256').update(CONTENT).digest('hex')

function hubItem(overrides: Record<string, unknown> = {}): modelCatalog.CatalogItem {
  return {
    id: 'hub-1',
    family: 'qwen21',
    role: 'dit',
    kind: 'main',
    group: 'core',
    required: true,
    recommended: false,
    category: 'diffusion_models/Hub',
    files: ['main.safetensors'],
    alt_files: [],
    size_gb: 1,
    vram_gb: 0,
    note: '',
    sources: [{
      source: 'huggingface', repo: 'org/HubRepo', path: 'main.safetensors',
      sha256: '', size_bytes: 0, dest_name: '',
    }],
    ...overrides,
  } as modelCatalog.CatalogItem
}

function hubCatalog(items: modelCatalog.CatalogItem[] = [hubItem()]): modelCatalog.CatalogPayload {
  return {
    success: true, code: '', path: '', version: 1,
    items,
    families: [...new Set(items.map((i) => i.family))],
    warnings: [],
  }
}

function hfSettings(base: string): hub.HubSettings {
  return hub.coerceSettings({ source: 'huggingface', hf_endpoint: base })
}

describe('model_hub（参照实现 model_hub.py 的判据镜像）', () => {
  let env: EnvSnapshot
  let tmp: string
  let servers: HubServer[]

  beforeEach(() => {
    env = snapshotEnv()
    tmp = makeTmpDir('hub-')
    process.env.NEO_STUDIO_DATA = tmp
    process.env.NEO_MODEL_ROOT = path.join(tmp, 'models')
    // 假服务器都在回环：别让环境代理把测试流量牵走（EnvHttpProxyAgent 认 NO_PROXY）
    process.env.NO_PROXY = '127.0.0.1,localhost'
    paths.resetPathCache()
    paths.ensureDirs()
    hub.resetHubState()
    servers = []
  })

  afterEach(async () => {
    hub.resetHubState()
    for (const server of servers) await server.close()
    restoreEnv(env)
    paths.resetPathCache()
    rmTmp(tmp)
  })

  async function trackServer(promise: Promise<HubServer>): Promise<HubServer> {
    const server = await promise
    servers.push(server)
    return server
  }

  // ---------------- 设置 ----------------

  it('cleanEndpoint：非法值回落官方端点', () => {
    expect(hub.cleanEndpoint(' https://hf-mirror.com/ ')).toBe('https://hf-mirror.com')
    expect(hub.cleanEndpoint('ftp://x')).toBe(hub.HF_DEFAULT_ENDPOINT)
    expect(hub.cleanEndpoint(null)).toBe(hub.HF_DEFAULT_ENDPOINT)
  })

  it('coerceSettings：源白名单、超时钳到 ≥10、token 去空白', () => {
    const settings = hub.coerceSettings({
      source: 'bogus', hf_endpoint: 'ftp://x', hf_token: '  t  ', timeout_total: 3, sock_read: 'abc',
    })
    expect(settings.source).toBe('modelscope')
    expect(settings.hf_endpoint).toBe(hub.HF_DEFAULT_ENDPOINT)
    expect(settings.hf_token).toBe('t')
    expect(settings.timeout_total).toBe(10)
    expect(settings.sock_read).toBe(hub.DEFAULT_SETTINGS.sock_read)
  })

  it('saveSettings / loadSettings / publicSettings：token 只进不出；不给键=不改、空串=显式清除', () => {
    hub.saveSettings({ hf_token: 'hf-secret-token' })
    expect(hub.loadSettings().hf_token).toBe('hf-secret-token')
    const publicRow = hub.publicSettings(hub.loadSettings())
    expect(publicRow.hf_token).toBe('')
    expect(publicRow.hf_token_set).toBe(true)
    expect(publicRow.ms_token_set).toBe(false)
    // merged 语义：patch 里不给这个键 = 不改
    hub.saveSettings({ timeout_total: 100 })
    expect(hub.loadSettings().hf_token).toBe('hf-secret-token')
    // 清除要显式发空串（文档化语义：留空保存 = 不改，指的是「不给键」）
    hub.saveSettings({ hf_token: '' })
    expect(hub.loadSettings().hf_token).toBe('')
    // 非字符串值一律 strip 成串：null / 空白都落空串（= 清除）
    hub.saveSettings({ hf_token: 'x' })
    hub.saveSettings({ hf_token: null })
    expect(hub.loadSettings().hf_token).toBe('')
    hub.saveSettings({ hf_token: '  ' })
    expect(hub.loadSettings().hf_token).toBe('')
  })

  // ---------------- 名称与落点 ----------------

  it('sanitizeFilename：非法字符换下划线、保留名拒、点文件剥前导点、截 180', () => {
    expect(hub.sanitizeFilename('a<b>c:d.safetensors')).toBe('a_b_c_d.safetensors')
    expect(hub.sanitizeFilename('..\\..\\x.safetensors')).toBe('x.safetensors')
    expect(hub.sanitizeFilename('con.safetensors')).toBe('')
    expect(hub.sanitizeFilename('.hidden.safetensors')).toBe('hidden.safetensors')
    expect(hub.sanitizeFilename('..')).toBe('')
    expect(hub.sanitizeFilename('x'.repeat(200) + '.safetensors')).toHaveLength(180)
  })

  it('sanitizeRelDir / validateRepo / validateRepoPath', () => {
    expect(hub.sanitizeRelDir('./a/../b//c')).toBe('a/b/c')
    expect(hub.sanitizeRelDir('../../etc')).toBe('etc')
    expect(hub.validateRepo('org/Repo')).toBe('org/Repo')
    expect(() => hub.validateRepo('org')).toThrow(/非法仓库名/)
    expect(() => hub.validateRepo('org/../x')).toThrow(/非法仓库名/)
    expect(hub.validateRepoPath('a/b.bin')).toBe('a/b.bin')
    expect(() => hub.validateRepoPath('')).toThrow(/非法仓库内路径/)
    expect(() => hub.validateRepoPath('a/../b')).toThrow(/非法仓库内路径/)
  })

  it('inferCategory：split_files 约定优先、.gguf 归扩散、关键词兜底', () => {
    expect(hub.inferCategory('split_files/vae/foo.vae')).toBe('vae')
    expect(hub.inferCategory('split_files/unknown/x.bin')).toBe('diffusion_models')
    expect(hub.inferCategory('models/foo.gguf')).toBe('diffusion_models')
    expect(hub.inferCategory('x/clip_vision_v.safetensors')).toBe('clip_vision')
    expect(hub.inferCategory('x/text_encoder_t5.bin')).toBe('text_encoders')
    expect(hub.inferCategory('x/lora_1.safetensors')).toBe('loras')
    expect(hub.inferCategory('x/random.bin')).toBe('diffusion_models')
    expect(hub.isModelFile('a.safetensors')).toBe(true)
    expect(hub.isModelFile('a.GGUF')).toBe(true)
    expect(hub.isModelFile('a.json')).toBe(false)
  })

  it('targetFor：落模型根内；扩展名白名单外显式拒；目录穿越段被洗掉', () => {
    const dest = hub.targetFor('diffusion_models/Hub', 'main.safetensors')
    expect(dest.startsWith(path.resolve(paths.modelRoot()))).toBe(true)
    expect(dest).toContain('main.safetensors')
    expect(() => hub.targetFor('vae', 'x.exe')).toThrow(/不是模型文件/)
    expect(() => hub.targetFor('vae', 'con.safetensors')).toThrow(/非法落盘文件名/)
    // '../../evil' 被 sanitizeRelDir 洗成 'evil'：落点仍在模型根内
    const washed = hub.targetFor('../../evil', 'x.safetensors')
    expect(washed.startsWith(path.resolve(paths.modelRoot()))).toBe(true)
    expect(washed).not.toContain('..')
  })

  // ---------------- 清单放行与解析 ----------------

  it('catalogIndex / resolveRequest：源选择、声明路径、落名白名单、校验位透传', () => {
    const catalog = hubCatalog([hubItem({
      sources: [
        { source: 'huggingface', repo: 'org/HubRepo', path: 'main.safetensors', sha256: SHA256, size_bytes: CONTENT.length, dest_name: '' },
        { source: 'modelscope', repo: 'Org/HubRepo', path: 'main.safetensors', sha256: '', size_bytes: 0, dest_name: '' },
      ],
    })])
    const index = hub.catalogIndex(catalog)
    expect(index.items.has('hub-1')).toBe(true)
    expect(index.repos.get('huggingface')?.has('org/hubrepo')).toBe(true)
    expect(index.declared.has('org/hubrepo\u0000main.safetensors')).toBe(true)

    const settings = hub.coerceSettings({ source: 'modelscope' })
    // 用户点名优先
    expect(hub.resolveRequest({ item_id: 'hub-1', source: 'huggingface' }, settings, catalog).source).toBe('huggingface')
    // 没点名落设置默认源
    expect(hub.resolveRequest({ item_id: 'hub-1' }, settings, catalog).source).toBe('modelscope')
    // 点了一枚没有的源：显式拒（静默换源是「按了 A 却在拉 B」）
    expect(() => hub.resolveRequest({ item_id: 'hub-1', source: 'bogus' }, settings, catalog))
      .toThrow(/这一条没有源 bogus/)
    // 声明路径之外的挑中：显式拒
    expect(() => hub.resolveRequest({ item_id: 'hub-1', path: 'other.bin' }, settings, catalog))
      .toThrow(/清单认的是 main\.safetensors/)
    // 落名不在期望文件里：显式拒
    expect(() => hub.resolveRequest({ item_id: 'hub-1', filename: 'evil.exe' }, settings, catalog))
      .toThrow(/不在这一条的期望文件里/)
    // 校验位：声明路径吻合才带 sha256/size_bytes
    const plan = hub.resolveRequest({ item_id: 'hub-1', source: 'huggingface' }, settings, catalog)
    expect(plan.sha256).toBe(SHA256)
    expect(plan.size_bytes).toBe(CONTENT.length)
    expect(plan.browse_only).toBe(false)
    // 清单外条目
    expect(() => hub.resolveRequest({ item_id: 'nope' }, settings, catalog))
      .toThrow(/缺口清单里没有这一条/)
  })

  it('resolveRequest：保留 url_path 的原始大小写', () => {
    const catalog = hubCatalog([hubItem({
      files: ['Mixed.safetensors'],
      sources: [{ source: 'huggingface', repo: 'org/HubRepo', path: 'dir/mixed.safetensors',
        url_path: 'Dir/Mixed.safetensors', sha256: '', size_bytes: 0, dest_name: 'Mixed.safetensors' }],
    })])
    const plan = hub.resolveRequest({ item_id: 'hub-1' },
      hub.coerceSettings({ source: 'huggingface' }), catalog)
    expect(plan.path).toBe('Dir/Mixed.safetensors')
    expect(plan.filename).toBe('Mixed.safetensors')
  })

  it('resolveRequest：整仓浏览条目 —— 没给 path 显式拒，给了走文件树关', async () => {
    const browse = hubCatalog([hubItem({
      files: ['weights.bin'],
      sources: [{ source: 'huggingface', repo: 'org/HubRepo', path: '', sha256: '', size_bytes: 0, dest_name: '' }],
    })])
    const settings = hub.coerceSettings({ source: 'huggingface' })
    expect(() => hub.resolveRequest({ item_id: 'hub-1' }, settings, browse))
      .toThrow(/清单只认到仓库/)
    const plan = hub.resolveRequest({ item_id: 'hub-1', path: 'weights.bin' }, settings, browse)
    expect(plan.browse_only).toBe(true)
    expect(plan.sha256).toBe('') // 浏览挑的别的文件：清单摘要安不到它头上
    expect(plan.size_bytes).toBe(0)
    // 落名白名单照旧生效：浏览条目也只认清单里声明过的文件名
    expect(() => hub.resolveRequest({ item_id: 'hub-1', path: 'other.bin' }, settings, browse))
      .toThrow(/不在这一条的期望文件里/)
  })

  it('ensurePathAllowed：仓库不在受检清单 403；声明路径不打网络；浏览路径要对得上文件树', async () => {
    const treeServer = await trackServer(startTreeServer([
      { rfilename: 'weights.bin', size: 3 },
      { rfilename: 'README.md' },
    ]))
    const settings = hfSettings(treeServer.base)

    // 防御闸：解析与放行之间清单换了（仓库不在受检清单里）→ 403
    const other = hubCatalog([hubItem({
      sources: [{ source: 'huggingface', repo: 'zzz/Zzz', path: '', sha256: '', size_bytes: 0, dest_name: '' }],
    })])
    const strayPlan = hub.resolveRequest({ item_id: 'hub-1' }, settings, hubCatalog([hubItem()]))
    await expect(hub.ensurePathAllowed(strayPlan, settings, other))
      .rejects.toMatchObject({ code: 'repo_not_allowed', status: 403 })

    // 浏览条目：文件名过落名白名单，树路径对得上 → 放行（打了网络）
    const browseCatalog = hubCatalog([hubItem({
      files: ['weights.bin'],
      sources: [{ source: 'huggingface', repo: 'org/HubRepo', path: '', sha256: '', size_bytes: 0, dest_name: '' }],
    })])
    const plan = hub.resolveRequest({ item_id: 'hub-1', path: 'weights.bin' }, settings, browseCatalog)
    await hub.ensurePathAllowed(plan, settings, browseCatalog)

    // 树里没有的：文件名过白名单但树路径对不上 → 404
    const missing = hub.resolveRequest({ item_id: 'hub-1', path: 'sub/weights.bin' }, settings, browseCatalog)
    await expect(hub.ensurePathAllowed(missing, settings, browseCatalog))
      .rejects.toMatchObject({ code: 'path_not_in_repo', status: 404 })

    // 声明路径：不打网络（文件树服务器零命中）
    const declared = hubCatalog([hubItem()])
    const declaredPlan = hub.resolveRequest({ item_id: 'hub-1' }, settings, declared)
    const before = treeServer.hits()
    await hub.ensurePathAllowed(declaredPlan, settings, declared)
    expect(treeServer.hits()).toBe(before)
  })

  // ---------------- 快照口径 ----------------

  it('pctOf / etaOf / resumeReason / publicState：面板数字与断点判定', () => {
    expect(hub.pctOf(50, 100)).toBe(50)
    expect(hub.pctOf(0, 0)).toBe(0)
    expect(hub.pctOf(120, 100)).toBe(100)
    expect(hub.etaOf(500, 1000, 10)).toBe(50)
    expect(hub.etaOf(500, 1000, 0)).toBeNull()
    const st = { source: 'modelscope', repo: 'a/b', path: 'x' } as hub.DownloadState
    expect(hub.resumeReason({}, st, 10)).toBe('stale_part')
    expect(hub.resumeReason({}, st, 0)).toBe('fresh')
    expect(hub.resumeReason({ source: 'huggingface', repo: 'a/b', path: 'x' }, st, 10)).toBe('mismatch')
    expect(hub.resumeReason({ source: 'modelscope', repo: 'a/b', path: 'x', total: 10 }, st, 10)).toBe('complete')
    expect(hub.resumeReason({ source: 'modelscope', repo: 'a/b', path: 'x', total: 100 }, st, 10)).toBe('resume')
    const pub = hub.publicState({
      item_id: 'i', source: 's', repo: 'r', path: 'p', filename: 'f', category: 'c',
      dest: 'SECRET-ABS-PATH', dest_rel: 'rel', total: 100, done: 50, speed: 10,
      etag: '', sha256: 'SECRET', size_bytes: 100, state: 'running', error: '', code: '',
      note: '', started: 0, updated: 0, pause: false, cancel: false,
    } as hub.DownloadState)
    expect(pub!.pct).toBe(50)
    expect(pub!.eta_s).toBe(5)
    expect('dest' in pub!).toBe(false) // 绝对路径不出网关
    expect('sha256' in pub!).toBe(false)
    expect('pause' in pub!).toBe(false)
  })

  it('checkDisk：缺口超过剩余 + 余量 → disk_full 409；needed 0 不拦', () => {
    expect(() => hub.checkDisk(paths.modelRoot(), 0)).not.toThrow()
    expect(() => hub.checkDisk(paths.modelRoot(), 2 ** 60))
      .toThrow(/磁盘剩余空间不足/)
    try {
      hub.checkDisk(paths.modelRoot(), 2 ** 60)
    } catch (exc) {
      expect((exc as hub.HubError).code).toBe('disk_full')
      expect((exc as hub.HubError).status).toBe(409)
    }
  })

  it('repoFiles（HF 形态）：siblings 归一、非模型文件剔除、600s 缓存', async () => {
    const tree = await trackServer(startTreeServer([
      { rfilename: 'model.safetensors', size: 5, lfs: { size: 5 } },
      { rfilename: 'dir/x.bin', size: 2 },
      { rfilename: 'README.md' },
      { rfilename: 'config.json' },
    ]))
    const settings = hfSettings(tree.base)
    const files = await hub.repoFiles('huggingface', 'org/HubRepo', settings)
    expect(files).toEqual([
      { path: 'model.safetensors', size: 5 },
      { path: 'dir/x.bin', size: 2 },
    ])
    const hitsBefore = tree.hits()
    await hub.repoFiles('huggingface', 'org/HubRepo', settings) // 缓存命中
    expect(tree.hits()).toBe(hitsBefore)
    await hub.repoFiles('huggingface', 'org/HubRepo', settings, true) // refresh 强制重打
    expect(tree.hits()).toBeGreaterThan(hitsBefore)

    const enriched = hub.enrichRepoFiles(
      files.map((f) => ({ ...f, repo: 'org/HubRepo' })),
      hubCatalog([hubItem({
        sources: [{ source: 'huggingface', repo: 'org/HubRepo', path: 'dir/x.bin', sha256: '', size_bytes: 0, dest_name: '' }],
      })]),
    )
    expect(enriched.map((e) => e.path)).toEqual(['dir/x.bin', 'model.safetensors']) // 按路径排
    expect(enriched[0].item_id).toBe('hub-1') // 清单对上的那一发
    expect(enriched[1].item_id).toBe('')
    expect(enriched[0].category).toBe('diffusion_models')
  })

  it('normalizeMsFiles / msFilesUrl / msResolveUrl：MS 形态纯口径', () => {
    expect(hub.msFilesUrl('org/Repo')).toBe('https://modelscope.cn/api/v1/models/org/Repo/repo/files?Revision=master')
    expect(hub.msFilesUrl('org/Repo', 'sub')).toContain('&Root=sub')
    expect(hub.msResolveUrl('org/Repo', 'a/b.bin')).toBe('https://modelscope.cn/models/org/Repo/resolve/master/a/b.bin')
    expect(hub.hfResolveUrl('https://huggingface.co', 'org/Repo', 'a/b.bin'))
      .toBe('https://huggingface.co/org/Repo/resolve/main/a/b.bin')
    expect(hub.normalizeMsFiles([
      { Name: 'a.safetensors', Type: 'blob', Size: 3 },
      { Name: 'sub', Type: 'tree' },
      { Name: '', Type: 'blob' },
    ], 'root')).toEqual([{ path: 'root/a.safetensors', size: 3 }])
  })

  // ---------------- 下载全流程（假 HF 端点真跑） ----------------

  it('下载一发到落定：文件落位、meta 清掉、历史记一条、sha256 校验过', async () => {
    const server = await trackServer(startHubServer({ content: CONTENT }))
    const settings = hfSettings(server.base)
    const catalog = hubCatalog([hubItem({
      sources: [{ source: 'huggingface', repo: 'org/HubRepo', path: 'main.safetensors', sha256: SHA256, size_bytes: CONTENT.length, dest_name: '' }],
    })])
    const snap = await hub.startDownload({ item_id: 'hub-1' }, settings, catalog)
    expect(snap.active).toMatchObject({ item_id: 'hub-1', state: expect.stringMatching(/queued|running/) })
    await waitUntil(() => hub.snapshot().active?.state === 'done')
    const dest = hub.targetFor('diffusion_models/Hub', 'main.safetensors')
    expect(fs.readFileSync(dest).equals(CONTENT)).toBe(true)
    // 断点与 meta 都收干净
    expect(fs.existsSync(`${dest}.part`)).toBe(false)
    expect(fs.existsSync(`${dest}.part.meta.json`)).toBe(false)
    const final = hub.snapshot()
    expect(final.active).toMatchObject({ state: 'done', code: '', error: '' })
    expect(final.history).toHaveLength(1)
    expect(final.history[0]).toMatchObject({ item_id: 'hub-1', size: CONTENT.length, rel: expect.any(String) })
    expect(final.queue).toEqual([])
  })

  it('本机已有：不发网络、不落断点、直接 done', async () => {
    const server = await trackServer(startHubServer({ content: CONTENT }))
    const settings = hfSettings(server.base)
    const catalog = hubCatalog([hubItem({
      sources: [{ source: 'huggingface', repo: 'org/HubRepo', path: 'main.safetensors', sha256: SHA256, size_bytes: CONTENT.length, dest_name: '' }],
    })])
    const dest = hub.targetFor('diffusion_models/Hub', 'main.safetensors')
    fs.mkdirSync(path.dirname(dest), { recursive: true })
    fs.writeFileSync(dest, 'existing')
    const snap = await hub.startDownload({ item_id: 'hub-1' }, settings, catalog)
    expect(snap.active).toMatchObject({ state: 'done', note: '本机已有这一发，未联网' })
    expect(server.hits()).toBe(0)
    expect(fs.readFileSync(dest, 'utf8')).toBe('existing') // 不覆盖
    expect(hub.snapshot().history).toHaveLength(1)
  })

  it('sha256 不吻合：checksum_mismatch + .bad 隔离 + 显式文案', async () => {
    const server = await trackServer(startHubServer({ content: CONTENT }))
    const settings = hfSettings(server.base)
    const wrongSha = crypto.createHash('sha256').update('other-bytes').digest('hex')
    const catalog = hubCatalog([hubItem({
      sources: [{ source: 'huggingface', repo: 'org/HubRepo', path: 'main.safetensors', sha256: wrongSha, size_bytes: CONTENT.length, dest_name: '' }],
    })])
    await hub.startDownload({ item_id: 'hub-1' }, settings, catalog)
    await waitUntil(() => hub.snapshot().active?.state === 'error')
    const st = hub.snapshot().active!
    expect(st.code).toBe('checksum_mismatch')
    expect(String(st.error)).toContain('sha256 校验失败')
    expect(String(st.error)).toContain('坏文件保留为')
    // 坏件保留现场：.bad 在、.part 不在、meta 清掉、落位没有
    const dest = hub.targetFor('diffusion_models/Hub', 'main.safetensors')
    const bad = `${dest}.bad`
    expect(fs.existsSync(bad)).toBe(true)
    expect(fs.readFileSync(bad).equals(CONTENT)).toBe(true)
    expect(fs.existsSync(`${dest}.part`)).toBe(false)
    expect(fs.existsSync(dest)).toBe(false)
  })

  it('没 hash 对账字节数：size_bytes 不吻合 → size_mismatch + .bad', async () => {
    const server = await trackServer(startHubServer({ content: CONTENT }))
    const settings = hfSettings(server.base)
    const catalog = hubCatalog([hubItem({
      sources: [{ source: 'huggingface', repo: 'org/HubRepo', path: 'main.safetensors', sha256: '', size_bytes: CONTENT.length + 1, dest_name: '' }],
    })])
    await hub.startDownload({ item_id: 'hub-1' }, settings, catalog)
    await waitUntil(() => hub.snapshot().active?.state === 'error')
    expect(hub.snapshot().active!.code).toBe('size_mismatch')
    const dest = hub.targetFor('diffusion_models/Hub', 'main.safetensors')
    expect(fs.existsSync(`${dest}.bad`)).toBe(true)
    expect(fs.existsSync(dest)).toBe(false)
  })

  it('源 404：not_found 进错误态，不落断点', async () => {
    const server = await trackServer(startHubServer({ status: 404 }))
    const settings = hfSettings(server.base)
    const catalog = hubCatalog()
    await hub.startDownload({ item_id: 'hub-1' }, settings, catalog)
    await waitUntil(() => hub.snapshot().active?.state === 'error')
    expect(hub.snapshot().active!.code).toBe('not_found')
    const dest = hub.targetFor('diffusion_models/Hub', 'main.safetensors')
    expect(fs.existsSync(`${dest}.part`)).toBe(false)
    expect(hub.snapshot().history).toEqual([]) // 没落定不进历史
  })

  it('断点续传：Range 206 追加落位，请求头带上断点位置', async () => {
    const server = await trackServer(startHubServer({ content: CONTENT }))
    const settings = hfSettings(server.base)
    const catalog = hubCatalog()
    const dest = hub.targetFor('diffusion_models/Hub', 'main.safetensors')
    const part = `${dest}.part`
    const meta = `${dest}.part.meta.json`
    fs.mkdirSync(path.dirname(dest), { recursive: true })
    const head = CONTENT.subarray(0, 100)
    fs.writeFileSync(part, head)
    fs.writeFileSync(meta, JSON.stringify({
      source: 'huggingface', repo: 'org/HubRepo', path: 'main.safetensors',
      total: CONTENT.length, etag: '', done: head.length,
    }), 'utf8')
    await hub.startDownload({ item_id: 'hub-1' }, settings, catalog)
    await waitUntil(() => hub.snapshot().active?.state === 'done')
    expect(server.ranges()).toContain(`bytes=${head.length}-`)
    expect(fs.readFileSync(dest).equals(CONTENT)).toBe(true)
    expect(hub.snapshot().active!.note).toBe('')
  })

  it('别人的断点（换源/换文件）：清掉重下并在快照里说清', async () => {
    const server = await trackServer(startHubServer({ content: CONTENT }))
    const settings = hfSettings(server.base)
    const catalog = hubCatalog()
    const dest = hub.targetFor('diffusion_models/Hub', 'main.safetensors')
    fs.mkdirSync(path.dirname(dest), { recursive: true })
    fs.writeFileSync(`${dest}.part`, 'stale-bytes')
    fs.writeFileSync(`${dest}.part.meta.json`, JSON.stringify({
      source: 'modelscope', repo: 'other/Repo', path: 'x.bin', total: 999, etag: '', done: 12,
    }), 'utf8')
    await hub.startDownload({ item_id: 'hub-1' }, settings, catalog)
    await waitUntil(() => hub.snapshot().active?.state === 'done')
    // 重下不带 Range（断点清掉了）
    expect(server.ranges()).toEqual([])
    expect(fs.readFileSync(dest).equals(CONTENT)).toBe(true)
    // note 在落定后被清（done 态不带旧断点注记）—— 但重下这一发确实发生过：hits ≥ 1
    expect(server.hits()).toBeGreaterThanOrEqual(1)
  })

  it('断点已完整：校验过直接落位，不再打网络', async () => {
    const server = await trackServer(startHubServer({ content: CONTENT }))
    const settings = hfSettings(server.base)
    const catalog = hubCatalog([hubItem({
      sources: [{ source: 'huggingface', repo: 'org/HubRepo', path: 'main.safetensors', sha256: SHA256, size_bytes: CONTENT.length, dest_name: '' }],
    })])
    const dest = hub.targetFor('diffusion_models/Hub', 'main.safetensors')
    const part = `${dest}.part`
    fs.mkdirSync(path.dirname(dest), { recursive: true })
    fs.writeFileSync(part, CONTENT)
    fs.writeFileSync(`${dest}.part.meta.json`, JSON.stringify({
      source: 'huggingface', repo: 'org/HubRepo', path: 'main.safetensors',
      total: CONTENT.length, etag: '', done: CONTENT.length,
    }), 'utf8')
    await hub.startDownload({ item_id: 'hub-1' }, settings, catalog)
    await waitUntil(() => hub.snapshot().active?.state === 'done')
    expect(server.hits()).toBe(0) // 完整断点：零网络
    expect(fs.readFileSync(dest).equals(CONTENT)).toBe(true)
    expect(hub.snapshot().active!.note).toBe('断点已完整，直接落位')
    expect(fs.existsSync(part)).toBe(false)
  })

  it('暂停留断点、续传落定；取消清断点', async () => {
    const chunks = [
      { body: CONTENT.subarray(0, 50), delayMs: 0 },
      { body: CONTENT.subarray(50, 100), delayMs: 120 },
      { body: CONTENT.subarray(100), delayMs: 120 },
    ]
    const server = await trackServer(startHubServer({ chunks }))
    const settings = hfSettings(server.base)
    const catalog = hubCatalog()
    const dest = hub.targetFor('diffusion_models/Hub', 'main.safetensors')
    const part = `${dest}.part`

    // ---- 暂停 ----
    await hub.startDownload({ item_id: 'hub-1' }, settings, catalog)
    await waitUntil(() => Number(hub.snapshot().active?.done ?? 0) > 0)
    expect(hub.pauseActive()).toBe(true)
    await waitUntil(() => hub.snapshot().active?.state === 'paused')
    expect(fs.existsSync(part)).toBe(true) // 断点保留
    const pausedSize = fs.statSync(part).size
    expect(pausedSize).toBeGreaterThan(0)
    expect(hub.snapshot().active!.note).toBe('已暂停（断点保留，可续传）')
    // 暂停时没有进行中任务：再按一次不给
    expect(hub.pauseActive()).toBe(false)

    // ---- 续传落定 ----
    await hub.startDownload({ item_id: 'hub-1' }, settings, catalog)
    await waitUntil(() => hub.snapshot().active?.state === 'done')
    expect(fs.readFileSync(dest).equals(CONTENT)).toBe(true)

    // ---- 取消：断点清掉 ----
    // 先把上一阶段落位的文件撤掉（否则走「本机已有」分支，取消流根本不会跑）
    fs.unlinkSync(dest)
    const server2 = await trackServer(startHubServer({ chunks: [
      { body: CONTENT.subarray(0, 30), delayMs: 0 },
      { body: CONTENT.subarray(30), delayMs: 400 },
    ] }))
    hub.resetHubState()
    const settings2 = hfSettings(server2.base)
    await hub.startDownload({ item_id: 'hub-1' }, settings2, catalog)
    await waitUntil(() => Number(hub.snapshot().active?.done ?? 0) > 0)
    expect(hub.cancelActive()).toBe(true)
    await waitUntil(() => hub.snapshot().active?.state === 'cancelled')
    expect(hub.snapshot().active!.note).toBe('已取消（断点已清）')
    expect(fs.existsSync(part)).toBe(false)
    expect(fs.existsSync(dest)).toBe(false)
  })

  it('队列：单任务串行，挂 1 条 + 队满 12 条后第 14 发显式 queue_full', async () => {
    // 挂住的服务器：worker 卡在第一条上，队列只进不出 —— 排队口径才是确定性的
    const hang = await trackServer(startHubServer({ hang: true }))
    const settings = hfSettings(hang.base)
    const items = Array.from({ length: 14 }, (_, i) => hubItem({
      id: `hub-${i}`,
      files: [`f${i}.safetensors`],
      sources: [{ source: 'huggingface', repo: 'org/HubRepo', path: `f${i}.safetensors`, sha256: '', size_bytes: 0, dest_name: '' }],
    }))
    const catalog = hubCatalog(items)
    for (let i = 0; i < 13; i += 1) {
      await hub.startDownload({ item_id: `hub-${i}` }, settings, catalog)
    }
    // 第一条被 worker 认领挂住，队列里 12 条 —— 排队口径的确定判据
    await waitUntil(() => hub.snapshot().queue.length === 12 && hub.snapshot().active?.item_id === 'hub-0')
    expect(hub.MAX_QUEUE).toBe(12)
    await expect(hub.startDownload({ item_id: 'hub-13' }, settings, catalog))
      .rejects.toMatchObject({ code: 'queue_full', status: 409 })
    // 取消连队列一起清
    expect(hub.cancelActive(true)).toBe(true)
    expect(hub.snapshot().queue).toEqual([])
  })

  it('批量取件：整批解析 + 放行，任一条被拒整批不动', async () => {
    const server = await trackServer(startHubServer({ content: CONTENT }))
    const settings = hfSettings(server.base)
    const catalog = hubCatalog([hubItem()])
    // 空 item_ids 显式拒
    await expect(hub.startBatch({ item_ids: [] }, settings, catalog))
      .rejects.toMatchObject({ code: 'batch_empty' })
    // 清单外的条目：整批不动
    await expect(hub.startBatch({ item_ids: ['hub-1', 'nope'] }, settings, catalog))
      .rejects.toMatchObject({ code: 'item_not_found', status: 404 })
    expect(hub.snapshot().queue).toEqual([])
    expect(hub.snapshot().active).toBeNull()
    // 合法一批：入队 → 落定
    const snap = await hub.startBatch({ item_ids: ['hub-1'] }, settings, catalog)
    expect(snap.queue.length + (snap.active ? 1 : 0)).toBe(1)
    await waitUntil(() => hub.snapshot().active?.state === 'done')
    expect(fs.existsSync(hub.targetFor('diffusion_models/Hub', 'main.safetensors'))).toBe(true)
  })
})

// ---------------- 假 HF API（siblings 文件树形态） ----------------

async function startTreeServer(siblings: Array<Record<string, unknown>>): Promise<HubServer> {
  const state = { hits: 0 }
  const server = createServer((_req, res) => {
    state.hits += 1
    res.writeHead(200, { 'content-type': 'application/json' })
    res.end(JSON.stringify({ siblings }))
  })
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve))
  const port = (server.address() as AddressInfo).port
  return {
    base: `http://127.0.0.1:${port}`,
    hits: () => state.hits,
    ranges: () => [],
    close: () => new Promise<void>((resolve) => {
      server.closeAllConnections?.()
      server.close(() => resolve())
    }),
  }
}

// ---------------- 家族 → 缺件 id 解析（单份共用：studio_model_fetch / hub 路由 / 能力面） ----------------

describe('model_hub：resolveFamilyGapIds 单份解析（契约对照）', () => {
  let env: EnvSnapshot
  let tmp: string
  let lab: string

  beforeEach(() => {
    env = snapshotEnv()
    tmp = makeTmpDir('hub-family-')
    process.env.NEO_STUDIO_DATA = tmp
    process.env.NEO_MODEL_ROOT = path.join(tmp, 'models')
    // 假引擎仓库：catalog 真源吃 engineSrcRoot 解析链（同 model_catalog.test 口径）。
    lab = path.join(tmp, 'lab')
    fs.mkdirSync(path.join(lab, 'src', 'neolab', 'core', 'catalog'), { recursive: true })
    process.env.NEO_ENGINE_LAB = lab
    paths.resetPathCache()
    paths.ensureDirs()
    hub.resetHubState()
  })

  afterEach(() => {
    hub.resetHubState()
    restoreEnv(env)
    paths.resetPathCache()
    rmTmp(tmp)
  })

  function writeCatalog(items: Array<Record<string, unknown>>): void {
    fs.writeFileSync(
      path.join(lab, 'src', 'neolab', 'core', 'catalog', 'models.json'),
      JSON.stringify({ version: 1, items, warnings: [] }),
      'utf8',
    )
  }

  function gapItem(id: string, family: string, pathValue: string): Record<string, unknown> {
    return {
      id, family, role: 'dit', kind: 'main', group: 'core', required: true,
      category: 'diffusion_models', files: [`${id}.safetensors`], alt_files: [],
      size_gb: 1, vram_gb: 0, note: '',
      sources: [{ source: 'modelscope', repo: 'org/Repo', path: pathValue, size_bytes: 10 }],
    }
  }

  it('resolveFamilyGapIds：该家族缺的且有精确源的条目入队；整仓浏览条目与他家不进', async () => {
    writeCatalog([
      gapItem('qwen-dit', 'qwen21', 'x/dit.safetensors'),
      gapItem('qwen-browse', 'qwen21', ''),
      gapItem('other-dit', 'other', 'y/dit.safetensors'),
    ])
    expect(await hub.resolveFamilyGapIds(null, 'qwen21')).toEqual(['qwen-dit'])
    expect(await hub.resolveFamilyGapIds(null, 'other')).toEqual(['other-dit'])
    // 空家族 id / 认不出的家族 = 空表（调用方照旧显式 note，不静默）。
    expect(await hub.resolveFamilyGapIds(null, '')).toEqual([])
    expect(await hub.resolveFamilyGapIds(null, 'nope')).toEqual([])
    // 家族名大小写归一（与缺口扫描同口径）。
    expect(await hub.resolveFamilyGapIds(null, 'Qwen21')).toEqual(['qwen-dit'])
  })

  it('resolveFamilyGapIds 与 studio_model_fetch 同输入同输出（契约对照，不抄第二份）', async () => {
    writeCatalog([
      gapItem('qwen-dit', 'qwen21', 'qwen-dit.safetensors'),
      gapItem('qwen-browse', 'qwen21', ''),
    ])
    // 落点先造好：startBatch 走「本机已有」分支，判据不联网。
    const dest = hub.targetFor('diffusion_models', 'qwen-dit.safetensors')
    fs.mkdirSync(path.dirname(dest), { recursive: true })
    fs.writeFileSync(dest, 'x', 'utf8')
    const { listAgentTools } = await import('../src/core/agent/tools.ts')
    const tool = listAgentTools().find((row) => row.name === 'studio_model_fetch')
    expect(tool).toBeDefined()
    const svc = {
      config: { current: () => ({ agent_writes: true }) },
      engine: null,
    } as unknown as import('../src/kernel/studio.ts').StudioService
    const result = await tool!.run(svc, { family: 'qwen21' }) as Record<string, unknown>
    const expected = await hub.resolveFamilyGapIds(null, 'qwen21')
    expect(expected).toEqual(['qwen-dit'])
    expect(result.success).toBe(true)
    expect(result.fetched).toEqual(expected)
  })

  it('studio_model_fetch：写闸关 = 显式拒（与既往同码）', async () => {
    const { listAgentTools } = await import('../src/core/agent/tools.ts')
    const tool = listAgentTools().find((row) => row.name === 'studio_model_fetch')
    const svc = {
      config: { current: () => ({ agent_writes: false }) },
      engine: null,
    } as unknown as import('../src/kernel/studio.ts').StudioService
    await expect(tool!.run(svc, { item_ids: ['x'] }))
      .rejects.toMatchObject({ code: 'agent_writes_disabled' })
  })
})