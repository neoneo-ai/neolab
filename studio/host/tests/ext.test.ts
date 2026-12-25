/**
 * 扩展机制判据（掉落式扩展：扫描 / manifest 校验 / apply(api) 挂载 / 转发路由 /
 * 静态兜底记账 / /ext/<id> 伺服 / reload 热换账 / 工具撞名 / effect 收账 / listen 后热新增路由）。
 *
 * 夹具 = tests/fixtures/ext-demo（最小扩展：host 路由 + 工具 + 页描述符 + static 前缀）。
 * 环境口径照 helpers/tmp.ts：NEO_STUDIO_DATA / NEO_STUDIO_INSTALL_DIR 指临时目录，
 * 用例之间 resetPathCache + 还原 env（paths 的解析缓存吃 env）。
 */
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { createStudioHost, type StudioHost } from '../src/app.ts'
import { listAgentTools } from '../src/core/agent/tools.ts'
import * as paths from '../src/core/paths.ts'
import { makeTmpDir, restoreEnv, rmTmp, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

declare global {
  // eslint-disable-next-line no-var
  var __extDemoEffects: string[] | undefined
}

const FIXTURE = path.join(path.dirname(fileURLToPath(import.meta.url)), 'fixtures', 'ext-demo')

let env: EnvSnapshot
let dataDir = ''
let installDir = ''
let host: StudioHost | null = null

function copyDir(src: string, dest: string): void {
  fs.mkdirSync(dest, { recursive: true })
  for (const entry of fs.readdirSync(src, { withFileTypes: true })) {
    const s = path.join(src, entry.name)
    const d = path.join(dest, entry.name)
    if (entry.isDirectory()) copyDir(s, d)
    else fs.copyFileSync(s, d)
  }
}

function writeJson(p: string, payload: unknown): void {
  fs.mkdirSync(path.dirname(p), { recursive: true })
  fs.writeFileSync(p, JSON.stringify(payload, null, 2), 'utf8')
}

const DEFAULT_HOST_SRC = 'export default { apply(api) { api.http.get("/studio/ext-demo/ping", (_q, r) => r.type("application/json").send({ pong: true, v: "v1" })) } }\n'

interface ExtSpec {
  /** manifest 覆盖（id 非法 / api 不匹配等坏形状判据用）。 */
  manifest?: Record<string, unknown>
  /** manifest.host 指到的相对路径（缺件判据指一个不存在的文件）。 */
  hostRel?: string
  /** host 模块源码（null = 不写 host 文件）。 */
  hostSrc?: string | null
  tools?: Array<{ name: string; description?: string; inputSchema?: Record<string, unknown> }> | null
  /** tools 模块源码原样写入（错误归一判据用：run 抛带 code 的错 / 抛裸错）。 */
  toolsRaw?: string | null
  pageModule?: string | null
  staticPrefix?: string | null
}

/** 装一个最小扩展进数据根：manifest + host + tools + page + assets（按需覆盖）。 */
function writeExt(id: string, spec: ExtSpec = {}): string {
  const base = path.join(dataDir, 'plugins', id)
  const hostRel = spec.hostRel ?? 'host/index.js'
  const wantsTools = (spec.tools !== null && spec.tools !== undefined) || (spec.toolsRaw !== null && spec.toolsRaw !== undefined)
  const toolsRel = wantsTools ? 'host/tools.js' : undefined
  const pageModule = spec.pageModule === null ? undefined : (spec.pageModule ?? 'web/page.js')
  const manifest: Record<string, unknown> = {
    id,
    name: `Ext ${id}`,
    version: '0.1.0',
    api: '1',
    host: hostRel,
    ...(toolsRel ? { tools: toolsRel } : {}),
    ...(pageModule ? { page: { module: pageModule, title: `Page ${id}` } } : {}),
    ...(spec.staticPrefix ? { static: [{ prefix: spec.staticPrefix, root: 'assets' }] } : {}),
    ...(spec.manifest ?? {}),
  }
  writeJson(path.join(base, 'manifest.json'), manifest)
  if (spec.hostSrc !== null && hostRel === 'host/index.js') {
    fs.mkdirSync(path.join(base, 'host'), { recursive: true })
    fs.writeFileSync(path.join(base, 'host', 'index.js'), spec.hostSrc ?? DEFAULT_HOST_SRC, 'utf8')
  }
  if (toolsRel && spec.toolsRaw) {
    fs.mkdirSync(path.join(base, 'host'), { recursive: true })
    fs.writeFileSync(path.join(base, 'host', 'tools.js'), spec.toolsRaw, 'utf8')
  } else if (toolsRel && spec.tools) {
    fs.mkdirSync(path.join(base, 'host'), { recursive: true })
    const rows = spec.tools
      .map((tool) => `  { name: ${JSON.stringify(tool.name)}, description: ${JSON.stringify(tool.description ?? '')}, inputSchema: ${JSON.stringify(tool.inputSchema ?? { type: 'object', properties: {} })}, run: async () => ({ ok: true }) },`)
      .join('\n')
    fs.writeFileSync(path.join(base, 'host', 'tools.js'), `export default [\n${rows}\n]\n`, 'utf8')
  }
  if (pageModule) {
    fs.mkdirSync(path.dirname(path.join(base, pageModule)), { recursive: true })
    fs.writeFileSync(path.join(base, pageModule),
      'export default { render(host) { host.textContent = "ok" } }\n', 'utf8')
  }
  if (spec.staticPrefix) {
    fs.mkdirSync(path.join(base, 'assets'), { recursive: true })
    fs.writeFileSync(path.join(base, 'assets', 'hello.txt'), `hello from ${id}\n`, 'utf8')
  }
  return base
}

async function boot(): Promise<StudioHost> {
  process.env.NEO_STUDIO_DATA = dataDir
  process.env.NEO_STUDIO_INSTALL_DIR = installDir
  paths.resetPathCache()
  host = await createStudioHost({})
  // 初始扫描落定（cordis 不 await inject 插件的 async apply）：判据不赌时序。
  await host.studio.ext?.ready
  return host
}

async function reload(body?: Record<string, unknown>): Promise<{ status: number; body: Record<string, unknown> }> {
  const res = await host!.studio.http.app.inject({
    method: 'POST',
    url: '/studio/ext/reload',
    ...(body === undefined ? {} : { payload: JSON.stringify(body), headers: { 'content-type': 'application/json' } }),
  })
  return { status: res.statusCode, body: res.body ? JSON.parse(res.body) as Record<string, unknown> : {} }
}

async function list(): Promise<Record<string, unknown>> {
  const res = await host!.studio.http.app.inject({ method: 'GET', url: '/studio/ext/list' })
  return JSON.parse(res.body) as Record<string, unknown>
}

async function pages(): Promise<Record<string, unknown>> {
  const res = await host!.studio.http.app.inject({ method: 'GET', url: '/studio/ext/pages' })
  return JSON.parse(res.body) as Record<string, unknown>
}

async function get(urlPath: string): Promise<{ status: number; body: string; headers: Record<string, string | string[] | undefined> }> {
  const res = await host!.studio.http.app.inject({ method: 'GET', url: urlPath })
  return { status: res.statusCode, body: res.body, headers: res.headers as Record<string, string | string[] | undefined> }
}

beforeEach(() => {
  env = snapshotEnv()
  dataDir = makeTmpDir('ext-data-')
  installDir = makeTmpDir('ext-install-')
  globalThis.__extDemoEffects = undefined
})

afterEach(async () => {
  if (host) {
    await host.close()
    host = null
  }
  restoreEnv(env)
  paths.resetPathCache()
  rmTmp(dataDir)
  rmTmp(installDir)
})

describe('扩展加载器（转发层模型）', () => {
  it('夹具扩展开机即挂载：路由 / 工具 / 页描述符 / static 前缀全上账', async () => {
    copyDir(FIXTURE, path.join(dataDir, 'plugins', 'ext-demo'))
    await boot()
    const ping = await get('/studio/ext-demo/ping')
    expect(ping.status).toBe(200)
    expect(JSON.parse(ping.body)).toEqual({ pong: true, v: 'v1' })
    const listed = await list()
    const rows = listed.extensions as Array<Record<string, unknown>>
    expect(rows).toHaveLength(1)
    expect(rows[0]).toMatchObject({ id: 'ext-demo', loaded: true, source: 'data', tools: 1, pages: 1, errors: [] })
    expect(rows[0].static).toEqual(['/ext-demo-static'])
    const pagesOut = await pages()
    const descriptors = pagesOut.pages as Array<Record<string, unknown>>
    expect(descriptors).toHaveLength(1)
    expect(descriptors[0].id).toBe('ext-demo')
    expect(String(descriptors[0].module)).toContain('/ext/ext-demo/web/page.js?gen=')
    expect(String((descriptors[0].css as string[])[0])).toContain('/ext/ext-demo/web/page.css?gen=')
    // 画布节点登记描述符：与页同一枚回包的 canvas 字段
    const canvasOut = (pagesOut.canvas ?? []) as Array<Record<string, unknown>>
    expect(canvasOut).toHaveLength(1)
    expect(canvasOut[0].id).toBe('ext-demo')
    expect(String(canvasOut[0].module)).toContain('/ext/ext-demo/canvas/nodes.js?gen=')
    expect(rows[0].canvas).toBe(1)
    // 工具进注册表：listAgentTools = 内置 + 扩展
    expect(listAgentTools().some((tool) => tool.name === 'ext_demo_tool')).toBe(true)
  })

  it('manifest 坏 / id 非法 / api 不匹配 / 入口缺：各记一条账，扩展不挂，宿主照常起', async () => {
    writeExt('bad-id', { manifest: { id: 'Bad Id!' } })
    writeExt('bad-api', { manifest: { api: '2' } })
    writeExt('bad-entry', { hostRel: 'host/missing.js' })
    writeExt('bad-canvas', { manifest: { canvas: { module: 'canvas/missing.js' } } })
    await boot()
    const out = await list()
    const errors = out.errors as Array<Record<string, unknown>>
    expect(errors).toHaveLength(4)
    const messages = errors.map((e) => String(e.error))
    expect(messages.some((m) => m.includes('invalid extension id'))).toBe(true)
    expect(messages.some((m) => m.includes('api version mismatch'))).toBe(true)
    expect(messages.some((m) => m.includes('entry file missing'))).toBe(true)
    expect(out.extensions).toEqual([])
    // 宿主照常起：内置路由面不受影响
    expect((await get('/studio/settings')).status).toBe(200)
  })

  it('两级同 id：数据根先命中者胜，来源目录明账', async () => {
    copyDir(FIXTURE, path.join(dataDir, 'plugins', 'ext-demo'))
    copyDir(FIXTURE, path.join(installDir, 'plugins', 'ext-demo'))
    await boot()
    const out = await list()
    const rows = out.extensions as Array<Record<string, unknown>>
    expect(rows).toHaveLength(1)
    expect(rows[0].source).toBe('data')
    expect(rows[0].dir).toBe(path.join(dataDir, 'plugins', 'ext-demo'))
  })

  it('工具撞名：撞内置 / 撞别扩展的那一条显式拒，其余照挂', async () => {
    writeExt('dup-a', {
      tools: [
        { name: 'studio_info', description: 'collide builtin' },
        { name: 'dup_ok', description: 'fine' },
      ],
    })
    writeExt('dup-b', { tools: [{ name: 'dup_ok', description: 'collide ext-a' }] })
    await boot()
    const out = await list()
    const rows = out.extensions as Array<Record<string, unknown>>
    const a = rows.find((r) => r.id === 'dup-a')
    const b = rows.find((r) => r.id === 'dup-b')
    expect(a?.errors).toContain('tool rejected, name taken: studio_info')
    expect(b?.errors).toContain('tool rejected, name taken: dup_ok')
    expect(a?.tools).toBe(1)
    expect(b?.tools).toBe(0)
    const names = listAgentTools().map((tool) => tool.name)
    expect(names).toContain('dup_ok')
    // 撞内置的那条没进注册表（内置 studio_info 还在，但扩展那份没盖上去）
    expect(names.filter((n) => n === 'studio_info')).toHaveLength(1)
  })

  it('工具错误归一：扩展抛什么都收成 AgentToolError（code 取所抛错的 code 位；裸错落 internal）', async () => {
    writeExt('err-tool', {
      toolsRaw: [
        'export default [',
        '  { name: "err_coded", description: "coded", inputSchema: { type: "object", properties: {} },',
        '    run: async () => { const e = new Error("导演台页没有回话"); e.code = "director_page_timeout"; throw e } },',
        '  { name: "err_bare", description: "bare", inputSchema: { type: "object", properties: {} },',
        '    run: async () => { throw new Error("plain failure") } },',
        ']',
      ].join('\n'),
    })
    await boot()
    const coded = listAgentTools().find((tool) => tool.name === 'err_coded')
    const bare = listAgentTools().find((tool) => tool.name === 'err_bare')
    expect(coded).toBeTruthy()
    expect(bare).toBeTruthy()
    await expect(coded!.run({} as never, {})).rejects.toMatchObject({ name: 'AgentToolError', code: 'director_page_timeout' })
    await expect(bare!.run({} as never, {})).rejects.toMatchObject({ name: 'AgentToolError', code: 'internal' })
  })

  it('static 前缀：撞别的扩展与撞保留前缀都显式拒；伺服越界 / 缺件显式错误', async () => {
    writeExt('pre-a', { staticPrefix: '/dup-prefix' })
    writeExt('pre-b', { staticPrefix: '/dup-prefix' })
    writeExt('pre-reserved', { staticPrefix: '/studio/hijack' })
    await boot()
    const out = await list()
    const rows = out.extensions as Array<Record<string, unknown>>
    expect(rows.find((r) => r.id === 'pre-a')?.static).toEqual(['/dup-prefix'])
    expect(rows.find((r) => r.id === 'pre-b')?.errors).toContain('static entry rejected, prefix taken: /dup-prefix')
    expect(rows.find((r) => r.id === 'pre-reserved')?.errors).toContain('static entry rejected, reserved prefix: /studio/hijack')
    const hit = await get('/dup-prefix/hello.txt')
    expect(hit.status).toBe(200)
    expect(hit.body).toContain('hello from pre-a')
    const escape = await get('/dup-prefix/..%2F..%2Fmanifest.json')
    expect(escape.status).toBe(403)
    const missing = await get('/dup-prefix/nope.txt')
    expect(missing.status).toBe(404)
  })

  it('reload 三态：新增挂载 / 变更换账（旧 handler 不再可达）/ 移除收账（显式 ext_removed）', async () => {
    await boot()
    // 新增
    copyDir(FIXTURE, path.join(dataDir, 'plugins', 'ext-demo'))
    const added = await reload()
    expect(added.body.added).toEqual(['ext-demo'])
    expect((await get('/studio/ext-demo/ping')).status).toBe(200)
    // 变更换账：改版本字面量 → 新 handler 接管，旧的不再可达
    const hostFile = path.join(dataDir, 'plugins', 'ext-demo', 'host', 'index.js')
    fs.writeFileSync(hostFile, fs.readFileSync(hostFile, 'utf8').replace("'v1'", "'v2'"), 'utf8')
    const changed = await reload()
    expect(changed.body.changed).toEqual(['ext-demo'])
    expect(JSON.parse((await get('/studio/ext-demo/ping')).body)).toEqual({ pong: true, v: 'v2' })
    // 移除收账：目录删掉 → reload → 账清空、路由显式 ext_removed、页描述符摘掉
    fs.rmSync(path.join(dataDir, 'plugins', 'ext-demo'), { recursive: true, force: true })
    const removed = await reload()
    expect(removed.body.removed).toEqual(['ext-demo'])
    const gone = await get('/studio/ext-demo/ping')
    expect(gone.status).toBe(410)
    expect(JSON.parse(gone.body).error.code).toBe('ext_removed')
    expect((await list()).extensions).toEqual([])
    expect((await pages()).pages).toEqual([])
    expect(listAgentTools().some((tool) => tool.name === 'ext_demo_tool')).toBe(false)
  })

  it('effect 收账必跑且反序：重载一轮，两枚 effect 按 b、a 收账', async () => {
    copyDir(FIXTURE, path.join(dataDir, 'plugins', 'ext-demo'))
    await boot()
    const hostFile = path.join(dataDir, 'plugins', 'ext-demo', 'host', 'index.js')
    fs.writeFileSync(hostFile, fs.readFileSync(hostFile, 'utf8').replace("'v1'", "'v2'"), 'utf8')
    await reload()
    expect(globalThis.__extDemoEffects).toEqual(['b', 'a'])
    // 收账后新账再挂一轮：旧账的清理没有漏
    fs.writeFileSync(hostFile, fs.readFileSync(hostFile, 'utf8').replace("'v2'", "'v3'"), 'utf8')
    await reload()
    expect(globalThis.__extDemoEffects).toEqual(['b', 'a', 'b', 'a'])
  })

  it('in-flight 请求照旧表跑完：换账发生在请求中间，旧 handler 的载荷照旧回完', async () => {
    const dir = writeExt('slow', {
      hostSrc: 'export default { apply(api) { api.http.get("/studio/ext-demo/slow", async (_q, r) => { await new Promise((res) => setTimeout(res, 120)); r.type("application/json").send({ v: "old" }) }) } }\n',
    })
    await boot()
    expect((await get('/studio/ext-demo/slow')).status).toBe(200)
    // 请求在飞时换账：120ms 的 handler 跑的是旧表那份
    const hostFile = path.join(dir, 'host', 'index.js')
    const flight = get('/studio/ext-demo/slow')
    await new Promise((res) => setTimeout(res, 20))
    fs.writeFileSync(hostFile, fs.readFileSync(hostFile, 'utf8').replace('"old"', '"new"'), 'utf8')
    const report = await reload()
    expect(report.body.changed).toEqual(['slow'])
    const done = await flight
    expect(JSON.parse(done.body)).toEqual({ v: 'old' })
    // 换账之后新请求走新表
    expect(JSON.parse((await get('/studio/ext-demo/slow')).body)).toEqual({ v: 'new' })
  })

  it('listen 之后热新增带新路由的扩展：reload 即生效（find-my-way 树 listen 后可变）', async () => {
    await boot()
    await host!.studio.http.listen('127.0.0.1', 0)
    const address = host!.studio.http.app.server.address()
    const port = typeof address === 'object' && address ? address.port : 0
    expect(port).toBeGreaterThan(0)
    writeExt('hot-new', {
      hostSrc: 'export default { apply(api) { api.http.get("/studio/ext-demo/hot", (_q, r) => r.type("application/json").send({ hot: true })) } }\n',
    })
    const report = await reload()
    expect(report.body.added).toEqual(['hot-new'])
    const res = await fetch(`http://127.0.0.1:${port}/studio/ext-demo/hot`)
    expect(res.status).toBe(200)
    expect(await res.json()).toEqual({ hot: true })
  })

  it('/ext/<id>/web 伺服：no-store、缺件显式错误、扩展收账后 ext_removed', async () => {
    copyDir(FIXTURE, path.join(dataDir, 'plugins', 'ext-demo'))
    await boot()
    const js = await get('/ext/ext-demo/web/page.js')
    expect(js.status).toBe(200)
    expect(js.headers['cache-control']).toBe('no-store')
    const missing = await get('/ext/ext-demo/web/nope.js')
    expect(missing.status).toBe(404)
    expect(JSON.parse(missing.body).error.code).toBe('ext_static_missing')
    const escape = await get('/ext/ext-demo/web/..%2F..%2Fmanifest.json')
    expect(escape.status).toBe(403)
    fs.rmSync(path.join(dataDir, 'plugins', 'ext-demo'), { recursive: true, force: true })
    await reload()
    const gone = await get('/ext/ext-demo/web/page.js')
    expect(gone.status).toBe(410)
    expect(JSON.parse(gone.body).error.code).toBe('ext_removed')
  })

  it('reload 体校验：非对象显式拒；点名 reload 只动那一个 id', async () => {
    copyDir(FIXTURE, path.join(dataDir, 'plugins', 'ext-demo'))
    await boot()
    const bad = await host!.studio.http.app.inject({ method: 'POST', url: '/studio/ext/reload', payload: '[1]', headers: { 'content-type': 'application/json' } })
    expect(bad.statusCode).toBe(400)
    expect(JSON.parse(bad.body).error.code).toBe('ext_reload_body_invalid')
    // 点名 reload 一个不存在的 id：已装的扩展照旧在账
    const one = await reload({ id: 'no-such-ext' })
    expect(one.body.removed).toEqual([])
    expect((await list()).extensions).toHaveLength(1)
    // 点名 reload 已装的 id：换账照跑
    const hostFile = path.join(dataDir, 'plugins', 'ext-demo', 'host', 'index.js')
    fs.writeFileSync(hostFile, fs.readFileSync(hostFile, 'utf8').replace("'v1'", "'v9'"), 'utf8')
    const named = await reload({ id: 'ext-demo' })
    expect(named.body.changed).toEqual(['ext-demo'])
  })

  it('设置键：plugins_dir 绝对路径 + 可写校验、进重启族；ext_watch 只认布尔、热生效', async () => {
    await boot()
    const bad = await host!.studio.http.app.inject({ method: 'POST', url: '/studio/settings', payload: JSON.stringify({ plugins_dir: 'relative/dir' }), headers: { 'content-type': 'application/json' } })
    expect(bad.statusCode).toBe(400)
    expect(JSON.parse(bad.body).error.code).toBe('settings_path_not_absolute')
    const okDir = makeTmpDir('ext-plugins-')
    const ok = await host!.studio.http.app.inject({ method: 'POST', url: '/studio/settings', payload: JSON.stringify({ plugins_dir: okDir }), headers: { 'content-type': 'application/json' } })
    expect(ok.statusCode).toBe(200)
    const settings = JSON.parse(ok.body).settings as Record<string, unknown>
    expect(settings.plugins_dir).toBe(okDir)
    expect(settings.restart_keys).toContain('plugins_dir')
    const watchBad = await host!.studio.http.app.inject({ method: 'POST', url: '/studio/settings', payload: JSON.stringify({ ext_watch: 'true' }), headers: { 'content-type': 'application/json' } })
    expect(watchBad.statusCode).toBe(400)
    expect(JSON.parse(watchBad.body).error.code).toBe('settings_ext_watch_invalid')
    const watch = await host!.studio.http.app.inject({ method: 'POST', url: '/studio/settings', payload: JSON.stringify({ ext_watch: true }), headers: { 'content-type': 'application/json' } })
    expect(watch.statusCode).toBe(200)
    expect((JSON.parse(watch.body).settings as Record<string, unknown>).ext_watch).toBe(true)
    rmTmp(okDir)
  })

  it('ensureDirs 建出 plugins/：空数据根开机不报错', async () => {
    await boot()
    expect(fs.statSync(paths.pluginsDir()).isDirectory()).toBe(true)
    expect(paths.pluginsDirs()[0]).toBe(paths.pluginsDir())
  })
})