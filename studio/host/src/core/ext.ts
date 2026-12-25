/**
 * 扩展加载器（掉落式扩展机制，ComfyUI 同款信任观：进程内执行，装谁的代码谁负责）。
 *
 * 为什么不是 cordis 插件直挂：Fastify 没有路由注销 API（dispose 收不掉共享实例上的
 * `.get`），Node ESM 按 URL 缓存模块（重 import 拿到旧的）。故走**转发层**：
 * 加载器替扩展注册稳定的分发路由，扩展只交 handler 表；重载 = 收旧账、建新账、换表。
 * 表没了显式回 `ext_not_loaded` / `ext_removed`，in-flight 请求照旧表跑完。
 *
 * 每个扩展一本运行时账：`{ record, gen, handlers, fallbacks, tools, disposers, pages, errors }`。
 * `api.effect(fn)` 登记的清理函数在收账时反序跑（顶替 cordis effect）；漏登记的清理
 * 函数随旧模块实例残留（ESM 缓存破不了引用）—— 夹具判据钉着「effect 收账必跑」。
 *
 * 目录两级（与预设技能同一条规则）：`<数据根>/plugins/<id>` 先命中者胜，
 * `<安装目录>/plugins/<id>` 兜底；来源目录进 `/studio/ext/list` 明账。
 *
 * 日志一律英文（仓库口径）；扩展的错误账进 `/studio/ext/list`，不带崩别的扩展与宿主。
 */
import fs from 'node:fs'
import path from 'node:path'
import { pathToFileURL } from 'node:url'
import type { FastifyReply, FastifyRequest } from 'fastify'
import * as paths from './paths.ts'
import { sendErr, type FallbackHandler, type RouteHandler } from '../kernel/http.ts'
import type { StudioService } from '../kernel/studio.ts'
import { AgentToolError, BUILTIN_TOOLS, setExtAgentTools } from './agent/tools.ts'
import type { AgentTool } from './agent/toolkit.ts'

export const EXT_API_VERSION = '1'
/** 扩展 id 形态：小写字母起头，短横 / 数字接续，2..32 字符；与目录名一致。 */
export const EXT_ID_RE = /^[a-z][a-z0-9-]{1,31}$/

/** 分发位归属：`METHOD path` → 扩展 id（同一路径跨扩展撞名显式拒，不静默抢）。 */
type RouteOwners = Map<string, string>

export interface ExtPageDescriptor {
  id: string
  /** 解析后的模块地址：`/ext/<id>/<module>?gen=<加载代>`（no-store 伺服 + 破缓存）。 */
  module: string
  css: string[]
  title: string
  icon: string
  section: string
  deep: string
  gen: number
}

interface ExtManifest {
  id: string
  name: string
  version: string
  api: string
  host?: string
  tools?: string
  page?: { module?: string; title?: string; icon?: string; section?: string; css?: string[]; deep?: string }
  /** 画布节点登记模块（可选）：默认导出节点登记数组；缺件记错误账，不挂。 */
  canvas?: { module?: string }
  static?: Array<{ prefix?: string; root?: string }>
}

interface ExtRecord {
  id: string
  manifest: ExtManifest
  dir: string
  source: 'data' | 'packaged'
  fingerprint: string
}

interface ExtFallback {
  fn: FallbackHandler
  /** manifest `static` 挂的前缀（收账时按前缀摘）；api.fallback 自挂的没有。 */
  prefix?: string
}

interface ExtLedger {
  id: string
  record: ExtRecord
  gen: number
  loaded: boolean
  removed: boolean
  handlers: Map<string, RouteHandler>
  fallbacks: ExtFallback[]
  tools: AgentTool[]
  disposers: Array<() => void>
  pages: ExtPageDescriptor[]
  /** 画布节点登记模块描述符（解析后的地址；web 开机拉它登记覆盖层）。 */
  canvas: Array<{ id: string; module: string; gen: number }>
  errors: string[]
}

export interface ExtListRow {
  id: string
  name: string
  version: string
  source: 'data' | 'packaged'
  dir: string
  gen: number
  loaded: boolean
  tools: number
  pages: number
  canvas: number
  static: string[]
  errors: string[]
}

export interface ExtScanError {
  id: string
  dir: string
  error: string
}

export interface ExtReloadReport {
  success: boolean
  added: string[]
  changed: string[]
  removed: string[]
  skipped: string[]
  errors: string[]
}

/** 扩展编写面：不裸摸 Fastify，一切经这里（加载器拦截登记，重载换表）。 */
export interface ExtApi {
  id: string
  dir: string
  http: {
    get(routePath: string, handler: RouteHandler): void
    post(routePath: string, handler: RouteHandler): void
  }
  fallback(fn: FallbackHandler): void
  paths: {
    dataDir(): string
    galleryDir(): string
    pluginsDir(): string
    extDir(id: string): string
    installRoot(): string
    logsDir(): string
    configsDir(): string
    inputRoot(): string
    outRoot(): string
    cacheDir(): string
  }
  config: Record<string, unknown>
  engine(): StudioService['engine']
  effect(fn: () => void): void
  log: { info(...args: unknown[]): void; warn(...args: unknown[]): void; error(...args: unknown[]): void }
}

/** MIME 并集：static.ts 的表 ∪ 旧姿势包 EXT_TYPES（wasm / glb / gltf / ktx2 那批）。 */
const STATIC_MIME: Record<string, string> = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json',
  '.map': 'application/json',
  '.txt': 'text/plain; charset=utf-8',
  '.md': 'text/markdown; charset=utf-8',
  '.xml': 'application/xml',
  '.csv': 'text/csv',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.gif': 'image/gif',
  '.webp': 'image/webp',
  '.avif': 'image/avif',
  '.ico': 'image/x-icon',
  '.bmp': 'image/bmp',
  '.tif': 'image/tiff',
  '.tiff': 'image/tiff',
  '.woff': 'font/woff',
  '.woff2': 'font/woff2',
  '.ttf': 'font/ttf',
  '.otf': 'font/otf',
  '.eot': 'application/vnd.ms-fontobject',
  '.wasm': 'application/wasm',
  '.mp4': 'video/mp4',
  '.webm': 'video/webm',
  '.mov': 'video/quicktime',
  '.mp3': 'audio/mpeg',
  '.wav': 'audio/wav',
  '.m4a': 'audio/mp4',
  '.pdf': 'application/pdf',
  '.glb': 'model/gltf-binary',
  '.gltf': 'model/gltf+json',
  '.ktx2': 'image/ktx2',
  '.bin': 'application/octet-stream',
}

/** 保留前缀：扩展的 static 前缀撞这些一律显式拒（内置路由面不给扩展碰）。 */
const RESERVED_PREFIXES = ['/studio', '/engine', '/ext', '/mcp']

function isFile(p: string): boolean {
  try {
    return fs.statSync(p).isFile()
  } catch {
    return false
  }
}

function isDir(p: string): boolean {
  try {
    return fs.statSync(p).isDirectory()
  } catch {
    return false
  }
}

/** 越界判定（static.ts 的 `inside` 同口径，Windows 大小写不敏感）。 */
function inside(root: string, target: string): boolean {
  if (target === root) return true
  if (target.startsWith(root + path.sep)) return true
  return process.platform === 'win32'
    && target.toLowerCase().startsWith(root.toLowerCase() + path.sep)
}

function readJsonFile(p: string): Record<string, unknown> | null {
  try {
    const raw = fs.readFileSync(p, 'utf8')
    const data: unknown = JSON.parse(raw.charCodeAt(0) === 0xfeff ? raw.slice(1) : raw)
    return data !== null && typeof data === 'object' && !Array.isArray(data)
      ? (data as Record<string, unknown>)
      : null
  } catch {
    return null
  }
}

/** 内容指纹：manifest 全文 + 入口文件 mtime/size（reload diff 认它，不认目录扫描顺序）。 */
function fingerprint(manifest: Record<string, unknown>, dir: string, entryRel: string[]): string {
  const parts = [JSON.stringify(manifest)]
  for (const rel of entryRel) {
    try {
      const st = fs.statSync(path.join(dir, rel))
      parts.push(`${rel}:${st.mtimeMs}:${st.size}`)
    } catch {
      parts.push(`${rel}:missing`)
    }
  }
  return parts.join('|')
}

export class ExtLoader {
  private readonly svc: StudioService
  private readonly ledgers = new Map<string, ExtLedger>()
  private readonly routeOwners: RouteOwners = new Map()
  private readonly staticPrefixes = new Set<string>()
  private readonly gens = new Map<string, number>()
  private scanErrors: ExtScanError[] = []
  private watchers: fs.FSWatcher[] = []
  private watchTimer: ReturnType<typeof setTimeout> | null = null
  private reloading: Promise<ExtReloadReport> | null = null
  /** 初始扫描的落定 promise：入口 listen 之前 await 它（cordis 不 await inject 插件的
   *  async apply，初始加载的确定性由这一枚显式交出去）。 */
  ready: Promise<ExtReloadReport> = Promise.resolve({ success: true, added: [], changed: [], removed: [], skipped: [], errors: [] })

  constructor(svc: StudioService) {
    this.svc = svc
    // 扩展 web/ 目录的伺服位：一枚通配路由管全部扩展（no-store + 显式错误，不空白页）。
    svc.http.get('/ext/:id/*', (req, reply) => this.serveExtWeb(req, reply))
  }

  /** 初始扫描 + 挂载（插件 apply 里 kick、入口 listen 前 await ready：启动确定性）。 */
  start(): Promise<ExtReloadReport> {
    this.ready = this.reload()
      .then((report) => {
        this.syncWatch()
        return report
      })
      .catch((exc) => {
        // 初始扫描炸了不带崩宿主：记一条账，手动 reload 照旧可用。
        console.error('[ext] initial scan failed:', exc)
        this.scanErrors = [{ id: '(loader)', dir: '', error: `initial scan failed: ${exc instanceof Error ? exc.message : String(exc)}` }]
        return { success: true, added: [], changed: [], removed: [], skipped: [], errors: [String(exc)] }
      })
    return this.ready
  }

  // ---------------- 扫描与校验 ----------------

  /** 两级目录扫描：数据根先命中者胜；manifest 坏 / id 非法 / 入口缺 / api 不匹配各记一条账。 */
  scan(): { records: ExtRecord[]; errors: ExtScanError[] } {
    const records: ExtRecord[] = []
    const errors: ExtScanError[] = []
    const seen = new Set<string>()
    for (const root of paths.pluginsDirs()) {
      if (!isDir(root)) continue
      let names: string[]
      try {
        names = fs.readdirSync(root)
      } catch {
        continue
      }
      const source: 'data' | 'packaged' = root === paths.pluginsDir() ? 'data' : 'packaged'
      for (const name of names.sort()) {
        const dir = path.join(root, name)
        if (!isDir(dir)) continue
        const manifestPath = path.join(dir, 'manifest.json')
        if (!isFile(manifestPath)) {
          errors.push({ id: name, dir, error: 'manifest.json missing' })
          continue
        }
        const raw = readJsonFile(manifestPath)
        if (raw === null) {
          errors.push({ id: name, dir, error: 'manifest.json is not a JSON object' })
          continue
        }
        const id = String(raw.id ?? '')
        if (!EXT_ID_RE.test(id)) {
          errors.push({ id: id || name, dir, error: `invalid extension id: ${id || '(empty)'}` })
          continue
        }
        if (id !== name) {
          errors.push({ id, dir, error: `manifest id "${id}" does not match directory name "${name}"` })
          continue
        }
        if (seen.has(id)) continue // 数据根那份已命中，随包副本让位（明账在 source 字段）
        const api = String(raw.api ?? '')
        if (api !== EXT_API_VERSION) {
          errors.push({ id, dir, error: `api version mismatch: manifest "${api || '(empty)'}" != host "${EXT_API_VERSION}"` })
          continue
        }
        const entryRel: string[] = []
        const missing: string[] = []
        const host = raw.host === undefined ? undefined : String(raw.host)
        const tools = raw.tools === undefined ? undefined : String(raw.tools)
        const page = raw.page !== null && typeof raw.page === 'object' && !Array.isArray(raw.page)
          ? (raw.page as Record<string, unknown>)
          : undefined
        const pageModule = page && page.module !== undefined ? String(page.module) : undefined
        const canvasRaw = raw.canvas !== null && typeof raw.canvas === 'object' && !Array.isArray(raw.canvas)
          ? (raw.canvas as Record<string, unknown>)
          : undefined
        const canvasModule = canvasRaw && canvasRaw.module !== undefined ? String(canvasRaw.module) : undefined
        if (host !== undefined) entryRel.push(host)
        if (tools !== undefined) entryRel.push(tools)
        if (pageModule !== undefined) entryRel.push(pageModule)
        if (canvasModule !== undefined) entryRel.push(canvasModule)
        for (const rel of entryRel) {
          if (!isFile(path.join(dir, rel))) missing.push(rel)
        }
        if (missing.length) {
          errors.push({ id, dir, error: `entry file missing: ${missing.join(', ')}` })
          continue
        }
        seen.add(id)
        const manifest: ExtManifest = {
          id,
          name: String(raw.name ?? id),
          version: String(raw.version ?? '0'),
          api,
          ...(host !== undefined ? { host } : {}),
          ...(tools !== undefined ? { tools } : {}),
          ...(page ? {
            page: {
              ...(pageModule !== undefined ? { module: pageModule } : {}),
              ...(page.title !== undefined ? { title: String(page.title) } : {}),
              ...(page.icon !== undefined ? { icon: String(page.icon) } : {}),
              ...(page.section !== undefined ? { section: String(page.section) } : {}),
          ...(Array.isArray(page.css) ? { css: page.css.map(String) } : {}),
              ...(page.deep !== undefined ? { deep: String(page.deep) } : {}),
            },
          } : {}),
          ...(canvasModule !== undefined ? { canvas: { module: canvasModule } } : {}),
          ...(Array.isArray(raw.static) ? { static: raw.static as ExtManifest['static'] } : {}),
        }
        records.push({ id, manifest, dir, source, fingerprint: fingerprint(raw, dir, entryRel) })
      }
    }
    this.scanErrors = errors
    return { records, errors }
  }

  // ---------------- 热重载（diff → 新增挂载 / 变更换账 / 移除收账） ----------------

  async reload(one?: string): Promise<ExtReloadReport> {
    // 并发闸：watch 抖动与手动 reload 撞车时排队（diff 幂等，排到的那发照跑）。
    while (this.reloading) {
      await this.reloading.catch(() => undefined)
    }
    const run = this.runReload(one)
    this.reloading = run
    try {
      return await run
    } finally {
      this.reloading = null
    }
  }

  private async runReload(one?: string): Promise<ExtReloadReport> {
    const { records } = this.scan()
    const report: ExtReloadReport = { success: true, added: [], changed: [], removed: [], skipped: [], errors: [] }
    const ids = new Set(records.map((r) => r.id))
    // 移除：账上有、扫描里没有（点名 reload 时只认那一个 id）。
    for (const [id, led] of this.ledgers) {
      if (led.removed) continue
      if (one !== undefined && id !== one) continue
      if (!ids.has(id)) {
        this.disposeOne(id)
        report.removed.push(id)
      }
    }
    for (const record of records) {
      if (one !== undefined && record.id !== one) continue
      const led = this.ledgers.get(record.id)
      if (led && !led.removed && led.record.fingerprint === record.fingerprint) {
        report.skipped.push(record.id)
        continue
      }
      if (led) this.disposeOne(record.id)
      const fresh = await this.loadOne(record)
      if (led) report.changed.push(record.id)
      else report.added.push(record.id)
      for (const err of fresh.errors) report.errors.push(`${record.id}: ${err}`)
    }
    this.refreshExtTools()
    return report
  }

  private nextGen(id: string): number {
    const gen = (this.gens.get(id) ?? 0) + 1
    this.gens.set(id, gen)
    return gen
  }

  /** 挂一个扩展：import(host?gen=) → apply(api) → 工具 / 页描述符 / static 兜底逐件登记。 */
  private async loadOne(record: ExtRecord): Promise<ExtLedger> {
    const led: ExtLedger = {
      id: record.id,
      record,
      gen: this.nextGen(record.id),
      loaded: false,
      removed: false,
      handlers: new Map(),
      fallbacks: [],
      tools: [],
      disposers: [],
      pages: [],
      canvas: [],
      errors: [],
    }
    this.ledgers.set(record.id, led)
    try {
      const { manifest } = record
      if (manifest.host) {
        const mod = await this.importModule(path.join(record.dir, manifest.host), led.gen)
        const apply = (mod.default as { apply?: unknown } | undefined)?.apply ?? mod.apply
        if (typeof apply !== 'function') {
          throw new Error(`host module must default-export { apply(api) }: ${manifest.host}`)
        }
        await (apply as (api: ExtApi) => void | Promise<void>)(this.buildApi(led))
      }
      if (manifest.tools) await this.loadTools(led)
      if (manifest.page?.module) {
        const css = (manifest.page.css ?? []).map((rel) => `/ext/${record.id}/${rel}?gen=${led.gen}`)
        led.pages = [{
          id: record.id,
          module: `/ext/${record.id}/${manifest.page.module}?gen=${led.gen}`,
          css,
          title: manifest.page.title ?? manifest.name,
          icon: manifest.page.icon ?? '',
          section: manifest.page.section ?? '',
          deep: manifest.page.deep ?? '',
          gen: led.gen,
        }]
      }
      if (manifest.canvas?.module) {
        led.canvas = [{
          id: record.id,
          module: `/ext/${record.id}/${manifest.canvas.module}?gen=${led.gen}`,
          gen: led.gen,
        }]
      }
      for (const entry of manifest.static ?? []) this.registerStatic(led, entry)
      led.loaded = true
    } catch (exc) {
      const message = exc instanceof Error ? exc.message : String(exc)
      led.errors.push(`load failed: ${message}`)
      console.error(`[ext] load failed for ${record.id}:`, exc)
      // 半本账也收干净：已挂的兜底摘掉，不留半个监听。
      this.detachFallbacks(led)
      led.handlers.clear()
      led.tools = []
    }
    this.refreshExtTools()
    return led
  }

  /** ESM 缓存破不了重名 URL：`?gen=` 查询参数强制重评估（热重载换账的本体）。 */
  private async importModule(file: string, gen: number): Promise<Record<string, unknown>> {
    const url = `${pathToFileURL(file).href}?gen=${gen}`
    return (await import(url)) as Record<string, unknown>
  }

  private buildApi(led: ExtLedger): ExtApi {
    const { svc } = this
    const prefix = `[ext:${led.id}]`
    return {
      id: led.id,
      dir: led.record.dir,
      http: {
        get: (routePath, handler) => this.declareRoute(led, 'GET', routePath, handler),
        post: (routePath, handler) => this.declareRoute(led, 'POST', routePath, handler),
      },
      fallback: (fn) => {
        svc.http.addFallback(fn)
        led.fallbacks.push({ fn })
      },
      paths: {
        dataDir: () => paths.dataDir(),
        galleryDir: () => paths.galleryDir(),
        pluginsDir: () => paths.pluginsDir(),
        extDir: (id) => paths.extDir(id) ?? '',
        installRoot: () => paths.installRoot(),
        logsDir: () => paths.logsDir(),
        configsDir: () => paths.configsDir(),
        inputRoot: () => paths.inputRoot(),
        outRoot: () => paths.outRoot(),
        cacheDir: () => paths.cacheDir(),
      },
      get config() {
        return svc.config.current()
      },
      engine: () => svc.engine,
      effect: (fn) => {
        if (typeof fn === 'function') led.disposers.push(fn)
      },
      log: {
        info: (...args) => console.log(prefix, ...args),
        warn: (...args) => console.warn(prefix, ...args),
        error: (...args) => console.error(prefix, ...args),
      },
    }
  }

  /** 扩展声明一条路由：登记进当前 handler 表 + 保证分发位存在（首次注册，撞名显式拒）。 */
  private declareRoute(led: ExtLedger, method: 'GET' | 'POST', routePath: string, handler: RouteHandler): void {
    if (typeof routePath !== 'string' || !routePath.startsWith('/')) {
      throw new Error(`extension route path must start with "/": ${String(routePath)}`)
    }
    if (typeof handler !== 'function') {
      throw new Error(`extension route handler must be a function: ${method} ${routePath}`)
    }
    const key = `${method} ${routePath}`
    const owner = this.routeOwners.get(key)
    if (owner !== undefined && owner !== led.id) {
      led.errors.push(`route rejected, owned by another extension: ${key} (${owner})`)
      console.error(`[ext] ${led.id}: route ${key} already owned by ${owner}`)
      return
    }
    led.handlers.set(key, handler)
    if (owner !== undefined) return // 分发位已在（同扩展重载换表而已）
    this.routeOwners.set(key, led.id)
    const dispatch = this.makeDispatcher(led.id, key)
    try {
      // listen 之前：真路由（启动期挂载的扩展走这条，与内置路由同等待遇）。
      if (method === 'GET') this.svc.http.get(routePath, dispatch)
      else this.svc.http.post(routePath, dispatch)
      return
    } catch (exc) {
      // listen 之后 Fastify 拒加路由（FST_ERR_INSTANCE_ALREADY_LISTENING）：
      // 改挂兜底分发位 —— notFound 链里按 method + 精确路径匹配，撞内置路由时内置优先。
      // 热新增扩展的热路由走这条；已有扩展换路由只换表，不受此限。
      if ((exc as { code?: unknown }).code !== 'FST_ERR_INSTANCE_ALREADY_LISTENING') {
        led.errors.push(`route registration failed: ${key} — ${exc instanceof Error ? exc.message : String(exc)}`)
        console.error(`[ext] ${led.id}: route registration failed for ${key}:`, exc)
        return
      }
      const fb: FallbackHandler = (req, reply) => {
        if (req.method !== method && !(method === 'GET' && req.method === 'HEAD')) return false
        const urlPath = (req.url || '/').split('?')[0] || '/'
        if (urlPath !== routePath) return false
        const current = this.ledgers.get(led.id)
        const currentHandler = current && !current.removed ? current.handlers.get(key) : undefined
        if (!currentHandler) {
          const removed = current?.removed === true
          sendErr(reply, removed ? 'ext_removed' : 'ext_not_loaded',
            removed ? `extension removed: ${led.id}` : `extension not loaded: ${led.id}`,
            removed ? 410 : 503)
          return true
        }
        try {
          const out = currentHandler(req, reply) as unknown
          if (out && typeof (out as Promise<unknown>).catch === 'function') {
            (out as Promise<unknown>).catch((inner: unknown) => {
              if (!reply.sent) sendErr(reply, 'internal', inner instanceof Error ? inner.message : String(inner), 500)
            })
          }
        } catch (inner) {
          if (!reply.sent) sendErr(reply, 'internal', inner instanceof Error ? inner.message : String(inner), 500)
        }
        return true
      }
      // 分发兜底**不记账不摘**：与真路由同寿（进程级分发位），收账后查表回 ext_removed。
      // manifest static 的兜底才走 led.fallbacks（收账时按前缀摘掉）。
      this.svc.http.addFallback(fb)
    }
  }

  /** 分发位：查当前 handler 表；表没了显式回 ext_not_loaded / ext_removed。 */
  private makeDispatcher(id: string, key: string): RouteHandler {
    return (req, reply) => {
      const led = this.ledgers.get(id)
      const handler = led && !led.removed ? led.handlers.get(key) : undefined
      if (!handler) {
        const removed = led?.removed === true
        sendErr(
          reply,
          removed ? 'ext_removed' : 'ext_not_loaded',
          removed ? `extension removed: ${id}` : `extension not loaded: ${id}`,
          removed ? 410 : 503,
        )
        return
      }
      return handler(req, reply)
    }
  }

  /** manifest `static` 一条：前缀撞内置 / 撞别的扩展显式拒；越界与缺件显式错误不回空白。 */
  private registerStatic(led: ExtLedger, entry: { prefix?: string; root?: string }): void {
    const prefix = String(entry?.prefix ?? '')
    const root = String(entry?.root ?? '')
    if (!/^\/[A-Za-z0-9_\-/]+$/.test(prefix) || prefix === '/') {
      led.errors.push(`static entry rejected, bad prefix: ${prefix || '(empty)'}`)
      return
    }
    if (RESERVED_PREFIXES.some((p) => prefix === p || prefix.startsWith(p + '/'))) {
      led.errors.push(`static entry rejected, reserved prefix: ${prefix}`)
      return
    }
    if (this.staticPrefixes.has(prefix)) {
      led.errors.push(`static entry rejected, prefix taken: ${prefix}`)
      console.error(`[ext] ${led.id}: static prefix ${prefix} already taken`)
      return
    }
    this.staticPrefixes.add(prefix)
    const rootDir = root.startsWith('data:')
      ? path.resolve(paths.dataDir(), root.slice('data:'.length).replace(/^[/\\]+/, ''))
      : path.resolve(led.record.dir, root)
    const fn: FallbackHandler = (req, reply) => this.serveStatic(led, prefix, rootDir, req, reply)
    this.svc.http.addFallback(fn)
    led.fallbacks.push({ fn, prefix })
  }

  private serveStatic(
    led: ExtLedger, prefix: string, rootDir: string, req: FastifyRequest, reply: FastifyReply,
  ): boolean {
    if (led.removed) return false // 收账后这条兜底已摘；走到这里说明账没摘干净，放行给后面的兜底
    if (req.method !== 'GET' && req.method !== 'HEAD') return false
    let urlPath: string
    try {
      urlPath = decodeURIComponent((req.url || '/').split('?')[0] || '/')
    } catch {
      return false
    }
    if (!urlPath.startsWith(prefix + '/') && urlPath !== prefix) return false
    const rel = urlPath.slice(prefix.length).replace(/^\/+/, '')
    const target = path.resolve(rootDir, rel)
    if (!inside(rootDir, target)) {
      sendErr(reply, 'path_forbidden', `static path escapes its root: ${prefix}`, 403)
      return true
    }
    if (!isFile(target)) {
      sendErr(reply, 'ext_static_missing', `static file not found: ${prefix}/${rel}`, 404)
      return true
    }
    const ctype = STATIC_MIME[path.extname(target).toLowerCase()] ?? 'application/octet-stream'
    const stat = fs.statSync(target)
    reply.header('Cache-Control', 'no-store')
      .header('Accept-Ranges', 'bytes')
      .header('Last-Modified', new Date(stat.mtimeMs).toUTCString())
      .type(ctype)
      .send(fs.createReadStream(target))
    return true
  }

  /** 扩展 web/ 目录伺服（页模块与 css）：no-store，缺件显式错误，扩展没了回 ext_removed。 */
  private serveExtWeb(req: FastifyRequest, reply: FastifyReply): void {
    const id = String((req.params as { id?: unknown }).id ?? '')
    const led = this.ledgers.get(id)
    if (!led || led.removed) {
      sendErr(reply, led?.removed ? 'ext_removed' : 'ext_not_found', `extension web files unavailable: ${id}`, led?.removed ? 410 : 404)
      return
    }
    if (req.method !== 'GET' && req.method !== 'HEAD') {
      sendErr(reply, 'ext_static_missing', `method not allowed for extension web files: ${req.method}`, 405)
      return
    }
    let urlPath: string
    try {
      urlPath = decodeURIComponent((req.url || '/').split('?')[0] || '/')
    } catch {
      sendErr(reply, 'ext_static_missing', `bad url for extension web files: ${req.url}`, 400)
      return
    }
    const prefix = `/ext/${id}/`
    if (!urlPath.startsWith(prefix)) {
      sendErr(reply, 'ext_static_missing', `extension web path must start with ${prefix}: ${urlPath}`, 400)
      return
    }
    const rel = urlPath.slice(prefix.length)
    // 伺服根 = 扩展目录本身：页描述符的 module / css 都是扩展相对名（web/page.js 那一形），
    // /ext/<id>/<rel> 原样落进扩展目录里找。越界与缺件显式错误，不回空白。
    const rootDir = path.resolve(led.record.dir)
    const target = path.resolve(rootDir, rel)
    if (!inside(rootDir, target)) {
      sendErr(reply, 'path_forbidden', `extension web path escapes its root: /ext/${id}`, 403)
      return
    }
    if (!isFile(target)) {
      sendErr(reply, 'ext_static_missing', `extension web file not found: /ext/${id}/${rel}`, 404)
      return
    }
    const ctype = STATIC_MIME[path.extname(target).toLowerCase()] ?? 'application/octet-stream'
    const stat = fs.statSync(target)
    reply.header('Cache-Control', 'no-store')
      .header('Last-Modified', new Date(stat.mtimeMs).toUTCString())
      .type(ctype)
      .send(fs.createReadStream(target))
  }

  // ---------------- Agent 工具 ----------------

  /** 工具模块：默认导出必须是数组；逐条验形；撞内置 / 撞别扩展的名字显式拒那一条。 */
  private async loadTools(led: ExtLedger): Promise<void> {
    const manifest = led.record.manifest
    if (!manifest.tools) return
    const mod = await this.importModule(path.join(led.record.dir, manifest.tools), led.gen)
    const rows = mod.default
    if (!Array.isArray(rows)) {
      throw new Error(`tools module must default-export an array: ${manifest.tools}`)
    }
    const taken = new Set(BUILTIN_TOOLS.map((tool) => tool.name))
    for (const other of this.ledgers.values()) {
      if (other.id !== led.id && !other.removed) {
        for (const tool of other.tools) taken.add(tool.name)
      }
    }
    for (const row of rows) {
      if (row === null || typeof row !== 'object' || Array.isArray(row)) {
        led.errors.push('tool rejected: entry is not an object')
        continue
      }
      const item = row as Record<string, unknown>
      const name = String(item.name ?? '')
      if (!name || typeof item.run !== 'function' || typeof item.description !== 'string') {
        led.errors.push(`tool rejected: invalid shape${name ? ` (${name})` : ''}`)
        continue
      }
      if (taken.has(name)) {
        led.errors.push(`tool rejected, name taken: ${name}`)
        console.warn(`[ext] ${led.id}: tool name "${name}" collides with a builtin or another extension`)
        continue
      }
      taken.add(name)
      // 错误归一：扩展抛什么都收成 AgentToolError（code 取所抛错的 code 位，逐字上账）——
      // 否则循环侧码掉 internal、审计行缺一拍（runTool 只给 AgentToolError 记败账）。
      const rawRun = item.run as AgentTool['run']
      led.tools.push({
        name,
        description: item.description,
        inputSchema: (item.inputSchema && typeof item.inputSchema === 'object' ? item.inputSchema : {}) as Record<string, unknown>,
        run: async (svc, args) => {
          try {
            return await rawRun(svc, args)
          } catch (exc) {
            if (exc instanceof AgentToolError) throw exc
            const code = String((exc as { code?: unknown })?.code ?? 'internal')
            throw new AgentToolError(code, String((exc as Error)?.message ?? exc))
          }
        },
        ...(typeof item.auditDetail === 'function' ? { auditDetail: item.auditDetail as AgentTool['auditDetail'] } : {}),
      })
    }
  }

  private refreshExtTools(): void {
    const tools: AgentTool[] = []
    for (const led of this.ledgers.values()) {
      if (!led.removed) tools.push(...led.tools)
    }
    setExtAgentTools(tools)
  }

  // ---------------- 收账 ----------------

  private detachFallbacks(led: ExtLedger): void {
    for (const entry of led.fallbacks) {
      const idx = this.svc.http.fallbacks.indexOf(entry.fn)
      if (idx >= 0) this.svc.http.fallbacks.splice(idx, 1)
      if (entry.prefix) this.staticPrefixes.delete(entry.prefix)
    }
    led.fallbacks = []
  }

  /** 收一本账：effect 反序跑 → 兜底摘掉 → 工具摘掉 → 标记 removed（分发位留到进程结束，回 ext_removed）。 */
  private disposeOne(id: string): void {
    const led = this.ledgers.get(id)
    if (!led || led.removed) return
    for (const fn of [...led.disposers].reverse()) {
      try {
        fn()
      } catch (exc) {
        console.error(`[ext] disposer failed for ${id}:`, exc)
      }
    }
    this.detachFallbacks(led)
    led.removed = true
    led.loaded = false
    led.handlers.clear()
    led.tools = []
    led.disposers = []
    led.pages = []
    led.canvas = []
    this.refreshExtTools()
  }

  /** 宿主关闭：全部收账 + 停监听。 */
  disposeAll(): void {
    for (const id of [...this.ledgers.keys()]) this.disposeOne(id)
    for (const watcher of this.watchers) {
      try {
        watcher.close()
      } catch {
        // 收不接收账照跑
      }
    }
    this.watchers = []
    if (this.watchTimer) {
      clearTimeout(this.watchTimer)
      this.watchTimer = null
    }
  }

  // ---------------- 读侧 ----------------

  list(): { extensions: ExtListRow[]; errors: ExtScanError[] } {
    const extensions: ExtListRow[] = []
    for (const led of this.ledgers.values()) {
      if (led.removed) continue
      extensions.push({
        id: led.id,
        name: led.record.manifest.name,
        version: led.record.manifest.version,
        source: led.record.source,
        dir: led.record.dir,
        gen: led.gen,
        loaded: led.loaded,
        tools: led.tools.length,
        pages: led.pages.length,
        canvas: led.canvas.length,
        static: led.fallbacks.map((entry) => entry.prefix ?? '').filter(Boolean),
        errors: led.errors,
      })
    }
    extensions.sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0))
    return { extensions, errors: this.scanErrors }
  }

  pages(): ExtPageDescriptor[] {
    const out: ExtPageDescriptor[] = []
    for (const led of this.ledgers.values()) {
      if (!led.removed && led.loaded) out.push(...led.pages)
    }
    out.sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0))
    return out
  }

  /** 画布节点登记模块描述符（与 pages 同一口径：收了账的摘掉，没挂上的不上）。 */
  canvasDescriptors(): Array<{ id: string; module: string; gen: number }> {
    const out: Array<{ id: string; module: string; gen: number }> = []
    for (const led of this.ledgers.values()) {
      if (!led.removed && led.loaded) out.push(...led.canvas)
    }
    out.sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0))
    return out
  }

  // ---------------- 目录监听（ext_watch，热生效） ----------------

  /** 设置键 ext_watch 翻面后同步监听状态：开 = watch 两级目录（500ms 防抖），关 = 全收。 */
  syncWatch(): void {
    const want = this.svc.config.current().ext_watch === true
    if (want && this.watchers.length === 0) {
      for (const dir of paths.pluginsDirs()) {
        if (!isDir(dir)) continue
        try {
          const watcher = fs.watch(dir, () => this.scheduleReload())
          watcher.on('error', () => {
            // 监听本身失败不带崩宿主：手动 reload 照旧可用。
          })
          this.watchers.push(watcher)
        } catch {
          // 目录开不了监听：跳过这一级，不静默装死 —— 下一发 syncWatch 再试。
        }
      }
    } else if (!want && this.watchers.length > 0) {
      for (const watcher of this.watchers) {
        try {
          watcher.close()
        } catch {
          // 收不掉就算了，进程退出统一收
        }
      }
      this.watchers = []
      if (this.watchTimer) {
        clearTimeout(this.watchTimer)
        this.watchTimer = null
      }
    }
  }

  private scheduleReload(): void {
    if (this.watchTimer) clearTimeout(this.watchTimer)
    this.watchTimer = setTimeout(() => {
      this.watchTimer = null
      void this.reload().catch((exc) => console.error('[ext] watch reload failed:', exc))
    }, 500)
  }
}

