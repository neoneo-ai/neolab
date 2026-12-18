import { Service, type Context } from '@deepseek-ai/cordis'
import {
  bootSnapshot as settingsBootSnapshot,
  current as settingsCurrent,
  update as settingsUpdate,
  type SettingsSnapshot,
} from '../core/settings.ts'
import type { EngineProvider } from '../core/engine_provider.ts'
import type { EngineHandle, EngineLink } from '../core/engine_link.ts'
import type { ExtLoader } from '../core/ext.ts'
import * as handoff from '../core/handoff.ts'
import { PairingStore } from '../core/pairing.ts'
import * as paths from '../core/paths.ts'
import { HttpApi, sendErr } from './http.ts'

export interface StudioKernelConfig {
  /** 启动时设置快照（设置页 `restart_required` 逐格比对的基线）；入口在启动时算好交进来。 */
  boot?: SettingsSnapshot | null
  /** 实际监听地址（入口 pick_port 之后交进来；配对路由的 listen 档读它）。 */
  host?: string
  /** 实际监听端口（撞了顺延后的那一个）；直链拼址读它。 */
  port?: number
  /** 桌面壳下发的握手 token；缺省自建（参照实现 `token or handoff.new_token()` 同口径）。 */
  token?: string
}

// 非回环对端必须带 token 的两类路径（参照实现 service.py 的 API_PATHS）。
const LOOPBACK = new Set(['127.0.0.1', '::1', 'localhost'])
const API_PATHS = ['/engine/', '/studio/', '/studio/agent/', '/mcp']

/**
 * 闸门判据（纯函数，判据可直打）：非 API 路径放行；回环对端放行；
 * 其余必须 X-Neo-Token 头或 ?neo_token= 与握手 token 逐字相等。
 * IPv4-mapped 回环（::ffff:127.0.0.1）归一成点分四段再比。
 */
export function authGateAllows(peer: string, urlPath: string, given: string, token: string): boolean {
  if (!API_PATHS.some((prefix) => urlPath.startsWith(prefix))) return true
  let ip = peer
  if (ip.startsWith('::ffff:')) ip = ip.slice(7)
  if (LOOPBACK.has(ip)) return true
  return given === token
}

/** 配置缝：`ctx.studio.config` —— 参照实现 settings.py 的读写面 + 启动快照。 */
export interface ConfigService {
  /** 当前生效值（boot 缺省用内核那份启动快照）。 */
  current(boot?: SettingsSnapshot | null): Record<string, unknown>
  /** 白名单校验后合并落盘；显式拒绝见 SettingError。 */
  update(patch: Record<string, unknown>): Record<string, unknown>
  bootSnapshot(cfg: Record<string, unknown>): SettingsSnapshot
}

/**
 * Studio 内核服务：`ctx.studio.*` 的唯一注册点。
 *
 * Service 子类直接当 cordis 插件用（Constructor 形态 `new (ctx, config)`）：
 * 构造即注册 `ctx.studio`，fiber 卸载时自动回收 —— 不需要单独的挂载胶水。
 */
export class StudioService extends Service {
  readonly paths: typeof paths
  readonly config: ConfigService
  readonly http: HttpApi
  readonly boot: SettingsSnapshot | null
  /**
   * 引擎数据缝：批次 7 的 engine_link（引擎 HTTP 子进程）接入后填真数据源；
   * 在那之前恒 null —— 吃它的路由如实出「引擎未就绪」形态，不假装有数据。
   */
  engine: EngineProvider | null = null
  /** 引擎装配句柄（入口拉起子进程后交进来）：闸门三态与启动进度面读它。 */
  engineHandle: EngineHandle | null = null
  /** 引擎链接（重启入口吃它）：入口拉起子进程后交进来；没拉起过 = null。 */
  engineLink: EngineLink | null = null
  /** 扩展加载器（core/ext.ts 的转发层账本）：ext 插件挂上后填；设置页 ext_watch 翻面读它。 */
  ext: ExtLoader | null = null
  /** 握手 token：缺省自建（参照实现同口径），入口可用 --token 下发壳的那一枚。 */
  token: string
  /** 实际监听地址 / 端口：配对路由与直链拼址读这两枚（launcher 探测顺延后交进来）。 */
  host: string
  port: number
  /** 一次性配对令牌仓库（进程内，重启即失效 —— 配对本来就是即时动作）。 */
  readonly pairing: PairingStore

  constructor(ctx: Context, config: StudioKernelConfig = {}) {
    super(ctx, 'studio')
    this.boot = config.boot ?? null
    this.paths = paths
    this.host = config.host ?? '127.0.0.1'
    this.port = config.port ?? 0
    this.token = config.token || handoff.newToken()
    this.pairing = new PairingStore()
    this.http = new HttpApi()
    // Fastify 生命周期挂进 fiber 的 effect：内核卸载时收服务，不留半个监听。
    ctx.effect(() => () => this.http.close(), 'studio-http-close')
    const boot = this.boot
    this.config = {
      current: (b?: SettingsSnapshot | null) => settingsCurrent(b === undefined ? boot : b),
      update: (patch: Record<string, unknown>) => settingsUpdate(patch),
      bootSnapshot: settingsBootSnapshot,
    }
    this.installAuthHook()
  }

  /**
   * 非回环对端必须带 token；回环放行（本机浏览器直连）。桌面端口不是谁都能打的转发器。
   * 挂在 onRequest（路由解析之前）：未注册的 /engine/、/studio/ 路径也先过这道门
   * —— aiohttp 中间件的同款时机。`<img src>` / EventSource 发不出请求头，
   * 产物直链与进度流走查询参数（X-Neo-Token 头优先）。
   */
  private installAuthHook(): void {
    this.http.app.addHook('onRequest', (req, reply, done) => {
      const url = String(req.url ?? '/')
      const urlPath = url.split('?')[0] || '/'
      const headerToken = String(req.headers['x-neo-token'] ?? '')
      const queryToken = new URLSearchParams(url.split('?')[1] ?? '').get('neo_token') ?? ''
      if (!authGateAllows(String(req.ip ?? ''), urlPath, headerToken || queryToken, this.token)) {
        sendErr(reply, 'token_required', '该端口需要桌面握手 token', 403)
        return
      }
      done()
    })
  }
}