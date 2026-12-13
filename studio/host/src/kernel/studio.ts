import { Service, type Context } from '@deepseek-ai/cordis'
import {
  bootSnapshot as settingsBootSnapshot,
  current as settingsCurrent,
  update as settingsUpdate,
  type SettingsSnapshot,
} from '../core/settings.ts'
import type { EngineProvider } from '../core/engine_provider.ts'
import * as paths from '../core/paths.ts'
import { HttpApi } from './http.ts'

export interface StudioKernelConfig {
  /** 启动时设置快照（设置页 `restart_required` 逐格比对的基线）；入口在启动时算好交进来。 */
  boot?: SettingsSnapshot | null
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
  /**
   * 握手 token 缝：批次 6 的 handoff 接入后填真 token；在那之前恒空串 ——
   * 回环对端不吃 token 校验（参照实现同口径），直链拼址在干净数据根下不带 token。
   */
  token = ''

  constructor(ctx: Context, config: StudioKernelConfig = {}) {
    super(ctx, 'studio')
    this.boot = config.boot ?? null
    this.paths = paths
    this.http = new HttpApi()
    // Fastify 生命周期挂进 fiber 的 effect：内核卸载时收服务，不留半个监听。
    ctx.effect(() => () => this.http.close(), 'studio-http-close')
    const boot = this.boot
    this.config = {
      current: (b?: SettingsSnapshot | null) => settingsCurrent(b === undefined ? boot : b),
      update: (patch: Record<string, unknown>) => settingsUpdate(patch),
      bootSnapshot: settingsBootSnapshot,
    }
  }
}