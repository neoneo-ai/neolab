import type { Context } from '@deepseek-ai/cordis'
import type { StudioService } from './studio.ts'

/**
 * 薄缝层（计划阶段 0 第 2 条）：域插件只经 `ctx.studio.*` 拿能力
 * （paths / config / http），不裸摸 Fastify 实例；路由一律经 `svc.http` 注册。
 *
 * 事件总线不再造第二份：cordis 自带的 `ctx.on` / `ctx.emit` / `ctx.waterfall`
 * 就是 studio 的事件缝（计划里 `ctx.studio.events` 一项由它承担）。
 */
export type StudioContext = Context & { studio: StudioService }

/** 取 `ctx.studio`：没挂内核就显式炸，不静默回落（仓库口径：不静默降级）。 */
export function studioOf(ctx: Context): StudioService {
  const svc = (ctx as StudioContext).studio
  if (!svc) {
    throw new Error('ctx.studio 不存在：先挂 studio 内核（root.plugin(StudioService, …)），插件声明 inject: ["studio"]')
  }
  return svc
}