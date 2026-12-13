import { describe, expect, it } from 'vitest'
import type { Context } from '@deepseek-ai/cordis'
import { createRoot } from '../src/kernel/cordis.ts'
import { StudioService } from '../src/kernel/studio.ts'
import { studioOf, type StudioContext } from '../src/kernel/seam.ts'

describe('kernel（Cordis 微内核 + 薄缝层）', () => {
  it('挂内核后 ctx.studio 可用，三条缝（paths / config / http）齐', async () => {
    const root = createRoot()
    const fiber = root.plugin(StudioService, {})
    await fiber
    const ctx = root as StudioContext
    expect(ctx.studio).toBeDefined()
    expect(typeof ctx.studio.paths.dataDir).toBe('function')
    expect(typeof ctx.studio.config.current).toBe('function')
    expect(typeof ctx.studio.http.get).toBe('function')
    // cordis 代理每读一次 ctx.studio 都给一个新包装（顶层包装不缓存），
    // 身份比对要落在嵌套引用上（代理把属性读委托给真实例，嵌套引用稳定）
    expect(studioOf(root).http).toBe(ctx.studio.http)
    await fiber.dispose()
  })

  it('studioOf：内核没挂就显式炸，不静默回落', () => {
    const root = createRoot()
    expect(() => studioOf(root)).toThrow(/ctx\.studio 不存在/)
  })

  it('内核卸载后 ctx.studio 收回（服务生命周期跟 fiber 走）', async () => {
    const root = createRoot()
    const fiber = root.plugin(StudioService, {})
    await fiber
    await fiber.dispose()
    let gone = false
    try {
      gone = !(root as StudioContext).studio
    } catch {
      gone = true // 代理读不存在的服务若抛错，也算收回
    }
    expect(gone).toBe(true)
  })

  it('inject 门控：消费插件等内核就绪才跑，加载顺序由服务依赖表达', async () => {
    const root = createRoot()
    let seen: string | null = null
    const consumer = root.plugin({
      name: 'consumer',
      inject: ['studio'],
      apply(ctx: Context) {
        seen = typeof (ctx as StudioContext).studio?.paths.dataDir
      },
    })
    // 内核还没挂：consumer 在 PENDING，不该跑
    await new Promise((resolve) => setTimeout(resolve, 20))
    expect(seen).toBeNull()
    await root.plugin(StudioService, {})
    await consumer
    expect(seen).toBe('function')
  })

  it('effect：fiber 卸载时 disposer 按注册反序跑（注册是可逆副作用）', async () => {
    const root = createRoot()
    const order: string[] = []
    const fiber = root.plugin({
      name: 'effects',
      apply(ctx: Context) {
        ctx.effect(() => () => { order.push('first') }, 'first')
        ctx.effect(() => () => { order.push('second') }, 'second')
      },
    })
    await fiber
    await fiber.dispose()
    expect(order).toEqual(['second', 'first'])
  })
})