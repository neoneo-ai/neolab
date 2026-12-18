/**
 * 夹具扩展的宿主模块：判据面尽量小 —— 一条 GET 路由（载荷带版本字面量，
 * 测试改文件换字面量验「变更换账」）+ 两枚 effect（收账反序判据推名字进全局表）+ 一条 POST。
 */
export default {
  apply(api) {
    api.effect(() => {
      const log = (globalThis.__extDemoEffects ??= [])
      log.push('a')
    })
    api.effect(() => {
      const log = (globalThis.__extDemoEffects ??= [])
      log.push('b')
    })
    api.http.get('/studio/ext-demo/ping', (_req, reply) => {
      reply.type('application/json').send({ pong: true, v: 'v1' })
    })
    api.http.post('/studio/ext-demo/echo', (req, reply) => {
      const raw = Buffer.isBuffer(req.body) ? req.body.toString('utf8') : String(req.body ?? '')
      reply.type('application/json').send({ ok: true, raw })
    })
  },
}