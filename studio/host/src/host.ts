/**
 * 入口：参数 → 数据目录 → 就绪行口径对齐 Python launcher（批次 6 起全量）。
 *
 * 顺序是硬要求：握手与就绪行**在 bind 之后**出（旧写法在 bind 之前写握手，
 * 窗口抢在端口之前出现，第一发请求就是「连接被拒」）。
 *
 * 两条就绪口径：
 *   `NEO_READY {json}`   给机器（桌面壳逐行读 stdout，只认这行拿 host/port/token）
 *   握手文件             给壳侧（run/desktop_handoff.json，壳读 port 后导航）
 *
 * 用法：
 *   tsx src/host.ts --port 8765                （开发）
 *   node dist/host.js --port 8765              （构建后）
 *   tsx src/host.ts --port 8765 --no-handoff   （浏览器直连：不写桌面握手）
 */
import net from 'node:net'
import * as handoff from './core/handoff.ts'
import {
  HttpEngineProvider, pickEnginePort, releaseEngineResidency, resolvePython, startEngineLink,
} from './core/engine_link.ts'
import * as llmWindow from './core/llm_window.ts'
import { markStaleActive } from './core/task_center.ts'
import { invalidateListing } from './core/model_families.ts'
import { startModelWatch } from './core/model_watch.ts'
import * as paths from './core/paths.ts'
import { bootSnapshot } from './core/settings.ts'
import { APP_VERSION } from './core/version.ts'
import { createStudioHost } from './app.ts'

interface HostArgs {
  host?: string
  listen?: string
  port?: number
  device?: string
  token?: string
  dataDir?: string
  enginePort?: number
  noHandoff?: boolean
  version?: boolean
}

function parseArgs(argv: string[]): HostArgs {
  const out: HostArgs = {}
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i]
    if (arg === '--host') out.host = argv[++i]
    else if (arg === '--listen') out.listen = argv[++i]
    else if (arg === '--port') out.port = parseInt(argv[++i] ?? '', 10)
    else if (arg === '--device') out.device = argv[++i]
    else if (arg === '--token') out.token = argv[++i]
    else if (arg === '--data-dir') out.dataDir = argv[++i]
    else if (arg === '--engine-port') out.enginePort = parseInt(argv[++i] ?? '', 10)
    else if (arg === '--no-handoff') out.noHandoff = true
    else if (arg === '--version') out.version = true
    else throw new Error(`不认识的参数：${arg}`)
  }
  return out
}

/** 判「有没有人在听」只看端口：与参照实现同口径。 */
function portBusy(host: string, port: number): Promise<boolean> {
  return new Promise((resolve) => {
    const socket = net.connect({ host: host === '0.0.0.0' ? '127.0.0.1' : host, port })
    const done = (busy: boolean): void => {
      socket.destroy()
      resolve(busy)
    }
    socket.setTimeout(300)
    socket.once('connect', () => done(true))
    socket.once('error', () => done(false))
    socket.once('timeout', () => done(false))
  })
}

/**
 * 端口被占时由系统顺延。`--port 0`（壳语义「系统给个端口」）在桌面口径里不是真的 0：
 * 握手与壳都要一个能直接打的端口，落回基准端口顺延探测。
 */
async function pickPort(host: string, requested: number, tries = 20): Promise<number> {
  const base = requested > 0 ? requested : paths.DEFAULT_PORT
  for (let offset = 0; offset < tries; offset += 1) {
    const candidate = base + offset
    if (!(await portBusy(host, candidate))) return candidate
  }
  throw new Error(`端口 ${base}..${base + tries - 1} 全部被占用`)
}

/**
 * 就绪播报：一行给机器，一行给人看。端口是探测到的那一个（撞了顺延），
 * requested_port 留原值；握手只等 bind —— 引擎此刻多半还在后台起，照实说
 * 「starting」，绝不写「引擎未启动」（装配中不是既成事实）。
 */
function emitReady(host: string, port: number, mode: string, requestedPort: number, generation: number, token: string, engineState: string): void {
  const payload = {
    host,
    port,
    token,
    generation,
    requested_port: requestedPort,
    listen: mode,
    engine_state: engineState,
  }
  console.log('NEO_READY ' + JSON.stringify(payload))
  console.log(`[neo-studio] http://${host}:${port}/  listen=${mode}  engine_state=${engineState}`)
}

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2))
  if (args.version) {
    console.log(`neo-studio ${APP_VERSION}`)
    return
  }
  if (args.dataDir) process.env.NEO_STUDIO_DATA = args.dataDir

  paths.ensureDirs()
  // 引擎 registry 在子进程启动期读 NEO_MODEL_ROOT：生效根必须在拉起引擎之前落进环境变量。
  const effective = paths.applyEngineEnv()
  console.error(`[neo-studio] 生效根：模型根=${effective.model_root}（来源 ${paths.modelRootSource()}）`
    + ` 引擎仓库=${paths.engineLabRoot()}（来源 ${paths.engineLabSource()}）`)

  const cfg = paths.loadConfig()
  const boot = bootSnapshot(cfg)
  // 监听档：设置页的 listen 决定绑回环还是全部网卡（放开局域网时回环一起带上）。
  const mode = args.listen || String(cfg.listen || 'loopback')
  const host = args.host || (mode === 'lan' ? '0.0.0.0' : '127.0.0.1')
  // argparse 同口径：缺省 = DEFAULT_PORT（不是 0）；显式 --port 0 才留 0（壳语义「系统给个端口」）
  const requested = args.port !== undefined ? (args.port as number)
    : (parseInt(process.env.NEO_STUDIO_PORT || '', 10) || paths.DEFAULT_PORT)
  const port = await pickPort(host, requested)
  const token = args.token || handoff.newToken()

  // 引擎子进程：端口先出、引擎后台起（窗口先出）—— 拉起与就绪探测都不挡 bind。
  const device = args.device ?? 'cuda'
  const enginePort = await pickEnginePort(
    args.enginePort !== undefined ? (args.enginePort as number)
      : (parseInt(process.env.NEO_ENGINE_PORT || '', 10) || 0),
  )
  const engine = startEngineLink({
    device,
    enginePort,
    outRoot: paths.outRoot(),
    python: resolvePython(String(cfg.python ?? '')),
    pythonConfigured: String(cfg.python ?? ''),
    srcRoot: paths.engineSrcRoot(),
    labRoot: paths.engineLabRoot(),
  })

  const app = await createStudioHost({ boot, host, port, token })
  app.studio.engineHandle = engine.handle
  app.studio.engineLink = engine
  // 窗口恢复前主动释放引擎驻留（全卸载档）：LLM 载回卡上别与引擎权重相撞
  // （2026-12-23 用户定案；反应式让卡是纯赛跑）。引擎没就绪 / 有在飞作业 = 不放。
  llmWindow.sharedManager.setEngineRelease(() => releaseEngineResidency(engine.handle))
  // 模型根加删改监听：挪完立刻作废清单（防抖合并），hub / 重扫写侧作废照旧
  startModelWatch()
  // 每次落定（boot / 监控页重启 / 崩溃退出）都走这里：接数据缝 + 收任务账。
  engine.onSettled(() => {
    // 旧子进程的在飞作业随旧进程没了 —— 把账里的 queued/running 收进 failed，面板不挂
    // 永远跑不完的进度。与服务启动那发 markStaleActive（app.ts）同口径，这一发覆盖引擎
    // 重启路径（2026-12-25 真机账：引擎重启后旧作业永远挂「运行中」，监控同时多个运行中）。
    // boot 那发是 no-op（启动时 app.ts 已收过，且引擎未就绪前提交被闸门拦着，账里无在飞）。
    markStaleActive()
    const handle = app.studio.engineHandle
    if (handle === null) return
    if (handle.ready) {
      app.studio.engine = new HttpEngineProvider(handle.base)
      // 引擎刚就绪 = 模型清单从空转真：清单缓存的键里有引擎就绪位，这里再点名作废一道。
      invalidateListing()
      console.log(`[neo-studio] 引擎就绪 · ${String(handle.progress().elapsed_ms)} ms · device=${device}`)
    } else {
      console.error(`[neo-studio] 引擎未就绪：${handle.unavailable?.code} · ${handle.unavailable?.message}`)
    }
  })

  // 扩展初始扫描落定后再 listen：listen 之前挂上的扩展走真路由（与内置路由同等待遇），
  // listen 之后热新增的走兜底分发位 —— 两条路加载器都认，这里把初始态钉成前者。
  await app.studio.ext?.ready
  await app.studio.http.listen(host, port)

  // 握手与就绪行在 bind 之后出：壳接上就能直接打接口。
  let generation = 0
  if (!args.noHandoff) {
    const payload = handoff.writeHandoff(port, requested, token)
    generation = Math.trunc(Number(payload.generation ?? 0))
    console.log(`[neo-studio] handoff generation=${generation} port=${port}`)
  }
  emitReady(host, port, mode, requested, generation, token, engine.handle.state)

  let closing = false
  const shutdown = async (): Promise<void> => {
    if (closing) return
    closing = true
    engine.stop()
    await app.close()
    process.exit(0)
  }
  process.once('SIGINT', () => void shutdown())
  process.once('SIGTERM', () => void shutdown())
}

main().catch((exc) => {
  console.error(exc instanceof Error ? exc.message : String(exc))
  process.exit(1)
})