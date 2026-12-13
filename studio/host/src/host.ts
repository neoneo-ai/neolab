/**
 * 入口：参数 → 数据目录 → 就绪行口径对齐 Python launcher（阶段 0 形态）。
 *
 * 与参照 launcher 的差异（记账，批次 6 收口）：
 * - 不打 `NEO_READY {json}`、不写 handoff 握手文件（桌面壳接入是批次 6）；
 * - 不拉引擎（批次 7 的 engine_link 子进程）；`engine_state` 照实报 failed。
 *
 * 用法：
 *   tsx src/host.ts --port 8765            （开发）
 *   node dist/host.js --port 8765          （构建后）
 */
import net from 'node:net'
import * as paths from './core/paths.ts'
import { bootSnapshot } from './core/settings.ts'
import { APP_VERSION } from './core/version.ts'
import { createStudioHost } from './app.ts'

interface HostArgs {
  host?: string
  port?: number
  listen?: string
  dataDir?: string
  version?: boolean
}

function parseArgs(argv: string[]): HostArgs {
  const out: HostArgs = {}
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i]
    if (arg === '--host') out.host = argv[++i]
    else if (arg === '--port') out.port = parseInt(argv[++i] ?? '', 10)
    else if (arg === '--listen') out.listen = argv[++i]
    else if (arg === '--data-dir') out.dataDir = argv[++i]
    else if (arg === '--version') out.version = true
    else throw new Error(`不认识的参数：${arg}`)
  }
  return out
}

/** 判「有没有人在听」只看端口：与参照实现同口径（0.0.0.0 探测落回环）。 */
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

/** 端口被占时由系统顺延（requested_port 的语义留给批次 6 的握手）。 */
async function pickPort(host: string, requested: number, tries = 20): Promise<number> {
  const base = requested > 0 ? requested : paths.DEFAULT_PORT
  for (let offset = 0; offset < tries; offset += 1) {
    const candidate = base + offset
    if (!(await portBusy(host, candidate))) return candidate
  }
  throw new Error(`端口 ${base}..${base + tries - 1} 全部被占用`)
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
  const requested = Number.isFinite(args.port) ? (args.port as number) : parseInt(process.env.NEO_STUDIO_PORT || '', 10) || 0
  const port = await pickPort(host, requested)

  const app = await createStudioHost({ boot })
  await app.studio.http.listen(host, port)
  console.log(`[neo-studio] http://${host}:${port}/  listen=${mode}  engine_state=failed（阶段 0：引擎未接入，批次 7）`)

  let closing = false
  const shutdown = async (): Promise<void> => {
    if (closing) return
    closing = true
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