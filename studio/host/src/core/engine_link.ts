/**
 * 引擎链接：Python 参照实现 `engine_link.py` 的 Node 形态 ——
 * 参照实现是**进程内直连**（sys.path + import torch + EngineAPI），Node 宿主照不了搬，
 * 按迁移计划决策 4 改走**引擎 HTTP 子进程**：拉起 `neolab.core.server`、轮询健康、
 * 失败给显式明细。窗口口径不变：**端口先出、引擎后台起** —— `startEngineLink` 立刻交回
 * `starting` 态句柄，服务先 bind、先握手；引擎就绪那一刻读侧同时转就绪。
 *
 * 不静默降级：引擎起不起来 = 显式 detail（code/message/detail/remedy），
 * `/engine/*` 据此答 503（engine_starting / 明细码），绝不返回假的 ok。
 *
 * 与参照实现的差异（记账）：
 * - 装配段粒度：进程内能看到 torch/api/init 逐段；子进程看不到里面 —— 段粒度是
 *   spawn/probing/ready（或失败），失败明细带子进程 stderr 尾巴；
 * - 失败码：参照实现从异常类型翻（engine_import_failed / engine_init_failed）；
 *   子进程按 stderr 特征翻同样的两枚，翻不出落 engine_spawn_failed（新码，显式）；
 * - 就绪有超时（300s）：进程内装配没有「卡死」概念，子进程有 —— 超时必须显式失败。
 */
import fs from 'node:fs'
import net from 'node:net'
import path from 'node:path'
import { spawn, type ChildProcess } from 'node:child_process'
import type { EngineModelEntry, EngineProvider } from './engine_provider.ts'
import * as paths from './paths.ts'
import { logFileOnly, logLine } from './diag_log.ts'

/** stderr 行的档位：带报错特征的落 error / warn（监控页日志面板按档着色），其余 info。 */
export function stderrLevel(line: string): 'info' | 'warn' | 'error' {
  if (/error|exception|traceback|fatal|out of memory|failed|失败/i.test(line)) return 'error'
  // 溢页明账行（引擎 `[spill]`：峰值超卡物理容量）：警告档，面板着色 + 搜索可得
  if (/\[spill\]/.test(line)) return 'warn'
  if (/warning|warn/i.test(line)) return 'warn'
  return 'info'
}

/**
 * 引擎 access_log 的一行 = **请求流水，不是诊断**：
 * `[neolab] http GET /engine/jobs/<id> status=200 0.1ms`。
 *
 * 前端轮询每秒一条，而环只有 500 条 —— 几分钟就被刷满，引擎自己的阶段 / 策略 /
 * 驻留 / 让卡 / 告警行全被挤出去（2026-12-16 实测：studio.log 里 13705 条 engine 行
 * 绝大多数是它，监控页当场只剩 GET 流水，看着像「只有调用方的日志」）。
 *
 * 口径：**GET + 2xx = 心跳，不进环**（仍进盘与 stderrTail —— 出事要翻得回去）；
 * 其余照旧进环：POST（提交 / 取消这类动作）、非 2xx（错误）、一切非 access 行。
 */
const ACCESS_LINE = /^\[neolab\] http (GET|POST|PUT|PATCH|DELETE|HEAD) (\S+) status=(\d+)/

/** 判据（纯函数）：这一行是不是「GET 且 2xx」的引擎请求流水。 */
export function isAccessHeartbeat(line: string): boolean {
  const m = ACCESS_LINE.exec(String(line ?? '').trim())
  return m !== null && m[1] === 'GET' && String(m[3]).startsWith('2')
}

export const STATE_STARTING = 'starting'
export const STATE_READY = 'ready'
export const STATE_FAILED = 'failed'

/** 就绪探测超时：torch import + 引擎初始化在慢盘上也要给够。 */
export const READY_TIMEOUT_MS = 300_000
const POLL_MS = 500
/** 引擎子进程端口探测基准（避开 studio 与 parity 台架的端口段）。 */
export const ENGINE_PORT_BASE = 18866

export interface EngineUnavailable {
  code: string
  message: string
  detail?: string
  remedy?: string
  trace?: string
}

/**
 * 引擎句柄：state（starting/ready/failed）+ 失败明细 + 逐段耗时 + 子进程地址。
 * 读侧不加锁：Node 单线程里赋值与读取天然串行，没有 Python 那层 GIL 论述的必要。
 */
export class EngineHandle {
  state: string = STATE_STARTING
  unavailable: EngineUnavailable | null = null
  stages: Array<{ phase: string; text: string; ms: number }> = []
  /** 引擎子进程的 HTTP 地址（ready 后读侧与代理都走它）。 */
  base = ''
  private t0 = performance.now()

  /** 重启入口：句柄回装配态（段与失败明细清空、重新计时）；base 由调用方改写。 */
  reset(): void {
    this.state = STATE_STARTING
    this.unavailable = null
    this.stages = []
    this.t0 = performance.now()
  }

  get ready(): boolean {
    return this.state === STATE_READY
  }

  get starting(): boolean {
    return this.state === STATE_STARTING
  }

  /** 记一段装配进度（ms 是相对起点的累计）。 */
  stage(phase: string, text: string): void {
    this.stages.push({ phase, text, ms: Math.trunc(performance.now() - this.t0) })
  }

  /** 启动进度面（/studio/startup/status 与 SSE 同源）。 */
  progress(): Record<string, unknown> {
    return {
      state: this.state,
      engine_ready: this.ready,
      elapsed_ms: Math.trunc(performance.now() - this.t0),
      stage: this.stages.length ? this.stages[this.stages.length - 1]?.text : '引擎装配中',
      stages: [...this.stages],
      engine_unavailable: this.unavailable,
    }
  }
}

/** 作业终态词表（与 agent 循环 JOB_TERMINAL 同口径）：非终态 = 在飞。 */
const TERMINAL_JOB_STATES = new Set(['succeeded', 'failed', 'cancelled'])

/**
 * 窗口恢复前主动释放引擎驻留（2026-12-23 用户定案）：全卸载档要把 LLM 载回卡上，
 * 显存 + 宿主内存得先让出来——否则 LLM 装载与引擎权重相撞。反应式让卡的教训：
 * preheat 已开始抢显存，引擎才让（事后让出 5 GiB 显存 + 5.5 GiB 宿主内存），
 * 纯赛跑；引擎驻留多时装载当场被撞翻。
 *
 * 三条不拦路判据：引擎没就绪 / 没地址 = 不放（false）；有作业在队/在跑 = 不动
 * （不砸在飞作业，引擎自己的 idle yield-watch 兜底）；调用失败 = 静默 false（同兜底）。
 * 调用方只在全卸载档接它；elastic 档与驻留共存是设计语义，不接。
 */
export async function releaseEngineResidency(handle: EngineHandle | null): Promise<boolean> {
  if (handle === null || !handle.ready || handle.base === '') return false
  try {
    const list = await fetch(`${handle.base}/engine/jobs`, { signal: AbortSignal.timeout(5_000) })
      .then((res) => res.json() as Promise<{ jobs?: Array<{ status?: unknown }> }>)
      .catch(() => null)
    if (list !== null && Array.isArray(list.jobs)
      && list.jobs.some((job) => !TERMINAL_JOB_STATES.has(String(job.status ?? '')))) {
      return false
    }
    const res = await fetch(`${handle.base}/engine/session/unload`,
      { method: 'POST', signal: AbortSignal.timeout(30_000) })
    return res.ok
  } catch {
    return false
  }
}

/** 解释器定位：环境变量 `NEO_STUDIO_PYTHON` > 设置键 > `<数据根>/engine-env` 自动探测
 * （A1 首跑分发装出来的引擎环境）> 仓库 .venv > PATH（旧桌面壳 resolve_python 同一条链，只加一档）。 */
export function resolvePython(configured: string): string {
  // 环境变量钉最高优先，与旧壳同语义：设了就用（路径 bogus 时引擎子进程显式报
  // engine_import_failed、明细里带这一枚解释器 —— 不静默回落别的环境）。
  const fromEnv = (process.env.NEO_STUDIO_PYTHON ?? '').trim()
  if (fromEnv) return fromEnv
  const text = String(configured ?? '').trim()
  if (text && fs.existsSync(text) && fs.statSync(text).isFile()) return text
  // 自动探测档：首跑 setup 装出来的引擎环境（engine_env.ts 的产物）—— 装完即命中，
  // 不需要写设置键；半成品（解释器不在）不认，落回后面的链。
  const autoEnv = paths.engineEnvPython()
  if (fs.existsSync(autoEnv) && fs.statSync(autoEnv).isFile()) return autoEnv
  const venv = path.resolve(paths.installRoot(), '..', '.venv', 'Scripts', 'python.exe')
  if (fs.existsSync(venv)) return venv
  return process.platform === 'win32' ? 'python.exe' : 'python3'
}

function portBusy(port: number): Promise<boolean> {
  return new Promise((resolve) => {
    const socket = net.connect({ host: '127.0.0.1', port })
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

/** 挑一个空闲端口给引擎子进程（撞了顺延；一个都挑不出给 0 = 显式失败）。 */
export async function pickEnginePort(preferred = 0, tries = 40): Promise<number> {
  const base = preferred > 0 ? preferred : ENGINE_PORT_BASE
  for (let offset = 0; offset < tries; offset += 1) {
    const candidate = base + offset
    if (!(await portBusy(candidate))) return candidate
  }
  return 0
}

export interface EngineLinkOptions {
  device: string
  enginePort: number
  outRoot: string
  python: string
  /** 设置键「引擎解释器」的原值（未解析）。给了它，restart 会重解析一遍：
   *  setup 装好后引擎自动重试那一发、以及用户改了设置再点监控页重启，都要用新值 ——
   *  复用 boot 时解析的旧解释器会错过刚装好的 engine-env（ModuleNotFoundError 重演）。 */
  pythonConfigured?: string
  srcRoot: string
  labRoot: string
  readyTimeoutMs?: number
}

export interface EngineLink {
  handle: EngineHandle
  /** 当前生效的解释器（诊断面 / 判据面：restart 重解析后读它认新值）。 */
  getPython: () => string
  /** 就绪（或失败）那一刻落定；调用方据此接数据缝。重启后指向新一程。 */
  settled: Promise<void>
  /** 每次落定（ready / failed）都回调一次：boot 与重启共用同一条接数据缝的路。 */
  onSettled(cb: () => void): void
  /** 重启入口（监控页）：杀旧子进程、重挑端口、重拉一程；不 await 就绪。 */
  restart(): Promise<void>
  stop(): void
}

/** stderr 特征 → 参照实现的两枚失败码（翻不出落 engine_spawn_failed，显式不猜）。
 *  导出给判据直打（映射是纯函数，不该等一个真子进程来验）。 */
export function failureFromExit(exitCode: number | null, stderrTail: string, opts: EngineLinkOptions): EngineUnavailable {
  const tail = stderrTail.trim()
  const lastLine = tail.split(/\r?\n/).filter(Boolean).pop() ?? ''
  if (/ModuleNotFoundError|ImportError|No module named/i.test(tail)) {
    return {
      code: 'engine_import_failed',
      message: lastLine || `引擎子进程异常退出（code=${exitCode}）`,
      detail: `解释器 = ${opts.python}；PYTHONPATH = ${opts.srcRoot}`,
      remedy: '换带引擎依赖的解释器：设置「引擎解释器」填该环境的 python.exe 绝对路径；'
        + `给现解释器补依赖：pip install -e "${opts.labRoot}"[gpu]（torch 按 CUDA 版本装，见 RUNTIME.md）；`
        + '便携版首跑可在「引擎环境」一键安装（设置页 / 顶栏提示入口）',
      trace: tail.slice(-2000),
    }
  }
  if (/out of memory|CUDA error|CUDA/i.test(tail)) {
    return {
      code: 'engine_init_failed',
      message: lastLine || `引擎初始化失败（code=${exitCode}）`,
      detail: `模型根 = ${paths.modelRoot()}（来源 ${paths.modelRootSource()}）；设备 = ${opts.device}`,
      remedy: '显存不足就先关占用 GPU 的程序（含本机 LLM 服务）后重试；模型根不对就在设置「模型根」'
        + '填权重库绝对路径；驱动 / CUDA 缺失见 RUNTIME.md 与 /studio/preflight 的红项',
      trace: tail.slice(-2000),
    }
  }
  return {
    code: 'engine_spawn_failed',
    message: `引擎子进程没能起来：${lastLine || `退出码 ${exitCode}`}`,
    detail: `解释器 = ${opts.python}；仓库根 = ${opts.labRoot}`,
    remedy: '检查引擎仓库与依赖（见 RUNTIME.md）；设置「引擎仓库根」指到引擎子树根后重启服务',
    trace: tail.slice(-2000),
  }
}

/**
 * 拉起引擎子进程并盯到就绪（或失败）。**不 await 调用方**：端口与握手不等引擎
 * （窗口先出）—— 调用方拿 `settled` 在就绪那一刻接数据缝。
 */
export function startEngineLink(opts: EngineLinkOptions): EngineLink {
  const handle = new EngineHandle()
  const src = opts.srcRoot
  const lab = opts.labRoot
  let child: ChildProcess | null = null
  let settled = false
  let stderrTail = ''
  // 重启换代：run() 捕获代号，旧程的退出/探测环认得出自己过期，不砸新程的句柄。
  let generation = 0
  let current: Promise<void> = Promise.resolve()
  const hooks: Array<() => void> = []
  // 不摘钩子：每次落定（boot / 重启 / 失败）都回调一遍。接数据缝的调用方（host.ts）
  // 只注册一次；引擎重启换端口后必须再收到回调，才能把 HttpEngineProvider 的基址
  // 换到新址（2026-12-25 真机账：摘钩子使重启后缝停在死端口，视频工具 fetch failed）。
  // 同一程内 resolve/fail 由 settled 守卫只落定一次，故每程至多回调一遍，不会重放。
  const runHooks = (): void => {
    for (const cb of [...hooks]) {
      try { cb() } catch { /* 钩子炸不拖引擎 */ }
    }
  }
  // 同步失败（仓库缺失 / 端口挑不出）的 inert 链接：形状齐备，重启空操作。
  const inertLink = (): EngineLink => ({
    handle,
    getPython: (): string => opts.python,
    get settled(): Promise<void> { return current },
    onSettled(cb: () => void): void { cb() },
    restart: async (): Promise<void> => {},
    stop(): void {},
  })

  const fail = (info: EngineUnavailable, phase: string, text: string): void => {
    if (settled) return
    settled = true
    handle.unavailable = info
    handle.state = STATE_FAILED
    handle.stage(phase, text)
    // 失败进诊断日志环（监控页「日志」面板可见）：码 + 人话一行，明细去 /studio/startup/status 看。
    logLine('error', 'engine', `${info.code}: ${info.message}`)
    runHooks()
  }

  const resolve = (): void => {
    if (settled) return
    settled = true
    handle.state = STATE_READY
    handle.stage('ready', '引擎就绪')
    logLine('info', 'engine', `引擎就绪 · ${String(handle.progress().elapsed_ms)} ms · ${handle.base}`)
    runHooks()
  }

  // 仓库在不在位先判一刀：引擎包目录应为 <仓库根>/src/neolab（与参照实现同码同文案）。
  if (!fs.existsSync(path.join(src, 'neolab')) || !fs.statSync(path.join(src, 'neolab')).isDirectory()) {
    fail({
      code: 'engine_repo_missing',
      message: `引擎仓库不存在：${lab}`,
      detail: `引擎包目录应为 ${src}（设置项「引擎仓库根」/ 环境变量 NEO_ENGINE_LAB）`,
      remedy: '在设置「引擎仓库根」填引擎子树根（其下有 src/neolab；monorepo 开发形态即 <neolab>/engine，'
        + '默认自动探测），保存后重启服务；便携版把 engine/src 放在 exe 同级即可自动认出',
    }, 'repo_missing', '引擎仓库缺失')
    return inertLink()
  }
  if (!opts.enginePort) {
    fail({
      code: 'engine_spawn_failed',
      message: '引擎端口挑不出来（本机端口段全被占用）',
      detail: `探测基准 ${ENGINE_PORT_BASE}..${ENGINE_PORT_BASE + 39}`,
      remedy: '腾出端口段后重启服务，或用 NEO_ENGINE_PORT 显式指定',
    }, 'spawn_failed', '引擎端口不可用')
    return inertLink()
  }

  const run = async (): Promise<void> => {
    const gen = generation
    try {
      // 闲置让卡窗口透传：NEO_YIELD_IDLE_S 显式给才传 --yield-idle-s（引擎侧旋钮校验；
      // 连跑场景调大 = 权重多驻留一会、会话复用省装载；缺省不传 = 引擎缺省 60s）
      const idleS = String(process.env.NEO_YIELD_IDLE_S ?? '').trim()
      const extra = idleS !== '' ? ['--yield-idle-s', idleS] : []
      child = spawn(opts.python, [
        '-m', 'neolab.core.server',
        '--host', '127.0.0.1',
        '--port', String(opts.enginePort),
        '--device', opts.device,
        '--out', opts.outRoot,
        ...extra,
      ], {
        cwd: opts.labRoot,
        env: { ...process.env, PYTHONPATH: src },
        windowsHide: true,
        stdio: ['ignore', 'pipe', 'pipe'],
      })
    } catch (exc) {
      fail({
        code: 'engine_spawn_failed',
        message: `引擎子进程拉不起来：${String(exc)}`,
        detail: `解释器 = ${opts.python}`,
        remedy: '检查设置「引擎解释器」与 PATH 里的 python；见 RUNTIME.md',
      }, 'spawn_failed', '引擎子进程拉不起来')
      return
    }

    child.stderr?.on('data', (chunk: Buffer) => {
      const text = chunk.toString('utf8')
      stderrTail = (stderrTail + text).slice(-8000)
      // 引擎 stderr 逐行进诊断日志环（监控页「日志」面板的数据源之一）。
      // access_log 的 GET 心跳不进环（见 isAccessHeartbeat）—— 否则环被请求流水刷满，
      // 引擎自己的行被挤出去；**仍落盘**（logFileOnly），出事后翻得回请求流水。
      // health 探测本就不进引擎日志（server.py 的 access_log 已排除）。
      for (const line of text.split(/\r?\n/)) {
        if (!line.trim()) continue
        if (isAccessHeartbeat(line)) {
          logFileOnly('info', 'engine', line)
          continue
        }
        logLine(stderrLevel(line), 'engine', line)
      }
    })
    child.stdout?.on('data', () => { /* 服务日志不进面板：stderr 才是诊断口 */ })
    // 解释器根本拉不起来（ENOENT / EACCES 这类）：Node 不在 spawn 处同步抛，
    // 走的是异步 error 事件 —— 不接住就是未处理异常 + 干等到就绪超时。
    child.on('error', (exc) => {
      fail({
        code: 'engine_spawn_failed',
        message: `引擎子进程拉不起来：${String(exc)}`,
        detail: `解释器 = ${opts.python}`,
        remedy: '检查设置「引擎解释器」与 PATH 里的 python；见 RUNTIME.md',
      }, 'spawn_failed', '引擎子进程拉不起来')
    })

    let exited: { code: number | null } | null = null
    const exitPromise = new Promise<{ code: number | null }>((resolveExit) => {
      child?.on('exit', (code) => {
        exited = { code }
        logLine(code === 0 ? 'info' : 'error', 'engine', `引擎子进程退出（code=${code}）`)
        resolveExit({ code })
      })
    })

    handle.stage('probing', '等待引擎就绪')
    const deadline = Date.now() + (opts.readyTimeoutMs ?? READY_TIMEOUT_MS)
    for (;;) {
      if (settled || gen !== generation) return
      // 子进程先走：显式失败，明细带 stderr 尾巴
      const race = await Promise.race([
        exitPromise.then((info) => info),
        new Promise<'alive'>((r) => setTimeout(() => r('alive'), POLL_MS)),
      ])
      if (race !== 'alive') {
        fail(failureFromExit((race as { code: number | null }).code, stderrTail, opts),
          'spawn_failed', '引擎子进程异常退出')
        return
      }
      try {
        const res = await fetch(`${handle.base}/engine/health`, { signal: AbortSignal.timeout(3000) })
        if (res.ok) {
          resolve()
          void exited
          return
        }
      } catch {
        /* 还没 bind 完：继续探 */
      }
      if (Date.now() > deadline) {
        try { child?.kill() } catch { /* 已退 */ }
        fail({
          code: 'engine_start_timeout',
          message: `引擎等待就绪超时（${Math.trunc((opts.readyTimeoutMs ?? READY_TIMEOUT_MS) / 1000)}s）`,
          detail: `地址 = ${handle.base}；解释器 = ${opts.python}`,
          remedy: '看引擎日志（设置 → 关于里的数据根 logs/）；显存被占就先腾卡后重启',
          trace: stderrTail.slice(-2000),
        }, 'start_timeout', '引擎就绪超时')
        return
      }
    }
  }

  handle.stage('spawn', '引擎子进程已拉起')
  handle.base = `http://127.0.0.1:${opts.enginePort}`
  current = run()

  return {
    handle,
    getPython: (): string => opts.python,
    get settled(): Promise<void> { return current },
    onSettled(cb: () => void): void {
      // 已落定（仓库缺失这类同步失败）：立刻回调，boot 接数据缝不漏
      if (handle.state !== STATE_STARTING) { cb(); return }
      hooks.push(cb)
    },
    restart: async (): Promise<void> => {
      try { child?.kill() } catch { /* 已退 */ }
      child = null
      settled = false
      stderrTail = ''
      handle.reset()
      generation += 1
      // 重解析解释器（见 pythonConfigured 注）：setup 装好后的自动重试、用户改设置后的
      // 监控页重启都走这里 —— 不重解析就会拿着 boot 时的旧解释器再炸一次。
      if (opts.pythonConfigured !== undefined) {
        opts.python = resolvePython(opts.pythonConfigured)
      }
      logLine('info', 'engine', '引擎重启请求（监控页入口）')
      const port = await pickEnginePort(opts.enginePort)
      if (!port) {
        fail({
          code: 'engine_spawn_failed',
          message: '引擎端口挑不出来（本机端口段全被占用）',
          detail: `探测基准 ${ENGINE_PORT_BASE}..${ENGINE_PORT_BASE + 39}`,
          remedy: '腾出端口段后重试，或用 NEO_ENGINE_PORT 显式指定',
        }, 'restart_failed', '引擎重启失败')
        return
      }
      opts.enginePort = port
      handle.stage('spawn', '引擎子进程重拉')
      handle.base = `http://127.0.0.1:${port}`
      current = run()
    },
    stop(): void {
      logLine('info', 'engine', '引擎链接停止（服务关闭 / handoff）')
      try {
        child?.kill()
      } catch {
        /* 已退 */
      }
    },
  }
}

/**
 * 引擎 HTTP 数据源：填进 `ctx.studio.engine` 缝的那一枚 ——
 * 模型清单与 manifest 都从子进程的契约口读（引擎契约与 studio 的 /engine/* 同路由）。
 */
export class HttpEngineProvider implements EngineProvider {
  constructor(private readonly base: string) {}

  async models(): Promise<EngineModelEntry[]> {
    const res = await fetch(`${this.base}/engine/models`, { signal: AbortSignal.timeout(15_000) })
    if (!res.ok) {
      throw new Error(`engine models 返回 HTTP ${res.status}`)
    }
    const data = await res.json() as { models?: EngineModelEntry[] }
    return Array.isArray(data.models) ? data.models : []
  }

  async manifest(): Promise<Record<string, unknown> | null> {
    try {
      const res = await fetch(`${this.base}/engine/manifest`, { signal: AbortSignal.timeout(15_000) })
      if (!res.ok) return null
      const data = await res.json()
      return data !== null && typeof data === 'object' && !Array.isArray(data)
        ? data as Record<string, unknown>
        : null
    } catch {
      return null
    }
  }
}