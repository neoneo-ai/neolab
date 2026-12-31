/**
 * 首跑引擎环境 setup（A1 分发口径）：用随包 Python 运行时在 `<数据根>/engine-env` 建 venv，
 * 按钉版清单装引擎依赖（torch 走 CUDA 通道，与 scripts/setup_venv.ps1 同配方；~3GB 下载）。
 *
 * 状态机四态（宿主测试判据面）：
 *   missing    —— 没有落定标记（首跑 / 半成品）；setup 可装。
 *   installing —— 装中（内存态；重启即回 missing，半成品下一发清掉重装）。
 *   installed  —— 标记 installed 且解释器在盘；resolvePython 自动探测档命中它。
 *   failed     —— 标记 failed，明细带失败码（显式可重试，不静默降级）。
 *
 * 失败码（显式，沿 engine_import_failed / engine_repo_missing 纪律）：
 *   engine_env_python_missing     —— 候选基底解释器一个都过不了 ≥3.10 能力闸。
 *   engine_env_venv_failed        —— venv 建不成或解释器没落出来。
 *   engine_env_constraints_missing —— 钉版清单两处候选都不在。
 *   engine_import_failed          —— 依赖安装失败（复用既有码，remedy 指回 setup 重试）。
 *
 * 不写设置键：resolvePython 加自动探测档（engine-env > 仓库 .venv），装完即命中。
 */
import fs from 'node:fs'
import path from 'node:path'
import { spawn, spawnSync } from 'node:child_process'
import * as paths from './paths.ts'
import { logLine } from './diag_log.ts'
import { STATE_FAILED, type EngineLink } from './engine_link.ts'

export type EngineEnvState = 'missing' | 'installing' | 'installed' | 'failed'

export interface EngineEnvError {
  code: string
  message: string
  detail?: string
  remedy?: string
  trace?: string
}

/** 装中进度（只有 installing 态有）：分段口径 —— pip 管输出口径没有字节级百分比
 * （2026-12-31 探针证实：管输只有 `Downloading X (Y)` 干净行），不假造百分比，
 * 段序号如实报，pip 明细尾（detail）供 UI 显示当下在干什么。 */
export interface EngineEnvProgress {
  /** 当前段 id（语言中立；UI 查表翻人话）。 */
  stage: string
  /** 当前段 0 起序号。 */
  index: number
  /** 总段数。 */
  total: number
  /** 装 started_at（毫秒时刻；UI 算已用时长）。 */
  started_at: number
  /** pip 明细尾（Downloading / Using cached / Installing collected packages 等；空 = 还没捕到）。 */
  detail: string
}

export interface EngineEnvStatus {
  state: EngineEnvState
  env_root: string
  /** 引擎环境解释器（resolvePython 自动探测档的落点）。 */
  python: string
  /** 实际使用的基底解释器（装完才有；没装为空）。 */
  base_python: string
  engine_root: string
  installed_at: number | null
  python_version: string
  /** 随包运行时在不在（UI 明账：不在 = 装不了，remedy 指回打包 / 设置键）。 */
  packaged_python: string
  packaged_python_present: boolean
  error: EngineEnvError | null
  /** 装中进度尾（内存态；落定后清空）。 */
  lines: string[]
  /** 装中分段进度（内存态；非 installing 态为 null）。 */
  progress: EngineEnvProgress | null
}

/** 装发五段（顺序即代码顺序；UI 进度条按这五段报，段名 UI 查表翻）。 */
const SETUP_STAGES = ['base', 'venv', 'torch', 'deps', 'finalize'] as const

export interface SetupOptions {
  /** 判据注入：跳过候选链直接用这一枚基底（能力闸照走 runner）。 */
  basePython?: string
}

/** 判据注入缝：测试不拉真 python —— (cmd, args, onLine) => 退出码。null = 还原真 spawn。 */
export type SetupRunner = (cmd: string, args: string[], onLine: (line: string) => void) => Promise<number>
let runnerOverride: SetupRunner | null = null

export function setSetupRunner(next: SetupRunner | null): void {
  runnerOverride = next
}

/** 解释器实跑探测（缓存按 path+mtime）：标记 installed 不等于能用 —— 基底文件被清掉
 *  （2026-12-31 真机账：runtime 顶层件被清理工具扫走，venv 只剩空壳）时解释器在盘却跑不动，
 *  一瞥判「装好」会把用户卡在 engine_spawn_failed 上没有重试入口。跑不动 = failed，
 *  UI 给 setup 重试档；setup 的基底候选链会换一枚可用的 Python 重建。
 *  返回 { ok, version }：version 供对账（见下）。 */
let probeCache: { path: string; mtimeMs: number; ok: boolean; version: string } | null = null

export function probeInterpreter(python: string): { ok: boolean; version: string } {
  let st: fs.Stats
  try {
    st = fs.statSync(python)
  } catch {
    return { ok: false, version: '' }
  }
  if (probeCache !== null && probeCache.path === python && probeCache.mtimeMs === st.mtimeMs) {
    return { ok: probeCache.ok, version: probeCache.version }
  }
  let ok = false
  let version = ''
  try {
    const res = spawnSync(python, ['--version'], { windowsHide: true, timeout: 10_000, encoding: 'utf8' })
    ok = res.status === 0 && res.error === undefined
    const match = /Python (\d+\.\d+)/.exec(String(res.stdout ?? '') + String(res.stderr ?? ''))
    if (match) version = match[1]
  } catch {
    ok = false
  }
  probeCache = { path: python, mtimeMs: st.mtimeMs, ok, version }
  return { ok, version }
}

/** pyvenv.cfg 的 version（建 venv 时的基底版本）：读不到回空串（不做对账）。 */
function pyvenvCfgVersion(envRoot: string): string {
  try {
    const raw = fs.readFileSync(path.join(envRoot, 'pyvenv.cfg'), 'utf8')
    const match = /version\s*=\s*(\d+\.\d+)/.exec(raw)
    return match ? match[1] : ''
  } catch {
    return ''
  }
}

/** torch 的 CUDA 通道（与 scripts/setup_venv.ps1 -Cuda 缺省同档；改档随引擎 RUNTIME 口径走）。 */
export const TORCH_CUDA_CHANNEL = 'cu132'

const LINE_RING = 200

let installing = false
let installLines: string[] = []
let installProgress: EngineEnvProgress | null = null
let installStartedAt = 0

/** pip 明细行口径：Downloading / Using cached 带包名与大小，Installing / Successfully installed
 *  是安装段里程碑 —— 这四类上屏当 detail（原样 trim，界面自己截断），其余行只进尾 ring。 */
const PIP_DETAIL = /^\s*(Downloading|Using cached|Installing collected packages|Successfully installed)/

function pushLine(line: string): void {
  installLines.push(line)
  if (installLines.length > LINE_RING) installLines.splice(0, installLines.length - LINE_RING)
  if (installProgress !== null && PIP_DETAIL.test(line)) {
    installProgress = { ...installProgress, detail: line.trim() }
  }
}

/** 段边界落账：UI 进度条吃这一发（段序号如实，不插值假百分比）。 */
function setStage(stage: (typeof SETUP_STAGES)[number]): void {
  installProgress = {
    stage,
    index: SETUP_STAGES.indexOf(stage),
    total: SETUP_STAGES.length,
    started_at: installStartedAt,
    detail: '',
  }
}

function runCmd(cmd: string, args: string[], onLine: (line: string) => void): Promise<number> {
  if (runnerOverride) return runnerOverride(cmd, args, onLine)
  return new Promise((resolve) => {
    let child: ReturnType<typeof spawn>
    try {
      child = spawn(cmd, args, { windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] })
    } catch {
      resolve(-1)
      return
    }
    const feed = (chunk: Buffer): void => {
      for (const line of chunk.toString('utf8').split(/\r?\n/)) {
        if (line.trim()) onLine(line)
      }
    }
    child.stdout?.on('data', feed)
    child.stderr?.on('data', feed)
    child.on('error', () => resolve(-1))
    child.on('exit', (code) => resolve(code ?? -1))
  })
}

function readMarker(): Record<string, unknown> | null {
  const p = paths.engineSetupMarkerPath()
  try {
    if (!fs.existsSync(p)) return null
    const data: unknown = JSON.parse(fs.readFileSync(p, 'utf8'))
    return data !== null && typeof data === 'object' && !Array.isArray(data)
      ? (data as Record<string, unknown>)
      : null
  } catch {
    return null
  }
}

function writeMarker(payload: Record<string, unknown>): void {
  const p = paths.engineSetupMarkerPath()
  fs.mkdirSync(path.dirname(p), { recursive: true })
  fs.writeFileSync(p, JSON.stringify(payload, null, 2), 'utf8')
}

function setupError(code: string, message: string, extra: Partial<EngineEnvError> = {}): EngineEnvError {
  return { code, message, ...extra }
}

/** 纯评估：标记 + 在盘检查 → 状态。装中态以内存守卫为准（重启即回 missing）。 */
export function engineEnvStatus(): EngineEnvStatus {
  const envRoot = paths.engineEnvRoot()
  const python = paths.engineEnvPython()
  const packaged = paths.packagedPythonExe()
  const base: EngineEnvStatus = {
    state: 'missing',
    env_root: envRoot,
    python,
    base_python: '',
    engine_root: paths.engineLabRoot(),
    installed_at: null,
    python_version: '',
    packaged_python: packaged,
    packaged_python_present: fs.existsSync(packaged),
    error: null,
    lines: [],
    progress: null,
  }
  if (installing) {
    return { ...base, state: 'installing', lines: [...installLines], progress: installProgress ? { ...installProgress } : null }
  }
  const marker = readMarker()
  if (!marker) return base
  const markerState = String(marker.state ?? '')
  if (markerState === 'failed') {
    const err = marker.error
    return {
      ...base,
      state: 'failed',
      base_python: String(marker.base_python ?? ''),
      error: err !== null && typeof err === 'object' ? (err as EngineEnvError) : setupError('engine_env_setup_failed', 'setup 失败但明细缺失'),
    }
  }
  if (markerState === 'installed' && fs.existsSync(python) && fs.statSync(python).isFile()) {
    // 标记 installed 还要解释器真跑得动（探测缓存）：跑不动 = failed，UI 给重试档。
    const probe = probeInterpreter(python)
    if (!probe.ok) {
      return {
        ...base,
        state: 'failed',
        base_python: String(marker.base_python ?? ''),
        error: setupError('engine_env_python_broken', '引擎解释器在盘但跑不动（基底文件可能已被清理）', {
          detail: `解释器 = ${python}`,
          remedy: '重跑 setup 重建引擎环境：基底候选链会换一枚可用的 Python（随包 runtime 坏就用系统 Python）',
        }),
      }
    }
    // 版本对账：基底被升级过（如 NSIS 升级换了随包 runtime），旧 venv 的 C 扩展全错位
    // （cp312 轮子跑在 3.13 上 → torch 载不动）—— major.minor 对不上 = failed，setup 重建。
    const cfgVersion = pyvenvCfgVersion(paths.engineEnvRoot())
    if (cfgVersion !== '' && probe.version !== '' && cfgVersion !== probe.version) {
      return {
        ...base,
        state: 'failed',
        base_python: String(marker.base_python ?? ''),
        error: setupError('engine_env_version_mismatch', '引擎环境与基底版本错位（基底升级过，旧环境的扩展载不动）', {
          detail: `环境记录 = ${cfgVersion}；基底实际 = ${probe.version}`,
          remedy: '重跑 setup 重建引擎环境（按当前基底版本重装依赖）',
        }),
      }
    }
    return {
      ...base,
      state: 'installed',
      base_python: String(marker.base_python ?? ''),
      installed_at: Number(marker.installed_at ?? 0) || null,
      python_version: String(marker.python_version ?? ''),
    }
  }
  // 标记 installed 但解释器不在盘（半破坏）：不认装好，落回 missing（setup 清掉重装）。
  return base
}

/** 候选基底链（与 resolvePython 同风格，只加不改序）：随包 runtime/python → 仓库 .venv → PATH。
 *  能力闸 = 实跑 --version 且 ≥3.10；过不了换下一枚，全过不了 = 显式失败。 */
async function pickBasePython(override?: string): Promise<{ python: string; version: string } | null> {
  const candidates: string[] = override
    ? [override]
    : [
        paths.packagedPythonExe(),
        path.resolve(paths.installRoot(), '..', '.venv', 'Scripts', 'python.exe'),
        process.platform === 'win32' ? 'python.exe' : 'python3',
      ]
  for (const candidate of candidates) {
    if (!override && !fs.existsSync(candidate)) continue
    let version = ''
    const code = await runCmd(candidate, ['--version'], (line) => { version = version || line })
    if (code !== 0) continue
    const match = /Python (\d+)\.(\d+)/.exec(version)
    if (!match) continue
    const major = Number(match[1])
    const minor = Number(match[2])
    if (major > 3 || (major === 3 && minor >= 10)) return { python: candidate, version: version.trim() }
  }
  return null
}

/** 装一发（幂等守卫：装中再发 = 直接回当前态）。成功落 installed 标记；失败落 failed 标记（明细在盘）。 */
export async function runEngineSetup(opts: SetupOptions = {}): Promise<EngineEnvStatus> {
  if (installing) return engineEnvStatus()
  installing = true
  installLines = []
  installStartedAt = Date.now()
  setStage('base')
  try {
    const base = await pickBasePython(opts.basePython)
    if (!base) {
      throw setupError('engine_env_python_missing', '找不到能建 venv 的 Python（≥3.10）', {
        detail: `候选 = 随包 ${paths.packagedPythonExe()} / 仓库 .venv / PATH`,
        remedy: '打包形态应随包 runtime/python；开发机跑 scripts/setup_venv.ps1 或设置「引擎解释器」钉一枚',
      })
    }
    logLine('info', 'engine', `engine-env setup: base=${base.python} (${base.version})`)
    setStage('venv')
    // 半成品清理（重试语义）：标记不是 installed 就清掉重装，不留半旧账。
    const marker = readMarker()
    if (fs.existsSync(paths.engineEnvRoot()) && String(marker?.state ?? '') !== 'installed') {
      fs.rmSync(paths.engineEnvRoot(), { recursive: true, force: true })
    }
    // 建 venv。
    const venvCode = await runCmd(base.python, ['-m', 'venv', paths.engineEnvRoot()], pushLine)
    if (venvCode !== 0 || !fs.existsSync(paths.engineEnvPython())) {
      throw setupError('engine_env_venv_failed', `venv 创建失败（exit=${venvCode}）`, {
        detail: `基底 = ${base.python}；目标 = ${paths.engineEnvRoot()}`,
        remedy: '重试 setup；基底解释器损坏就换一枚（设置「引擎解释器」或补随包 runtime/python）',
      })
    }
    // 钉版清单：随包优先，开发形态回落仓库 constraints（都没有 = 显式失败）。
    const constraints = paths.engineConstraintsCandidates().find((p) => fs.existsSync(p) && fs.statSync(p).isFile())
    if (!constraints) {
      throw setupError('engine_env_constraints_missing', 'GPU 依赖钉版清单不在（gpu-deps.txt）', {
        detail: `候选 = ${paths.engineConstraintsCandidates().join(' / ')}`,
        remedy: '随包形态检查 <引擎根>/gpu-deps.txt；开发形态检查仓库 constraints/gpu-deps.txt',
      })
    }
    setStage('torch')
    // torch 走 CUDA 通道（与 setup_venv.ps1 同配方：先 torch 后 engine[gpu]）。
    const torchCode = await runCmd(
      paths.engineEnvPython(),
      ['-m', 'pip', 'install', '--disable-pip-version-check', '--progress-bar', 'off',
        'torch', '--index-url', `https://download.pytorch.org/whl/${TORCH_CUDA_CHANNEL}`],
      pushLine,
    )
    if (torchCode !== 0) {
      throw setupError('engine_import_failed', `torch 安装失败（exit=${torchCode}）`, {
        detail: `通道 = https://download.pytorch.org/whl/${TORCH_CUDA_CHANNEL}`,
        remedy: '网络中断 / 超时就重试 setup（半成品会清掉重装）；代理或防火墙挡了 pytorch.org 就先放行',
      })
    }
    setStage('deps')
    const depsCode = await runCmd(
      paths.engineEnvPython(),
      ['-m', 'pip', 'install', '--disable-pip-version-check', '--progress-bar', 'off',
        '-c', constraints, '-e', `${paths.engineLabRoot()}[gpu]`],
      pushLine,
    )
    if (depsCode !== 0) {
      throw setupError('engine_import_failed', `引擎依赖安装失败（exit=${depsCode}）`, {
        detail: `清单 = ${constraints}；目标 = ${paths.engineLabRoot()}[gpu]`,
        remedy: '重试 setup；逐条报错看安装输出尾行（本面板 / 数据根 logs）',
      })
    }
    setStage('finalize')
    writeMarker({
      state: 'installed',
      python: paths.engineEnvPython(),
      base_python: base.python,
      engine_root: paths.engineLabRoot(),
      installed_at: Date.now(),
      python_version: base.version,
    })
    logLine('info', 'engine', `engine-env setup done: ${paths.engineEnvPython()}`)
  } catch (exc) {
    const err = exc && typeof exc === 'object' && 'code' in (exc as object)
      ? (exc as EngineEnvError)
      : setupError('engine_env_setup_failed', String(exc))
    writeMarker({
      state: 'failed',
      python: paths.engineEnvPython(),
      base_python: opts.basePython ?? '',
      engine_root: paths.engineLabRoot(),
      failed_at: Date.now(),
      error: err,
    })
    logLine('error', 'engine', `engine-env setup failed: ${err.code} · ${err.message}`)
  } finally {
    installing = false
    installLines = []
    installProgress = null
  }
  return engineEnvStatus()
}

/** setup 落定 installed 后的引擎恢复（用户点完安装不必重启应用）：
 *  resolvePython 的自动探测档在新进程上命中 engine-env，重启一发即接上新环境。
 *  引擎已 ready / starting = 不打扰；failed = 重启；无链接（没拉起过）= 不管。
 *  返回是否触发了重启（判据面）。 */
export function recoverEngineAfterSetup(link: EngineLink | null): boolean {
  if (link === null) return false
  if (link.handle.state !== STATE_FAILED) return false
  logLine('info', 'engine', 'engine-env installed: restarting engine onto the new environment')
  void link.restart()
  return true
}