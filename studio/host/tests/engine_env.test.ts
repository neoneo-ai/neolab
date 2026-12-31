import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import {
  engineEnvStatus, runEngineSetup, setSetupRunner, recoverEngineAfterSetup, type SetupRunner,
} from '../src/core/engine_env.ts'
import { resolvePython } from '../src/core/engine_link.ts'
import * as paths from '../src/core/paths.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

/** 慢一拍：让 installing 态可观察（判据要看见装中，不等它秒装完）。 */
const tick = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms))

describe('engine_env（A1 首跑分发：状态机四态 + 失败显式可重试）', () => {
  let env: EnvSnapshot
  let tmp: string

  beforeEach(() => {
    env = snapshotEnv()
    tmp = makeTmpDir('engine-env-')
    process.env.NEO_STUDIO_DATA = tmp
    paths.resetPathCache()
    paths.ensureDirs()
  })

  afterEach(() => {
    setSetupRunner(null)
    restoreEnv(env)
    paths.resetPathCache()
    rmTmp(tmp)
  })

  /** 随包形态判据用：安装目录指到 tmp，随包 runtime/python 由用例按需摆。 */
  function usePackagedInstall(withPython: boolean): void {
    process.env.NEO_STUDIO_INSTALL_DIR = tmp
    paths.resetPathCache()
    if (withPython) {
      const dir = path.join(tmp, 'runtime', 'python')
      fs.mkdirSync(dir, { recursive: true })
      fs.writeFileSync(path.join(dir, 'python.exe'), 'fake', 'utf8')
    }
  }

  /** 引擎根指到 tmp（hermetic：钉版清单由用例摆，不吃开发机的真仓库）。 */
  function useTmpEngineRoot(withConstraints: boolean): string {
    const lab = path.join(tmp, 'engine')
    fs.mkdirSync(lab, { recursive: true })
    if (withConstraints) fs.writeFileSync(path.join(lab, 'gpu-deps.txt'), 'torch>=2.9\n', 'utf8')
    process.env.NEO_ENGINE_LAB = lab
    paths.resetPathCache()
    return lab
  }

  it('missing：无落定标记 = 首跑态，python 落点与随包明账齐备', () => {
    usePackagedInstall(false)
    useTmpEngineRoot(true)
    const status = engineEnvStatus()
    expect(status.state).toBe('missing')
    expect(status.env_root).toBe(paths.engineEnvRoot())
    expect(status.python).toBe(paths.engineEnvPython())
    expect(status.error).toBeNull()
    expect(status.packaged_python_present).toBe(false)
  })

  it('installed：标记 installed 且解释器在盘跑得动 = 装好态（随包明账认得出）', () => {
    usePackagedInstall(true)
    useTmpEngineRoot(true)
    fs.mkdirSync(path.join(paths.engineEnvRoot(), 'Scripts'), { recursive: true })
    // 真跑得动的「解释器」：node.exe 副本（--version 退 0）——文本假件过不了实跑探测。
    fs.copyFileSync(process.execPath, paths.engineEnvPython())
    fs.writeFileSync(paths.engineSetupMarkerPath(), JSON.stringify({
      state: 'installed',
      python: paths.engineEnvPython(),
      base_python: 'C:/fake/python.exe',
      engine_root: paths.engineLabRoot(),
      installed_at: 1735000000000,
      python_version: 'Python 3.12.10',
    }), 'utf8')
    const status = engineEnvStatus()
    expect(status.state).toBe('installed')
    expect(status.python_version).toBe('Python 3.12.10')
    expect(status.installed_at).toBe(1735000000000)
    expect(status.packaged_python_present).toBe(true)
    // 标记 installed 但解释器被删（半破坏）：不认装好，落回 missing。
    fs.rmSync(paths.engineEnvPython())
    expect(engineEnvStatus().state).toBe('missing')
  })

  it('解释器在盘但跑不动 = failed（engine_env_python_broken），重试档可用', () => {
    // 2026-12-31 真机账的判据化：基底文件被清理工具扫走，venv 解释器剩空壳 ——
    // 在盘却跑不动，不能一瞥判装好把用户卡在 engine_spawn_failed 上没有重试入口。
    useTmpEngineRoot(true)
    fs.mkdirSync(path.join(paths.engineEnvRoot(), 'Scripts'), { recursive: true })
    fs.writeFileSync(paths.engineEnvPython(), 'fake', 'utf8')
    fs.writeFileSync(paths.engineSetupMarkerPath(), JSON.stringify({
      state: 'installed',
      python: paths.engineEnvPython(),
      base_python: 'C:/fake/python.exe',
      engine_root: paths.engineLabRoot(),
      installed_at: 1735000000000,
      python_version: 'Python 3.12.10',
    }), 'utf8')
    const status = engineEnvStatus()
    expect(status.state).toBe('failed')
    expect(status.error?.code).toBe('engine_env_python_broken')
    expect(String(status.error?.remedy ?? '')).toContain('setup')
  })

  it('基底升级过旧 venv 错位 = failed（engine_env_version_mismatch）；对上了才认 installed', () => {
    // 2026-12-31 真机账的第二半：NSIS 升级换了随包 runtime（3.12 → 3.13），
    // 旧 venv 的 C 扩展全错位（cp312 轮子跑 3.13 → torch 载不动）—— major.minor 对账。
    const sysDir = path.join(process.env.LOCALAPPDATA ?? '', 'Programs', 'Python', 'Python313')
    const sysPy = path.join(sysDir, 'python.exe')
    if (!fs.existsSync(sysPy)) return // 无系统 Python 的机器（CI Linux）跳过
    useTmpEngineRoot(true)
    fs.mkdirSync(path.join(paths.engineEnvRoot(), 'Scripts'), { recursive: true })
    for (const f of ['python.exe', 'python313.dll', 'python3.dll']) {
      fs.copyFileSync(path.join(sysDir, f), path.join(paths.engineEnvRoot(), 'Scripts', f))
    }
    const cfgPath = path.join(paths.engineEnvRoot(), 'pyvenv.cfg')
    fs.writeFileSync(cfgPath, 'home = C:/base\nversion = 3.12.10\n', 'utf8')
    fs.writeFileSync(paths.engineSetupMarkerPath(), JSON.stringify({
      state: 'installed',
      python: paths.engineEnvPython(),
      base_python: sysPy,
      engine_root: paths.engineLabRoot(),
      installed_at: 1735000000000,
      python_version: 'Python 3.12.10',
    }), 'utf8')
    let status = engineEnvStatus()
    expect(status.state).toBe('failed')
    expect(status.error?.code).toBe('engine_env_version_mismatch')
    // 对账对上（环境记录改成基底实际版本）：认 installed。
    fs.writeFileSync(cfgPath, 'home = C:/base\nversion = 3.13.15\n', 'utf8')
    status = engineEnvStatus()
    expect(status.state).toBe('installed')
  })

  it('failed：标记 failed = 失败态，明细原样上屏（不静默降级）', () => {
    useTmpEngineRoot(true)
    fs.mkdirSync(paths.engineEnvRoot(), { recursive: true })
    fs.writeFileSync(paths.engineSetupMarkerPath(), JSON.stringify({
      state: 'failed',
      python: paths.engineEnvPython(),
      base_python: 'C:/fake/python.exe',
      engine_root: paths.engineLabRoot(),
      failed_at: 1735000000000,
      error: { code: 'engine_import_failed', message: '依赖安装失败（exit=1）', remedy: '重试 setup' },
    }), 'utf8')
    const status = engineEnvStatus()
    expect(status.state).toBe('failed')
    expect(status.error?.code).toBe('engine_import_failed')
    expect(status.error?.remedy).toBe('重试 setup')
  })

  it('installing → installed：装中态可见进度行，装完翻 installed（注入 runner 不拉真 python）', async () => {
    useTmpEngineRoot(true)
    const runner: SetupRunner = async (cmd, args, onLine) => {
      if (args[0] === '--version') { onLine('Python 3.12.10'); return 0 }
      if (args[0] === '-m' && args[1] === 'venv') {
        const target = String(args[2])
        fs.mkdirSync(path.join(target, 'Scripts'), { recursive: true })
        fs.copyFileSync(process.execPath, path.join(target, 'Scripts', 'python.exe'))
        onLine('Creating variables...')
        return 0
      }
      if (args[0] === '-m' && args[1] === 'pip') {
        onLine(`pip running: ${args.slice(2).join(' ')}`)
        await tick(80)
        return 0
      }
      void cmd
      return 0
    }
    setSetupRunner(runner)
    const setup = runEngineSetup({ basePython: path.join(tmp, 'fake-python.exe') })
    // 装中：状态翻 installing；进度行随装推进可见（venv 段先落一行）。
    await tick(20)
    const mid = engineEnvStatus()
    expect(mid.state).toBe('installing')
    expect(mid.lines.length).toBeGreaterThan(0)
    // 装中再发 = 回当前态不叠发。
    const again = await runEngineSetup()
    expect(again.state).toBe('installing')
    const done = await setup
    expect(done.state).toBe('installed')
    // 落定标记在盘：重启后照样认装好（标记 + 解释器在盘两条都认）。
    const marker = JSON.parse(fs.readFileSync(paths.engineSetupMarkerPath(), 'utf8')) as { state: string }
    expect(marker.state).toBe('installed')
    expect(engineEnvStatus().state).toBe('installed')
  })

  it('installing：分段进度如实上账（段序号 / 总数 / pip 明细尾），落定后清空', async () => {
    // pip 管输出口径没有字节级百分比（探针证实）——进度条走分段口径：
    // 段序号如实、detail 捕 pip 明细行、started_at 供 UI 算已用；不假造百分比。
    useTmpEngineRoot(true)
    let releaseTorch!: () => void
    const torchGate = new Promise<void>((resolve) => { releaseTorch = resolve })
    const runner: SetupRunner = async (cmd, args, onLine) => {
      if (args[0] === '--version') { onLine('Python 3.12.10'); return 0 }
      if (args[0] === '-m' && args[1] === 'venv') {
        const target = String(args[2])
        fs.mkdirSync(path.join(target, 'Scripts'), { recursive: true })
        fs.copyFileSync(process.execPath, path.join(target, 'Scripts', 'python.exe'))
        return 0
      }
      if (args[0] === '-m' && args[1] === 'pip') {
        if (args.includes('torch')) {
          onLine('Downloading torch-2.9.1+cu132-cp313-cp313-win_amd64.whl (2.5 GB)')
          await torchGate
          return 0
        }
        onLine('Installing collected packages: neolab')
        return 0
      }
      void cmd
      return 0
    }
    setSetupRunner(runner)
    const setup = runEngineSetup({ basePython: path.join(tmp, 'fake-python.exe') })
    await tick(30)
    const mid = engineEnvStatus()
    expect(mid.state).toBe('installing')
    expect(mid.progress?.stage).toBe('torch')
    expect(mid.progress?.index).toBe(2)
    expect(mid.progress?.total).toBe(5)
    expect(mid.progress?.started_at).toBeGreaterThan(0)
    expect(mid.progress?.detail).toContain('torch')
    releaseTorch()
    const done = await setup
    expect(done.state).toBe('installed')
    expect(done.progress).toBeNull()
  })

  it('失败重试：venv 建不成 = 显式 engine_env_venv_failed；再发清掉半成品重装成 installed', async () => {
    useTmpEngineRoot(true)
    const failing: SetupRunner = async (_cmd, args, onLine) => {
      if (args[0] === '--version') { onLine('Python 3.12.10'); return 0 }
      return 1
    }
    setSetupRunner(failing)
    const first = await runEngineSetup({ basePython: path.join(tmp, 'fake-python.exe') })
    expect(first.state).toBe('failed')
    expect(first.error?.code).toBe('engine_env_venv_failed')
    // 半成品留在盘上（标记 failed）：重试清掉重装，旧账不留。
    fs.mkdirSync(paths.engineEnvRoot(), { recursive: true })
    fs.writeFileSync(path.join(paths.engineEnvRoot(), 'half-built.txt'), 'x', 'utf8')
    const ok: SetupRunner = async (_cmd, args, onLine) => {
      if (args[0] === '--version') { onLine('Python 3.12.10'); return 0 }
      if (args[0] === '-m' && args[1] === 'venv') {
        const target = String(args[2])
        fs.mkdirSync(path.join(target, 'Scripts'), { recursive: true })
        fs.copyFileSync(process.execPath, path.join(target, 'Scripts', 'python.exe'))
        return 0
      }
      return 0
    }
    setSetupRunner(ok)
    const second = await runEngineSetup({ basePython: path.join(tmp, 'fake-python.exe') })
    expect(second.state).toBe('installed')
    expect(fs.existsSync(path.join(paths.engineEnvRoot(), 'half-built.txt'))).toBe(false)
  })

  it('缺基底解释器：候选全过不了能力闸 = 显式 engine_env_python_missing', async () => {
    usePackagedInstall(false)
    useTmpEngineRoot(true)
    // override 指向不在盘的一枚：--version 拉不起来（注入 runner 直接回 -1）= 显式失败。
    setSetupRunner(async () => -1)
    const status = await runEngineSetup({ basePython: path.join(tmp, 'nope-python.exe') })
    expect(status.state).toBe('failed')
    expect(status.error?.code).toBe('engine_env_python_missing')
  })

  it('recoverEngineAfterSetup：failed 引擎自动重试一发；ready / starting 不打扰；无链接不管', () => {
    let restarted = 0
    const mkLink = (state: string) => ({
      handle: { state },
      settled: Promise.resolve(),
      onSettled: (_cb: () => void) => { /* noop */ },
      restart: async () => { restarted += 1 },
      stop: () => { /* noop */ },
    })
    expect(recoverEngineAfterSetup(null)).toBe(false)
    expect(recoverEngineAfterSetup(mkLink('ready') as never)).toBe(false)
    expect(recoverEngineAfterSetup(mkLink('starting') as never)).toBe(false)
    expect(recoverEngineAfterSetup(mkLink('failed') as never)).toBe(true)
    expect(restarted).toBe(1)
  })

  it('resolvePython：engine-env 自动探测档插在设置键之后、仓库 .venv 之前', () => {
    useTmpEngineRoot(true)
    // 无 engine-env：落回既有链（本机 .venv 或 PATH），不点 engine-env。
    const before = resolvePython('')
    expect(before.length).toBeGreaterThan(0)
    expect(before).not.toBe(paths.engineEnvPython())
    // engine-env 解释器在盘：自动探测档命中（设置键空时优先于 .venv）。
    fs.mkdirSync(path.join(paths.engineEnvRoot(), 'Scripts'), { recursive: true })
    fs.writeFileSync(paths.engineEnvPython(), 'fake', 'utf8')
    expect(resolvePython('')).toBe(paths.engineEnvPython())
    // 设置键仍然压过自动探测（链序不变：env > 设置键 > 自动探测）。
    const pinned = path.join(tmp, 'pinned-python.exe')
    fs.writeFileSync(pinned, 'fake', 'utf8')
    expect(resolvePython(pinned)).toBe(pinned)
    // 环境变量最高优先。
    process.env.NEO_STUDIO_PYTHON = pinned
    expect(resolvePython('')).toBe(pinned)
  })
})