import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import { createServer, type Server } from 'node:http'
import type { AddressInfo } from 'node:net'
import { fileURLToPath } from 'node:url'
import {
  EngineHandle, HttpEngineProvider, STATE_FAILED, STATE_READY, STATE_STARTING,
  failureFromExit, isAccessHeartbeat, pickEnginePort, resolvePython, startEngineLink, stderrLevel,
} from '../src/core/engine_link.ts'
import { gateBlocked } from '../src/core/engine_forward.ts'
import * as paths from '../src/core/paths.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

describe('engine_link（参照实现 engine_link.py 的 Node 形态：引擎 HTTP 子进程）', () => {
  let env: EnvSnapshot
  let tmp: string

  beforeEach(() => {
    env = snapshotEnv()
    tmp = makeTmpDir('engine-')
    process.env.NEO_STUDIO_DATA = tmp
    paths.resetPathCache()
    paths.ensureDirs()
  })

  afterEach(() => {
    restoreEnv(env)
    paths.resetPathCache()
    rmTmp(tmp)
  })

  it('EngineHandle：三态 + 逐段计时 + progress 形状（与参照实现同键）', () => {
    const handle = new EngineHandle()
    expect(handle.state).toBe(STATE_STARTING)
    expect(handle.starting).toBe(true)
    expect(handle.ready).toBe(false)
    handle.stage('spawn', '引擎子进程已拉起')
    const progress = handle.progress()
    expect(Object.keys(progress)).toEqual(['state', 'engine_ready', 'elapsed_ms', 'stage', 'stages', 'engine_unavailable'])
    expect(progress.state).toBe('starting')
    expect(progress.engine_ready).toBe(false)
    expect(progress.stage).toBe('引擎子进程已拉起')
    expect(progress.stages).toHaveLength(1)
    expect((progress.stages as Array<{ ms: number }>)[0].ms).toBeGreaterThanOrEqual(0)
    expect(progress.engine_unavailable).toBeNull()
  })

  it('gateBlocked：无句柄 = engine_unavailable；starting = engine_starting + 当前段；ready = 放行', () => {
    // 无句柄（自检直建形态）
    expect(gateBlocked(null)).toEqual({ code: 'engine_unavailable', message: '引擎未初始化' })

    // 装配中
    const starting = new EngineHandle()
    starting.stage('probing', '等待引擎就绪')
    expect(gateBlocked(starting)).toEqual({ code: 'engine_starting', message: '引擎启动中 · 等待引擎就绪' })

    // 就绪
    starting.state = STATE_READY
    expect(gateBlocked(starting)).toBeNull()

    // 失败：明细原样上屏
    const failed = new EngineHandle()
    failed.state = STATE_FAILED
    failed.unavailable = { code: 'engine_repo_missing', message: '引擎仓库不存在：X' }
    expect(gateBlocked(failed)).toEqual({ code: 'engine_repo_missing', message: '引擎仓库不存在：X' })
  })

  it('resolvePython：设置键 > 仓库 .venv > PATH', () => {
    const fake = path.join(tmp, 'python.exe')
    fs.writeFileSync(fake, 'x', 'utf8')
    expect(resolvePython(fake)).toBe(fake)
    // 设置键指到不存在的文件：落 .venv 或 PATH（不炸）
    const resolved = resolvePython(path.join(tmp, 'nope.exe'))
    expect(typeof resolved).toBe('string')
    expect(resolved.length).toBeGreaterThan(0)
  })

  it('startEngineLink：restart 重解析解释器——中途换环境（setup 装好 / 改设置）重试用新值', async () => {
    // 判据读 getPython：boot 钉 pinned，中途 env 换档（等价于用户改设置 / setup 装好后
    // 链命中新档），重启后生效值必须是新档 —— 不重解析就会拿着 boot 时的旧解释器再炸一次。
    const pinned = path.join(tmp, 'pinned.exe')
    fs.writeFileSync(pinned, 'x', 'utf8')
    const fakeB = path.join(tmp, 'fakeB.exe')
    fs.writeFileSync(fakeB, 'x', 'utf8')
    const src = path.join(tmp, 'engine-src')
    fs.mkdirSync(path.join(src, 'neolab'), { recursive: true })
    const link = startEngineLink({
      device: 'cpu', enginePort: 19997, outRoot: tmp,
      python: resolvePython(pinned),
      pythonConfigured: pinned,
      srcRoot: src, labRoot: tmp,
    })
    expect(link.getPython()).toBe(pinned)
    process.env.NEO_STUDIO_PYTHON = fakeB
    await link.restart()
    expect(link.getPython()).toBe(fakeB)
    link.stop()
  })

  it('startEngineLink：仓库缺失 → 立即 engine_repo_missing（码与文案同参照实现）', async () => {
    const link = startEngineLink({
      device: 'cuda',
      enginePort: 19999,
      outRoot: paths.outRoot(),
      python: resolvePython(''),
      srcRoot: path.join(tmp, 'no-engine-src'),
      labRoot: path.join(tmp, 'no-lab'),
    })
    await link.settled
    expect(link.handle.state).toBe(STATE_FAILED)
    expect(link.handle.unavailable?.code).toBe('engine_repo_missing')
    expect(link.handle.unavailable?.message).toContain('引擎仓库不存在')
    expect(link.handle.unavailable?.remedy).toContain('src/neolab')
    expect(link.handle.stages[0]).toMatchObject({ phase: 'repo_missing', text: '引擎仓库缺失' })
  })

  it('startEngineLink：解释器拉不起来 → engine_spawn_failed（显式，不猜）', async () => {
    // 造一棵「像样」的引擎树（src/neolab 在位），解释器指到不存在的文件
    const src = path.join(tmp, 'engine-src')
    fs.mkdirSync(path.join(src, 'neolab'), { recursive: true })
    const link = startEngineLink({
      device: 'cuda',
      enginePort: 19998,
      outRoot: paths.outRoot(),
      python: path.join(tmp, 'definitely-not-python.exe'),
      srcRoot: src,
      labRoot: path.join(tmp, 'lab'),
    })
    await link.settled
    expect(link.handle.state).toBe(STATE_FAILED)
    expect(link.handle.unavailable?.code).toBe('engine_spawn_failed')
    expect(link.handle.unavailable?.message).toContain('引擎子进程')
  })

  it('failureFromExit：stderr 特征 → 参照实现的两枚失败码；翻不出落 spawn_failed', () => {
    const opts = {
      device: 'cuda', enginePort: 1, outRoot: paths.outRoot(),
      python: 'py', srcRoot: 'src', labRoot: 'lab',
    }
    const importFail = failureFromExit(3, 'ModuleNotFoundError: No module named "torch"', opts)
    expect(importFail.code).toBe('engine_import_failed')
    expect(importFail.message).toContain('ModuleNotFoundError')
    expect(importFail.remedy).toContain('pip install -e')

    const initFail = failureFromExit(1, 'RuntimeError: CUDA out of memory', opts)
    expect(initFail.code).toBe('engine_init_failed')
    expect(initFail.detail).toContain('模型根')

    const spawnFail = failureFromExit(1, 'some unknown crash', opts)
    expect(spawnFail.code).toBe('engine_spawn_failed')
    expect(spawnFail.message).toContain('some unknown crash')
  })

  it('isAccessHeartbeat：GET 2xx 是心跳（不进环），POST / 非 2xx / 引擎自己的行照旧进', () => {
    // 心跳：前端轮询刷爆环的那一类
    expect(isAccessHeartbeat('[neolab] http GET /engine/jobs/726fa9b3 status=200 0.1ms')).toBe(true)
    expect(isAccessHeartbeat('[neolab] http GET /engine/manifest status=200 5.2ms')).toBe(true)
    expect(isAccessHeartbeat('  [neolab] http GET /engine/health status=204 0.0ms  ')).toBe(true)
    // 非 2xx 仍进环（错误要看得见）
    expect(isAccessHeartbeat('[neolab] http GET /engine/jobs/x status=500 1.0ms')).toBe(false)
    expect(isAccessHeartbeat('[neolab] http GET /engine/jobs/x status=404 0.2ms')).toBe(false)
    // POST 是动作（提交 / 取消），进环
    expect(isAccessHeartbeat('[neolab] http POST /engine/video/generate status=201 3.1ms')).toBe(false)
    // 引擎自己的诊断行（阶段 / 策略 / 让卡 / 告警）一律进环
    expect(isAccessHeartbeat('[neolab] job=726fa9b3 stage=dit_load seconds=20.378')).toBe(false)
    expect(isAccessHeartbeat('[neolab] yield reason=idle freed_mib=3380 recovered=true')).toBe(false)
    expect(isAccessHeartbeat('[neolab] strategy=residency role=dit mode=cpu')).toBe(false)
  })

  it('stderrLevel：溢页明账 [spill] 行落警告档，普通诊断行 info', () => {
    expect(stderrLevel('[spill] job=a953a02c peak_mib=31432 card_mib=24576 wddm_spill=true')).toBe('warn')
    expect(stderrLevel('[neolab] job=x stage=dit_load seconds=20.378')).toBe('info')
    expect(stderrLevel('CUDA error: out of memory')).toBe('error')
  })

  it('startEngineLink：仓库缺失同步失败 → inert 链接（onSettled 立即回调、重启空操作不炸）', async () => {
    const link = startEngineLink({
      device: 'cuda', enginePort: 18866, outRoot: tmp, python: 'python.exe',
      srcRoot: path.join(tmp, 'no-src'), labRoot: tmp,
    })
    expect(link.handle.state).toBe(STATE_FAILED)
    let fired = 0
    link.onSettled(() => { fired += 1 })
    expect(fired).toBe(1) // 已落定的链接：接数据缝的回调不能漏
    await link.restart()
    expect(link.handle.state).toBe(STATE_FAILED)
  })

  it('HttpEngineProvider：契约口读清单与 manifest（假引擎真跑）', async () => {
    const server: Server = createServer((req, res) => {
      res.writeHead(200, { 'content-type': 'application/json' })
      if (String(req.url).endsWith('/engine/models')) {
        res.end(JSON.stringify({ models: [{ path: 'F:/models/a.safetensors', name: 'a', role: 'dit', engine_family: 'qwen21' }] }))
        return
      }
      res.end(JSON.stringify({ version: '1.2.3', families: { qwen21: {} } }))
    })
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve))
    const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`
    try {
      const provider = new HttpEngineProvider(base)
      const models = await provider.models()
      expect(models).toHaveLength(1)
      expect(models[0].engine_family).toBe('qwen21')
      const manifest = await provider.manifest()
      expect(manifest).toMatchObject({ version: '1.2.3' })
      // manifest 读不动给 null（显式，不装）
      const dead = new HttpEngineProvider('http://127.0.0.1:1')
      expect(await dead.manifest()).toBeNull()
    } finally {
      await new Promise<void>((resolve) => { server.closeAllConnections?.(); server.close(() => resolve()) })
    }
  })

  it('onSettled 回调不摘钩子：引擎重启再落定时回调再放一遍（接数据缝换到新址）', async () => {
    // 2026-12-25 真机账：runHooks 摘钩子（splice）使重启后接数据缝的回调只剩 boot 那一发，
    // host.ts 的 HttpEngineProvider 停在死端口 —— 视频工具 fetch failed。这里用假引擎
    // （neolab.core.server 起 HTTP 服务应答 /engine/health，免 torch / GPU）钉住：
    // 注册一次、boot 落定放一遍、重启再落定再放一遍，且缝落在活的引擎地址上。
    const src = path.join(tmp, 'fake-src')
    fs.mkdirSync(path.join(src, 'neolab', 'core'), { recursive: true })
    fs.writeFileSync(path.join(src, 'neolab', '__init__.py'), '')
    fs.writeFileSync(path.join(src, 'neolab', 'core', '__init__.py'), '')
    fs.writeFileSync(path.join(src, 'neolab', 'core', 'server.py'), [
      'import argparse, http.server',
      'p = argparse.ArgumentParser()',
      'p.add_argument("--host"); p.add_argument("--port", type=int)',
      'p.add_argument("--device"); p.add_argument("--out")',
      'p.add_argument("--yield-idle-s", type=float)',
      'a = p.parse_args()',
      'class H(http.server.BaseHTTPRequestHandler):',
      '    def do_GET(self):',
      '        b = b\'{"ok": true, "device": "cpu", "cuda": false}\'',
      '        self.send_response(200); self.send_header("Content-Type", "application/json")',
      '        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)',
      '    def log_message(self, *x): pass',
      'http.server.ThreadingHTTPServer((a.host, a.port), H).serve_forever()',
    ].join('\n'))
    const here = path.dirname(fileURLToPath(import.meta.url))
    const repoRoot = path.resolve(here, '..', '..', '..')
    const venv = process.platform === 'win32'
      ? path.join(repoRoot, '.venv', 'Scripts', 'python.exe')
      : path.join(repoRoot, '.venv', 'bin', 'python')
    const python = fs.existsSync(venv) ? venv : 'python.exe'
    const port = await pickEnginePort(0)
    const link = startEngineLink({
      device: 'cpu', enginePort: port, outRoot: tmp, python, srcRoot: src, labRoot: tmp,
    })
    let fired = 0
    let lastBase = ''
    link.onSettled(() => { fired += 1; lastBase = link.handle.base })
    try {
      await link.settled
      expect(link.handle.state).toBe(STATE_READY)
      expect(fired).toBe(1)
      await link.restart()
      await link.settled
      expect(link.handle.state).toBe(STATE_READY)
      expect(fired).toBe(2)
      expect(lastBase).toBe(link.handle.base)
    } finally {
      link.stop()
    }
  })
})