import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import * as paths from '../src/core/paths.ts'
import {
  SettingError, bootSnapshot, current, update,
} from '../src/core/settings.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

describe('settings（参照实现 settings.py 的判据镜像）', () => {
  let env: EnvSnapshot
  let tmp: string

  beforeEach(() => {
    env = snapshotEnv()
    tmp = makeTmpDir('settings-')
    process.env.NEO_STUDIO_DATA = tmp
    // 锚点也钉进 tmp：saveConfig 带 data_dir 时会写锚点指针，不能碰真实 %APPDATA%
    process.env.APPDATA = path.join(tmp, 'anchor')
    paths.resetPathCache()
  })

  afterEach(() => {
    restoreEnv(env)
    paths.resetPathCache()
    rmTmp(tmp)
  })

  it('current()：出厂默认逐格给齐', () => {
    const cfg = current()
    expect(cfg.port).toBe(paths.DEFAULT_PORT)
    expect(cfg.listen).toBe('loopback')
    expect(cfg.listen_host).toBe('127.0.0.1')
    expect(cfg.theme).toBe('dark')
    expect(cfg.language).toBe('zh-CN')
    expect(cfg.frameless).toBe(true)
    expect(cfg.python).toBe('')
    expect(cfg.data_dir).toBe(path.resolve(tmp))
    expect(cfg.editable).toContain('model_root')
    expect(cfg.restart_keys).toContain('port')
    expect(cfg.restart_required).toEqual([])
  })

  it('update：白名单内合法值合并落盘', () => {
    update({ theme: 'light' })
    expect(current().theme).toBe('light')
    update({ language: 'en', theme: 'dark' })
    const cfg = current()
    expect(cfg.theme).toBe('dark')
    expect(cfg.language).toBe('en')
  })

  it('update：未知键显式拒绝（与引擎同口径，不静默吞）', () => {
    expect(() => update({ evil: 1 })).toThrow(SettingError)
    try {
      update({ evil: 1 })
    } catch (exc) {
      expect((exc as SettingError).code).toBe('settings_field_unknown')
      expect((exc as SettingError).message).toContain('evil')
    }
  })

  it('update：请求体不是对象显式拒绝', () => {
    expect(() => update([] as unknown as Record<string, unknown>)).toThrow(SettingError)
    try {
      update([] as unknown as Record<string, unknown>)
    } catch (exc) {
      expect((exc as SettingError).code).toBe('settings_body_invalid')
    }
  })

  it('update：端口校验 —— 非整数与越界都是 settings_port_invalid', () => {
    for (const bad of ['abc', '30.5', 80, 70000]) {
      try {
        update({ port: bad })
        expect.unreachable(`port=${String(bad)} 应被拒`)
      } catch (exc) {
        expect((exc as SettingError).code).toBe('settings_port_invalid')
      }
    }
    update({ port: 18000 })
    expect(current().port).toBe(18000)
  })

  it('update：枚举格只认白名单值', () => {
    expect(() => update({ listen: 'xyz' })).toThrow(/监听模式不认识/)
    expect(() => update({ theme: 'sepia' })).toThrow(/主题不认识/)
    expect(() => update({ language: 'fr' })).toThrow(/语言不认识/)
  })

  it('update：ComfyUI 模板格校验显式；件名四格与 tela 逐角色格可写（模型步是配置界面，2026-12-20）', () => {
    expect(() => update({ comfyui_workflow_path: 'wf.json' })).toThrow(/绝对路径/)
    expect(() => update({ comfyui_workflow_path: path.join(tmp, 'nope.json') })).toThrow(/workflow 模板不是存在的文件/)
    // 件名四格 + tela 逐角色四格进白名单：模型步逐行挑写它们（热生效；留空 = 台架解析）
    for (const key of ['comfyui_unet', 'comfyui_clip', 'comfyui_vae', 'comfyui_audio_vae',
      'tela_dit', 'tela_text_encoder', 'tela_video_vae', 'tela_audio_vae']) {
      update({ [key]: 'x.safetensors' })
      expect(current()[key]).toBe('x.safetensors')
    }
    const wf = path.join(tmp, 'wf.api.json')
    fs.writeFileSync(wf, '{}', 'utf8')
    update({ comfyui_workflow_path: wf })
    expect(current().comfyui_workflow_path).toBe(wf)
  })

  it('update：frameless 只认布尔（字符串 "false" 在那边是真）', () => {
    expect(() => update({ frameless: 'false' })).toThrow(SettingError)
    try {
      update({ frameless: 'false' })
    } catch (exc) {
      expect((exc as SettingError).code).toBe('settings_frameless_invalid')
    }
    update({ frameless: false })
    expect(current().frameless).toBe(false)
  })

  it('update：llm_window 只认四档；坏值显式拒，文件里手改的坏值读侧落回 auto', () => {
    expect(current().llm_window).toBe('auto')
    update({ llm_window: 'elastic' })
    expect(current().llm_window).toBe('elastic')
    update({ llm_window: 'auto' })
    expect(current().llm_window).toBe('auto')
    try {
      update({ llm_window: 'bogus' })
      expect.unreachable('bogus 应被拒')
    } catch (exc) {
      expect((exc as SettingError).code).toBe('settings_llm_window_invalid')
    }
    // 手改文件塞进认不出的值：读侧不炸，落回 auto（写侧显式拒是上面那条）
    const cfg = JSON.parse(fs.readFileSync(paths.configPath(), 'utf8')) as Record<string, unknown>
    cfg.llm_window = 'turbo'
    fs.writeFileSync(paths.configPath(), JSON.stringify(cfg), 'utf8')
    expect(current().llm_window).toBe('auto')
  })

  it('update：data_dir 必须绝对路径且建得出来写得动；空串 = 清掉覆盖', () => {
    expect(() => update({ data_dir: 'relative/dir' })).toThrow(/目录必须是绝对路径/)
    const good = path.join(tmp, 'elsewhere')
    update({ data_dir: good })
    expect(JSON.parse(fs.readFileSync(paths.pointerPath(), 'utf8')).data_dir).toBe(good)
    // NEO_STUDIO_DATA 在场时 env 压过锚点指针（参照实现 _data_resolved 同口径）
    expect(current().data_dir).toBe(path.resolve(tmp))
    update({ data_dir: '' })
    expect(JSON.parse(fs.readFileSync(paths.pointerPath(), 'utf8')).data_dir).toBe('')
  })

  it('update：engine_repo 下面必须有 src/neolab', () => {
    expect(() => update({ engine_repo: tmp })).toThrow(/没有 src\/neolab/)
    // 造假一棵引擎树：认这一格
    const fake = path.join(tmp, 'fake-engine')
    fs.mkdirSync(path.join(fake, 'src', 'neolab'), { recursive: true })
    update({ engine_repo: fake })
    expect(current().engine_repo).toBe(path.resolve(fake))
    expect(current().engine_src_ready).toBe(true)
  })

  it('update：python 解释器必须是存在的文件', () => {
    expect(() => update({ python: path.join(tmp, 'nope.exe') })).toThrow(/解释器不是存在的文件/)
    const exe = process.execPath
    update({ python: exe })
    expect(current().python).toBe(exe)
  })

  it('restart_required：与启动快照逐格比对，改了哪格报哪格', () => {
    const boot = bootSnapshot(paths.loadConfig())
    expect(current(boot).restart_required).toEqual([])
    update({ port: 19000, theme: 'light' })
    const req = current(boot).restart_required as string[]
    expect(req).toContain('port')
    // theme 不在 RESTART_KEYS 里：改了不报
    expect(req).not.toContain('theme')
  })

  it('bootSnapshot：归一口径 —— 端口字符串归一成可逐字比较的串', () => {
    const snap = bootSnapshot({ port: '8765', data_dir: null, listen: undefined })
    expect(snap.port).toBe('8765')
    expect(snap.data_dir).toBe('')
    expect(snap.listen).toBe('')
  })
})