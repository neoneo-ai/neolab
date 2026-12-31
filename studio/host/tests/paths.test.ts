import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import * as paths from '../src/core/paths.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

describe('paths（参照实现 paths.py 的判据镜像）', () => {
  let env: EnvSnapshot
  let tmp: string

  beforeEach(() => {
    env = snapshotEnv()
    tmp = makeTmpDir('paths-')
  })

  afterEach(() => {
    restoreEnv(env)
    paths.resetPathCache()
    rmTmp(tmp)
  })

  it('NEO_STUDIO_DATA 指定数据目录：指哪打哪、无回落注记', () => {
    process.env.NEO_STUDIO_DATA = tmp
    paths.resetPathCache()
    expect(paths.dataDir()).toBe(path.resolve(tmp))
    expect(paths.dataDirNote()).toBe('')
    expect(paths.inputRoot()).toBe(path.join(path.resolve(tmp), 'input'))
    expect(paths.outRoot()).toBe(path.join(path.resolve(tmp), 'output'))
    expect(paths.uploadsRoot()).toBe(paths.inputRoot())
  })

  it('锚点指针：data_dir 钉过就跟着指针走', () => {
    process.env.APPDATA = path.join(tmp, 'anchor')
    const anchor = paths.anchorDir() // = <APPDATA>/Neo-Studio-Desktop（锚点自带一层应用名）
    const pinned = path.join(tmp, 'pinned-data')
    fs.mkdirSync(path.join(anchor, 'configs'), { recursive: true })
    fs.writeFileSync(path.join(anchor, 'configs', 'studio_config.json'),
      JSON.stringify({ data_dir: pinned }), 'utf8')
    paths.resetPathCache()
    expect(paths.dataDir()).toBe(path.resolve(pinned))
    expect(paths.dataDirNote()).toBe('')
    expect(paths.anchorDir()).toBe(anchor)
  })

  it('installRoot：环境变量优先；webDist 不吃 NEO_STUDIO_INSTALL_DIR（参照实现口径）', () => {
    const install = path.join(tmp, 'install')
    process.env.NEO_STUDIO_INSTALL_DIR = install
    paths.resetPathCache()
    expect(paths.installRoot()).toBe(path.resolve(install))
    // 参照实现 web_dist 取 __file__ 上三级（= studio/web/dist），不随 NEO_STUDIO_INSTALL_DIR 走
    const dist = paths.webDist()
    expect(dist.endsWith(path.join('web', 'dist'))).toBe(true)
    expect(dist.toLowerCase().includes(`${path.sep}studio${path.sep}`)).toBe(true)
  })

  it('引擎仓库根：开发形态探测到 monorepo 同级 engine，source=probe', () => {
    // 干净设置目录（无 engine_repo 钉格）+ 清环境变量：判据才落在探测链上
    process.env.NEO_STUDIO_DATA = tmp
    delete process.env.NEO_ENGINE_LAB
    paths.resetPathCache()
    const root = paths.engineLabRoot()
    expect(root.endsWith('engine')).toBe(true)
    expect(fs.existsSync(path.join(root, 'src', 'neolab'))).toBe(true)
    expect(paths.engineLabSource()).toBe('probe')
  })

  it('引擎仓库根：NEO_ENGINE_LAB 环境变量压过探测，source=env', () => {
    process.env.NEO_ENGINE_LAB = path.join(tmp, 'lab')
    paths.resetPathCache()
    expect(paths.engineLabRoot()).toBe(path.join(tmp, 'lab'))
    expect(paths.engineLabSource()).toBe('env')
  })

  it('applyEngineEnv：写生效根进 env，但来源上报仍认生效链里真正那一层', () => {
    process.env.NEO_STUDIO_DATA = tmp
    paths.resetPathCache()
    const before = paths.modelRootSource()
    const effective = paths.applyEngineEnv()
    expect(process.env.NEO_MODEL_ROOT).toBe(paths.modelRoot())
    expect(effective.model_root).toBe(paths.modelRoot())
    expect(effective.engine_cache).toBe(paths.familyCachePath())
    expect(fs.existsSync(paths.cacheDir())).toBe(true)
    // 这一发只是搬运：来源不许翻成「环境变量钉的」
    expect(paths.modelRootSource()).toBe(before)
  })

  // ---------------- 可移植模型根（2026-12-29 立）：缺省派生、无 F:\models 回落 ----------------

  it('modelRoot 缺省 = <安装目录>/../models（派生），source=default，不回落 F:\\models', () => {
    process.env.NEO_STUDIO_DATA = tmp
    process.env.NEO_STUDIO_INSTALL_DIR = path.join(tmp, 'install')
    delete process.env.NEO_MODEL_ROOT
    paths.resetPathCache()
    const derived = path.resolve(paths.installRoot(), '..', 'models')
    expect(paths.modelRoot()).toBe(derived)
    expect(paths.modelRootSource()).toBe('default')
    // 旧缺省 F:\models 不再是特定位：缺省跟着安装目录走，与盘符无关
    expect(paths.modelRoot().startsWith('F:')).toBe(false)
    expect(paths.defaultModelRoot()).toBe(derived)
  })

  it('modelRoot：env NEO_MODEL_ROOT 压过派生缺省，source=env', () => {
    process.env.NEO_STUDIO_DATA = tmp
    process.env.NEO_STUDIO_INSTALL_DIR = path.join(tmp, 'install')
    process.env.NEO_MODEL_ROOT = path.join(tmp, 'env-models')
    paths.resetPathCache()
    expect(paths.modelRoot()).toBe(path.resolve(path.join(tmp, 'env-models')))
    expect(paths.modelRootSource()).toBe('env')
  })

  it('modelRoot：设置键 model_root 压过派生缺省；env 又压过设置键', () => {
    process.env.NEO_STUDIO_DATA = tmp
    process.env.NEO_STUDIO_INSTALL_DIR = path.join(tmp, 'install')
    delete process.env.NEO_MODEL_ROOT
    paths.resetPathCache()
    paths.saveConfig({ model_root: path.join(tmp, 'cfg-models') })
    paths.resetPathCache()
    expect(paths.modelRoot()).toBe(path.resolve(path.join(tmp, 'cfg-models')))
    expect(paths.modelRootSource()).toBe('config')
    // 覆盖链：env > 设置键 > 派生缺省
    process.env.NEO_MODEL_ROOT = path.join(tmp, 'env-models')
    paths.resetPathCache()
    expect(paths.modelRoot()).toBe(path.resolve(path.join(tmp, 'env-models')))
    expect(paths.modelRootSource()).toBe('env')
  })

  it('applyEngineEnv：派生缺省根预置目录；env/设置键指定的根不代建', () => {
    process.env.NEO_STUDIO_DATA = tmp
    process.env.NEO_STUDIO_INSTALL_DIR = path.join(tmp, 'install')
    delete process.env.NEO_MODEL_ROOT
    paths.resetPathCache()
    const derived = path.resolve(paths.installRoot(), '..', 'models')
    expect(paths.modelRootSource()).toBe('default')
    expect(fs.existsSync(derived)).toBe(false)
    paths.applyEngineEnv()
    expect(process.env.NEO_MODEL_ROOT).toBe(derived)
    expect(fs.existsSync(derived)).toBe(true)   // 缺省根预置（新机器开箱即用）
    // env 指定的根：不 mkdir（用户指到别的库，不替他建目录）
    const envRoot = path.join(tmp, 'elsewhere')
    process.env.NEO_MODEL_ROOT = envRoot
    paths.resetPathCache()
    expect(paths.modelRootSource()).toBe('env')
    paths.applyEngineEnv()
    expect(fs.existsSync(envRoot)).toBe(false)
  })

  it('applyEngineEnv：条件塔 tokenizer 供应位搬运——没钉时从模型根 tokenizers/ 找词表目录，钉了不覆盖', () => {
    process.env.NEO_STUDIO_DATA = tmp
    const models = path.join(tmp, 'models')
    // qwen2 系词表目录（vocab.json + merges.txt 文件判定）
    const tokDir = path.join(models, 'tokenizers', 'qwen25_tokenizer')
    fs.mkdirSync(tokDir, { recursive: true })
    fs.writeFileSync(path.join(tokDir, 'vocab.json'), '{}', 'utf8')
    fs.writeFileSync(path.join(tokDir, 'merges.txt'), '', 'utf8')
    // 非词表目录（只有 tokenizer.json 的 qwen35 形态）：不被这条判定认走
    fs.mkdirSync(path.join(models, 'tokenizers', 'qwen35_tokenizer'), { recursive: true })
    fs.writeFileSync(path.join(models, 'tokenizers', 'qwen35_tokenizer', 'tokenizer.json'), '{}', 'utf8')
    process.env.NEO_MODEL_ROOT = models
    delete process.env.NEO_TE_TOKENIZER
    paths.resetPathCache()
    paths.applyEngineEnv()
    expect(process.env.NEO_TE_TOKENIZER).toBe(tokDir)
    // 用户钉过：搬运不覆盖（钉哪打哪）
    process.env.NEO_TE_TOKENIZER = path.join(tmp, 'pinned-tok')
    paths.resetPathCache()
    paths.applyEngineEnv()
    expect(process.env.NEO_TE_TOKENIZER).toBe(path.join(tmp, 'pinned-tok'))
    // 没有 tokenizers/ 目录：不设（引擎侧显式拒，不静默回落）
    delete process.env.NEO_TE_TOKENIZER
    process.env.NEO_MODEL_ROOT = path.join(tmp, 'models-empty')
    fs.mkdirSync(path.join(tmp, 'models-empty'), { recursive: true })
    paths.resetPathCache()
    paths.applyEngineEnv()
    expect((process.env.NEO_TE_TOKENIZER ?? '').trim()).toBe('')
  })

  it('loadConfig：BOM 容错——带 BOM 的 studio_config.json（PowerShell 5.1 一类外部工具写的）不静默丢', () => {
    process.env.NEO_STUDIO_DATA = tmp
    paths.resetPathCache()
    const cfgPath = paths.configPath()
    fs.mkdirSync(path.dirname(cfgPath), { recursive: true })
    // \uFEFF 前缀 = PS 5.1 Set-Content -Encoding UTF8 的落盘形状
    fs.writeFileSync(cfgPath, '\uFEFF' + JSON.stringify({ model_root: path.join(tmp, 'models-bom') }), 'utf8')
    paths.resetPathCache()
    expect(paths.modelRoot()).toBe(path.join(tmp, 'models-bom'))
    expect(paths.modelRootSource()).toBe('config')
  })

  it('loadConfig/saveConfig：合并落盘、只写给出的键', () => {
    process.env.NEO_STUDIO_DATA = tmp
    paths.resetPathCache()
    paths.saveConfig({ theme: 'light' })
    paths.saveConfig({ language: 'en' })
    const cfg = paths.loadConfig()
    expect(cfg.theme).toBe('light')
    expect(cfg.language).toBe('en')
    expect(fs.existsSync(paths.configPath())).toBe(true)
  })

  it('loadConfig：旧版键位收敛 —— out_root / input_root 继承时丢掉', () => {
    process.env.APPDATA = path.join(tmp, 'anchor')
    const anchor = paths.anchorDir()
    // 安装目录也钉进 tmp：继承落点（数据根 configs/）不能碰真实 studio/data
    process.env.NEO_STUDIO_INSTALL_DIR = path.join(tmp, 'install')
    fs.mkdirSync(path.join(anchor, 'configs'), { recursive: true })
    fs.writeFileSync(path.join(anchor, 'configs', 'studio_config.json'),
      JSON.stringify({ theme: 'dark', out_root: 'E:/old', input_root: 'E:/old-in' }), 'utf8')
    delete process.env.NEO_STUDIO_DATA
    paths.resetPathCache()
    const cfg = paths.loadConfig()
    expect(cfg.theme).toBe('dark')
    expect(cfg.out_root).toBeUndefined()
    expect(cfg.input_root).toBeUndefined()
    // 旧设置落到新数据目录，锚点继续只当指针
    expect(fs.existsSync(paths.configPath())).toBe(true)
  })

  it('saveConfig 带 data_dir：同步锚点指针', () => {
    const anchor = path.join(tmp, 'anchor')
    process.env.APPDATA = anchor
    process.env.NEO_STUDIO_INSTALL_DIR = path.join(tmp, 'install')
    delete process.env.NEO_STUDIO_DATA
    const moved = path.join(tmp, 'moved')
    paths.resetPathCache()
    paths.saveConfig({ data_dir: moved })
    const pointer = JSON.parse(fs.readFileSync(paths.pointerPath(), 'utf8'))
    expect(pointer.data_dir).toBe(moved)
  })

  it('legacyDirs：锚点里的旧 outputs / uploads 只告知不搬', () => {
    process.env.APPDATA = path.join(tmp, 'anchor')
    const anchor = paths.anchorDir()
    process.env.NEO_STUDIO_DATA = path.join(tmp, 'data')
    paths.resetPathCache()
    fs.mkdirSync(path.join(anchor, 'outputs'), { recursive: true })
    fs.writeFileSync(path.join(anchor, 'outputs', 'a.png'), 'x', 'utf8')
    fs.writeFileSync(path.join(anchor, 'outputs', 'b.png'), 'y', 'utf8')
    const legacy = paths.legacyDirs()
    expect(legacy).toHaveLength(1)
    expect(legacy[0].name).toBe('outputs')
    expect(legacy[0].entries).toBe(2)
  })

  it('ensureDirs：数据根一次建齐全套子目录', () => {
    process.env.NEO_STUDIO_DATA = tmp
    paths.resetPathCache()
    paths.ensureDirs()
    for (const sub of ['configs', 'logs', 'run', 'input', 'output', 'gallery',
      'prompts', 'skills', 'plugins', path.join('recipes', 'custom'), path.join('recipes', 'presets'),
      'canvas', 'cloud', 'cache']) {
      expect(fs.statSync(path.join(tmp, sub)).isDirectory()).toBe(true)
    }
  })

  it('resetPathCache：环境变量变了必须重解析（缓存键含 env）', () => {
    const a = path.join(tmp, 'a')
    const b = path.join(tmp, 'b')
    process.env.NEO_STUDIO_DATA = a
    paths.resetPathCache()
    expect(paths.dataDir()).toBe(path.resolve(a))
    process.env.NEO_STUDIO_DATA = b
    // 不清缓存也应换目录：缓存键含 env 值
    expect(paths.dataDir()).toBe(path.resolve(b))
  })

  it('pluginsDir / extDir：两级落点数据根先命中；没 manifest 给 null', () => {
    process.env.NEO_STUDIO_DATA = tmp
    process.env.NEO_STUDIO_INSTALL_DIR = path.join(tmp, 'install')
    paths.resetPathCache()
    expect(paths.pluginsDir()).toBe(path.join(tmp, 'plugins'))
    expect(paths.extDir('pose')).toBeNull()
    // 数据根那级放上 manifest.json 就认；随包副本同 id 让位（两级先命中者胜）
    const ext = path.join(tmp, 'plugins', 'pose')
    fs.mkdirSync(ext, { recursive: true })
    fs.writeFileSync(path.join(ext, 'manifest.json'), '{"id":"pose"}', 'utf8')
    const packaged = path.join(tmp, 'install', 'plugins', 'pose')
    fs.mkdirSync(packaged, { recursive: true })
    fs.writeFileSync(path.join(packaged, 'manifest.json'), '{"id":"pose"}', 'utf8')
    expect(paths.extDir('pose')).toBe(ext)
  })
})