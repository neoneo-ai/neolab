/**
 * 路径与配置：Python 参照实现 `paths.py` 的逐条移植（参照实现冻结为判据真源）。
 *
 * 目录口径：
 * - 数据目录默认 = `<安装目录>/data`（便携形态：数据跟着安装目录所在盘走）；
 * - 解析顺序 **环境变量 > 锚点指针 > 安装目录默认 > 回落**：安装目录不可写
 *   （Program Files 这类只读位置）自动回落 `%APPDATA%\Neo-Studio-Desktop\data`，
 *   回落原因登记进 `dataDirNote()`；
 * - 设置页显式指定的数据目录优先且**不回落**：保存时就校验可建可写；
 * - 迁移 = 挪一个目录。锚点只存 `data_dir` 指针与旧版遗留数据，永不迁。
 *
 * 与参照实现的两处显式差异（记账，不静默）：
 * 1. `installRoot()` 参照实现取 `__file__` 上三级（= `studio/`）；这里从本模块目录
 *    上溯找 `package.json`（= `studio/host/`）取其父 —— dev（src/）与构建（dist/）
 *    两种形态都落 `studio/`，与参照同值。
 * 2. 参照实现的 `DEFAULT_ENGINE_LAB` 写死了开发机仓库路径（违反仓库「文档/脚本不写
 *    机器本地绝对路径」口径）；这里按 `<安装目录>/../engine` 推导 —— monorepo 开发
 *    形态与参照同值，仓库搬家时参照实现会断、这里跟着走。
 */
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

export const APP_NAME = 'Neo-Studio-Desktop'
export const DEFAULT_PORT = 8765
export const DATA_DIRNAME = 'data'
export const ENGINE_DIRNAME = 'engine'
export const ENGINE_ENV_DIRNAME = 'engine-env'
export const RUNTIME_DIRNAME = 'runtime'
export const MODEL_DIRNAME = 'models'
export const CACHE_DIRNAME = 'cache'
export const FAMILY_CACHE_NAME = 'engine_model_families.json'
export const INPUT_DIRNAME = 'input'
export const OUTPUT_DIRNAME = 'output'
export const LOGS_DIRNAME = 'logs'
export const CONFIGS_DIRNAME = 'configs'
export const RUN_DIRNAME = 'run'
export const GALLERY_DIRNAME = 'gallery'
export const PROMPTS_DIRNAME = 'prompts'
export const SKILLS_DIRNAME = 'skills'
export const RECIPES_DIRNAME = 'recipes'
export const CANVAS_DIRNAME = 'canvas'
export const CLOUD_DIRNAME = 'cloud'
export const PLUGINS_DIRNAME = 'plugins'
export const TASKS_DBNAME = 'tasks.db'

export type RootSource = 'env' | 'config' | 'packaged' | 'probe' | 'default'

function isFile(p: string): boolean {
  try {
    return fs.statSync(p).isFile()
  } catch {
    return false
  }
}

function isDir(p: string): boolean {
  try {
    return fs.statSync(p).isDirectory()
  } catch {
    return false
  }
}

/** Windows 路径相等：参照实现用 pathlib（win32 下大小写不敏感），这里同口径。 */
function eqPath(a: string, b: string): boolean {
  const ra = path.resolve(a)
  const rb = path.resolve(b)
  return process.platform === 'win32'
    ? ra.toLowerCase() === rb.toLowerCase()
    : ra === rb
}

function readJson(p: string): Record<string, unknown> {
  if (!isFile(p)) return {}
  try {
    // BOM 容错：外部工具（PowerShell 5.1 Set-Content -Encoding UTF8 一类）写的配置文件
    // 带 BOM，JSON.parse 会炸 —— 与 fsutil.readJson 同口径手工剥，不静默丢整份配置。
    const raw = fs.readFileSync(p, 'utf8')
    const data: unknown = JSON.parse(raw.charCodeAt(0) === 0xfeff ? raw.slice(1) : raw)
    return data !== null && typeof data === 'object' && !Array.isArray(data)
      ? (data as Record<string, unknown>)
      : {}
  } catch {
    return {}
  }
}

function writeJson(p: string, payload: Record<string, unknown>): void {
  fs.mkdirSync(path.dirname(p), { recursive: true })
  fs.writeFileSync(p, JSON.stringify(payload, null, 2), 'utf8')
}

/** 迁移锚点：`%APPDATA%\Neo-Studio-Desktop`。只存指针与旧版遗留数据，永不迁。 */
export function anchorDir(): string {
  const base = process.env.APPDATA || os.homedir()
  return path.join(base, APP_NAME)
}

export function pointerPath(): string {
  return path.join(anchorDir(), CONFIGS_DIRNAME, 'studio_config.json')
}

/**
 * 应用安装目录：环境变量 → 本包上溯（`studio/`）→ 锚点目录。
 * 桌面壳另用 `NEO_STUDIO_INSTALL_DIR` 把 exe 目录显式传进来。
 */
export function installRoot(): string {
  const env = process.env.NEO_STUDIO_INSTALL_DIR
  if (env) return path.resolve(env)
  const cand = fileInstallRoot()
  return cand || anchorDir()
}

/** 从本模块目录上溯找宿主包的 package.json，取其父目录；找不到给空串。 */
function fileInstallRoot(): string {
  let dir = path.dirname(fileURLToPath(import.meta.url))
  for (let i = 0; i < 8; i += 1) {
    if (isFile(path.join(dir, 'package.json'))) return path.dirname(dir)
    const parent = path.dirname(dir)
    if (parent === dir) break
    dir = parent
  }
  return ''
}

/** 能建能写才算可写：只读位置、不存在的盘、坏路径一次判掉（顺手 mkdir，与参照一致）。 */
export function writable(dirpath: string): boolean {
  try {
    fs.mkdirSync(dirpath, { recursive: true })
    const probe = path.join(dirpath, '.neo-write-test')
    fs.writeFileSync(probe, 'ok', 'utf8')
    fs.unlinkSync(probe)
    return true
  } catch {
    return false
  }
}

const dataCache = new Map<string, { dir: string; note: string }>()
const rootCache = new Map<string, { path: string; source: RootSource }>()
// applyEngineEnv() 把生效根写进环境变量后，「是谁让它生效的」不能翻成「环境变量钉的」：
// 生效链里真正那一层记在这里，来源上报只认它。
const appliedSources = new Map<string, string>()

/** 清解析缓存：测试改环境变量后、保存设置后都走这一条。 */
export function resetPathCache(): void {
  dataCache.clear()
  rootCache.clear()
  appliedSources.clear()
}

function resolveDataDir(env: string, pinned: string): { dir: string; note: string } {
  if (env) return { dir: path.resolve(env), note: '' }
  if (pinned) return { dir: path.resolve(pinned), note: '' }
  const def = path.join(installRoot(), DATA_DIRNAME)
  if (writable(def)) return { dir: def, note: '' }
  const fallback = path.join(anchorDir(), DATA_DIRNAME)
  writable(fallback)
  return { dir: fallback, note: `安装目录不可写，数据目录已回落：${def} → ${fallback}` }
}

function dataResolved(): { dir: string; note: string } {
  const env = (process.env.NEO_STUDIO_DATA || '').trim()
  const pinned = env ? '' : String(readJson(pointerPath()).data_dir || '').trim()
  const key = JSON.stringify([env, pinned, installRoot()])
  let hit = dataCache.get(key)
  if (!hit) {
    hit = resolveDataDir(env, pinned)
    dataCache.set(key, hit)
  }
  return hit
}

/** 数据目录：输入 / 输出 / 日志 / 配置 / 握手 / 窗口几何全在这一个目录里。 */
export function dataDir(): string {
  return dataResolved().dir
}

/** 非空就是「发生了回落」，设置页与 /studio/info 原样显示。 */
export function dataDirNote(): string {
  return dataResolved().note
}

export function configsDir(): string {
  return path.join(dataDir(), CONFIGS_DIRNAME)
}

export function logsDir(): string {
  return path.join(dataDir(), LOGS_DIRNAME)
}

export function runDir(): string {
  return path.join(dataDir(), RUN_DIRNAME)
}

/** 输入目录：上传素材落这里，素材方块也从这里挑（ComfyUI 的 input 语义）。 */
export function inputRoot(): string {
  return path.join(dataDir(), INPUT_DIRNAME)
}

/** 产物目录：引擎出片落这里，产物文件服务只允许这一根内。 */
export function outRoot(): string {
  return path.join(dataDir(), OUTPUT_DIRNAME)
}

/** 上传落点 = 输入目录；旧名保留给既有调用点。 */
export function uploadsRoot(): string {
  return inputRoot()
}

/** 素材库根：产物与上传素材的浏览树。 */
export function galleryDir(): string {
  return path.join(dataDir(), GALLERY_DIRNAME)
}

/** 提示词库根：条目 = `.txt` + 同名封面 + `tags.json` 索引。 */
export function promptsDir(): string {
  return path.join(dataDir(), PROMPTS_DIRNAME)
}

/** 技能根（数据侧）：用户自建技能落 `custom/`；预设池在包内，见 packagedSkillsDir。 */
export function skillsDir(): string {
  return path.join(dataDir(), SKILLS_DIRNAME)
}

/** 预设技能根（随包只读资产）：`<安装目录>/skills/presets/<id>/skill.md`。 */
export function packagedSkillsDir(): string {
  const env = process.env.NEO_STUDIO_PACKAGED_SKILLS
  if (env) return path.resolve(env)
  return path.join(installRoot(), SKILLS_DIRNAME)
}

export function packagedSkillsPresetsDir(): string {
  return path.join(packagedSkillsDir(), 'presets')
}

export function skillsCustomDir(): string {
  return path.join(skillsDir(), 'custom')
}

/** 扩展根（数据侧）：`<数据根>/plugins/<id>/`，设置键 plugins_dir 可改（改了要重启）。 */
export function pluginsDir(): string {
  const pinned = String(loadConfig().plugins_dir || '').trim()
  if (pinned) return path.resolve(pinned)
  return path.join(dataDir(), PLUGINS_DIRNAME)
}

/** 随包扩展根（只读资产）：`<安装目录>/plugins/<id>/`，与预设技能同一口径。 */
export function packagedPluginsDir(): string {
  return path.join(installRoot(), PLUGINS_DIRNAME)
}

/** 扩展两级落点（数据根优先，随包副本兜底）—— 与预设技能 / 旧姿势包同一条规则。 */
export function pluginsDirs(): string[] {
  return [pluginsDir(), packagedPluginsDir()]
}

/** 某个扩展的目录（两级里第一份带 manifest.json 的；都没有给 null）。 */
export function extDir(id: string): string | null {
  for (const root of pluginsDirs()) {
    const cand = path.join(root, id)
    if (isFile(path.join(cand, 'manifest.json'))) return cand
  }
  return null
}

/** 配方根：`custom/` 优先于 `presets/`，配方 = `recipe.json` + `assets/`。 */
export function recipesDir(): string {
  return path.join(dataDir(), RECIPES_DIRNAME)
}

export function recipesCustomDir(): string {
  return path.join(recipesDir(), 'custom')
}

export function recipesPresetsDir(): string {
  return path.join(recipesDir(), 'presets')
}

/** 画布根：一张画布一个 `<id>.json`，`index.json` 是可删的缓存。 */
export function canvasDir(): string {
  return path.join(dataDir(), CANVAS_DIRNAME)
}

/** 云端素材根的本地缓存：主索引、目录索引、取用过的原文件与缩略图缓存。 */
export function cloudDir(): string {
  return path.join(dataDir(), CLOUD_DIRNAME)
}

/** 任务中心的持久历史（SQLite）：引擎队列是进程内存的，重启即空 —— 历史落这一份。 */
export function tasksDb(): string {
  return path.join(dataDir(), TASKS_DBNAME)
}

function configValue(key: string): string {
  return String(loadConfig()[key] || '').trim()
}

/**
 * 根的解析：环境变量 > 设置键 > 探测（随包 / 安装目录同级）> 默认。
 * `source` 要一路带到设置页：从 0 起步的机器必须看得见默认兜底。
 */
function resolveRoot(
  envValue: string,
  pinned: string,
  candidates: string[],
  def: string,
): { path: string; source: RootSource } {
  if (envValue) return { path: path.normalize(envValue), source: 'env' }
  if (pinned) return { path: path.normalize(pinned), source: 'config' }
  const root = installRoot()
  for (const cand of candidates) {
    if (isDir(cand)) {
      return { path: cand, source: path.dirname(cand) === root ? 'packaged' : 'probe' }
    }
  }
  return { path: def, source: 'default' }
}

function rootOf(
  cfgKey: string,
  envName: string,
  def: string,
  candidates?: () => string[],
): { path: string; source: RootSource } {
  const envValue = (process.env[envName] || '').trim()
  const pinned = configValue(cfgKey)
  const key = JSON.stringify([cfgKey, envValue, pinned])
  let hit = rootCache.get(key)
  if (!hit) {
    hit = resolveRoot(envValue, pinned, candidates ? candidates() : [], def)
    if (hit.source === 'env') {
      hit = { ...hit, source: (appliedSources.get(cfgKey) as RootSource) || hit.source }
    }
    rootCache.set(key, hit)
  }
  return hit
}

/** 引擎仓库默认的推导：monorepo 开发形态 = 安装目录同级的 `engine/`（见文件头差异 2）。 */
function defaultEngineLab(): string {
  return path.resolve(installRoot(), '..', ENGINE_DIRNAME)
}

/** 默认根的两级探测：随包 `<安装目录>/engine`（便携）→ 安装目录同级 `engine`（开发）。 */
function engineLabCandidates(): string[] {
  const root = installRoot()
  return [path.join(root, ENGINE_DIRNAME), path.resolve(root, '..', ENGINE_DIRNAME)]
}

export function engineLabRoot(): string {
  return rootOf('engine_repo', 'NEO_ENGINE_LAB', defaultEngineLab(), engineLabCandidates).path
}

export function engineLabSource(): RootSource {
  return rootOf('engine_repo', 'NEO_ENGINE_LAB', defaultEngineLab(), engineLabCandidates).source
}

/** 引擎包目录：`<仓库根>/src`；随包形态兜底。给 engine_link 用。 */
export function engineSrcRoot(): string {
  const src = path.join(engineLabRoot(), 'src')
  if (isDir(path.join(src, 'neolab'))) return src
  const packaged = path.join(installRoot(), ENGINE_DIRNAME, 'src')
  return isDir(path.join(packaged, 'neolab')) ? packaged : src
}

/** 引擎环境（A1 首跑分发）：`<数据根>/engine-env` —— 首跑用随包 Python 在这里建 venv、
 * 按钉版清单装引擎依赖；缺 / 半成品由 setup 流程显式处理，不静默降级。 */
export function engineEnvRoot(): string {
  return path.join(dataDir(), ENGINE_ENV_DIRNAME)
}

/** 引擎环境解释器（resolvePython 自动探测档的落点）：win32 = Scripts/python.exe，其余 bin/python。 */
export function engineEnvPython(): string {
  const root = engineEnvRoot()
  return process.platform === 'win32'
    ? path.join(root, 'Scripts', 'python.exe')
    : path.join(root, 'bin', 'python')
}

/** 随包 Python 运行时（打包形态 `<安装目录>/runtime/python`）：setup 建 venv 的基底。 */
export function packagedPythonExe(): string {
  const base = path.join(installRoot(), RUNTIME_DIRNAME, 'python')
  return process.platform === 'win32'
    ? path.join(base, 'python.exe')
    : path.join(base, 'bin', 'python3')
}

/** setup 落定标记（引擎环境内 `.neo-setup.json`）：状态机的落盘点，失败明细也在里面。 */
export function engineSetupMarkerPath(): string {
  return path.join(engineEnvRoot(), '.neo-setup.json')
}

/** GPU 依赖钉版清单（setup 安装依据）：随包 `<引擎根>/gpu-deps.txt` 优先，
 * monorepo 开发形态回落 `<仓库根>/constraints/gpu-deps.txt`。都没有 = 显式失败。 */
export function engineConstraintsCandidates(): string[] {
  return [
    path.join(engineLabRoot(), 'gpu-deps.txt'),
    path.resolve(installRoot(), '..', 'constraints', 'gpu-deps.txt'),
  ]
}

/** 模型根缺省（可移植，2026-12-29 立）：`<安装目录>/../models` —— 与 `defaultEngineLab()`
 * 同一条推导（monorepo 开发形态 = 仓库根旁的 `models/`）。**不设 F:\models 回落/探测**：
 * 用户模型在别处属设置键 `model_root` / `NEO_MODEL_ROOT` 的事，代码不认知。
 * 覆盖链（高优先在前）：env > 设置键 > 派生缺省。 */
export function defaultModelRoot(): string {
  return path.resolve(installRoot(), '..', MODEL_DIRNAME)
}

export function modelRoot(): string {
  return rootOf('model_root', 'NEO_MODEL_ROOT', defaultModelRoot()).path
}

export function modelRootSource(): RootSource {
  return rootOf('model_root', 'NEO_MODEL_ROOT', defaultModelRoot()).source
}

/** 可重生成的缓存根：引擎家族签名缓存落这里。 */
export function cacheDir(): string {
  return path.join(dataDir(), CACHE_DIRNAME)
}

export function familyCachePath(): string {
  return path.join(cacheDir(), FAMILY_CACHE_NAME)
}

/**
 * 把生效根在 **引擎子进程启动之前** 落进环境变量：引擎 registry 是启动期读 env 的。
 * 写完之后来源照旧报「设置键 / 探测 / 默认」—— 这一发只是搬运，不算用户钉了新层。
 */
export function applyEngineEnv(): { model_root: string; engine_cache: string } {
  const root = modelRoot()
  const source = modelRootSource()
  process.env.NEO_MODEL_ROOT = root
  process.env.NEO_ENGINE_CACHE = familyCachePath()
  fs.mkdirSync(cacheDir(), { recursive: true })
  // 派生缺省根：预置目录（新机器开箱即用，与引擎侧 resolve_model_root 同口径）。
  // env / 设置键指定的根不 mkdir —— 用户指到别的库，不替他建目录。
  if (source === 'default') {
    fs.mkdirSync(root, { recursive: true })
  }
  // 条件塔 tokenizer 供应（既有旋钮 NEO_TE_TOKENIZER，引擎 knobs.py env-only 基线在册）：
  // 用户没钉时从 <模型根>/tokenizers/ 找 qwen2 系词表目录（vocab.json + merges.txt 文件判定，
  // 不写家族知识——R1 纪律留在引擎侧）搬进 env。找不到就不设，引擎侧显式拒
  // （te_tokenizer_missing / FileNotFoundError），不静默回落。与上一行同性质：这一发只是搬运。
  if (!(process.env.NEO_TE_TOKENIZER ?? '').trim()) {
    const tokRoot = path.join(root, 'tokenizers')
    try {
      for (const name of fs.readdirSync(tokRoot).sort()) {
        const dir = path.join(tokRoot, name)
        if (!isDir(dir)) continue
        if (isFile(path.join(dir, 'vocab.json')) && isFile(path.join(dir, 'merges.txt'))) {
          process.env.NEO_TE_TOKENIZER = dir
          break
        }
      }
    } catch { /* 没有 tokenizers/ 目录：不设，引擎侧显式拒 */ }
  }
  appliedSources.set('model_root', source)
  return { model_root: process.env.NEO_MODEL_ROOT as string, engine_cache: process.env.NEO_ENGINE_CACHE as string }
}

/** 前端构建产物：默认 `studio/web/dist`；打包后可由环境变量指到随包目录。 */
export function webDist(): string {
  const env = process.env.NEO_STUDIO_WEB_DIST
  if (env) return path.resolve(env)
  // 参照实现取 `__file__` parents[2]（不吃 NEO_STUDIO_INSTALL_DIR）：这里同口径走文件上溯。
  return path.join(fileInstallRoot() || installRoot(), 'web', 'dist')
}

export function handoffPath(): string {
  return path.join(runDir(), 'desktop_handoff.json')
}

export function configPath(): string {
  return path.join(configsDir(), 'studio_config.json')
}

/** 锚点里的旧版 outputs / uploads：只在设置页告知，不自动搬（不替你挪文件）。 */
export function legacyDirs(): Array<{ name: string; path: string; entries: number }> {
  const out: Array<{ name: string; path: string; entries: number }> = []
  for (const name of ['outputs', 'uploads']) {
    const p = path.join(anchorDir(), name)
    if (isDir(p) && !eqPath(p, outRoot()) && !eqPath(p, inputRoot())) {
      out.push({ name, path: p, entries: fs.readdirSync(p).length })
    }
  }
  return out
}

/** 读数据目录里的配置；首次迁移时从锚点继承旧设置（端口/主题/模型根不丢）。 */
export function loadConfig(): Record<string, unknown> {
  const p = configPath()
  if (isFile(p)) return readJson(p)
  if (process.env.NEO_STUDIO_DATA) return {} // 环境变量指定（测试/嵌入场景）：不碰锚点，保持干净
  const legacy = readJson(pointerPath())
  // 旧版键位收敛：out_root / input_root 已被 data_dir 取代，继承时丢掉，不留死键
  const pruned: Record<string, unknown> = {}
  for (const [k, v] of Object.entries(legacy)) {
    if (k !== 'out_root' && k !== 'input_root') pruned[k] = v
  }
  if (Object.keys(pruned).length === 0) return {}
  try {
    writeJson(p, pruned) // 旧设置落到新数据目录，锚点继续只当指针
  } catch {
    /* 落不动不影响启动 */
  }
  return pruned
}

/** 合并落盘：只写给出的键，不整份覆盖。写完清缓存 —— 目录类改动立刻可查。 */
export function saveConfig(patch: Record<string, unknown>): Record<string, unknown> {
  const cfg = loadConfig()
  for (const [k, v] of Object.entries(patch)) {
    if (v !== null && v !== undefined) cfg[k] = v
  }
  if ('data_dir' in patch) {
    // 先落指针再清缓存：配置要跟着新数据目录走，不能留在旧目录
    writeJson(pointerPath(), { data_dir: String(patch.data_dir) })
    resetPathCache()
  }
  writeJson(configPath(), cfg)
  resetPathCache()
  return cfg
}

export function ensureDirs(): void {
  const subs = [
    '', CONFIGS_DIRNAME, LOGS_DIRNAME, RUN_DIRNAME, INPUT_DIRNAME, OUTPUT_DIRNAME,
    GALLERY_DIRNAME, PROMPTS_DIRNAME, SKILLS_DIRNAME, PLUGINS_DIRNAME,
    path.join(RECIPES_DIRNAME, 'custom'), path.join(RECIPES_DIRNAME, 'presets'),
    CANVAS_DIRNAME, CLOUD_DIRNAME, CACHE_DIRNAME,
  ]
  for (const sub of subs) {
    fs.mkdirSync(path.join(dataDir(), sub), { recursive: true })
  }
}