/**
 * 设置读写：Python 参照实现 `settings.py` 的逐条移植（错误码与文案逐字一致）。
 *
 * 只认白名单键，值做校验后合并落盘 —— 不整份覆盖，也不接受任意键写入。
 * 输入 / 输出 / 日志 / 配置都在数据目录里，设置里就一个目录旋钮；留空 = 回到安装目录默认。
 */
import fs from 'node:fs'
import path from 'node:path'
import * as paths from './paths.ts'
import { MODES as LLM_WINDOW_MODES_LIST } from './llm_window.ts'

export const EDITABLE = ['model_root', 'data_dir', 'engine_repo', 'python', 'node', 'port',
  'listen', 'listen_host', 'theme', 'language', 'frameless', 'agent_writes', 'agent_shell',
  'comfyui_base_url', 'comfyui_exe', 'comfyui_workflow_path',
  'comfyui_unet', 'comfyui_clip', 'comfyui_vae', 'comfyui_audio_vae',
  'tela_mode', 'tela_exe', 'tela_serve_port',
  'tela_dit', 'tela_text_encoder', 'tela_video_vae', 'tela_audio_vae', 'llm_window',
  'plugins_dir', 'ext_watch'] as const
export const LISTEN_MODES = new Set(['loopback', 'lan'])
/** 逐角色模型件覆盖格（comfyui 件名 / tela 相对路径）：模型步是配置界面，写它热生效。 */
export const MODEL_FILE_KEYS: readonly string[] = [
  'comfyui_unet', 'comfyui_clip', 'comfyui_vae', 'comfyui_audio_vae',
  'tela_dit', 'tela_text_encoder', 'tela_video_vae', 'tela_audio_vae',
]
// LLM 显存窗口的档（llm_window.ts 的 MODES 同源）：off = 不协调；auto = 全卸载（缺省语义）；
// elastic = 显式要弹性（不支持/不够时显式回落卸载，落码）；unload = 强制全卸载。
export const LLM_WINDOW_MODES = new Set<string>(LLM_WINDOW_MODES_LIST)
// auto 只是「选了哪一档」，不是生效值：深浅由读的一方落（前端 matchMedia、桌面壳读系统注册表）。
export const THEMES = new Set(['dark', 'light', 'auto'])
export const LANGUAGES = new Set(['zh-CN', 'en'])
export const DIR_KEYS = ['data_dir', 'plugins_dir'] as const
// 根类设置：填了就要真实存在，解析链（paths.resolveRoot）才会认这一格。
export const ROOT_KEYS = ['model_root', 'engine_repo'] as const
// 改了要重启才生效的那些：设置页据此提示「重启生效」，不假装当场生效。
export const RESTART_KEYS = ['data_dir', 'model_root', 'engine_repo', 'python', 'node', 'port', 'listen', 'plugins_dir'] as const

export type SettingsSnapshot = Record<string, string>

export class SettingError extends Error {
  readonly code: string
  constructor(code: string, message: string) {
    super(message)
    this.code = code
    this.name = 'SettingError'
  }
}

/** int() 的忠实口径：数字截断、布尔 1/0、字符串只认纯十进制（'30.5' / '0x10' 都拒）。 */
function toInt(value: unknown): number | null {
  if (typeof value === 'number') return Number.isFinite(value) ? Math.trunc(value) : null
  if (typeof value === 'boolean') return value ? 1 : 0
  if (typeof value === 'string') {
    const t = value.trim()
    return /^[+-]?\d+$/.test(t) ? parseInt(t, 10) : null
  }
  return null
}

/** 重启比对的口径：空 / None / 端口字符串都归一成可逐字比较的串。 */
function normalized(key: string, value: unknown): string {
  if (key === 'port') {
    const n = toInt(value)
    return n === null ? String(paths.DEFAULT_PORT) : String(n)
  }
  return String(value ?? '').trim()
}

/** 与启动时那份快照比：哪几格改了就是哪几格要重启（快照缺失 = 自检/嵌入式，不报）。 */
function restartRequired(cfg: Record<string, unknown>, boot?: SettingsSnapshot | null): string[] {
  if (!boot) return []
  return RESTART_KEYS.filter((key) => normalized(key, cfg[key]) !== normalized(key, boot[key]))
}

/**
 * 当前生效值：环境变量 / 设置键 / 探测 / 默认逐条给出，回落原因原样带上。
 *
 * `*_source` 是「这一格现在是靠哪一层生效的」（env/config/packaged/probe/default）：
 * 从 0 起步的机器必须看得见默认兜底，不然「引擎仓库根 = 某盘那条」看起来像自己钉过的。
 */
export function current(boot?: SettingsSnapshot | null): Record<string, unknown> {
  const cfg = paths.loadConfig()
  const portRaw = toInt(cfg.port ?? paths.DEFAULT_PORT)
  return {
    model_root: paths.modelRoot(),
    model_root_source: paths.modelRootSource(),
    data_dir: paths.dataDir(),
    data_dir_note: paths.dataDirNote(),
    install_root: paths.installRoot(),
    anchor_dir: paths.anchorDir(),
    input_root: paths.inputRoot(),
    out_root: paths.outRoot(),
    logs_dir: paths.logsDir(),
    configs_dir: paths.configsDir(),
    cache_dir: paths.cacheDir(),
    config_data_dir: String(cfg.data_dir || ''),
    legacy_dirs: paths.legacyDirs(),
    engine_repo: paths.engineLabRoot(),
    engine_repo_source: paths.engineLabSource(),
    engine_src: paths.engineSrcRoot(),
    engine_src_ready: fs.existsSync(path.join(paths.engineSrcRoot(), 'neolab'))
      && fs.statSync(path.join(paths.engineSrcRoot(), 'neolab')).isDirectory(),
    port: portRaw === null ? paths.DEFAULT_PORT : portRaw,
    listen: cfg.listen ?? 'loopback',
    listen_host: cfg.listen_host ?? '127.0.0.1',
    theme: cfg.theme ?? 'dark',
    language: cfg.language ?? 'zh-CN',
    python: cfg.python ?? '',
    // Node 运行时覆盖：桌面壳读同一格（resolve_node 链：环境变量 → 这一格 → 随包 runtime → PATH）。
    node: cfg.node ?? '',
    // 无边框开关：桌面壳建窗时读同一个键（缺键 = 无边框，与老配置口径一致）。
    frameless: Boolean(cfg.frameless ?? true),
    // Agent 写闸（阶段 3.3）：缺省 false —— 写工具一律显式拒；热生效（每请求读，不进重启族）。
    agent_writes: Boolean(cfg.agent_writes ?? false),
    // Agent 终端开关（写闸的子闸）：缺省 false —— studio_shell 显式拒；热生效，不进重启族。
    agent_shell: Boolean(cfg.agent_shell ?? false),
    // 外部 provider（P2 双家）：ComfyUI 用户实例地址 / tela 形态与路径 / tela serve 端口。
    // 全部热生效（provider 缝每请求读设置），不进重启族。
    comfyui_base_url: String(cfg.comfyui_base_url ?? '').trim(),
    comfyui_exe: String(cfg.comfyui_exe ?? '').trim(),
    // ComfyUI 模板与模型件名四格：页面保存要读回，current 原样透出（空 = 走台架基线缺省）。
    comfyui_workflow_path: String(cfg.comfyui_workflow_path ?? '').trim(),
    comfyui_unet: String(cfg.comfyui_unet ?? '').trim(),
    comfyui_clip: String(cfg.comfyui_clip ?? '').trim(),
    comfyui_vae: String(cfg.comfyui_vae ?? '').trim(),
    comfyui_audio_vae: String(cfg.comfyui_audio_vae ?? '').trim(),
    tela_mode: String(cfg.tela_mode ?? '').trim() === 'serve' ? 'serve' : 'cli',
    tela_exe: String(cfg.tela_exe ?? '').trim(),
    tela_serve_port: String(cfg.tela_serve_port ?? '').trim(),
    // tela 逐角色模型件覆盖（模型根下相对路径；空 = 台架目录 needle 解析）：页面保存要读回。
    tela_dit: String(cfg.tela_dit ?? '').trim(),
    tela_text_encoder: String(cfg.tela_text_encoder ?? '').trim(),
    tela_video_vae: String(cfg.tela_video_vae ?? '').trim(),
    tela_audio_vae: String(cfg.tela_audio_vae ?? '').trim(),
    // LLM 显存窗口（热生效：生成路由每请求读，不进重启族）。缺省 auto = 全卸载
    // （保证出片成功率：同机 LLM 常驻时 D4 要宿主内存 ≥ ~25 GiB，一般用户内存没这么多）；
    // 存了认不出的值落回 auto（读侧不炸，写侧显式拒见 update）。
    llm_window: LLM_WINDOW_MODES.has(String(cfg.llm_window ?? '')) ? String(cfg.llm_window) : 'auto',
    // 扩展根（生效值）：设置键钉过就认那一份，没钉过落 <数据根>/plugins。改了要重启（RESTART_KEYS）。
    plugins_dir: paths.pluginsDir(),
    // 扩展目录监听（热生效：加载器 syncWatch 读它，不进重启族）。缺省关 —— 装/改/卸走 POST /studio/ext/reload。
    ext_watch: Boolean(cfg.ext_watch ?? false),
    editable: [...EDITABLE],
    restart_keys: [...RESTART_KEYS],
    restart_required: restartRequired(cfg, boot),
  }
}

/** 启动时那一份「要重启才生效」的快照：设置页拿它逐格比对，说清哪几格还没生效。 */
export function bootSnapshot(cfg: Record<string, unknown>): SettingsSnapshot {
  const out: SettingsSnapshot = {}
  for (const key of RESTART_KEYS) out[key] = normalized(key, cfg[key])
  return out
}

export function update(patch: Record<string, unknown>): Record<string, unknown> {
  if (patch === null || typeof patch !== 'object' || Array.isArray(patch)) {
    throw new SettingError('settings_body_invalid', '设置请求体必须是对象')
  }
  const unknown = Object.keys(patch).filter((k) => !(EDITABLE as readonly string[]).includes(k)).sort()
  if (unknown.length) {
    // 与引擎「未知字段显式拒绝」同口径，不静默吞掉。
    throw new SettingError('settings_field_unknown', `不支持的设置项：${unknown.join(', ')}`)
  }
  const clean: Record<string, unknown> = {}
  for (const [key, value] of Object.entries(patch)) {
    if (value === null || value === undefined) continue
    if (key === 'port') {
      const port = toInt(value)
      if (port === null) throw new SettingError('settings_port_invalid', `端口不是整数：${String(value)}`)
      if (port < 1024 || port > 65535) throw new SettingError('settings_port_invalid', `端口越界：${port}`)
      clean[key] = port
    } else if (key === 'listen') {
      if (!LISTEN_MODES.has(String(value))) throw new SettingError('settings_listen_invalid', `监听模式不认识：${String(value)}`)
      clean[key] = value
    } else if (key === 'theme') {
      if (!THEMES.has(String(value))) throw new SettingError('settings_theme_invalid', `主题不认识：${String(value)}`)
      clean[key] = value
    } else if (key === 'language') {
      if (!LANGUAGES.has(String(value))) throw new SettingError('settings_language_invalid', `语言不认识：${String(value)}`)
      clean[key] = value
    } else if (key === 'frameless') {
      // 只认布尔：桌面壳拿它决定 set_decorations，字符串 "false" 在那边是真。
      if (typeof value !== 'boolean') {
        throw new SettingError('settings_frameless_invalid', `无边框开关必须是布尔：${String(value)}`)
      }
      clean[key] = value
    } else if (key === 'agent_writes') {
      // 只认布尔：agent 写闸是安全开关，字符串 "true" 在那边不算开。
      if (typeof value !== 'boolean') {
        throw new SettingError('settings_agent_writes_invalid', `Agent 写闸必须是布尔：${String(value)}`)
      }
      clean[key] = value
    } else if (key === 'agent_shell') {
      // 只认布尔：终端是安全开关，字符串 "true" 在那边不算开。
      if (typeof value !== 'boolean') {
        throw new SettingError('settings_agent_shell_invalid', `Agent 终端开关必须是布尔：${String(value)}`)
      }
      clean[key] = value
    } else if (key === 'ext_watch') {
      // 只认布尔：扩展目录监听是热生效开关，字符串 "true" 在那边不算开。
      if (typeof value !== 'boolean') {
        throw new SettingError('settings_ext_watch_invalid', `扩展监听开关必须是布尔：${String(value)}`)
      }
      clean[key] = value
    } else if ((DIR_KEYS as readonly string[]).includes(key)) {
      const text = String(value).trim()
      if (text) {
        if (!path.isAbsolute(text)) {
          throw new SettingError('settings_path_not_absolute', `目录必须是绝对路径：${text}`)
        }
        if (!paths.writable(text)) {
          // 显式指定的目录不静默回落：建不了就当场说清楚
          throw new SettingError('settings_path_unwritable', `目录建不出来也写不了：${text}`)
        }
      }
      clean[key] = text // 空串 = 清掉覆盖，回到安装目录默认
    } else if ((ROOT_KEYS as readonly string[]).includes(key)) {
      const text = String(value).trim()
      if (text) {
        if (!path.isAbsolute(text)) {
          throw new SettingError('settings_path_not_absolute', `根目录必须是绝对路径：${text}`)
        }
        if (key === 'engine_repo') {
          // 认这一格的唯一意义是「下面真的有引擎包」：填错目录比不填更坑（装配线程才炸）
          const src = path.join(text, 'src', 'neolab')
          if (!fs.existsSync(src) || !fs.statSync(src).isDirectory()) {
            throw new SettingError('settings_engine_repo_invalid', `引擎仓库根下没有 src/neolab：${text}`)
          }
        } else if (!paths.writable(text)) {
          // 口径：绝对路径 + 建得出来写得动才算数（writable() 顺手 mkdir）。
          throw new SettingError('settings_path_unwritable', `模型根建不出来也写不了：${text}`)
        }
      }
      clean[key] = text // 空串 = 清掉覆盖，回到探测 / 默认
    } else if (key === 'python') {
      const text = String(value).trim()
      if (text && !(fs.existsSync(text) && fs.statSync(text).isFile())) {
        throw new SettingError('settings_python_missing',
          `解释器不是存在的文件：${text}（填某个环境的 python.exe 绝对路径；留空 = 用壳的探测链）`)
      }
      clean[key] = text
    } else if (key === 'node') {
      const text = String(value).trim()
      if (text && !(fs.existsSync(text) && fs.statSync(text).isFile())) {
        throw new SettingError('settings_node_missing',
          `Node 运行时不是存在的文件：${text}（填某个环境的 node.exe 绝对路径；留空 = 用壳的探测链）`)
      }
      clean[key] = text
    } else if (key === 'listen_host') {
      clean[key] = String(value).trim()
    } else if (key === 'comfyui_workflow_path') {
      // 模板 = 用户界面导出的 API 格式 JSON：非空就要绝对路径 + 真存在（填错比不填更坑）。
      const text = String(value).trim()
      if (text) {
        if (!path.isAbsolute(text)) {
          throw new SettingError('settings_path_not_absolute', `目录必须是绝对路径：${text}`)
        }
        if (!(fs.existsSync(text) && fs.statSync(text).isFile())) {
          throw new SettingError('settings_comfyui_workflow_missing', `workflow 模板不是存在的文件：${text}`)
        }
      }
      clean[key] = text // 空串 = 清掉覆盖，回内置台架基线模板
    } else if (key === 'comfyui_base_url' || key === 'tela_exe' || key === 'comfyui_exe') {
      // URL / 可执行文件路径：留空 = 清掉覆盖回缺省；非空只收 trim 后字符串（存在性由探测口报，
      // 不在设置层硬拒 —— 装没装是运行时事实，设置层只管「这一格填的是什么」）。
      const text = String(value).trim()
      if (key === 'comfyui_base_url' && text && !/^https?:\/\//i.test(text)) {
        throw new SettingError('settings_comfyui_base_url_invalid', `ComfyUI 地址必须是 http(s) URL：${text}`)
      }
      clean[key] = text
    } else if (key === 'tela_mode') {
      if (!['cli', 'serve'].includes(String(value))) {
        throw new SettingError('settings_tela_mode_invalid', `tela 形态只认 cli / serve：${String(value)}`)
      }
      clean[key] = value
    } else if (MODEL_FILE_KEYS.includes(key)) {
      // 逐角色模型件覆盖（模型步逐行挑写它，2026-12-20 口径）：模型根 / 平面下的相对件名
      // 或相对路径；空串 = 清掉覆盖回台架基线解析；绝对路径显式拒（根是唯一真源 R6）。
      const text = String(value).trim()
      if (text && path.isAbsolute(text)) {
        throw new SettingError('settings_model_override_absolute',
          `模型件覆盖必须是模型根下的相对路径：${text}`)
      }
      clean[key] = text
    } else if (key === 'tela_serve_port') {
      const text = String(value).trim()
      if (text) {
        const port = toInt(text)
        if (port === null || port < 1 || port > 65535) {
          throw new SettingError('settings_tela_serve_port_invalid', `tela serve 端口不是 1..65535 的整数：${text}`)
        }
        clean[key] = port
      }
    } else if (key === 'llm_window') {
      // 只认四档字符串：off / auto / elastic / unload（llm_window.ts 的 MODES 同源）。
      if (!LLM_WINDOW_MODES.has(String(value))) {
        throw new SettingError('settings_llm_window_invalid',
          `LLM 窗口档位不认识：${String(value)}（只认 ${[...LLM_WINDOW_MODES].join(' / ')}）`)
      }
      clean[key] = String(value)
    } else {
      // 白名单内但未做校验：显式拒绝，不静默接受
      throw new SettingError('settings_field_unhandled', `设置项未实现校验：${key}`)
    }
  }
  return paths.saveConfig(clean)
}