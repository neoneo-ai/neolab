/** 设置口径：provider 缝每请求读设置（热生效，不进重启族）。 */
import os from 'node:os'
import path from 'node:path'

export interface ProviderConfig {
  /** ComfyUI 用户实例地址（缺省 http://127.0.0.1:8188；永不 bind，只客户端连）。 */
  comfyuiBaseUrl: string
  /** ComfyUI 启动入口绝对路径（python.exe / launcher）：管理腿 start 用；空/缺 = 未设（start 显式拒）。 */
  comfyuiExe?: string
  /** ComfyUI 工作流模板（API 格式 JSON 绝对路径）：用户在界面导出、Studio 按节点类型填格提交。 */
  comfyuiWorkflowPath: string
  /** ComfyUI 模型件名（实例 extra_model_paths 平面下的相对名）：缺省 = 台架基线同件。 */
  comfyuiUnet: string
  comfyuiClip: string
  comfyuiVae: string
  comfyuiAudioVae: string
  /** tela 形态：cli = 一次性进程（缺省）；serve = 常驻 /v1/*。 */
  telaMode: string
  /** tela.exe 绝对路径（缺省 %LOCALAPPDATA%\tela\bin\tela.exe）。 */
  telaExe: string
  /** tela serve 监听端口段基准（缺省 18890，宿主端口段顺延；避开 8765/18866+）。 */
  telaServePort: number
  /** tela 逐角色模型件覆盖（模型根下相对路径）：空 = 台架目录 needle 解析（telaRolePaths）。 */
  telaDit: string
  telaTextEncoder: string
  telaVideoVae: string
  telaAudioVae: string
}

export function providerConfig(cfg: Record<string, unknown> = {}): ProviderConfig {
  const defaultExe = path.join(os.homedir(), 'AppData', 'Local', 'tela', 'bin', 'tela.exe')
  const portRaw = cfg.tela_serve_port
  const port = typeof portRaw === 'number' && Number.isFinite(portRaw)
    ? Math.trunc(portRaw)
    : (typeof portRaw === 'string' && /^[0-9]+$/.test(portRaw.trim()) ? parseInt(portRaw.trim(), 10) : 0)
  return {
    comfyuiBaseUrl: String(cfg.comfyui_base_url ?? '').trim() || 'http://127.0.0.1:8188',
    comfyuiExe: String(cfg.comfyui_exe ?? '').trim(),
    comfyuiWorkflowPath: String(cfg.comfyui_workflow_path ?? '').trim(),
    // 模型件缺省 = 台架基线（comfyui_h3_baseline.py DEFAULT_*）同件：同件 A/B 才可比
    comfyuiUnet: String(cfg.comfyui_unet ?? '').trim() || COMFY_MODEL_DEFAULTS.comfyuiUnet,
    comfyuiClip: String(cfg.comfyui_clip ?? '').trim() || COMFY_MODEL_DEFAULTS.comfyuiClip,
    comfyuiVae: String(cfg.comfyui_vae ?? '').trim() || COMFY_MODEL_DEFAULTS.comfyuiVae,
    comfyuiAudioVae: String(cfg.comfyui_audio_vae ?? '').trim() || COMFY_MODEL_DEFAULTS.comfyuiAudioVae,
    telaMode: String(cfg.tela_mode ?? '').trim() === 'serve' ? 'serve' : 'cli',
    telaExe: String(cfg.tela_exe ?? '').trim() || defaultExe,
    telaServePort: port > 0 ? port : 18890,
    telaDit: String(cfg.tela_dit ?? '').trim(),
    telaTextEncoder: String(cfg.tela_text_encoder ?? '').trim(),
    telaVideoVae: String(cfg.tela_video_vae ?? '').trim(),
    telaAudioVae: String(cfg.tela_audio_vae ?? '').trim(),
  }
}

/** ComfyUI 模型件名缺省 = 台架基线同件（comfyui_h3_baseline.py DEFAULT_*）。 */
export const COMFY_MODEL_DEFAULTS = {
  comfyuiUnet: 'MiniMaxH3\\minimax_h3_fl2va_pruned_int8_convrot.safetensors',
  comfyuiClip: 'qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors',
  comfyuiVae: 'minimax_h3_video_vae_fp16.safetensors',
  comfyuiAudioVae: 'minimax_h3_audio_vae_fp32.safetensors',
} as const