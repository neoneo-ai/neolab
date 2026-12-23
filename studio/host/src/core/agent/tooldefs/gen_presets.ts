/**
 * 生成预设库域工具定义块（studio_gen_presets_list / save / delete）：
 * 库读写与形状门住 core/gen_presets.ts（形状门与首页卡共用 home_layout.ts 的 genSeed），
 * handler 只调这一份 core 与 requireWrites —— 不造第二份能力实现。
 *
 * 错误码与路由（plugins/gen_presets.ts）逐字同源：路由剥 `success` 位，其余键镜像。
 * 注意与加速档（turbo）不是一回事：seed 里的 `preset` 键是 turbo id，
 * 本域的 `preset` 便利位（生成工具入参）指的是这里的库条目。
 */
import { deletePreset, listPresets, savePreset } from '../../gen_presets.ts'
import { AgentToolError, requireWrites, type AgentTool } from '../toolkit.ts'

const SAVE_DESCRIPTION = '存一条生成预设（写闸；入参即 POST /studio/gen/presets 请求体，码与路由逐字同源）。'
  + '落的是生成页「我的预设」那一库（data/configs/gen_presets.json，引导页写、chip 读）。'
  + '**与加速档 turbo 不是一回事**（加速档清单见 studio_turbo）。'
  + '完整流：studio_caps / studio_models_list / studio_turbo 自检 →（可选）小尺寸试跑一发自证 → '
  + '这枚落库（试跑通过可带 verify 明账，与引导页「验证」步同语义）→ 之后用 studio_gen_image / studio_gen_video 的 '
  + '`preset` 位钉回。引用一律用 id（名字不唯一，id = slug + 时间戳后缀）。'

const SEED_DESCRIPTION = '参数预设（形状 = 前端 GenParamSeed；host 只收形状与范围，跑不跑得动由引擎 manifest 执法，不代判）。'
  + '文本键：family / sampler / scheduler / attn / quant（int8 / fp8 / nvfp4 / bf16）/ negative（≤800）/ '
  + 'plato_key / step_cache（off / tea）/ preset（加速档 id）/ provider（neolab / tela / comfyui）；'
  + '数值键：width / height（64~2048）/ steps（1~100）/ cfg（0~30）/ seed / shift（0~20）/ fps（1~64）/ '
  + 'frames（5~999）/ duration（1~60）/ upscale（1~4）/ keyframe_noise（0~2）/ step_cache_threshold（0~10）；'
  + '布尔键：tae / audio / two_pass；models = 角色 → 文件名（≤8 格）；loras = [{path, strength∈[0,2]}]（≤8 颗）。'
  + '**出片钉 frames**（duration 只是展示键，进请求的是帧数；只带 duration 的出片预设钉回时显式拒 preset_frames_missing）。'
  + '空预设不收：至少给一颗家族、一枚权重或一颗 LoRA。'

export const GEN_PRESET_TOOLS: AgentTool[] = [
  {
    name: 'studio_gen_presets_list',
    description: '生成预设库清单（生成页「我的预设」那一库；引导页写、chip 读）：与 GET /studio/gen/presets 同构，无入参。'
      + '与加速档（turbo）不是一回事——加速档清单见 studio_turbo。',
    inputSchema: { type: 'object', properties: {} },
    run: async () => ({ presets: listPresets() }),
  },
  {
    name: 'studio_gen_presets_save',
    description: SAVE_DESCRIPTION,
    inputSchema: {
      type: 'object',
      properties: {
        name: { type: 'string', description: '预设名字（≤40 字；库不强制唯一，引用一律用 id）' },
        page: { type: 'string', description: '落点页：image / video' },
        seed: { type: 'object', description: SEED_DESCRIPTION },
        prompt: { type: 'string', description: '预填提示词（≤2000 字；钉回时生成入参没给 prompt 用这份）' },
        verify: {
          type: 'object',
          description: '试跑明账（可选）：{mode: load|run, ok, ms, tuned?: [{key: quant|width|height, from, to, reason}]}（≤4 条）',
        },
      },
      required: ['name', 'page', 'seed'],
    },
    run: async (svc, args) => {
      requireWrites(svc)
      const result = savePreset(args)
      if ('code' in result) throw new AgentToolError(result.code, result.message)
      return { preset: result.preset }
    },
    auditDetail: (result) => {
      const preset = (result.preset ?? {}) as Record<string, unknown>
      return { name: preset.name ?? '', page: preset.page ?? '', id: preset.id ?? '' }
    },
  },
  {
    name: 'studio_gen_presets_delete',
    description: '删一条生成预设（写闸；改 = 删旧存新，库本就是追加 + 删除语义）：与 DELETE /studio/gen/presets/:id 同构，'
      + '不在库里显式拒 preset_not_found（同路由 404 码）。',
    inputSchema: {
      type: 'object',
      properties: { id: { type: 'string', description: '库条目 id（清单见 studio_gen_presets_list）' } },
      required: ['id'],
    },
    run: async (svc, args) => {
      requireWrites(svc)
      const id = String(args.id ?? '')
      if (!deletePreset(id)) {
        throw new AgentToolError('preset_not_found', `预设不在库里：${id || '(空)'}`)
      }
      return { ok: true }
    },
    auditDetail: (_result, args) => ({ id: args.id ?? '', removed: true }),
  },
]
