/**
 * Agent 工具注册表（阶段 3.1 只读批；设计稿 studio/docs/phase3-agent-design.md）。
 *
 * 两条纪律：
 * - **工具 = 与 HTTP 路由同一份 core 服务的薄壳**：handler 只调 core 模块与引擎缝，
 *   不造第二份能力实现；失败抛 `AgentToolError`，code 与路由逐字同源（agent 侧可程序化分支）。
 *   路由载荷里的 `success` 位不进工具输出（MCP 的结果语义自带成败），其余键逐字镜像。
 * - **token 只进不出**：路由行上的 url/src 带 neo_token（前端拼直链用），工具输出一律剥掉
 *   —— agent 上下文不是凭据存放处；回环直链不带 token 也通。
 *
 * 每次调用追加审计 `<数据根>/logs/agent-audit.jsonl`（ts / tool / ok / code / ms / 参数 sha256 摘要）；
 * 审计写失败只 warn，不把工具带崩（task_center 同口径）。
 */
import crypto from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'
import { APP_NAME, APP_VERSION } from './version.ts'
import { buildCaps } from './caps.ts'
import * as canvas from './canvas.ts'
import { cloudStatusPayload } from './cloud.ts'
import * as cloud from './cloud.ts'
import * as files from './files.ts'
import { strictInt } from './fsutil.ts'
import * as fsutil from './fsutil.ts'
import { isReady as llmReady } from './llm.ts'
import * as media from './media.ts'
import * as modelFamilies from './model_families.ts'
import * as paths from './paths.ts'
import * as prompts from './prompts.ts'
import * as recipes from './recipes.ts'
import { LIST_LIMIT, MAX_TASKS, listTasks } from './task_center.ts'
import { statusPayload } from './startup.ts'
import { engineVersion } from './engine_version.ts'
import type { StudioService } from '../kernel/studio.ts'

/** 工具失败：code 与对应路由的错误码逐字同源。 */
export class AgentToolError extends Error {
  readonly code: string
  constructor(code: string, message: string) {
    super(message)
    this.code = code
    this.name = 'AgentToolError'
  }
}

export interface AgentTool {
  name: string
  description: string
  /** JSON Schema（MCP 工具入参）。 */
  inputSchema: Record<string, unknown>
  run(svc: StudioService, args: Record<string, unknown>): Promise<Record<string, unknown>>
}

/** 深度剥 neo_token 查询参数：agent 输出里不留凭据（路由直链回环不带 token 也通）。 */
export function stripToken(value: unknown): unknown {
  if (typeof value === 'string') {
    if (!value.includes('neo_token=')) return value
    const q = value.indexOf('?')
    if (q < 0) return value
    const params = new URLSearchParams(value.slice(q + 1))
    if (!params.has('neo_token')) return value
    params.delete('neo_token')
    const rest = params.toString()
    return rest ? `${value.slice(0, q + 1)}${rest}` : value.slice(0, q)
  }
  if (Array.isArray(value)) return value.map((item) => stripToken(item))
  if (value !== null && typeof value === 'object') {
    const out: Record<string, unknown> = {}
    for (const [key, item] of Object.entries(value as Record<string, unknown>)) {
      out[key] = stripToken(item)
    }
    return out
  }
  return value
}

function argsDigest(args: unknown): string {
  return crypto.createHash('sha256').update(JSON.stringify(args ?? {}), 'utf8').digest('hex').slice(0, 16)
}

/** 审计落盘：失败只 warn（审计不是工具的成功判据）。 */
export function auditToolCall(tool: string, ok: boolean, code: string, ms: number, args: unknown): void {
  const line = `${JSON.stringify({ ts: new Date().toISOString(), tool, ok, code, ms, args: argsDigest(args) })}\n`
  try {
    fs.mkdirSync(paths.logsDir(), { recursive: true })
    fs.appendFileSync(path.join(paths.logsDir(), 'agent-audit.jsonl'), line, 'utf8')
  } catch {
    console.warn('[agent] 审计追加失败（不把工具带崩）')
  }
}

async function capsOf(svc: StudioService): Promise<Record<string, unknown>> {
  return buildCaps(svc.engine ? await svc.engine.manifest() : null, llmReady()) as unknown as Record<string, unknown>
}

/** 素材 id → (rootId, rel)；形状闸与路由同码。 */
function mediaId(args: Record<string, unknown>): [string, string] {
  const parsed = media.parseId(String(args.id ?? 'gallery'))
  if (parsed === null) {
    throw new AgentToolError('media_id_invalid', 'id 形状不认识：要 gallery/… | output/… | input/… | d-…/… 打头')
  }
  return parsed
}

function paging(args: Record<string, unknown>): [number, number] {
  const limitRaw = strictInt(args.limit ?? 60)
  const offsetRaw = strictInt(args.offset ?? 0)
  if (limitRaw === null || offsetRaw === null) {
    throw new AgentToolError('media_paging_invalid', 'limit / offset 必须是整数')
  }
  return [limitRaw, offsetRaw]
}

export const AGENT_TOOLS: AgentTool[] = [
  {
    name: 'studio_info',
    description: '宿主状态全景：版本 / 各根落点 / 引擎就绪三位 / 能力闸门（与 GET /studio/info 同构，剥 token）。',
    inputSchema: { type: 'object', properties: {} },
    run: async (svc) => {
      const progress = statusPayload(svc.engineHandle, `http://${svc.host}:${svc.port}/`)
      return {
        app: APP_NAME,
        version: APP_VERSION,
        engine_repo: paths.engineLabRoot(),
        engine_version: await engineVersion(),
        model_root: paths.modelRoot(),
        install_root: paths.installRoot(),
        data_dir: paths.dataDir(),
        input_root: paths.inputRoot(),
        out_root: paths.outRoot(),
        uploads_root: paths.uploadsRoot(),
        logs_dir: paths.logsDir(),
        configs_dir: paths.configsDir(),
        gallery_dir: paths.galleryDir(),
        prompts_dir: paths.promptsDir(),
        skills_dir: paths.skillsDir(),
        recipes_dir: paths.recipesDir(),
        canvas_dir: paths.canvasDir(),
        cloud_dir: paths.cloudDir(),
        cloud: cloudStatusPayload(),
        anchor_dir: paths.anchorDir(),
        note: paths.dataDirNote(),
        data_dir_note: paths.dataDirNote(),
        engine_ready: progress.engine_ready,
        engine_unavailable: progress.engine_unavailable,
        engine_state: progress.state,
        engine_stage: progress.stage,
        caps: await capsOf(svc),
      } as Record<string, unknown>
    },
  },
  {
    name: 'studio_caps',
    description: '能力闸门表（家族 / 能力位 / LoRA 探针 / 帧网格）：agent 出图出片前的自检入口（与 GET /studio/caps 同构）。',
    inputSchema: { type: 'object', properties: {} },
    run: async (svc) => capsOf(svc),
  },
  {
    name: 'studio_media_list',
    description: '素材库列目录 / 列文件：id = 根或根内目录（gallery/… output/… input/… d-…/… cloud/…），limit / offset 分页（与 GET /studio/media/list 同构，剥 token、不带 success 位）。',
    inputSchema: {
      type: 'object',
      properties: {
        id: { type: 'string', description: '根或根内目录 id，缺省 gallery' },
        limit: { type: 'integer', description: '分页条数，缺省 60' },
        offset: { type: 'integer', description: '分页偏移，缺省 0' },
        kind: { type: 'string', description: 'kind 视图过滤（image/video/audio/text），缺省空' },
      },
    },
    run: async (svc, args) => {
      const [rootId, rel] = mediaId(args)
      const [limit, offset] = paging(args)
      const kind = String(args.kind ?? '')
      if (rootId === 'cloud') {
        const payload = !rel
          ? cloud.rootDirsPayload(await cloud.mainIndex(), '')
          : cloud.listCloud(rel, await cloud.dirIndex(rel), limit, offset, kind)
        // 直链补全与路由同一步（withUrls 空 token = 不带 neo_token 的 url/src/cover_url）。
        return stripToken(media.withUrls(payload, '')) as Record<string, unknown>
      }
      let root: string
      try {
        root = media.rootDirStrict(rootId)
      } catch (exc) {
        if (exc instanceof files.FileError) throw new AgentToolError(exc.code, exc.message)
        throw exc
      }
      let payload: Record<string, unknown>
      try {
        payload = await media.listDir(root, rootId, rel, limit, offset, kind)
      } catch (exc) {
        if (exc instanceof files.FileError) throw new AgentToolError(exc.code, exc.message)
        throw exc
      }
      const cards = await media.materialRootCards(rootId, rel, '')
      if (cards.length) {
        // 合并根层（M9f）与路由同序：卡进 dirs 不进 items（total 是文件数）。
        payload.dirs = [...cards, ...(payload.dirs as unknown[])]
        payload.virtual = cards.length
      }
      return stripToken(media.withUrls(payload, '')) as Record<string, unknown>
    },
  },
  {
    name: 'studio_media_text',
    description: '取文本素材正文（.txt/.md/.json，256KB 上限）：与 /studio/media/asset?mode=text 同码同限。',
    inputSchema: { type: 'object', properties: { id: { type: 'string', description: '素材 id（根内相对）' } }, required: ['id'] },
    run: async (_svc, args) => {
      const resolved = media.resolveId(args.id)
      if (!resolved.ok) throw new AgentToolError(resolved.code, resolved.message)
      const ext = path.extname(resolved.target).toLowerCase()
      if (!fsutil.TEXT_EXT.has(ext)) throw new AgentToolError('media_text_type_unsupported', '这一类素材不是文本')
      if (fs.statSync(resolved.target).size > media.TEXT_BYTES_MAX) {
        throw new AgentToolError('media_text_too_large', `文本超过 ${media.TEXT_BYTES_MAX / 1024}KB 上限`)
      }
      return { id: `${resolved.rootId}/${resolved.rel}`, text: fs.readFileSync(resolved.target, 'utf8') }
    },
  },
  {
    name: 'studio_prompts_list',
    description: '提示词池清单（custom + presets 两池、计数、落点）：先跑两步迁移再列（与 POST /studio/prompts/list 同构，剥 token）。',
    inputSchema: { type: 'object', properties: {} },
    run: async () => {
      prompts.migratePrompts()
      const rows = prompts.listPromptEntries('')
      return {
        prompts: stripToken(rows),
        counts: prompts.poolCounts(rows),
        prompts_dir: prompts.promptsRoot(),
        presets_dir: prompts.poolDir('presets'),
        custom_dir: prompts.poolDir('custom'),
      }
    },
  },
  {
    name: 'studio_prompts_load',
    description: '取单条提示词正文（name = 池内相对名）：与 POST /studio/prompts/load 同码。',
    inputSchema: { type: 'object', properties: { name: { type: 'string', description: '池内相对名' } }, required: ['name'] },
    run: async (_svc, args) => {
      const name = String(args.name ?? '').trim()
      if (!name) throw new AgentToolError('prompts_name_missing', 'name 不能为空')
      const target = prompts.resolvePromptFile(name)
      if (target === null) throw new AgentToolError('prompts_not_found', `提示词不存在：${name}`)
      return {
        name,
        text: prompts.readPromptText(name),
        source: prompts.poolOfPrompt(target),
        path: target,
      }
    },
  },
  {
    name: 'studio_recipes_list',
    description: '配方清单（custom + presets）：与 POST /studio/recipes/list 同构。',
    inputSchema: { type: 'object', properties: {} },
    run: async () => ({ recipes: recipes.listRecipes(), recipes_dir: paths.recipesDir() }),
  },
  {
    name: 'studio_canvas_list',
    description: '画布工程清单（id / 标题 / 更新时间）：与 GET /studio/canvas/list 同构。',
    inputSchema: { type: 'object', properties: {} },
    run: async () => ({ projects: canvas.canvasList() }),
  },
  {
    name: 'studio_canvas_get',
    description: '取单份画布工程全形状：与 GET /studio/canvas/project 同码。',
    inputSchema: { type: 'object', properties: { id: { type: 'string', description: '工程 id' } }, required: ['id'] },
    run: async (_svc, args) => {
      try {
        return { project: canvas.canvasProject(args.id) }
      } catch (exc) {
        if (exc instanceof canvas.CanvasError) throw new AgentToolError(exc.code, exc.message)
        throw exc
      }
    },
  },
  {
    name: 'studio_tasks_list',
    description: '任务队列 + 历史（limit 钳 1..200，坏值回落默认不炸）：与 GET /studio/tasks 同构。',
    inputSchema: { type: 'object', properties: { limit: { type: 'integer', description: '条数，缺省 48' } } },
    run: async (_svc, args) => {
      // 参照实现吃 int()：坏值回落默认，不炸这一发（与路由逐字同口径，不是 strictInt）。
      const text = String(args.limit ?? String(LIST_LIMIT)).trim()
      const parsed = /^[+-]?\d+$/.test(text) ? parseInt(text, 10) : LIST_LIMIT
      const limit = Math.max(1, Math.min(parsed, MAX_TASKS))
      return { rows: listTasks(limit), limit }
    },
  },
  {
    name: 'studio_models_list',
    description: '模型库清单（含签名缓存与引擎就绪位；lite=1 紧凑形状）：与 GET /studio/models 同构。',
    inputSchema: { type: 'object', properties: { lite: { type: 'boolean', description: '紧凑形状，缺省 false' } } },
    run: async (svc, args) => {
      const lite = args.lite === true || ['1', 'true', 'yes'].includes(String(args.lite ?? '').toLowerCase())
      return (await modelFamilies.listingCached(svc.engine, lite)) as Record<string, unknown>
    },
  },
  {
    name: 'studio_settings_get',
    description: '设置只读子集（白名单键，不含任何密钥位）：与 GET /studio/settings 同构；写设置不在 agent 面（用户决定）。',
    inputSchema: { type: 'object', properties: {} },
    run: async (svc) => svc.config.current() as Record<string, unknown>,
  },
]