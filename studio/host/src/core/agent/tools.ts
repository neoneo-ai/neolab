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
 * 审计写失败只 warn，不把工具带崩（task_center 同口径）。读侧 `readAudit` 新在前交回最近若干条
 * （设置页「Agent」档入口，路由挂 agent 组 `GET /studio/agent/audit`）。
 */
import crypto from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'
import { APP_NAME, APP_VERSION } from '../version.ts'
import { buildCaps } from '../caps.ts'
import * as canvas from '../canvas.ts'
import { cloudStatusPayload } from '../cloud.ts'
import { forwardEngine } from '../engine_forward.ts'
import {
  LlmError, REPLY_CHARS_MAX, buildMessages, chat, isReady as llmReady, loadConfig,
  promptOf, requireKey,
} from '../llm.ts'
import { parseStoryboardShots, systemFor } from '../llm-tasks.ts'
import * as media from '../media.ts'
import * as modelFamilies from '../model_families.ts'
import { scan as scanGaps } from '../model_catalog.ts'
import * as modelHub from '../model_hub.ts'
import * as provenance from '../provenance.ts'
import { logFilePath, logTail } from '../diag_log.ts'
import { memoryPayload, telemetryPayload } from '../sysinfo.ts'
import {
  TURBO_TABLE, turboOptionOf, type TurboRow,
} from '../turbo.ts'
import {
  AgentToolError, type AgentTool, type ToolFamily,
  engineErrorOf, requireWrites, stripToken,
} from './toolkit.ts'
export { AgentToolError, type AgentTool, stripToken } from './toolkit.ts'
import { GEN_TOOLS, turboContext } from './tooldefs/gen.ts'
import { GEN_PRESET_TOOLS } from './tooldefs/gen_presets.ts'
import { MEDIA_TOOLS } from './tooldefs/media.ts'
import { SHELL_TOOLS } from './tooldefs/shell.ts'
import { PROVIDER_TOOLS } from './tooldefs/providers.ts'
export {
  applySeedRoll, fillMaterialVae, materialVaeRoles, resolveBatchPrompts, setActiveRun,
  withFactoryVideoLora, withGenPreset, withLoraField,
  withMaterialPaths, withMaterialVaeFields, withModelField, withSizeFields, withVideoModeFields,
} from './tooldefs/gen.ts'
import * as paths from '../paths.ts'
import * as prompts from '../prompts.ts'
import * as recipes from '../recipes.ts'
import * as skills from '../skills.ts'
import { LIST_LIMIT, MAX_TASKS, listTasks } from '../task_center.ts'
import { statusPayload } from '../startup.ts'
import { engineVersion } from '../engine_version.ts'
import type { StudioService } from '../../kernel/studio.ts'




export function argsDigest(args: unknown): string {
  return crypto.createHash('sha256').update(JSON.stringify(args ?? {}), 'utf8').digest('hex').slice(0, 16)
}

/** 审计文件落点（写侧 auditToolCall 与读侧 readAudit 共用一份）：`<数据根>/logs/agent-audit.jsonl`。 */
export function auditPath(): string {
  return path.join(paths.logsDir(), 'agent-audit.jsonl')
}

/** 审计落盘：失败只 warn（审计不是工具的成功判据）。 */
export function auditToolCall(
  tool: string,
  ok: boolean,
  code: string,
  ms: number,
  args: unknown,
  detail?: Record<string, unknown>,
): void {
  const row: Record<string, unknown> = { ts: new Date().toISOString(), tool, ok, code, ms, args: argsDigest(args) }
  if (detail !== undefined) row.detail = detail
  const line = `${JSON.stringify(row)}\n`
  try {
    fs.mkdirSync(paths.logsDir(), { recursive: true })
    fs.appendFileSync(auditPath(), line, 'utf8')
  } catch {
    console.warn('[agent] audit append failed (tool not crashed)')
  }
}

/** 审计读侧（设置页「Agent」档入口）：新在前 + limit / offset 分页。
 *  文件不在 = 零条（还没调用过，不是错）；读不出的行跳过并计 skipped（明账，不静默）。
 *  entries 原样交回（写侧 auditToolCall 是唯一写家，形状由它保证）；args 是摘要不是原文。 */
export function readAudit(limit: number, offset = 0): {
  entries: Record<string, unknown>[]
  total: number
  skipped: number
  limit: number
  offset: number
  path: string
} {
  let text = ''
  try {
    text = fs.readFileSync(auditPath(), 'utf8')
  } catch { /* 文件还没落过：零审计是常态 */ }
  const rows: Record<string, unknown>[] = []
  let skipped = 0
  for (const line of text.split('\n')) {
    const trimmed = line.trim()
    if (!trimmed) continue
    try {
      const parsed: unknown = JSON.parse(trimmed)
      if (parsed !== null && typeof parsed === 'object' && !Array.isArray(parsed)) {
        rows.push(parsed as Record<string, unknown>)
      } else {
        skipped += 1
      }
    } catch {
      skipped += 1
    }
  }
  return {
    entries: rows.slice().reverse().slice(offset, offset + limit),
    total: rows.length,
    skipped,
    limit,
    offset,
    path: auditPath(),
  }
}

async function capsOf(svc: StudioService): Promise<Record<string, unknown>> {
  return buildCaps(svc.engine ? await svc.engine.manifest() : null, llmReady()) as unknown as Record<string, unknown>
}







export const BUILTIN_TOOLS: AgentTool[] = [
  // 域定义块一家一文件（tooldefs/）：生成 / 生成预设 / 素材 / provider / 终端五域挂在这里，新增域照此加挂。
  ...GEN_TOOLS,
  ...GEN_PRESET_TOOLS,
  ...MEDIA_TOOLS,
  ...PROVIDER_TOOLS,
  ...SHELL_TOOLS,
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
    name: 'studio_recipes_load',
    description: '取一份配方的导演 spec（与 POST /studio/recipes/director_spec 同构）：'
      + '后端把配方 assets/ 复制进 input/ 后交回引擎可用的相对名 —— segments[]（index / prompt / duration_sec / mode / ref_input / refs / results）'
      + '+ shared + identity_images（有才写）。镜头表存成配方后从这里读回。',
    inputSchema: { type: 'object', properties: { name: { type: 'string', description: '配方名' } }, required: ['name'] },
    run: async (_svc, args) => {
      try {
        return { spec: recipes.directorSpec(String(args.name ?? '')) }
      } catch (exc) {
        // mcp 那层只接 AgentToolError：RecipeError 同码转抛，与路由逐字同源
        if (exc instanceof recipes.RecipeError) throw new AgentToolError('recipes_spec_rejected', exc.message)
        throw exc
      }
    },
  },
  {
    name: 'studio_storyboard_shots',
    description: '故事板镜头表（只读类）：把想法 / 剧本 / 梗概拆成结构化镜头表 —— 与 POST /studio/llm/storyboard 同构。'
      + '回 shots[]（plot / size / camera / duration_sec）+ raw 原文 + model / usage 明账；'
      + '坏 JSON 显式 llm_storyboard_invalid，不静默回落散文。镜头表喂画布故事板节点（metadata.shots）或配方段；不落盘。',
    inputSchema: {
      type: 'object',
      properties: {
        prompt: { type: 'string', description: '想法 / 剧本 / 梗概' },
        skill: { type: 'string', description: '系统位技能 id（可空）' },
        system: { type: 'string', description: '调用方临时附加的系统位（可空）' },
        model: { type: 'string', description: '模型名（空 = 配置档）' },
      },
      required: ['prompt'],
    },
    run: async (_svc, args) => {
      try {
        const prompt = promptOf(args)
        const cfg = loadConfig()
        requireKey(cfg)
        const out = await chat(
          cfg,
          buildMessages(prompt, systemFor('storyboard_shots', String(args.skill ?? ''), String(args.system ?? ''))),
          String(args.model ?? ''),
        )
        return {
          shots: parseStoryboardShots(out.text),
          raw: out.text.slice(0, REPLY_CHARS_MAX),
          model: out.model,
          usage: out.usage,
        }
      } catch (exc) {
        // mcp 那层只接 AgentToolError（别的照旧掀桌）：LlmError 同码转抛，与路由逐字同源
        if (exc instanceof LlmError) throw new AgentToolError(exc.code, exc.message)
        throw exc
      }
    },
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
    description: '任务队列 + 历史（limit 钳 1...200，坏值回落默认不炸；page 按落点页过滤，空 = 全部）：与 GET /studio/tasks 同构。',
    inputSchema: {
      type: 'object',
      properties: {
        limit: { type: 'integer', description: '条数，缺省 48' },
        page: { type: 'string', description: '落点页过滤（image / video；空 = 全部）' },
      },
    },
    run: async (_svc, args) => {
      // 参照实现吃 int()：坏值回落默认，不炸这一发（与路由逐字同口径，不是 strictInt）。
      const text = String(args.limit ?? String(LIST_LIMIT)).trim()
      const parsed = /^[+-]?\d+$/.test(text) ? parseInt(text, 10) : LIST_LIMIT
      const limit = Math.max(1, Math.min(parsed, MAX_TASKS))
      const page = String(args.page ?? '').trim()
      return { rows: listTasks(limit, page), limit, page }
    },
  },
  {
    name: 'studio_models_list',
    description: '模型库清单（含签名缓存与引擎就绪位；lite=1 紧凑形状）：与 GET /studio/models 同构。'
      + '带过滤位时只回命中行，不再整份清单灌上下文：query（name / rel / dir / family / role / quant 子串，'
      + '不分大小写）、family / role / quant 精确档（不分大小写）、limit 截断；matched / total / truncated 明账。',
    inputSchema: {
      type: 'object',
      properties: {
        lite: { type: 'boolean', description: '紧凑形状，缺省 false' },
        query: { type: 'string', description: '子串过滤：name / rel / dir / family / role / quant，不分大小写' },
        family: { type: 'string', description: '家族精确档（不分大小写）' },
        role: { type: 'string', description: '角色精确档（dit / te / vae / lora 一类）' },
        quant: { type: 'string', description: '量化精确档（int8 / fp8 / bf16 一类）' },
        limit: { type: 'integer', description: '命中行截断（缺省不截）' },
      },
    },
    resultMaxChars: 8000,
    run: async (svc, args) => {
      const lite = args.lite === true || ['1', 'true', 'yes'].includes(String(args.lite ?? '').toLowerCase())
      const listing = (await modelFamilies.listingCached(svc.engine, lite)) as Record<string, unknown>
      const rows = (listing.models ?? []) as Array<Record<string, unknown>>
      const q = String(args.query ?? '').trim().toLowerCase()
      const fam = String(args.family ?? '').trim().toLowerCase()
      const role = String(args.role ?? '').trim().toLowerCase()
      const quant = String(args.quant ?? '').trim().toLowerCase()
      const limitRaw = Number(args.limit ?? 0)
      const limit = Number.isFinite(limitRaw) && limitRaw > 0 ? Math.floor(limitRaw) : 0
      if (q === '' && fam === '' && role === '' && quant === '' && limit === 0) return listing
      // 共享引用不许就地改：命中行另起一份，汇总账重算给命中那一份。
      const hits = rows.filter((row) => {
        const hay = [row.name, row.rel, row.dir, row.family, row.engine_family, row.role, row.quant]
          .map((value) => String(value ?? '').toLowerCase())
        if (q !== '' && !hay.some((text) => text.includes(q))) return false
        if (fam !== '' && String(row.family ?? row.engine_family ?? '').toLowerCase() !== fam) return false
        if (role !== '' && String(row.role ?? '').toLowerCase() !== role) return false
        if (quant !== '' && String(row.quant ?? '').toLowerCase() !== quant) return false
        return true
      })
      const cut = limit > 0 && hits.length > limit ? hits.slice(0, limit) : hits
      return {
        success: true,
        model_root: listing.model_root ?? '',
        engine_ready: listing.engine_ready ?? false,
        models: cut,
        matched: hits.length,
        total: rows.length,
        truncated: cut.length < hits.length,
        filter: { query: String(args.query ?? ''), family: String(args.family ?? ''), role: String(args.role ?? ''), quant: String(args.quant ?? ''), limit: limit || null },
      }
    },
  },
  {
    name: 'studio_models_gaps',
    description: '模型缺口清单（引擎侧 catalog × 本机清单；引擎没就绪也回）：逐家族缺几发 / 必需缺几发 / 约多少 GB + 逐条双源来源。挑中后 studio_model_fetch 取件。',
    inputSchema: { type: 'object', properties: {} },
    run: async (svc) => {
      const listing = await modelFamilies.listingCached(svc.engine, false)
      const manifest = svc.engine === null
        ? null
        : await svc.engine.manifest().catch(() => null) as { families?: Record<string, unknown> } | null
      return scanGaps(listing, undefined, manifest?.families ?? null) as unknown as Record<string, unknown>
    },
  },
  {
    name: 'studio_model_hub_state',
    description: '取件 hub 状态（在跑一条 + 队列 + 已补历史 + 设置 + 模型根）：轮询读侧；取件不吃引擎，引擎没就绪照样回。',
    inputSchema: { type: 'object', properties: {} },
    run: async () => ({
      model_root: paths.modelRoot(),
      settings: modelHub.publicSettings(modelHub.loadSettings()),
      ...modelHub.snapshot(),
    }),
  },
  {
    name: 'studio_model_fetch',
    description: '取件（写闸；入队：一次一条接力下、有断点续；批量任一条被拒整批不动）。'
      + '`family` = 按家族一键补缺（缺口扫描里该家族缺的、有精确源的条目自动入队）；`item_ids` 点名批量。'
      + '回 hub 状态（在跑 + 队列）；进度轮 studio_model_hub_state。生成失败 model_required / model_not_found 后走这条重试。',
    inputSchema: {
      type: 'object',
      properties: {
        item_ids: { type: 'array', items: { type: 'string' }, description: '点名批量取件（缺口清单 item id；单发也走这里）' },
        family: { type: 'string', description: '按家族一键补缺（缺的且有精确源的条目入队；整仓浏览条目进不了批量）' },
      },
    },
    run: async (svc, args) => {
      requireWrites(svc)
      const settings = modelHub.loadSettings()
      let ids = Array.isArray(args.item_ids) ? args.item_ids.map(String) : []
      const family = String(args.family ?? '').trim().toLowerCase()
      if (ids.length === 0 && family !== '') {
        // 按家族补缺：单份解析（resolveFamilyGapIds 与 hub 路由 / 能力面共用，不抄第二份）。
        ids = await modelHub.resolveFamilyGapIds(svc.engine, family)
      }
      if (ids.length === 0) {
        return { success: true, fetched: [], note: '没有可入队的缺件（未给 item_ids / family，或该家族缺的条目都无精确源）' }
      }
      const state = await modelHub.startBatch({ item_ids: ids }, settings)
      return { success: true, fetched: ids, ...state }
    },
  },
  {
    name: 'studio_models_scan',
    description: '重扫模型根（写闸）：清家族缓存（all = 全清含已认出的）并重读清单——手动放过权重后走这枚。',
    inputSchema: {
      type: 'object',
      properties: { all: { type: 'boolean', description: '全清（缺省只清未认出的）' } },
    },
    run: async (svc, args) => {
      requireWrites(svc)
      const all = args.all === true
      const cleared = modelFamilies.clearFamilyCache(null, all)
      if (cleared.code !== null && cleared.code !== undefined && cleared.code !== '') {
        throw new AgentToolError(cleared.code, cleared.message ?? '')
      }
      modelFamilies.invalidateListing()
      const listing = await modelFamilies.listingCached(svc.engine, false)
      return { success: true, cleared: cleared.cleared, kept: cleared.kept, all, listing } as Record<string, unknown>
    },
  },
  {
    name: 'studio_engine_restart',
    description: '重启引擎（写闸；监控页按钮同入口）：杀旧子进程、重挑端口、重拉一程；立刻回，就绪走启动面。',
    inputSchema: { type: 'object', properties: {} },
    run: async (svc) => {
      requireWrites(svc)
      const link = svc.engineLink
      if (link === null) {
        throw new AgentToolError('engine_unavailable', '引擎链接未建立：重启入口在服务拉起引擎前不可用')
      }
      await link.restart()
      return { restarted: true }
    },
  },
  {
    name: 'studio_turbo',
    description: '加速档清单（与页面一键 chip 同一张表：蒸馏权重 / 采样核 / 调度器 / 步数窗口 / 步间缓存 / 出厂 LoRA 配对）：定义 + 按家族的可用性（manifest 声明 × 本机候选，摆不出的说破原因）。挑中后用生成工具的 `turbo` 位展开。',
    inputSchema: {
      type: 'object',
      properties: { family: { type: 'string', description: '判这一家的可用性（缺省只回定义表）' } },
    },
    run: async (svc, args) => {
      const family = String(args.family ?? '').trim()
      const { fam, rows, loaded } = await turboContext(svc, family)
      const defs = TURBO_TABLE.map((def) => ({
        id: def.id,
        label: def.label,
        title: def.title,
        roles: def.roles,
        clears: def.clears,
        ...(def.sampler !== undefined ? { sampler: def.sampler } : {}),
        ...(def.scheduler !== undefined ? { scheduler: def.scheduler } : {}),
        ...(def.stepCache !== undefined ? { step_cache: def.stepCache } : {}),
      }))
      return family === ''
        ? { turbos: defs }
        : { turbos: defs, family, options: TURBO_TABLE.map((def) => turboOptionOf(def, fam, rows, loaded, family)) }
    },
  },
  {
    name: 'studio_continuation_record',
    description: '成片 → 续接记录 id（与结果卡「续接此段」同一本账：盘上记录 store，引擎重启后照查；'
      + 'null = 没记录 / 已逐出，续不了这段）。拿到后进 studio_gen_video 的 continue_from。',
    inputSchema: {
      type: 'object',
      properties: {
        name: { type: 'string', description: '成片名（产物根内相对名；链上才有记录，外部视频续不了）' },
      },
      required: ['name'],
    },
    run: async (svc, args) => {
      const name = String(args.name ?? '').trim()
      if (name === '') throw new AgentToolError('name_required', 'name 必填（成片名）')
      const outcome = await forwardEngine(svc, 'GET', `continuation/record?name=${encodeURIComponent(name)}`)
      const err = engineErrorOf(outcome)
      if (err !== null) throw err
      const body = outcome.body as { record_id?: string | null } | null
      return { name, record_id: body?.record_id ?? null }
    },
  },
  {
    name: 'studio_artifact_request',
    description: '读产物内嵌的 request（结果卡「复用参数 / 查看 request」同一读侧）：媒体 id 或产物名 → '
      + '内嵌 request 原样（产物就是契约）。拿到后挑字段重跑 studio_gen_image / studio_gen_video，或整份照发。',
    inputSchema: {
      type: 'object',
      properties: {
        id: { type: 'string', description: '媒体 id（output/… / gallery/… 等根内坐标）' },
        name: { type: 'string', description: '产物名（产物根内相对名；等价 id=output/<name>）' },
      },
    },
    run: async (_svc, args) => {
      const name = String(args.name ?? '').trim()
      const id = name !== '' ? `output/${name}` : String(args.id ?? '').trim()
      if (id === '') throw new AgentToolError('id_required', 'id 或 name 给一个（媒体 id / 产物名）')
      const resolved = media.resolveId(id)
      if (!resolved.ok) throw new AgentToolError(resolved.code, resolved.message)
      const ext = path.extname(resolved.target).toLowerCase()
      if (!provenance.SUPPORTED_EXTS.has(ext)) {
        throw new AgentToolError('media_provenance_type_unsupported',
          `出处只认内嵌过元数据的产物（.png / .mp4 / .mov / .m4v）：${ext || '(无扩展名)'}`)
      }
      const env = await provenance.readProvenance(resolved.target)
      if (env === null) {
        throw new AgentToolError('provenance_unavailable', `产物没有可读出的出处（未内嵌或载体读不回）：${resolved.rel}`)
      }
      return { id: `${resolved.rootId}/${resolved.rel}`, request: env.request }
    },
  },
  {
    name: 'studio_settings_get',
    description: '设置只读子集（白名单键，不含任何密钥位）：与 GET /studio/settings 同构；写设置不在 agent 面（用户决定）。',
    inputSchema: { type: 'object', properties: {} },
    run: async (svc) => svc.config.current() as Record<string, unknown>,
  },
  {
    name: 'studio_logs',
    description: '诊断日志环（监控页「日志」面板同源）：最近 N 条（旧的在前）+ 落盘路径；作业表里的错误码在这份账里翻得到出处。',
    inputSchema: {
      type: 'object',
      properties: { tail: { type: 'integer', description: '条数（1-500，缺省 80）' } },
    },
    resultMaxChars: 8000,
    run: async (_svc, args) => {
      const raw = Number(args.tail ?? 80)
      const tail = Number.isFinite(raw) ? Math.max(1, Math.min(500, Math.trunc(raw))) : 80
      return { lines: logTail(tail), path: logFilePath() } as Record<string, unknown>
    },
  },
  {
    name: 'studio_telemetry',
    description: '逐卡遥测（NVML 优先、nvidia-smi 兜底，都没有 source=unavailable）：显存/温度/功耗/时钟/利用率——监控页读数读侧。',
    inputSchema: { type: 'object', properties: {} },
    run: async () => (await telemetryPayload()) as unknown as Record<string, unknown>,
  },
  {
    name: 'studio_memory',
    description: '服务进程内存读数（驱动级显存/内存；读不出给 null，不编数）：队列面板读数条读侧。',
    inputSchema: { type: 'object', properties: {} },
    run: async () => (await memoryPayload()) as unknown as Record<string, unknown>,
  },
  {
    name: 'studio_skills_list',
    description: '技能池清单（custom + presets 两池、不含正文；行带 id / 标题 / 分类 / 标签 / 默认参数）：与 GET /studio/skills 同构。先列再挑，挑中用 studio_skills_load 取正文。',
    inputSchema: { type: 'object', properties: {} },
    run: async () => ({
      skills: skills.scanSkills(),
      max: skills.MAX_SKILLS,
      categories: [...skills.CATEGORIES],
      gen_categories: [...skills.GEN_CATEGORIES],
      skills_dir: skills.skillsRoot(),
      presets_dir: skills.poolDir('presets'),
      custom_dir: skills.poolDir('custom'),
    }),
  },
  {
    name: 'studio_skills_load',
    description: '取单条技能全行（正文 body + 默认参数 defaults）：与 POST /studio/skills/load 同码。拿到后组提示词照正文的构图 / 词表 / 校验 / 输出格式做；defaults 并入生成工具入参，目标里显式给的参数优先。',
    inputSchema: {
      type: 'object',
      properties: { id: { type: 'string', description: '技能 id（池内目录名）' } },
      required: ['id'],
    },
    run: async (_svc, args) => {
      try {
        return { skill: skills.loadSkill(args.id) }
      } catch (exc) {
        if (exc instanceof skills.SkillError) throw new AgentToolError(exc.code, exc.message)
        throw exc
      }
    },
  },

  // ---------------- 3.3 写操作（agent_writes 总闸；关 = 显式拒，不静默） ----------------
  {
    name: 'studio_prompts_save',
    description: '存一条自定义提示词（写闸）：与 POST /studio/prompts/save 同构（201 行原样回）。',
    inputSchema: {
      type: 'object',
      properties: {
        name: { type: 'string', description: '池内相对名' },
        text: { type: 'string', description: '正文' },
        source: { type: 'string', description: 'custom 或 video，缺省 custom' },
      },
      required: ['name', 'text'],
    },
    run: async (svc, args) => {
      requireWrites(svc)
      return prompts.savePrompt(args.name, args.text ?? args.prompt ?? '', String(args.source ?? 'custom').trim().toLowerCase()) as Record<string, unknown>
    },
    auditDetail: (result) => ({ name: result.name ?? '', saved: true }),
  },
  {
    name: 'studio_prompts_delete',
    description: '删一条自定义提示词（写闸；正文 / 封面 / 指针一起收）：与 POST /studio/prompts/delete 同构。',
    inputSchema: { type: 'object', properties: { name: { type: 'string' } }, required: ['name'] },
    run: async (svc, args) => {
      requireWrites(svc)
      const name = String(args.name ?? '').trim()
      if (!name) throw new AgentToolError('prompts_name_missing', 'name 不能为空')
      return prompts.deletePrompt(name) as Record<string, unknown>
    },
    auditDetail: (result, args) => ({ name: args.name, removed: result.removed ?? result }),
  },
  {
    name: 'studio_recipes_save',
    description: '存一份配方（写闸；入参即配方体）：与 POST /studio/recipes/save 同构。',
    inputSchema: { type: 'object', properties: { name: { type: 'string', description: '配方名' } }, required: ['name'] },
    run: async (svc, args) => {
      requireWrites(svc)
      return recipes.saveRecipe(args) as Record<string, unknown>
    },
    auditDetail: (result) => ({ name: result.name ?? '', saved: true }),
  },
  {
    name: 'studio_recipes_delete',
    description: '删一份自定义配方（写闸）：与 POST /studio/recipes/delete 同构。',
    inputSchema: { type: 'object', properties: { name: { type: 'string' } }, required: ['name'] },
    run: async (svc, args) => {
      requireWrites(svc)
      const removed = recipes.deleteRecipe(String(args.name ?? ''))
      return { name: args.name ?? '', removed }
    },
    auditDetail: (result) => ({ name: result.name, removed: result.removed }),
  },
  {
    name: 'studio_canvas_save',
    description: '整份存画布工程（写闸；入参即工程形状，节点 / 连线越限引擎侧显式拒）：与 POST /studio/canvas/save 同构。',
    inputSchema: { type: 'object', properties: { id: { type: 'string', description: '工程 id（新建可缺省）' } } },
    run: async (svc, args) => {
      requireWrites(svc)
      return canvas.canvasSave(args) as Record<string, unknown>
    },
    auditDetail: (result) => ({ id: result.id ?? '', nodes: Array.isArray(result.nodes) ? result.nodes.length : -1 }),
  },
  {
    name: 'studio_canvas_delete',
    description: '删一份画布工程（写闸）：与 POST /studio/canvas/delete 同构。',
    inputSchema: { type: 'object', properties: { id: { type: 'string' } }, required: ['id'] },
    run: async (svc, args) => {
      requireWrites(svc)
      const id = String(args.id ?? '')
      const existedBefore = canvas.canvasList().some((project) => project.id === id)
      const result = canvas.canvasDelete(args) as Record<string, unknown>
      return { ...result, existed_before: existedBefore }
    },
    auditDetail: (result, args) => ({ id: args.id, existed_before: result.existed_before }),
  },
]

/* ---------------- 工具家族表（运行级工具范围，P3） ----------------
 * 每枚工具恰好一个家族 —— 家族表是运行级 scope 闸的判据（loop.ts 执行点闸）：
 *   read    tools.ts 只读批 + 素材 list/text + 生成预设 list + provider 状态面
 *           + 技能 / info / caps / tasks / telemetry / memory 等全部只读枚举；
 *   gen     tooldefs/gen.ts 全部（四发生成 + preview + 会话装载卸载 + 三枚 job）；
 *   write   tools.ts 写批（prompts / recipes / canvas 存取删 + model_fetch / models_scan /
 *           engine_restart）+ gen_presets_save / _delete + 素材 take / delete / upload
 *           + studio_tela_serve / studio_comfyui；
 *   shell   studio_shell / studio_shell_bg；
 *   ext     扩展工具缺省（加载器收账处定，manifest 不加新字段）。
 * gen / shell 两族按域定义块整块归（GEN_TOOLS / SHELL_TOOLS 全枚），
 * write 按名表（含只读名撞写闸的例外逐枚列死），其余缺省 read（最窄）。 */

const GEN_FAMILY_NAMES = new Set(GEN_TOOLS.map((tool) => tool.name))
const SHELL_FAMILY_NAMES = new Set(SHELL_TOOLS.map((tool) => tool.name))
const WRITE_FAMILY_NAMES = new Set([
  'studio_prompts_save', 'studio_prompts_delete',
  'studio_recipes_save', 'studio_recipes_delete',
  'studio_canvas_save', 'studio_canvas_delete',
  'studio_model_fetch', 'studio_models_scan', 'studio_engine_restart',
  'studio_gen_presets_save', 'studio_gen_presets_delete',
  'studio_media_take', 'studio_media_delete', 'studio_media_upload',
  'studio_tela_serve', 'studio_comfyui',
])

/** 家族归属（恰好一枚）：gen / shell / write 三表认名，其余缺省 read。 */
export function toolFamilyOf(name: string): ToolFamily {
  if (GEN_FAMILY_NAMES.has(name)) return 'gen'
  if (SHELL_FAMILY_NAMES.has(name)) return 'shell'
  if (WRITE_FAMILY_NAMES.has(name)) return 'write'
  return 'read'
}

/** 给注册表整份派家族（内置批在挂载时派一次；已带 family 的不覆盖）。 */
function assignToolFamilies(tools: AgentTool[]): void {
  for (const tool of tools) {
    if (tool.family === undefined) tool.family = toolFamilyOf(tool.name)
  }
}

assignToolFamilies(BUILTIN_TOOLS)

/* ---------------- 扩展工具登记（加载器填充；撞名拒在加载器那侧，收进来的都是净名） ---------------- */

let extTools: AgentTool[] = []

/** 加载器每轮 reload 收账后整份写入（空数组 = 没有扩展工具）。
 *  扩展工具缺省 ext 族（manifest 不加新字段；信任观见 docs/extensions.md）：
 *  已声明 family 的认它自己的，没声明的一律落 ext。 */
export function setExtAgentTools(tools: AgentTool[]): void {
  for (const tool of tools) {
    if (tool.family === undefined) tool.family = 'ext'
  }
  extTools = tools
}

/** 当前扩展工具表（只读侧；测试与 /studio/ext/list 记账读它）。 */
export function extAgentTools(): AgentTool[] {
  return extTools
}

/** agent 工具全表面 = 内置 + 扩展：mcp.ts / loop.ts 只认这一份注册表。
 *  扩展工具走同一调用路径 —— 审计与 agent_writes 闸口径自动继承（工具内自调 requireWrites）。 */
export function listAgentTools(): AgentTool[] {
  return extTools.length > 0 ? [...BUILTIN_TOOLS, ...extTools] : BUILTIN_TOOLS
}
