/**
 * turbo.ts —— 加速档（turbo）的宿主侧定义表与展开（agent 工具面用）。
 *
 * 这里摆的不是「生成预设」，是**加速参数**的一一套：蒸馏权重角色 / 互斥格 /
 * 采样核 / 调度器 / 步数窗口 / 步间缓存 / 出厂 LoRA 配对——页面侧那颗一键 chip
 * （web `lib/gen-presets.ts`）吃同一张表的 UI 镜像。agent 面不摆 chip：吃展开后的
 * 引擎契约字段（models 角色 / sampler / scheduler / steps / shift / step_cache / lora）。
 * 执法权威仍在引擎 `validate_request`（配对互斥装载前显式拒）。
 * 可用性判定与页面同口径：manifest 声明 × 本机候选（扫描中先禁用说破）。
 */

export interface TurboDef {
  id: string
  label: string
  title: string
  /** 必须挂上的角色权重（本机要有候选才可用）；空 = 纯参数档 */
  roles: string[]
  /** 展开时先清掉的角色格；"lora" = 清掉全部 LoRA */
  clears: string[]
  sampler?: string
  scheduler?: string
  /** 步数取 steps_by_scheduler[scheduler] 窗口里最大的一档 */
  stepsFromWindow?: boolean
  stepCache?: string
  /** 出片验收面 = t2va 风格：带素材显式拒（页面侧是清素材切模式） */
  t2vaOnly?: boolean
  /** 采样核落家族第一档 */
  samplerFirst?: boolean
  /** 步数落家族出厂步数 */
  factorySteps?: boolean
  /** 挂家族出厂默认 LoRA（sampling.default_lora；本机要有候选） */
  defaultLora?: boolean
  /** Plato Keys donor 投影（条件塔换 donor 塔 = 另一种加速）：出片专属 + 家族能力位门控 */
  donorKey?: boolean
  /** 只吃得下出片（donor 投影住出片模型面板扩展档） */
  videoOnly?: boolean
  /** two-pass 精修（首遍半画布 -> 2x 上采样 -> 重噪 -> N 步精修）：出片专属 + 能力位门控 */
  twoPass?: boolean
}

/** 加速档定义表：可用性判不出来的一律不摆（见 turboOptionOf），这里只是定义层。 */
export const TURBO_TABLE: TurboDef[] = [
  {
    id: 'vdn',
    label: 'VDN 加速',
    title: 'VDN 8 步蒸馏：stage 权重 + er_sde + beta + 8 步（与 adapter / LoRA 互斥；仅文生视频）',
    roles: ['vdn_stage'],
    clears: ['adapter', 'lora'],
    sampler: 'er_sde',
    scheduler: 'beta',
    stepsFromWindow: true,
    t2vaOnly: true,
  },
  {
    id: 'pi',
    label: 'Pi 加速',
    title: 'pi-Flow 少步蒸馏：加速 adapter + pi_flow + 2/4 步（DiT 只配 pruned 基座）',
    roles: ['adapter'],
    clears: ['vdn_stage', 'lora'],
    scheduler: 'pi_flow',
    stepsFromWindow: true,
  },
  {
    id: 'pika',
    label: 'Pika 加速',
    title: '出厂配对：家族默认 LoRA（pika fl2va）+ 出厂步数 + euler；清掉 adapter / VDN（与蒸馏档互斥未验收）',
    roles: [],
    clears: ['adapter', 'vdn_stage', 'lora'],
    samplerFirst: true,
    factorySteps: true,
    defaultLora: true,
  },
  {
    id: 'tea',
    label: 'TeaCache 加速',
    title: '步间缓存：跳步复用上一速度场（提速，画质轻微漂移）',
    roles: [],
    clears: [],
    stepCache: 'tea',
  },
  {
    id: 'plato',
    label: 'Plato donor 投影',
    title: '条件塔换 donor 投影塔（plato_key）：TE 侧加速；出片专属，家族要验收 capabilities.plato_keys',
    roles: [],
    clears: [],
    donorKey: true,
    videoOnly: true,
  },
  {
    id: 'two_pass',
    label: 'Two Pass',
    title: 'Two Pass：首遍半画布 -> 2x latent 上采样 -> 重噪 -> N 步精修 @目标画布（提速 + 省显存；v1 路线 simple / 8 步 / %64 画布）；8 步配出厂 pika LoRA',
    roles: [],
    clears: ['adapter', 'vdn_stage', 'lora'],
    samplerFirst: true,
    factorySteps: true,
    defaultLora: true,
    twoPass: true,
    videoOnly: true,
  },
]

export function turboById(id: string): TurboDef | null {
  return TURBO_TABLE.find((def) => def.id === id) ?? null
}

/** 宿主清单行里加速档要用的那几格（与 model_families.ModelRow 子集同形）。 */
export interface TurboRow {
  name: string
  path: string
  dir: string
  role: string
  engine_family: string
  family: string
}

/** donor 投影候选：模型根 `plato_keys/` 直挂的 `*.safetensors`（裸名进请求，与家族侧裸名解析同口径）。 */
export function platoCandidate(rows: TurboRow[]): TurboRow | null {
  for (const row of rows) {
    if (row.role !== 'plato_keys' || row.dir !== 'plato_keys') continue
    if (/\.safetensors$/i.test(row.name)) return row
  }
  return null
}

/** 某角色在本机清单里的候选（取第一发当默认；换哪发由调用方明说，加速档只保证有得钉）。 */
export function roleCandidate(role: string, fam: string, rows: TurboRow[]): TurboRow | null {
  for (const row of rows) {
    if (row.role !== role) continue
    if (role === 'adapter' && fam !== '') {
      if (row.engine_family !== fam && row.family !== fam) continue
    }
    return row
  }
  return null
}

/** 出厂默认 LoRA 候选（sampling.default_lora 模型根相对路径，尾段匹配）。
 *  DiT 是 ref2va 变体时先试配对换名（fl2va -> ref2va），没命中回落声明那一发。 */
export function defaultLoraCandidate(dl: string, rows: TurboRow[], ditName = ''): TurboRow | null {
  const norm = (w: string) => w.replace(/\\/g, '/').toLowerCase()
  const find = (w: string) => rows.find((r) => r.role === 'lora' && norm(r.path).endsWith('/' + w))
  if (ditName.toLowerCase().includes('ref2va')) {
    const hit = find(norm(dl.replace(/fl2va/i, 'ref2va')))
    if (hit !== null && hit !== undefined) return hit
  }
  return find(norm(dl)) ?? null
}

export interface TurboOption {
  id: string
  disabled: boolean
  reason: string
}

/** 一套加速档摆不摆得出来（与页面 presetOptionOf 同口径）：声明 × 本机候选 × 扫描中。 */
export function turboOptionOf(
  def: TurboDef, fam: Record<string, unknown> | null, rows: TurboRow[], loaded: boolean, famId = '',
): TurboOption {
  const sampling = (fam?.sampling ?? {}) as Record<string, unknown>
  const schedulers = (sampling.schedulers as string[] | undefined) ?? []
  const kernels = (sampling.kernels as string[] | undefined) ?? []
  const window = ((sampling.steps_by_scheduler ?? {}) as Record<string, unknown>)[def.scheduler ?? '']
  const winSteps = Array.isArray(window) ? window : []
  for (const role of def.roles) {
    if (!((fam?.roles ?? []) as Array<Record<string, unknown>>).some((r) => r.role === role)) {
      return { id: def.id, disabled: true, reason: '这一家没有声明这个角色' }
    }
    if (loaded && roleCandidate(role, famId, rows) === null) {
      return { id: def.id, disabled: true, reason: '本机没有这个角色的候选权重' }
    }
  }
  if (def.scheduler && (!schedulers.includes(def.scheduler) || winSteps.length === 0)) {
    return { id: def.id, disabled: true, reason: '这一家没有声明这个调度器档' }
  }
  if (def.sampler && !kernels.includes(def.sampler)) {
    return { id: def.id, disabled: true, reason: '这一家没有声明这个采样核' }
  }
  if (def.defaultLora) {
    const dl = String(sampling.default_lora ?? '').trim()
    if (!dl) return { id: def.id, disabled: true, reason: '这一家没有声明出厂默认 LoRA' }
    if (loaded && defaultLoraCandidate(dl, rows) === null) {
      return { id: def.id, disabled: true, reason: '本机没有出厂默认 LoRA 的候选' }
    }
  }
  if (def.id === 'tea' && !((fam?.step_cache_modes ?? []) as string[]).includes('tea')) {
    return { id: def.id, disabled: true, reason: '这一家不支持步间缓存' }
  }
  if (def.donorKey) {
    const caps = (fam?.capabilities ?? {}) as Record<string, unknown>
    if (!caps.plato_keys) return { id: def.id, disabled: true, reason: '这一家没有验收 donor 投影能力位' }
    if (loaded && platoCandidate(rows) === null) {
      return { id: def.id, disabled: true, reason: '本机没有 donor 投影 key 候选' }
    }
  }
  if (def.twoPass) {
    const caps = (fam?.capabilities ?? {}) as Record<string, unknown>
    if (!caps.two_pass) return { id: def.id, disabled: true, reason: '这一家没有验收 Two Pass 能力位' }
  }
  if (!loaded && (def.roles.length || def.defaultLora)) {
    return { id: def.id, disabled: true, reason: '模型列表扫描中…' }
  }
  return { id: def.id, disabled: false, reason: '' }
}

/** 展开结果：引擎契约字段的那几键（models 角色格 / lora / 采样档 / 步数 / shift / 缓存档）。 */
export interface TurboPatch {
  models: Record<string, string>
  lora: Array<{ path: string; strength: number }> | null
  sampler?: string
  scheduler?: string
  steps?: number
  shift?: number
  step_cache?: string
  plato_key?: string
  two_pass?: boolean
}

/** 加速档展开成引擎契约字段：先清互斥格再钉角色候选与采样档（与页面一键设置同序）。 */
export function expandTurbo(
  def: TurboDef, fam: Record<string, unknown> | null, rows: TurboRow[], famId = '',
  ditName = '',
): TurboPatch {
  const sampling = (fam?.sampling ?? {}) as Record<string, unknown>
  const kernels = (sampling.kernels as string[] | undefined) ?? []
  const patch: TurboPatch = { models: {}, lora: null }
  for (const role of def.clears) {
    if (role !== 'lora') patch.models[role] = ''
  }
  for (const role of def.roles) {
    const hit = roleCandidate(role, famId, rows)
    if (hit !== null) patch.models[role] = hit.name
  }
  if (def.clears.includes('lora')) patch.lora = []
  if (def.defaultLora) {
    const hit = defaultLoraCandidate(String(sampling.default_lora ?? '').trim(), rows, ditName)
    if (hit !== null) patch.lora = [{ path: hit.path, strength: 1.0 }]
  }
  if (def.sampler) patch.sampler = def.sampler
  else if (def.samplerFirst) patch.sampler = String(kernels[0] ?? 'euler')
  if (def.scheduler) patch.scheduler = def.scheduler
  if (def.stepsFromWindow && def.scheduler) {
    const win = ((sampling.steps_by_scheduler ?? {}) as Record<string, unknown>)[def.scheduler]
    const steps = Array.isArray(win) ? win.map(Number).filter((n) => Number.isFinite(n) && n >= 1) : []
    if (steps.length) patch.steps = Math.max(...steps)
  } else if (def.factorySteps) {
    const defSteps = Number(sampling.default_steps ?? 0)
    if (defSteps >= 1) patch.steps = defSteps
  }
  const shift = sampling.shift
  if (shift !== undefined && shift !== null) patch.shift = Number(shift)
  if (def.stepCache) patch.step_cache = def.stepCache
  if (def.twoPass) patch.two_pass = true
  if (def.donorKey) {
    const hit = platoCandidate(rows)
    if (hit !== null) patch.plato_key = hit.name
  }
  return patch
}