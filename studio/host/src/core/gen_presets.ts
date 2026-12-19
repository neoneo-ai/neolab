/**
 * 生成预设库：`data/configs/gen_presets.json` 的读写与形状门。
 *
 * 与首页自建卡的预设（home_layout.json 的 `custom[].preset`）形状同（GenParamSeed 同形、
 * 同一道 genSeed 形状门），但存储与路由完全独立：这里是生成页「我的预设」那一库
 * （引导式创建 → 一键钉回），首页那条链路一行不动。
 *
 * 口径：
 * - 读：坏条目**整条丢** + 英文日志一行（首页卡是「卡照留、预设照丢」，这里没有卡可留）。
 * - 写：上限 50 条，满了显式拒（409），不静默丢最旧。
 * - `verify` 可选（引导里试装载 / 试跑通过时落）：host 只收形状与范围，非法整字段显式拒。
 */
import path from 'node:path'
import * as fsutil from './fsutil.ts'
import * as paths from './paths.ts'
import { GEN_PAGES, GEN_PROMPT_MAX, genSeed } from './home_layout.ts'

export const GEN_PRESET_MAX = 50
const GEN_NAME_MAX = 40
const GEN_VERIFY_TUNED_MAX = 4
const GEN_VERIFY_TUNED_KEYS = ['quant', 'width', 'height']
const GEN_VERIFY_MODES = ['load', 'run']

export interface GenPresetVerifyTuned {
  key: string
  from: string
  to: string
  reason: string
}

export interface GenPresetVerify {
  mode: string
  ok: boolean
  ms: number
  tuned: GenPresetVerifyTuned[]
}

export interface GenPresetRow {
  id: string
  name: string
  page: string
  seed: Record<string, unknown>
  prompt: string
  created_ms: number
  verify?: GenPresetVerify
}

export function presetFile(): string {
  return path.join(paths.configsDir(), 'gen_presets.json')
}

/** 读整库：文件缺失 / 坏文件回空表；坏条目逐条丢（英文日志说破是哪一条为什么丢）。 */
export function listPresets(): GenPresetRow[] {
  const stored = fsutil.readJson(presetFile(), 'gen presets')
  if (stored === null) return []
  const list = Array.isArray(stored.presets) ? stored.presets : []
  const out: GenPresetRow[] = []
  for (const item of list) {
    const row = rowOf(item)
    if (row === null) {
      const id = item !== null && typeof item === 'object'
        ? String((item as Record<string, unknown>).id ?? '?') : '?'
      console.warn(`[gen-presets] dropped invalid preset ${id}`)
      continue
    }
    out.push(row)
  }
  return out
}

/** 存一条：先过形状门（问题原样交回给路由当错误消息），再查上限，最后原子落盘。 */
export function savePreset(body: unknown):
  { preset: GenPresetRow } | { code: string; message: string } {
  const src = body !== null && typeof body === 'object' && !Array.isArray(body)
    ? body as Record<string, unknown>
    : null
  if (src === null) return { code: 'preset_body_invalid', message: '预设数据不是一个对象' }
  const name = fsutil.text(src.name, GEN_NAME_MAX)
  if (!name) return { code: 'preset_name_required', message: `预设名字是空的（≤ ${GEN_NAME_MAX} 字）` }
  const page = String(src.page ?? '').trim()
  if (!GEN_PAGES.includes(page)) {
    return { code: 'preset_page_invalid', message: `落点页认不出：${page || '(空)'}（只认 ${GEN_PAGES.join(' / ')}）` }
  }
  const gate = genSeed(src.seed)
  if (gate.seed === null) return { code: 'preset_seed_invalid', message: gate.note }
  const verifyIssue = verifyIssueOf(src.verify)
  if (verifyIssue) return { code: 'preset_verify_invalid', message: verifyIssue }
  const rows = listPresets()
  if (rows.length >= GEN_PRESET_MAX) {
    return { code: 'preset_limit_reached', message: `预设上限 ${GEN_PRESET_MAX} 条：先删一条再存` }
  }
  const preset: GenPresetRow = {
    id: presetIdOf(name),
    name,
    page,
    seed: gate.seed,
    prompt: String(src.prompt ?? '').trim().slice(0, GEN_PROMPT_MAX),
    created_ms: Date.now(),
  }
  const verify = src.verify === null || src.verify === undefined ? null : verifyOf(src.verify)
  if (verify !== null) preset.verify = verify
  fsutil.writeJsonAtomic(presetFile(), { presets: [...rows, preset] })
  return { preset }
}

/** 删一条：删掉了给 true；不在库里给 false（路由 404，不装删过了）。 */
export function deletePreset(id: string): boolean {
  const want = fsutil.safeId(id)
  if (!want) return false
  const rows = listPresets()
  const hit = rows.filter((row) => row.id === want)
  if (!hit.length) return false
  fsutil.writeJsonAtomic(presetFile(), { presets: rows.filter((row) => row.id !== want) })
  return true
}

/** 落盘 id：名字 slug（安全字符）+ 时间戳后缀；slug 认不出（如全中文）落 "preset"。 */
function presetIdOf(name: string): string {
  const slug = name.replace(/[^\p{L}\p{N}_-]+/gu, '_').replace(/^_+|_+$/g, '')
  const safe = fsutil.safeId(slug, 40)
  return `${safe || 'preset'}_${Date.now().toString(36)}`
}

/** 库里一条的守门：id / name / page / seed / created_ms 齐全且形状合格才收，其余整条丢。 */
function rowOf(raw: unknown): GenPresetRow | null {
  if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) return null
  const item = raw as Record<string, unknown>
  const id = fsutil.safeId(item.id)
  const name = fsutil.text(item.name, GEN_NAME_MAX)
  const page = String(item.page ?? '').trim()
  if (!id || !name || !GEN_PAGES.includes(page)) return null
  const gate = genSeed(item.seed)
  if (gate.seed === null) return null
  const created = Number(item.created_ms)
  if (!Number.isFinite(created) || created < 0) return null
  const row: GenPresetRow = {
    id,
    name,
    page,
    seed: gate.seed,
    prompt: String(item.prompt ?? '').trim().slice(0, GEN_PROMPT_MAX),
    created_ms: Math.trunc(created),
  }
  if (item.verify !== null && item.verify !== undefined) {
    if (verifyIssueOf(item.verify)) return null
    row.verify = verifyOf(item.verify)
  }
  return row
}

/** verify 那一格的形状门：非法给问题串（路由整字段显式拒），合格给空串；缺省（没试过）合法。 */
function verifyIssueOf(raw: unknown): string {
  if (raw === null || raw === undefined) return ''
  if (typeof raw !== 'object' || Array.isArray(raw)) return 'verify 不是一个对象'
  const item = raw as Record<string, unknown>
  const mode = String(item.mode ?? '').trim()
  if (!GEN_VERIFY_MODES.includes(mode)) return `verify.mode 认不出：${mode || '(空)'}（只认 ${GEN_VERIFY_MODES.join(' / ')}）`
  if (typeof item.ok !== 'boolean') return 'verify.ok 要是一个布尔'
  const ms = Number(item.ms)
  if (!Number.isFinite(ms) || ms < 0) return 'verify.ms 要是一个非负数'
  const tuned = item.tuned
  if (tuned === null || tuned === undefined) return ''
  if (!Array.isArray(tuned)) return 'verify.tuned 要是一条一条的'
  if (tuned.length > GEN_VERIFY_TUNED_MAX) return `verify.tuned 最多 ${GEN_VERIFY_TUNED_MAX} 条`
  for (const entry of tuned) {
    if (entry === null || typeof entry !== 'object' || Array.isArray(entry)) return 'verify.tuned 的每条要是一个对象'
    const one = entry as Record<string, unknown>
    const key = String(one.key ?? '').trim()
    if (!GEN_VERIFY_TUNED_KEYS.includes(key)) return `verify.tuned 的 key 认不出：${key || '(空)'}（只认 ${GEN_VERIFY_TUNED_KEYS.join(' / ')}）`
    for (const field of ['from', 'to', 'reason'] as const) {
      if (one[field] !== undefined && typeof one[field] !== 'string') return `verify.tuned 的 ${field} 要是字符串`
    }
  }
  return ''
}

/** verify 收下的那一份（形状门已过）：只落词表内的键，缺的格不落。 */
function verifyOf(raw: unknown): GenPresetVerify {
  const item = raw as Record<string, unknown>
  const out: GenPresetVerify = {
    mode: String(item.mode).trim(),
    ok: Boolean(item.ok),
    ms: Math.trunc(Number(item.ms)),
    tuned: [],
  }
  if (Array.isArray(item.tuned)) {
    for (const entry of item.tuned) {
      const one = entry as Record<string, unknown>
      out.tuned.push({
        key: String(one.key ?? '').trim(),
        from: String(one.from ?? '').trim(),
        to: String(one.to ?? '').trim(),
        reason: String(one.reason ?? '').trim(),
      })
    }
  }
  return out
}