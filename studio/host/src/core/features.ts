/**
 * 能力开通状态面（只读聚合；Agent-Reach 渠道 tier 模型的 studio 化）：
 *
 * 行形状 `{id, kind, tier, label, state, detail, action}`：
 * - **tier**：`default`（neolab 引擎）/ `optional`（tela、comfyui、LLM 链）/
 *   `experimental`（扩展——进程内执行，信任观见 docs/extensions.md）；
 * - **state**：provider 腿吃 P1 `probeAllLegs`；LLM 腿吃 `llm.isReady`
 *   （密钥只进不出，读侧只掩码）；扩展吃 `/studio/ext/list` 错误账原样透出；
 *   模型库吃 `model_families.listing`（认出 / 未分类计数，**按需加载不轮询**）；
 * - **action** 两形（开通可动作，2027-01-01 定夺）：
 *   - `{kind: 'fetch_family', family}`——模型家族行有缺件时摆「补缺」钮，点击走
 *     现有 hub 路由 `POST /studio/models/hub/start_batch`（与向导一键补缺、
 *     `studio_model_fetch` 同一条路；用户显式动作，不经 agent 写闸）；
 *   - `{kind: 'jump', href}`——其余行跳现有档深链（provider 的开通本质是配置路径，
 *     起停管理腿已在设置/监控摆着）。
 *
 * 与设置页 `caps` 档（本机能力 = 机器能力位）是两个维度：本面管**功能开通与好坏**。
 * 不静默降级：任何一条腿炸了只落那一行（state 明账），不炸整个聚合。
 */
import * as llm from './llm.ts'
import * as modelFamilies from './model_families.ts'
import { scan as scanGaps } from './model_catalog.ts'
import {
  PROVIDERS, PROVIDER_NEOLAB,
  probeAllLegs, type HealthState, type LegProbe,
} from './providers/index.ts'
import type { StudioService } from '../kernel/studio.ts'

export const FEATURE_TIERS = ['default', 'optional', 'experimental'] as const
export type FeatureTier = (typeof FEATURE_TIERS)[number]

export type FeatureKind = 'provider' | 'llm' | 'ext' | 'models' | 'family'

export type FeatureAction =
  | { kind: 'fetch_family'; family: string }
  | { kind: 'jump'; href: string }

export interface FeatureRow {
  id: string
  kind: FeatureKind
  tier: FeatureTier
  label: string
  state: string
  detail: string
  action: FeatureAction | null
}

/** provider 腿的深链：neolab 走本机能力档（引擎健康在那），外部两家走外部提供方档。 */
function providerHref(id: string): string {
  return id === PROVIDER_NEOLAB ? '#/settings?tab=caps' : '#/settings?tab=providers'
}

function providerLabel(id: string): string {
  return id === PROVIDER_NEOLAB ? 'neolab 引擎' : id
}

function probeDetail(probe: LegProbe): string {
  return [probe.code, probe.message].filter(Boolean).join(' · ')
}

/**
 * 能力状态行聚合（GET /studio/features 的唯一实现）：
 * provider 三腿 + LLM 链 + 扩展逐枚 + 模型库计数 + 模型家族缺口。
 * 单腿炸了只落那一行明账（不炸聚合）；密钥只掩码不出值。
 */
export async function buildFeatureRows(svc: StudioService): Promise<FeatureRow[]> {
  const rows: FeatureRow[] = []

  // ---------------- provider 腿（P1 probeAllLegs 单份） ----------------
  let probes: Array<LegProbe> = []
  try {
    probes = await probeAllLegs(svc)
  } catch {
    probes = []
  }
  for (const probe of probes) {
    const id = String(probe.row.id ?? '')
    rows.push({
      id,
      kind: 'provider',
      tier: id === PROVIDER_NEOLAB ? 'default' : 'optional',
      label: providerLabel(id),
      state: probe.state as HealthState,
      detail: probeDetail(probe),
      action: { kind: 'jump', href: providerHref(id) },
    })
  }
  if (probes.length < PROVIDERS.length) {
    // 聚合兜底炸了（不该发生——probeLeg 内部已收）：缺的腿照旧摆行，state 明账 unknown。
    for (const id of PROVIDERS) {
      if (rows.some((row) => row.id === id)) continue
      rows.push({
        id, kind: 'provider', tier: id === PROVIDER_NEOLAB ? 'default' : 'optional',
        label: providerLabel(id), state: 'unknown', detail: 'probe unavailable',
        action: { kind: 'jump', href: providerHref(id) },
      })
    }
  }

  // ---------------- LLM 链（密钥只进不出，读侧只掩码） ----------------
  try {
    const cfg = llm.loadConfig()
    const ready = llm.isReady(cfg)
    const masked = String(llm.maskKey(cfg.api_key)).trim()
    rows.push({
      id: 'llm',
      kind: 'llm',
      tier: 'optional',
      label: 'LLM 链（增强 · 反推 · 故事板 · 流式生成）',
      state: ready ? 'ok' : 'missing',
      detail: ready
        ? `key ${masked || '(local endpoint)'}`
        : 'LLM 未就绪：设置页「模型（LLM）」填端点与密钥',
      action: { kind: 'jump', href: '#/settings?tab=llm' },
    })
  } catch {
    rows.push({
      id: 'llm', kind: 'llm', tier: 'optional',
      label: 'LLM 链（增强 · 反推 · 故事板 · 流式生成）',
      state: 'unknown', detail: 'llm config unreadable',
      action: { kind: 'jump', href: '#/settings?tab=llm' },
    })
  }

  // ---------------- 扩展（错误账原样透出，不粉饰） ----------------
  if (svc.ext !== null) {
    try {
      const list = svc.ext.list()
      for (const row of list.extensions) {
        rows.push({
          id: `ext:${row.id}`,
          kind: 'ext',
          tier: 'experimental',
          label: String(row.name ?? '') || row.id,
          state: row.loaded ? (row.errors.length > 0 ? 'broken' : 'ok') : 'missing',
          detail: row.errors.join('; '),
          action: { kind: 'jump', href: '#/settings?tab=agent' },
        })
      }
      for (const err of list.errors) {
        rows.push({
          id: `ext:${err.id || '(loader)'}`,
          kind: 'ext',
          tier: 'experimental',
          label: err.id || '(loader)',
          state: 'broken',
          detail: err.error,
          action: { kind: 'jump', href: '#/settings?tab=agent' },
        })
      }
    } catch {
      rows.push({
        id: 'ext:list', kind: 'ext', tier: 'experimental',
        label: '扩展', state: 'unknown', detail: 'ext list unreadable',
        action: { kind: 'jump', href: '#/settings?tab=agent' },
      })
    }
  }

  // ---------------- 模型库计数（与 /studio/models 同源 listingCached；按需不轮询） ----------------
  let listing: Record<string, unknown> = {}
  let gaps: ReturnType<typeof scanGaps> | null = null
  try {
    listing = (await modelFamilies.listingCached(svc.engine, false)) as Record<string, unknown>
    const manifest = svc.engine === null
      ? null
      : await svc.engine.manifest().catch(() => null) as { families?: Record<string, unknown> } | null
    gaps = scanGaps(listing, undefined, manifest?.families ?? null)
  } catch {
    listing = {}
    gaps = null
  }
  const identified = Number(listing.identified ?? 0)
  const unrecognized = Number(listing.unrecognized ?? 0)
  const total = Number(listing.total ?? 0)
  rows.push({
    id: 'models',
    kind: 'models',
    tier: 'default',
    label: '模型库',
    state: listing.engine_ready === true ? 'ok' : 'unknown',
    detail: `认出 ${identified} · 未分类 ${unrecognized} · 共 ${total}`,
    action: { kind: 'jump', href: '#/models' },
  })

  // ---------------- 模型家族（缺件行摆「补缺」钮；与 studio_model_fetch 同一条路） ----------------
  for (const fam of gaps?.families ?? []) {
    const family = String(fam.family ?? '')
    if (!family) continue
    const missing = Number(fam.missing ?? 0)
    const requiredMissing = Number(fam.required_missing ?? 0)
    const missingGb = Number(fam.missing_gb ?? 0)
    rows.push({
      id: `family:${family}`,
      kind: 'family',
      tier: 'default',
      label: family,
      state: missing > 0 ? 'missing' : 'ok',
      detail: missing > 0
        ? `缺 ${missing} 项（必需缺 ${requiredMissing}）· 约 ${missingGb}G`
        : '齐了',
      action: missing > 0
        ? { kind: 'fetch_family', family }
        : { kind: 'jump', href: '#/models' },
    })
  }

  return rows
}