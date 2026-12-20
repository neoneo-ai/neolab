/**
 * 家族装载体量预估（2026-12-16 用户口径）。三个量、各管一件事：
 *
 * - **fileSumMib（要装载的文件大小和 W）**：每角色取出厂码制件、查不到回落该角色最大件
 *   之和（LoRA / adapter 不计）。这是**总footprint** —— 权重可拆驻显存与内存（卸载 /
 *   分页 / 部分驻留），故**可行性判据 = (显存空闲 + 内存空闲) ≥ W**，不是「纯显存 ≥ 模型
 *   大小」（装不下的部分本可以去内存，纯显存判据太严）。
 * - **ditMib（DiT 主生成角色大小，出厂码制）**：DiT **全进显存速度才快**（用户口径
 *   2026-12-16）—— 采样骨干整副驻显存；TE / VAE 只在条件阶段、可卸内存。弹性预留吃它
 *   （N ≥ ditMib）。无 dit / main 角色 = null。
 * - **residentMib（驻留代理 / 显存口径）**：引擎实测峰值预算优先
 *   （`budget_by_quant[tier] ?? budget_peak_mib`，与引擎 `budget_advisory` 同口径，session.py）；
 *   家族没声明才回落文件求和。ditMib 缺席时的回落。
 *
 * 宿主内存准入门槛 floorMib = 驻留代理 + 系统底线（引擎 D4 同口径 max(4 GiB, 5%×总量)）。
 * 引擎没就绪 / 家族不在清单 = null —— 调用方回落 blanket 门槛，明账不静默。
 */
import type { EngineProvider } from './engine_provider.ts'
import * as sysinfo from './sysinfo.ts'

/** LoRA / adapter 角色不计入常驻：缺省装载不挂它们。 */
const NON_RESIDENT_ROLES = new Set(['lora', 'adapter', 'lycoris', 'hypernetwork'])

export interface FamilyRamEstimate {
  family: string
  /** 要装载的文件大小和（MiB，总 footprint）：可行性池化判据吃它。无清单 = null。 */
  fileSumMib: number | null
  /** DiT 主生成角色大小（MiB，出厂码制）：全进显存速度才快，弹性预留吃它。无 dit/main = null。 */
  ditMib: number | null
  /** 驻留代理（MiB，显存口径）：引擎实测峰预算优先，没声明回落文件求和。ditMib 缺席时回落。 */
  residentMib: number
  /** 宿主内存准入门槛（MiB）= 驻留代理 + 系统底线。 */
  floorMib: number
  /** 口径明账：engine-budget-by-quant(q) / engine-budget-peak / default-quant… / role-max…。 */
  basis: string
}

export async function estimateFamilyRam(
  api: EngineProvider | null, family: string, quant?: string, ditFile?: string, lora?: string[],
): Promise<FamilyRamEstimate | null> {
  const name = String(family ?? '').trim().toLowerCase()
  if (!name || api === null) return null
  let entries: Awaited<ReturnType<EngineProvider['models']>>
  try {
    entries = await api.models()
  } catch {
    return null
  }
  let manifest: Record<string, unknown> | null = null
  try {
    manifest = await api.manifest()
  } catch {
    manifest = null
  }
  const families = manifest !== null && typeof manifest.families === 'object' && !Array.isArray(manifest.families)
    ? manifest.families as Record<string, Record<string, unknown>> : {}
  const famDecl = (families[name] ?? {}) as Record<string, unknown>
  const defaultQuant = String(famDecl.default_quant ?? '').trim().toLowerCase()
  // 请求码制优先（用户口径 2026-12-16：码制已知按它精算）——选件优先请求码制、
  // 次出厂码制、再回落该角色最大件。预算同口径吃请求码制（budget_by_quant[req ?? default]）。
  const reqQuant = String(quant ?? '').trim().toLowerCase()
  const quantPriority = [reqQuant, defaultQuant].filter((q, i, a) => q !== '' && a.indexOf(q) === i)
  // 用户只选 DiT 文件（码制由文件 header 派生）——点名文件优先于码制匹配，直接用它的尺寸。
  const ditName = String(ditFile ?? '').trim().toLowerCase()
  // 点名 LoRA（注入 DiT，加驻留显存）——计进 W / ditMib / residentMib。
  const loraPaths = (Array.isArray(lora) ? lora : [])
    .map((p) => String(p ?? '').trim().toLowerCase())
    .filter((p) => p !== '')
  const loraMib = sumLoraMib(entries, loraPaths)

  // 文件求和 W（总 footprint）——池化可行性判据吃它；ditMib（DiT 全驻显存）也从这里取。
  const summed = sumResidentFiles(entries, name, quantPriority, reqQuant, ditName)
  const fileSumMib = summed !== null ? summed.residentMib + loraMib : null
  const ditMib = summed !== null && summed.ditMib !== null ? summed.ditMib + loraMib : null

  // 驻留代理（显存口径）：引擎实测峰预算优先（与 budget_advisory 同口径，吃请求码制），
  // 没声明回落文件求和。点名 LoRA 加进驻留。
  const effQuant = reqQuant || defaultQuant
  const byQuant = famDecl.budget_by_quant
  const byQuantMib = typeof byQuant === 'object' && byQuant !== null && effQuant !== ''
    ? Number((byQuant as Record<string, unknown>)[effQuant])
    : Number.NaN
  const peakMib = Number(famDecl.budget_peak_mib)
  // 显式点了码制 / 文件（2026-12-20 用户口径：跑得动要按所选模型算）而引擎又没给该码制的
  // 实测预算时，所选件求和比家族峰预算更接近真值 —— 峰预算是默认配置那套码制的口径；
  // by_quant 有值时照旧优先（引擎实测比文件求和更准）。basis 明账不混口径。
  const selected = reqQuant !== '' || ditName !== ''
  let residentMib: number
  let basis: string
  if (Number.isFinite(byQuantMib) && byQuantMib > 0) {
    residentMib = Math.round(byQuantMib) + loraMib
    basis = `engine-budget-by-quant(${effQuant})`
  } else if (selected && summed !== null) {
    residentMib = summed.residentMib + loraMib
    basis = summed.basis
  } else if (Number.isFinite(peakMib) && peakMib > 0) {
    residentMib = Math.round(peakMib) + loraMib
    basis = 'engine-budget-peak'
  } else if (summed !== null) {
    residentMib = summed.residentMib + loraMib
    basis = summed.basis
  } else {
    return null
  }
  if (loraMib > 0) basis += `+lora(${loraMib})`

  const mem = sysinfo.memoryPair()
  const totalMib = mem !== null ? mem[1] : 0
  const systemFloor = Math.max(4096, Math.round(totalMib * 0.05))
  return { family: name, fileSumMib, ditMib, residentMib, floorMib: residentMib + systemFloor, basis }
}

/** 点名 LoRA 的 size 和（MiB）：按 path 全名 / basename / name 对上 lora 角色条目。 */
function sumLoraMib(
  entries: Awaited<ReturnType<EngineProvider['models']>>, loraPaths: string[],
): number {
  if (loraPaths.length === 0) return 0
  let giB = 0
  for (const entry of entries) {
    const role = String(entry.role ?? '').trim().toLowerCase() || 'main'
    if (role !== 'lora') continue
    const p = String(entry.path ?? '').trim().toLowerCase()
    const base = (p.split(/[\\/]/).pop() ?? '').trim()
    const nm = String(entry.name ?? '').trim().toLowerCase()
    if (loraPaths.includes(p) || loraPaths.includes(base) || loraPaths.includes(nm)) {
      const gb = Number(entry.size_gb ?? 0)
      if (Number.isFinite(gb) && gb > 0) giB += gb
    }
  }
  return Math.round(giB * 1024)
}

/** 文件求和：每角色按码制优先序（请求码制 → 出厂码制）取件，都查不到才回落该角色最大件。
 *  LoRA / adapter 不计入。无该家族任何有尺寸模型 = null。
 *  ditMib：DiT 主生成角色（dit / main）选中件大小 —— 全进显存速度才快（用户口径）。
 *  ditName：用户点名的 DiT 文件（只选文件、码制由它派生）—— 点名件优先于码制匹配。 */
function sumResidentFiles(
  entries: Awaited<ReturnType<EngineProvider['models']>>, name: string,
  quantPriority: string[], reqQuant: string, ditName: string,
): { residentMib: number; ditMib: number | null; basis: string } | null {
  // 每角色每码制的最大件（只记优先序里的码制）。
  const roleQuantMax = new Map<string, Map<string, number>>()
  const roleMax = new Map<string, number>()
  let ditPickGb: number | undefined
  for (const entry of entries) {
    const fam = String(entry.engine_family ?? '').trim().toLowerCase()
    if (fam !== name) continue
    const role = String(entry.role ?? '').trim().toLowerCase() || 'main'
    if (NON_RESIDENT_ROLES.has(role)) continue
    const gb = Number(entry.size_gb ?? 0)
    if (!Number.isFinite(gb) || gb <= 0) continue
    roleMax.set(role, Math.max(roleMax.get(role) ?? 0, gb))
    const quant = String(entry.quant ?? '').trim().toLowerCase()
    const quantForm = String(entry.quant_form ?? '').trim().toLowerCase()
    for (const q of quantPriority) {
      if (quant === q || quantForm === q) {
        const m = roleQuantMax.get(role) ?? new Map<string, number>()
        m.set(q, Math.max(m.get(q) ?? 0, gb))
        roleQuantMax.set(role, m)
      }
    }
    // 点名 DiT 文件：basename / name 对上就用它的尺寸（用户只选文件）。
    if (ditName !== '' && (role === 'dit' || role === 'main')) {
      const p = String(entry.path ?? '')
      const base = (p.split(/[\\/]/).pop() ?? '').trim().toLowerCase()
      const nm = String(entry.name ?? '').trim().toLowerCase()
      if (base === ditName || nm === ditName) ditPickGb = gb
    }
  }
  const roles = new Set([...roleMax.keys()])
  if (roles.size === 0) return null
  let residentGiB = 0
  const fallbackRoles: string[] = []
  const selectedGiB = new Map<string, number>()
  for (const role of roles) {
    let sel: number | undefined
    if ((role === 'dit' || role === 'main') && ditPickGb !== undefined) {
      sel = ditPickGb
    } else {
      for (const q of quantPriority) {
        const m = roleQuantMax.get(role)
        if (m !== undefined && m.has(q)) {
          sel = m.get(q)
          break
        }
      }
    }
    if (sel === undefined) {
      fallbackRoles.push(role)
      sel = roleMax.get(role) ?? 0
    }
    selectedGiB.set(role, sel)
    residentGiB += sel
  }
  const residentMib = Math.round(residentGiB * 1024)
  // DiT 主生成角色：dit 优先、main 兜底 —— 全进显存速度才快（用户口径 2026-12-16）。
  const ditRole = selectedGiB.has('dit') ? 'dit' : selectedGiB.has('main') ? 'main' : null
  const ditMib = ditRole !== null ? Math.round((selectedGiB.get(ditRole) ?? 0) * 1024) : null
  let basis: string
  if (ditPickGb !== undefined) {
    basis = 'dit-file' + (fallbackRoles.length ? `+fallback(${fallbackRoles.join(',')})` : '')
  } else if (reqQuant !== '') {
    basis = `req(${reqQuant})` + (fallbackRoles.length ? `+fallback(${fallbackRoles.join(',')})` : '')
  } else if (quantPriority.length === 0) {
    basis = 'role-max(no default_quant)'
  } else {
    basis = fallbackRoles.length
      ? `default-quant+fallback(${fallbackRoles.join(',')})`
      : 'default-quant'
  }
  return { residentMib, ditMib, basis }
}