import { HttpEngineProvider } from './src/core/engine_link.ts'

const api = new HttpEngineProvider('http://127.0.0.1:8765')
const manifest = await api.manifest() as Record<string, unknown> | null
const entries = await api.models() as Array<Record<string, unknown>>
const families = manifest !== null && typeof manifest.families === 'object' && !Array.isArray(manifest.families)
  ? manifest.families as Record<string, Record<string, unknown>> : {}

// size lookup by filename basename
const sizeByName = new Map<string, number>()
for (const e of entries) {
  const p = String(e.path ?? '')
  const base = p.split(/[\\/]/).pop() ?? ''
  const gb = Number(e.size_gb ?? 0)
  if (base && Number.isFinite(gb) && gb > 0) sizeByName.set(base.toLowerCase(), gb)
}

console.log('family        media    default_quant  budget_peak_mib  budget_by_quant            role-defaults (file → GiB)')
for (const [fam, f] of Object.entries(families)) {
  const media = String(f.media ?? '')
  const dq = String(f.default_quant ?? '')
  const peak = f.budget_peak_mib !== undefined ? String(f.budget_peak_mib) : '-'
  const bq = f.budget_by_quant !== undefined ? JSON.stringify(f.budget_by_quant) : '-'
  const roles = Array.isArray(f.roles) ? f.roles as Array<Record<string, unknown>> : []
  const roleStr = roles
    .filter((r) => r.required !== false)
    .map((r) => {
      const def = String(r.default ?? '')
      const sz = sizeByName.get(def.toLowerCase())
      return `${String(r.role)}=${def ? def.slice(0, 28) : '?'}${sz !== undefined ? `(${sz})` : '(?)'}`
    })
    .join(' ')
  console.log(`${fam.padEnd(13)} ${media.padEnd(7)} ${dq.padEnd(14)} ${String(peak).padEnd(15)} ${String(bq).padEnd(24)} ${roleStr}`)
}