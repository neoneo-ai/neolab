import { describe, expect, it } from 'vitest'
import { estimateFamilyRam } from '../src/core/family_ram.ts'
import type { EngineProvider } from '../src/core/engine_provider.ts'

function fakeApi(entries: Array<Record<string, unknown>>, manifest: Record<string, unknown> | null = null): EngineProvider {
  return { models: async () => entries as never, manifest: async () => manifest }
}

describe('family_ram：家族装载体量预估', () => {
  it('每角色最大单文件之和为驻留代理（无 manifest 出厂档时）', async () => {
    const est = await estimateFamilyRam(fakeApi([
      { engine_family: 'minimax_h3', size_gb: 20 },
      { engine_family: 'minimax_h3', size_gb: 2 },
      { engine_family: 'z_image', size_gb: 6 },
    ]), 'minimax_h3')
    expect(est?.family).toBe('minimax_h3')
    expect(est?.residentMib).toBe(20 * 1024)
    expect((est?.floorMib ?? 0) > 20 * 1024).toBe(true)
  })

  it('未显式指定码制走家族出厂档（manifest default_quant），不是最大文件', async () => {
    const est = await estimateFamilyRam(fakeApi([
      { engine_family: 'moss', role: 'dit', quant: 'int8', size_gb: 5 },
      { engine_family: 'moss', role: 'dit', quant: 'bf16', size_gb: 10 },
      { engine_family: 'moss', role: 'vae', quant: 'bf16', size_gb: 0.7 },
    ], { families: { moss: { default_quant: 'int8' } } }), 'moss')
    expect(est?.residentMib).toBe(Math.round((5 + 0.7) * 1024))
    expect(String(est?.basis ?? '')).toContain('fallback(vae)')
  })

  it('角色缺出厂档件回落该角色最大件，basis 明账回落角色', async () => {
    const est = await estimateFamilyRam(fakeApi([
      { engine_family: 'moss', role: 'dit', quant: 'int8', size_gb: 5 },
      { engine_family: 'moss', role: 'te', quant: 'fp8', size_gb: 4 },
    ], { families: { moss: { default_quant: 'int8' } } }), 'moss')
    expect(est?.residentMib).toBe(Math.round((5 + 4) * 1024))
    expect(String(est?.basis ?? '')).toContain('fallback(te)')
  })

  it('角色取最大、LoRA / adapter 不计入常驻', async () => {
    const est = await estimateFamilyRam(fakeApi([
      { engine_family: 'moss', role: 'dit', size_gb: 5 },
      { engine_family: 'moss', role: 'dit', size_gb: 5.04 },
      { engine_family: 'moss', role: 'vae', size_gb: 0.3 },
      { engine_family: 'moss', role: 'lora', size_gb: 1.1 },
      { engine_family: 'moss', role: 'adapter', size_gb: 0.4 },
    ]), 'moss')
    expect(est?.residentMib).toBe(Math.round((5.04 + 0.3) * 1024))
  })

  it('引擎没就绪 / 家族不在清单 / 无 size = null（调用方回落 blanket 门槛）', async () => {
    expect(await estimateFamilyRam(null, 'z_image')).toBeNull()
    expect(await estimateFamilyRam(fakeApi([{ engine_family: 'z_image', size_gb: 6 }]), 'nope')).toBeNull()
    expect(await estimateFamilyRam(fakeApi([{ engine_family: 'z_image', size_gb: 0 }]), 'z_image')).toBeNull()
    expect(await estimateFamilyRam(fakeApi([{ engine_family: 'moss', role: 'lora', size_gb: 1.1 }]), 'moss')).toBeNull()
  })

  it('fileSumMib = 要装载的文件大小和（总 footprint，池化可行性判据吃它）', async () => {
    const est = await estimateFamilyRam(fakeApi([
      { engine_family: 'moss', role: 'dit', quant: 'int8', size_gb: 5 },
      { engine_family: 'moss', role: 'vae', quant: 'bf16', size_gb: 0.7 },
    ], { families: { moss: { default_quant: 'int8' } } }), 'moss')
    expect(est?.fileSumMib).toBe(Math.round((5 + 0.7) * 1024))
  })

  it('residentMib 引擎实测峰预算优先：budget_peak_mib（basis 明账）', async () => {
    const est = await estimateFamilyRam(fakeApi([
      { engine_family: 'moss', role: 'dit', quant: 'int8', size_gb: 5 },
    ], { families: { moss: { default_quant: 'int8', budget_peak_mib: 22000 } } }), 'moss')
    expect(est?.residentMib).toBe(22000)
    expect(String(est?.basis ?? '')).toBe('engine-budget-peak')
  })

  it('显式点码制 / 文件：引擎没给该码制实测预算时所选件求和优先于峰预算（2026-12-20 口径）', async () => {
    const entries = [
      { engine_family: 'moss', role: 'dit', quant: 'int8', size_gb: 5 },
      { engine_family: 'moss', role: 'dit', quant: 'bf16', size_gb: 10 },
    ]
    // 点了 int8（峰预算是默认 bf16 那套的口径）：求和吃 int8 件，basis 明账 req(int8)
    const req = await estimateFamilyRam(fakeApi(entries, { families: { moss: { default_quant: 'bf16', budget_peak_mib: 22000 } } }), 'moss', 'int8')
    expect(req?.residentMib).toBe(Math.round(5 * 1024))
    expect(String(req?.basis ?? '')).toContain('req(int8)')
    // 点名 dit 文件同理：用点名件的确切尺寸，不落峰预算
    const named = await estimateFamilyRam(fakeApi(entries, { families: { moss: { default_quant: 'bf16', budget_peak_mib: 22000 } } }), 'moss', '', 'bf16.safetensors')
    expect(named?.residentMib).toBe(Math.round(10 * 1024))
    // 没点东西（默认配置）：峰预算照旧优先 —— 所选口径不波及默认
    const plain = await estimateFamilyRam(fakeApi(entries, { families: { moss: { default_quant: 'bf16', budget_peak_mib: 22000 } } }), 'moss')
    expect(plain?.residentMib).toBe(22000)
  })

  it('residentMib budget_by_quant[tier] 优先于 budget_peak_mib', async () => {
    const est = await estimateFamilyRam(fakeApi([
      { engine_family: 'krea2', role: 'dit', quant: 'int8', size_gb: 13 },
    ], { families: { krea2: { default_quant: 'int8', budget_peak_mib: 18000, budget_by_quant: { int8: 15000 } } } }), 'krea2')
    expect(est?.residentMib).toBe(15000)
    expect(String(est?.basis ?? '')).toBe('engine-budget-by-quant(int8)')
  })

  it('ditMib = DiT 主角色大小（dit 优先）—— 全进显存速度才快', async () => {
    const est = await estimateFamilyRam(fakeApi([
      { engine_family: 'moss', role: 'dit', quant: 'int8', size_gb: 5 },
      { engine_family: 'moss', role: 'te', quant: 'int8', size_gb: 9 },
      { engine_family: 'moss', role: 'vae', size_gb: 0.3 },
    ], { families: { moss: { default_quant: 'int8' } } }), 'moss')
    expect(est?.ditMib).toBe(5 * 1024)
    expect(est?.fileSumMib).toBe(Math.round((5 + 9 + 0.3) * 1024))
  })

  it('ditMib 无 dit 角色时回落 main', async () => {
    const est = await estimateFamilyRam(fakeApi([
      { engine_family: 'x', role: 'main', quant: 'int8', size_gb: 7 },
      { engine_family: 'x', role: 'vae', size_gb: 0.3 },
    ], null), 'x')
    expect(est?.ditMib).toBe(7 * 1024)
  })

  it('reqQuant 优先于出厂码制：点 fp8 就按 fp8 件精算（z_image DiT 5.73G 而非 bf16 11.46G）', async () => {
    const est = await estimateFamilyRam(fakeApi([
      { engine_family: 'z_image', role: 'dit', quant: 'bf16', size_gb: 11.46 },
      { engine_family: 'z_image', role: 'dit', quant: 'fp8', size_gb: 5.73 },
      { engine_family: 'z_image', role: 'te', quant: 'fp8', size_gb: 5.25 },
    ], { families: { z_image: { default_quant: 'bf16' } } }), 'z_image', 'fp8')
    expect(est?.ditMib).toBe(Math.round(5.73 * 1024))
    expect(String(est?.basis ?? '')).toContain('req(fp8)')
  })

  it('ditFile 点名文件优先于码制匹配：点名就用那件的确切尺寸', async () => {
    const est = await estimateFamilyRam(fakeApi([
      { engine_family: 'krea2', role: 'dit', quant: 'int8', size_gb: 13.16, name: 'a_int8.safetensors', path: 'F:/models/krea2/a_int8.safetensors' },
      { engine_family: 'krea2', role: 'dit', quant: 'fp8', size_gb: 12.01, name: 'b_fp8.safetensors', path: 'F:/models/krea2/b_fp8.safetensors' },
    ], { families: { krea2: { default_quant: 'int8' } } }), 'krea2', '', 'b_fp8.safetensors')
    // 点名 b_fp8（12.01）优先于 int8 出厂码制（13.16）→ ditMib = 12.01G、basis 明账 dit-file。
    expect(est?.ditMib).toBe(Math.round(12.01 * 1024))
    expect(String(est?.basis ?? '')).toContain('dit-file')
  })

  it('点名 LoRA 计进 W / ditMib / residentMib（注入 DiT 加驻留），basis 明账 +lora', async () => {
    const entries = [
      { engine_family: 'krea2', role: 'dit', quant: 'int8', size_gb: 13.16, name: 'a_int8.safetensors' },
      { engine_family: 'krea2', role: 'lora', size_gb: 0.3, name: 'style_lora.safetensors', path: 'F:/models/loras/style_lora.safetensors' },
      { engine_family: 'krea2', role: 'lora', size_gb: 0.5, name: 'other_lora.safetensors' },
    ]
    const est = await estimateFamilyRam(fakeApi(entries, { families: { krea2: {} } }),
      'krea2', '', '', ['F:/models/loras/style_lora.safetensors'])
    // 只点 style_lora（0.3G）：W = 13.16 + 0.3；other_lora 没点名不计。
    expect(est?.fileSumMib).toBe(Math.round((13.16 + 0.3) * 1024))
    expect(est?.ditMib).toBe(Math.round((13.16 + 0.3) * 1024))
    expect(est?.residentMib).toBe(Math.round((13.16 + 0.3) * 1024))
    expect(String(est?.basis ?? '')).toContain('+lora(')
  })

  it('点名 LoRA 按 basename / name 也认（路径写法不一）', async () => {
    const est = await estimateFamilyRam(fakeApi([
      { engine_family: 'moss', role: 'dit', quant: 'int8', size_gb: 5 },
      { engine_family: 'moss', role: 'lora', size_gb: 0.2, name: 'depth.safetensors', path: 'F:/models/loras/depth.safetensors' },
    ], { families: { moss: { default_quant: 'int8' } } }), 'moss', '', '', ['depth.safetensors'])
    expect(est?.fileSumMib).toBe(Math.round((5 + 0.2) * 1024))
  })
})