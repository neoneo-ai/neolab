/** 模型件解析：模型根唯一真源（R6）；角色解析成绝对路径喂外部引擎，缺件显式拒。 */
import fs from 'node:fs'
import path from 'node:path'
import { ProviderError, PROVIDER_TELA } from './types.ts'

/** 角色解析：模型根下按角色目录 + 文件名子串找绝对路径；缺件显式拒，不静默挑别的件。
 *  键 = 角色名（roles 元组第一项），不是目录叶子 —— 同目录多角色（vae 里 video/audio）不撞名。 */
export interface ModelResolveOptions {
  modelRoot: string
  /** 每项 = [角色名, 角色目录（相对模型根，'/' 分隔）, 文件名必含子串（小写比较）, 可选 quant_form]。 */
  roles: Array<[string, string, string, string?]>
  /** 角色 → 模型根下相对路径覆盖（2026-12-20：逐角色件可配置）：给了就用覆盖件，
   *  不走 needle 解析；覆盖件不存在显式拒（与缺件同一纪律，不静默挑别的件）。 */
  overrides?: Record<string, string>
}

export function resolveModelPaths(opts: ModelResolveOptions): Record<string, string> {
  const out: Record<string, string> = {}
  for (const [role, dir, needle, quantForm] of opts.roles) {
    const override = String(opts.overrides?.[role] ?? '').trim()
    if (override) {
      const abs = path.join(opts.modelRoot, ...override.split(/[\\/]+/))
      if (!fs.existsSync(abs)) {
        throw new ProviderError({
          code: 'provider_asset_missing',
          message: `覆盖件不存在：${override}`,
          detail: `角色 = ${role}；模型根 = ${opts.modelRoot}`,
          remedy: '覆盖件填模型根下的相对路径；模型根不对就在设置「模型根」填权重库绝对路径',
        }, PROVIDER_TELA)
      }
      out[role] = abs
      continue
    }
    const base = path.join(opts.modelRoot, ...dir.split('/'))
    if (!fs.existsSync(base) || !fs.statSync(base).isDirectory()) {
      throw new ProviderError({
        code: 'provider_asset_missing',
        message: `模型目录不存在：${base}`,
        detail: `角色 = ${dir}；模型根 = ${opts.modelRoot}`,
        remedy: '模型根不对就在设置「模型根」填权重库绝对路径；缺件按缺口面板手动补齐（生成永不自动取件）',
      }, PROVIDER_TELA)
    }
    const hit = fs.readdirSync(base).find((name) => {
      if (!name.toLowerCase().endsWith('.safetensors')) return false
      if (!name.toLowerCase().includes(needle)) return false
      if (quantForm && !name.toLowerCase().includes(quantForm)) return false
      return true
    })
    if (!hit) {
      throw new ProviderError({
        code: 'provider_asset_missing',
        message: `缺资产：${dir}/ 下找不到 *${needle}*${quantForm ? `（${quantForm}）` : ''}`,
        detail: `模型根 = ${opts.modelRoot}`,
        remedy: '按缺口面板手动下载对应件（生成永不自动取件）；或改用 neolab provider',
      }, PROVIDER_TELA)
    }
    out[role] = path.join(base, hit)
  }
  return out
}