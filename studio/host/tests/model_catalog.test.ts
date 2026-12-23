import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import * as paths from '../src/core/paths.ts'
import {
  catalogPath, loadCatalog, matchItem, scan,
} from '../src/core/model_catalog.ts'
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

describe('model_catalog（参照实现 model_catalog.py 的判据镜像）', () => {
  let env: EnvSnapshot
  let tmp: string
  let lab: string

  beforeEach(() => {
    env = snapshotEnv()
    tmp = makeTmpDir('catalog-')
    process.env.NEO_STUDIO_DATA = tmp
    // 假引擎仓库：catalog 真源吃 engineSrcRoot 解析链
    lab = path.join(tmp, 'lab')
    fs.mkdirSync(path.join(lab, 'src', 'neolab', 'core', 'catalog'), { recursive: true })
    process.env.NEO_ENGINE_LAB = lab
    paths.resetPathCache()
  })

  afterEach(() => {
    restoreEnv(env)
    paths.resetPathCache()
    rmTmp(tmp)
  })

  function writeCatalog(doc: unknown): string {
    const file = catalogPath()
    fs.writeFileSync(file, JSON.stringify(doc), 'utf8')
    return file
  }

  function entry(overrides: Record<string, unknown> = {}): Record<string, unknown> {
    return {
      id: 'dit-main',
      family: 'qwen21',
      role: 'dit',
      kind: 'main',
      category: 'diffusion_models/QwenImage2.1',
      files: ['qwen21-main.safetensors'],
      sources: [{ source: 'modelscope', repo: 'A/B', path: 'x/main.safetensors', size_bytes: 10 }],
      ...overrides,
    }
  }

  it('catalogPath：引擎仓库 src 下的真源位置', () => {
    expect(catalogPath()).toBe(path.join(lab, 'src', 'neolab', 'core', 'catalog', 'models.json'))
  })

  it('loadCatalog：清单不在 → catalog_missing 显式报码', () => {
    const payload = loadCatalog()
    expect(payload.success).toBe(false)
    expect(payload.code).toBe('catalog_missing')
    expect(payload.items).toEqual([])
    expect(payload.path).toBe(catalogPath())
  })

  it('loadCatalog：坏条目跳过并登记 warnings，重复 id 只留第一发', () => {
    writeCatalog({
      version: 2,
      items: [
        entry(),
        'not-an-object',
        entry({ id: 'no-family', family: '' }), // 缺字段
        entry({ files: [] }), // 没有文件名
        entry(), // 与第一发同 id → 重复
      ],
    })
    const payload = loadCatalog()
    expect(payload.success).toBe(true)
    expect(payload.version).toBe(2)
    expect(payload.items).toHaveLength(1)
    expect(payload.items[0].id).toBe('dit-main')
    expect(payload.warnings).toContain('第 2 条不是对象')
    expect(payload.warnings.some((w) => w.includes('缺字段'))).toBe(true)
    expect(payload.warnings.some((w) => w.includes('没有文件名'))).toBe(true)
    expect(payload.warnings).toContain('dit-main 重复')
    expect(payload.families).toEqual(['qwen21'])
  })

  it('loadCatalog：recommended 标识透传，缺省 false', () => {
    writeCatalog({
      version: 4,
      items: [entry({ id: 'rec', recommended: true }), entry({ id: 'plain' })],
    })
    const payload = loadCatalog()
    expect(payload.success).toBe(true)
    const rec = payload.items.find((item) => item.id === 'rec')
    const plain = payload.items.find((item) => item.id === 'plain')
    expect(rec?.recommended).toBe(true)
    expect(plain?.recommended).toBe(false)
  })

  it('loadCatalog：source 兼容字符串与合源列表，sha256 形状门，size 钳非负', () => {
    writeCatalog({
      version: 1,
      items: [entry({
        sources: [
          { source: 'modelscope', repo: 'R', path: 'p', sha256: 'a'.repeat(64), size_bytes: -5 },
          { source: ['huggingface', 'modelscope'], repo: 'R2', path: '', dest_name: 'm.bin' },
          { source: 'ollama', repo: 'R3', path: 'x' }, // 源名认不出 → 整条丢
        ],
      })],
    })
    const item = loadCatalog().items[0]
    expect(item.sources).toHaveLength(3)
    expect(item.sources[0].sha256).toBe('a'.repeat(64))
    expect(item.sources[0].size_bytes).toBe(0) // 负数钳非负
    expect(item.sources[1].source).toBe('huggingface')
    expect(item.sources[1].repo).toBe('r2') // repo 过 _norm：小写归一（参照实现同口径）
    expect(item.sources[1].dest_name).toBe('m.bin')
    expect(item.sources.some((s) => s.source === 'ollama')).toBe(false)
  })

  it('loadCatalog：保留大小写敏感的 url_path', () => {
    writeCatalog({
      version: 1,
      items: [entry({
        sources: [{ source: 'huggingface', repo: 'Org/Repo', path: 'Dir/Mixed.safetensors' }],
      })],
    })
    const source = loadCatalog().items[0].sources[0]
    expect(source.path).toBe('dir/mixed.safetensors')
    expect(source.url_path).toBe('Dir/Mixed.safetensors')
  })

  it('loadCatalog：坏 JSON → catalog_unreadable', () => {
    fs.writeFileSync(catalogPath(), '{oops', 'utf8')
    const payload = loadCatalog()
    expect(payload.success).toBe(false)
    expect(payload.code).toBe('catalog_unreadable')
    expect(payload.warnings.length).toBe(1)
  })

  it('matchItem：文件名+目录+家族闸门，多发取最大，备选算 alt', () => {
    const item = loadCatalogFor(entry({
      category: 'diffusion_models/QwenImage2.1',
      files: ['main.safetensors'],
      alt_files: ['main-bf16.safetensors'],
    })).items[0]
    const rows = [
      { name: 'MAIN.SAFETENSORS', dir: 'diffusion_models/QwenImage2.1', family: 'qwen21', size_gb: 12.5, rel: 'a/main.safetensors' },
      { name: 'main.safetensors', dir: 'diffusion_models/Other', family: 'qwen21', size_gb: 99 }, // 目录不对
      { name: 'main-bf16.safetensors', dir: 'diffusion_models/QwenImage2.1', family: '', engine_family: 'qwen21', size_gb: 8 }, // 家族闸门走 engine_family
    ]
    const matched = matchItem(item, rows)
    expect(matched).not.toBeNull()
    expect(matched!.matched).toBe('exact')
    expect(matched!.size_gb).toBe(12.5)
    expect(matched!.rel).toBe('a/main.safetensors')
    // 只命中备选 → alt
    const onlyAlt = matchItem(item, [rows[2]])
    expect(onlyAlt!.matched).toBe('alt')
    // 全不中 → null
    expect(matchItem(item, [{ name: 'other.safetensors', dir: 'x', family: 'qwen21' }])).toBeNull()
  })

  it('scan：逐条标 present、按家族汇总、必需项缺不缺、GB 两位（2.675 → 2.67 的 double 口径）', () => {
    writeCatalog({
      version: 1,
      items: [
        entry({ id: 'a', family: 'qwen21', size_gb: 2.675, vram_gb: 20, required: true }),
        entry({ id: 'b', family: 'krea2', size_gb: 0.005, vram_gb: 30, required: false }),
      ],
    })
    const cat = loadCatalog()
    const payload = scan({ models: [], engine_families: ['qwen21'], model_root: 'F:/models' }, cat)
    expect(payload.success).toBe(true)
    expect(payload.missing_total).toBe(2)
    expect(payload.required_missing).toBe(1)
    // round(2.68, 2)：2.675 的 double 略小于 2.675 → 2.67（Python 实测同口径）
    expect(payload.missing_gb).toBe(2.68)
    expect(payload.families).toHaveLength(2)
    const qwen = payload.families.find((f) => f.family === 'qwen21')
    const krea = payload.families.find((f) => f.family === 'krea2')
    expect(qwen).toMatchObject({ total: 1, missing: 1, required_missing: 1, blocking: true, engine_family_ready: true, max_vram_gb: 20 })
    expect(krea).toMatchObject({ total: 1, missing: 1, required_missing: 0, blocking: false, engine_family_ready: false })
    expect(payload.family_of_item).toEqual({ a: 'qwen21', b: 'krea2' })
    expect(payload.items.every((i) => i.present === false)).toBe(true)
  })

  it('scan：本机在用的那一发标 present 并进家族汇总', () => {
    writeCatalog({
      version: 1,
      items: [entry({
        id: 'a', family: 'qwen21', size_gb: 1, vram_gb: 20,
        category: 'diffusion_models/QwenImage2.1', files: ['main.safetensors'],
      })],
    })
    const cat = loadCatalog()
    const rows = [{
      name: 'main.safetensors', dir: 'diffusion_models/QwenImage2.1', family: 'qwen21',
      size_gb: 12.5, rel: 'diffusion_models/QwenImage2.1/main.safetensors',
      path: 'F:/models/diffusion_models/QwenImage2.1/main.safetensors',
    }]
    const payload = scan({ models: rows, engine_families: ['qwen21'], model_root: 'F:/models' }, cat)
    expect(payload.missing_total).toBe(0)
    expect(payload.required_missing).toBe(0)
    expect(payload.items[0].present).toBe(true)
    expect(payload.items[0].found?.size_gb).toBe(12.5)
    expect(payload.families[0]).toMatchObject({ missing: 0, blocking: false })
  })

  it('scan 合成只留无源件（Plato key）：LoRA 走目录真条目（alt_files 认本机 v1 名）', () => {
    writeCatalog({
      version: 1,
      items: [entry({
        id: 'minimax_h3/lora_pika_fl2va', family: 'minimax_h3', role: 'lora', kind: 'lora',
        group: 'extra', required: false, category: 'loras/MMH3',
        files: ['pika_h3_flex_fl2va_comfy_bf16.safetensors'],
        alt_files: ['pika_h3_flex_fl2va_v1_bf16.safetensors'],
        sources: [{ source: 'huggingface', repo: 'Pika-Labs/Pika-H3-Flex', path: 'comfy/loras/pika_h3_flex_fl2va_comfy_bf16.safetensors' }],
      })],
    })
    const cat = loadCatalog()
    const rows = [
      {
        name: 'pika_h3_flex_fl2va_v1_bf16.safetensors', dir: 'loras/MMH3', family: 'minimax_h3',
        engine_family: 'n/a', role: 'lora', size_gb: 1.82,
        rel: 'loras/MMH3/pika_h3_flex_fl2va_v1_bf16.safetensors',
        path: 'F:/models/loras/MMH3/pika_h3_flex_fl2va_v1_bf16.safetensors',
      },
    ]
    const families = {
      minimax_h3: {
        sampling: { default_lora: 'loras/MMH3/pika_h3_flex_fl2va_v1_bf16.safetensors' },
        capabilities: { plato_keys: true },
      },
    }
    const payload = scan({ models: rows, model_root: 'F:/models' }, cat, families)
    const lora = payload.items.find((i) => i.id === 'minimax_h3/lora_pika_fl2va')
    const plato = payload.items.find((i) => i.id === 'minimax_h3/plato_key')
    expect(lora?.present).toBe(true) // 本机 v1 名走 alt_files 判 present
    expect(lora?.found?.matched).toBe('alt')
    expect(lora?.local_only).toBe(undefined) // LoRA 有上游源：不是 local_only
    expect(plato?.local_only).toBe(true)
    expect(plato?.present).toBe(false) // 没 key 文件 = 缺（只报在缺，取件不碰）
    // 不给 families 就不合成（目录条目照旧）
    expect(scan({ models: rows }, cat).items.some((i) => i.local_only)).toBe(false)
  })

  function loadCatalogFor(item: Record<string, unknown>) {
    writeCatalog({ version: 1, items: [item] })
    return loadCatalog()
  }
})