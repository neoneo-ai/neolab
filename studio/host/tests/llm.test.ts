import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'
import { createServer, type Server } from 'node:http'
import type { AddressInfo } from 'node:net'
import * as paths from '../src/core/paths.ts'
import * as cloud from '../src/core/cloud.ts'
import * as llm from '../src/core/llm.ts'
import * as rev from '../src/core/llm-tasks.ts'   // rev = 任务层里的反推素材面那一截
import { makeTmpDir, rmTmp, restoreEnv, snapshotEnv, type EnvSnapshot } from './helpers/tmp.ts'

const PNG_1X1 = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
  'base64',
)

/** 本地假端点：不起公网，把客户端腿（chat / SSE / 超时 / 拒连 / 列表回退）全部真跑一遍。 */
interface FakeEndpoint {
  base: string
  close: () => Promise<void>
}

async function startFake(
  handler: (req: { url?: string; method?: string }, res: import('node:http').ServerResponse) => void,
): Promise<FakeEndpoint> {
  const server: Server = createServer((req, res) => {
    handler({ url: req.url, method: req.method }, res)
  })
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve))
  const port = (server.address() as AddressInfo).port
  return {
    base: `http://127.0.0.1:${port}/v1`,
    close: () => new Promise<void>((resolve) => {
      server.closeAllConnections?.()
      server.close(() => resolve())
    }),
  }
}

describe('llm（参照实现 llm.py 的判据镜像）', () => {
  let env: EnvSnapshot
  let tmp: string

  beforeEach(() => {
    env = snapshotEnv()
    tmp = makeTmpDir('llm-')
    process.env.NEO_STUDIO_DATA = tmp
    paths.resetPathCache()
    paths.ensureDirs()
    cloud.resetCloudState()
  })

  afterEach(() => {
    restoreEnv(env)
    paths.resetPathCache()
    rmTmp(tmp)
  })

  function cfgOf(overrides: Record<string, unknown> = {}): llm.LlmConfig {
    return { ...llm.DEFAULTS, ...overrides } as llm.LlmConfig
  }

  // ---------------- 纯逻辑 ----------------

  it('maskKey：短密钥全掩，长密钥留头三尾四', () => {
    expect(llm.maskKey('')).toBe('')
    expect(llm.maskKey('12345678')).toBe('••••••••')
    expect(llm.maskKey('sk-test1234567890abcd')).toBe('sk-…abcd')
  })

  it('cleanConfig：白名单归一、越界夹区间、认不出的键忽略', () => {
    const cfg = llm.cleanConfig({
      provider: 'bogus', // 认不出 → 出厂档
      base_url: ' https://x/api/v1/ ',
      api_key: '  k  ',
      temperature: 99, // 夹到 2.0
      max_tokens: '5', // 钳到 64
      timeout: 5, // 钳到 10
      thinking: 'yes', // 真值 → true
      reasoning_effort: 'ultra', // 认不出 → 空
      evil: 1, // 白名单外忽略
    })
    expect(cfg.provider).toBe('deepseek')
    expect(cfg.base_url).toBe('https://x/api/v1')
    expect(cfg.api_key).toBe('k')
    expect(cfg.temperature).toBe(2)
    expect(cfg.max_tokens).toBe(64)
    expect(cfg.timeout).toBe(10)
    expect(cfg.thinking).toBe(true)
    expect(cfg.reasoning_effort).toBe('')
    expect('evil' in cfg).toBe(false)
  })

  it('cleanConfig：max_tokens 缺省 / 0 / null / 空白 → null（不下发，服务端自定）；正数照钳进区间', () => {
    expect(llm.cleanConfig({}).max_tokens).toBe(null)
    expect(llm.cleanConfig({ max_tokens: 0 }).max_tokens).toBe(null)
    expect(llm.cleanConfig({ max_tokens: null }).max_tokens).toBe(null)
    expect(llm.cleanConfig({ max_tokens: '  ' }).max_tokens).toBe(null)
    expect(llm.cleanConfig({ max_tokens: 4096 }).max_tokens).toBe(4096)
    expect(llm.cleanConfig({ max_tokens: 99999 }).max_tokens).toBe(8192)
  })

  it('isContextOverflowLlmError：4xx 文案提上下文 / token 上限才认；其余一律不认', () => {
    const mk = (message: string, httpStatus: number | null = 400) =>
      new llm.LlmError('llm_http_error', message, 400, httpStatus)
    expect(llm.isContextOverflowLlmError(mk("接口返回 400：This model's maximum context length is 32768 tokens"))).toBe(true)
    expect(llm.isContextOverflowLlmError(mk('接口返回 400：context_length_exceeded'))).toBe(true)
    expect(llm.isContextOverflowLlmError(mk('接口返回 400：上下文过长，请压缩'))).toBe(true)
    expect(llm.isContextOverflowLlmError(mk('接口返回 401：bad key', 401))).toBe(false)
    expect(llm.isContextOverflowLlmError(mk('接口返回 400：some unrelated failure'))).toBe(false)
    expect(llm.isContextOverflowLlmError(new llm.LlmError('llm_timeout', '接口超时', 504, null))).toBe(false)
  })

  it('estimateTokens：chars/4 口径（Kilo Token.estimate 同口径）', () => {
    expect(llm.estimateTokens('')).toBe(0)
    expect(llm.estimateTokens('abcd')).toBe(1)
    expect(llm.estimateTokens('abcdefgh')).toBe(2)
  })

  it('contextLimitOf：/v1/models 取 context_length；按模型名匹配；认不出取首条', async () => {
    const fake = await startFake((_req, res) => {
      res.writeHead(200, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({
        data: [
          { id: 'other-model', context_length: 12345 },
          { id: 'my-model', max_model_len: 32768 },
        ],
      }))
    })
    try {
      const base = { ...llm.DEFAULTS, base_url: fake.base, api_key: 'sk-test1234567890' }
      expect(await llm.contextLimitOf({ ...base, model: 'my-model' } as llm.LlmConfig)).toBe(32768)
      expect(await llm.contextLimitOf({ ...base, model: 'no-such' } as llm.LlmConfig)).toBe(12345)
    } finally {
      await fake.close()
    }
  })

  it('saveConfig：空密钥 = 保留原值；未知键 / 坏地址 / 坏代理显式拒', () => {
    llm.saveConfig({ api_key: 'sk-original-key-1234' })
    llm.saveConfig({ api_key: '   ' }) // 空串 = 保留
    expect(llm.loadConfig().api_key).toBe('sk-original-key-1234')
    expect(llm.saveConfig({ provider: 'lmstudio', base_url: 'http://127.0.0.1:1234/v1' }).provider).toBe('lmstudio')
    for (const [patch, code] of [
      [{ evil: 1 }, 'llm_config_field_unknown'],
      [{ provider: 'bogus' }, 'llm_config_provider_unknown'],
      [{ base_url: 'ftp://x' }, 'llm_config_base_url_invalid'],
      [{ reasoning_effort: 'ultra' }, 'llm_config_reasoning_invalid'],
      [{ proxy: 'ftp://p' }, 'llm_config_proxy_invalid'],
    ] as Array<[Record<string, unknown>, string]>) {
      try {
        llm.saveConfig(patch)
        expect.unreachable(`${code} 应被拒`)
      } catch (exc) {
        expect((exc as llm.LlmError).code).toBe(code)
      }
    }
  })

  it('custom providers：加档 / 切档 / 三格落档内，空密钥保留', () => {
    llm.saveConfig({
      custom_providers: [
        { id: 'vllm', label: 'My vLLM', base_url: 'http://127.0.0.1:9000/v1/', api_key: 'sk-key-1234567890', model: 'qwen' },
      ],
    })
    llm.saveConfig({ provider: 'custom:vllm' })
    // 当前档是自定义：base_url / model / 空密钥都落进档内，顶层不动
    llm.saveConfig({ base_url: 'http://127.0.0.1:9100/v1', model: 'llama', api_key: '   ' })
    const cfg = llm.loadConfig()
    expect(cfg.provider).toBe('custom:vllm')
    expect(cfg.base_url).toBe('http://127.0.0.1:9100/v1')
    expect(cfg.model).toBe('llama')
    expect(cfg.api_key).toBe('sk-key-1234567890')
    // 写盘档不摊镜像：顶层还是出厂那发，自定义档住 custom_providers
    const raw = JSON.parse(fs.readFileSync(path.join(paths.configsDir(), llm.CONFIG_NAME), 'utf8')) as Record<string, unknown>
    expect(raw.base_url).toBe('https://api.deepseek.com/v1')
    expect((raw.custom_providers as Array<Record<string, unknown>>)[0]).toMatchObject({ id: 'vllm', base_url: 'http://127.0.0.1:9100/v1' })
    const pub = llm.publicConfig() as Record<string, unknown>
    expect((pub.providers as unknown[]).length).toBe(10) // 出厂九枚 + 自定义一枚
    const view = (pub.custom_providers as Array<Record<string, unknown>>)[0]
    expect(view).toMatchObject({ id: 'vllm', api_key_masked: 'sk-…7890', api_key_set: true })
    expect('api_key' in view).toBe(false)
  })

  it('custom providers：删掉生效档落回出厂档；坏输入显式拒', () => {
    llm.saveConfig({ custom_providers: [{ id: 'a', base_url: 'http://127.0.0.1:9000/v1' }] })
    llm.saveConfig({ provider: 'custom:a' })
    expect(llm.loadConfig().provider).toBe('custom:a')
    llm.saveConfig({ custom_providers: [] })
    expect(llm.loadConfig().provider).toBe('deepseek')
    for (const [patch, code] of [
      [{ custom_providers: [{ id: 'Bad Id' }] }, 'llm_config_custom_invalid'],
      [{ custom_providers: [{ id: 'a' }, { id: 'a' }] }, 'llm_config_custom_invalid'],
      [{ custom_providers: [{ id: 'a' }].concat(Array.from({ length: 8 }, (_, i) => ({ id: `b${i}` }))) }, 'llm_config_custom_too_many'],
      [{ provider: 'custom:nope' }, 'llm_config_provider_unknown'],
    ] as Array<[Record<string, unknown>, string]>) {
      try {
        llm.saveConfig(patch)
        expect.unreachable(`${code} 应被拒`)
      } catch (exc) {
        expect((exc as llm.LlmError).code).toBe(code)
      }
    }
  })

  it('custom providers：文件里档坏了读侧不炸，认不出的 id 落回出厂档', () => {
    fs.writeFileSync(path.join(paths.configsDir(), llm.CONFIG_NAME), JSON.stringify({
      provider: 'custom:ghost',
      custom_providers: [{ id: 'x', label: 'X', base_url: 'http://127.0.0.1:1/v1' }, 'not-an-object'],
    }), 'utf8')
    const cfg = llm.loadConfig()
    expect(cfg.provider).toBe('deepseek')
    expect(cfg.custom_providers).toHaveLength(1)
  })

  it('publicConfig：掩码 + api_key_set + 供应商表 + 上限表', () => {
    llm.saveConfig({ api_key: 'sk-test1234567890abcd' })
    const pub = llm.publicConfig() as Record<string, unknown>
    expect('api_key' in pub).toBe(false)
    expect(pub.api_key_masked).toBe('sk-…abcd')
    expect(pub.api_key_set).toBe(true)
    expect((pub.providers as unknown[]).length).toBe(9)
    expect(pub.limits).toMatchObject({ temperature_max: 2, max_tokens_max: 8192, timeout_max: 600, prompt_chars: 8000 })
  })

  it('isReady：没地址 / 要密钥没密钥都不就绪；本机档不要密钥', () => {
    expect(llm.isReady(cfgOf({ base_url: '', api_key: 'sk-12345678901234' }))).toBe(false)
    expect(llm.isReady(cfgOf({ base_url: 'https://api.deepseek.com/v1', api_key: '' }))).toBe(false)
    expect(llm.isReady(cfgOf({ base_url: 'https://api.deepseek.com/v1', api_key: 'sk-12345678901234' }))).toBe(true)
    expect(llm.isReady(cfgOf({ provider: 'lmstudio', base_url: 'http://127.0.0.1:1234/v1', api_key: '' }))).toBe(true)
  })

  it('requiresApiKey：档里显式 true 压过「本机不要密钥」（Strata 实测无 key 回 401）', () => {
    expect(llm.requiresApiKey(cfgOf({ provider: 'strata', base_url: 'http://127.0.0.1:8080/v1', api_key: '' }))).toBe(true)
    expect(llm.isReady(cfgOf({ provider: 'strata', base_url: 'http://127.0.0.1:8080/v1', api_key: '' }))).toBe(false)
    expect(llm.isReady(cfgOf({ provider: 'strata', base_url: 'http://127.0.0.1:8080/v1', api_key: 'sk-strata-x' }))).toBe(true)
    expect(llm.requiresApiKey(cfgOf({ provider: 'lmstudio', base_url: 'http://127.0.0.1:1234/v1', api_key: '' }))).toBe(false)
    expect(llm.requiresApiKey(cfgOf({ provider: 'lmstudio', base_url: 'http://127.0.0.1:1234/v1', api_key: '' }))).toBe(false)
    // 认不出的档 + 本机地址：启发式照旧（不要密钥），不被新分支吃掉
    expect(llm.requiresApiKey(cfgOf({ provider: 'bogus', base_url: 'http://127.0.0.1:1/v1', api_key: '' }))).toBe(false)
    expect(llm.requiresApiKey(cfgOf({ provider: 'bogus', base_url: 'https://x.example/v1', api_key: '' }))).toBe(true)
  })

  it('isLocalEndpoint：本机 / 私网 / .local 都算；公网不算', () => {
    expect(llm.isLocalEndpoint('http://localhost:1234/v1')).toBe(true)
    expect(llm.isLocalEndpoint('http://127.0.0.1:1')).toBe(true)
    expect(llm.isLocalEndpoint('http://192.168.1.5')).toBe(true)
    expect(llm.isLocalEndpoint('http://10.0.0.1')).toBe(true)
    expect(llm.isLocalEndpoint('http://172.16.0.1')).toBe(true)
    expect(llm.isLocalEndpoint('http://172.32.0.1')).toBe(false) // 私网段到 172.31 为止
    expect(llm.isLocalEndpoint('http://nas.local')).toBe(true)
    expect(llm.isLocalEndpoint('http://api.deepseek.com')).toBe(false)
    expect(llm.isLocalEndpoint('')).toBe(false)
  })

  it('machineHosts / isLocalServiceEndpoint：环回恒在集；局域网卡地址（私网 / 本机网卡 / IPv6）都算本地，公网不算', () => {
    const hosts = llm.machineHosts()
    expect(hosts.has('127.0.0.1')).toBe(true)
    expect(hosts.has('localhost')).toBe(true)
    expect(hosts.has('::1')).toBe(true)
    // isLocalEndpoint 口径（环回 / 私网 / .local）→ 本地
    expect(llm.isLocalServiceEndpoint('http://192.168.1.5:8080/v1')).toBe(true)
    expect(llm.isLocalServiceEndpoint('http://nas.local/v1')).toBe(true)
    // IPv6 环回（hostname 带括号 [::1]，去括号再比）→ 本地
    expect(llm.isLocalServiceEndpoint('http://[::1]:8080/v1')).toBe(true)
    // 公网 / 云端 → 远程
    expect(llm.isLocalServiceEndpoint('https://api.deepseek.com/v1')).toBe(false)
    // 本机网卡地址（局域网卡地址：取 machineHosts 里一个非环回 IPv4）→ 本地
    const nic = [...hosts].find((h) => h !== 'localhost' && h !== '127.0.0.1' && h !== '::1' && !h.includes(':'))
    if (nic) expect(llm.isLocalServiceEndpoint(`http://${nic}:8080/v1`)).toBe(true)
  })

  it('serviceRoot / listEndpoints：剥尾巴成环；本机三候选、远程只打兼容口', () => {
    expect(llm.serviceRoot('http://h:1234/v1/models')).toBe('http://h:1234')
    expect(llm.serviceRoot('http://h/api')).toBe('http://h')
    expect(llm.serviceRoot('http://h')).toBe('http://h')
    expect(llm.listEndpoints('http://127.0.0.1:1234/v1')).toHaveLength(3)
    expect(llm.listEndpoints('https://api.deepseek.com/v1')).toEqual([
      ['openai', 'https://api.deepseek.com/v1/models'],
    ])
  })

  it('parseServiceModels：三家响应归一、去重、embedding 剔除、loaded 标注', () => {
    // OpenAI 兼容
    const openai = llm.parseServiceModels('openai', {
      data: [
        { id: 'a', display_name: 'A', loaded: true, capabilities: { vision: true } },
        { id: 'a' }, // 重复剔除
        'string-row', // 裸字符串也收
        { id: '', name: 'x' }, // 空 id 不收
        { name: 'no-id' }, // id ?? name → 'no-id'
      ],
    })
    expect(openai.map((r) => r.id)).toEqual(['a', 'string-row', 'no-id'])
    expect(openai[0]).toMatchObject({ name: 'A', vision: true, loaded: true })
    // LM Studio：embedding 剔除、size_bytes、loaded_instances
    const lm = llm.parseServiceModels('lmstudio', {
      models: [
        { key: 'k1', display_name: 'K1', size_bytes: 4096, loaded_instances: [{}] },
        { key: 'k2', type: 'embedding' },
        { type: 'llm' }, // 没 key/id
      ],
    })
    expect(lm.map((r) => r.id)).toEqual(['k1'])
    expect(lm[0]).toMatchObject({ size: 4096, loaded: true })
    // Ollama：/api/ps 里跑着的标 loaded
    const ollama = llm.parseServiceModels('ollama', { models: [{ name: 'llama3' }, { name: 'qwen' }] }, { models: [{ name: 'llama3' }] })
    expect(ollama.map((r) => [r.id, r.loaded])).toEqual([['llama3', true], ['qwen', false]])
    // 网关把 data 发成字符串：照字面迭代就出一堆单字模型名 —— 这里直接不收
    expect(llm.parseServiceModels('openai', { data: 'oops' })).toEqual([])
  })

  it('reverseFrameStamp / reverseVideoUserText：时刻标签与中英正文', () => {
    expect(rev.reverseFrameStamp(83.456)).toBe('01:23.456')
    expect(rev.reverseFrameStamp(0)).toBe('00:00.000')
    expect(rev.reverseFrameStamp(3599.999)).toBe('59:59.999')
    const zh = rev.reverseVideoUserText([0, 6.5], 'zh', 12)
    expect(zh).toContain('帧1@00:00.000')
    expect(zh).toContain('帧2@00:06.500')
    expect(zh).toContain('整片时长 00:12.000')
    const en = rev.reverseVideoUserText([0], 'en')
    expect(en).toContain('frame 1 at 00:00.000')
    expect(en).toContain('chronological order')
  })

  it('reverseSidecars / reverseCacheHit / reverseSave：图片 .txt、视频 .rp.txt、标记对不上就重跑', () => {
    const img = path.join(tmp, 'a.png')
    fs.writeFileSync(img, PNG_1X1)
    const vid = path.join(tmp, 'v.mp4')
    fs.writeFileSync(vid, 'x')
    expect(rev.reverseSidecars(img).map((p) => path.basename(p))).toEqual(['a.txt', 'a.rp-lang'])
    expect(path.basename(rev.reverseSidecars(vid)[0])).toBe('v.rp.txt')
    // 没落过 → 空串（要重跑）
    expect(rev.reverseCacheHit(img, 'zh')).toBe('')
    rev.reverseSave(img, '反推结果', 'zh')
    expect(rev.reverseCacheHit(img, 'zh')).toBe('反推结果')
    expect(rev.reverseCacheHit(img, 'en')).toBe('') // 语言档换了 → 重跑
    // 视频那一发：帧数进标记
    rev.reverseSave(vid, '视频结果', 'zh', 8)
    expect(rev.reverseCacheHit(vid, 'zh', 8)).toBe('视频结果')
    expect(rev.reverseCacheHit(vid, 'zh', 12)).toBe('') // 帧数换了 → 重跑
  })

  it('splitJpegs：按 FFD9 切帧，≤200 字节的碎帧不收', () => {
    const frame = (fill: number): Buffer => Buffer.concat([
      Buffer.alloc(250, fill), Buffer.from([0xff, 0xd9]),
    ])
    // 第一帧从 0 起：开头的杂散字节跟着第一发走（参照实现的 start 游标同口径）
    const raw = Buffer.concat([Buffer.from([1, 2]), frame(0x41), frame(0x42)])
    const frames = rev.splitJpegs(raw)
    expect(frames).toHaveLength(2)
    expect(frames[0].length).toBe(254) // 2 杂散 + 250 填充 + 2 结束标记
    expect(frames[1].length).toBe(252)
    expect(rev.splitJpegs(Buffer.from([0xff, 0xd9]))).toEqual([]) // 没有结束标记
  })

  it('imageDataUrl / decodeReverseFrames：真图出 data URL，坏帧跳过、上限 12', () => {
    const file = path.join(tmp, 'a.png')
    fs.writeFileSync(file, PNG_1X1)
    return llm.imageDataUrl(file).then((url) => {
      expect(url.startsWith('data:image/jpeg;base64,')).toBe(true)
      return rev.decodeReverseFrames([
        { t: 1.5, data: PNG_1X1.toString('base64') },
        { t: 2, data: 'not-a-real-image!!' }, // 解不动 → 跳过
        { t: 'x', data: `data:image/png;base64,${PNG_1X1.toString('base64')}` }, // data URI 前缀
        { t: 3 }, // 没 data
      ])
    }).then((rows) => {
      expect(rows).toHaveLength(2)
      expect(rows[0][0]).toBe(1.5)
      expect(rows[1][0]).toBe(0) // 'x' → num 默认 0
      expect(rows[0][1].subarray(0, 3).equals(Buffer.from([0xff, 0xd8, 0xff]))).toBe(true) // JPEG 魔数
    })
  })

  it('resolveMedia：形状闸 / 目录坐标 / 云端没缓存 / 本机没缓存都显式', () => {
    expect(() => rev.resolveMedia('bogus')).toThrow(/素材坐标认不出来/)
    expect(() => rev.resolveMedia('output')).toThrow(/指的是目录/)
    const file = path.join(paths.inputRoot(), 'ref.png')
    fs.writeFileSync(file, PNG_1X1)
    expect(rev.resolveMedia('input/ref.png')).toBe(file)
    expect(rev.resolveMedia('', 'ref.png', 'input')).toBe(file) // 源端形状兜底
    expect(() => rev.resolveMedia('output/不在.png')).toThrow(/不存在/)
    expect(() => rev.resolveMedia('cloud/人物/a.jpg')).toThrow(/没缓存/)
    // 云端缓存落了就认
    const cloudFile = path.join(cloud.cloudDir(), '人物', 'a.jpg')
    fs.mkdirSync(path.dirname(cloudFile), { recursive: true })
    fs.writeFileSync(cloudFile, 'x')
    expect(rev.resolveMedia('cloud/人物/a.jpg')).toBe(cloudFile)
  })

  it('buildMessages：系统位与视觉分段口径', () => {
    const plain = llm.buildMessages('提示词')
    expect(plain).toEqual([{ role: 'user', content: '提示词' }])
    const withSystem = llm.buildMessages('提示词', '系统位')
    expect(withSystem[0]).toMatchObject({ role: 'system', content: '系统位' })
    // 无系统位时用户位就是第 0 条：有图才换分段形状
    const withImages = llm.buildMessages('提示词', '', ['data:image/jpeg;base64,xx'])
    expect(withImages).toHaveLength(1)
    const content = withImages[0].content as Array<Record<string, unknown>>
    expect(Array.isArray(content)).toBe(true)
    expect(content[0]).toMatchObject({ type: 'text' })
    expect(content[1]).toMatchObject({ type: 'image_url' })
  })

  it('promptOf：空显式拒、超长截断（码点）', () => {
    expect(() => llm.promptOf({})).toThrow(/prompt 不能为空/)
    expect(llm.promptOf({ prompt: '  x '.repeat(5000) }).length).toBeLessThanOrEqual(8000)
    expect(llm.promptOf({ text: '兜底那位' })).toBe('兜底那位')
  })

  // ---------------- 客户端腿（本地假端点真跑） ----------------

  it('chat：200 交回 text/model/usage', async () => {
    const ep = await startFake((_req, res) => {
      res.writeHead(200, { 'content-type': 'application/json' })
      res.end(JSON.stringify({
        choices: [{ message: { content: '你好' } }], model: 'deepseek-chat', usage: { total_tokens: 9 },
      }))
    })
    try {
      const out = await llm.chat(cfgOf({ base_url: ep.base, api_key: 'sk-x' }), [{ role: 'user', content: 'hi' }])
      expect(out).toEqual({ text: '你好', model: 'deepseek-chat', usage: { total_tokens: 9 } })
    } finally {
      await ep.close()
    }
  })

  it('chat：4xx 状态码与响应体尾巴原样上屏；带图 + 拒字样补一句人话', async () => {
    const ep = await startFake((_req, res) => {
      res.writeHead(400, { 'content-type': 'text/plain' })
      res.end('<html>bad request: this model does not support image input</html>')
    })
    try {
      await expect(llm.chat(
        cfgOf({ base_url: ep.base, api_key: 'sk-x' }),
        llm.buildMessages('x', '', ['data:image/jpeg;base64,xx']),
      )).rejects.toMatchObject({ code: 'llm_http_error', status: 400 })
    } finally {
      await ep.close()
    }
    const ep2 = await startFake((_req, res) => {
      res.writeHead(400, { 'content-type': 'text/plain' })
      res.end('this model does not support image input')
    })
    try {
      const err = await llm.chat(
        cfgOf({ base_url: ep2.base, api_key: 'sk-x' }),
        llm.buildMessages('x', '', ['data:image/jpeg;base64,xx']),
      ).then(() => null, (exc: unknown) => exc as llm.LlmError)
      expect(err).not.toBeNull()
      expect(err!.message).toContain('接口返回 400')
      expect(err!.message).toContain('换一发支持视觉的模型')
    } finally {
      await ep2.close()
    }
  })

  it('chat：5xx → 502；拒连 → llm_unreachable；超时 → llm_timeout', async () => {
    const ep = await startFake((_req, res) => {
      res.writeHead(500)
      res.end('boom')
    })
    try {
      await expect(llm.chat(cfgOf({ base_url: ep.base, api_key: 'sk-x' }), [])).rejects
        .toMatchObject({ code: 'llm_http_error', status: 502 })
    } finally {
      await ep.close()
    }
    // 拒连：先占个端口再关掉
    const dead = await startFake(() => undefined)
    await dead.close()
    await expect(llm.chat(cfgOf({ base_url: dead.base, api_key: 'sk-x' }), []))
      .rejects.toMatchObject({ code: 'llm_unreachable', status: 502 })
    // 超时：端点故意慢，cfg.timeout 收到 0.2s
    const slow = await startFake((_req, res) => { setTimeout(() => res.end('{}'), 2000) })
    try {
      await expect(llm.chat(cfgOf({ base_url: slow.base, api_key: 'sk-x', timeout: 0.2 }), []))
        .rejects.toMatchObject({ code: 'llm_timeout', status: 504 })
    } finally {
      await slow.close()
    }
  })

  it('streamChat：SSE 逐段 thinking/content + 末条 meta；[DONE] 收口', async () => {
    const ep = await startFake((_req, res) => {
      res.writeHead(200, { 'content-type': 'text/event-stream' })
      res.write('data: {"choices":[{"delta":{"reasoning_content":"想"}}]}\n\n')
      res.write(': 注释行要跳过\n\n')
      res.write('data: {"choices":[{"delta":{"content":"你"}}],"model":"m1"}\n\n')
      res.write('data: {"choices":[{"delta":{"content":"好"}}],"usage":{"total_tokens":3}}\n\n')
      res.write('data: [DONE]\n\n')
      res.end()
    })
    try {
      const rows: llm.StreamRow[] = []
      for await (const row of llm.streamChat(cfgOf({ base_url: ep.base, api_key: 'sk-x' }), [])) {
        rows.push(row)
      }
      expect(rows).toEqual([
        { kind: 'thinking', text: '想' },
        { kind: 'content', text: '你' },
        { kind: 'content', text: '好' },
        { kind: 'meta', model: 'm1', usage: { total_tokens: 3 } },
      ])
    } finally {
      await ep.close()
    }
  })

  it('streamChat：流里 4xx 也走同一枚 http_error（开流前读得到状态码）', async () => {
    const ep = await startFake((_req, res) => {
      res.writeHead(401)
      res.end('invalid api key')
    })
    try {
      const gen = llm.streamChat(cfgOf({ base_url: ep.base, api_key: 'sk-x' }), [])
      await expect(gen.next()).rejects.toMatchObject({ code: 'llm_http_error', status: 400 })
    } finally {
      await ep.close()
    }
  })

  // ---------------- 窗口期交互禁发闸（权限缝 setInteractionGuard · 2026-12-23） ----------------

  it('interactionGuard：闸给理由 → chat 显式拒 llm_window_open，请求根本不发', async () => {
    llm.setInteractionGuard(() => 'window open')
    let hit = 0
    const ep = await startFake((_req, res) => {
      hit += 1
      res.writeHead(200, { 'content-type': 'application/json' })
      res.end(JSON.stringify({ choices: [{ message: { content: 'x' } }], model: 'm' }))
    })
    try {
      await expect(llm.chat(cfgOf({ base_url: ep.base, api_key: 'sk-x' }), []))
        .rejects.toMatchObject({ code: 'llm_window_open', status: 409 })
      expect(hit).toBe(0)
    } finally {
      llm.setInteractionGuard(null)
      await ep.close()
    }
  })

  it('interactionGuard：闸给理由 → streamChat 同拒（开流前就拦）', async () => {
    llm.setInteractionGuard(() => 'window open')
    const ep = await startFake(() => undefined)
    try {
      const gen = llm.streamChat(cfgOf({ base_url: ep.base, api_key: 'sk-x' }), [])
      await expect(gen.next()).rejects.toMatchObject({ code: 'llm_window_open', status: 409 })
    } finally {
      llm.setInteractionGuard(null)
      await ep.close()
    }
  })

  it('interactionGuard：返回 null（放行）→ chat 照常发压', async () => {
    llm.setInteractionGuard(() => null)
    const ep = await startFake((_req, res) => {
      res.writeHead(200, { 'content-type': 'application/json' })
      res.end(JSON.stringify({ choices: [{ message: { content: 'hi' } }], model: 'm', usage: { total_tokens: 1 } }))
    })
    try {
      const out = await llm.chat(cfgOf({ base_url: ep.base, api_key: 'sk-x' }), [{ role: 'user', content: 'hi' }])
      expect(out.text).toBe('hi')
    } finally {
      llm.setInteractionGuard(null)
      await ep.close()
    }
  })

  it('listModels：本机三候选按序试、首个有结果者胜；ollama 的 loaded 走 /api/ps', async () => {
    const ep = await startFake((req, res) => {
      res.writeHead(200, { 'content-type': 'application/json' })
      if (req.url === '/api/v1/models') {
        res.end(JSON.stringify({ models: [] })) // LM Studio 档空列表 → 让位
      } else if (req.url === '/api/tags') {
        res.end(JSON.stringify({ models: [{ name: 'llama3' }, { name: 'qwen' }] }))
      } else if (req.url === '/api/ps') {
        res.end(JSON.stringify({ models: [{ name: 'llama3' }] }))
      } else {
        res.end('{}')
      }
    })
    try {
      const out = await llm.listModels(cfgOf({ provider: 'lmstudio', base_url: ep.base, api_key: '' }))
      expect(out.source).toBe('ollama')
      const models = out.models as Array<Record<string, unknown>>
      expect(models.map((m) => [m.id, m.loaded])).toEqual([['llama3', true], ['qwen', false]])
      expect(String(out.endpoint)).toContain('/api/tags')
    } finally {
      await ep.close()
    }
  })

  it('listModels：三条全空 → llm_models_unreachable，把每条为什么空报出来', async () => {
    const ep = await startFake((_req, res) => {
      res.writeHead(200, { 'content-type': 'application/json' })
      res.end('{"models": [], "data": []}')
    })
    try {
      await expect(llm.listModels(cfgOf({ provider: 'lmstudio', base_url: ep.base, api_key: '' })))
        .rejects.toMatchObject({ code: 'llm_models_unreachable', status: 502 })
      await expect(llm.listModels(cfgOf({ provider: 'lmstudio', base_url: ep.base, api_key: '' })))
        .rejects.toThrow(/lmstudio · 接口回了空列表/)
    } finally {
      await ep.close()
    }
  })

  it('probeLocalService：本机服务在跑报 alive；Strata 无 key 回 401 → needs_key；拒连 → 不在跑', async () => {
    // Strata 形态：/v1/models 无 key 回 401 —— 在跑但要密钥
    const strata = await startFake((req, res) => {
      if (req.url === '/v1/models') { res.writeHead(401); res.end('unauthorized'); return }
      res.writeHead(404); res.end('{}')
    })
    try {
      const probe = await llm.probeLocalService({ id: 'strata', label: 'Strata（本机）', base_url: strata.base })
      expect(probe.alive).toBe(true)
      expect(probe.needs_key).toBe(true)
      expect(probe.models).toBe(-1)
    } finally {
      await strata.close()
    }
    // Ollama 形态：/api/tags 回已 pull 的模型
    const ollama = await startFake((req, res) => {
      if (req.url === '/api/tags') {
        res.writeHead(200, { 'content-type': 'application/json' })
        res.end(JSON.stringify({ models: [{ name: 'llama3' }, { name: 'qwen' }] }))
        return
      }
      res.writeHead(404); res.end('{}')
    })
    try {
      const probe = await llm.probeLocalService({ id: 'ollama', label: 'Ollama（本机）', base_url: ollama.base })
      expect(probe.alive).toBe(true)
      expect(probe.needs_key).toBe(false)
      expect(probe.models).toBe(2)
    } finally {
      await ollama.close()
    }
    // 拒连：不在跑
    const dead = await startFake(() => undefined)
    await dead.close()
    const down = await llm.probeLocalService({ id: 'lmstudio', label: 'LM Studio（本机）', base_url: dead.base })
    expect(down.alive).toBe(false)
    expect(down.models).toBe(-1)
  })

  it('detectLocalServices：探住本机那几枚出厂档；自建档只收本机地址', async () => {
    const probes = await llm.detectLocalServices(llm.DEFAULTS)
    expect(probes.map((p) => p.id)).toEqual(['lmstudio', 'ollama', 'strata'])
    for (const p of probes) {
      expect(typeof p.alive).toBe('boolean')
      expect(p.models).toBeGreaterThanOrEqual(-1)
    }
    // 自建档指本机：一并探
    llm.saveConfig({ custom_providers: [{ id: 'vllm', label: 'My vLLM', base_url: 'http://127.0.0.1:9000/v1' }] })
    const withLocal = await llm.detectLocalServices()
    expect(withLocal.map((p) => p.id)).toContain('custom:vllm')
    // 自建档指公网：不收
    llm.saveConfig({ custom_providers: [{ id: 'gw', label: 'GW', base_url: 'https://gw.example/v1' }] })
    const withRemote = await llm.detectLocalServices()
    expect(withRemote.map((p) => p.id)).not.toContain('custom:gw')
  })

  it('密钥闸门：要密钥的档没密钥 → 409 llm_key_missing（不发网络请求）', async () => {
    await expect(llm.chat(cfgOf({ base_url: 'https://api.deepseek.com/v1', api_key: '' }), []))
      .rejects.toMatchObject({ code: 'llm_key_missing', status: 409 })
    // 本机档不吃密钥：闸门放行（打到拒连是网络的事，不是闸门的事）
    const dead = await startFake(() => undefined)
    await dead.close()
    await expect(llm.chat(cfgOf({ provider: 'lmstudio', base_url: dead.base, api_key: '' }), []))
      .rejects.toMatchObject({ code: 'llm_unreachable' })
  })

  it('模型名空 → llm_model_missing', async () => {
    await expect(llm.chat(cfgOf({ base_url: 'http://127.0.0.1:1/v1', api_key: '', provider: 'lmstudio', model: '' }), []))
      .rejects.toMatchObject({ code: 'llm_model_missing' })
  })
})