#!/usr/bin/env node
/**
 * parity 台架（计划阶段 0）：同一组探针分别打 **Python 参照栈** 与 **Node 宿主**，
 * 出逐路由 diff 报告（reports/parity-<UTC>.json + 控制台表）。
 *
 * 用法：
 *   node scripts/parity.mjs             # 探针 diff（快，不等引擎）
 *   node scripts/parity.mjs --smoke     # 加跑 smoke_web.py（参照栈等引擎就绪，慢）
 *   node scripts/parity.mjs --keep      # 跑完不收临时数据根（排障用）
 *
 * 口径：
 * - 两栈各用独立干净数据根（钉 D:\\tmp，仓库临时落点纪律），不碰真实 studio/data；
 * - 易变字段（数据根路径、端口、elapsed_ms）归一后再比；
 * - 引擎相关字段批次 7 之前必然有差：逐键标 deviation，只记账不判失败；
 * - sysinfo 两路走 shape 模式：键集/类型对齐即过，读数允许采样时刻差；
 * - 退出码：0 = 没有意外差异（deviation 记账不算），1 = 有意外差异，2 = 台架自身出错。
 */
import { spawn, execFile } from 'node:child_process'
import crypto from 'node:crypto'
import fs from 'node:fs'
import net from 'node:net'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'

const execFileAsync = promisify(execFile)

const HERE = path.dirname(fileURLToPath(import.meta.url))
const HOST_ROOT = path.resolve(HERE, '..')
const STUDIO_ROOT = path.resolve(HOST_ROOT, '..')
const REPO_ROOT = path.resolve(STUDIO_ROOT, '..')
const PY = process.env.NEO_STUDIO_PYTHON || path.join(REPO_ROOT, '.venv', 'Scripts', 'python.exe')
const TSX_CLI = path.join(HOST_ROOT, 'node_modules', 'tsx', 'dist', 'cli.mjs')

const ARGV = process.argv.slice(2)
const SMOKE = ARGV.includes('--smoke')
const KEEP = ARGV.includes('--keep')

// 临时落点钉 D:（仓库口径），无 D: 盘回落系统临时目录
const RUN_BASE = process.platform === 'win32' && fs.existsSync('D:\\')
  ? 'D:\\tmp\\neo-parity'
  : path.join(os.tmpdir(), 'neo-parity')

// ---------------- 进程管理 ----------------

function portBusy(host, port) {
  return new Promise((resolve) => {
    const socket = net.connect({ host, port })
    const done = (busy) => { socket.destroy(); resolve(busy) }
    socket.setTimeout(300)
    socket.once('connect', () => done(true))
    socket.once('error', () => done(false))
    socket.once('timeout', () => done(false))
  })
}

async function pickPort(base, tries = 20) {
  for (let offset = 0; offset < tries; offset += 1) {
    if (!(await portBusy('127.0.0.1', base + offset))) return base + offset
  }
  throw new Error(`端口 ${base}..${base + tries - 1} 全部被占用`)
}

function startStack(name, command, argv, options, cwd, env, logSink) {
  const child = spawn(command, argv, {
    cwd, env: { ...process.env, ...env }, windowsHide: true,
    stdio: ['ignore', 'pipe', 'pipe'],
  })
  const collect = (chunk) => { logSink.push(String(chunk)) }
  child.stdout.on('data', collect)
  child.stderr.on('data', collect)
  child.on('exit', (code, signal) => {
    logSink.push(`\n[${name} 退出 code=${code} signal=${signal}]\n`)
  })
  return child
}

async function killTree(child) {
  if (!child || child.exitCode !== null) return
  if (process.platform === 'win32') {
    try {
      execFile('taskkill', ['/pid', String(child.pid), '/T', '/F'], () => {})
    } catch { /* 尽力回收 */ }
  } else {
    child.kill('SIGTERM')
  }
  await new Promise((resolve) => {
    const timer = setTimeout(resolve, 3000)
    child.once('exit', () => { clearTimeout(timer); resolve() })
  })
}

// ---------------- HTTP 探针 ----------------

async function fetchJson(base, method, routePath, body, timeoutMs = 15000) {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), timeoutMs)
  try {
    const res = await fetch(base + routePath, {
      method,
      headers: body !== undefined ? { 'content-type': 'application/json' } : {},
      body: body !== undefined ? JSON.stringify(body) : undefined,
      signal: controller.signal,
    })
    const buf = Buffer.from(await res.arrayBuffer())
    let json = null
    try { json = JSON.parse(buf.toString('utf8')) } catch { /* 非 JSON 体：按字节比 */ }
    return {
      status: res.status,
      json,
      text: buf.toString('utf8'),
      buf,
      ctype: res.headers.get('content-type') || '',
      headers: res.headers,
    }
  } finally {
    clearTimeout(timer)
  }
}

async function waitForVersion(base, timeoutMs, label) {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline) {
    try {
      const res = await fetchJson(base, 'GET', '/studio/version', undefined, 3000)
      if (res.status === 200) return true
    } catch { /* 还没起来 */ }
    await new Promise((resolve) => setTimeout(resolve, 500))
  }
  throw new Error(`${label} 在 ${timeoutMs}ms 内没有就绪（/studio/version 无响应）`)
}

/** 等引擎就绪：/engine/health 200 为止（starting 态的 503 不算就绪）。 */
async function waitForEngineHealthy(base, label, timeoutMs = 300_000) {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline) {
    try {
      const res = await fetchJson(base, 'GET', '/engine/health', undefined, 5000)
      if (res.status === 200) return true
    } catch { /* 转发中或还没 bind */ }
    await new Promise((resolve) => setTimeout(resolve, 1000))
  }
  throw new Error(`${label} 的引擎在 ${timeoutMs}ms 内没有就绪（/engine/health 非 200）`)
}

// ---------------- 归一与比对 ----------------

function makeNormalizer(refData, nodeData, refPort, nodePort) {
  const variants = []
  for (const [dataDir, tag] of [[refData, '<DATA>'], [nodeData, '<DATA>']]) {
    const win = dataDir.replace(/\//g, '\\')
    const posix = dataDir.replace(/\\/g, '/')
    variants.push([win, tag], [posix, tag], [win.toUpperCase(), tag], [posix.toUpperCase(), tag])
  }
  const VOLATILE_KEYS = new Set(['elapsed_ms'])
  // 握手 token 是随机会话密钥（每次启动重新生成）：设计上就不跨栈相等，归一时整枚剥掉
  // （`?neo_token=` 与 `&neo_token=` 两种拼法都吃）。
  const TOKEN_RE = /[?&]neo_token=[0-9a-f]{8,}/g
  const walk = (value, key) => {
    if (typeof value === 'string') {
      let out = value.replace(TOKEN_RE, '')
      for (const [from, to] of variants) {
        while (out.includes(from)) out = out.replace(from, to)
      }
      out = out.split(`:${refPort}`).join(':<PORT>').split(`:${nodePort}`).join(':<PORT>')
      return out
    }
    if (Array.isArray(value)) return value.map((item) => walk(item, key))
    if (value !== null && typeof value === 'object') {
      const out = {}
      for (const [k, v] of Object.entries(value)) {
        out[k] = VOLATILE_KEYS.has(k) ? 0 : walk(v, k)
      }
      return out
    }
    return value
  }
  return walk
}

/** deviation 键路径匹配：整键相等或前缀子树（`caps` 盖住 `caps.features.*`）。 */
function isDeviation(keyPath, deviationPaths) {
  for (const pattern of deviationPaths) {
    if (keyPath === pattern || keyPath.startsWith(pattern + '.')) return true
  }
  return false
}

function deepDiff(refValue, nodeValue, keyPath, deviationPaths, out) {
  if (isDeviation(keyPath, deviationPaths)) {
    out.deviation.push({ key: keyPath || '(root)', ref: refValue, node: nodeValue })
    return
  }
  const refEmpty = refValue === null || refValue === undefined
  const nodeEmpty = nodeValue === null || nodeValue === undefined
  if (refEmpty || nodeEmpty) {
    if (refEmpty !== nodeEmpty || refValue !== nodeValue) {
      out.diff.push({ key: keyPath || '(root)', ref: refValue, node: nodeValue })
    }
    return
  }
  if (typeof refValue !== typeof nodeValue
    || Array.isArray(refValue) !== Array.isArray(nodeValue)) {
    out.diff.push({ key: keyPath || '(root)', ref: refValue, node: nodeValue })
    return
  }
  if (Array.isArray(refValue)) {
    if (refValue.length !== nodeValue.length) {
      out.diff.push({ key: keyPath || '(root)', ref: refValue.length, node: nodeValue.length })
      return
    }
    refValue.forEach((item, index) => deepDiff(item, nodeValue[index], `${keyPath}[${index}]`, deviationPaths, out))
    return
  }
  if (typeof refValue === 'object') {
    const keys = new Set([...Object.keys(refValue), ...Object.keys(nodeValue)])
    for (const key of keys) {
      deepDiff(refValue[key], nodeValue[key], keyPath ? `${keyPath}.${key}` : key, deviationPaths, out)
    }
    return
  }
  if (refValue !== nodeValue) {
    out.diff.push({ key: keyPath || '(root)', ref: refValue, node: nodeValue })
  }
}

function shapeCheck(refValue, nodeValue) {
  // shape 模式：键集 + 每键类型类（null / number / string / boolean / array / object）对齐即过
  const classOf = (value) => {
    if (value === null || value === undefined) return 'null'
    if (Array.isArray(value)) return 'array'
    return typeof value
  }
  const problems = []
  const walkShape = (refPart, nodePart, keyPath) => {
    if (classOf(refPart) !== classOf(nodePart)) {
      problems.push(`${keyPath || '(root)'}: ${classOf(refPart)} vs ${classOf(nodePart)}`)
      return
    }
    if (classOf(refPart) === 'object' && !Array.isArray(refPart) && refPart !== null && nodePart !== null) {
      for (const key of new Set([...Object.keys(refPart), ...Object.keys(nodePart)])) {
        if (!(key in refPart) || !(key in nodePart)) {
          problems.push(`${keyPath ? keyPath + '.' : ''}${key}: 键集不齐`)
          continue
        }
        walkShape(refPart[key], nodePart[key], keyPath ? `${keyPath}.${key}` : key)
      }
    } else if (classOf(refPart) === 'array') {
      if (refPart.length !== nodePart.length) {
        problems.push(`${keyPath}: 数组长度 ${refPart.length} vs ${nodePart.length}`)
        return
      }
      refPart.forEach((item, index) => walkShape(item, nodePart[index], `${keyPath}[${index}]`))
    }
  }
  walkShape(refValue, nodeValue, '')
  return problems
}

// ---------------- 夹具：两栈同一份文件（mtime 钉死，秒级字段无跨栈竞态） ----------------

const PNG_1X1 = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
  'base64',
)
const FIXED_MTIME = new Date(Date.UTC(2026, 0, 1))

function writeFixtures(dataDir) {
  const out = path.join(dataDir, 'output')
  const input = path.join(dataDir, 'input')
  const sub = path.join(out, '子目录')
  fs.mkdirSync(sub, { recursive: true })
  fs.mkdirSync(input, { recursive: true })
  fs.mkdirSync(path.join(dataDir, 'configs'), { recursive: true })
  const files = [
    [path.join(out, '样本.png'), PNG_1X1],
    [path.join(out, '样本.json'), Buffer.from('{}')],
    [path.join(out, 'notes.txt'), Buffer.from('笔记内容', 'utf8')],
    // readme.txt 专供 LLM 类型闸探针（notes.txt 会被 delete 探针删掉）
    [path.join(out, 'readme.txt'), Buffer.from('说明内容', 'utf8')],
    [path.join(sub, 'a.png'), PNG_1X1],
    [path.join(input, '素材.png'), PNG_1X1],
    [path.join(input, '说明.txt'), Buffer.from('说明内容', 'utf8')],
    // LLM 配置夹具：假密钥（形状真、值必假）——密钥闸与掩码判据都吃它，不打公网
    [path.join(dataDir, 'configs', 'llm_config.json'),
      Buffer.from(JSON.stringify({ api_key: 'sk-test1234567890abcd' }), 'utf8')],
  ]
  for (const [p, buf] of files) fs.writeFileSync(p, buf)
  for (const [p] of files) fs.utimesSync(p, FIXED_MTIME, FIXED_MTIME)
}

// ---------------- 探针清单 ----------------

/**
 * mode：
 * - strict   全量深比（归一后），deviation 路径只记账；
 * - shape    键集/类型对齐即过（sysinfo 两路：读数有采样时刻差）；
 * - status   只比状态码与错误码形状，响应体原样记账（引擎相关，批次 7 前必然有差）。
 *
 * expected：重网络/重副作用的探针（云端镜像与刷新要逐文件下载）只记账不判失败；
 * 引擎探针批次 7 起是严格对（探针前等两栈引擎就绪）。序列化风格差异（aiohttp ensure_ascii+空格 vs Node 紧凑 UTF-8）
 * 不算契约：错误信封一律走 strict（解析后深比），字节比只留给真静态文件。
 */
const PROBES = [
  { name: 'version', method: 'GET', path: '/studio/version', mode: 'strict' },
  // 阶段 2 起 Node 宿主多出 `node` 设置键（参照实现冻结，没有这一格）：记账不判失败。
  { name: 'settings-get', method: 'GET', path: '/studio/settings', mode: 'strict', deviation: ['node', 'editable', 'restart_keys'] },
  { name: 'settings-theme', method: 'POST', path: '/studio/settings', body: { theme: 'light' }, mode: 'strict', deviation: ['settings.node', 'settings.editable', 'settings.restart_keys'] },
  { name: 'settings-evil', method: 'POST', path: '/studio/settings', body: { evil: 1 }, mode: 'strict' },
  { name: 'settings-theme-back', method: 'POST', path: '/studio/settings', body: { theme: 'dark' }, mode: 'strict', deviation: ['settings.node', 'settings.editable', 'settings.restart_keys'] },
  // 批 1：素材库 / 版式 / 输入直链
  { name: 'outputs', method: 'GET', path: '/studio/outputs', mode: 'strict' },
  { name: 'inputs', method: 'GET', path: '/studio/inputs', mode: 'strict' },
  { name: 'home-layout-get', method: 'GET', path: '/studio/home/layout', mode: 'strict' },
  {
    name: 'home-layout-save', method: 'POST', path: '/studio/home/layout',
    body: { cols: 3, custom: [{ id: 'c1', title: '卡', target: 'url', url: 'javascript:alert(1)' }] },
    mode: 'strict',
  },
  { name: 'home-layout-reset', method: 'POST', path: '/studio/home/layout/reset', body: {}, mode: 'strict' },
  { name: 'inputs-file-missing', method: 'GET', path: '/engine/inputs/nope.png', mode: 'strict' },
  { name: 'inputs-file-traversal', method: 'GET', path: '/engine/inputs/%2e%2e%2fwin.ini', mode: 'strict' },
  // 批 2：模型库。引擎数据缝批次 7 才接入 —— 参照栈引擎就绪出全量清单，
  // Node 侧如实出空清单：除 success/model_root 外全部按预期差异记账。
  {
    name: 'models', method: 'GET', path: '/studio/models', mode: 'strict',
  },
  {
    name: 'models-lite', method: 'GET', path: '/studio/models?lite=1', mode: 'strict',
  },
  {
    name: 'gaps', method: 'GET', path: '/studio/models/gaps', mode: 'strict',
  },
  // 批 3：任务 / 画布 / 技能 / 配方 / 姿势 / 词库。
  // 跨栈竞态键（那一发的时间戳 id、秒级 mtime）按偏差记账，其余严格对。
  { name: 'tasks', method: 'GET', path: '/studio/tasks', mode: 'strict' },
  { name: 'canvas-list', method: 'GET', path: '/studio/canvas/list', mode: 'strict' },
  { name: 'canvas-bad-id', method: 'GET', path: '/studio/canvas/project?id=..%2Fevil', mode: 'strict' },
  {
    name: 'canvas-save', method: 'POST', path: '/studio/canvas/project',
    body: { title: 'T', nodes: [{ id: 'n1', type: 'gen' }] }, mode: 'strict',
    deviation: ['id', 'updated'], // id 是那一发的时间戳十六进制，updated 是那一发的写入时刻
  },
  { name: 'skills-list', method: 'GET', path: '/studio/skills', mode: 'strict' },
  {
    name: 'skills-save', method: 'POST', path: '/studio/skills/save',
    body: { title: 'rt', body: 'x' }, mode: 'strict',
    deviation: ['skill.modified'], // 秒级 mtime 跨栈有竞态
  },
  {
    name: 'skills-load', method: 'POST', path: '/studio/skills/load', body: { id: 'rt' },
    mode: 'strict', deviation: ['skill.modified'],
  },
  { name: 'skills-delete', method: 'POST', path: '/studio/skills/delete', body: { id: 'rt' }, mode: 'strict' },
  {
    name: 'recipes-save', method: 'POST', path: '/studio/recipes/save',
    body: { name: 'parity-r1', title: 'T', segments: [{ prompt: 'p', duration_sec: 5 }] },
    mode: 'strict', deviation: ['recipe.updated'],
  },
  {
    name: 'recipes-load', method: 'POST', path: '/studio/recipes/load', body: { name: 'parity-r1' },
    mode: 'strict', deviation: ['recipe.updated'],
  },
  { name: 'recipes-spec', method: 'POST', path: '/studio/recipes/director_spec', body: { name: 'parity-r1' }, mode: 'strict' },
  { name: 'recipes-delete', method: 'POST', path: '/studio/recipes/delete', body: { name: 'parity-r1' }, mode: 'strict' },
  { name: 'recipes-asset-404', method: 'GET', path: '/studio/recipes/asset?name=parity-r1&file=x.png', mode: 'strict' },
  { name: 'pose-status', method: 'GET', path: '/studio/pose/status', mode: 'strict' },
  { name: 'pose-scene-save', method: 'POST', path: '/studio/pose/scene', body: { name: 't', scene: { bones: 1 } }, mode: 'strict' },
  { name: 'pose-scene-load', method: 'GET', path: '/studio/pose/scene?name=t', mode: 'strict' },
  { name: 'pose-scene-delete', method: 'POST', path: '/studio/pose/scene/delete', body: { name: 't' }, mode: 'strict' },
  { name: 'pose-export-bad', method: 'POST', path: '/studio/pose/export_image', body: { data: '!!' }, mode: 'strict' },
  { name: 'pose-dist-prefix', method: 'GET', path: '/pose-dist/index.html', mode: 'strict' },
  { name: 'prompts-save', method: 'POST', path: '/studio/prompts/save', body: { name: '测试', text: '内容' }, mode: 'strict' },
  { name: 'prompts-list', method: 'POST', path: '/studio/prompts/list', body: {}, mode: 'strict', deviation: ['prompts'] },
  { name: 'prompts-load', method: 'POST', path: '/studio/prompts/load', body: { name: '测试' }, mode: 'strict' },
  { name: 'prompts-lines', method: 'POST', path: '/studio/prompts/lines', body: { name: '测试' }, mode: 'strict' },
  { name: 'prompts-random', method: 'POST', path: '/studio/prompts/random', body: { count: 2 }, mode: 'strict' },
  { name: 'prompts-cover-404', method: 'GET', path: '/studio/prompts/cover?name=测试', mode: 'strict' },
  { name: 'prompts-delete', method: 'POST', path: '/studio/prompts/delete', body: { name: '测试' }, mode: 'strict' },
  // 批 4：素材库 / 云端根。夹具在探针前写进两栈数据根（mtime 钉死，秒级字段无跨栈竞态）。
  { name: 'media-roots', method: 'GET', path: '/studio/media/roots', mode: 'strict' },
  { name: 'media-dirs', method: 'GET', path: '/studio/media/dirs', mode: 'strict' },
  { name: 'media-tree-output', method: 'GET', path: '/studio/media/tree?id=output', mode: 'strict' },
  { name: 'media-list-output', method: 'GET', path: '/studio/media/list?id=output', mode: 'strict' },
  { name: 'media-list-gallery', method: 'GET', path: '/studio/media/list?id=gallery', mode: 'strict' },
  { name: 'media-list-input', method: 'GET', path: '/studio/media/list?id=input', mode: 'strict' },
  // 批 1 补探针：素材清单（夹具 mtime 钉死，modified 无跨栈竞态；跑在 take/delete 之前）
  { name: 'outputs', method: 'GET', path: '/studio/outputs', mode: 'strict' },
  { name: 'inputs', method: 'GET', path: '/studio/inputs', mode: 'strict' },
  // 批 6：配对（回环档数据是确定性的；direct_url 里的 token 归一时剥掉）
  { name: 'pair-get', method: 'GET', path: '/studio/pair', mode: 'strict' },
  { name: 'pair-token-loopback', method: 'POST', path: '/studio/pair/token', body: {}, mode: 'strict' },
  { name: 'pair-redeem-missing', method: 'GET', path: '/pair', mode: 'text' },
  { name: 'media-kind-material', method: 'GET', path: '/studio/media/kind?tab=material&kind=image', mode: 'strict' },
  { name: 'media-kind-output', method: 'GET', path: '/studio/media/kind?tab=output', mode: 'strict' },
  { name: 'media-asset-file', method: 'GET', path: '/studio/media/asset?id=output/样本.png&mode=file', mode: 'binary' },
  { name: 'media-asset-thumb', method: 'GET', path: '/studio/media/asset?id=output/样本.png&mode=thumb&w=320', mode: 'ctype' },
  { name: 'media-asset-text', method: 'GET', path: '/studio/media/asset?id=output/notes.txt&mode=text', mode: 'strict' },
  { name: 'media-asset-thumb-txt', method: 'GET', path: '/studio/media/asset?id=output/notes.txt&mode=thumb', mode: 'strict' },
  { name: 'media-asset-mode-missing', method: 'GET', path: '/studio/media/asset?id=output/样本.png', mode: 'strict' },
  { name: 'media-asset-bad-id', method: 'GET', path: '/studio/media/asset?id=bogus/x&mode=file', mode: 'strict' },
  { name: 'cloud-status', method: 'GET', path: '/studio/cloud/status', mode: 'strict' },
  // 云端网络腿批次 5 已接：两栈都打真云端 —— 有网同拿一份索引（严格对），
  // 没网同走回落/显式 offline（也严格对）。镜像/刷新两发重（逐文件下载），只记账。
  { name: 'cloud-list', method: 'GET', path: '/studio/media/list?id=cloud', mode: 'strict' },
  { name: 'prompts-mirror', method: 'POST', path: '/studio/prompts/mirror', body: {}, mode: 'status', expected: true, timeoutMs: 120_000 },
  { name: 'cloud-refresh', method: 'POST', path: '/studio/cloud/refresh', body: {}, mode: 'status', expected: true, timeoutMs: 120_000 },
  // 变动探针放最后（take 复制进 input、delete 删 notes.txt）：上面的只读探针都跑完了。
  {
    name: 'media-take', method: 'POST', path: '/studio/media/take',
    body: { id: 'output/样本.png' }, mode: 'strict',
    deviation: ['modified'], // 复制时刻是那一发的 now
  },
  { name: 'media-delete', method: 'POST', path: '/studio/media/delete', body: { id: 'output/notes.txt' }, mode: 'strict' },
  // 批 5：LLM 链（假密钥夹具在位 → 掩码 / 闸门 / 校验全是确定性的，不打公网）
  { name: 'llm-config-get', method: 'GET', path: '/studio/llm/config', mode: 'strict' },
  { name: 'llm-config-post-temp', method: 'POST', path: '/studio/llm/config', body: { temperature: 99 }, mode: 'strict' },
  { name: 'llm-config-post-unknown', method: 'POST', path: '/studio/llm/config', body: { evil: 1 }, mode: 'strict' },
  { name: 'llm-stream-task-unknown', method: 'POST', path: '/studio/llm/stream', body: { task: 'bogus' }, mode: 'strict' },
  { name: 'llm-reverse-bad-id', method: 'POST', path: '/studio/llm/reverse', body: { id: 'bogus' }, mode: 'strict' },
  { name: 'llm-reverse-type', method: 'POST', path: '/studio/llm/reverse', body: { id: 'output/readme.txt' }, mode: 'strict' },
  { name: 'llm-reverse-video-type', method: 'POST', path: '/studio/llm/reverse-video', body: { id: 'output/readme.txt' }, mode: 'strict' },
  // 批 5b：模型取件 hub（全部确定性路径：清单未命中 / 清单外仓库 / coerce / 空快照，不打网络）
  { name: 'hub-state', method: 'GET', path: '/studio/models/hub/state', mode: 'strict' },
  { name: 'hub-settings-coerce', method: 'POST', path: '/studio/models/hub/settings', body: { source: 'bogus', timeout_total: 3 }, mode: 'strict' },
  { name: 'hub-start-unknown', method: 'POST', path: '/studio/models/hub/start', body: { item_id: 'nope' }, mode: 'strict' },
  { name: 'hub-files-foreign', method: 'POST', path: '/studio/models/hub/files', body: { repo: 'zzz/NotInCatalog' }, mode: 'strict' },
  { name: 'hub-pause-idle', method: 'POST', path: '/studio/models/hub/pause', body: {}, mode: 'strict' },
  {
    name: 'caps', method: 'GET', path: '/studio/caps', mode: 'strict',
    // 引擎就绪后 manifest/notes/frames_grid_note 全对齐；只剩 LoRA family 一格：
    // Node 侧没有引擎 registry 的 header 签名腿，恒空串（参照实现进程内直读）。
    deviation: ['loras'],
  },
  {
    name: 'info', method: 'GET', path: '/studio/info', mode: 'strict',
    // engine_stage：子进程形态的装配段粒度与进程内不同（spawn/probing/ready vs deps/torch/api/init）；
    // cloud：mirror/refresh 探针先后把两栈缓存写出差，子树按偏差记账；
    // caps.loras：LoRA 的 family 是引擎 registry 的 header 签名腿，引擎 HTTP 口没暴露它 ——
    // Node 侧恒空串（available/abs_path/strength 三格都严格对，只有这一格缺口）。
    deviation: ['engine_stage', 'cloud', 'caps.loras'],
  },
  { name: 'memory', method: 'GET', path: '/studio/memory', mode: 'shape' },
  {
    name: 'telemetry', method: 'GET', path: '/studio/telemetry', mode: 'shape',
    deviation: ['source', 'gpus', 'cpu_util_pct', 'cpu_cores', 'vram_used_mb', 'vram_total_mb'],
  },
  { name: 'startup-status', method: 'GET', path: '/studio/startup/status', mode: 'status' },
  // 引擎口（批次 7：Node 栈走引擎 HTTP 子进程代理）。探针前等两栈引擎都就绪
  // （main 里 waitForEngineHealthy），所以这些发是严格对：
  // health 留 status 模式 —— vram_free_mib 是动态读数；其余响应体逐字对齐。
  { name: 'engine-health', method: 'GET', path: '/engine/health', mode: 'status' },
  { name: 'engine-manifest', method: 'GET', path: '/engine/manifest', mode: 'strict' },
  { name: 'engine-jobs', method: 'GET', path: '/engine/jobs', mode: 'strict' },
  { name: 'engine-job-404', method: 'GET', path: '/engine/jobs/parity-nope', mode: 'strict' },
  // 请求体带未知字段：引擎 schema 显式拒（400），绝不在探针里真提交生成作业
  { name: 'engine-generate', method: 'POST', path: '/engine/image/generate', body: { prompt: 'x', nope: 1 }, mode: 'strict' },
  // 非 multipart 请求体：参照栈这一发是 500 —— 它这版 aiohttp 的 multipart() 永不回
  // None，`upload_body_invalid` 是死分支，脏体直接掀桌；Node 侧按参照**意图**实现
  // （400 + 显式码）。崩溃不是契约，按预期差异记账。
  { name: 'engine-uploads-gate', method: 'POST', path: '/engine/uploads', body: {}, mode: 'strict', expected: true },
  // 静态面的错误信封：解析后深比（序列化风格不是契约）
  { name: 'static-missing-js', method: 'GET', path: '/definitely-missing.js', mode: 'strict' },
  { name: 'static-traversal', method: 'GET', path: '/%2e%2e%2fwin.ini', mode: 'strict' },
]

async function runProbe(probe, refBase, nodeBase, normalize) {
  const started = Date.now()
  let refRes
  let nodeRes
  try {
    refRes = await fetchJson(refBase, probe.method, probe.path, probe.body, probe.timeoutMs)
    nodeRes = await fetchJson(nodeBase, probe.method, probe.path, probe.body, probe.timeoutMs)
  } catch (exc) {
    // 单发探针自身炸了（连接断 / 超时）：记账为 probe-error，不炸整场台架
    return {
      name: probe.name, method: probe.method, path: probe.path, mode: probe.mode,
      expected: probe.expected === true, status: 'probe-error',
      error: String(exc instanceof Error ? exc.message : exc), ms: Date.now() - started,
    }
  }
  const entry = {
    name: probe.name, method: probe.method, path: probe.path, mode: probe.mode,
    expected: probe.expected === true,
    refStatus: refRes.status, nodeStatus: nodeRes.status, ms: Date.now() - started,
  }
  if (probe.mode === 'status') {
    entry.status = refRes.status === nodeRes.status ? 'status-match' : 'status-diff'
    entry.refBody = refRes.json ?? refRes.text
    entry.nodeBody = nodeRes.json ?? nodeRes.text
    return entry
  }
  if (probe.mode === 'text') {
    // 落地页那类纯文本响应：状态 + 逐字全文（页面里没有易变位）
    const same = refRes.status === nodeRes.status && refRes.text === nodeRes.text
    entry.status = same ? 'match' : 'diff'
    if (!same) {
      entry.detail = `status ${refRes.status}/${nodeRes.status}`
        + (refRes.text === nodeRes.text ? '' : '；正文不同')
    }
    return entry
  }
  if (probe.mode === 'binary') {
    // 原文件直链：两栈喂的是同一份字节 —— 状态 + 字节 + 内容类型全等才算对齐
    const same = refRes.status === nodeRes.status
      && refRes.buf.equals(nodeRes.buf)
      && refRes.ctype === nodeRes.ctype
    entry.status = same ? 'match' : 'diff'
    if (!same) {
      entry.detail = `status ${refRes.status}/${nodeRes.status} bytes ${refRes.buf.length}/${nodeRes.buf.length} ctype ${refRes.ctype}/${nodeRes.ctype}`
    }
    return entry
  }
  if (probe.mode === 'ctype') {
    // 出图腿（Pillow vs sharp 编码字节必然不同）：状态 + 内容类型对齐即过
    const same = refRes.status === nodeRes.status && refRes.ctype === nodeRes.ctype
    entry.status = same ? 'match' : 'diff'
    if (!same) {
      entry.detail = `status ${refRes.status}/${nodeRes.status} ctype ${refRes.ctype}/${nodeRes.ctype}`
    }
    return entry
  }
  if (refRes.status !== nodeRes.status) {
    entry.status = 'status-diff'
    entry.refBody = refRes.json ?? refRes.text
    entry.nodeBody = nodeRes.json ?? nodeRes.text
    return entry
  }
  if (probe.mode === 'shape') {
    const problems = shapeCheck(refRes.json, nodeRes.json)
    entry.status = problems.length ? 'shape-diff' : 'shape-ok'
    if (problems.length) entry.problems = problems
    entry.ref = refRes.json
    entry.node = nodeRes.json
    return entry
  }
  // strict：归一后深比
  const refNorm = normalize(refRes.json, '')
  const nodeNorm = normalize(nodeRes.json, '')
  const out = { diff: [], deviation: [] }
  deepDiff(refNorm, nodeNorm, '', probe.deviation || [], out)
  entry.status = out.diff.length ? 'diff' : 'match'
  if (out.diff.length) entry.diff = out.diff.slice(0, 20)
  if (out.deviation.length) entry.deviation = out.deviation.slice(0, 40)
  return entry
}

// ---------------- 静态字节比对 ----------------

async function probeBytes(name, routePath, refBase, nodeBase) {
  const grab = async (base) => {
    const res = await fetch(base + routePath)
    const buf = Buffer.from(await res.arrayBuffer())
    return { status: res.status, buf, cache: res.headers.get('cache-control') }
  }
  const refRes = await grab(refBase)
  const nodeRes = await grab(nodeBase)
  const entry = { name, method: 'GET', path: routePath, mode: 'bytes', refStatus: refRes.status, nodeStatus: nodeRes.status }
  if (refRes.status !== nodeRes.status) {
    entry.status = 'status-diff'
  } else if (!refRes.buf.equals(nodeRes.buf)) {
    entry.status = 'diff'
    entry.detail = `bytes differ: ref=${refRes.buf.length} node=${nodeRes.buf.length}`
  } else {
    entry.status = refRes.cache === nodeRes.cache ? 'match' : 'header-diff'
    entry.detail = `cache-control ref=${refRes.cache} node=${nodeRes.cache}`
  }
  return entry
}

// ---------------- smoke 挂跑 ----------------

async function runSmokeWeb(base, label, waitEngineMs) {
  if (waitEngineMs > 0) {
    const deadline = Date.now() + waitEngineMs
    while (Date.now() < deadline) {
      try {
        const res = await fetchJson(base, 'GET', '/engine/health', undefined, 5000)
        if (res.status === 200 && res.json && res.json.ok === true) break
      } catch { /* 装配中 */ }
      await new Promise((resolve) => setTimeout(resolve, 3000))
    }
  }
  const script = path.join(STUDIO_ROOT, 'scripts', 'smoke_web.py')
  try {
    const { stdout } = await execFileAsync(PY, [script, base], {
      cwd: STUDIO_ROOT, timeout: 240_000, windowsHide: true, maxBuffer: 8 * 1024 * 1024,
      // Python 控制台输出钉 UTF-8：不然中文判据名在 GBK 控制台下成乱码，报告没法读
      env: { ...process.env, PYTHONIOENCODING: 'utf-8' },
    })
    return { label, ok: true, output: stdout }
  } catch (exc) {
    // 崩溃判据在 stderr 的 Traceback 里：stdout+stderr 一起收，报告才看得见崩溃点
    const parts = [String(exc.stdout || ''), String(exc.stderr || '')].filter(Boolean)
    return { label, ok: false, output: parts.join('\n') || String(exc.message || '') }
  }
}

// ---------------- 就绪行与握手文件（批 6：两条就绪口径） ----------------

/**
 * `NEO_READY {json}` 是桌面壳唯一认的握手行；握手文件（run/desktop_handoff.json）
 * 给壳侧导航。两栈各生成各的随机 token —— 键集 / 端口 / sha256 对账，token 本身不跨栈比。
 */
function checkReadyAndHandoff(refLogText, nodeLogText, nodeData, nodePort) {
  const issues = []
  const notes = []
  const grab = (text) => {
    const m = /NEO_READY (\{.*\})/.exec(text)
    if (!m) return null
    try {
      return JSON.parse(m[1])
    } catch {
      return null
    }
  }
  const refReady = grab(refLogText)
  const nodeReady = grab(nodeLogText)
  if (!nodeReady) issues.push('Node 栈没打 NEO_READY 就绪行')
  if (!refReady) issues.push('参照栈没打 NEO_READY 就绪行')
  if (nodeReady && refReady) {
    const refKeys = Object.keys(refReady).sort().join(',')
    const nodeKeys = Object.keys(nodeReady).sort().join(',')
    if (refKeys !== nodeKeys) issues.push(`NEO_READY 键集不齐：ref=${refKeys} node=${nodeKeys}`)
    notes.push(`engine_state：bind 时刻两栈都报 starting（引擎还没落定 —— 窗口先出口径）`)
    notes.push(`generation：ref=${refReady.generation} node=${nodeReady.generation}（参照栈 --no-handoff 恒 0）`)
    notes.push('token：两栈各生成各的随机会话密钥，不跨栈比')
  }
  const handoffPath = path.join(nodeData, 'run', 'desktop_handoff.json')
  if (!fs.existsSync(handoffPath)) {
    issues.push('Node 栈没写握手文件 run/desktop_handoff.json')
  } else {
    try {
      const h = JSON.parse(fs.readFileSync(handoffPath, 'utf8'))
      if (h.schema_version !== 1) issues.push(`握手 schema_version=${h.schema_version}（要 1）`)
      if (h.kind !== 'tauri') issues.push(`握手 kind=${h.kind}（要 tauri）`)
      if (h.port !== nodePort) issues.push(`握手 port=${h.port}（要 ${nodePort}）`)
      if (!(Number(h.generation) >= 1)) issues.push(`握手 generation=${h.generation}（要 ≥1）`)
      if (nodeReady) {
        if (h.token !== nodeReady.token) issues.push('握手文件 token 与 NEO_READY 不一致')
        const expect = crypto.createHash('sha256').update(String(nodeReady.token), 'utf8').digest('hex')
        if (h.token_sha256 !== expect) issues.push('握手 token_sha256 校验不过')
      }
    } catch (exc) {
      issues.push(`握手文件读不出：${String(exc)}`)
    }
  }
  return { issues, notes, nodeReady, refReady }
}

// ---------------- 主流程 ----------------

async function main() {
  if (!fs.existsSync(PY)) throw new Error(`参照栈解释器不存在：${PY}`)
  if (!fs.existsSync(TSX_CLI)) throw new Error(`tsx 不在：${TSX_CLI}（先 npm install）`)

  const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19)
  fs.mkdirSync(RUN_BASE, { recursive: true })
  const runRoot = fs.mkdtempSync(path.join(RUN_BASE, `run-${stamp}-`))
  const refData = path.join(runRoot, 'ref-data')
  const nodeData = path.join(runRoot, 'node-data')
  fs.mkdirSync(refData, { recursive: true })
  fs.mkdirSync(nodeData, { recursive: true })

  const refPort = await pickPort(18860)
  const nodePort = await pickPort(18861)
  const refBase = `http://127.0.0.1:${refPort}`
  const nodeBase = `http://127.0.0.1:${nodePort}`

  const refLog = []
  const nodeLog = []
  console.log(`参照栈：python -m neostudio.launcher --port ${refPort}（数据根 ${refData}）`)
  const refProc = startStack('ref', PY,
    ['-m', 'neostudio.launcher', '--port', String(refPort), '--no-handoff'],
    {}, STUDIO_ROOT,
    { PYTHONPATH: path.join(STUDIO_ROOT, 'app'), NEO_STUDIO_DATA: refData, PYTHONIOENCODING: 'utf-8' },
    refLog)

  console.log(`Node 栈：tsx src/host.ts --port ${nodePort}（数据根 ${nodeData}）`)
  const nodeProc = startStack('node', process.execPath,
    [TSX_CLI, path.join(HOST_ROOT, 'src', 'host.ts'), '--port', String(nodePort), '--data-dir', nodeData],
    {}, HOST_ROOT, { NEO_STUDIO_DATA: nodeData, PYTHONIOENCODING: 'utf-8' }, nodeLog)

  const report = {
    generated_at: new Date().toISOString(),
    smoke: SMOKE,
    stacks: {
      ref: { base: refBase, port: refPort, dataDir: refData, pid: refProc.pid },
      node: { base: nodeBase, port: nodePort, dataDir: nodeData, pid: nodeProc.pid },
    },
    probes: [],
    statics: [],
    smoke: null,
    summary: null,
  }

  try {
    await waitForVersion(refBase, 90_000, '参照栈')
    await waitForVersion(nodeBase, 60_000, 'Node 栈')
    // 夹具写进两栈数据根：素材库 / 直链探针吃同一份字节、同一个 mtime
    writeFixtures(refData)
    writeFixtures(nodeData)
    // 两栈引擎都就绪再开探针（批次 7：参照栈进程内装配、Node 栈子进程装配 ——
    // 引擎探针是严格对，探针时刻引擎没就绪就会拿 starting 态来比，那是竞态不是差异）
    console.log('等两栈引擎就绪（各最长 300s）…')
    await Promise.all([
      waitForEngineHealthy(refBase, '参照栈'),
      waitForEngineHealthy(nodeBase, 'Node 栈'),
    ])
    console.log('两栈引擎就绪，开始探针…')

    const normalize = makeNormalizer(refData, nodeData, refPort, nodePort)
    for (const probe of PROBES) {
      const entry = await runProbe(probe, refBase, nodeBase, normalize)
      report.probes.push(entry)
      const ok = ['match', 'shape-ok', 'status-match'].includes(entry.status)
      const mark = ok ? '✓' : (entry.expected ? '·' : '✗')
      console.log(`  ${mark} ${entry.name.padEnd(22)} ${entry.status}`
        + `  ref=${entry.refStatus} node=${entry.nodeStatus}`)
    }

    // 静态托管：两栈吃同一份 web/dist，字节应相等（错误信封已挪进 strict 探针比解析值）
    const distIndex = path.join(STUDIO_ROOT, 'web', 'dist', 'index.html')
    if (fs.existsSync(distIndex)) {
      report.statics.push(await probeBytes('static-home', '/', refBase, nodeBase))
      report.statics.push(await probeBytes('static-spa-route', '/studio/whatever-spa-route', refBase, nodeBase))
    }
    for (const entry of report.statics) {
      const mark = entry.status === 'match' ? '✓' : '✗'
      console.log(`  ${mark} ${entry.name.padEnd(22)} ${entry.status}${entry.detail ? `  ${entry.detail}` : ''}`)
    }

    if (SMOKE) {
      console.log('smoke_web.py：参照栈（等引擎就绪，最长 150s）…')
      const refSmoke = await runSmokeWeb(refBase, 'ref', 150_000)
      console.log('smoke_web.py：Node 栈…')
      const nodeSmoke = await runSmokeWeb(nodeBase, 'node', 0)
      const parse = (run) => {
        const checks = []
        for (const line of String(run.output).split(/\r?\n/)) {
          const m = line.match(/^\s*(PASS|FAIL|SKIP)\s+(.+?)(?:\s{2,}|$)/)
          if (m) checks.push({ verdict: m[1], name: m[2].trim() })
        }
        // 冒烟脚本在未迁路由上可能崩（HTML 回退体喂给 json 判据）：崩溃点本身就是迁移欠账的标记
        const crashed = /Traceback \(most recent call last\)/.test(String(run.output))
        return { ...run, checks, crashed }
      }
      report.smoke = { ref: parse(refSmoke), node: parse(nodeSmoke) }
      const refFailed = report.smoke.ref.checks.filter((c) => c.verdict === 'FAIL').map((c) => c.name)
      const nodeFailed = report.smoke.node.checks.filter((c) => c.verdict === 'FAIL').map((c) => c.name)
      console.log(`  smoke 参照栈失败 ${refFailed.length} 项`
        + `${report.smoke.ref.crashed ? '（崩溃）' : ''}；Node 栈失败 ${nodeFailed.length} 项`
        + `${report.smoke.node.crashed ? '（崩溃 = 撞上未迁路由，差集即迁移欠账）' : ''}`)
      for (const name of nodeFailed) console.log(`    Node FAIL: ${name}`)
    }

    const OK = new Set(['match', 'shape-ok', 'status-match'])
    const unexpected = [
      ...report.probes.filter((p) => !OK.has(p.status) && !p.expected),
      ...report.statics.filter((s) => s.status !== 'match'),
    ]
    const expectedDiffs = report.probes.filter((p) => !OK.has(p.status) && p.expected)
    // 就绪行与握手文件（批 6）：结构判据不过 = 意外差异
    report.ready = checkReadyAndHandoff(refLog.join(''), nodeLog.join(''), nodeData, nodePort)
    for (const issue of report.ready.issues) unexpected.push({ name: 'ready', status: 'diff', detail: issue })
    for (const note of report.ready.notes) console.log(`  · ${note}`)
    report.summary = {
      probes: report.probes.length,
      matched: report.probes.filter((p) => OK.has(p.status)).length,
      statics: report.statics.length,
      staticsMatched: report.statics.filter((s) => s.status === 'match').length,
      unexpected: unexpected.length,
      expectedDiffs: expectedDiffs.length,
      deviationEntries: report.probes.reduce((sum, p) => sum + (p.deviation?.length || 0), 0),
    }

    const reportsDir = path.join(HOST_ROOT, 'reports')
    fs.mkdirSync(reportsDir, { recursive: true })
    const reportPath = path.join(reportsDir, `parity-${stamp}.json`)
    fs.writeFileSync(reportPath, JSON.stringify({ ...report, logs: { ref: refLog.join(''), node: nodeLog.join('') } }, null, 1), 'utf8')
    console.log(`\n报告：${reportPath}`)
    console.log(`摘要：探针 ${report.summary.matched}/${report.summary.probes} 对齐，`
      + `静态 ${report.summary.staticsMatched}/${report.summary.statics} 对齐，`
      + `意外差异 ${report.summary.unexpected}，预期差异（重网络探针记账）${report.summary.expectedDiffs}，`
      + `deviation 记账 ${report.summary.deviationEntries} 条`)

    if (expectedDiffs.length) {
      console.log('预期差异（引擎未接入，记账）：'
        + expectedDiffs.map((p) => `${p.name}(ref=${p.refStatus}/node=${p.nodeStatus})`).join('、'))
    }
    if (unexpected.length) {
      console.log('意外差异明细：')
      for (const entry of unexpected) {
        console.log(`  - ${entry.name}: ${entry.status}`
          + (entry.diff ? ` ${JSON.stringify(entry.diff.slice(0, 5))}` : '')
          + (entry.problems ? ` ${entry.problems.slice(0, 5).join('; ')}` : '')
          + (entry.detail ? ` ${entry.detail}` : '')
          + (entry.error ? ` ${entry.error}` : ''))
      }
    }
    return unexpected.length ? 1 : 0
  } finally {
    await killTree(refProc)
    await killTree(nodeProc)
    if (!KEEP) {
      try { fs.rmSync(runRoot, { recursive: true, force: true, maxRetries: 3 }) } catch { /* 尽力回收 */ }
    } else {
      console.log(`--keep：临时数据根保留在 ${runRoot}`)
    }
  }
}

main().then((code) => process.exit(code)).catch((exc) => {
  console.error(`parity 台架自身出错：${exc instanceof Error ? exc.stack : String(exc)}`)
  process.exit(2)
})