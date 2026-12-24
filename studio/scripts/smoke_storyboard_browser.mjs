/**
 * smoke_storyboard_browser.mjs — 故事板链端对端：真进程 + 真浏览器（Playwright）+ 真 LLM。
 *
 * 与 smoke_storyboard.py（假端点版）同一条链，三处换成真的：
 *   - LLM：真端点（用户 llm_config.json 那档本机服务，max_tokens 抬到 8192 ——
 *     thinking 也吃这个额度，2048 有截断镜头表的风险）；
 *   - 浏览器：画布故事板节点真按下去（运行钮 → SSE 收帧 → 解析 → 行列表上屏）+
 *     Agent 页 composer 真发起（目标 → 真大脑 → storyboard_shots → canvas_save → finish）；
 *   - 证据：每步截图 + 整程录屏落 scripts/tmp/sb-browser/。
 *
 * host 侧仍是真子进程（临时数据根 --data-dir、--no-handoff、用户配置零污染）。
 * 画布先经 API 铺好（文本节点 + 故事板节点 + 连线）—— 画布页起手自动打开最近一张；
 * Agent 腿的写闸走 API 打开（agent_writes）。引擎就绪是硬前提：故事板运行钮的闸
 * 只认 caps.features.llm，引擎没起 caps 是空的。
 *
 * 判据（真模型内容非确定，只校形状与明账）：
 *   L0 host 就绪 + 引擎就绪；
 *   L1 画布腿：故事板节点渲染 → 按运行钮 → 行列表出镜头（≥1 行、每行有正文与时长 chip）
 *      → 状态行 / 状态条报数 → API 读回 shots 与行数对账；
 *   L2 Agent 腿：composer 填目标 → 发起 → 真大脑跑到终态（会话记录 succeeded + 摘要）
 *      → 新画布落盘（故事板节点带 shots）→ 写闸收回。
 *
 * 用法：
 *   node scripts/smoke_storyboard_browser.mjs [--headed] [--keep]
 *
 * 退出码 = 红的判据数（0 = 全过）。控制台 ASCII only（CJK 只进 DOM / 截图 / 数据文件，
 * cp936 在管道里会把中文拧成乱码）；源文件 UTF-8 无 BOM。
 */
import { createRequire } from 'node:module'
import { spawn, execFileSync } from 'node:child_process'
import fs from 'node:fs'
import net from 'node:net'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const HERE = path.dirname(fileURLToPath(import.meta.url))
const STUDIO = path.resolve(HERE, '..')
const HOST_JS = path.join(STUDIO, 'host', 'dist', 'host.js')
const SHOT_DIR = path.join(HERE, 'tmp', 'sb-browser')
const USER_LLM_CONFIG = path.join(STUDIO, 'data', 'configs', 'llm_config.json')

const webRequire = createRequire(path.join(STUDIO, 'web', 'package.json'))
const { chromium } = webRequire('playwright')

const HEADED = process.argv.includes('--headed')
const KEEP = process.argv.includes('--keep')

const IDEA = '深夜的 ramen 小店里，厨师煮一碗面，客人坐下。'
const AGENT_GOAL = `把想法「${IDEA}」拆成故事板镜头表，落到一张新画布上（标题写「ramen 故事板」）。`
const SEED_CANVAS = 'sb-browser-seed'

/* ---------- 小件 ---------- */

function ascii(text) {
  return String(text).replace(/[^\x00-\x7F]/g, (ch) => '\\u' + ch.codePointAt(0).toString(16).padStart(4, '0'))
}

function freePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer()
    srv.once('error', reject)
    srv.listen(0, '127.0.0.1', () => {
      const { port } = srv.address()
      srv.close(() => resolve(port))
    })
  })
}

function nodeExe() {
  const env = process.env.NEO_STUDIO_NODE
  if (env) return env
  const cand = path.join(STUDIO, 'runtime', 'node.exe')
  return fs.existsSync(cand) ? cand : 'node'
}

/* ---------- 判据账 ---------- */

let failures = 0
function check(name, ok, note = '') {
  if (!ok) failures += 1
  const line = `  [${ok ? 'ok' : 'FAIL'}] ${name}`
  process.stdout.write(line + (note ? `  - ${ascii(note)}` : '') + '\n')
}

async function main() {
  if (!fs.existsSync(HOST_JS)) {
    process.stdout.write(`FAIL host not built: ${HOST_JS} missing (run npm --prefix host run build first)\n`)
    return 1
  }
  if (!fs.existsSync(USER_LLM_CONFIG)) {
    process.stdout.write(`FAIL no user llm_config.json at ${USER_LLM_CONFIG} (real-LLM leg needs one)\n`)
    return 1
  }
  fs.mkdirSync(SHOT_DIR, { recursive: true })

  /* ----  fixtures: temp data dir + real LLM config (max_tokens up) ---- */
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'sb-browser-'))
  fs.mkdirSync(path.join(tmp, 'configs'), { recursive: true })
  const userCfg = JSON.parse(fs.readFileSync(USER_LLM_CONFIG, 'utf8'))
  fs.writeFileSync(path.join(tmp, 'configs', 'llm_config.json'), JSON.stringify({
    ...userCfg, max_tokens: 8192,
  }), 'utf8')

  /* ----  spawn host ---- */
  const port = await freePort()
  const base = `http://127.0.0.1:${port}`
  const hostLog = []
  const proc = spawn(nodeExe(), [
    HOST_JS, '--port', String(port), '--listen', 'loopback', '--no-handoff', '--data-dir', tmp,
  ], { cwd: STUDIO, stdio: ['ignore', 'pipe', 'pipe'] })
  for (const stream of [proc.stdout, proc.stderr]) {
    stream.setEncoding('utf8')
    stream.on('data', (chunk) => {
      for (const line of String(chunk).split('\n')) hostLog.push(line)
    })
  }
  process.stdout.write(`[sb-browser] data dir ${tmp}  host ${base}  llm ${userCfg.provider} model=${userCfg.model}\n`)

  const api = async (method, route, body) => {
    const opts = { method, headers: { 'content-type': 'application/json' } }
    if (body !== undefined) opts.body = JSON.stringify(body)
    const res = await fetch(base + route, opts)
    let payload = null
    try { payload = await res.json() } catch { payload = null }
    return [res.status, payload]
  }

  const stopHost = () => {
    if (proc.exitCode === null && proc.signalCode === null) {
      if (process.platform === 'win32') {
        try { execFileSync('taskkill', ['/PID', String(proc.pid), '/T', '/F'], { stdio: 'ignore' }) } catch { /* 已走 */ }
      } else {
        proc.kill('SIGKILL')
      }
    }
  }

  const shot = async (page, name) => {
    await page.screenshot({ path: path.join(SHOT_DIR, `${name}.png`) })
    process.stdout.write(`  [shot] ${name}.png\n`)
  }

  let browser = null
  let context = null
  let page = null
  try {
    /* ----  L0: host ready + engine ready (caps gate for the run button) ---- */
    const up = await (async () => {
      for (let i = 0; i < 120; i += 1) {
        if (proc.exitCode !== null) return false
        try {
          const [st, body] = await api('GET', '/studio/info')
          if (st === 200) return body
        } catch { /* not up yet */ }
        await new Promise((r) => setTimeout(r, 1000))
      }
      return false
    })()
    check('L0.1 host ready (/studio/info)', up !== false, up === false ? 'host did not come up' : '')
    if (up === false) {
      process.stdout.write('  host log tail:\n')
      for (const line of hostLog.slice(-20)) process.stdout.write('    ' + ascii(line) + '\n')
      return failures + 1
    }

    let engineReady = false
    for (let i = 0; i < 120; i += 1) {
      try {
        const [, body] = await api('GET', '/studio/info')
        if (body && body.engine_state === 'ready') { engineReady = true; break }
      } catch { /* keep polling */ }
      await new Promise((r) => setTimeout(r, 2000))
    }
    check('L0.2 engine ready (caps.features.llm gate)', engineReady,
      engineReady ? '' : 'engine_state=' + (up.engine_state ?? '?'))

    /* ----  seed canvas + open the agent write gate ---- */
    const [, saved] = await api('POST', '/studio/canvas/project', {
      id: SEED_CANVAS, title: '故事板浏览器 E2E',
      nodes: [
        { id: 'n-text', type: 'text', title: '想法', position: { x: 80, y: 140 }, width: 320, height: 240,
          metadata: { content: IDEA } },
        { id: 'n-sb', type: 'storyboard', title: '故事板', position: { x: 520, y: 60 }, width: 360, height: 480,
          metadata: {} },
      ],
      connections: [{ fromNodeId: 'n-text', toNodeId: 'n-sb' }],
    })
    check('L0.3 seed canvas saved', saved && saved.id === SEED_CANVAS)
    const [, gate] = await api('POST', '/studio/settings', { agent_writes: true })
    check('L0.4 agent write gate opens', gate !== null)

    /* ----  browser ---- */
    browser = await chromium.launch({ headless: !HEADED })
    context = await browser.newContext({
      viewport: { width: 1600, height: 1000 },
      // 浏览器起手报 en-US 会把界面切到英文档（detectLang 看 navigator.language）；
      // 钉中文与用户真实界面同档，状态文案判据也照中文读。
      locale: 'zh-CN',
      recordVideo: { dir: SHOT_DIR, size: { width: 1600, height: 1000 } },
    })
    page = await context.newPage()

    /* ----  L1: canvas storyboard node, real run button, real LLM ---- */
    process.stdout.write('[L1] canvas storyboard node (real run)\n')
    await page.goto(`${base}/#/canvas`, { waitUntil: 'domcontentloaded' })
    await page.waitForSelector('.ns-canvas-sb', { timeout: 60000 })
    await page.waitForTimeout(1500)
    await shot(page, '01-canvas-seeded')

    const runBtn = page.locator('.ns-canvas-sb button.ns-canvas-gen-go').first()
    check('L1.1 run button present (title = tip)',
      (await runBtn.getAttribute('title')) === '把想法拆成镜头表')
    await runBtn.click()

    const settled = await page.waitForFunction(() => {
      if (document.querySelectorAll('.ns-canvas-sb-row').length > 0) return true
      if (document.querySelector('.ns-canvas-gen-fail')) return true
      const status = document.querySelector('.ns-canvas-status')
      return Boolean(status && status.textContent.includes('已拆好故事板'))
    }, null, { timeout: 300000, polling: 1000 })
    void settled
    await page.waitForTimeout(800)
    await shot(page, '02-canvas-shots')

    const rowCount = await page.locator('.ns-canvas-sb-row').count()
    const failNote = rowCount === 0
      ? await page.locator('.ns-canvas-sb .ns-canvas-gen-status').first().textContent().catch(() => '')
      : ''
    check('L1.2 shot rows rendered (>= 1)', rowCount >= 1, `rows=${rowCount} ${failNote ?? ''}`)
    const plots = await page.locator('.ns-canvas-sb-row .ns-canvas-sb-plot').evaluateAll(
      (els) => els.map((el) => (el.value || el.textContent || '').trim()),
    )
    check('L1.3 every row carries plot text', rowCount >= 1 && plots.every((p) => p.length > 0),
      `non-empty=${plots.filter((p) => p.length > 0).length}/${plots.length}`)
    const chips = await page.locator('.ns-canvas-sb-row').first()
      .locator('.ns-canvas-sb-chip').count()
    check('L1.4 first row has chips (duration etc.)', chips >= 1, `chips=${chips}`)

    const [, seedRead] = await api('GET', `/studio/canvas/project?id=${SEED_CANVAS}`)
    const seedMeta = (seedRead?.project?.nodes || []).find((n) => n.id === 'n-sb')?.metadata || {}
    const apiShots = Array.isArray(seedMeta.shots) ? seedMeta.shots : []
    check('L1.5 disk readback: shots land, rows agree',
      apiShots.length >= 1 && apiShots.length === rowCount
      && String(seedMeta.shotsRaw || '').length > 0,
      `shots=${apiShots.length} rows=${rowCount} raw=${String(seedMeta.shotsRaw || '').length}`)

    /* ----  L2: agent page, real brain, real canvas_save ---- */
    process.stdout.write('[L2] agent run (real LLM brain)\n')
    await page.goto(`${base}/#/agent`, { waitUntil: 'domcontentloaded' })
    await page.waitForSelector('textarea.input.textarea', { timeout: 30000 })
    await page.fill('textarea.input.textarea', AGENT_GOAL)
    await shot(page, '03-agent-goal')
    await page.click('.ns-agent-runbar button.btn.btn-primary')
    await page.waitForTimeout(4000)
    await shot(page, '04-agent-running')

    const termChip = await page.waitForFunction(() => {
      // 终态三信号任一：状态 chip（底栏那枚，中英都认）、完成卡（renderRunFinal 铺）、
      // 或运行钮回发起形且转录流已有步骤（失败无 summary 时没有完成卡）。
      const chips = Array.from(document.querySelectorAll('.ns-agent-chip'))
      if (chips.some((el) => /已完成|Done|失败|Failed|已取消|Cancelled|步数触顶|已中断|Interrupted/.test(el.textContent || ''))) return true
      const card = Array.from(document.querySelectorAll('.ns-agent-steps *'))
        .some((el) => /^(完成|Done)$/.test((el.textContent || '').trim()))
      if (card) return true
      const btn = document.querySelector('.ns-agent-runbar button.btn.btn-primary')
      const steps = document.querySelectorAll('.ns-agent-steps > *').length
      return Boolean(btn && steps > 0 && /发起|Start/.test(btn.textContent || ''))
    }, null, { timeout: 480000, polling: 2000 }).then(() => true).catch(() => false)
    await shot(page, '05-agent-done')
    check('L2.1 agent run reached a terminal state in the UI', termChip)

    const [, sessions] = await api('GET', '/studio/agent/sessions?limit=5')
    const sessionId = sessions?.sessions?.[0]?.id ?? ''
    const [, runs] = await api('GET', `/studio/agent/sessions/${sessionId}/runs`)
    const record = runs?.runs?.[0] ?? {}
    check('L2.2 run record: succeeded + summary',
      record.status === 'succeeded' && Boolean(record.summary),
      `status=${record.status} summary=${record.summary ?? ''}`)

    const [, list] = await api('GET', '/studio/canvas/list')
    const others = (list?.projects || []).filter((p) => p.id !== SEED_CANVAS)
    check('L2.3 agent saved a new canvas', others.length >= 1,
      `ids=${(list?.projects || []).map((p) => p.id).join(',')}`)
    let agentShots = 0
    for (const p of others) {
      const [, body] = await api('GET', `/studio/canvas/project?id=${encodeURIComponent(p.id)}`)
      const meta = (body?.project?.nodes || []).find((n) => n.type === 'storyboard')?.metadata || {}
      agentShots = Array.isArray(meta.shots) ? meta.shots.length : 0
      if (agentShots > 0) break
    }
    check('L2.4 new canvas carries a storyboard node with shots', agentShots >= 1, `shots=${agentShots}`)

    const [, gateDown] = await api('POST', '/studio/settings', { agent_writes: false })
    check('L2.5 write gate closes back', gateDown !== null)
  } finally {
    if (context) {
      try { await context.close() } catch { /* 录屏收尾不挡路 */ }
      try {
        const vp = page ? await page.video().path() : null
        if (vp) process.stdout.write(`[sb-browser] video: ${vp}\n`)
      } catch { /* 无录屏 */ }
    }
    if (browser) await browser.close().catch(() => {})
    stopHost()
    if (KEEP) process.stdout.write(`[sb-browser] kept data dir: ${tmp}\n`)
    else fs.rmSync(tmp, { recursive: true, force: true })
    if (failures > 0) {
      process.stdout.write('  host log tail:\n')
      for (const line of hostLog.slice(-20)) process.stdout.write('    ' + ascii(line) + '\n')
    }
  }

  process.stdout.write(`== smoke exit code: ${failures} (non-zero = failed checks) ==\n`)
  return failures
}

main().then((code) => process.exit(code)).catch((exc) => {
  process.stdout.write('fatal: ' + ascii(exc && exc.stack ? exc.stack : exc) + '\n')
  process.exit(1)
})