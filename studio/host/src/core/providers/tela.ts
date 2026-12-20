/**
 * tela 腿：cli（一次性子进程）与 serve（常驻 /v1/*）两形态。
 *
 * 红线：tela = 独立进程 / HTTP 服务（BUSL-1.1，个人 / 非商业允许，2030 转 Apache）；
 * Studio 零 import、零源码复制、零随包分发；serve 端口用宿主端口段顺延（18890+）。
 *
 * 资产口径：模型路径唯一真源是模型根（R6）；tela 必须吃**绝对路径** —— 裸名解析平面
 * 一层不递归（native/src/core/parse.h resolve_model），DiT/LoRA 在家族子目录里裸名必落空。
 */
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { spawn } from 'node:child_process'
import * as paths from '../paths.ts'
import { logLine } from '../diag_log.ts'
import { httpBinary, httpJson } from './http.ts'
import { resolveModelPaths } from './model_paths.ts'
import { embedMp4Provenance } from '../provenance.ts'
import {
  ProviderError, PROVIDER_TELA, providerTaggedText, DEGRADED_ITEMS,
  type ProviderAdapter, type ProviderDetail, type ProviderKind, type SubmitParams,
} from './types.ts'
import type { ProviderConfig } from './config.ts'

/** tela 腿的角色表（与 engine/scripts/perf/provider_ab.py 缺省资产同件口径）。
 *  dit 钉 pruned：2026-12-14 实测全件 fl2va_int8_convrot 缺 tela v0.5.20 要的 fused qkv key
 *  （`no tensor model.diffusion_model.blocks.0.attn.qkv_proj.weight`，退出码 1）；needle 写 'fl2va'
 *  会按目录序先撞全件必炸。pruned 与台架同件（单卡常驻件）。
 *  模式档定 dit 变体：t2va / fl2va 同吃 fl2va pruned（台架基线件跑的就是它）；
 *  ref2va 吃 ref2va pruned（全参考变体件；fp8_scaled 那枚不认 int8 needle，不会撞进来）。 */
export function telaRolePaths(
  modelRoot: string,
  mode = 't2va',
  overrides: Record<string, string> = {},
): Record<string, string> {
  const ditNeedle = mode === 'ref2va' ? 'ref2va_pruned' : 'fl2va_pruned'
  return resolveModelPaths({
    modelRoot,
    overrides,
    roles: [
      ['dit', 'diffusion_models/MiniMaxH3', ditNeedle, 'int8'],
      ['text_encoder', 'text_encoders', 'minimax_h3', 'int8'],
      ['video_vae', 'vae', 'video_vae', 'int8'],
      ['audio_vae', 'vae', 'audio_vae'],
    ],
  })
}

/** 设置里的逐角色覆盖 → resolveModelPaths 的 overrides（角色键口径一致）。 */
export function telaOverrides(cfg: ProviderConfig): Record<string, string> {
  return {
    dit: cfg.telaDit,
    text_encoder: cfg.telaTextEncoder,
    video_vae: cfg.telaVideoVae,
    audio_vae: cfg.telaAudioVae,
  }
}

/** tela 子进程环境：与 Phase 1 台架（engine/scripts/perf/provider_ab.py）同口径钉死 ——
 *  ffmpeg/ffprobe 硬依赖 PATH 裸名（%LOCALAPPDATA%\ffmpeg 在场就注入）；
 *  cache/spill 落数据根（C: 紧，不写系统盘缓存）；H3_HOST_RAM_MB = 实测可用内存
 *  （规划器按真实头寸算流式/spill，不吃物理 RAM 虚账）。 */
export function telaChildEnv(): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = { ...process.env }
  const ffmpegDir = path.join(process.env.LOCALAPPDATA ?? '', 'ffmpeg')
  if (fs.existsSync(path.join(ffmpegDir, 'ffmpeg.exe'))) {
    env.PATH = ffmpegDir + path.delimiter + (env.PATH ?? '')
  }
  const cache = path.join(paths.cacheDir(), 'tela')
  // 台架同口径（provider_ab.py common_env）：cache/spill 目录先建好再交给子进程，不让它自己 mkdir。
  fs.mkdirSync(path.join(cache, 'spill'), { recursive: true })
  env.TELA_CACHE = cache
  env.TELA_SPILL_DIR = path.join(cache, 'spill')
  env.H3_HOST_RAM_MB = String(Math.max(1024, Math.trunc(os.freemem() / 2 ** 20)))
  return env
}

/** 失败明账文案（纯函数，判据直打）：退出码之外带上 stderr 里真正的报错行 ——
 *  out-of-memory 行优先（同卡争用这类环境因，任务卡上看得见「0.7 / 23.9 GiB free」
 *  才知道该怎么腾卡）；否则取**末个非空行** —— 子进程的致命报错打在 stderr 末尾
 *  （2026-12-14 实测：开头几行是模型解析回显，真报错 `no tensor ...` 在末行，取首行会漏）；
 *  都没有只剩退出码。 */
export function telaFailureError(error: string, exitCode: number | null, stderrTail: string): string {
  const oom = /out of memory[^\n]*/i.exec(stderrTail)
  const lines = stderrTail.trim().split(/\r?\n/).map((l) => l.trim()).filter(Boolean)
  const why = oom ? oom[0] : lines[lines.length - 1] ?? ''
  return `${error || `tela render 退出码 ${exitCode}`}${why ? ` · ${why}` : ''}`
}

/** tela render 的拼参（纯函数，判据可测）：模式档定 DiT 变体与素材位 ——
 *  t2va = 纯文本；fl2va = 首尾帧（--first-frame / --last-frame 双缺显式拒）；
 *  ref2va = 全参考（--ref 可重复，一发都无显式拒）；音频参考 tela 参考位不认，显式拒。 */
export function buildTelaRenderArgs(o: {
  modelRoot: string
  jobs: Record<string, string>
  outPath: string
  params: SubmitParams
  mode: string
}): string[] {
  const { params, mode } = o
  const first = String(params.firstFrame ?? '').trim()
  const last = String(params.lastFrame ?? '').trim()
  const refs = [...(params.refImages ?? []), ...(params.refVideos ?? [])]
    .map((p) => String(p ?? '').trim()).filter(Boolean)
  const auds = (params.refAudios ?? []).map((p) => String(p ?? '').trim()).filter(Boolean)
  if (auds.length) {
    throw new ProviderError({
      code: 'provider_asset_missing',
      message: 'tela 参考位不认音频参考：去掉音频参考或换 neolab',
    }, PROVIDER_TELA)
  }
  if (mode === 'fl2va' && (!first || !last)) {
    throw new ProviderError({
      code: 'provider_asset_missing',
      message: '首尾帧模式要首帧与尾帧两枚：tela --first-frame / --last-frame 双缺不发',
    }, PROVIDER_TELA)
  }
  if (mode === 'ref2va' && refs.length === 0) {
    throw new ProviderError({
      code: 'provider_asset_missing',
      message: '全参考模式至少要一发图 / 视频参考：tela --ref 一发都无不发',
    }, PROVIDER_TELA)
  }
  if (mode === 't2va' && (first || last || refs.length)) {
    throw new ProviderError({
      code: 'provider_asset_missing',
      message: '文生视频模式不吃素材：清掉素材或换首尾帧 / 全参考',
    }, PROVIDER_TELA)
  }
  return [
    'render',
    '--models', o.modelRoot,
    '--checkpoint', o.jobs['dit'] ?? '',
    '--text-encoder', o.jobs['text_encoder'] ?? '',
    '--quant', 'dit=int8', '--quant', 'text=int8',
    '--sampler', 'euler',
    '--steps', String(params.steps ?? 20),
    '--cfg', String(params.cfg ?? 1.0),
    '--shift', '12/3',
    '--size', `${params.width ?? 864}x${params.height ?? 480}`,
    '--frames', String(params.frames ?? 73),
    '--seed', String(params.seed ?? 0),
    '--audio', 'generate',
    '--spark', 'off',
    '--lora', 'none',
    '--prompt', params.prompt,
    ...(mode === 'fl2va' ? ['--first-frame', first, '--last-frame', last] : []),
    ...(mode === 'ref2va' ? refs.flatMap((r) => ['--ref', r]) : []),
    '-o', o.outPath,
  ]
}

export class TelaAdapter implements ProviderAdapter {
  readonly id = PROVIDER_TELA
  private readonly procByJob = new Map<string, {
    child: ReturnType<typeof spawn>
    outPath: string
    stderrTail: string
    error: string
    request: Record<string, unknown>
    /** 子进程拉起来的时刻：耗时的「开始」要有出处，不拿进队时间冒充 */
    spawnAt: number
  }>()
  /** serve 作业请求位（job id → 请求 dict）：completed 取件后补嵌出处要读它。 */
  private readonly serveRequests = new Map<string, Record<string, unknown>>()

  constructor(
    private readonly cfg: ProviderConfig,
    private readonly modelRoot: string,
    private readonly outRoot: string,
  ) {}

  async probe(): Promise<ProviderDetail | null> {
    if (this.cfg.telaMode === 'serve') return this.probeServe()
    if (!fs.existsSync(this.cfg.telaExe)) {
      return {
        code: 'provider_unavailable',
        message: `tela.exe 不存在：${this.cfg.telaExe}`,
        detail: `形态 = cli；设置「tela 路径」可指到已安装的绝对路径`,
        remedy: '按 docs/third-party-providers.md 安装 tela（用户自装前置），或停用 tela provider 回 neolab',
      }
    }
    return null
  }

  private async probeServe(): Promise<ProviderDetail | null> {
    const base = `http://127.0.0.1:${this.cfg.telaServePort}`
    // 就绪口径容错读：台架腿读 /readyz、旧口径读 /health —— 任一枚 200+ready 算就绪；
    // 都读不到才显式不可用（不猜哪枚是真）。
    for (const readyPath of ['/readyz', '/health']) {
      try {
        const { status, body } = await httpJson(`${base}${readyPath}`, { timeoutMs: 3000 })
        if (status === 200 && body && body.ready === true) return null
      } catch {
        /* 换下一枚口径 */
      }
    }
    return {
      code: 'provider_unavailable',
      message: `tela serve 未就绪（/readyz 与 /health 都读不到 ready）`,
      detail: `地址 = ${base}`,
      remedy: '先起 tela serve（studio_tela_serve start 或用户自管常驻；缺省端口段 18890+），或改形态为 cli',
    }
  }

  async submit(params: SubmitParams): Promise<ProviderKind> {
    const unavail = await this.probe()
    if (unavail) throw new ProviderError(unavail, PROVIDER_TELA)
    const now = Date.now() / 1000
    const mode = String(params.mode ?? 't2va').trim() || 't2va'
    if (this.cfg.telaMode === 'serve') return this.submitServe(params, now, mode)
    const jobs = telaRolePaths(this.modelRoot, mode, telaOverrides(this.cfg))
    return this.submitCli(params, jobs, now, mode)
  }

  private async submitServe(params: SubmitParams, now: number, mode: string): Promise<ProviderKind> {
    // serve 口是常驻热态那一档：首版只吃文生视频（checkpoint 起时就钉死），素材模式档走 cli 口。
    if (mode !== 't2va') {
      throw new ProviderError({
        code: 'provider_mode_unsupported',
        message: `tela serve 档首版只吃文生视频（t2va）：${mode} 的素材模式档走 cli 形态`,
      }, PROVIDER_TELA)
    }
    const base = `http://127.0.0.1:${this.cfg.telaServePort}`
    const body = {
      prompt: params.prompt,
      size: `${params.width ?? 864}x${params.height ?? 480}`,
      frames: params.frames ?? 73,
      steps: params.steps ?? 20,
      seed: params.seed ?? 0,
      sampler: 'euler',
      cfg: params.cfg ?? 1.0,
      audio: 'generate',
    }
    const { status, body: resp } = await httpJson(`${base}/v1/videos`, { method: 'POST', body, timeoutMs: 60_000 })
    if ((status !== 200 && status !== 202) || typeof (resp?.id ?? '') !== 'string') {
      throw new ProviderError({
        code: 'provider_response_invalid',
        message: `tela serve 提交失败 HTTP ${status}`,
        trace: JSON.stringify(resp ?? {}).slice(0, 500),
      }, PROVIDER_TELA)
    }
    const request = { provider: PROVIDER_TELA, via: 'serve', ...params, _degraded: [...DEGRADED_ITEMS] }
    this.serveRequests.set(String(resp?.id), request)
    return {
      id: String(resp?.id), kind: 'video', family: 'minimax_h3', status: 'queued',
      step: 0, steps: params.steps ?? 20, created: now,
      artifacts: [],
      request,
    }
  }

  /** serve completed 取件：/v1/videos/{id}/content 二进制落产物根（台架 leg_tela_serve 同口径）；
   *  取件失败显式落账（diag warn）+ 产物留空，不假装取到。 */
  private async fetchServeArtifact(base: string, id: string): Promise<string | null> {
    const target = path.join(this.outRoot, `${id.replace(/[^\w.-]/g, '_')}.mp4`)
    fs.mkdirSync(this.outRoot, { recursive: true })
    let fetched: { status: number; bytes: Buffer | null }
    try {
      fetched = await httpBinary(`${base}/v1/videos/${encodeURIComponent(id)}/content`, 300_000)
    } catch (exc) {
      logLine('warn', PROVIDER_TELA, `serve completed 取件失败：${String(exc)}（产物留空，显式落账）`)
      return null
    }
    if (fetched.status !== 200 || fetched.bytes === null || fetched.bytes.length === 0) {
      logLine('warn', PROVIDER_TELA, `serve completed 取件 HTTP ${fetched.status}（产物留空，显式落账）`)
      return null
    }
    fs.writeFileSync(target, fetched.bytes)
    await embedMp4Provenance(target, this.serveRequests.get(id) ?? { provider: PROVIDER_TELA, via: 'serve' })
    return target
  }

  private submitCli(params: SubmitParams, jobs: Record<string, string>, now: number, mode: string): ProviderKind {
    const jobId = `tela_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`
    const prefix = (params.outPrefix || jobId).replace(/[^\w.-]/g, '_')
    const outPath = path.join(this.outRoot, `${prefix}.mp4`)
    fs.mkdirSync(this.outRoot, { recursive: true })
    const args = buildTelaRenderArgs({ modelRoot: this.modelRoot, jobs, outPath, params, mode })
    const child = spawn(this.cfg.telaExe, args, {
      cwd: this.outRoot,
      env: telaChildEnv(),
      windowsHide: true,
      stdio: ['ignore', 'pipe', 'pipe'],
    })
    this.procByJob.set(jobId, {
      child, outPath, stderrTail: '', error: '',
      request: { ...params, provider: PROVIDER_TELA },
      spawnAt: now,
    })
    child.stderr?.on('data', (chunk: Buffer) => {
      const rec = this.procByJob.get(jobId)
      if (rec) rec.stderrTail = (rec.stderrTail + chunk.toString('utf8')).slice(-8000)
    })
    child.on('error', (exc) => {
      const rec = this.procByJob.get(jobId)
      if (rec) rec.error = `tela 拉不起来：${String(exc)}`
    })
    // 立即回 queued 快照：CLI 作业的生命周期由轮询口（poll）收 —— 进程退没退、
    // 产物落没落，都在 poll 里对账，不在 submit 里干等（submit 不该阻塞事件循环几分钟）。
    return {
      id: jobId, kind: 'video', family: 'minimax_h3', status: 'queued',
      step: 0, steps: params.steps ?? 20, created: now, started: now, artifacts: [],
      request: { provider: PROVIDER_TELA, via: 'cli', ...params, _degraded: [...DEGRADED_ITEMS] },
    }
  }

  async poll(id: string): Promise<ProviderKind> {
    if (this.cfg.telaMode === 'serve') {
      const base = `http://127.0.0.1:${this.cfg.telaServePort}`
      const { status, body } = await httpJson(`${base}/v1/videos/${encodeURIComponent(id)}`, { timeoutMs: 30_000 })
      if (status === 404) {
        throw new ProviderError({ code: 'provider_job_not_found', message: 'tela serve 无此作业' }, PROVIDER_TELA)
      }
      if (status !== 200) {
        throw new ProviderError({ code: 'provider_response_invalid', message: `tela serve 轮询 HTTP ${status}` }, PROVIDER_TELA)
      }
      const st = String(body?.status ?? 'queued')
      const pct = Number(body?.progress ?? 0)
      const total = 20
      const step = st === 'completed' ? total : Math.min(total, Math.floor((pct / 100) * total))
      const fetched = st === 'completed' ? await this.fetchServeArtifact(base, id) : null
      const artifacts = fetched === null ? [] : [fetched]
      return {
        id, kind: 'video', family: 'minimax_h3',
        status: st === 'completed' ? 'completed' : st === 'failed' ? 'failed' : 'running',
        stage: st, step, steps: total,
        error: st === 'failed'
          ? providerTaggedText(PROVIDER_TELA, String(body?.error ?? 'tela serve 作业失败'))
          : '',
        artifacts,
        created: 0, finished: st === 'failed' || st === 'completed' ? Date.now() / 1000 : null,
      }
    }
    const rec = this.procByJob.get(id)
    if (rec === undefined) {
      // 轮不到在跑的 CLI 作业 = 终态（宿主重启后进程没了 / 从没提交过）：显式失败，不装 completed。
      throw new ProviderError({
        code: 'provider_job_not_found', message: 'tela CLI 作业不在跟踪表里（宿主重启过？）',
      }, PROVIDER_TELA)
    }
    const alive = rec.child.exitCode === null
    const steps = 0
    if (alive) {
      return { id, kind: 'video', family: 'minimax_h3', status: 'running', stage: 'rendering', step: 0, steps, created: 0, started: rec.spawnAt }
    }
    const ok = rec.child.exitCode === 0 && fs.existsSync(rec.outPath) && fs.statSync(rec.outPath).size > 0
    this.procByJob.delete(id)
    if (ok) {
      // 出处补嵌：tela 自己写的 mp4 没人嵌 request —— 收口时补这一发，
      // 「查看 request / 复用参数 / 分享打包」才读得回（嵌不进不拦收口）。
      await embedMp4Provenance(rec.outPath, rec.request)
      return {
        id, kind: 'video', family: 'minimax_h3', status: 'completed',
        step: 1, steps: 1, artifacts: [rec.outPath], created: 0, started: rec.spawnAt, finished: Date.now() / 1000,
      }
    }
    // 失败明账上屏：退出码之外把 stderr 里真正的报错行（out of memory / Error 行）带上 ——
    // 同卡争用这类环境因，任务卡上看得见「0.7 / 23.9 GiB free」才知道该怎么腾卡。
    // stderr 尾整条进诊断环：明账文案只取一行，复盘要尾账去 studio.log 翻。
    logLine('error', PROVIDER_TELA, `作业 ${id} 失败 stderr 尾：${rec.stderrTail.slice(-4000)}`)
    return {
      id, kind: 'video', family: 'minimax_h3', status: 'failed',
      step: 0, steps, artifacts: [], created: 0, started: rec.spawnAt, finished: Date.now() / 1000,
      error: telaFailureError(rec.error, rec.child.exitCode, rec.stderrTail),
    }
  }

  async cancel(id: string): Promise<void> {
    const rec = this.procByJob.get(id)
    if (rec && rec.child.exitCode === null) {
      rec.child.kill()
      return
    }
    if (this.cfg.telaMode === 'serve') {
      try {
        await httpJson(`http://127.0.0.1:${this.cfg.telaServePort}/v1/videos/${encodeURIComponent(id)}`, { method: 'DELETE', timeoutMs: 10_000 })
      } catch {
        /* 收不掉就显式留在明细里：cancel 尽力而为，不装成功 */
      }
    }
  }
}