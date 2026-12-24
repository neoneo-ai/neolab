/**
 * LLM 链路由：config（读+写）/ test / models / enhance / reverse / reverse-video / stream（SSE）。
 * 参照实现 llm.py 的 routes 表。错误面是扁平形状（success/code/error）。
 *
 * SSE 那一条的口径：请求体在开流之前解析完 —— 参数错了给的是 HTTP 400 与错误码，
 * 不是「一条空流」。开流之后出错只能写在流里（`data: [ERROR] 码 · 人话`）。
 * 前端收窗：写不动了就停（不再往流里写、不落旁车），与参照实现的 ConnectionResetError 分支同义。
 */
import type { Context } from '@deepseek-ai/cordis'
import type { FastifyReply } from 'fastify'
import { studioOf } from '../kernel/seam.ts'
import { sendJson } from '../kernel/http.ts'
import {
  LlmError, REPLY_CHARS_MAX, bodyOf, buildMessages, chat, detectLocalServices,
  listModels, requireKey, loadConfig, promptOf, publicConfig, saveConfig, streamChat,
} from '../core/llm.ts'
import {
  TASK_SYSTEMS, normalizeReverseLang, parseStoryboardShots, reverseCacheHit, reverseInputs,
  reverseModelOf, reverseSave, reverseSidecars, reverseSystem, systemFor,
} from '../core/llm-tasks.ts'

function fail(reply: FastifyReply, text: string, status = 400, code = 'llm_bad_request'): void {
  sendJson(reply, { success: false, code, error: text }, status)
}

function respondLlmError(reply: FastifyReply, exc: unknown): boolean {
  if (exc instanceof LlmError) {
    fail(reply, exc.message, exc.status, exc.code)
    return true
  }
  return false
}

export const llmPlugin = {
  name: 'studio-llm',
  inject: ['studio'],
  apply(ctx: Context): void {
    const svc = studioOf(ctx)

    // 配置读侧：密钥只以掩码出现，前端永远拿不到明文。
    svc.http.get('/studio/llm/config', (_req, reply) => {
      sendJson(reply, { success: true, ...publicConfig() })
    })

    svc.http.post('/studio/llm/config', (req, reply) => {
      try {
        const body = bodyOf(req.body)
        const cfg = saveConfig(body)
        sendJson(reply, { success: true, config: publicConfig(cfg) })
      } catch (exc) {
        if (!respondLlmError(reply, exc)) throw exc
      }
    })

    // 测通一发：一发最短对话，把延迟与接口回的模型名交回界面。
    svc.http.post('/studio/llm/test', async (req, reply) => {
      try {
        const body = bodyOf(req.body)
        const cfg = loadConfig()
        const started = performance.now()
        const out = await chat(
          cfg,
          buildMessages(String(body.prompt ?? '') || 'ping', '只回一句中文：收到。'),
          String(body.model ?? ''), null, 64,
        )
        sendJson(reply, {
          success: true,
          model: out.model,
          reply: out.text.slice(0, REPLY_CHARS_MAX),
          usage: out.usage,
          latency_ms: Math.trunc(performance.now() - started),
        })
      } catch (exc) {
        if (!respondLlmError(reply, exc)) throw exc
      }
    })

    // 取回模型列表：base_url 随请求走；api_key 只吃这一发，不落盘、不回显。
    svc.http.post('/studio/llm/models', async (req, reply) => {
      try {
        const body = bodyOf(req.body)
        const cfg = loadConfig()
        const key = String(body.api_key ?? '').trim()
        if (key) cfg.api_key = key
        const out = await listModels(cfg, String(body.base_url ?? ''))
        sendJson(reply, { success: true, ...out })
      } catch (exc) {
        if (!respondLlmError(reply, exc)) throw exc
      }
    })

    // 自动检测：哪家本机 LLM 服务在跑（LM Studio / Ollama / Strata / 自建本地端点）。
    // 只问「在不在」，不发 chat；探不动的算没在跑，不报错。
    svc.http.get('/studio/llm/detect', async (_req, reply) => {
      try {
        sendJson(reply, { success: true, services: await detectLocalServices() })
      } catch (exc) {
        if (!respondLlmError(reply, exc)) throw exc
      }
    })

    // 提示词增强：一发非流式，交回能直接进提示词框的那一段。
    svc.http.post('/studio/llm/enhance', async (req, reply) => {
      try {
        const body = bodyOf(req.body)
        const cfg = loadConfig()
        const out = await chat(cfg, buildMessages(
          promptOf(body),
          systemFor('enhance', String(body.skill ?? ''), String(body.system ?? '')),
        ), String(body.model ?? ''))
        sendJson(reply, {
          success: true,
          text: out.text.slice(0, REPLY_CHARS_MAX),
          model: out.model,
          usage: out.usage,
        })
      } catch (exc) {
        if (!respondLlmError(reply, exc)) throw exc
      }
    })

    // 故事板镜头表（非流式，结构档）：chat 收完解析校验，坏 JSON 显式 llm_storyboard_invalid。
    // UI 腿（画布故事板节点）走 /studio/llm/stream 的散文档档逐 token 上屏；这一条是 agent 腿
    // （工具 studio_storyboard_shots 与它同构：LlmError 同码转抛 AgentToolError）。
    svc.http.post('/studio/llm/storyboard', async (req, reply) => {
      try {
        const body = bodyOf(req.body)
        const prompt = promptOf(body)
        const cfg = loadConfig()
        requireKey(cfg)
        const out = await chat(cfg, buildMessages(
          prompt,
          systemFor('storyboard_shots', String(body.skill ?? ''), String(body.system ?? '')),
        ), String(body.model ?? ''))
        sendJson(reply, {
          success: true,
          shots: parseStoryboardShots(out.text),
          raw: out.text.slice(0, REPLY_CHARS_MAX),
          model: out.model,
          usage: out.usage,
        })
      } catch (exc) {
        if (!respondLlmError(reply, exc)) throw exc
      }
    })

    // 图片反推（非流式）：旁车已存在且语言档对得上时直接吃缓存，不再烧一次调用。
    svc.http.post('/studio/llm/reverse', async (req, reply) => {
      try {
        const body = bodyOf(req.body)
        const language = normalizeReverseLang(body.language)
        const cfg = loadConfig()
        requireKey(cfg) // 没密钥连旁车缓存都不给吃（参照实现同序）
        const vision = reverseModelOf(body, cfg, '图片')
        const [target, images, prompt, signature] = await reverseInputs('reverse', body, language)
        const cached = reverseCacheHit(target, language, signature)
        if (cached) {
          sendJson(reply, {
            success: true,
            text: cached.slice(0, REPLY_CHARS_MAX),
            model: '', usage: {}, image: target.split(/[\\/]/).pop(),
            language, cached: true,
            txt_file: reverseSidecars(target)[0].split(/[\\/]/).pop(),
          })
          return
        }
        const out = await chat(cfg, buildMessages(prompt,
          reverseSystem('reverse', language, String(body.system ?? '')), images), vision)
        const text = out.text.trim().slice(0, REPLY_CHARS_MAX)
        if (!text) {
          throw new LlmError('llm_empty_reply', '模型没有给出提示词（空回复）')
        }
        const txtFile = reverseSave(target, text, language, signature)
        sendJson(reply, {
          success: true, text,
          model: out.model, usage: out.usage,
          image: target.split(/[\\/]/).pop(), language,
          cached: false, txt_file: txtFile,
        })
      } catch (exc) {
        if (!respondLlmError(reply, exc)) throw exc
      }
    })

    // 视频反推（非流式）：结果写进视频同名的 .rp.txt（同名 .txt 是生效参数旁车，不占）。
    svc.http.post('/studio/llm/reverse-video', async (req, reply) => {
      try {
        const body = bodyOf(req.body)
        const language = normalizeReverseLang(body.language)
        const cfg = loadConfig()
        requireKey(cfg) // 没密钥连旁车缓存都不给吃（参照实现同序）
        const vision = reverseModelOf(body, cfg, '视频')
        const [target, images, prompt, signature] = await reverseInputs('reverse_video', body, language)
        const frames = Math.trunc(Number(signature ?? 0))
        const cached = reverseCacheHit(target, language, frames)
        if (cached) {
          sendJson(reply, {
            success: true,
            text: cached.slice(0, REPLY_CHARS_MAX),
            model: '', usage: {}, video: target.split(/[\\/]/).pop(),
            frames, language, cached: true,
            txt_file: reverseSidecars(target)[0].split(/[\\/]/).pop(),
          })
          return
        }
        const out = await chat(cfg, buildMessages(prompt,
          reverseSystem('reverse_video', language, String(body.system ?? '')), images), vision)
        const text = out.text.trim().slice(0, REPLY_CHARS_MAX)
        if (!text) {
          throw new LlmError('llm_empty_reply', '模型没有给出提示词（空回复）')
        }
        const txtFile = reverseSave(target, text, language, frames)
        sendJson(reply, {
          success: true, text,
          model: out.model, usage: out.usage,
          video: target.split(/[\\/]/).pop(), frames, language,
          cached: false, txt_file: txtFile,
        })
      } catch (exc) {
        if (!respondLlmError(reply, exc)) throw exc
      }
    })

    // 流式生成（SSE）：任务模板 + 技能正文进系统位，逐段交回思考与正文。
    svc.http.post('/studio/llm/stream', async (req, reply) => {
      // ---- 开流之前的准备：参数错了给 HTTP 400 与错误码，不给「一条空流」 ----
      let body: Record<string, unknown>
      let task: string
      let language: string
      let cfg: ReturnType<typeof loadConfig>
      let target: string | null = null
      let signature: number | null = null
      let images: string[] = []
      let prompt: string
      let system: string
      let model: string
      try {
        body = bodyOf(req.body)
        task = String(body.task ?? 'chat')
        if (!(task in TASK_SYSTEMS)) {
          throw new LlmError('llm_task_unknown',
            `任务不认识：${task}（要 ${Object.keys(TASK_SYSTEMS).sort().join(' / ')}）`)
        }
        language = normalizeReverseLang(body.language)
        cfg = loadConfig()
        requireKey(cfg) // 闸门在开流之前把住（与参照实现同序）：没密钥给 HTTP 409，不给「一条空流」
        if (task === 'reverse' || task === 'reverse_video') {
          const vision = reverseModelOf(body, cfg, task === 'reverse' ? '图片' : '视频')
          ;[target, images, prompt, signature] = await reverseInputs(task, body, language)
          system = reverseSystem(task, language, String(body.system ?? ''))
          model = String(body.model ?? '') || vision
        } else {
          prompt = promptOf(body)
          system = systemFor(task, String(body.skill ?? ''), String(body.system ?? ''))
          model = String(body.model ?? '')
        }
      } catch (exc) {
        if (!respondLlmError(reply, exc)) throw exc
        return
      }
      const messages = buildMessages(prompt, system, images)
      const temperature = body.temperature
      const maxTokens = body.max_tokens

      // ---- 开流：Fastify 交出原始响应（hijack），帧格式与源端逐字一致 ----
      reply.hijack()
      reply.raw.writeHead(200, {
        'Content-Type': 'text/event-stream',
        'Cache-Control': 'no-cache',
        'X-Accel-Buffering': 'no', // 反代不缓冲：缓冲住就是「按了没反应」
        'Connection': 'keep-alive',
      })
      reply.raw.flushHeaders()
      // 前端收窗：EPIPE 之类的写错误不让进程翻车（写不动由 send 的存活判定兜住）
      reply.raw.on('error', () => { /* 客户端先断：这一发到此为止 */ })

      const alive = (): boolean => !reply.raw.destroyed && !reply.raw.writableEnded
      const send = (payload: unknown): boolean => {
        if (!alive()) return false
        return reply.raw.write(`data: ${JSON.stringify(payload)}\n\n`)
      }
      const sendRaw = (line: string): void => {
        if (alive()) reply.raw.write(`data: ${line}\n\n`)
      }

      let collected = ''
      let clientGone = false
      try {
        for await (const row of streamChat(cfg, messages, model, temperature, maxTokens)) {
          if (row.kind === 'meta') {
            if (!send({ meta: { model: row.model, usage: row.usage } })) {
              clientGone = true
              break
            }
            continue
          }
          const kind = String(row.kind ?? 'content')
          const text = String(row.text ?? '')
          if (kind !== 'thinking') collected += text
          if (!send({ text, kind })) {
            clientGone = true
            break
          }
        }
        if (!clientGone && target !== null) {
          // 反推两条收在旁车上。空正文不落盘 —— 落下去就是一张空 .txt，
          // 下次反推命中缓存，端给用户的是一段没有字的「提示词」。
          if (!collected.trim()) {
            sendRaw(`[ERROR] llm_empty_reply · 模型没有给出提示词（空回复）`)
          } else {
            const name = reverseSave(target, collected.trim(), language, signature)
            send({ meta: { txt_file: name, language } })
          }
        }
      } catch (exc) {
        if (exc instanceof LlmError) {
          sendRaw(`[ERROR] ${exc.code} · ${exc.message}`)
        } else {
          // 参照实现这里让异常掀桌（连接断）：Node 侧同义 —— 记一笔、收流，不编帧。
          console.error('[llm] 流式生成异常收流：', exc)
        }
      }
      if (alive()) reply.raw.end()
    })
  },
}