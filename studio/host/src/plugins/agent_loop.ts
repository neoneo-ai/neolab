/**
 * 程序内 agent 循环路由（计划 §2.3）：会话与运行两组路由 + SSE 步骤流 + 审计读侧。
 *
 * 鉴权走现成 onRequest 闸门（`API_PATHS` 增 `/studio/agent/`，非回环对端必须带 token）。
 * 错误形状与 /studio/* 一致：`{error:{code,message}}`，码原样上屏不粉饰。
 *
 * SSE 口径：先从落盘步骤补发历史（`event: step`），再接 live tail；
 * 终态推 `event: final` 后收流。请求先解析完 —— 参数错给 HTTP 4xx，不给「一条空流」。
 */
import type { Context } from '@deepseek-ai/cordis'
import type { FastifyReply, FastifyRequest } from 'fastify'
import { studioOf } from '../kernel/seam.ts'
import { sendErr, sendJson, rawText } from '../kernel/http.ts'
import * as sessions from '../core/agent/sessions.ts'
import * as agentRuns from '../core/agent/runs.ts'
import { AgentLoopError, answerRun, approveRun, cancelAgentRun, enqueueSteer, startAgentRun } from '../core/agent/loop.ts'
import { readAudit } from '../core/agent/tools.ts'
import { LlmError } from '../core/llm.ts'
import type { StudioService } from '../kernel/studio.ts'

function bodyJson(req: FastifyRequest): Record<string, unknown> {
  const text = rawText(req).trim()
  if (!text) return {}
  let parsed: unknown
  try {
    parsed = JSON.parse(text)
  } catch {
    throw new AgentLoopError('agent_body_invalid', '请求体不是 JSON')
  }
  return parsed !== null && typeof parsed === 'object' && !Array.isArray(parsed)
    ? parsed as Record<string, unknown> : {}
}

function pagingOf(req: FastifyRequest): [number, number] {
  const query = (req.query ?? {}) as Record<string, unknown>
  const limit = Math.max(1, Math.min(200, Math.trunc(Number(query.limit ?? 50) || 50)))
  const offset = Math.max(0, Math.trunc(Number(query.offset ?? 0) || 0))
  return [limit, offset]
}

function respondError(reply: FastifyReply, exc: unknown): void {
  if (exc instanceof AgentLoopError) {
    sendErr(reply, exc.code, exc.message, exc.status)
    return
  }
  if (exc instanceof LlmError) {
    sendErr(reply, exc.code, exc.message, exc.status)
    return
  }
  throw exc
}

export const agentLoopPlugin = {
  name: 'studio-agent-loop',
  inject: ['studio'],
  apply(ctx: Context): void {
    const svc = studioOf(ctx)

    // ---------------- 会话 ----------------

    // 新建会话（可空，之后再发 run）。
    svc.http.post('/studio/agent/sessions', (_req, reply) => {
      const record = sessions.newSession()
      sendJson(reply, { session_id: record.id, title: record.title }, 201)
    })

    // 会话清单（分页）。
    svc.http.get('/studio/agent/sessions', (req, reply) => {
      const [limit, offset] = pagingOf(req)
      sendJson(reply, { sessions: sessions.listSessions(limit, offset), limit, offset })
    })

    // 全局目标历史（新在前、相邻重复折叠）：输入框 ↑↓ 召回从这里取。
    svc.http.get('/studio/agent/history', (req, reply) => {
      const [limit] = pagingOf(req)
      sendJson(reply, { history: sessions.goalHistory(limit), limit })
    })

    // 会话记录 + 对话历史（带 limit 分页；未知 id 显式 404）。
    svc.http.get('/studio/agent/sessions/:id', (req, reply) => {
      const id = String((req.params as Record<string, string>)?.id ?? '')
      const record = sessions.getSession(id)
      if (record === null) {
        sendErr(reply, 'agent_session_not_found', `会话不存在：${id}`, 404)
        return
      }
      const [limit] = pagingOf(req)
      const history = sessions.readLog(id)
      sendJson(reply, {
        session: record,
        history: history.slice(-limit),
        history_total: history.length,
        limit,
      })
    })

    // 删会话：级联删其下 run 记录与步骤日志（任务中心快照不删，自成记录）；
    // 该会话有运行在飞时 409 agent_run_busy。
    svc.http.app.delete('/studio/agent/sessions/:id', (req, reply) => {
      const id = String((req.params as Record<string, string>)?.id ?? '')
      const record = sessions.getSession(id)
      if (record === null) {
        sendErr(reply, 'agent_session_not_found', `会话不存在：${id}`, 404)
        return
      }
      const busy = agentRuns.listRuns(id, 200, 0).some((run) => run.status === 'running')
      if (busy) {
        sendErr(reply, 'agent_run_busy', `该会话有运行在飞：${id}（等它收掉再删）`, 409)
        return
      }
      sendJson(reply, sessions.deleteSession(id))
    })

    // ---------------- 审计 ----------------

    // 审计尾（设置页「Agent」档入口）：跨 MCP 与程序内循环两面（同一份 auditToolCall 落同一文件），
    // 挂 agent 路由组 —— /studio/agent/ 前缀已在鉴权闸门内。新在前 + 分页；文件缺 = 空清单。
    svc.http.get('/studio/agent/audit', (req, reply) => {
      const [limit, offset] = pagingOf(req)
      sendJson(reply, readAudit(limit, offset))
    })

    // ---------------- 运行 ----------------

    // 发起：goal 空显式拒；会话缺省自动新建；LLM 未就绪 409；全局活跃运行在飞 409。
    // tool_scope（P3）透传：校验码同源在 loop 侧（agent_scope_invalid / agent_scope_unknown）。
    svc.http.post('/studio/agent/run', async (req, reply) => {
      try {
        const body = bodyJson(req)
        const result = startAgentRun(svc, {
          goal: String(body.goal ?? ''),
          session_id: String(body.session_id ?? ''),
          max_steps: body.max_steps,
          skill: String(body.skill ?? ''),
          model: body.model,
          reasoning_effort: body.reasoning_effort,
          mentions: body.mentions,
          plan_mode: body.plan_mode === true,
          readonly_mode: body.readonly_mode === true,
          tool_scope: body.tool_scope,
        })
        sendJson(reply, result, 201)
      } catch (exc) {
        respondError(reply, exc)
      }
    })

    // 全局运行清单（分页）。
    svc.http.get('/studio/agent/runs', (req, reply) => {
      const [limit, offset] = pagingOf(req)
      sendJson(reply, { runs: agentRuns.listRuns(null, limit, offset), limit, offset })
    })

    // 会话内运行清单。
    svc.http.get('/studio/agent/sessions/:id/runs', (req, reply) => {
      const id = String((req.params as Record<string, string>)?.id ?? '')
      if (sessions.getSession(id) === null) {
        sendErr(reply, 'agent_session_not_found', `会话不存在：${id}`, 404)
        return
      }
      const [limit, offset] = pagingOf(req)
      sendJson(reply, { runs: agentRuns.listRuns(id, limit, offset), limit, offset })
    })

    // 单份运行全记录；未知 id 显式 404。
    svc.http.get('/studio/agent/runs/:id', (req, reply) => {
      const id = String((req.params as Record<string, string>)?.id ?? '')
      const record = agentRuns.getRun(id)
      if (record === null) {
        sendErr(reply, 'agent_run_not_found', `运行不存在：${id}`, 404)
        return
      }
      sendJson(reply, { run: record, steps: agentRuns.readSteps(id) })
    })

    // SSE 步骤流：先补发落盘历史，再接 live tail；终态推 final 后收流。
    // 背压队列（2026-12-25 真机账）：`raw.write` 回 false 是内核缓冲满、不是客户端收走 ——
    // 旧口径把它当收流当场 end，72 步的补发被截到 12 步就收流，前端每次重订阅都卡在
    // 第 4 步"看着停住"。现在 false 等 drain 再发，队列保序不丢帧。
    svc.http.get('/studio/agent/runs/:id/events', async (req, reply) => {
      const id = String((req.params as Record<string, string>)?.id ?? '')
      const record = agentRuns.getRun(id)
      if (record === null) {
        sendErr(reply, 'agent_run_not_found', `运行不存在：${id}`, 404)
        return
      }
      reply.hijack()
      reply.raw.writeHead(200, {
        'Content-Type': 'text/event-stream',
        'Cache-Control': 'no-store',
        'X-Accel-Buffering': 'no',
      })
      reply.raw.flushHeaders()
      reply.raw.on('error', () => { /* 客户端先断：收流即停 */ })
      const alive = (): boolean => !reply.raw.destroyed && !reply.raw.writableEnded
      const rawWrite = (event: string, payload: unknown): boolean =>
        alive() && reply.raw.write(`event: ${event}\ndata: ${JSON.stringify(payload)}\n\n`) !== false
      const drain = (): Promise<void> => new Promise((resolve) => { reply.raw.once('drain', resolve) })
      const queue: Array<[string, unknown]> = []
      let draining = false
      const pump = async (): Promise<void> => {
        draining = true
        while (alive() && queue.length > 0) {
          const head = queue[0]
          if (rawWrite(head[0], head[1])) queue.shift()
          else await drain()
        }
        draining = false
      }
      const send = (event: string, payload: unknown): void => {
        queue.push([event, payload])
        if (!draining) void pump()
      }
      const settle = (): Promise<void> => new Promise((resolve) => {
        const tick = (): void => {
          if (!alive() || !draining) resolve()
          else setTimeout(tick, 40)
        }
        tick()
      })
      // 补发历史步骤。
      for (const step of agentRuns.readSteps(id)) send('step', step)
      if (agentRuns.TERMINAL_STATUSES.has(record.status)) {
        send('final', record)
        await settle()
        if (alive()) reply.raw.end()
        return
      }
      // live tail。
      let unsubscribe = (): void => {}
      const finish = (): void => {
        unsubscribe()
        void settle().then(() => { if (alive()) reply.raw.end() })
      }
      unsubscribe = agentRuns.subscribeRun(id, (event, payload) => {
        if (!alive()) { finish(); return }
        send(event, payload)
        if (event === 'final') finish()
      })
      reply.raw.on('close', () => {
        unsubscribe()
        const fresh = agentRuns.getRun(id)
        if (fresh && !agentRuns.TERMINAL_STATUSES.has(fresh.status) && alive()) {
          // 收流时若已终态（订阅错过），补一发 final，不让前端挂着转圈。
          send('final', fresh)
          void settle().then(() => { if (alive()) reply.raw.end() })
        }
      })
    })

    // 取消：步间生效；在飞引擎作业同一条腿取消。
    svc.http.post('/studio/agent/runs/:id/cancel', (req, reply) => {
      const id = String((req.params as Record<string, string>)?.id ?? '')
      try {
        const record = cancelAgentRun(svc, id)
        sendJson(reply, { run: record, cancelled: record !== null })
      } catch (exc) {
        respondError(reply, exc)
      }
    })

    // 审批（计划模式）：approve → 进执行相；reject → 回规划相带反馈。
    svc.http.post('/studio/agent/runs/:id/approve', (req, reply) => {
      const id = String((req.params as Record<string, string>)?.id ?? '')
      try {
        const body = bodyJson(req)
        const decision = String(body.decision ?? '')
        if (decision !== 'approve' && decision !== 'reject') {
          throw new AgentLoopError('agent_approve_decision_invalid',
            `decision 只认 approve / reject：${decision || '(空)'}`)
        }
        const feedback = String(body.feedback ?? '')
        const record = approveRun(svc, id, decision, feedback)
        sendJson(reply, { run: record, decision })
      } catch (exc) {
        respondError(reply, exc)
      }
    })

    // 回答（ask 动作）：用户回答问题，运行续跑。
    svc.http.post('/studio/agent/runs/:id/answer', (req, reply) => {
      const id = String((req.params as Record<string, string>)?.id ?? '')
      try {
        const body = bodyJson(req)
        const answer = String(body.answer ?? '')
        const record = answerRun(svc, id, answer)
        sendJson(reply, { run: record })
      } catch (exc) {
        respondError(reply, exc)
      }
    })

    // 运行中插话（P4，Kilo 式）：排队不抢占，每步 LLM 决策之前注入。
    // 码：运行不存在 404 agent_run_not_found / 空文本 400 agent_steer_empty /
    // 不在飞 409 agent_run_not_running（文案指路：awaiting_user 走 answer、
    // awaiting_approval 走 approve）/ 队满 409 agent_steer_queue_full。
    svc.http.post('/studio/agent/runs/:id/message', (req, reply) => {
      const id = String((req.params as Record<string, string>)?.id ?? '')
      try {
        const body = bodyJson(req)
        const result = enqueueSteer(id, body.text)
        sendJson(reply, result, 202)
      } catch (exc) {
        respondError(reply, exc)
      }
    })
  },
}