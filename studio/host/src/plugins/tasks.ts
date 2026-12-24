/**
 * 任务历史路由：GET `/studio/tasks`。参照实现 task_center.py 的对应一发。
 * 面板展开时读一次（收起不轮询）；`limit` 越上限钳到 MAX_TASKS；
 * `page` 按落点页过滤（image / video；缺省 = 全部）——生成页恢复自己那类用。
 */
import type { Context } from '@deepseek-ai/cordis'
import { studioOf } from '../kernel/seam.ts'
import { sendJson } from '../kernel/http.ts'
import { LIST_LIMIT, MAX_TASKS, listTasks } from '../core/task_center.ts'

export const tasksPlugin = {
  name: 'studio-tasks',
  inject: ['studio'],
  apply(ctx: Context): void {
    const svc = studioOf(ctx)

    svc.http.get('/studio/tasks', (req, reply) => {
      const query = (req.query ?? {}) as Record<string, unknown>
      // 参照实现吃 int()：坏值回落默认，不炸这一发
      const text = String(query.limit ?? String(LIST_LIMIT)).trim()
      const parsed = /^[+-]?\d+$/.test(text) ? parseInt(text, 10) : LIST_LIMIT
      const limit = Math.max(1, Math.min(parsed, MAX_TASKS))
      const page = String(query.page ?? '').trim()
      sendJson(reply, { rows: listTasks(limit, page), limit, page })
    })
  },
}