/**
 * 启动进度面：GET `/studio/startup/status`（JSON 快照）+ SSE 的同一份真值。
 * Python 参照实现 `startup.py` 的移植 —— 窗口先出、引擎后台起：
 * 启动页那句「引擎启动中 · …」只能出自 engine_link 句柄这一份（逐段计时），
 * 前端不攒第二份进度表。SSE 收流条件 = 装配终态（ready / failed）。
 */
import type { EngineHandle } from './engine_link.ts'

export interface StartupStage {
  phase: string
  text: string
  ms: number
}

/**
 * 启动状态快照：没有装配句柄（自检直建的 app）时按「引擎在不在」兜底，不报假进度；
 * 有句柄就是句柄的 progress() + listen（与 /studio/startup/progress SSE 同源）。
 */
export function statusPayload(handle: EngineHandle | null, listen: string): Record<string, unknown> {
  if (handle === null) {
    return {
      state: 'failed',
      engine_ready: false,
      elapsed_ms: 0,
      stage: '',
      stages: [],
      engine_unavailable: null,
    }
  }
  const payload = handle.progress()
  payload.listen = listen
  return payload
}