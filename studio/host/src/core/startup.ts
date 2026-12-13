/**
 * 启动进度面（阶段 0 = 无装配句柄形态）：忠实参照实现 `startup.py` 的「没有句柄」
 * 分支 —— state=failed / engine_ready=false / 空进度，不报假进度。
 *
 * 批次 7 的 engine_link（引擎 HTTP 子进程 + 后台装配句柄）会把这里换成真状态机；
 * 在那之前 Node 宿主没有进程内引擎，「装配中」与「已停止」都不许编。
 */
export interface StartupStage {
  phase: string
  text: string
  ms: number
}

export interface StartupStatus {
  state: 'starting' | 'ready' | 'failed'
  engine_ready: boolean
  elapsed_ms: number
  stage: string
  stages: StartupStage[]
  engine_unavailable: Record<string, unknown> | null
}

export function statusPayload(): StartupStatus {
  return {
    state: 'failed',
    engine_ready: false,
    elapsed_ms: 0,
    stage: '',
    stages: [],
    engine_unavailable: null,
  }
}