/**
 * inhouse 腿：不新开进程 —— 转发现有 /engine/* 代理（engine_proxy 同一份 forwardEngine），
 * 落库跟着转发结果走；路由层只管 reply 与错误信封。
 *
 * inhouse 是唯一吃 neolab 全账面的腿（metrics / 出处 / 确定性自检都在引擎里），
 * provider 缝对它只加 `provider` 列标注，不加闸也不加降级明账。
 */
import * as taskCenter from '../task_center.ts'
import { forwardEngine, type ForwardOutcome } from '../engine_forward.ts'
import type { studioOf } from '../../kernel/seam.ts'

/** 视频生成转发：原样转 /engine/video/generate，终态由引擎 SSE / 轮询自管，这里只落库。 */
export async function forwardInhouseVideo(
  svc: ReturnType<typeof studioOf>,
  raw: string,
  contentType: string,
): Promise<ForwardOutcome> {
  const outcome = await forwardEngine(svc, 'POST', 'video/generate', {
    query: '',
    bodyText: raw,
    contentType,
  })
  if (outcome.body !== null) {
    try {
      taskCenter.recordSnapshot(outcome.body as Parameters<typeof taskCenter.recordSnapshot>[0])
    } catch { /* 落库炸了不拦正事 */ }
  }
  return outcome
}