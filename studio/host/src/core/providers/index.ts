/**
 * 第三方引擎提供方（外部 provider）：neolab / tela / comfyui 三家的调用方层缝。
 *
 * 目录口径（一家一文件）：
 * - types.ts     共用口径类型与错误形状（判据都认这一份）；
 * - config.ts    设置口径（热生效，不进重启族）；
 * - http.ts      外部引擎公共 HTTP；
 * - model_paths.ts  模型件角色解析（模型根唯一真源，缺件显式拒）；
 * - neolab.ts   neolab 腿：转发现有引擎代理，不新开进程；
 * - tela.ts      tela 腿：cli / serve 两形态；
 * - comfyui.ts   ComfyUI 腿：只客户端连用户实例，永不 bind；
 * - registry.ts  闸与注册表（同卡不并发政策位）；
 * - health.ts    健康漂移账（状态真源 + 变化账 + 巡检范围 + 单腿探测唯一实现）。
 *
 * 红线（三家统一，文档化于 studio/docs/third-party-providers.md）：
 * - 第三方 = 独立进程 / HTTP 服务；零 import、零源码复制、零随包分发（用户自装前置）；
 * - ComfyUI 只许**客户端连接** 8188（用户实例），永不 bind —— 8188/8191 是隔离红线；
 * - tela serve 端口用宿主端口段顺延（18890+，避开引擎 18866+ 与 Studio 8765）。
 *
 * 降级明账（不假数）：provider 作业无 neolab metrics / 出处内嵌 / 确定性自检 ——
 * 任务卡 `metrics` 恒不给（listTasks 的 metricsFor 只认 neolab 作业 id，天然降级），
 * `request._degraded` 显式列降级项，上屏可查。
 *
 * GPU 纪律（P2.5 政策位）：同卡不并发两 provider 重作业 —— 外部作业在途时新外部提交
 * 显式拒（provider_busy），不做隐形排队；neolab 不参与该闸（引擎自有预算与流式）。
 */
export * from './types.ts'
export * from './config.ts'
export * from './model_paths.ts'
export * from './neolab.ts'
export * from './tela.ts'
export * from './comfyui.ts'
export * from './registry.ts'
export * from './health.ts'