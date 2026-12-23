/**
 * Agent 循环目录入口（与 providers/index.ts 同形状）：sessions / runs / loop / tools
 * 一家一文件，对外只认这一枚入口。后续可扩展的内容（skills 等）同目录收口，
 * 不散落 core/ 根下。
 *
 * 目录口径：
 * - sessions.ts  会话记录 / 对话日志 / 上下文携带与截断 / 级联删除；
 * - runs.ts      run 落盘 / 读取 / 步骤日志 + live 帧 / 启动清扫；
 * - loop.ts      状态机 + JSON 动作协议 + 全局单运行闸 + 预算 + 取消（注入缝可测）；
 * - tools.ts     49 枚工具注册表（MCP 面与程序内循环共用一份）。
 */
export * from './sessions.ts'
export * from './runs.ts'
export * from './loop.ts'
export * from './tools.ts'