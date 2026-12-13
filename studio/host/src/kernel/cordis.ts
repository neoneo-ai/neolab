/**
 * 内核适配的唯一落点：全仓库只有这里 import `@deepseek-ai/cordis` 的运行时。
 *
 * Cordis 官方自述 API 未稳（developer preview），计划决策 3 要求缝层隔离：
 * 将来换内核（自研 ~200 行：注册表 + 事件 + effect/dispose）只动这个文件与
 * `studio.ts` 的 Service 基类接线，插件层与 core 层零改动。
 */
import { Context } from '@deepseek-ai/cordis'

export function createRoot(): Context {
  return new Context()
}

export type { Context }