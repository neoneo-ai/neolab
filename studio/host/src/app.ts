/**
 * 宿主组装：内核 + 全部域插件挂进一棵 cordis 树。
 * 入口（host.ts）与测试共用这一发 —— 组装顺序与生产一致。
 */
import type { Context, Fiber } from '@deepseek-ai/cordis'
import { createRoot } from './kernel/cordis.ts'
import { StudioService, type StudioKernelConfig } from './kernel/studio.ts'
import type { StudioContext } from './kernel/seam.ts'
import { infoPlugin } from './plugins/info.ts'
import { sysinfoPlugin } from './plugins/sysinfo_routes.ts'
import { settingsPlugin } from './plugins/settings_routes.ts'
import { staticPlugin } from './plugins/static.ts'
import { libraryPlugin } from './plugins/library.ts'
import { homeLayoutPlugin } from './plugins/home_layout.ts'
import { genPresetsPlugin } from './plugins/gen_presets.ts'
import { filesPlugin } from './plugins/files.ts'
import { modelsPlugin } from './plugins/models.ts'
import { tasksPlugin } from './plugins/tasks.ts'
import { canvasPlugin } from './plugins/canvas.ts'
import { skillsPlugin } from './plugins/skills.ts'
import { recipesPlugin } from './plugins/recipes.ts'
import { extPlugin } from './plugins/ext.ts'
import { promptsPlugin } from './plugins/prompts.ts'
import { mediaPlugin } from './plugins/media.ts'
import { cloudPlugin } from './plugins/cloud.ts'
import { promptMirrorPlugin } from './plugins/prompt_mirror.ts'
import { llmPlugin } from './plugins/llm.ts'
import { modelHubPlugin } from './plugins/model_hub.ts'
import { pairingPlugin } from './plugins/pairing.ts'
import { engineProxyPlugin } from './plugins/engine_proxy.ts'
import { engineEnvPlugin } from './plugins/engine_env.ts'
import { updatePlugin } from './plugins/update.ts'
import { providersPlugin } from './plugins/providers.ts'
import { mcpPlugin } from './plugins/mcp.ts'
import { agentLoopPlugin } from './plugins/agent_loop.ts'
import { markStaleActive } from './core/task_center.ts'
import { cleanupInterrupted } from './core/agent/index.ts'
import * as llm from './core/llm.ts'
import * as llmWindow from './core/llm_window.ts'
import * as paths from './core/paths.ts'

export interface StudioHost {
  root: Context
  studio: StudioService
  close(): Promise<void>
}

export async function createStudioHost(options: StudioKernelConfig = {}): Promise<StudioHost> {
  // 数据根一次建齐（参照实现 launcher/build_app 同时机）：空根是常态，不是错误。
  paths.ensureDirs()
  // 窗口期 LLM 交互禁发（权限闸）：引擎作业窗口期（本地 LLM 已让位：unload 全卸 / elastic 缩驻）
  // 任何本地 LLM 发压在入口显式拒——「交互」会触发 Strata 自动重载、把 GPU/宿主内存抢回去撞翻
  // 引擎宿主内存门（2026-12-23 实测教训）。远程端点不占本地 GPU，放行；判据见 llm_window。
  llm.setInteractionGuard((baseUrl) =>
    llmWindow.llmInteractionGuard(llmWindow.sharedManager.state, baseUrl))
  const root = createRoot()
  // 内核先挂、域插件靠 inject: ["studio"] 等它就位 —— 加载顺序由服务依赖表达，不手工编排。
  const fibers: Fiber[] = [
    root.plugin(StudioService, options),
    root.plugin(infoPlugin),
    root.plugin(sysinfoPlugin),
    root.plugin(settingsPlugin),
    root.plugin(libraryPlugin),
    root.plugin(homeLayoutPlugin),
    root.plugin(genPresetsPlugin),
    root.plugin(filesPlugin),
    root.plugin(modelsPlugin),
    root.plugin(tasksPlugin),
    root.plugin(canvasPlugin),
    root.plugin(skillsPlugin),
    root.plugin(recipesPlugin),
    root.plugin(extPlugin),
    root.plugin(promptsPlugin),
    root.plugin(mediaPlugin),
    root.plugin(cloudPlugin),
    root.plugin(promptMirrorPlugin),
    root.plugin(llmPlugin),
    root.plugin(modelHubPlugin),
    root.plugin(pairingPlugin),
    root.plugin(engineProxyPlugin),
    root.plugin(engineEnvPlugin),
    root.plugin(updatePlugin),
    root.plugin(providersPlugin),
    root.plugin(mcpPlugin),
    root.plugin(agentLoopPlugin),
    root.plugin(staticPlugin),
  ]
  await Promise.all(fibers)
  // 服务刚起来：上次留下的 queued/running 全收进 failed（参照实现 build_app 同时机）。
  // 写库失败只 warn，不把服务带崩（task_center 内部已兜）。
  markStaleActive()
  // 启动清扫（agent 循环）：上次留在 running 的运行一律改标 interrupted（明账不装死）；
  // 会话对话历史原样保留。写失败只 warn（agent_runs 内部已兜）。
  cleanupInterrupted()
  const studio = (root as StudioContext).studio
  if (!studio) {
    throw new Error('studio 内核没有挂上：fiber 全部 settle 后 ctx.studio 仍缺')
  }
  return {
    root,
    studio,
    async close(): Promise<void> {
      for (const fiber of fibers) await fiber.dispose()
      // 内核 fiber 的 effect 会收 Fastify；这里再兜一道，双 close 是 no-op。
      await studio.http.close()
    },
  }
}