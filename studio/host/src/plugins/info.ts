/**
 * 信息面路由：`/studio/version`（壳的就绪判据，刻意做轻）+ `/studio/info`
 * + `/studio/caps` + `/studio/startup/status`。参照实现 service.py 的对应四发。
 */
import type { Context } from '@deepseek-ai/cordis'
import { studioOf } from '../kernel/seam.ts'
import { sendJson } from '../kernel/http.ts'
import { APP_NAME, APP_VERSION } from '../core/version.ts'
import * as paths from '../core/paths.ts'
import { buildCaps } from '../core/caps.ts'
import { cloudStatusPayload } from '../core/cloud.ts'
import { statusPayload } from '../core/startup.ts'
import { engineVersion } from '../core/engine_version.ts'
import { isReady as llmReady } from '../core/llm.ts'

export const infoPlugin = {
  name: 'studio-info',
  inject: ['studio'],
  apply(ctx: Context): void {
    const svc = studioOf(ctx)

    // 壳与启动页的就绪判据：服务 bind 完就答，绝不等引擎装配。
    svc.http.get('/studio/version', (_req, reply) => {
      sendJson(reply, { app: APP_NAME, version: APP_VERSION })
    })

    // 启动状态快照：阶段 0 无装配句柄（见 core/startup.ts 头注）。
    svc.http.get('/studio/startup/status', (_req, reply) => {
      sendJson(reply, statusPayload())
    })

    // 能力闸门单独一条：前端启动时先取这张表，再决定各页出不出控件。
    svc.http.get('/studio/caps', (_req, reply) => {
      sendJson(reply, buildCaps(null, llmReady()))
    })

    svc.http.get('/studio/info', async (_req, reply) => {
      // 引擎那三位与 /studio/startup/status 同源：前端只有一份真值可读
      const progress = statusPayload()
      sendJson(reply, {
        app: APP_NAME,
        version: APP_VERSION,
        engine_repo: paths.engineLabRoot(),
        engine_version: await engineVersion(),
        model_root: paths.modelRoot(),
        install_root: paths.installRoot(),
        data_dir: paths.dataDir(),
        input_root: paths.inputRoot(),
        out_root: paths.outRoot(),
        uploads_root: paths.uploadsRoot(),
        logs_dir: paths.logsDir(),
        configs_dir: paths.configsDir(),
        gallery_dir: paths.galleryDir(),
        prompts_dir: paths.promptsDir(),
        skills_dir: paths.skillsDir(),
        recipes_dir: paths.recipesDir(),
        canvas_dir: paths.canvasDir(),
        cloud_dir: paths.cloudDir(),
        cloud: cloudStatusPayload(),
        anchor_dir: paths.anchorDir(),
        note: paths.dataDirNote(),
        // 前端（设置页「关于」）按 data_dir_note 读这一份：与 /studio/settings 同名字，note 是旧名，留着不拆桥。
        data_dir_note: paths.dataDirNote(),
        engine_ready: progress.engine_ready,
        engine_unavailable: progress.engine_unavailable,
        engine_state: progress.state,
        engine_stage: progress.stage,
        caps: buildCaps(null, llmReady()),
      })
    })
  },
}