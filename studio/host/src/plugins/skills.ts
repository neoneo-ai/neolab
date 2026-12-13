/**
 * 技能路由：GET `/studio/skills` + POST load/save/delete。
 * 参照实现 skills.py 的对应四条。错误面是扁平形状（success/code/error）。
 */
import type { Context } from '@deepseek-ai/cordis'
import type { FastifyReply } from 'fastify'
import { studioOf } from '../kernel/seam.ts'
import { sendJson } from '../kernel/http.ts'
import {
  CATEGORIES, GEN_CATEGORIES, MAX_SKILLS, SkillError, bodyOf,
  deleteSkill, loadSkill, poolDir, saveSkill, scanSkills, skillsRoot,
} from '../core/skills.ts'

function fail(reply: FastifyReply, text: string, status = 400, code = 'skills_bad_request'): void {
  sendJson(reply, { success: false, code, error: text }, status)
}

export const skillsPlugin = {
  name: 'studio-skills',
  inject: ['studio'],
  apply(ctx: Context): void {
    const svc = studioOf(ctx)

    // 两池清单（不含正文）+ 三处落点 + 分类表：键名两侧逐字一致，判据钉住。
    svc.http.get('/studio/skills', (_req, reply) => {
      sendJson(reply, {
        success: true,
        skills: scanSkills(),
        max: MAX_SKILLS,
        categories: [...CATEGORIES],
        gen_categories: [...GEN_CATEGORIES],
        skills_dir: skillsRoot(),
        presets_dir: poolDir('presets'),
        custom_dir: poolDir('custom'),
      })
    })

    svc.http.post('/studio/skills/load', (req, reply) => {
      try {
        const body = bodyOf(req.body)
        sendJson(reply, { success: true, skill: loadSkill(body.id) })
      } catch (exc) {
        if (exc instanceof SkillError) return fail(reply, exc.message, exc.status, exc.code)
        throw exc
      }
    })

    svc.http.post('/studio/skills/save', (req, reply) => {
      try {
        const body = bodyOf(req.body)
        sendJson(reply, { success: true, skill: saveSkill(body) }, 201)
      } catch (exc) {
        if (exc instanceof SkillError) return fail(reply, exc.message, exc.status, exc.code)
        throw exc
      }
    })

    svc.http.post('/studio/skills/delete', (req, reply) => {
      try {
        const body = bodyOf(req.body)
        sendJson(reply, { success: true, ...deleteSkill(body.id) })
      } catch (exc) {
        if (exc instanceof SkillError) return fail(reply, exc.message, exc.status, exc.code)
        throw exc
      }
    })
  },
}