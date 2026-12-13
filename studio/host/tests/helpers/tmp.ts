/**
 * 测试辅助：临时落点钉 D:（仓库口径：pytest basetemp 钉 D:\tmp\…，Node 侧同纪律），
 * 无 D: 盘的机器回落系统临时目录；环境变量快照/还原（paths 的解析缓存吃 env，
 * 用例之间必须互相隔离 —— 参照实现测试同纪律：monkeypatch 后 reset_path_cache）。
 */
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

const TEST_ROOT = process.platform === 'win32' && fs.existsSync('D:\\')
  ? 'D:\\tmp\\neo-host-tests'
  : path.join(os.tmpdir(), 'neo-host-tests')

export function makeTmpDir(prefix = 'case-'): string {
  fs.mkdirSync(TEST_ROOT, { recursive: true })
  return fs.mkdtempSync(path.join(TEST_ROOT, prefix))
}

export function rmTmp(dir: string): void {
  try {
    fs.rmSync(dir, { recursive: true, force: true, maxRetries: 3, retryDelay: 50 })
  } catch {
    /* 尽力回收：清不掉不影响判据 */
  }
}

/** paths/settings 解析会吃的全部环境变量：快照与还原都按这一份走。 */
const ENV_KEYS = [
  'NEO_STUDIO_DATA', 'NEO_STUDIO_INSTALL_DIR', 'NEO_ENGINE_LAB', 'NEO_MODEL_ROOT',
  'NEO_ENGINE_CACHE', 'NEO_STUDIO_WEB_DIST', 'NEO_STUDIO_PACKAGED_SKILLS',
  'NEO_STUDIO_PACKAGED_POSE', 'NEO_STUDIO_HOST', 'NEO_STUDIO_PORT', 'APPDATA',
  'NEO_TIMING_LOG',
] as const

export type EnvSnapshot = Partial<Record<(typeof ENV_KEYS)[number], string | undefined>>

export function snapshotEnv(): EnvSnapshot {
  const snap: EnvSnapshot = {}
  for (const key of ENV_KEYS) snap[key] = process.env[key]
  return snap
}

export function restoreEnv(snap: EnvSnapshot): void {
  for (const key of ENV_KEYS) {
    const value = snap[key]
    if (value === undefined) delete process.env[key]
    else process.env[key] = value
  }
}