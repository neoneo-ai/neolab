/**
 * 引擎版本快照标识：Python 参照实现 `engine_link.engine_version` 的移植 ——
 * monorepo 里最近一次碰到引擎子树的提交短哈希（子树限定），取不到就标 source。
 */
import { execFile } from 'node:child_process'
import { promisify } from 'node:util'
import * as paths from './paths.ts'

const execFileAsync = promisify(execFile)

export async function engineVersion(): Promise<string> {
  const lab = paths.engineLabRoot()
  try {
    const out = await execFileAsync('git', ['-C', lab, 'log', '-1', '--format=%h', '--', '.'], {
      timeout: 5000,
      windowsHide: true,
    })
    return String(out.stdout || '').trim()
  } catch {
    return 'source'
  }
}