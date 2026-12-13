/**
 * 桌面握手：服务侧写 run/desktop_handoff.json，壳侧读它拿 {port, token}。
 * Python 参照实现 `handoff.py` 的逐条移植。
 *
 * schema 照 Unsloth 的 run/desktop_backend.json（本机取证），generation 每轮启动递增 ——
 * 壳认新 generation，不认旧文件。
 */
import crypto from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'
import * as paths from './paths.ts'

export const SCHEMA_VERSION = 1
export const KIND = 'tauri'

export function newToken(): string {
  return crypto.randomBytes(32).toString('hex')
}

function nowMs(): number {
  return Math.trunc(Date.now())
}

export function readHandoff(): Record<string, unknown> {
  const p = paths.handoffPath()
  try {
    if (!fs.statSync(p).isFile()) return {}
    const data: unknown = JSON.parse(fs.readFileSync(p, 'utf8'))
    return data !== null && typeof data === 'object' && !Array.isArray(data)
      ? data as Record<string, unknown>
      : {}
  } catch {
    return {}
  }
}

export function nextGeneration(): number {
  return Math.trunc(Number(readHandoff().generation ?? 0)) + 1
}

/**
 * 写握手文件：键序与参照实现逐字一致（壳按 schema 读，判据钉住）。
 * 参照实现是直写（不是原子换名）—— 壳读侧认 generation，半份文件读不出 generation 就不认。
 */
export function writeHandoff(
  port: number, requestedPort: number, token: string,
  backendPid?: number | null, appPid?: number | null,
): Record<string, unknown> {
  const payload: Record<string, unknown> = {
    schema_version: SCHEMA_VERSION,
    kind: KIND,
    token,
    token_sha256: crypto.createHash('sha256').update(token, 'utf8').digest('hex'),
    app_pid: appPid ?? 0,
    backend_pid: backendPid ?? process.pid,
    generation: nextGeneration(),
    requested_port: requestedPort,
    port,
    started_at_ms: nowMs(),
    updated_at_ms: nowMs(),
  }
  const p = paths.handoffPath()
  fs.mkdirSync(path.dirname(p), { recursive: true })
  fs.writeFileSync(p, JSON.stringify(payload, null, 2), 'utf8')
  return payload
}

export function clearHandoff(): void {
  try {
    fs.unlinkSync(paths.handoffPath())
  } catch {
    /* 不在就不在 */
  }
}