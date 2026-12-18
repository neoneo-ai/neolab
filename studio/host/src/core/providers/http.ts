/** 外部引擎的公共 HTTP：JSON 进 JSON 出，非 JSON 体兜成 { raw } 明细（不炸解析）。 */
export async function httpJson(url: string, init: { method?: string; body?: unknown; timeoutMs?: number } = {}): Promise<{ status: number; body: Record<string, unknown> | null }> {
  const res = await fetch(url, {
    method: init.method ?? 'GET',
    headers: init.body !== undefined ? { 'content-type': 'application/json' } : undefined,
    body: init.body !== undefined ? JSON.stringify(init.body) : undefined,
    signal: AbortSignal.timeout(init.timeoutMs ?? 15_000),
  })
  const raw = await res.text()
  let body: Record<string, unknown> | null = null
  try {
    body = raw.trim() ? JSON.parse(raw) as Record<string, unknown> : null
  } catch {
    body = raw ? { raw: raw.slice(0, 500) } : null
  }
  return { status: res.status, body }
}

/** 二进制取件（serve 产物腿）：原样回字节，不碰解析；非 2xx 回 null 由调用方显式落账。 */
export async function httpBinary(url: string, timeoutMs = 30_000): Promise<{ status: number; bytes: Buffer | null }> {
  const res = await fetch(url, { signal: AbortSignal.timeout(timeoutMs) })
  if (res.status !== 200) return { status: res.status, bytes: null }
  return { status: res.status, bytes: Buffer.from(await res.arrayBuffer()) }
}