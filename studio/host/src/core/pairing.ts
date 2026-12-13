/**
 * 手机配对：一次性令牌 + 局域网网卡排序。Python 参照实现 `pairing.py` 的逐条移植。
 *
 * 口径逐条对 docs/web.md「手机配对」：
 * - 二维码里放的是 `http://<局域网 IP>:<端口>/pair?token=<一次性令牌>`，**不是**长期握手 token。
 * - 令牌 5 分钟过期、用过即作废（截图/转发出去的码不会一直有效）。
 * - 手机侧打开配对页验中令牌后，才拿到长期握手 token（前端 `?neo_token=` 通道）。
 * - 出码地址按私网档位排序（192.168 → 10 → 172.16/12），名字带 `vEthernet` / `Hyper-WSL` /
 *   `Loopback` 的虚拟网卡压到最后，169.254 链路本地与公网地址不出码。
 *
 * 与参照实现的差异（记账）：
 * - `localIps` 的网卡候选走 `dns.lookup(hostname)`（getaddrinfo 同语义）+ UDP 探测默认出口；
 * - `ipaddress.is_private` 的私网段表按 Python 3.13 口径内置（含 100.64/10 与保留段）。
 */
import crypto from 'node:crypto'
import dgram from 'node:dgram'
import dns from 'node:dns'
import fs from 'node:fs'
import os from 'node:os'
import { execFileSync } from 'node:child_process'
import { pyRound } from './sysinfo.ts'

export const TTL_SECONDS = 300
export const MAX_OUTSTANDING = 32 // 只发不用会攒码，封顶后强制淘汰最旧的
export const VIRTUAL_HINTS = ['vethernet', 'hyper-wsl', 'hyper-v', 'loopback', 'v-box', 'vbox', 'wsl']
const IPV4_RE = /\b\d{1,3}(?:\.\d{1,3}){3}\b/g

/** 配对显式失败：code 原样上屏，不静默换成长期链接。 */
export class PairingError extends Error {
  readonly code: string
  constructor(code: string, message: string) {
    super(message)
    this.code = code
    this.name = 'PairingError'
  }
}

/**
 * 一次性配对令牌仓库（进程内，重启即失效 —— 配对本来就是即时动作）。
 * Python 侧的 threading.Lock：Node 单线程同步段天然互斥，锁没有对应物。
 */
export class PairingStore {
  readonly ttl: number
  private readonly cap: number
  private readonly issued = new Map<string, number>()
  private readonly used = new Map<string, number>()

  constructor(ttl = TTL_SECONDS, cap = MAX_OUTSTANDING) {
    this.ttl = ttl
    this.cap = cap
  }

  private prune(): void {
    const now = Date.now() / 1000
    for (const [token, expiresAt] of [...this.issued]) {
      if (expiresAt <= now) this.issued.delete(token)
    }
    for (const [token, expiresAt] of [...this.used]) {
      if (expiresAt <= now) this.used.delete(token)
    }
    while (this.issued.size >= this.cap) {
      let oldestToken = ''
      let oldestExp = Infinity
      for (const [token, expiresAt] of this.issued) {
        if (expiresAt < oldestExp) {
          oldestExp = expiresAt
          oldestToken = token
        }
      }
      this.issued.delete(oldestToken)
    }
  }

  issue(): Record<string, unknown> {
    this.prune()
    const token = crypto.randomBytes(16).toString('hex')
    const expiresAt = Date.now() / 1000 + this.ttl
    this.issued.set(token, expiresAt)
    return {
      pair_token: token,
      expires_in: this.ttl,
      expires_at: pyRound(expiresAt, 3),
      single_use: true,
    }
  }

  /** 验中即作废：用过的码单独报 pair_token_used，与「从来没这枚码」分开。 */
  redeem(token: string): Record<string, unknown> {
    if (!token) {
      throw new PairingError('pair_token_missing', '配对链接缺少 token 参数')
    }
    if (this.used.has(token)) {
      throw new PairingError('pair_token_used', '该配对令牌已使用过，请重新出码')
    }
    const expiresAt = this.issued.get(token)
    if (expiresAt === undefined) {
      throw new PairingError('pair_token_invalid', '配对令牌不存在（服务重启后旧码一律作废）')
    }
    this.issued.delete(token)
    this.used.set(token, expiresAt)
    if (expiresAt <= Date.now() / 1000) {
      throw new PairingError('pair_token_expired', '配对令牌已过期，请重新出码')
    }
    return { pair_token: token, remaining: pyRound(expiresAt - Date.now() / 1000, 3) }
  }
}

// ---------------- 私网判定（Python ipaddress 的 IPv4 口径） ----------------

function parseIpv4(ip: string): number[] | null {
  const parts = String(ip ?? '').split('.')
  if (parts.length !== 4) return null
  const octets: number[] = []
  for (const part of parts) {
    if (!/^\d{1,3}$/.test(part)) return null
    const n = parseInt(part, 10)
    if (n > 255) return null
    octets.push(n)
  }
  return octets
}

function ipv4ToInt(octets: number[]): number {
  return (((octets[0] << 24) >>> 0) + (octets[1] << 16) + (octets[2] << 8) + octets[3]) >>> 0
}

function inCidr(value: number, base: number, bits: number): boolean {
  if (bits === 0) return true
  const mask = (~0 << (32 - bits)) >>> 0
  return ((value & mask) >>> 0) === ((base & mask) >>> 0)
}

// Python 3.13 的 IPv4 私网段表（_private_networks 全集；候选实际只会是网卡地址，
// 保留段列全是为了「非私网不出码」的判据与参照实现同口径）。
const PRIVATE_V4: Array<[number, number]> = [
  [0x00000000, 8], [0x0a000000, 8], [0x7f000000, 8], [0xa9fe0000, 16],
  [0xac100000, 12], [0xc0000000, 29], [0xc00000aa, 31], [0xc0000200, 24],
  [0xc0a80000, 16], [0xc6120000, 15], [0xc6336400, 24], [0xcb007100, 24],
  [0xf0000000, 4], [0xffffffff, 32], [0x64000000, 10],
]

/** 私网档位排序键：192.168 → 10 → 172.16/12 → 其余私网。非私网与链路本地返回 -1（不出码）。 */
export function rangeRank(ip: string): number {
  const octets = parseIpv4(ip)
  if (octets === null) return -1
  const value = ipv4ToInt(octets)
  if (inCidr(value, 0x7f000000, 8)) return -1 // is_loopback
  if (!PRIVATE_V4.some(([base, bits]) => inCidr(value, base, bits))) return -1
  if (ip.startsWith('169.254.')) return -1
  if (ip.startsWith('192.168.')) return 0
  if (ip.startsWith('10.')) return 1
  if (ip.startsWith('172.16.') || ip.startsWith('172.17.')) return 2
  return 3
}

function ipSortKey(ip: string): number[] {
  const parts = String(ip ?? '').split('.').map((part) => /^\d+$/.test(part) ? parseInt(part, 10) : NaN)
  return parts.length === 4 && parts.every((n) => Number.isInteger(n))
    ? parts
    : [999, 999, 999, 999]
}

/** (ip, 网卡名) → 出码顺序。虚拟网卡压到最后；preferred（默认路由出口）同档内置顶。 */
export function orderCandidates(candidates: Array<[string, string]>, preferred = ''): string[] {
  const scored: Array<[number, number, number, string]> = []
  for (const [ip, name] of candidates) {
    const rank = rangeRank(ip)
    if (rank < 0) continue
    const lowered = (name ?? '').toLowerCase()
    const virtual = VIRTUAL_HINTS.some((hint) => lowered.includes(hint)) ? 1 : 0
    scored.push([virtual, rank, ip === preferred ? 0 : 1, ip])
  }
  scored.sort((a, b) => {
    for (let i = 0; i < 3; i += 1) {
      if (a[i] !== b[i]) return (a[i] as number) - (b[i] as number)
    }
    const ka = ipSortKey(a[3])
    const kb = ipSortKey(b[3])
    for (let i = 0; i < 4; i += 1) {
      if (ka[i] !== kb[i]) return ka[i] - kb[i]
    }
    return 0
  })
  const seen: string[] = []
  for (const entry of scored) {
    if (!seen.includes(entry[3])) seen.push(entry[3])
  }
  return seen
}

// ---------------- ipconfig 解析（纯函数，判据可直打） ----------------

/**
 * IP → 网卡名（尽力而为）：解析 `ipconfig` 输出。标题行英文 "adapter"、中文「适配器」都认；
 * 取不到就回空表，排序退化成纯 IP 档位。
 */
export function parseIpconfig(text: string): Map<string, string> {
  const mapping = new Map<string, string>()
  let current = ''
  for (const line of text.split(/\r?\n/)) {
    const stripped = line.trim()
    if (!stripped) continue
    if (stripped.toLowerCase().includes('adapter') || stripped.includes('适配器')) {
      current = stripped
      continue
    }
    IPV4_RE.lastIndex = 0
    const found = stripped.match(IPV4_RE)
    for (const ip of found ?? []) {
      if (!mapping.has(ip)) mapping.set(ip, current)
    }
  }
  return mapping
}

export function adapterNames(): Map<string, string> {
  let raw: Buffer
  try {
    raw = execFileSync('ipconfig', { timeout: 5000, windowsHide: true, maxBuffer: 1024 * 1024 })
    raw = Buffer.isBuffer(raw) ? raw : Buffer.from(String(raw), 'utf8')
  } catch {
    return new Map()
  }
  // 编码梯队照参照实现：utf-8 → gbk → cp936 → latin-1，全军覆没给空表
  for (const encoding of ['utf-8', 'gbk', 'cp936', 'latin1'] as const) {
    try {
      const decoder = new TextDecoder(encoding === 'cp936' ? 'gbk' : encoding, { fatal: encoding === 'utf-8' })
      return parseIpconfig(decoder.decode(raw))
    } catch {
      /* 这一档解不动，下一档 */
    }
  }
  return new Map()
}

// ---------------- 本机候选与默认出口 ----------------

/** UDP「连接」探默认路由出口：connect 不发任何一个包，只为拿本机选路地址。 */
function probePreferred(): Promise<string> {
  return new Promise((resolve) => {
    let socket: dgram.Socket
    try {
      socket = dgram.createSocket('udp4')
    } catch {
      resolve('')
      return
    }
    let settled = false
    const finish = (ip: string): void => {
      if (settled) return
      settled = true
      try { socket.close() } catch { /* 已关 */ }
      resolve(ip)
    }
    socket.once('error', () => finish(''))
    try {
      socket.connect(80, '8.8.8.8')
    } catch {
      finish('')
      return
    }
    // UDP connect 异步落定：等一拍再读本地地址
    setTimeout(() => {
      try {
        const address = socket.address()
        finish(address && typeof address.address === 'string' ? address.address : '')
      } catch {
        finish('')
      }
    }, 10)
  })
}

/** 本机 IPv4 候选 + 默认路由出口 IP（探测失败给空串）。 */
export async function localIps(): Promise<[string[], string]> {
  const ips: string[] = []
  try {
    const infos = await dns.promises.lookup(os.hostname(), { all: true, family: 4 })
    for (const info of infos) {
      if (info.address && !ips.includes(info.address)) ips.push(info.address)
    }
  } catch {
    /* 解析不出：让探测自己说话 */
  }
  const preferred = await probePreferred()
  if (preferred && !ips.includes(preferred)) ips.push(preferred)
  return [ips, preferred]
}

/** 出码顺序表（网卡名感知）。 */
export async function lanCandidates(): Promise<string[]> {
  const [ips, preferred] = await localIps()
  const names = adapterNames()
  return orderCandidates(ips.map((ip) => [ip, names.get(ip) ?? ''] as [string, string]), preferred)
}

/** 主出码地址：局域网监听开着才有，取顺序表第一个。 */
export async function primaryLanIp(): Promise<string> {
  const candidates = await lanCandidates()
  return candidates.length ? candidates[0] : ''
}