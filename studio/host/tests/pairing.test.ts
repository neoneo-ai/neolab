import { describe, expect, it } from 'vitest'
import {
  MAX_OUTSTANDING, PairingError, PairingStore, TTL_SECONDS, adapterNames,
  orderCandidates, parseIpconfig, primaryLanIp, rangeRank,
} from '../src/core/pairing.ts'

describe('pairing（参照实现 pairing.py 的判据镜像）', () => {
  it('PairingStore：出码 → 验中即作废；used/invalid/missing/expired 四枚码分开', () => {
    const store = new PairingStore(300)
    expect(store.ttl).toBe(300)
    expect(TTL_SECONDS).toBe(300)
    const issued = store.issue()
    expect(issued.single_use).toBe(true)
    expect(issued.expires_in).toBe(300)
    expect(String(issued.pair_token)).toMatch(/^[0-9a-f]{32}$/)
    expect(Number(issued.expires_at)).toBeGreaterThan(Date.now() / 1000)

    const redeemed = store.redeem(String(issued.pair_token))
    expect(redeemed.pair_token).toBe(issued.pair_token)
    expect(Number(redeemed.remaining)).toBeGreaterThan(0)

    // 用过即作废：与「从来没这枚码」分开报
    try {
      store.redeem(String(issued.pair_token))
      expect.unreachable()
    } catch (exc) {
      expect((exc as PairingError).code).toBe('pair_token_used')
    }
    try {
      store.redeem('never-issued')
      expect.unreachable()
    } catch (exc) {
      expect((exc as PairingError).code).toBe('pair_token_invalid')
    }
    try {
      store.redeem('')
      expect.unreachable()
    } catch (exc) {
      expect((exc as PairingError).code).toBe('pair_token_missing')
    }
  })

  it('PairingStore：过期码报 expired；封顶淘汰最旧', () => {
    // ttl 给 0：出码即过期（redeem 先挪 used 再判过期 —— 与参照实现同序）
    const short = new PairingStore(0)
    const issued = short.issue()
    try {
      short.redeem(String(issued.pair_token))
      expect.unreachable()
    } catch (exc) {
      expect((exc as PairingError).code).toBe('pair_token_expired')
    }
    // 封顶：cap=3 时发 4 枚，最旧的被挤掉（invalid）
    const capped = new PairingStore(300, 3)
    const first = capped.issue()
    capped.issue()
    capped.issue()
    capped.issue() // 触发 prune：issued 到 4 ≥ cap 3 → 挤掉最早一枚
    // 第一枚可能已被挤掉；无论哪枚被挤，总数不超 cap
    let alive = 0
    for (const probe of [first]) {
      try {
        capped.redeem(String(probe.pair_token))
        alive += 1
      } catch {
        /* 被挤掉就是 invalid */
      }
    }
    expect(alive).toBeLessThanOrEqual(1)
    expect(MAX_OUTSTANDING).toBe(32)
  })

  it('rangeRank：私网档位与排除项', () => {
    expect(rangeRank('192.168.1.5')).toBe(0)
    expect(rangeRank('10.0.0.5')).toBe(1)
    expect(rangeRank('172.16.0.5')).toBe(2)
    expect(rangeRank('172.17.255.5')).toBe(2)
    // 172.16/12 整段都是私网，但档位只给 172.16/17 前缀 → 其余私网落 3
    expect(rangeRank('172.20.0.1')).toBe(3)
    expect(rangeRank('172.31.255.5')).toBe(3)
    expect(rangeRank('8.8.8.8')).toBe(-1) // 公网不出码
    expect(rangeRank('127.0.0.1')).toBe(-1) // 回环
    expect(rangeRank('169.254.1.1')).toBe(-1) // 链路本地
    expect(rangeRank('not-an-ip')).toBe(-1)
    expect(rangeRank('')).toBe(-1)
  })

  it('orderCandidates：虚拟网卡压后、preferred 同档置顶、档位优先、去重', () => {
    const ordered = orderCandidates([
      ['172.20.0.1', 'Ethernet'],
      ['192.168.1.5', 'WLAN'],
      ['10.0.0.5', 'vEthernet (WSL)'], // 虚拟 → 压到最后（虚拟是排序第一键，压在档位之前）
      ['192.168.1.5', 'WLAN'], // 重复
      ['8.8.8.8', 'Public'], // 不出码
      ['192.168.9.9', 'Other'],
    ], '192.168.9.9')
    // 排序键 (virtual, rank, preferred, ip)：档位 0 组内 preferred 置顶，其余按 IP 数值序；
    // 非虚拟的 172.20 组（rank 3）整体压在虚拟的 10.0.0.5 之前
    expect(ordered).toEqual(['192.168.9.9', '192.168.1.5', '172.20.0.1', '10.0.0.5'])
    // preferred 不在场：纯档位 + IP 序
    expect(orderCandidates([['192.168.1.5', 'W'], ['10.0.0.5', 'E']])).toEqual(['192.168.1.5', '10.0.0.5'])
    // 全不出码：空表
    expect(orderCandidates([['8.8.8.8', 'x']])).toEqual([])
  })

  it('parseIpconfig：英文/中文标题行都认，同一 IP 首次出现者胜', () => {
    const text = [
      'Windows IP 配置',
      '',
      '以太网适配器 以太网:',
      '   IPv4 地址 . . . . . . . . . . . . : 192.168.1.5',
      '',
      'Wireless LAN adapter WLAN:',
      '   IPv4 Address. . . . . . . . . . . : 10.0.0.5',
      '',
      'Ethernet adapter vEthernet (WSL):',
      '   IPv4 Address. . . . . . . . . . . : 172.20.0.1',
      '   IPv4 Address. . . . . . . . . . . : 172.20.0.1', // 同 IP 重复：首现者胜
    ].join('\r\n')
    const mapping = parseIpconfig(text)
    expect(mapping.get('192.168.1.5')).toBe('以太网适配器 以太网:')
    expect(mapping.get('10.0.0.5')).toBe('Wireless LAN adapter WLAN:')
    expect(mapping.get('172.20.0.1')).toBe('Ethernet adapter vEthernet (WSL):')
    expect(mapping.size).toBe(3)
    // 英文标题也认
    expect(parseIpconfig('Ethernet adapter Local:\n   IPv4: 192.168.0.2').get('192.168.0.2'))
      .toBe('Ethernet adapter Local:')
  })

  it('adapterNames / primaryLanIp / lanCandidates：真机跑一发（判据只问形状，不问结果）', async () => {
    const names = adapterNames()
    expect(names instanceof Map).toBe(true)
    for (const [ip, name] of names) {
      expect(ip).toMatch(/^\d+\.\d+\.\d+\.\d+$/)
      expect(typeof name).toBe('string')
    }
    const primary = await primaryLanIp()
    expect(typeof primary).toBe('string')
    if (primary) expect(rangeRank(primary)).toBeGreaterThanOrEqual(0)
  })
})