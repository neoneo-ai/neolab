import { describe, expect, it } from 'vitest'
import {
  cpuUtilBetween, intOf, mibOf, memoryPair, milliwatts, parseSmiStdout,
  pyRound, watts,
} from '../src/core/sysinfo.ts'

describe('sysinfo（参照实现 sysinfo.py 的判据镜像）', () => {
  it('pyRound：银行家舍入，与 Python round() 同口径（实测对账：63.45→63.5 / 2.675→2.67）', () => {
    expect(pyRound(0.5)).toBe(0)
    expect(pyRound(1.5)).toBe(2)
    expect(pyRound(2.5)).toBe(2)
    expect(pyRound(3.5)).toBe(4)
    expect(pyRound(42.6)).toBe(43)
    // double 63.45 略大于 63.45（Python 实测 round(63.45,1)=63.5）：乘法捷径会错判成平局
    expect(pyRound(63.45, 1)).toBe(63.5)
    // double 2.675 略小于 2.675（Python 实测 round(2.675,2)=2.67）
    expect(pyRound(2.675, 2)).toBe(2.67)
    expect(pyRound(250.15, 1)).toBe(250.2)
  })

  it('intOf：[N/A] / 空 / 非数 / 负值一律 null', () => {
    expect(intOf('[N/A]')).toBeNull()
    expect(intOf('')).toBeNull()
    expect(intOf('abc')).toBeNull()
    expect(intOf('-5')).toBeNull()
    expect(intOf('42')).toBe(42)
    expect(intOf(42.6)).toBe(43)
    expect(intOf(null)).toBeNull()
  })

  it('mibOf / milliwatts / watts：量纲换算逐条', () => {
    expect(mibOf(1048576 * 3)).toBe(3)
    expect(mibOf('-1')).toBeNull()
    expect(milliwatts(1500)).toBe(1.5)
    expect(milliwatts('[N/A]')).toBeNull()
    expect(watts('63.43')).toBe(63.4)
    expect(watts('-2')).toBeNull()
  })

  it('parseSmiStdout：15 字段一行一卡，[N/A] 收 null，短行不凑数', () => {
    const line = '0, NVIDIA GeForce RTX 5090 D, 1234, 32768, 55, 60, 66, 250.15, 575.00, 40, 2700, 5, 5, 16, 16'
    const parsed = parseSmiStdout(line)
    expect(parsed).not.toBeNull()
    expect(parsed!.source).toBe('nvidia-smi')
    expect(parsed!.devices).toHaveLength(1)
    const gpu = parsed!.devices[0]
    expect(gpu.index).toBe(0)
    expect(gpu.name).toBe('NVIDIA GeForce RTX 5090 D')
    expect(gpu.mem_used_mb).toBe(1234)
    expect(gpu.mem_total_mb).toBe(32768)
    expect(gpu.power_w).toBe(250.2) // Python 实测 round(250.15,1)=250.2（double 略大于 250.15）
    expect(gpu.fan_pct).toBe(40)
    expect(gpu.pcie_width_max).toBe(16)
  })

  it('parseSmiStdout：[N/A] 字段与短行', () => {
    const na = '0, Some GPU, [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A]'
    const parsed = parseSmiStdout(`${na}\nshort,row\n`)
    expect(parsed).not.toBeNull()
    expect(parsed!.devices).toHaveLength(1) // 短行被跳过
    expect(parsed!.devices[0].mem_used_mb).toBeNull()
    expect(parsed!.devices[0].name).toBe('Some GPU')
    expect(parseSmiStdout('')).toBeNull()
  })

  it('memoryPair：本机读数形状（MiB、总量 > 0）', () => {
    const pair = memoryPair()
    if (process.platform === 'win32' || process.platform === 'linux') {
      expect(pair).not.toBeNull()
      const [used, total] = pair!
      expect(total).toBeGreaterThan(0)
      expect(used).toBeGreaterThanOrEqual(0)
      expect(used).toBeLessThanOrEqual(total)
    }
  })

  it('cpuUtilBetween：缺基线 / 计数没涨给 null，差分给百分比', () => {
    expect(cpuUtilBetween(null, [10, 20])).toBeNull()
    expect(cpuUtilBetween([10, 20], null)).toBeNull()
    expect(cpuUtilBetween([10, 20], [10, 20])).toBeNull()
    expect(cpuUtilBetween([100, 200], [150, 300])).toBe(50)
    expect(cpuUtilBetween([100, 200], [101, 210])).toBe(90)
    // 计数回绕（总量没涨反跌）：给 null，不拿负利用率编数
    expect(cpuUtilBetween([200, 300], [100, 200])).toBeNull()
  })
})