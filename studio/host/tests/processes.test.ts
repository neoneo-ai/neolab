/** 资源占用大户（监控页 /studio/processes）的判据镜像：两本账的解析与合账。
 *  tasklist 工作集 → MiB；nvidia-smi compute-apps → 每 PID 显存；哪本账空哪轴空，不编。 */
import { describe, expect, it } from 'vitest'
import {
  assembleProcesses, csvFields, neolabLabel, parseComputeAppsStdout, parseGpuPerfStdout,
  parseProcCmdlines, parseTasklistStdout,
} from '../src/core/sysinfo.ts'

describe('资源占用大户（processes）：两本账的解析与合账', () => {
  it('csvFields：认引号 —— Mem Usage 里的千分位逗号不切错', () => {
    expect(csvFields('"Neo Studio.exe","1234","Console","1","1,234,567 K"'))
      .toEqual(['Neo Studio.exe', '1234', 'Console', '1', '1,234,567 K'])
    expect(csvFields('a,b')).toEqual(['a', 'b'])
  })

  it('parseTasklistStdout：工作集 K → MiB 取整；坏行不凑数', () => {
    const stdout = '"System Idle Process","0","Services","0","9,216 K"\n'
      + '"python.exe","4242","Console","1","10,485,760 K"\n'
      + 'garbage\n'
    const rows = parseTasklistStdout(stdout)
    expect(rows).toHaveLength(2)
    const py = rows.find((row) => row.name === 'python.exe')
    expect(py?.pid).toBe(4242)
    expect(py?.ram_mib).toBe(10240) // 10,485,760 K / 1024
    expect(py?.gpu_mib).toBeNull()
    expect(rows.find((row) => row.name === 'System Idle Process')?.pid).toBe(0)
  })

  it('parseComputeAppsStdout：每 PID 显存 MiB；同 PID 跨多卡求和；坏行不凑数', () => {
    const byPid = parseComputeAppsStdout('4242, 20480\n4242, 1024\n555, 300\nbad,line\n')
    expect(byPid[4242]).toBe(21504)
    expect(byPid[555]).toBe(300)
    expect(Object.keys(byPid)).toHaveLength(2)
  })

  it('parseGpuPerfStdout：`pid <bytes>` 每 PID 卡上字节 → MiB；跨卡求和；坏行不凑数', () => {
    const byPid = parseGpuPerfStdout('4242 20971520.00\n4242 1048576\nbad line\n')
    expect(byPid[4242]).toBe(21) // 20 MiB + 1 MiB
    expect(Object.keys(byPid)).toHaveLength(1)
  })

  it('parseProcCmdlines：`pid <命令行>` 一行一进程；空命令行 / 坏行不收', () => {
    const byPid = parseProcCmdlines(
      '4242 C:\\py\\python.exe -m neolab.core.server --port 8765\n'
      + '1111 \n'
      + 'garbage\n',
    )
    expect(byPid[4242]).toBe('C:\\py\\python.exe -m neolab.core.server --port 8765')
    expect(Object.keys(byPid)).toHaveLength(1)
  })

  it('neolabLabel：`-m neolab…` 认成引擎标 neolab (原 exe 名)；路径带 neolab 不算', () => {
    expect(neolabLabel('python.exe', 'C:\\py\\python.exe -m neolab.core.server --port 8765'))
      .toBe('neolab (python.exe)')
    expect(neolabLabel('python.exe', 'C:\\py\\python.exe -m neolab')).toBe('neolab (python.exe)')
    expect(neolabLabel('python.exe', 'C:\\Users\\t\\neolab\\scratch.py')).toBe('python.exe')
    expect(neolabLabel('Code.exe', undefined)).toBe('Code.exe')
  })

  it('assembleProcesses：两轴各取前 limit、降序；GPU 轴名字回查 tasklist；哪本账空哪轴空', () => {
    const tasklist = [
      { pid: 1, name: 'a.exe', ram_mib: 100, gpu_mib: null },
      { pid: 2, name: 'b.exe', ram_mib: 5000, gpu_mib: null },
      { pid: 3, name: 'c.exe', ram_mib: 900, gpu_mib: null },
    ]
    const payload = assembleProcesses(tasklist, { 2: 20000, 3: 5000 }, 2, 'tasklist', 'perf-counter')
    expect(payload.ram_source).toBe('tasklist')
    expect(payload.gpu_source).toBe('perf-counter')
    expect(payload.ram_top.map((row) => row.pid)).toEqual([2, 3])
    expect(payload.gpu_top.map((row) => row.pid)).toEqual([2, 3])
    expect(payload.gpu_top[0].name).toBe('b.exe')
    expect(payload.gpu_top[0].gpu_mib).toBe(20000)
    const empty = assembleProcesses([], {}, 2, 'unavailable', 'unavailable')
    expect(empty.ram_source).toBe('unavailable')
    expect(empty.gpu_source).toBe('unavailable')
    expect(empty.ram_top).toEqual([])
    expect(empty.gpu_top).toEqual([])
  })
})