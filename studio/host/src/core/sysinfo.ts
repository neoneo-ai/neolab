/**
 * 系统读数：Python 参照实现 `sysinfo.py` 的移植（顶栏「队列」读数 + 监控页逐卡遥测）。
 *
 * 口径：
 * 1. 显存三级兜底 NVML → `nvidia-smi` → torch。**Node 侧没有前两级里的 NVML 绑定与
 *    torch 腿**（都是 Python 独有）：NVML 腿恒 null；参照实现的 .venv 实测也没装
 *    pynvml（RUNTIME.md 口径），两边实际都落 `nvidia-smi` 子进程，读数同源同形。
 * 2. 内存：Windows 参照实现走 kernel32 `GlobalMemoryStatusEx`；Node 的
 *    `os.totalmem()/os.freemem()` 正是同一枚 API 的 ullTotalPhys/ullAvailPhys 两字段。
 * 3. **CPU 利用率是差分口径**（Windows `GetSystemTimes`）：Node 没有内置系统级 CPU
 *    时间 API，这一腿恒 null（记账差异：telemetry 的 cpu_util_pct/cpu_cores 给 null，
 *    前端按「读不出 → None」把那一格收起；参照实现第二拍起有值）。
 * 4. 报不出就给 null，前端那一格跟着收起 —— 不编数、不拿旧值装新读数。
 * 5. 单位 MiB 取整，与引擎 `vram_free_mib` 同一单位口径。
 */
import fs from 'node:fs'
import path from 'node:path'
import os from 'node:os'
import { execFile } from 'node:child_process'
import { promisify } from 'node:util'

const execFileAsync = promisify(execFile)

const MB = 1024 * 1024
const KIB = 1024

/**
 * Python round() 的忠实移植：对 double 的**精确十进制值**做银行家舍入（half-to-even）。
 *
 * 不能走「乘 10^d 再 Math.round」的捷径：乘法本身会引入舍入，把 63.45（double 略大于
 * 63.45，Python 实测 round → 63.5）错判成平局。这里把 double 精确分解成 m·2^e（BigInt），
 * 对 m·10^d / 2^-e 做精确的整数 half-even —— 与 Python 的 _Py_dg_dtoa 正确舍入同语义。
 */
export function pyRound(value: number, decimals = 0): number {
  if (!Number.isFinite(value)) return value
  const neg = value < 0
  const abs = Math.abs(value)
  // IEEE 754 双精度分解：abs = m · 2^e（m 为 53 位整数，含隐藏位）
  const buf = new ArrayBuffer(8)
  const f64 = new Float64Array(buf)
  const u32 = new Uint32Array(buf)
  f64[0] = abs
  const hi = u32[1] as number
  const lo = u32[0] as number
  const biasedExp = (hi >>> 20) & 0x7ff
  const frac = (BigInt(hi & 0xfffff) << 32n) | BigInt(lo)
  let m: bigint
  let e: number
  if (biasedExp === 0) {
    m = frac // 次正规数：无隐藏位
    e = -1074
  } else {
    m = frac | (1n << 52n)
    e = biasedExp - 1075
  }
  // 目标：round-half-even( m · 2^e · 10^d )
  const pow10 = 10n ** BigInt(decimals)
  let num = m * pow10
  let den: bigint
  if (e >= 0) {
    num <<= BigInt(e)
    den = 1n
  } else {
    den = 1n << BigInt(-e)
  }
  const q = num / den
  const r = num % den
  const twice = r * 2n
  let result: bigint
  if (twice > den) result = q + 1n
  else if (twice < den) result = q
  else result = q % 2n === 0n ? q : q + 1n
  const out = Number(result) / 10 ** decimals
  return neg ? -out : out
}

/** 在 PATH 里找可执行文件（shutil.which 同口径：Windows 认 PATHEXT）。 */
export function findExecutable(name: string): string | null {
  const isWin = process.platform === 'win32'
  const exts = isWin ? (process.env.PATHEXT || '.EXE;.CMD;.BAT;.COM').split(';').filter(Boolean) : ['']
  const dirs = (process.env.PATH || '').split(path.delimiter)
  for (const dir of dirs) {
    if (!dir) continue
    for (const ext of exts) {
      const cand = path.join(dir, name + ext)
      try {
        if (fs.statSync(cand).isFile()) return cand
      } catch {
        /* 不在这一格，继续找 */
      }
    }
  }
  return null
}

// ---------------- 内存 ----------------

function linuxMemoryPair(): [number, number] | null {
  let raw: string
  try {
    raw = fs.readFileSync('/proc/meminfo', 'utf8')
  } catch {
    return null
  }
  const fields: Record<string, number> = {}
  for (const line of raw.split(/\r?\n/)) {
    const idx = line.indexOf(':')
    if (idx < 0) continue
    const key = line.slice(0, idx).trim()
    const parts = line.slice(idx + 1).trim().split(/\s+/)
    if (parts[0] && /^\d+$/.test(parts[0])) fields[key] = parseInt(parts[0], 10)
  }
  const total = fields.MemTotal
  const avail = fields.MemAvailable
  if (!total || avail === undefined) return null
  return [pyRound((total - avail) / KIB), pyRound(total / KIB)]
}

/** 当前平台的 (已用 MiB, 总量 MiB)；没有落点的平台返回 null。 */
export function memoryPair(): [number, number] | null {
  if (process.platform === 'win32') {
    const total = os.totalmem()
    const avail = os.freemem()
    if (total <= 0) return null
    return [pyRound((total - avail) / MB), pyRound(total / MB)]
  }
  if (process.platform === 'linux') return linuxMemoryPair()
  return null
}

// ---------------- 显存 ----------------

/**
 * NVML 驱动级腿：Node 侧无绑定，恒 null（见文件头口径 1）。
 * 将来要驱动级读数就补一枚绑定（node-nvml 之类）填这一腿，缝不变。
 */
function nvmlPair(): [number, number] | null {
  return null
}

/** torch 兜底腿：Node 侧无 torch，恒 null（参照实现只在引擎进程内才有这一腿）。 */
function torchPair(): [number, number] | null {
  return null
}

export interface GpuReading {
  index: number
  name: string
  mem_used_mb: number | null
  mem_total_mb: number | null
  util_pct: number | null
  mem_util_pct: number | null
  temp_c: number | null
  power_w: number | null
  power_limit_w: number | null
  fan_pct: number | null
  clock_mhz: number | null
  pcie_gen: number | null
  pcie_gen_max: number | null
  pcie_width: number | null
  pcie_width_max: number | null
  pcie_tx_kbps: number | null
  pcie_rx_kbps: number | null
}

export interface GpuReadings {
  source: 'nvml' | 'nvidia-smi' | 'unavailable'
  devices: GpuReading[]
}

/** 逐卡读数的一张表：**键集固定**，缺的写 null 而不是缺键 —— 前端只认这一套形状。 */
export function reading(fields: Partial<GpuReading> = {}): GpuReading {
  return {
    index: 0, name: '', mem_used_mb: null, mem_total_mb: null,
    util_pct: null, mem_util_pct: null, temp_c: null, power_w: null,
    power_limit_w: null, fan_pct: null, clock_mhz: null,
    pcie_gen: null, pcie_gen_max: null,
    pcie_width: null, pcie_width_max: null,
    pcie_tx_kbps: null, pcie_rx_kbps: null,
    ...fields,
  }
}

/** 数字字段读成 int；`[N/A]` / 空 / 非数 / 负值一律 null（NVML 与 smi 两路共用同一把尺）。 */
export function intOf(value: unknown): number | null {
  if (value === null || value === undefined) return null
  let n: number
  if (typeof value === 'number') {
    n = value
  } else {
    const t = String(value).trim()
    if (t === '') return null
    n = Number(t)
  }
  if (!Number.isFinite(n) || n < 0) return null
  return pyRound(n)
}

/** 字节 → MiB 取整。 */
export function mibOf(bytes: unknown): number | null {
  if (bytes === null || bytes === undefined) return null
  const t = String(bytes).trim()
  if (t === '') return null
  const n = Number(t)
  if (!Number.isFinite(n) || n < 0) return null
  return pyRound(n / MB)
}

/** 毫瓦 → 瓦（一位小数）。 */
export function milliwatts(value: unknown): number | null {
  if (value === null || value === undefined) return null
  const n = Number(value)
  if (!Number.isFinite(n) || n < 0) return null
  return pyRound(n / 1000, 1)
}

/** 瓦（一位小数）：`nvidia-smi` 那一路的量纲，`[N/A]` 给 null。 */
export function watts(value: unknown): number | null {
  if (value === null || value === undefined) return null
  const t = String(value).trim()
  if (t === '') return null
  const n = Number(t)
  if (!Number.isFinite(n) || n < 0) return null
  return pyRound(n, 1)
}

// `nvidia-smi` 那一发的字段：与参照实现逐字一致（少 uuid，多 index/name）
export const SMI_FIELDS = 'index,name,memory.used,memory.total,utilization.gpu,utilization.memory,'
  + 'temperature.gpu,power.draw,power.limit,fan.speed,clocks.current.graphics,'
  + 'pcie.link.gen.current,pcie.link.gen.max,'
  + 'pcie.link.width.current,pcie.link.width.max'
const SMI_TIMEOUT_MS = 2000

/** 解析 `nvidia-smi --query-gpu=… --format=csv,noheader,nounits` 的输出（纯函数，判据可直打）。 */
export function parseSmiStdout(stdout: string): GpuReadings | null {
  const devices: GpuReading[] = []
  for (const line of (stdout || '').split(/\r?\n/)) {
    const fields = line.split(',').map((part) => part.trim())
    if (fields.length < 15) continue // 行数不对（老驱动拒了字段）：这一行不凑数
    devices.push(reading({
      index: intOf(fields[0]) ?? 0,
      name: fields[1],
      mem_used_mb: intOf(fields[2]),
      mem_total_mb: intOf(fields[3]),
      util_pct: intOf(fields[4]),
      mem_util_pct: intOf(fields[5]),
      temp_c: intOf(fields[6]),
      power_w: watts(fields[7]),
      power_limit_w: watts(fields[8]),
      fan_pct: intOf(fields[9]),
      clock_mhz: intOf(fields[10]),
      pcie_gen: intOf(fields[11]),
      pcie_gen_max: intOf(fields[12]),
      pcie_width: intOf(fields[13]),
      pcie_width_max: intOf(fields[14]),
    }))
  }
  return devices.length ? { source: 'nvidia-smi', devices } : null
}

/**
 * 逐卡遥测（`nvidia-smi` 子进程）：NVML 那一路读不出时才走。
 * - `[N/A]` / 空字段按 null 收，不拿 0 冒充读数；
 * - 可执行文件不在 PATH 里 = 没读数：不去猜驱动的安装目录；
 * - 超时 / 非零退出 = 没读数（参照实现 stderr 前 200 字落 debug 日志，这里同样不打扰）。
 */
export async function smiReadings(): Promise<GpuReadings | null> {
  const exe = findExecutable('nvidia-smi')
  if (!exe) return null
  try {
    const done = await execFileAsync(exe, [`--query-gpu=${SMI_FIELDS}`, '--format=csv,noheader,nounits'], {
      timeout: SMI_TIMEOUT_MS,
      windowsHide: true,
      maxBuffer: 1024 * 1024,
    })
    const parsed = parseSmiStdout(String(done.stdout || ''))
    if (!parsed) return null
    // PCIe 吞吐量：单独跑 nvidia-smi dmon -s t -c 1（参考 Strata）。
    const pcieRates = await smiPcieThroughput(exe)
    if (pcieRates.length) {
      for (let i = 0; i < parsed.devices.length && i < pcieRates.length; i++) {
        const [rx, tx] = pcieRates[i]
        parsed.devices[i].pcie_rx_kbps = rx
        parsed.devices[i].pcie_tx_kbps = tx
      }
    }
    return parsed
  } catch {
    return null
  }
}

/** `nvidia-smi dmon -s t -c 1` 解析 PCIe 吞吐量（MB/s → kbps）。返回每卡的 [rx, tx] kbps，读不出给 [null, null]。 */
async function smiPcieThroughput(exe: string): Promise<[number | null, number | null][]> {
  try {
    const done = await execFileAsync(exe, ['dmon', '-s', 't', '-c', '1'], {
      timeout: 1500,
      windowsHide: true,
      maxBuffer: 64 * 1024,
    })
    const lines = String(done.stdout || '').split(/\r?\n/).filter((l) => l.trim() && !l.startsWith('#'))
    const rates: [number | null, number | null][] = []
    for (const line of lines) {
      const fields = line.trim().split(/\s+/)
      // dmon -s t 输出：gpu rxpci txpci（rxpci 是第 2 列 index 1，txpci 是第 3 列 index 2）
      const rxMb = fields.length >= 2 ? Number(fields[1]) : null
      const txMb = fields.length >= 3 ? Number(fields[2]) : null
      rates.push([
        rxMb !== null && Number.isFinite(rxMb) && rxMb >= 0 ? rxMb * 1024 : null,
        txMb !== null && Number.isFinite(txMb) && txMb >= 0 ? txMb * 1024 : null,
      ])
    }
    return rates
  } catch {
    return []
  }
}

/** `nvidia-smi` 那一路的显存 (已用, 总量)：多卡求和；有一张卡报不出就是算不出。 */
export async function smiPair(): Promise<[number, number] | null> {
  const found = await smiReadings()
  if (!found) return null
  let used = 0
  let total = 0
  for (const device of found.devices) {
    if (device.mem_used_mb === null || device.mem_total_mb === null) return null
    used += device.mem_used_mb
    total += device.mem_total_mb
  }
  return total > 0 ? [used, total] : null
}

/** 显存 (已用 MiB, 总量 MiB)：NVML → `nvidia-smi` → torch，三级兜底，都读不出给 null。 */
export async function vramPair(): Promise<[number, number] | null> {
  return nvmlPair() ?? (await smiPair()) ?? torchPair()
}

/** 逐卡遥测的**唯一出口**：NVML → `nvidia-smi` → unavailable。source 是明账。 */
export async function gpuReadings(): Promise<GpuReadings> {
  const smi = await smiReadings()
  if (smi && smi.devices.length) return smi
  return { source: 'unavailable', devices: [] }
}

// ---------------- CPU（差分口径） ----------------

const CPU_MIN_INTERVAL_MS = 200
let cpuLast: { times: [number, number]; stamp: number; util: number | null } | null = null

/** 两次累计计数的利用率（0-100，一位小数）：缺基线 / 计数没涨给 null。 */
export function cpuUtilBetween(prev: [number, number] | null, cur: [number, number] | null): number | null {
  if (prev === null || cur === null) return null
  const dIdle = cur[0] - prev[0]
  const dTotal = cur[1] - prev[1]
  if (dTotal <= 0) return null
  const util = (1 - dIdle / dTotal) * 100
  return pyRound(Math.max(0, Math.min(100, util)), 1)
}

/**
 * 平台累计计数 (idle, total)：用 `os.cpus()` 的 times 字段计算（Strata 同方案）。
 * 返回 [idle, total] 的毫秒数，用于计算利用率。
 */
export function cpuTimes(): [number, number] | null {
  const cpus = os.cpus()
  if (!cpus.length) return null
  let idle = 0
  let total = 0
  for (const cpu of cpus) {
    const t = cpu.times
    idle += t.idle
    total += t.user + t.nice + t.sys + t.idle + t.irq
  }
  return total > 0 ? [idle, total] : null
}

function cpuPayload(util: number | null): { util_pct: number | null; cores: number } | null {
  if (util === null) return null
  return { util_pct: util, cores: os.cpus().length }
}

/** CPU 一拍的读数；第一次（没基线）或读不出给 null。`now` 只为判据注入。 */
export function cpuSample(now?: number): { util_pct: number | null; cores: number } | null {
  const stamp = now ?? performance.now()
  const current = cpuTimes()
  if (current === null) return null
  if (cpuLast !== null && stamp - cpuLast.stamp < CPU_MIN_INTERVAL_MS) {
    return cpuPayload(cpuLast.util)
  }
  const util = cpuUtilBetween(cpuLast ? cpuLast.times : null, current)
  cpuLast = { times: current, stamp, util }
  return cpuPayload(util)
}

// ---------------- 进程（资源占用大户：GPU 显存 / 主机内存） ----------------

/** 一个进程的占用读数：主机内存工作集 + 显存（MiB）。读不出的那轴给 null。 */
export interface ProcUsage {
  pid: number
  name: string
  ram_mib: number | null
  gpu_mib: number | null
}

export interface ProcessPayload {
  /** 明账：两轴各自真读到了哪本。内存轴 = `tasklist` 工作集；显存轴 =
   *  `perf-counter`（Windows GPU Process Memory 计数器，WDDM 视图、图形进程也在内）
   *  或 `nvidia-smi`（compute-apps，只报 CUDA 计算进程，且部分驱动报 [N/A]）。 */
  ram_source: 'tasklist' | 'unavailable'
  gpu_source: 'perf-counter' | 'nvidia-smi' | 'unavailable'
  /** 按工作集降序的前 N 枚。 */
  ram_top: ProcUsage[]
  /** 按显存降序的前 N 枚。 */
  gpu_top: ProcUsage[]
}

/** CSV 行拆字段（认引号）：tasklist 的 Mem Usage 自带千分位逗号，裸 split 会切错。 */
export function csvFields(line: string): string[] {
  const out: string[] = []
  let cur = ''
  let quoted = false
  for (const ch of line) {
    if (ch === '"') { quoted = !quoted; continue }
    if (ch === ',' && !quoted) { out.push(cur); cur = ''; continue }
    cur += ch
  }
  out.push(cur)
  return out.map((field) => field.trim())
}

/** `tasklist /FO CSV /NH` 解析：`"Name","PID","Session","Session#","Mem Usage"`。
 *  Mem Usage 形如 `3,248 K`（千分位 + K）→ MiB 取整；坏行不凑数。 */
export function parseTasklistStdout(stdout: string): ProcUsage[] {
  const rows: ProcUsage[] = []
  for (const line of (stdout || '').split(/\r?\n/)) {
    if (!line.trim()) continue
    const fields = csvFields(line)
    if (fields.length < 5) continue
    const pid = Number(fields[1])
    if (!Number.isFinite(pid) || pid < 0) continue
    rows.push({ pid, name: fields[0], ram_mib: taskMemMib(fields[4]), gpu_mib: null })
  }
  return rows
}

/** `3,248 K` → MiB 取整；读不出 null（不拿 0 冒充）。 */
function taskMemMib(raw: string): number | null {
  const t = String(raw || '').replace(/,/g, '').replace(/\s*K\b/i, '').trim()
  if (!t) return null
  const kb = Number(t)
  if (!Number.isFinite(kb) || kb < 0) return null
  return pyRound(kb / 1024)
}

/** `nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits` 解析：
 *  `1234, 5678` → 每 PID 显存 MiB；同 PID 跨多卡求和。只含 CUDA 计算进程（Windows 图形
 *  进程走 WDDM，驱动不报这一本 —— 明账，不猜）。 */
export function parseComputeAppsStdout(stdout: string): Record<number, number> {
  const byPid: Record<number, number> = {}
  for (const line of (stdout || '').split(/\r?\n/)) {
    if (!line.trim()) continue
    const fields = csvFields(line)
    if (fields.length < 2) continue
    const pid = Number(fields[0])
    const mib = intOf(fields[1])
    if (!Number.isFinite(pid) || pid < 0 || mib === null) continue
    byPid[pid] = (byPid[pid] ?? 0) + mib
  }
  return byPid
}

/** Windows `GPU Process Memory(*)\Dedicated Usage` 性能计数器解析：每行 `pid <bytes>`
 *  （Dedicated = 卡上显存字节；同 PID 跨多卡求和）。这一本是 WDDM 视图 —— 图形进程
 *  也在内（nvidia-smi compute-apps 只报 CUDA 计算进程，且部分驱动报 [N/A]）。 */
export function parseGpuPerfStdout(stdout: string): Record<number, number> {
  const byPid: Record<number, number> = {}
  for (const line of (stdout || '').split(/\r?\n/)) {
    if (!line.trim()) continue
    // CookedValue 带小数（`19214336.00`）：小数腿收，字节口径不变。
    const m = /^\s*(\d+)\s+(\d+(?:\.\d+)?)\s*$/.exec(line)
    if (!m) continue
    const pid = Number(m[1])
    const bytes = Number(m[2])
    if (!Number.isFinite(pid) || pid < 0 || !Number.isFinite(bytes) || bytes < 0) continue
    byPid[pid] = (byPid[pid] ?? 0) + pyRound(bytes / MB)
  }
  return byPid
}

/** Windows 进程命令行账：`Get-CimInstance Win32_Process` 每进程一行 `pid <命令行>`。
 *  命令行可能为空（系统进程）：空行不收。 */
export function parseProcCmdlines(stdout: string): Record<number, string> {
  const out: Record<number, string> = {}
  for (const line of (stdout || '').split(/\r?\n/)) {
    if (!line.trim()) continue
    const m = /^\s*(\d+)\s+(\S[\s\S]*)$/.exec(line)
    if (!m) continue
    const pid = Number(m[1])
    if (!Number.isFinite(pid) || pid < 0) continue
    out[pid] = m[2]
  }
  return out
}

async function processCmdlines(): Promise<Record<number, string>> {
  if (process.platform !== 'win32') return {}
  try {
    const done = await execFileAsync('powershell.exe', ['-NoProfile', '-Command',
      'Get-CimInstance Win32_Process | ForEach-Object { "$($_.ProcessId) $($_.CommandLine)" }'], {
      timeout: 3000, windowsHide: true, maxBuffer: 4 * 1024 * 1024,
    })
    return parseProcCmdlines(String(done.stdout || ''))
  } catch {
    return {}
  }
}

/** 命令行认出 neolab 引擎：`-m neolab...`（宿主常驻 / CLI 常驻都走这条）才算；
 *  路径里带 "neolab" 不算（开着本仓库的编辑器 / shell 不是引擎）。
 *  认出标成 `neolab (<原 exe 名>)`；认不出原样返回。 */
export function neolabLabel(name: string, cmdline: string | undefined): string {
  if (cmdline === undefined || cmdline === '') return name
  if (!/(^|\s)-m\s+neolab(\b|$)/.test(cmdline)) return name
  return `neolab (${name})`
}

/** 显存轴：Windows 性能计数器（WDDM 视图、含图形进程）优先；读不到退
 *  nvidia-smi compute-apps（只 CUDA 计算进程）。两本都读不到给 null（空账，不猜）。 */
async function gpuProcessMib(): Promise<{ mib: Record<number, number>; source: 'perf-counter' | 'nvidia-smi' } | null> {
  if (process.platform === 'win32') {
    try {
      const script = "Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue | "
        + 'ForEach-Object CounterSamples | '
        + 'ForEach-Object { if ($_.InstanceName -match \'^pid_(\\d+)_\') { "$($Matches[1]) $($_.CookedValue)" } }'
      const done = await execFileAsync('powershell.exe', ['-NoProfile', '-Command', script], {
        timeout: 3000, windowsHide: true, maxBuffer: 256 * 1024,
      })
      const parsed = parseGpuPerfStdout(String(done.stdout || ''))
      if (Object.keys(parsed).length) return { mib: parsed, source: 'perf-counter' }
    } catch {
      /* 计数器读不到退 smi */
    }
  }
  const smi = findExecutable('nvidia-smi')
  if (smi === null) return null
  try {
    const done = await execFileAsync(smi, ['--query-compute-apps=pid,used_memory',
      '--format=csv,noheader,nounits'], { timeout: 2000, windowsHide: true, maxBuffer: 64 * 1024 })
    const parsed = parseComputeAppsStdout(String(done.stdout || ''))
    return Object.keys(parsed).length ? { mib: parsed, source: 'nvidia-smi' } : null
  } catch {
    return null
  }
}

/** 两本账合一（纯函数，判据直打）：ram_top 按工作集降序、gpu_top 按显存降序各取前 limit。
 *  GPU 轴名字回查 tasklist，查不到留空串；哪本账空哪轴空，不编。 */
export function assembleProcesses(tasklist: ProcUsage[], gpuMib: Record<number, number>, limit: number,
  ramSource: ProcessPayload['ram_source'], gpuSource: ProcessPayload['gpu_source']): ProcessPayload {
  const byPid = new Map(tasklist.map((proc) => [proc.pid, proc]))
  const gpuTop = Object.entries(gpuMib).map(([pidRaw, mib]) => {
    const pid = Number(pidRaw)
    return { pid, name: byPid.get(pid)?.name ?? '', ram_mib: byPid.get(pid)?.ram_mib ?? null, gpu_mib: mib }
  }).sort((a, b) => (b.gpu_mib ?? 0) - (a.gpu_mib ?? 0) || a.pid - b.pid).slice(0, limit)
  const ramTop = [...tasklist]
    .sort((a, b) => (b.ram_mib ?? 0) - (a.ram_mib ?? 0) || a.pid - b.pid)
    .slice(0, limit)
  return { ram_source: ramSource, gpu_source: gpuSource, ram_top: ramTop, gpu_top: gpuTop }
}

const PROC_TTL_MS = 3000
/** 两轴各只取前 3 枚（面板叠排不叠高：数量在 host 一处收口）。 */
const PROC_LIMIT = 3
let procCache: { at: number; payload: ProcessPayload } | null = null

/** `/studio/processes` 的响应体：3s 内复用上一发（两个子进程不必每拍都起）。
 *  非 Windows / 命令失败 = `unavailable` 空表，不编数。 */
export async function processesPayload(): Promise<ProcessPayload> {
  if (procCache !== null && Date.now() - procCache.at < PROC_TTL_MS) return procCache.payload
  const payload = await readProcesses()
  procCache = { at: Date.now(), payload }
  return payload
}

/** 判据缝：清掉 3s 复用缓存（测试换数据后不必等 TTL）。 */
export function resetProcessCache(): void {
  procCache = null
}

async function readProcesses(): Promise<ProcessPayload> {
  let tasklist: ProcUsage[] = []
  if (process.platform === 'win32') {
    try {
      const done = await execFileAsync('tasklist.exe', ['/FO', 'CSV', '/NH'], {
        timeout: 2000, windowsHide: true, maxBuffer: 4 * 1024 * 1024,
      })
      tasklist = parseTasklistStdout(String(done.stdout || ''))
    } catch {
      tasklist = []
    }
  }
  // 命令行认引擎：python.exe 跑着 `-m neolab...` 的标成 neolab (python.exe)。
  const cmdlines = await processCmdlines()
  for (const proc of tasklist) {
    proc.name = neolabLabel(proc.name, cmdlines[proc.pid])
  }
  const gpu = await gpuProcessMib()
  const positive: Record<number, number> = {}
  if (gpu !== null) {
    // 0 MiB = 有 GPU 上下文但没占显存：不上榜（榜是给「大户」的）。
    for (const [pidRaw, mib] of Object.entries(gpu.mib)) {
      if (mib > 0) positive[Number(pidRaw)] = mib
    }
  }
  const ramSource: ProcessPayload['ram_source'] = tasklist.length > 0 ? 'tasklist' : 'unavailable'
  const gpuSource: ProcessPayload['gpu_source'] = gpu === null ? 'unavailable' : gpu.source
  if (ramSource === 'unavailable' && gpuSource === 'unavailable') {
    return { ram_source: 'unavailable', gpu_source: 'unavailable', ram_top: [], gpu_top: [] }
  }
  return assembleProcesses(tasklist, positive, PROC_LIMIT, ramSource, gpuSource)
}

// ---------------- 响应体 ----------------

export interface MemoryPayload {
  ram_used_mb: number | null
  ram_total_mb: number | null
  vram_used_mb: number | null
  vram_total_mb: number | null
}

/** `/studio/memory` 的响应体：读不出就给 null，让前端把那一格收起。 */
export async function memoryPayload(): Promise<MemoryPayload> {
  const payload: MemoryPayload = {
    ram_used_mb: null, ram_total_mb: null,
    vram_used_mb: null, vram_total_mb: null,
  }
  const pair = memoryPair()
  if (pair !== null) {
    payload.ram_used_mb = pair[0]
    payload.ram_total_mb = pair[1]
  }
  const vram = await vramPair()
  if (vram !== null) {
    payload.vram_used_mb = vram[0]
    payload.vram_total_mb = vram[1]
  }
  return payload
}

export interface TelemetryPayload {
  source: string
  gpus: GpuReading[]
  cpu_util_pct: number | null
  cpu_cores: number | null
  ram_used_mb: number | null
  ram_total_mb: number | null
  vram_used_mb: number | null
  vram_total_mb: number | null
  disk_read_mbs: number | null
  disk_write_mbs: number | null
}

/** 磁盘速率（MB/s）：Windows 用 PowerShell 读 Win32_PerfRawData_PerfDisk_PhysicalDisk 累计计数器，
 *  采样两次算差值得到速率；读不出给 null。 */
let diskPrev: { read: number; write: number; at: number } | null = null
async function diskRates(): Promise<[number, number] | null> {
  if (process.platform !== 'win32') return null
  try {
    const script = 'Get-CimInstance Win32_PerfRawData_PerfDisk_PhysicalDisk -Filter "Name=\'_Total\'" | ForEach-Object { "$($_.DiskReadBytesPersec) $($_.DiskWriteBytesPersec)" }'
    const done = await execFileAsync('powershell.exe', ['-NoProfile', '-Command', script], {
      timeout: 2000,
      windowsHide: true,
      maxBuffer: 64 * 1024,
    })
    const line = String(done.stdout || '').trim()
    const m = /^(\d+)\s+(\d+)$/.exec(line)
    if (!m) return null
    const read = Number(m[1])
    const write = Number(m[2])
    if (!Number.isFinite(read) || !Number.isFinite(write)) return null
    const now = Date.now()
    // 第一次采样：存基线，返回 null（没差值算不出速率）。
    if (diskPrev === null) {
      diskPrev = { read, write, at: now }
      return null
    }
    // 算差值速率（MB/s）。
    const dt = (now - diskPrev.at) / 1000
    diskPrev = { read, write, at: now }
    if (dt <= 0) return null
    const readMbs = (read - diskPrev.read) / 1024 / 1024 / dt
    const writeMbs = (write - diskPrev.write) / 1024 / 1024 / dt
    // 计数器重置（负差值）：给 null。
    if (readMbs < 0 || writeMbs < 0) return null
    return [readMbs, writeMbs]
  } catch {
    return null
  }
}

/** `/studio/telemetry` 的响应体：逐卡读数 + 内存 / 显存 / 磁盘速率汇总。 */
export async function telemetryPayload(): Promise<TelemetryPayload> {
  const found = await gpuReadings()
  const payload: TelemetryPayload = {
    source: found.source, gpus: found.devices,
    cpu_util_pct: null, cpu_cores: null,
    ram_used_mb: null, ram_total_mb: null,
    vram_used_mb: null, vram_total_mb: null,
    disk_read_mbs: null, disk_write_mbs: null,
  }
  const cpu = cpuSample()
  if (cpu !== null) {
    payload.cpu_util_pct = cpu.util_pct
    payload.cpu_cores = cpu.cores
  }
  const pair = memoryPair()
  if (pair !== null) {
    payload.ram_used_mb = pair[0]
    payload.ram_total_mb = pair[1]
  }
  // 磁盘速率（Windows PowerShell；读不出给 null）。
  const disk = await diskRates()
  if (disk !== null) {
    payload.disk_read_mbs = disk[0]
    payload.disk_write_mbs = disk[1]
  }
  let used = 0
  let total = 0
  for (const device of found.devices) {
    if (device.mem_used_mb === null || device.mem_total_mb === null) {
      used = 0
      total = 0
      break
    }
    used += device.mem_used_mb
    total += device.mem_total_mb
  }
  if (total > 0) {
    payload.vram_used_mb = used
    payload.vram_total_mb = total
  } else {
    const fallback = torchPair()
    if (fallback !== null) {
      payload.vram_used_mb = fallback[0]
      payload.vram_total_mb = fallback[1]
    }
  }
  return payload
}