# dev-web.ps1 —— 手动拉起 Web 端做测试（serve / dev / smoke / stop）
#
# 用法（仓库根或任意目录都能跑，脚本自己找根）：
#   pwsh -File scripts\dev-web.ps1                 # 构建前端 + 起服务（回环）→ http://127.0.0.1:8765/
#   pwsh -File scripts\dev-web.ps1 -Dev            # 服务 + vite 热更新 → http://127.0.0.1:5173/
#   pwsh -File scripts\dev-web.ps1 -Listen lan     # 局域网监听（手机配对二维码）
#   pwsh -File scripts\dev-web.ps1 -Smoke          # 三条冒烟全跑（web / m9 / pair）
#   pwsh -File scripts\dev-web.ps1 -Stop           # 收服务与 vite（含端口顺延的孤儿）
#
# 约定：
#   - 服务 = node host/dist/host.js（阶段 2 起后端是 Node 宿主）：自己拉引擎子进程、
#     自己托管 web/dist；端口被占会顺延 —— 脚本从服务日志里读「实际端口」。
#   - 日志与状态落 data/logs、data/run（gitignore 内），不往仓库根丢临时文件。
#   - 回环直连不需要 token；要给手机/局域网用就 -Listen lan，脚本把 direct_url 打出来。
#   - -Stop 认的是**端口**：8765..8770 与 5173 上还在听的进程一并收掉（要清端口顺延留下的孤儿）。
#     手动起的宿主占着这些端口也会被一起收走——不想被收就换 -Port 起脚本。
#   - -Dev / -Smoke / -Stop 是 -Mode 的别名开关，开关优先；-Mode 走位置参数（`dev-web.ps1 dev` 同效）。

param(
  [ValidateSet("serve", "dev", "smoke", "stop")] [string]$Mode = "serve",
  [int]$Port = 8765,
  [ValidateSet("loopback", "lan")] [string]$Listen = "loopback",
  [switch]$NoBuild,
  [switch]$Open,
  # 头部注释与 README 认的三发别名必须显式存在：PowerShell 的 -File 会把认不出的 `-Xxx`
  # 当位置参数丢给 $Mode，`-Stop` 因此会静默跑成 serve（默认值）——静默起服务比报错更难查。
  [switch]$Dev,
  [switch]$Smoke,
  [switch]$Stop
)

$ErrorActionPreference = "Stop"
# 开关优先：-Dev / -Smoke / -Stop 改模式（与显式 -Mode 同时给时以开关为准）
if ($Dev) { $Mode = "dev" }
if ($Smoke) { $Mode = "smoke" }
if ($Stop) { $Mode = "stop" }
$Root = Split-Path -Parent $PSScriptRoot
# Node 运行时解析：NEO_STUDIO_NODE > <安装目录>\runtime\node.exe（dev 安装目录 = studio\，
# 与桌面壳 resolve_node 同一探测位；随包形态 = exe 旁 runtime\）> PATH 上的 node
$InstallNode = Join-Path $Root "runtime\node.exe"
$Node = if ($env:NEO_STUDIO_NODE) { $env:NEO_STUDIO_NODE } elseif (Test-Path -LiteralPath $InstallNode) { $InstallNode } else { "node" }
# 冒烟脚本仍是 Python（纯 HTTP 判据）：解释器解析链不变
$RepoVenvPy = Join-Path (Split-Path -Parent $Root) ".venv\Scripts\python.exe"
$Py = if ($env:NEO_STUDIO_PYTHON) { $env:NEO_STUDIO_PYTHON } elseif (Test-Path -LiteralPath $RepoVenvPy) { $RepoVenvPy } else { "python" }
$LogsDir = Join-Path $Root "data\logs"
$RunDir = Join-Path $Root "data\run"
$State = Join-Path $RunDir "dev-web.json"
$SvcOut = Join-Path $LogsDir "dev-web.svc.out.log"
$SvcErr = Join-Path $LogsDir "dev-web.svc.err.log"
$ViteOut = Join-Path $LogsDir "dev-web.vite.out.log"
$ViteErr = Join-Path $LogsDir "dev-web.vite.err.log"

function Note($msg) { Write-Host "[dev-web] $msg" }
function Say-Fail($msg) { Write-Host "[dev-web] $msg" -ForegroundColor Yellow }

function Load-State {
  if (Test-Path -LiteralPath $State) {
    try { return Get-Content -LiteralPath $State -Raw | ConvertFrom-Json } catch { }
  }
  return [pscustomobject]@{ svc = 0; vite = 0; port = 0 }
}

function Save-State($st) {
  New-Item -ItemType Directory -Force -Path $RunDir | Out-Null
  $st | ConvertTo-Json -Compress | Set-Content -LiteralPath $State -Encoding utf8
}

function Listener-Pid([int]$port) {
  (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue |
    Select-Object -ExpandProperty OwningProcess -Unique)
}

function Stop-Pid([int]$proc_id) {
  if ($proc_id -gt 0) {
    $p = Get-Process -Id $proc_id -ErrorAction SilentlyContinue
    if ($p) {
      Stop-Process -Id $proc_id -Force -ErrorAction SilentlyContinue
      Note("已收 PID $proc_id（$($p.ProcessName)）")
    }
  }
}

function Stop-All {
  $st = Load-State
  Stop-Pid $st.vite
  Stop-Pid $st.svc
  # 端口顺延与孤儿：把 8765..8770 与 5173 上还在听的进程一并收掉
  $ports = @($Port) + [int[]]($Port..($Port + 5)) + 5173
  foreach ($p in $ports) {
    foreach ($own in (Listener-Pid $p)) { Stop-Pid $own }
  }
  if (Test-Path -LiteralPath $State) { Remove-Item -LiteralPath $State -Force }
  Note("收摊完毕：$Port..$($Port+5) 与 5173 已无监听")
}


function Build-Web {
  if ($NoBuild) { Note("-NoBuild：跳过前端与宿主构建（用现成产物）"); return }
  Note("前端构建（npm --prefix web run build）…")
  # --prefix 相对 CWD 解析：不钉 $Root 的话，从仓库根跑这一发会找仓库根的 web/package.json（ENOENT）
  & npm --prefix (Join-Path $Root "web") run build
  if ($LASTEXITCODE -ne 0) { throw "前端构建失败（exit $LASTEXITCODE）" }
  Note("宿主构建（npm --prefix host run build → host/dist/host.js）…")
  if (-not (Test-Path -LiteralPath (Join-Path $Root "host\node_modules"))) {
    throw "host/node_modules 不在：先在 host/ 里跑一次 npm install"
  }
  & npm --prefix (Join-Path $Root "host") run build
  if ($LASTEXITCODE -ne 0) { throw "宿主构建失败（exit $LASTEXITCODE）" }
}

function Start-Service {
  New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null
  $HostDir = Join-Path $Root "host"
  $Entry = Join-Path $HostDir "dist\host.js"
  if (-not (Test-Path -LiteralPath $Entry)) { throw "宿主产物不在：$Entry（先跑构建，别用 -NoBuild）" }
  Remove-Item -LiteralPath $SvcOut, $SvcErr -Force -ErrorAction SilentlyContinue
  Note("起服务：$Node dist\host.js --port $Port --listen $Listen（引擎子进程后台起，首启约 10–30s）")
  $svc = Start-Process $Node -ArgumentList @($Entry, '--port', "$Port", '--listen', $Listen) `
    -WorkingDirectory $HostDir -RedirectStandardOutput $SvcOut -RedirectStandardError $SvcErr `
    -WindowStyle Hidden -PassThru

  # 端口被占时宿主顺延：从它打印的 [neo-studio] http://host:port/ 那行读实际端口
  $actual = 0
  for ($i = 0; $i -lt 120; $i++) {
    Start-Sleep -Seconds 1
    $line = Select-String -Path $SvcOut -Pattern 'http://[0-9a-zA-Z\.\:]+:(\d+)/' -ErrorAction SilentlyContinue |
      Select-Object -Last 1
    if ($line) { $actual = [int]$line.Matches[0].Groups[1].Value; break }
    if ($svc.HasExited) { break }
  }
  if ($actual -le 0) {
    Say-Fail("服务没起来，stderr 尾部：")
    Get-Content -LiteralPath $SvcErr -Tail 12 -ErrorAction SilentlyContinue | ForEach-Object { Write-Host "  $_" }
    throw "服务未就绪（看 $SvcErr）"
  }
  if ($actual -ne $Port) { Say-Fail("端口 $Port 被占，宿主顺延到 $actual") }

  # 就绪探针：/studio/info 通了才算起稳（引擎装不起来服务照起，/engine/* 显式 503）
  $ok = $false
  for ($i = 0; $i -lt 30; $i++) {
    try { Invoke-RestMethod -Uri "http://127.0.0.1:$actual/studio/info" -TimeoutSec 3 | Out-Null; $ok = $true; break }
    catch { Start-Sleep -Seconds 1 }
  }
  if (-not $ok) { Say-Fail("/studio/info 探针 30s 未通——多半在装引擎，继续看日志") }

  $st = Load-State; $st.svc = $svc.Id; $st.port = $actual; Save-State $st
  Note("服务就绪：pid=$($svc.Id) port=$actual")
  return $actual
}

function Show-Urls([int]$port) {
  $pair = $null
  try { $pair = Invoke-RestMethod -Uri "http://127.0.0.1:$port/studio/pair" -TimeoutSec 5 } catch { }
  Write-Host ""
  Write-Host "  本机直连  http://127.0.0.1:$port/   （回环放行，不需要 token）" -ForegroundColor Green
  Write-Host "  词库页    http://127.0.0.1:$port/#/prompts"
  Write-Host "  素材库    http://127.0.0.1:$port/#/assets"
  if ($pair) {
    Write-Host "  握手直链  $($pair.direct_url)"
    if ($pair.listen -eq 'lan') {
      Write-Host "  局域网    http://$($pair.lan_ip):$port/  ·  配对页 $($pair.pair_base)（手机扫码，一次性 token）" -ForegroundColor Cyan
    } else {
      Write-Host "  局域网未开：要手机扫码就加 -Listen lan"
    }
  }
  Write-Host ""
  if ($Open) { Start-Process "http://127.0.0.1:$port/" }
}

function Start-Vite {
  New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null
  Remove-Item -LiteralPath $ViteOut, $ViteErr -Force -ErrorAction SilentlyContinue
  Note("起 vite 热更新（npm --prefix web run dev → 127.0.0.1:5173；/engine 与 /studio 代理到 $Port）")
  $vite = Start-Process npm.cmd -ArgumentList '--prefix', 'web', 'run', 'dev' `
    -WorkingDirectory $Root -RedirectStandardOutput $ViteOut -RedirectStandardError $ViteErr `
    -WindowStyle Hidden -PassThru
  for ($i = 0; $i -lt 40; $i++) {
    Start-Sleep -Seconds 1
    if (Listener-Pid 5173) {
      $st = Load-State; $st.vite = $vite.Id; Save-State $st
      Write-Host ""
      Write-Host "  热更新页  http://127.0.0.1:5173/   （改 web/src 即时生效）" -ForegroundColor Green
      Write-Host ""
      return
    }
    if ($vite.HasExited) { break }
  }
  Say-Fail("vite 没起来，stderr 尾部：")
  Get-Content -LiteralPath $ViteErr -Tail 12 -ErrorAction SilentlyContinue | ForEach-Object { Write-Host "  $_" }
  throw "vite 未就绪（看 $ViteErr）"
}

function Run-Smoke([int]$port) {
  $base = "http://127.0.0.1:$port"
  Note("smoke_web.py …"); & $Py (Join-Path $Root "scripts\smoke_web.py") $base
  $w = $LASTEXITCODE
  Note("smoke_m9.py（要 GPU 的出图判据自动跳过，手动端到端加 --gpu）…")
  & $Py (Join-Path $Root "scripts\smoke_m9.py") $base
  $m = $LASTEXITCODE
  Note("smoke_pair.py（判据要局域网监听，服务跑 loopback 时必红）…")
  & $Py (Join-Path $Root "scripts\smoke_pair.py") $base
  $p = $LASTEXITCODE
  Write-Host ""
  Note("冒烟退出码：web=$w m9=$m pair=$p（pair 非 0 多半是服务在 loopback，加 -Listen lan 重跑）")
}

# ---- 模式分发 ----
switch ($Mode) {
  "stop" { Stop-All; break }
  "serve" {
    Build-Web
    $actual = Start-Service
    Show-Urls $actual
    Note("日志：$SvcOut / $SvcErr ；收摊：pwsh -File scripts\dev-web.ps1 -Stop")
    break
  }
  "dev" {
    Build-Web
    $actual = Start-Service
    Start-Vite
    Show-Urls $actual
    Note("日志：$SvcOut / $SvcErr / $ViteOut ；收摊：pwsh -File scripts\dev-web.ps1 -Stop")
    break
  }
  "smoke" {
    $st = Load-State
    $actual = if ($st.port -gt 0 -and (Listener-Pid $st.port)) { $st.port } else { Start-Service }
    Run-Smoke $actual
    break
  }
}

