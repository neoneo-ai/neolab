# Neo Studio 桌面壳真机冒烟：起便携 exe → 等主页面就绪 → 用 WebView2 的 UIA 树点自绘标题栏钮 → 判进程退出。
#
# 为什么走 UIA：顶栏那四个钮（— □ ⛶ ×）是自绘的，不在原生窗口里，只能从 WebView2 暴露的
# UIA 树按名字取（'—' '□' '⛶' '×'）。主页面由引擎 sidecar 从 http://127.0.0.1:<port>/ 提供，
# 属 tauri 的 remote 来源 —— 壳命令的 ACL 只在这条路径上强制（dev 跑 devUrl 属 local 会跳过），
# 所以「Command quit not allowed by ACL」这类问题只有这里能测出来。
#
# 用法：
#   pwsh -File scripts\smoke_desktop_quit.ps1
#   pwsh -File scripts\smoke_desktop_quit.ps1 -Exe desktop\src-tauri\target\release\NeoStudio.exe -Button '×'
#
# 判据：点 × 后进程在 -ExitTimeoutSec 内退出 = quit 通过 ACL；不退出行 FAIL 并落 tauri.log 尾部。

param(
    [string]$Exe = 'dist\portable\NeoStudio.exe',
    [string]$Button = '×',
    [int]$ReadyTimeoutSec = 120,
    [int]$ExitTimeoutSec = 20
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes

$root = Split-Path -Parent $PSScriptRoot
$exePath = if ([IO.Path]::IsPathRooted($Exe)) { $Exe } else { Join-Path $root $Exe }
if (-not (Test-Path -LiteralPath $exePath)) { throw "未找到 exe：$exePath" }
$dataDir = Join-Path (Split-Path -Parent $exePath) 'data'

function Find-Window([int]$targetPid) {
    $rootEl = [System.Windows.Automation.AutomationElement]::RootElement
    return $rootEl.FindAll(
        [System.Windows.Automation.TreeScope]::Children,
        [System.Windows.Automation.Condition]::TrueCondition
    ) | Where-Object { $_.Current.ProcessId -eq $targetPid -and $_.Current.Name -eq 'Neo Studio' } |
        Select-Object -First 1
}

function Get-Buttons([int]$targetPid) {
    $w = Find-Window $targetPid
    if (-not $w) { return @() }
    $cond = New-Object System.Windows.Automation.PropertyCondition(
        [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
        [System.Windows.Automation.ControlType]::Button
    )
    return @($w.FindAll([System.Windows.Automation.TreeScope]::Descendants, $cond))
}

Write-Host "== 启动 $exePath" -ForegroundColor Cyan
$proc = Start-Process -FilePath $exePath -PassThru

# 主页面就绪 = 顶栏出现（'首页' 是导航钮，启动页没有）
$ready = $false
$names = @()
for ($i = 0; $i -lt $ReadyTimeoutSec / 2; $i++) {
    Start-Sleep -Seconds 2
    $names = @(Get-Buttons $proc.Id | ForEach-Object { $_.Current.Name })
    if ($names -contains '首页' -and $names -contains $Button) { $ready = $true; break }
}
Write-Host ("主页面就绪=" + $ready + "  钮=" + ($names -join ' / '))
if (-not $ready) {
    Write-Host 'FAIL 主页面未就绪（引擎没起来 / 握手超时 / 停在启动页）' -ForegroundColor Red
    Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
    exit 1
}

$close = Get-Buttons $proc.Id | Where-Object { $_.Current.Name -eq $Button } | Select-Object -First 1
$pat = $null
if (-not $close.TryGetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern, [ref]$pat)) {
    Write-Host "FAIL '$Button' 不支持 InvokePattern" -ForegroundColor Red
    Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
    exit 1
}
[System.Windows.Automation.InvokePattern]$pat.Invoke()
Write-Host "已 Invoke '$Button'"

$exited = $false
for ($i = 0; $i -lt $ExitTimeoutSec; $i++) {
    Start-Sleep -Seconds 1
    if (-not (Get-Process -Id $proc.Id -ErrorAction SilentlyContinue)) { $exited = $true; break }
}

$log = Join-Path $dataDir 'logs\tauri.log'
if (Test-Path -LiteralPath $log) {
    Write-Host '-- tauri.log 尾部 -'
    Get-Content -LiteralPath $log -Tail 8 | ForEach-Object { Write-Host $_ }
}
$leftover = (Get-CimInstance Win32_Process -Filter "Name like '%python%'" |
    Where-Object { $_.CommandLine -like '*neostudio.launcher*' -and $_.CommandLine -notlike '*--no-handoff*' } |
    Measure-Object).Count
Write-Host ("残留 launcher=" + $leftover)

if ($exited -and $leftover -eq 0) {
    Write-Host "== PASS：'$Button' 走通壳命令，进程与 sidecar 全收干净" -ForegroundColor Green
    exit 0
}
Write-Host ("FAIL：进程已退出=" + $exited + " 残留 launcher=" + $leftover) -ForegroundColor Red
exit 1
