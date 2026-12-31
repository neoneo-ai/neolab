# Neo Studio user first-run simulation: take the packaged artifact (portable zip / NSIS installer /
# bare exe) and walk the real user path end to end:
#   extract / install -> launch -> main page ready -> first-run engine-env setup (click the UIA
#   button, poll the host) -> engine recovery (auto-retry; GAP noted + app restart if absent) ->
#   one image generation (with -ModelRoot) -> quit clean.
#
# Why simulate the user: A1 promises "install and generate". A build-machine pass only proves the
# package is well-formed, not that the user's path works. This script runs the user's path on the
# shipped artifact: fresh data root, no dev residue, UIA button presses (not API shortcuts for the
# human-facing steps), host port read from the shell handoff file.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\smoke_user_first_run.ps1 -Zip dist\NeoStudio-portable.zip
#   powershell -ExecutionPolicy Bypass -File scripts\smoke_user_first_run.ps1 -Exe dist\portable\NeoStudio.exe
#   powershell -ExecutionPolicy Bypass -File scripts\smoke_user_first_run.ps1 -Installer dist\Neo.Studio_0.1.0_x64-setup.exe -InstallDir C:\temp\user-sim-nsis
#
# -ModelRoot points at a model library with files; it is written to the simulated user's settings
# (equivalent to the user filling "model root" in Settings before first launch). Omit it to verify
# the flow without an image generation.
#
# Verdict: setup reaches installed + engine ready + (with -ModelRoot) one image succeeded + clean
# exit = PASS. Engine not auto-recovering after setup = PASS-with-GAP (the user must restart the
# app; the script restarts it and continues, noting the gap).

param(
    [string]$Zip = '',
    [string]$Exe = '',
    [string]$Installer = '',
    [string]$InstallDir = '',
    [string]$ModelRoot = '',
    [int]$SetupTimeoutSec = 900,
    [int]$ReadyTimeoutSec = 240,
    [int]$JobTimeoutSec = 420
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes

$root = Split-Path -Parent $PSScriptRoot
$fail = @()
$gap = $false

function Note([string]$msg) { Write-Host $msg -ForegroundColor Cyan }
function Fail([string]$msg) { $script:fail += $msg; Write-Host ("FAIL " + $msg) -ForegroundColor Red }

# ---- 1. artifact -> exe path ----------------------------------------------------------
$exePath = ''
if ($Zip) {
    $work = Join-Path $env:TEMP ('kilo\user-sim-' + (Get-Date -UFormat %s))
    New-Item -ItemType Directory -Force -Path $work | Out-Null
    Note "== extracting portable zip to $work"
    Expand-Archive -LiteralPath $Zip -DestinationPath $work -Force
    # Compress-Archive zips the directory itself, so the exe usually sits one level down
    # (work\portable\NeoStudio.exe). Locate it instead of assuming the layout.
    $found = Get-ChildItem -LiteralPath $work -Recurse -Filter 'NeoStudio.exe' -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if (-not $found) { Fail "zip extracted but no NeoStudio.exe under $work"; exit 1 }
    $exePath = $found.FullName
    Note ('  exe: ' + $exePath)
} elseif ($Installer) {
    if (-not $InstallDir) { $InstallDir = Join-Path $env:TEMP ('kilo\user-sim-nsis-' + (Get-Date -UFormat %s)) }
    Note "== silent NSIS install to $InstallDir"
    # /D= must be the LAST argument and unquoted (NSIS convention).
    & $Installer /S /D=$InstallDir
    # Observed on the 50MB bundle: the installer process can exit while file finalization is
    # still landing (a fixed sleep raced it once). Wait for the installed layout to settle
    # instead: exe + uninstaller + host entry all present.
    $deadline = (Get-Date).AddSeconds(120)
    $settled = $false
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 2
        $exeOk = Test-Path -LiteralPath (Join-Path $InstallDir 'NeoStudio.exe')
        $uninstOk = Test-Path -LiteralPath (Join-Path $InstallDir 'uninstall.exe')
        $hostOk = Test-Path -LiteralPath (Join-Path $InstallDir 'host\dist\host.js')
        if ($exeOk -and $uninstOk -and $hostOk) { $settled = $true; break }
    }
    if (-not $settled) { Fail 'NSIS install did not settle (exe / uninstaller / host.js missing)'; exit 1 }
    $exePath = Join-Path $InstallDir 'NeoStudio.exe'
    $uninst = Get-ChildItem -LiteralPath $InstallDir -Filter 'uninstall*.exe' -ErrorAction SilentlyContinue
    if (-not $uninst) { Fail 'NSIS install has no uninstaller' } else { Note ('  uninstaller: ' + $uninst.Name) }
} elseif ($Exe) {
    $exePath = if ([IO.Path]::IsPathRooted($Exe)) { $Exe } else { Join-Path $root $Exe }
    if (-not (Test-Path -LiteralPath $exePath)) { Fail "exe not found: $exePath"; exit 1 }
} else {
    Fail 'give one of -Zip / -Exe / -Installer'
    exit 1
}
$dataDir = Join-Path (Split-Path -Parent $exePath) 'data'

# ---- 2. seed the simulated user's settings (model root, optional) ---------------------
if ($ModelRoot) {
    $cfgDir = Join-Path $dataDir 'configs'
    New-Item -ItemType Directory -Force -Path $cfgDir | Out-Null
    $cfgPath = Join-Path $cfgDir 'studio_config.json'
    '{"model_root": "' + ($ModelRoot -replace '\\', '\\\\') + '"}' | Set-Content -LiteralPath $cfgPath -Encoding UTF8
    Note "== seeded settings model_root=$ModelRoot"
}

# ---- UIA helpers ----------------------------------------------------------------------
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
function Invoke-Button([int]$targetPid, [string]$name) {
    $btn = Get-Buttons $targetPid | Where-Object { $_.Current.Name -eq $name } | Select-Object -First 1
    if (-not $btn) { return $false }
    $pat = $null
    if (-not $btn.TryGetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern, [ref]$pat)) { return $false }
    [System.Windows.Automation.InvokePattern]$pat.Invoke()
    return $true
}
function Wait-MainPage([int]$targetPid, [int]$timeoutSec) {
    for ($i = 0; $i -lt $timeoutSec / 2; $i++) {
        Start-Sleep -Seconds 2
        $names = @(Get-Buttons $targetPid | ForEach-Object { $_.Current.Name })
        if ($names -contains '首页' -and $names -contains '×') { return $true }
    }
    return $false
}

# ---- 3. launch -------------------------------------------------------------------------
Note "== launch $exePath"
$proc = Start-Process -FilePath $exePath -PassThru
if (-not (Wait-MainPage $proc.Id 120)) {
    Fail 'main page not ready (handoff timeout / engine not starting)'
    Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
    exit 1
}
Note '== main page ready'

# ---- 4. handoff -> host port -----------------------------------------------------------
$handoffPath = Join-Path $dataDir 'run\desktop_handoff.json'
$port = 0
for ($i = 0; $i -lt 30 -and $port -eq 0; $i++) {
    Start-Sleep -Seconds 1
    if (Test-Path -LiteralPath $handoffPath) {
        $ho = Get-Content -LiteralPath $handoffPath -Raw -Encoding UTF8 | ConvertFrom-Json
        $port = [int]$ho.port
    }
}
if ($port -eq 0) { Fail 'handoff file has no port'; Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue; exit 1 }
Note ('== host port ' + $port)
$base = "http://127.0.0.1:$port"

# ---- 5. engine-env gate: click the setup button ----------------------------------------
Note '== engine environment: looking for the setup entry'
$setupClicked = $false
$alreadyInstalled = $false
for ($i = 0; $i -lt 15; $i++) {
    Start-Sleep -Seconds 2
    $names = @(Get-Buttons $proc.Id | ForEach-Object { $_.Current.Name })
    if ($names -contains '安装引擎环境') {
        if (Invoke-Button $proc.Id '安装引擎环境') { $setupClicked = $true; break }
    }
    try {
        $st = Invoke-RestMethod -Uri "$base/studio/engine-env" -TimeoutSec 10
        if ($st.state -eq 'installed') { $alreadyInstalled = $true; Note '== engine environment already installed (no setup button)'; break }
        if ($st.state -eq 'failed') { Fail ('engine environment failed: ' + $st.error.code); break }
    } catch { }
}
if (-not $setupClicked -and -not $alreadyInstalled) {
    Fail 'setup entry not found and environment not installed'
}

# ---- 6. wait for the setup terminal state ----------------------------------------------
if ($setupClicked) {
    Note '== setup running (polling engine-env)'
    $deadline = (Get-Date).AddSeconds($SetupTimeoutSec)
    $final = $null
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 10
        try {
            $st = Invoke-RestMethod -Uri "$base/studio/engine-env" -TimeoutSec 10
            if ($st.state -eq 'installed' -or $st.state -eq 'failed') { $final = $st; break }
        } catch { }
    }
    if ($null -eq $final) { Fail 'setup timed out' }
    elseif ($final.state -eq 'failed') { Fail ('setup failed: ' + $final.error.code + ' ' + $final.error.message) }
    else { Note '== setup installed' }
}

# ---- 7. engine recovery ----------------------------------------------------------------
function Wait-EngineReady([string]$urlBase, [int]$timeoutSec) {
    $deadline = (Get-Date).AddSeconds($timeoutSec)
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 5
        try {
            $s = Invoke-RestMethod -Uri "$urlBase/studio/startup/status" -TimeoutSec 10
            if ($s.state -eq 'ready') { return $true }
        } catch { }
    }
    return $false
}
Note '== engine recovery (waiting ready)'
$engineReady = Wait-EngineReady $base $ReadyTimeoutSec
if (-not $engineReady) {
    # engine-env installed but the engine stayed failed = build without the auto-retry wiring:
    # note the GAP, then walk the user's recovery path (restart the app) and continue.
    try {
        $st = Invoke-RestMethod -Uri "$base/studio/engine-env" -TimeoutSec 10
        if ($st.state -eq 'installed') {
            $gap = $true
            Note '== GAP: engine did not auto-recover after setup (user must restart the app or press the monitor restart)'
            Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
            Start-Sleep -Seconds 3
            $proc = Start-Process -FilePath $exePath -PassThru
            if (-not (Wait-MainPage $proc.Id 120)) { Fail 'main page not ready after restart'; exit 1 }
            for ($i = 0; $i -lt 30; $i++) {
                Start-Sleep -Seconds 1
                if (Test-Path -LiteralPath $handoffPath) {
                    $ho = Get-Content -LiteralPath $handoffPath -Raw -Encoding UTF8 | ConvertFrom-Json
                    $p2 = [int]$ho.port
                    if ($p2 -gt 0) { $port = $p2; $base = "http://127.0.0.1:$port"; break }
                }
            }
            Note ('== host port after restart ' + $port)
            $engineReady = Wait-EngineReady $base $ReadyTimeoutSec
        }
    } catch { }
}
if ($engineReady) { Note '== engine ready' } else { Fail 'engine not ready after the recovery path' }

# ---- 8. one image generation (optional, needs -ModelRoot) -------------------------------
if ($ModelRoot -and $engineReady) {
    Note '== generating one image (krea2 512x512 steps=4)'
    $body = @{ prompt = 'a small red fox walking through fresh snow, soft morning light'; family = 'krea2'; steps = 4; width = 512; height = 512 } | ConvertTo-Json
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($body)
    try {
        $job = Invoke-RestMethod -Uri "$base/engine/image/generate" -Method Post -Body $bytes -ContentType 'application/json; charset=utf-8' -TimeoutSec 60
        $jobId = [string]$job.id
        if (-not $jobId) {
            Fail 'image job submit returned no id'
        } else {
            $deadline = (Get-Date).AddSeconds($JobTimeoutSec)
            $done = $false
            while ((Get-Date) -lt $deadline -and -not $done) {
                Start-Sleep -Seconds 10
                try {
                    $j = Invoke-RestMethod -Uri "$base/engine/jobs/$jobId" -TimeoutSec 10
                    if ($j.status -eq 'succeeded' -or $j.status -eq 'failed' -or $j.status -eq 'cancelled') {
                        $done = $true
                        if ($j.status -eq 'succeeded') {
                            $arts = @($j.artifacts)
                            if ($arts.Count -gt 0 -and (Test-Path -LiteralPath $arts[0])) {
                                Note ('== image succeeded: ' + $arts[0])
                            } else {
                                Fail 'job succeeded but the artifact is missing on disk'
                            }
                        } else {
                            Fail ('image job ' + $j.status)
                        }
                    }
                } catch { }
            }
            if (-not $done) { Fail 'image job timed out' }
        }
    } catch {
        Fail ('image submit failed: ' + $_.Exception.Message)
    }
}

# ---- 9. quit clean ----------------------------------------------------------------------
Note '== quit via ×'
$quitOk = $false
for ($i = 0; $i -lt 10 -and -not $quitOk) {
    Start-Sleep -Seconds 2
    $quitOk = Invoke-Button $proc.Id '×'
}
$exited = $false
for ($i = 0; $i -lt 20; $i++) {
    Start-Sleep -Seconds 1
    if (-not (Get-Process -Id $proc.Id -ErrorAction SilentlyContinue)) { $exited = $true; break }
}
$leftover = (Get-CimInstance Win32_Process -Filter "Name like '%node%'" |
    Where-Object { $_.CommandLine -like '*host.js*' -and $_.CommandLine -notlike '*--no-handoff*' } |
    Measure-Object).Count
if (-not $quitOk) { Fail '× button not invocable' }
if (-not $exited) { Fail 'process did not exit after ×' }
if ($leftover -ne 0) { Fail ("leftover host processes: $leftover") }

if ($fail.Count -gt 0) {
    foreach ($item in $fail) { Write-Host ("FAIL $item") -ForegroundColor Red }
    exit 1
}
if ($gap) {
    Write-Host '== PASS (with GAP noted): user flow complete; engine auto-recovery after setup missing in this build' -ForegroundColor Yellow
} else {
    Write-Host '== PASS: user first-run flow complete (setup -> engine recovery -> image -> clean exit)' -ForegroundColor Green
}
exit 0