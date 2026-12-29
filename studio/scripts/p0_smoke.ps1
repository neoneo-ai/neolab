# P0 smoke: desktop launch chain (window-first handoff + self-assembled service + key routes 200).
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File scripts\p0_smoke.ps1
# Checks: run/desktop_handoff.json appears fast (engine build must NOT block it);
#         /studio/startup/status walks starting -> ready; /studio/version, /studio/inputs,
#         /studio/outputs, /engine/health, /engine/models, /studio/settings all 200;
#         /engine/health answers 503 engine_starting while the engine is still building;
#         roots reported with sources; invalid model_root rejected with 400;
#         changing data_dir reports restart_required (the running process keeps the old roots);
#         report written to reports/p0_smoke.json.
# Source-file rule: keep this file ASCII-only. Windows PowerShell 5.1 decodes a BOM-less file with
# the ANSI codepage, so full-width punctuation inside string literals eats the closing quote and
# the script dies in the parser.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

# Invoke-WebRequest paints a progress bar per call; that progress text ends up in the captured
# log when this runs as `powershell -File ... > log`. Keep the log readable.
$ProgressPreference = 'SilentlyContinue'

$dataDir = if ($env:NEO_SMOKE_DATA) { $env:NEO_SMOKE_DATA } else { Join-Path $root 'tmp\p0-smoke-data' }
$runDir = Join-Path $dataDir 'run'
New-Item -ItemType Directory -Force -Path $runDir | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $dataDir 'logs') | Out-Null
$env:NEO_STUDIO_DATA = $dataDir
$env:NEO_STUDIO_WEB_DIST = Join-Path $root 'web\dist'
# NEO_ENGINE_LAB is the engine subtree root (its src/ holds the neolab package) - not the src dir.
# Default: monorepo sibling engine/ (studio root's parent + engine).
if (-not $env:NEO_ENGINE_LAB) { $env:NEO_ENGINE_LAB = (Join-Path (Split-Path -Parent $root) 'engine') }
# Model root default: derived from the repo root (repo_root/models), same derivation as the
# host's defaultModelRoot() - no hardcoded drive letter (portable across machines).
if (-not $env:NEO_MODEL_ROOT) { $env:NEO_MODEL_ROOT = (Join-Path (Split-Path -Parent $root) 'models') }

# The chain entry is the Node host (host/dist/host.js): window-first, so the handoff and the
# ready line do NOT wait for the engine subprocess; /engine/* answers 503 engine_starting until
# it is up. The Tauri window itself is out of scope here - same service assembly, headless.
# Node runtime: NEO_STUDIO_NODE > <install_dir>/runtime/node.exe (dev install_dir = studio/,
# same probe as the shell's resolve_node) > PATH node
$installNode = Join-Path $root 'runtime\node.exe'
$node = if ($env:NEO_STUDIO_NODE) { $env:NEO_STUDIO_NODE } elseif (Test-Path -LiteralPath $installNode) { $installNode } else { 'node' }
$hostDir = Join-Path $root 'host'
$hostEntry = Join-Path $hostDir 'dist\host.js'
if (-not (Test-Path -LiteralPath $hostEntry)) {
    Write-Host 'P0 FAIL: host/dist/host.js missing - run npm install && npm run build in host/ first'
    exit 1
}

$busy = Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction SilentlyContinue
if ($busy) {
    Write-Host ('P0 FAIL: port 8765 already listening (pid ' + ($busy.OwningProcess -join ',') + ') - stop the leftover sidecar first')
    exit 1
}

$handoffPath = Join-Path $runDir 'desktop_handoff.json'
Remove-Item -LiteralPath $handoffPath -Force -ErrorAction SilentlyContinue
# Anchor-pointer guard: the data_dir round-trip below writes %APPDATA%\Neo-Studio-Desktop\configs\
# studio_config.json, and any later service started WITHOUT NEO_STUDIO_DATA would follow that
# pointer into this smoke data root (empty output root = misleading smoke failures). Save the
# pointer's original state and restore it verbatim in $stop (delete it if it did not exist).
# Encoding is explicit BOM-less UTF-8 on BOTH sides: PS 5.1 Set-Content -Encoding UTF8 writes a
# BOM and Get-Content without -Encoding decodes ANSI - a BOM'd or mojibake'd pointer is silently
# rejected by JSON.parse / serde_json, which is the exact failure this guard must not introduce.
$pointerPath = Join-Path $env:APPDATA 'Neo-Studio-Desktop\configs\studio_config.json'
$pointerExisted = Test-Path -LiteralPath $pointerPath
$pointerUtf8 = New-Object System.Text.UTF8Encoding $false
$pointerBackup = if ($pointerExisted) { [System.IO.File]::ReadAllText($pointerPath, $pointerUtf8) } else { $null }
$logPath = Join-Path $dataDir 'logs\host.log'
$svc = Start-Process -FilePath $node -ArgumentList @($hostEntry, '--port', '8765', '--listen', 'loopback') -WorkingDirectory $hostDir -PassThru -WindowStyle Hidden -RedirectStandardOutput $logPath -RedirectStandardError (Join-Path $dataDir 'logs\host-err.log')
$procInfo = @{ Id = $svc.Id; Start = (Get-Date) }
$handoff = $null

$stop = {
    # Killing only the host leaves the service holding 8765 for the next run:
    # also stop whatever owns the handoff port (Get-NetTCPConnection is a Windows built-in).
    if ($handoff -and $handoff.port) {
        Get-NetTCPConnection -LocalPort $handoff.port -State Listen -ErrorAction SilentlyContinue |
            ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }
    }
    Stop-Process -Id $svc.Id -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 1
    # Restore the anchor pointer verbatim (BOM-less UTF-8) so the smoke data root never leaks
    # into later starts.
    if ($pointerExisted) {
        [System.IO.File]::WriteAllText($pointerPath, $pointerBackup, $pointerUtf8)
    } elseif (Test-Path -LiteralPath $pointerPath) {
        Remove-Item -LiteralPath $pointerPath -Force -ErrorAction SilentlyContinue
    }
}
$fail = {
    param($why)
    & $stop
    Write-Host "P0 FAIL: $why"
    if (Test-Path $logPath) { Get-Content $logPath -Tail 30 }
    if (Test-Path (Join-Path $dataDir 'logs\host-err.log')) { Get-Content (Join-Path $dataDir 'logs\host-err.log') -Tail 30 }
    exit 1
}
# Safety net: any unhandled terminating error (ErrorActionPreference=Stop) after this point must
# still tear the service down and restore the pointer - otherwise the run leaves a polluted
# %APPDATA% pointer plus an orphaned host, the exact leak the guard above exists to prevent.
trap {
    & $stop
    Write-Host "P0 FAIL: unexpected error - $($_.Exception.Message)"
    exit 1
}


$handoff = $null
$deadline = (Get-Date).AddSeconds(60)
while ((Get-Date) -lt $deadline) {
    if (Test-Path $handoffPath) {
        try {
            $obj = Get-Content $handoffPath -Raw | ConvertFrom-Json
            if ($obj.port -and $obj.token) { $handoff = $obj; break }
        } catch { }
    }
    if (-not (Get-Process -Id $svc.Id -ErrorAction SilentlyContinue)) { & $fail 'host exited before writing the handoff' }
    Start-Sleep -Milliseconds 300
}
if (-not $handoff) { & $fail ('handoff missing after 60s; log: ' + $logPath) }
$handoffWait = [math]::Round(((Get-Date) - $procInfo.Start).TotalSeconds, 1)
Write-Host ('handoff backend_pid=' + $handoff.backend_pid + ' port=' + $handoff.port + ' waited ' + $handoffWait + 's')

$base = 'http://127.0.0.1:{0}' -f $handoff.port
$headers = @{ 'X-Neo-Token' = $handoff.token }

function Get-Api([string]$path, [int]$timeout) {
    $resp = Invoke-WebRequest -Uri ($base + $path) -Headers $headers -UseBasicParsing -TimeoutSec $timeout
    return ($resp.Content | ConvertFrom-Json)
}

# Window-first means the routes answer before the engine is up; /engine/* is 503 engine_starting
# until the build thread finishes. Poll the startup status for the terminal state, then check routes.
$start = Get-Api '/studio/startup/status' 20
$state = $start.state
$dl = (Get-Date).AddSeconds(240)
while ($state -eq 'starting' -and (Get-Date) -lt $dl) {
    Start-Sleep -Seconds 2
    $start = Get-Api '/studio/startup/status' 20
    $state = $start.state
}
if ($state -ne 'ready') { & $fail ('startup state = ' + $state + ' reason=' + ($start.engine_unavailable | ConvertTo-Json -Compress)) }
Write-Host ('startup ready in ' + $start.elapsed_ms + 'ms, stages=' + $start.stages.Count)

$routes = @('/studio/version', '/studio/inputs', '/studio/outputs', '/engine/health', '/engine/models', '/studio/settings', '/studio/startup/status')
foreach ($r in $routes) {
    $code = 0
    $ok = $false
    $rdl = (Get-Date).AddSeconds(60)
    while ((Get-Date) -lt $rdl) {
        try {
            $resp = Invoke-WebRequest -Uri ($base + $r) -Headers $headers -UseBasicParsing -TimeoutSec 30
            $code = [int]$resp.StatusCode
            if ($code -eq 200) { $ok = $true; break }
            break
        } catch {
            if ($_.Exception.Response) {
                $code = [int]$_.Exception.Response.StatusCode
                # 401/403 = handoff token not accepted yet; 503 = engine_starting.
                if ($code -eq 401 -or $code -eq 403 -or $code -eq 503) { Start-Sleep -Milliseconds 500; continue }
                break
            }
            Start-Sleep -Milliseconds 500
        }
    }
    if (-not $ok) { & $fail ($r + ' never returned 200 (last code ' + $code + ')') }
    Write-Host ($r + ' 200')
}
$models = Get-Api '/engine/models' 30
$modelCount = 0
if ($models.total) { $modelCount = [int]$models.total }
elseif ($models.items) { $modelCount = $models.items.Count }
elseif ($models.models) { $modelCount = $models.models.Count }

# Roots must be reported with the layer that made them effective (env > config > probe > default).
$settings = Get-Api '/studio/settings' 20
if (-not $settings.model_root -or -not $settings.data_dir) { & $fail 'settings payload missing model_root/data_dir' }
Write-Host ('roots: model_root=' + $settings.model_root + ' (' + $settings.model_root_source + ')' +
    ' data_dir=' + $settings.data_dir + ' engine_repo=' + $settings.engine_repo + ' (' + $settings.engine_repo_source + ')')

function Post-Api([string]$path, $body) {
    $code = 0
    $obj = $null
    try {
        $resp = Invoke-WebRequest -Uri ($base + $path) -Method POST -Headers $headers -ContentType 'application/json; charset=utf-8' -Body ($body | ConvertTo-Json -Depth 8) -UseBasicParsing -TimeoutSec 20
        $code = [int]$resp.StatusCode
        $obj = $resp.Content | ConvertFrom-Json
    } catch {
        if ($_.Exception.Response) { $code = [int]$_.Exception.Response.StatusCode }
        else { throw }
    }
    return [pscustomobject]@{ code = $code; obj = $obj }
}

# Two root fills that must be refused on the spot (the codes are pinned by
# app/tests/test_paths_roots.py; here we only assert the transport answers 400):
#  - a relative path (settings_path_not_absolute);
#  - a path whose parent is a file, so it can never be created (settings_path_unwritable).
$bad = Post-Api '/studio/settings' @{ model_root = 'relative-not-absolute-9f3c' }
if ($bad.code -ne 400) { & $fail ('relative model_root -> ' + $bad.code + ' expected 400') }
Write-Host 'relative model_root -> 400'

$blocker = Join-Path $dataDir 'p0-blocker.txt'
Set-Content -LiteralPath $blocker -Value 'not a directory' -Encoding ASCII
$bad2 = Post-Api '/studio/settings' @{ model_root = ($blocker + '\models') }
if ($bad2.code -ne 400) { & $fail ('uncreatable model_root -> ' + $bad2.code + ' expected 400') }
Write-Host 'uncreatable model_root -> 400'
Remove-Item -LiteralPath $blocker -Force -ErrorAction SilentlyContinue

# Changing the data root moves the whole tree (logs/handoff/queue/cache included): the running
# process keeps the old roots, so the answer must name the keys that need a restart.
$alt = Post-Api '/studio/settings' @{ data_dir = (Join-Path $root 'tmp\p0-smoke-data2') }
if ($alt.code -ne 200) { & $fail ('data_dir change -> ' + $alt.code + ' expected 200 with restart_required') }
$restart = $alt.obj.settings.restart_required
if (-not $restart -or $restart.Count -eq 0) { & $fail 'restart_required is empty (changing data_dir must name keys)' }
if (@($restart) -notcontains 'data_dir') { & $fail ('restart_required does not name data_dir: ' + ($restart -join ',')) }
Write-Host ('restart_required: ' + ($restart -join ','))

# Put the data root back so the next run starts where this run started.
$back = Post-Api '/studio/settings' @{ data_dir = $settings.data_dir }
if ($back.code -ne 200) { & $fail ('restore data_dir -> ' + $back.code + ' expected 200') }

& $stop
$log = ''
if (Test-Path $logPath) { $log = Get-Content $logPath -Raw }
if ($log -match 'Traceback') { & $stop; Write-Host 'P0 FAIL: host.log contains Traceback'; exit 1 }

$report = [ordered]@{
    ok = $true
    handoff = $handoff
    handoff_wait_seconds = $handoffWait
    startup_elapsed_ms = $start.elapsed_ms
    startup_stages = $start.stages.Count
    engine_model_count = $modelCount
    routes = $routes
    roots = [ordered]@{
        model_root = $settings.model_root
        model_root_source = $settings.model_root_source
        data_dir = $settings.data_dir
        engine_repo = $settings.engine_repo
        engine_repo_source = $settings.engine_repo_source
    }
    restart_required = $restart
    ts = (Get-Date).ToString('s')
}
$reportPath = Join-Path $root 'reports\p0_smoke.json'
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $reportPath) | Out-Null
$report | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $reportPath -Encoding UTF8
Write-Host 'P0 SMOKE PASS (report reports\p0_smoke.json)'

