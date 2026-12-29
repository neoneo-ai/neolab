# Portable model root E2E smoke (new-machine acceptance, plan T7b).
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File scripts\smoke_model_root.ps1
#
# What this proves on a clean machine:
#   1. The derived model root default applies: <repo>\models (auto-created), NOT a pinned
#      drive letter (NEO_MODEL_ROOT is cleared for the run so the default path is exercised).
#   2. The built-in agent fetches missing weights itself (modelscope default source) and
#      generates: one image leg + one video leg, each reaching 'succeeded' with artifacts.
#   3. Pass/fail + artifact paths are reported to reports\smoke_model_root.json.
#
# Env:
#   NEO_SMOKE_LLM_BASE_URL   required   OpenAI-compatible LLM endpoint (e.g. https://api.x.com/v1)
#   NEO_SMOKE_LLM_API_KEY    optional   key for the endpoint
#   NEO_SMOKE_LLM_MODEL      optional   model name (recommended; the agent needs one)
#   NEO_SMOKE_DATA           optional   fresh data dir (default studio\tmp\smoke-model-root-data)
#   NEO_SMOKE_PORT           optional   host port (default 8790)
#   NEO_SMOKE_TIMEOUT_SEC    optional   per-leg timeout in seconds (default 3600)
#   NEO_SMOKE_TE_TOKENIZER   optional   qwen25 tokenizer dir with vocab.json (default: downloaded
#                                       from modelscope into the data dir; every te-role family
#                                       needs it at load time)
#   NEO_SMOKE_SKIP_VIDEO     optional   "1" skips the video leg
#   NEO_SMOKE_ALLOW_DIRTY    optional   "1" continues on a non-empty model root (rerun/resume;
#                                       landed families skip their fetch leg, partial downloads resume)
#
# Source-file rule: keep this file ASCII-only. Windows PowerShell 5.1 decodes a BOM-less file with
# the ANSI codepage, so full-width punctuation inside string literals eats the closing quote.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$root = Split-Path -Parent $PSScriptRoot          # studio/
$repoRoot = Split-Path -Parent $root              # repo root
$modelRoot = Join-Path $repoRoot 'models'         # derived default root (host: installRoot/../models)

# ---------------- env: LLM provider (required) + fresh data dir ----------------

$llmBase = ''
if ($env:NEO_SMOKE_LLM_BASE_URL) { $llmBase = $env:NEO_SMOKE_LLM_BASE_URL.Trim() }
if ($llmBase -eq '') {
    Write-Host 'SMOKE FAIL: NEO_SMOKE_LLM_BASE_URL not set - the built-in agent needs an LLM endpoint'
    exit 1
}
$llmKey = ''
if ($env:NEO_SMOKE_LLM_API_KEY) { $llmKey = $env:NEO_SMOKE_LLM_API_KEY.Trim() }
$llmModel = ''
if ($env:NEO_SMOKE_LLM_MODEL) { $llmModel = $env:NEO_SMOKE_LLM_MODEL.Trim() }
if ($llmModel -eq '') {
    Write-Host 'SMOKE WARN: NEO_SMOKE_LLM_MODEL empty - the agent chat call may be refused by the endpoint'
}

$dataDir = if ($env:NEO_SMOKE_DATA) { $env:NEO_SMOKE_DATA } else { Join-Path $root 'tmp\smoke-model-root-data' }
if (Test-Path -LiteralPath $dataDir) { Remove-Item -LiteralPath $dataDir -Recurse -Force }
$runDir = Join-Path $dataDir 'run'
New-Item -ItemType Directory -Force -Path $runDir | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $dataDir 'logs') | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $dataDir 'configs') | Out-Null
$env:NEO_STUDIO_DATA = $dataDir
$env:NEO_STUDIO_WEB_DIST = Join-Path $root 'web\dist'
if (-not $env:NEO_ENGINE_LAB) { $env:NEO_ENGINE_LAB = (Join-Path $repoRoot 'engine') }

# Fresh LLM config (provider custom = any OpenAI-compatible endpoint).
$llmConfig = @{ provider = 'custom'; base_url = $llmBase; api_key = $llmKey; model = $llmModel }
$llmConfig | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $dataDir 'configs\llm_config.json') -Encoding UTF8

# ---------------- env: model root left UNSET (derived default applies) ----------------

$savedModelRoot = $env:NEO_MODEL_ROOT
$env:NEO_MODEL_ROOT = $null

# Clean-machine guard: <repo>\models must be absent or empty (a dirty root turns the fetch
# leg into a no-op and the smoke would prove nothing). Absent -> create empty (auto-create).
# NEO_SMOKE_ALLOW_DIRTY=1 skips the guard for reruns (resume scenarios: the hub resumes
# partial downloads from .part.meta.json; already-landed families just skip their fetch leg).
if (Test-Path -LiteralPath $modelRoot) {
    $existing = @(Get-ChildItem -LiteralPath $modelRoot -Recurse -File -ErrorAction SilentlyContinue)
    if ($existing.Count -gt 0) {
        if ($env:NEO_SMOKE_ALLOW_DIRTY -ne '1') {
            Write-Host ('SMOKE FAIL: ' + $modelRoot + ' is not empty (' + $existing.Count + ' files) - ' +
                'a true new-machine smoke needs an empty or absent model root; move it aside and retry, ' +
                'or set NEO_SMOKE_ALLOW_DIRTY=1 to continue on a dirty root')
            $env:NEO_MODEL_ROOT = $savedModelRoot
            exit 1
        }
        Write-Host ('SMOKE WARN: model root not empty (' + $existing.Count + ' files) - ' +
            'NEO_SMOKE_ALLOW_DIRTY=1, continuing (landed families skip their fetch leg)')
    }
} else {
    New-Item -ItemType Directory -Force -Path $modelRoot | Out-Null
}

# ---------------- tokenizer provisioning (every te-role family needs it at load time) --------

$teTokenDir = ''
if ($env:NEO_SMOKE_TE_TOKENIZER) { $teTokenDir = $env:NEO_SMOKE_TE_TOKENIZER.Trim() }
if ($teTokenDir -ne '') {
    if (-not (Test-Path -LiteralPath (Join-Path $teTokenDir 'vocab.json'))) {
        Write-Host ('SMOKE FAIL: NEO_SMOKE_TE_TOKENIZER has no vocab.json: ' + $teTokenDir)
        $env:NEO_MODEL_ROOT = $savedModelRoot
        exit 1
    }
} else {
    # Download the Qwen2.5 BPE tokenizer files from modelscope (small; weights are the big leg).
    $teTokenDir = Join-Path $dataDir 'te-tokenizer'
    New-Item -ItemType Directory -Force -Path $teTokenDir | Out-Null
    $msRepo = 'Qwen/Qwen2.5-3B-Instruct'
    foreach ($file in @('vocab.json', 'merges.txt', 'tokenizer_config.json', 'tokenizer.json')) {
        $url = ('https://modelscope.cn/models/{0}/resolve/master/{1}' -f $msRepo, $file)
        $target = Join-Path $teTokenDir $file
        try {
            Invoke-WebRequest -Uri $url -OutFile $target -UseBasicParsing -TimeoutSec 120
        } catch {
            if ($file -eq 'tokenizer.json') {
                Write-Host ('SMOKE WARN: tokenizer.json download failed (optional for BPE load): ' + $_.Exception.Message)
            } else {
                Write-Host ('SMOKE FAIL: tokenizer file download failed (' + $file + '): ' + $_.Exception.Message)
                $env:NEO_MODEL_ROOT = $savedModelRoot
                exit 1
            }
        }
    }
}
$env:NEO_TE_TOKENIZER = $teTokenDir
Write-Host ('tokenizer dir: ' + $teTokenDir)

# ---------------- host launch (same chain as p0_smoke: handoff + startup ready) --------------

$port = if ($env:NEO_SMOKE_PORT) { [int]$env:NEO_SMOKE_PORT } else { 8790 }
$installNode = Join-Path $root 'runtime\node.exe'
$node = if ($env:NEO_STUDIO_NODE) { $env:NEO_STUDIO_NODE } elseif (Test-Path -LiteralPath $installNode) { $installNode } else { 'node' }
$hostDir = Join-Path $root 'host'
$hostEntry = Join-Path $hostDir 'dist\host.js'
if (-not (Test-Path -LiteralPath $hostEntry)) {
    Write-Host 'SMOKE FAIL: host/dist/host.js missing - run npm install && npm run build in host/ first'
    $env:NEO_MODEL_ROOT = $savedModelRoot
    exit 1
}

$busy = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
if ($busy) {
    Write-Host ('SMOKE FAIL: port ' + $port + ' already listening (pid ' + ($busy.OwningProcess -join ',') + ')')
    $env:NEO_MODEL_ROOT = $savedModelRoot
    exit 1
}

# Anchor-pointer guard (same discipline as p0_smoke): the %APPDATA% pointer must not leak the
# smoke data root into later starts. Save verbatim, restore in $stop.
$pointerPath = Join-Path $env:APPDATA 'Neo-Studio-Desktop\configs\studio_config.json'
$pointerExisted = Test-Path -LiteralPath $pointerPath
$pointerUtf8 = New-Object System.Text.UTF8Encoding $false
$pointerBackup = if ($pointerExisted) { [System.IO.File]::ReadAllText($pointerPath, $pointerUtf8) } else { $null }

$logPath = Join-Path $dataDir 'logs\host.log'
$svc = Start-Process -FilePath $node -ArgumentList @($hostEntry, '--port', [string]$port, '--listen', 'loopback') `
    -WorkingDirectory $hostDir -PassThru -WindowStyle Hidden `
    -RedirectStandardOutput $logPath -RedirectStandardError (Join-Path $dataDir 'logs\host-err.log')

$stop = {
    Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue |
        ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }
    Stop-Process -Id $svc.Id -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 1
    if ($pointerExisted) {
        [System.IO.File]::WriteAllText($pointerPath, $pointerBackup, $pointerUtf8)
    } elseif (Test-Path -LiteralPath $pointerPath) {
        Remove-Item -LiteralPath $pointerPath -Force -ErrorAction SilentlyContinue
    }
    $env:NEO_MODEL_ROOT = $savedModelRoot
}
$fail = {
    param($why)
    & $stop
    Write-Host ('SMOKE FAIL: ' + $why)
    if (Test-Path $logPath) { Get-Content $logPath -Tail 30 }
    if (Test-Path (Join-Path $dataDir 'logs\host-err.log')) { Get-Content (Join-Path $dataDir 'logs\host-err.log') -Tail 30 }
    exit 1
}
trap {
    & $stop
    Write-Host ('SMOKE FAIL: unexpected error - ' + $_.Exception.Message)
    exit 1
}

$handoffPath = Join-Path $runDir 'desktop_handoff.json'
Remove-Item -LiteralPath $handoffPath -Force -ErrorAction SilentlyContinue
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
Write-Host ('handoff port=' + $handoff.port)

$base = 'http://127.0.0.1:{0}' -f $handoff.port
$headers = @{ 'X-Neo-Token' = $handoff.token }

function Get-Api([string]$path) {
    $resp = Invoke-WebRequest -Uri ($base + $path) -Headers $headers -UseBasicParsing -TimeoutSec 30
    return ($resp.Content | ConvertFrom-Json)
}
function Post-Api([string]$path, $body) {
    $resp = Invoke-WebRequest -Uri ($base + $path) -Method POST -Headers $headers `
        -ContentType 'application/json; charset=utf-8' -Body ($body | ConvertTo-Json -Depth 8) `
        -UseBasicParsing -TimeoutSec 30
    return ($resp.Content | ConvertFrom-Json)
}

# Startup ready (engine build must finish before the generation legs).
$start = Get-Api '/studio/startup/status'
$state = $start.state
$dl = (Get-Date).AddSeconds(300)
while ($state -eq 'starting' -and (Get-Date) -lt $dl) {
    Start-Sleep -Seconds 2
    $start = Get-Api '/studio/startup/status'
    $state = $start.state
}
if ($state -ne 'ready') { & $fail ('startup state = ' + $state) }
Write-Host ('startup ready, stages=' + @($start.stages).Count)

# ---------------- check 1: derived model root default (no drive letter pinned) ---------------

$settings = Get-Api '/studio/settings'
$reportedRoot = [string]$settings.model_root
$reportedSource = [string]$settings.model_root_source
Write-Host ('model_root = ' + $reportedRoot + ' (source ' + $reportedSource + ')')
if ($reportedRoot -ne $modelRoot) {
    & $fail ('model_root = ' + $reportedRoot + ' expected derived ' + $modelRoot)
}
if ($reportedSource -ne 'default') {
    & $fail ('model_root_source = ' + $reportedSource + ' expected default (NEO_MODEL_ROOT must be unset)')
}

# Agent write gate: studio_model_fetch is a write tool (default off; hot-effective).
Post-Api '/studio/settings' @{ agent_writes = $true } | Out-Null
Write-Host 'agent_writes enabled'

# ---------------- agent legs ------------------------------------------------------------------

$legTimeout = if ($env:NEO_SMOKE_TIMEOUT_SEC) { [int]$env:NEO_SMOKE_TIMEOUT_SEC } else { 3600 }
$TERMINAL = @('succeeded', 'failed', 'cancelled', 'budget_exceeded')

function Invoke-AgentLeg([string]$name, [string]$goal) {
    Write-Host ('--- leg ' + $name + ' (timeout ' + $legTimeout + 's) ---')
    $started = Post-Api '/studio/agent/run' @{ goal = $goal }
    $runId = [string]$started.run_id
    if ($runId -eq '') { & $fail ($name + ': run id missing') }
    $deadline = (Get-Date).AddSeconds($legTimeout)
    $record = $null
    while ((Get-Date) -lt $deadline) {
        try { $resp = Get-Api ('/studio/agent/runs/' + $runId) } catch { Start-Sleep -Seconds 3; continue }
        # The single-run route wraps the record: {"run": {...}} - unwrap before reading status.
        $record = $resp.run
        if ($null -eq $record) { Start-Sleep -Seconds 3; continue }
        $status = [string]$record.status
        if ($TERMINAL -contains $status) { break }
        Start-Sleep -Seconds 5
    }
    if ($null -eq $record) { & $fail ($name + ': no run record') }
    $status = [string]$record.status
    $artifacts = @($record.artifacts)
    $summary = [string]$record.summary
    Write-Host ('leg ' + $name + ' status=' + $status + ' artifacts=' + $artifacts.Count)
    if ($artifacts.Count -gt 0) { foreach ($a in $artifacts) { Write-Host ('  artifact: ' + $a) } }
    if ($status -ne 'succeeded') { Write-Host ('  code=' + $record.code + ' message=' + $record.message) }
    return [pscustomobject]@{ leg = $name; status = $status; artifacts = $artifacts; summary = $summary }
}

$legs = @()

$imageGoal = 'Generate one image with studio_gen_image using family krea2 (width 512, height 288, ' +
    'steps 8). If a tool returns model_not_found or model_required: call studio_models_gaps, then ' +
    'studio_model_fetch with family krea2, poll studio_model_hub_state until the weights land on disk, ' +
    'then retry studio_gen_image. Finish once an artifact path is in hand; put the artifact paths in ' +
    'the finish summary.'
$legs += Invoke-AgentLeg 'image' $imageGoal

$videoGoal = 'Generate one short video with studio_gen_video using family minimax_h3 (a few frames, ' +
    'any prompt). Same rule on model_not_found / model_required: studio_models_gaps, then ' +
    'studio_model_fetch with family minimax_h3, poll studio_model_hub_state until the weights land, ' +
    'then retry studio_gen_video. Finish once an artifact path is in hand; put the artifact paths in ' +
    'the finish summary.'
if ($env:NEO_SMOKE_SKIP_VIDEO -ne '1') {
    $legs += Invoke-AgentLeg 'video' $videoGoal
}

# ---------------- check 2: weights landed in the derived root (auto-fetch proven) -------------

$landed = @(Get-ChildItem -LiteralPath $modelRoot -Recurse -File -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -notlike '*.part*' -and $_.Name -notlike '*.bad' })
Write-Host ('model root files landed: ' + $landed.Count)
if ($landed.Count -eq 0) {
    & $fail 'no weight files landed in the derived model root - the auto-fetch leg did not run'
}

# ---------------- verdict + report ------------------------------------------------------------

$allSucceeded = $true
foreach ($leg in $legs) { if ($leg.status -ne 'succeeded') { $allSucceeded = $false } }
$health = $null
try { $health = Get-Api '/engine/health' } catch { }

$report = [ordered]@{
    ok = $allSucceeded -and ($landed.Count -gt 0)
    model_root = $reportedRoot
    model_root_source = $reportedSource
    model_files_landed = $landed.Count
    legs = $legs
    engine_device = if ($health) { [string]$health.device } else { '' }
    engine_cuda = if ($health) { [bool]$health.cuda } else { $false }
    llm_base_url = $llmBase
    ts = (Get-Date).ToString('s')
}
$reportPath = Join-Path $root 'reports\smoke_model_root.json'
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $reportPath) | Out-Null
$report | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $reportPath -Encoding UTF8
& $stop

if ($allSucceeded -and ($landed.Count -gt 0)) {
    Write-Host ('SMOKE PASS (report reports\smoke_model_root.json; ' + $landed.Count + ' weight files in ' + $reportedRoot + ')')
    exit 0
}
Write-Host ('SMOKE FAIL (report reports\smoke_model_root.json)')
exit 1