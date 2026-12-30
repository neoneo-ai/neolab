# All-families agent smoke: one internal-agent run per engine family.
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File scripts\smoke_all_families.ps1
#
# What this proves, per family (krea2 / z_image / qwen21 / moss / minimax_h3):
#   the built-in agent can drive the fetch -> preview -> generate chain through the
#   internal agent loop. All five families now have fetchable main weights (qwen21 / moss
#   dits repointed to Comfy-Org/Qwen-Image-2.1 and Comfy-Org/MOSS-Image; the moss qwen35
#   tokenizer is a catalog role), so each reaches 'succeeded' with an artifact; a genuinely
#   missing weight is reported as an explicit blocker, not silently skipped.
#
# Uses the EXISTING model root (<repo>\models): landed families skip their fetch leg;
# missing-but-fetchable families fetch (z_image); repo_only dits are reported.
#
# Env:
#   NEO_SMOKE_LLM_BASE_URL   required   OpenAI-compatible LLM endpoint (e.g. http://127.0.0.1:8080/v1)
#   NEO_SMOKE_LLM_API_KEY    optional   key for the endpoint
#   NEO_SMOKE_LLM_MODEL      optional   model name (recommended; the agent needs one)
#   NEO_SMOKE_DATA           optional   fresh data dir (default studio\tmp\smoke-all-families-data)
#   NEO_SMOKE_PORT           optional   host port (default 8791)
#   NEO_SMOKE_TIMEOUT_SEC    optional   per-family timeout in seconds (default 3600)
#   NEO_SMOKE_TE_TOKENIZER   optional   qwen25 tokenizer dir with vocab.json (default: downloaded
#                                       from modelscope into the data dir)
#   NEO_SMOKE_ONLY           optional   comma-separated family subset (default: all five)
#
# Source-file rule: keep this file ASCII-only (PowerShell 5.1 ANSI codepage eats full-width quotes).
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

$dataDir = if ($env:NEO_SMOKE_DATA) { $env:NEO_SMOKE_DATA } else { Join-Path $root 'tmp\smoke-all-families-data' }
if (Test-Path -LiteralPath $dataDir) { Remove-Item -LiteralPath $dataDir -Recurse -Force }
$runDir = Join-Path $dataDir 'run'
New-Item -ItemType Directory -Force -Path $runDir | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $dataDir 'logs') | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $dataDir 'configs') | Out-Null
$env:NEO_STUDIO_DATA = $dataDir
$env:NEO_STUDIO_WEB_DIST = Join-Path $root 'web\dist'
if (-not $env:NEO_ENGINE_LAB) { $env:NEO_ENGINE_LAB = (Join-Path $repoRoot 'engine') }

$llmConfig = @{ provider = 'custom'; base_url = $llmBase; api_key = $llmKey; model = $llmModel }
$llmConfig | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $dataDir 'configs\llm_config.json') -Encoding UTF8

# ---------------- env: model root left UNSET (derived default applies) ----------------

$savedModelRoot = $env:NEO_MODEL_ROOT
$env:NEO_MODEL_ROOT = $null

# Reuse the EXISTING model root (no clean-machine guard): landed families skip their fetch leg.
if (-not (Test-Path -LiteralPath $modelRoot)) {
    New-Item -ItemType Directory -Force -Path $modelRoot | Out-Null
}
$existing = @(Get-ChildItem -LiteralPath $modelRoot -Recurse -File -ErrorAction SilentlyContinue)
Write-Host ('model root ' + $modelRoot + ' has ' + $existing.Count + ' files (existing root reused)')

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

# ---------------- host launch (same chain as smoke_model_root: handoff + startup ready) -------

$port = if ($env:NEO_SMOKE_PORT) { [int]$env:NEO_SMOKE_PORT } else { 8791 }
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

# Anchor-pointer guard: the %APPDATA% pointer must not leak the smoke data root into later starts.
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
Write-Host 'startup ready'

# ---------------- check: derived model root default (no drive letter pinned) -----------------

$settings = Get-Api '/studio/settings'
$reportedRoot = [string]$settings.model_root
$reportedSource = [string]$settings.model_root_source
Write-Host ('model_root = ' + $reportedRoot + ' (source ' + $reportedSource + ')')
if ($reportedRoot -ne $modelRoot) { & $fail ('model_root = ' + $reportedRoot + ' expected derived ' + $modelRoot) }

# Agent write gate: studio_model_fetch is a write tool (default off; hot-effective).
Post-Api '/studio/settings' @{ agent_writes = $true } | Out-Null
Write-Host 'agent_writes enabled'

# ---------------- agent legs (one per family) ------------------------------------------------

$legTimeout = if ($env:NEO_SMOKE_TIMEOUT_SEC) { [int]$env:NEO_SMOKE_TIMEOUT_SEC } else { 3600 }
$TERMINAL = @('succeeded', 'failed', 'cancelled', 'budget_exceeded')

function Invoke-AgentLeg([string]$name, [string]$goal) {
    Write-Host ('--- family ' + $name + ' (timeout ' + $legTimeout + 's) ---')
    $started = Post-Api '/studio/agent/run' @{ goal = $goal }
    $runId = [string]$started.run_id
    if ($runId -eq '') {
        Write-Host ('family ' + $name + ': run id missing')
        return [pscustomobject]@{ family = $name; status = 'no_run_id'; artifacts = @(); summary = ''; code = ''; message = '' }
    }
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
    if ($null -eq $record) {
        Write-Host ('family ' + $name + ': TIMEOUT after ' + $legTimeout + 's')
        return [pscustomobject]@{ family = $name; status = 'timeout'; artifacts = @(); summary = ''; code = ''; message = '' }
    }
    $status = [string]$record.status
    $artifacts = @($record.artifacts)
    $summary = [string]$record.summary
    Write-Host ('family ' + $name + ' status=' + $status + ' artifacts=' + $artifacts.Count)
    if ($artifacts.Count -gt 0) { foreach ($a in $artifacts) { Write-Host ('  artifact: ' + $a) } }
    if ($summary) { Write-Host ('  summary: ' + $summary) }
    return [pscustomobject]@{ family = $name; status = $status; artifacts = $artifacts; summary = $summary; code = [string]$record.code; message = [string]$record.message }
}

function ImageGoal([string]$fam, [bool]$ditRepoOnly) {
    if ($ditRepoOnly) {
        return ('Smoke test: generate one image with studio_gen_image, family ' + $fam +
            ', width 512, height 288, steps 8. First call studio_models_gaps. If the family main weight (dit) is ' +
            'missing and has no direct download source (repo_only, empty path in the gaps report), finish with a ' +
            'summary stating exactly that blocker (which weight, which repo) - do not fetch the other roles and do ' +
            'not retry. Otherwise: studio_model_fetch with family ' + $fam + ', poll studio_model_hub_state until ' +
            'the weights land on disk, then retry studio_gen_image. Finish once an artifact path is in hand; put ' +
            'the artifact paths in the finish summary.')
    }
    return ('Smoke test: generate one image with studio_gen_image, family ' + $fam +
        ', width 512, height 288, steps 8. If a tool returns model_not_found or model_required: call ' +
        'studio_models_gaps, then studio_model_fetch with family ' + $fam + ', poll studio_model_hub_state until ' +
        'the weights land on disk, then retry studio_gen_image. Finish once an artifact path is in hand; put the ' +
        'artifact paths in the finish summary.')
}

$videoGoal = ('Smoke test: generate one short video with studio_gen_video, family minimax_h3, a few frames, any ' +
    'prompt. If a tool returns model_not_found or model_required: call studio_models_gaps, then studio_model_fetch ' +
    'with family minimax_h3, poll studio_model_hub_state until the weights land on disk, then retry studio_gen_video. ' +
    'Finish once an artifact path is in hand; put the artifact paths in the finish summary.')

# family -> modality + whether the dit is repo_only (no public direct link).
$allFamilies = [ordered]@{
    'krea2'      = @{ media = 'image'; ditRepoOnly = $false }
    'z_image'    = @{ media = 'image'; ditRepoOnly = $false }
    'qwen21'     = @{ media = 'image'; ditRepoOnly = $false }
    'moss'       = @{ media = 'image'; ditRepoOnly = $false }
    'minimax_h3' = @{ media = 'video'; ditRepoOnly = $false }
}

$only = @()
if ($env:NEO_SMOKE_ONLY) { $only = @($env:NEO_SMOKE_ONLY.Split(',') | ForEach-Object { $_.Trim() }) }

$legs = @()
foreach ($fam in $allFamilies.Keys) {
    if ($only.Count -gt 0 -and $only -notcontains $fam) { continue }
    $info = $allFamilies[$fam]
    if ($info.media -eq 'video') {
        $legs += Invoke-AgentLeg $fam $videoGoal
    } else {
        $legs += Invoke-AgentLeg $fam (ImageGoal $fam ([bool]$info.ditRepoOnly))
    }
}

# ---------------- verdict + report ------------------------------------------------------------

$report = [ordered]@{
    model_root        = $reportedRoot
    model_root_source = $reportedSource
    families          = $legs
    ts                = (Get-Date).ToString('s')
}
$reportPath = Join-Path $root 'reports\smoke_all_families.json'
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $reportPath) | Out-Null
$report | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $reportPath -Encoding UTF8
& $stop

# Pass = at least three families actually produced an artifact (krea2 / z_image / minimax_h3
# have weights on disk or fetchable; qwen21 / moss report a repo_only blocker by design).
$generated = @($legs | Where-Object { $_.status -eq 'succeeded' -and $_.artifacts.Count -gt 0 })
Write-Host ''
foreach ($l in $legs) { Write-Host ('  ' + $l.family + ': ' + $l.status + ' artifacts=' + $l.artifacts.Count) }
Write-Host ('families generated: ' + $generated.Count + ' / ' + $legs.Count)
Write-Host ('report: ' + $reportPath)
if ($legs.Count -gt 0 -and $generated.Count -eq $legs.Count) {
    Write-Host 'SMOKE PASS'
    exit 0
}
Write-Host ('SMOKE FAIL (' + $generated.Count + ' of ' + $legs.Count + ' families produced an artifact)')
exit 1