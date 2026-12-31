# Neo Studio packaging smoke: portable dir structure + bundled runtime capability gates.
#
# Why: build.ps1 ships exe + host/ + runtime/node.exe + runtime/python/ + web/dist/ +
# engine/ + plugins/ + skills/. A package missing any of these looks fine on the build
# machine and fails on the user's (engine_import_failed / empty skill pool / no 3D pose).
# This smoke checks the structure statically and re-runs the runtime capability gates
# (python >= 3.10 + venv module + pip; node:sqlite loads) against the shipped copies.
#
# Usage:
#   pwsh -File scripts\smoke_package.ps1
#   pwsh -File scripts\smoke_package.ps1 -Dir dist\portable
#
# Exit codes: 0 = PASS, 1 = FAIL (every missing item listed, not just the first).

param(
    [string]$Dir = 'dist\portable'
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$dir = if ([IO.Path]::IsPathRooted($Dir)) { $Dir } else { Join-Path $root $Dir }
if (-not (Test-Path -LiteralPath $dir)) {
    Write-Host "FAIL portable dir not found: $dir (run packaging\build.ps1 first)" -ForegroundColor Red
    exit 1
}

$fail = @()

function Check-Path([string]$rel) {
    $p = Join-Path $dir $rel
    if (-not (Test-Path -LiteralPath $p)) { $script:fail += "missing: $rel" }
}

Check-Path 'NeoStudio.exe'
Check-Path 'host\dist\host.js'
Check-Path 'host\node_modules'
Check-Path 'runtime\node.exe'
Check-Path 'runtime\python\python.exe'
Check-Path 'web\dist'
Check-Path 'engine\src\neolab'
Check-Path 'engine\pyproject.toml'
Check-Path 'engine\gpu-deps.txt'
Check-Path 'skills\presets'
# Startup notes: name is localized (Chinese filename) - any non-empty .txt counts.
if (-not (Get-ChildItem -LiteralPath $dir -Filter '*.txt' | Where-Object { $_.Length -gt 0 })) {
    $script:fail += 'missing: startup notes (*.txt)'
}
# plugins/pose is optional by design (build.ps1 warns, does not fail) - mirror that.
if (-not (Test-Path -LiteralPath (Join-Path $dir 'plugins\pose\manifest.json'))) {
    Write-Host 'WARN plugins/pose absent (the 3D pose page will not show)' -ForegroundColor Yellow
}

# Bundled python capability gate (same philosophy as build.ps1): --version >= 3.10,
# venv module present, pip present. All three are what first-run setup needs.
# Probes merge stderr into the output stream and judge by exit code: PS 5.1 + EAP=Stop
# turns any native stderr line (e.g. node's ExperimentalWarning) into a NativeCommandError.
$py = Join-Path $dir 'runtime\python\python.exe'
if (Test-Path -LiteralPath $py) {
    $ver = ([string](& $py --version) 2>&1).Trim()
    $m = [regex]::Match($ver, 'Python (\d+)\.(\d+)')
    if (-not $m.Success -or [int]$m.Groups[1].Value -lt 3 -or
        ([int]$m.Groups[1].Value -eq 3 -and [int]$m.Groups[2].Value -lt 10)) {
        $script:fail += "bundled python gate: cannot report >= 3.10 ($ver)"
    }
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & $py -c "import venv" 2>&1 | Out-Null
    if ($LASTEXITCODE -ne 0) { $script:fail += 'bundled python: venv module missing' }
    & $py -m pip --version 2>&1 | Out-Null
    if ($LASTEXITCODE -ne 0) { $script:fail += 'bundled python: pip missing' }
    $ErrorActionPreference = $prevEap
}

# Bundled node capability gate: node:sqlite must load (host hard dependency).
$node = Join-Path $dir 'runtime\node.exe'
if (Test-Path -LiteralPath $node) {
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & $node -e "require('node:sqlite')" 2>&1 | Out-Null
    if ($LASTEXITCODE -ne 0) { $script:fail += 'bundled node: node:sqlite missing' }
    $ErrorActionPreference = $prevEap
}

if ($fail.Count -gt 0) {
    foreach ($item in $fail) { Write-Host ("FAIL $item") -ForegroundColor Red }
    exit 1
}
Write-Host "== PASS: portable structure + runtime capability gates ok ($dir)" -ForegroundColor Green
exit 0