# setup_venv.ps1 - create / bootstrap the repo-local dev venv (.venv at repo root).
#
# Why: the project keeps its own environment instead of borrowing another app's
# venv (e.g. Unsloth Studio). Base interpreter: system Python 3.13. torch comes
# from the PyTorch CUDA channel (the +cuXXX build); everything else follows
# constraints/gpu-deps.txt via engine[gpu,test]. (The venv serves the engine only
# since the Node-host cutover - the studio Python stack is retired.)
#
# Usage (run from anywhere; the script finds the repo root itself):
#   pwsh -File scripts\setup_venv.ps1
#   pwsh -File scripts\setup_venv.ps1 -Python <path-to-python.exe> -Cuda cu132
#
# Idempotent: re-running reuses the existing .venv and just re-resolves deps.
# ASCII-only on purpose (PS 5.1 ANSI decoding rule, see studio/scripts/p0_smoke.ps1).
param(
  [string]$Python = (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python313\python.exe'),
  [string]$Cuda = 'cu132'
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Venv = Join-Path $Root '.venv'
$VenvPy = Join-Path $Venv 'Scripts\python.exe'

if (-not (Test-Path -LiteralPath $Python)) {
  Write-Host "setup-venv: base interpreter not found: $Python (pass -Python <path>)" -ForegroundColor Yellow
  exit 1
}
if (-not (Test-Path -LiteralPath $VenvPy)) {
  Write-Host "setup-venv: creating $Venv"
  & $Python -m venv $Venv
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
Write-Host "setup-venv: installing torch from https://download.pytorch.org/whl/$Cuda"
& $VenvPy -m pip install --disable-pip-version-check --progress-bar off torch --index-url "https://download.pytorch.org/whl/$Cuda"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host 'setup-venv: installing engine[gpu,test] (constraints: constraints\gpu-deps.txt)'
& $VenvPy -m pip install --disable-pip-version-check --progress-bar off -c (Join-Path $Root 'constraints\gpu-deps.txt') -e "$Root\engine[gpu,test]"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $VenvPy -c "import torch; print('torch', torch.__version__, 'cuda:', torch.cuda.is_available())"
exit $LASTEXITCODE