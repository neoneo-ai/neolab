# Neo Studio packaging: frontend build + host build -> stage package assets -> Tauri packaging
# -> assemble portable dir. One staging pass (desktop/src-tauri/nsis-staging) feeds both ships:
# the NSIS installer bundles it via tauri resources (self-contained: host/ + runtime/ + engine/ +
# web/ + skills/ + plugins/ next to the exe), and the portable dir is assembled from the same staging.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File packaging\build.ps1
#   powershell -ExecutionPolicy Bypass -File packaging\build.ps1 -Bundle nsis -SkipFrontend
#   powershell -ExecutionPolicy Bypass -File packaging\build.ps1 -PythonSrc <dir>   # bundle a given CPython install dir
#
# Directory layout (matches host/src/core/paths.ts): install dir = exe dir,
# data dir = <install>/data (inputs / outputs / logs / configs / handoff, auto-created on first run).
# Portable form = NeoStudio.exe + host/ + runtime/ + web/dist/ + engine/ in one folder; move it anywhere.
# NSIS form = same layout next to the installed exe (tauri resources land beside it on Windows).
#
# Runtimes: Node ships in the package (runtime/node.exe, the shell's resolve_node probe chain
# recognizes it). Python also ships (runtime/python/, a full CPython install >= 3.10 with venv+pip):
# first-run setup creates <data>/engine-env from it and installs engine dependencies (A1).
# -PythonSrc overrides the download source: a full CPython install DIRECTORY (containing
# python.exe + Lib), not a bare venv - the bundled runtime must be self-contained.
#
# Engine sources ship too (engine/src + engine/pyproject.toml + engine/gpu-deps.txt): the host's
# engineSrcRoot() packaged fallback (<install>/engine/src) recognizes them; setup installs deps
# from engine/pyproject.toml pinned by engine/gpu-deps.txt.
#
# Unsigned build: the self-built NSIS and portable exe carry no code signing, so Windows
# SmartScreen blocks "unknown publisher" - expected, not a packaging failure. Either buy a
# signing certificate before distribution, or have users click "More info -> Run anyway".

param(
    [string]$Bundle = "nsis",
    [switch]$SkipFrontend,
    [switch]$NoBundle,
    [string]$PythonSrc = ""
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$repoRoot = Split-Path -Parent $root
Set-Location $root

Write-Host "== repo root: $root" -ForegroundColor Cyan

if (-not $SkipFrontend) {
    Write-Host "== 1/5 frontend + host build (web -> web/dist; host -> host/dist)" -ForegroundColor Cyan
    # Unconditional npm ci (no "skip if node_modules exists" gate): lock drift errors out on the
    # spot, never rewrites the tracked package-lock.json, and avoids building host/dist against a
    # stale node_modules while the package ships a fresh npm ci tree - two versions in one package.
    Push-Location (Join-Path $root "web")
    npm ci
    if ($LASTEXITCODE -ne 0) { Pop-Location; throw "frontend dependency install failed" }
    Pop-Location
    npm --prefix web run build
    if ($LASTEXITCODE -ne 0) { throw "frontend build failed" }
    Push-Location (Join-Path $root "host")
    npm ci
    if ($LASTEXITCODE -ne 0) { Pop-Location; throw "host dependency install failed" }
    Pop-Location
    Push-Location (Join-Path $root "host")
    npm run build
    if ($LASTEXITCODE -ne 0) { Pop-Location; throw "host build failed" }
    Pop-Location
}

Write-Host "== 2/5 stage package assets (shared: NSIS resources + portable dir)" -ForegroundColor Cyan
# One staging pass feeds both ships: NSIS bundles these via tauri resources (self-contained
# installer: host/ + runtime/ + engine/ + web/ + skills/ + plugins/ next to the exe), and the
# portable dir is assembled from the same staging. No second assembly, no version skew.
$out = Join-Path $root "dist"
$nsisStage = Join-Path $root "desktop/src-tauri/nsis-staging"
if (Test-Path -LiteralPath $nsisStage) { Remove-Item -LiteralPath $nsisStage -Recurse -Force }
New-Item -ItemType Directory -Force -Path $nsisStage | Out-Null

# host/：Node 宿主产物（桌面壳按 exe 旁 host/dist/host.js 找服务）。
# 生产依赖走独立 staging + npm ci --omit=dev：只带运行时依赖，不把 devDependencies（tsx/vitest/typescript）装进包。
$hostEntry = Join-Path $root "host/dist/host.js"
if (-not (Test-Path -LiteralPath $hostEntry)) { throw "host artifact not found: $hostEntry (build first, do not use -SkipFrontend)" }
$hostDst = Join-Path $nsisStage "host"
$stage = Join-Path $out "host-stage"
if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
New-Item -ItemType Directory -Force -Path $stage | Out-Null
Copy-Item -LiteralPath (Join-Path $root "host/package.json") -Destination $stage -Force
Copy-Item -LiteralPath (Join-Path $root "host/package-lock.json") -Destination $stage -Force
Push-Location $stage
npm ci --omit=dev
if ($LASTEXITCODE -ne 0) { Pop-Location; throw "host production dependency install failed" }
Pop-Location
New-Item -ItemType Directory -Force -Path $hostDst | Out-Null
Copy-Item -LiteralPath (Join-Path $stage "node_modules") -Destination (Join-Path $hostDst "node_modules") -Recurse -Force
Copy-Item -LiteralPath (Join-Path $stage "package.json") -Destination (Join-Path $hostDst "package.json") -Force
Copy-Item -LiteralPath (Join-Path $root "host/package-lock.json") -Destination (Join-Path $hostDst "package-lock.json") -Force
Copy-Item -LiteralPath (Join-Path $root "host/dist") -Destination (Join-Path $hostDst "dist") -Recurse -Force
Remove-Item -LiteralPath $stage -Recurse -Force
Write-Host "  host: host/ (dist + production node_modules) staged" -ForegroundColor Green

# runtime/node.exe：Node 运行时（壳的 resolve_node 探测链认 exe 旁 runtime/node.exe）。
# 能力闸而不是版本号闸：宿主硬依赖 node:sqlite（task_center），22.5 起存在、22.13/23.4 起免旗标 ——
# 直接拿打包机这枚 node 试载，载不动就不许随包（版本号对照表会漂，能力不会）。
$nodeSrc = (Get-Command node -ErrorAction SilentlyContinue).Source
if (-not $nodeSrc) { throw "no node on the build machine PATH - install Node 22.13+ and repackage" }
$nodeVer = (& $nodeSrc --version).Trim()
# Capability probe under EAP=Stop: node:sqlite emits an ExperimentalWarning on Node 22 stderr,
# which PS 5.1 turns into a NativeCommandError before any redirect lands. Merge stderr into the
# output stream instead and judge by exit code only.
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$nodeProbe = & $nodeSrc -e "require('node:sqlite')" 2>&1 | Out-String
$nodeProbeCode = $LASTEXITCODE
$ErrorActionPreference = $prevEap
if ($nodeProbeCode -ne 0) {
    throw "build machine node ($nodeVer) cannot load node:sqlite - host needs Node 22.13+/23.4+, switch runtime and repackage (`n$nodeProbe)"
}
New-Item -ItemType Directory -Force -Path (Join-Path $nsisStage "runtime") | Out-Null
Copy-Item -LiteralPath $nodeSrc -Destination (Join-Path $nsisStage "runtime/node.exe") -Force
Write-Host ("  runtime/node.exe (" + $nodeVer + ", node:sqlite capability gate passed) staged") -ForegroundColor Green

# runtime/python: portable CPython for first-run engine-env setup (A1).
# Capability gate, not a version gate (same philosophy as the node:sqlite gate above):
# actually run python.exe --version (>= 3.10) + create a throwaway venv + run venv pip.
# Fails the gate = not bundled (embeddable-style runtimes without the venv module are rejected).
# Source: -PythonSrc (a full CPython install DIRECTORY, not a bare venv) or download the
# official installer for the pinned version and quiet-install it to staging; if the installer
# no-ops (version already present per-user), the registered install location is the fallback.
# Pin note: 3.13.15 matches the system launcher line on dev machines - an older pin (3.12.10)
# gets refused by the newer launcher (Downgrade) and no-ops, so the pin tracks the launcher.
$pyVersion = "3.13.15"
$pyStage = Join-Path $out "python-stage"
if (Test-Path -LiteralPath $pyStage) { Remove-Item -LiteralPath $pyStage -Recurse -Force }
New-Item -ItemType Directory -Force -Path $pyStage | Out-Null
if ($PythonSrc) {
    $srcDir = $PythonSrc
    if ((Test-Path -LiteralPath $PythonSrc -PathType Leaf)) { $srcDir = Split-Path -Parent $PythonSrc }
    $srcPy = Join-Path $srcDir "python.exe"
    if (-not (Test-Path -LiteralPath $srcPy)) {
        throw "-PythonSrc: no python.exe under $srcDir - pass a full CPython install dir (python.exe + Lib), not a bare venv"
    }
    Copy-Item -LiteralPath $srcDir -Destination (Join-Path $pyStage "python") -Recurse -Force
} else {
    Write-Host "  downloading CPython $pyVersion (official installer, quiet install to staging)"
    $installer = Join-Path $pyStage "python-installer.exe"
    $prevProgress = $ProgressPreference
    $ProgressPreference = "SilentlyContinue"
    Invoke-WebRequest -Uri "https://www.python.org/ftp/python/$pyVersion/python-$pyVersion-amd64.exe" -OutFile $installer -UseBasicParsing
    $ProgressPreference = $prevProgress
    Start-Process -FilePath $installer -ArgumentList "/quiet", "TargetDir=$(Join-Path $pyStage 'python')", "InstallAllUsers=0", "Include_launcher=0", "Include_test=0", "Include_doc=0", "Include_tcltk=0", "Include_pip=1", "PrependPath=0", "Shortcuts=0" -Wait
    if (-not (Test-Path -LiteralPath (Join-Path $pyStage "python/python.exe"))) {
        # The installer no-ops (exit 0, nothing copied) when this version is already installed
        # per-user - it finds the product Present in the registry and skips. Fall back to the
        # registered install location as the bundle source (still a full CPython install dir);
        # clean machines never reach this branch.
        $regVersion = $pyVersion.Substring(0, $pyVersion.LastIndexOf('.'))
        $regKey = "HKCU:\Software\Python\PythonCore\$regVersion\InstallPath"
        $regDir = ""
        if (Test-Path -LiteralPath $regKey) { $regDir = [string](Get-ItemProperty -LiteralPath $regKey).'(default)' }
        if ($regDir -and (Test-Path -LiteralPath (Join-Path $regDir "python.exe"))) {
            Write-Host "  installer no-op (version already installed per-user): bundling from registry location $regDir"
            Copy-Item -LiteralPath $regDir -Destination (Join-Path $pyStage "python") -Recurse -Force
        } else {
            Remove-Item -LiteralPath $pyStage -Recurse -Force
            throw "CPython $pyVersion quiet install to staging failed (no python.exe, no registry fallback)"
        }
    }
}
$pyExe = Join-Path $pyStage "python/python.exe"
$pyVerOut = ([string](& $pyExe --version) 2>&1).Trim()
$pyMatch = [regex]::Match($pyVerOut, "Python (\d+)\.(\d+)")
if (-not $pyMatch.Success) {
    Remove-Item -LiteralPath $pyStage -Recurse -Force
    throw "bundled python does not start: $pyVerOut"
}
if ([int]$pyMatch.Groups[1].Value -lt 3 -or ([int]$pyMatch.Groups[1].Value -eq 3 -and [int]$pyMatch.Groups[2].Value -lt 10)) {
    Remove-Item -LiteralPath $pyStage -Recurse -Force
    throw "bundled python is older than 3.10: $pyVerOut"
}
$pyProbeVenv = Join-Path $out "pyvenv-probe"
if (Test-Path -LiteralPath $pyProbeVenv) { Remove-Item -LiteralPath $pyProbeVenv -Recurse -Force }
# Same stderr-under-Stop hazard as the node probe: merge streams, judge by exit code.
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& $pyExe -m venv $pyProbeVenv 2>&1 | Out-Null
$venvCode = $LASTEXITCODE
& (Join-Path $pyProbeVenv "Scripts/python.exe") -m pip --version 2>&1 | Out-Null
$pipCode = $LASTEXITCODE
$ErrorActionPreference = $prevEap
if ($venvCode -ne 0) {
    Remove-Item -LiteralPath $pyStage -Recurse -Force
    throw "bundled python cannot create a venv (exit $venvCode) - pass -PythonSrc <full CPython install dir>"
}
if ($pipCode -ne 0) {
    Remove-Item -LiteralPath $pyProbeVenv -Recurse -Force
    Remove-Item -LiteralPath $pyStage -Recurse -Force
    throw "bundled venv python has no working pip (exit $pipCode)"
}
Remove-Item -LiteralPath $pyProbeVenv -Recurse -Force
Copy-Item -LiteralPath (Join-Path $pyStage "python") -Destination (Join-Path $nsisStage "runtime/python") -Recurse -Force
Remove-Item -LiteralPath $pyStage -Recurse -Force
Write-Host ("  runtime/python ($pyVerOut, venv+pip capability gate passed) staged") -ForegroundColor Green

# engine/: engine sources ship in the package (A1). The host's engineSrcRoot() packaged
# fallback (<install>/engine/src) recognizes them; pyproject.toml + the pinned deps list
# ride along so first-run setup can install engine[gpu] from the package itself.
# __pycache__ is build residue, not asset - drop it from the shipped copy.
$engineDst = Join-Path $nsisStage "engine"
New-Item -ItemType Directory -Force -Path $engineDst | Out-Null
Copy-Item -LiteralPath (Join-Path $repoRoot "engine/src") -Destination (Join-Path $engineDst "src") -Recurse -Force
Get-ChildItem -Path (Join-Path $engineDst "src") -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force
Copy-Item -LiteralPath (Join-Path $repoRoot "engine/pyproject.toml") -Destination (Join-Path $engineDst "pyproject.toml") -Force
Copy-Item -LiteralPath (Join-Path $repoRoot "constraints/gpu-deps.txt") -Destination (Join-Path $engineDst "gpu-deps.txt") -Force
Write-Host "  engine: engine/src + pyproject.toml + gpu-deps.txt staged (first-run setup installs deps from them)" -ForegroundColor Green

# web/dist：前端产物（Node 宿主按 <安装目录>/web/dist 提供页面）
New-Item -ItemType Directory -Force -Path (Join-Path $nsisStage "web") | Out-Null
Copy-Item -LiteralPath (Join-Path $root "web/dist") -Destination (Join-Path $nsisStage "web/dist") -Recurse -Force
Write-Host "  web: web/dist staged" -ForegroundColor Green

# plugins/pose：3D 姿势扩展（neolab-pose-ext 仓库：manifest + host + web + dist；
# 加载器认 exe 同级 plugins/ 这一份，数据根 plugins/ 那份装了的扩展优先）。
# 数据根那份（tools\sync_pose_dist.ps1 灌的全量产物）不进包 —— 里面 Mixamo / SMPL 派生素体的
# 授权条款不在我们手里；随包这份是授权干净的最小副本（Apache-2.0 SPA + 两具 CC0 素体）。
# 扩展仓库落点：NEO_POSE_EXT 钉绝对路径，缺省 = neolab 仓库的同级 neolab-pose-ext。
# plugins/ 目录恒建（resources 映射恒可解），缺件 = 空目录（装出去没有姿势页，warn 不阻塞）。
$poseExt = if ($env:NEO_POSE_EXT) { $env:NEO_POSE_EXT } else { Join-Path (Split-Path -Parent (Split-Path -Parent $root)) "neolab-pose-ext" }
New-Item -ItemType Directory -Force -Path (Join-Path $nsisStage "plugins") | Out-Null
if (Test-Path -LiteralPath (Join-Path $poseExt "dist/index.html")) {
    # 自洽闸：MANIFEST 的 sha256 逐文件对得上才让打包过。半新半旧的副本（入口页换了、
    # assets 没换）装出去就是白屏，这一关不许放过去。刷新用 tools\build_pose_package.ps1。
    $pkgManifest = Join-Path $poseExt "dist/MANIFEST.json"
    if (-not (Test-Path -LiteralPath $pkgManifest)) {
        throw "extension dist is missing MANIFEST.json - regenerate with tools\build_pose_package.ps1"
    }
    $pkgBad = @()
    foreach ($pkgFile in (Get-Content -LiteralPath $pkgManifest -Raw | ConvertFrom-Json).files) {
        $pkgPath = Join-Path $poseExt ("dist/" + ($pkgFile.path -replace '/', '\'))
        if (-not (Test-Path -LiteralPath $pkgPath)) { $pkgBad += "$($pkgFile.path) missing"; continue }
        $pkgHash = (Get-FileHash -LiteralPath $pkgPath -Algorithm SHA256).Hash.ToLower()
        if ($pkgHash -ne $pkgFile.sha256) { $pkgBad += "$($pkgFile.path) content mismatch" }
    }
    if ($pkgBad.Count) {
        throw ("extension dist does not match MANIFEST:`n  " + ($pkgBad -join "`n  ") + "`nrefresh: tools\build_pose_package.ps1 -Source <3d-pose-art repo root>")
    }
    $extDst = Join-Path $nsisStage "plugins/pose"
    New-Item -ItemType Directory -Force -Path $extDst | Out-Null
    foreach ($item in @("manifest.json", "host", "web", "dist", "README.md")) {
        $src = Join-Path $poseExt $item
        if (Test-Path -LiteralPath $src) { Copy-Item -LiteralPath $src -Destination $extDst -Recurse -Force }
    }
    Write-Host "  pose extension: plugins/pose staged" -ForegroundColor Green
} else {
    Write-Host "  pose extension missing (neolab-pose-ext/dist/index.html absent): the shipped build has no 3D-pose page (install the extension into the data root or repackage)" -ForegroundColor Yellow
}

# skills/：预设技能池（只读资产，paths.packaged_skills_dir 认 exe 同级这一份）。
# 之前打包漏了这一级 —— 便携版跑起来预设技能池是空的，技能页只剩用户自建那一池。
if (Test-Path -LiteralPath (Join-Path $root "skills/presets")) {
    Copy-Item -LiteralPath (Join-Path $root "skills") -Destination (Join-Path $nsisStage "skills") -Recurse -Force
    Write-Host "  preset skills: skills/ staged" -ForegroundColor Green
}

Write-Host "== 3/5 Tauri packaging (bundles=$Bundle, NoBundle=$NoBundle)" -ForegroundColor Cyan
# -NoBundle：只编译主程序（--no-bundle），不跑 NSIS —— NSIS 工具链要从 GitHub 拉包，
# 离线/受限网络下会卡死在这里。便携目录不依赖 NSIS，先出便携目录再补安装包。
if ($NoBundle) {
    npx tauri build -c desktop/src-tauri/tauri.conf.json --no-bundle
} else {
    npx tauri build -c desktop/src-tauri/tauri.conf.json --bundles $Bundle
}
if ($LASTEXITCODE -ne 0) { throw "Tauri packaging failed" }

Write-Host "== 4/5 assemble portable dir dist/portable" -ForegroundColor Cyan
$portable = Join-Path $out "portable"
if (Test-Path $portable) { Remove-Item -LiteralPath $portable -Recurse -Force }
New-Item -ItemType Directory -Force -Path $portable | Out-Null

$exe = Join-Path $root "desktop/src-tauri/target/release/NeoStudio.exe"
if (-not (Test-Path $exe)) { throw "main exe not found: $exe" }
Copy-Item -LiteralPath $exe -Destination (Join-Path $portable "NeoStudio.exe") -Force

# 便携形态 = exe + staging 同一份资产（host/ runtime/ engine/ web/ skills/ plugins/）。
foreach ($item in @("host", "runtime", "engine", "web", "skills", "plugins")) {
    $src = Join-Path $nsisStage $item
    if (Test-Path -LiteralPath $src) {
        Copy-Item -LiteralPath $src -Destination (Join-Path $portable $item) -Recurse -Force
    }
}

$note = @"
Neo Studio Portable
===================

[中文]

启动：双击 NeoStudio.exe。

  数据目录：首次运行在 exe 旁边建 data/，里面是
    data/input    输入素材（上传落点，素材方块「目录」入口从这里挑）
    data/output   生成产物
    data/logs     服务日志 service.log
    data/configs  设置（studio_config.json）
  整个 portable 文件夹挪到哪个盘，数据就跟哪个盘 —— 迁移就是挪这一个文件夹。

  运行时：Node 与 Python 运行时均已随包（runtime/node.exe、runtime/python/），不用另装。

  引擎环境（首次启动）：应用会提示安装引擎环境 —— 用随包 Python 在
  data/engine-env 建隔离环境，按钉版清单安装引擎依赖（约 3GB 下载，进度可见）。
  装好后引擎自动接上新环境（不必重启应用）。失败是显式的、可重试
  （再点一次即可，半成品会清掉重装），不会静默降级。
  也可以不用随包环境：设置页「引擎解释器」填一枚带引擎依赖的 python.exe 绝对路径，
  「Node 运行时」一格可钉 node.exe 绝对路径覆盖随包那份。

  未签名说明：自建产物无代码签名，SmartScreen 拦「未知发布者」属预期，
  点「更多信息 → 仍要运行」即可。

[English]

Launch: double-click NeoStudio.exe.

  Data directory: created next to the exe on first run (data/), containing
    data/input    input media (upload target; the asset tile "folder" entry picks from here)
    data/output   generated artifacts
    data/logs     service.log
    data/configs  settings (studio_config.json)
  Wherever the portable folder lives, its data follows - migration = move this one folder.

  Runtimes: Node and Python are both bundled (runtime/node.exe, runtime/python/);
  nothing else to install.

  Engine environment (first launch): the app offers to install the engine environment -
  the bundled Python creates an isolated environment at data/engine-env and installs the
  engine dependencies from the pinned manifest (~3GB download, progress shown).
  Once installed, the engine picks up the new environment automatically (no app restart).
  Failures are explicit and retryable (click again; a half-built environment is cleaned and
  reinstalled) - never a silent degradation.
  Alternatively, skip the bundled environment: pin a python.exe with engine dependencies
  in Settings ("engine interpreter"); the "Node runtime" field can pin a node.exe to
  override the bundled one.

  Unsigned build: no code signing; SmartScreen blocks "unknown publisher" as expected -
  click "More info" then "Run anyway".
"@
Set-Content -LiteralPath (Join-Path $portable "启动说明.txt") -Value $note -Encoding UTF8

$zip = Join-Path $out "NeoStudio-portable.zip"
if (Test-Path $zip) { Remove-Item -LiteralPath $zip -Force }
Compress-Archive -LiteralPath $portable -DestinationPath $zip -Force

Write-Host "== 5/5 collect installers into dist/" -ForegroundColor Cyan
$bundle = Join-Path $root "desktop/src-tauri/target/release/bundle"
if (Test-Path $bundle) {
    Get-ChildItem -Path $bundle -Recurse -Include *.exe, *.nsis | ForEach-Object {
        Copy-Item -LiteralPath $_.FullName -Destination $out -Force
        Write-Host ("  " + $_.Name + "  " + [math]::Round($_.Length / 1MB, 1) + " MB")
    }
}
Write-Host ("  portable/ + " + [math]::Round((Get-Item $zip).Length / 1MB, 1) + " MB  " + $zip)

Write-Host "== done. portable dir = dist/portable (exe + host/ + runtime/ + web/dist/ + engine/; data lands in data/)." -ForegroundColor Yellow
