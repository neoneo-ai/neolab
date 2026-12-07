# Neo Studio 打包：前端构建 -> Tauri 打包 -> 组装便携目录（exe + app/ + web/dist/）
#
# 用法：
#   powershell -ExecutionPolicy Bypass -File packaging\build.ps1
#   powershell -ExecutionPolicy Bypass -File packaging\build.ps1 -Bundle nsis -SkipFrontend
#
# 目录口径（与 app/neostudio/paths.py 一致）：安装目录 = exe 所在目录，
# 数据目录 = <安装目录>/data（输入 / 输出 / 日志 / 配置 / 握手全在里面，首次运行自动建）。
# 便携形态就是把 NeoStudio.exe + app/ + web/dist/ 放同一个文件夹，整个文件夹挪哪个盘都行。
#
# 未签名说明：本机自建的 NSIS 与便携 exe 都没有代码签名，Windows SmartScreen
# 会拦「未知发布者」—— 这是预期行为，不是打包失败。分发前要么买代码签名证书，
# 要么让用户在 SmartScreen 页点「更多信息 → 仍要运行」。

param(
    [string]$Bundle = "nsis",
    [switch]$SkipFrontend,
    [switch]$NoBundle
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

Write-Host "== 仓库根：$root" -ForegroundColor Cyan

if (-not $SkipFrontend) {
    Write-Host "== 1/4 前端构建（web -> web/dist）" -ForegroundColor Cyan
    npm --prefix web run build
    if ($LASTEXITCODE -ne 0) { throw "前端构建失败" }
}

Write-Host "== 2/4 Tauri 打包（bundles=$Bundle，NoBundle=$NoBundle）" -ForegroundColor Cyan
# -NoBundle：只编译主程序（--no-bundle），不跑 NSIS —— NSIS 工具链要从 GitHub 拉包，
# 离线/受限网络下会卡死在这里。便携目录不依赖 NSIS，先出便携目录再补安装包。
if ($NoBundle) {
    npx tauri build -c desktop/src-tauri/tauri.conf.json --no-bundle
} else {
    npx tauri build -c desktop/src-tauri/tauri.conf.json --bundles $Bundle
}
if ($LASTEXITCODE -ne 0) { throw "Tauri 打包失败" }

Write-Host "== 3/4 组装便携目录 dist/portable" -ForegroundColor Cyan
$out = Join-Path $root "dist"
$portable = Join-Path $out "portable"
if (Test-Path $portable) { Remove-Item -LiteralPath $portable -Recurse -Force }
New-Item -ItemType Directory -Force -Path $portable | Out-Null

$exe = Join-Path $root "desktop/src-tauri/target/release/NeoStudio.exe"
if (-not (Test-Path $exe)) { throw "未找到主程序：$exe" }
Copy-Item -LiteralPath $exe -Destination (Join-Path $portable "NeoStudio.exe") -Force

# app/：Python 服务包（桌面壳按 exe 旁 app/neostudio 找服务；不带 __pycache__/tests/reports）
$appDst = Join-Path $portable "app"
New-Item -ItemType Directory -Force -Path $appDst | Out-Null
Copy-Item -LiteralPath (Join-Path $root "app/neostudio") -Destination (Join-Path $appDst "neostudio") -Recurse -Force
Get-ChildItem -LiteralPath $appDst -Recurse -Directory -Filter "__pycache__" | ForEach-Object {
    Remove-Item -LiteralPath $_.FullName -Recurse -Force
}

# web/dist：前端产物（Python 服务按 <安装目录>/web/dist 提供页面）
New-Item -ItemType Directory -Force -Path (Join-Path $portable "web") | Out-Null
Copy-Item -LiteralPath (Join-Path $root "web/dist") -Destination (Join-Path $portable "web") -Recurse -Force

# pose/dist：3D 姿势包（只读资产，paths.packaged_pose_dir 认 exe 同级这一份）。
# 数据根那份（tools\sync_pose_dist.ps1 灌的全量产物）不进包 —— 里面 Mixamo / SMPL 派生素体的
# 授权条款不在我们手里；随包这份是授权干净的最小副本（Apache-2.0 SPA + 两具 CC0 素体）。
if (Test-Path -LiteralPath (Join-Path $root "pose/dist/index.html")) {
    # 自洽闸：MANIFEST 的 sha256 逐文件对得上才让打包过。半新半旧的副本（入口页换了、
    # assets 没换）装出去就是白屏，这一关不许放过去。刷新用 tools\build_pose_package.ps1。
    $pkgManifest = Join-Path $root "pose/dist/MANIFEST.json"
    if (-not (Test-Path -LiteralPath $pkgManifest)) {
        throw "随包副本缺 MANIFEST.json —— 跑 tools\build_pose_package.ps1 重新生成"
    }
    $pkgBad = @()
    foreach ($pkgFile in (Get-Content -LiteralPath $pkgManifest -Raw | ConvertFrom-Json).files) {
        $pkgPath = Join-Path $root ("pose/dist/" + ($pkgFile.path -replace '/', '\'))
        if (-not (Test-Path -LiteralPath $pkgPath)) { $pkgBad += "$($pkgFile.path) 缺"; continue }
        $pkgHash = (Get-FileHash -LiteralPath $pkgPath -Algorithm SHA256).Hash.ToLower()
        if ($pkgHash -ne $pkgFile.sha256) { $pkgBad += "$($pkgFile.path) 内容不一致" }
    }
    if ($pkgBad.Count) {
        throw ("随包副本与 MANIFEST 不符：`n  " + ($pkgBad -join "`n  ") + "`n刷新：tools\build_pose_package.ps1 -Source <3d-pose-art 仓库根>")
    }
    New-Item -ItemType Directory -Force -Path (Join-Path $portable "pose") | Out-Null
    Copy-Item -LiteralPath (Join-Path $root "pose/dist") -Destination (Join-Path $portable "pose/dist") -Recurse -Force
    Write-Host "  姿势包：pose/dist 已随包" -ForegroundColor Green
} else {
    Write-Host "  姿势包缺件（pose/dist/index.html 不在）：装出去的「3D 姿势」页会出安装指引" -ForegroundColor Yellow
}

# skills/：预设技能池（只读资产，paths.packaged_skills_dir 认 exe 同级这一份）。
# 之前打包漏了这一级 —— 便携版跑起来预设技能池是空的，技能页只剩用户自建那一池。
if (Test-Path -LiteralPath (Join-Path $root "skills/presets")) {
    Copy-Item -LiteralPath (Join-Path $root "skills") -Destination (Join-Path $portable "skills") -Recurse -Force
    Write-Host "  预设技能：skills/ 已随包" -ForegroundColor Green
}

$note = @"
Neo Studio 便携版
================

启动：双击 NeoStudio.exe。

数据目录：首次运行在 exe 旁边建 data/，里面是
  data/input    输入素材（上传落点，素材方块「目录」入口从这里挑）
  data/output   生成产物
  data/logs     服务日志 service.log
  data/configs  设置（studio_config.json）
整个 portable 文件夹挪到哪个盘，数据就跟哪个盘 —— 迁移就是挪这一个文件夹。

前置要求：本机要有 Python 3.10+（含引擎依赖）。找不到解释器时，设置页里
「引擎解释器」填 python.exe 的绝对路径，重启生效。

未签名说明：自建产物无代码签名，SmartScreen 拦「未知发布者」属预期，
点「更多信息 → 仍要运行」即可。
"@
Set-Content -LiteralPath (Join-Path $portable "启动说明.txt") -Value $note -Encoding UTF8

$zip = Join-Path $out "NeoStudio-portable.zip"
if (Test-Path $zip) { Remove-Item -LiteralPath $zip -Force }
Compress-Archive -LiteralPath $portable -DestinationPath $zip -Force

Write-Host "== 4/4 收集安装包到 dist/" -ForegroundColor Cyan
$bundle = Join-Path $root "desktop/src-tauri/target/release/bundle"
if (Test-Path $bundle) {
    Get-ChildItem -Path $bundle -Recurse -Include *.exe, *.nsis | ForEach-Object {
        Copy-Item -LiteralPath $_.FullName -Destination $out -Force
        Write-Host ("  " + $_.Name + "  " + [math]::Round($_.Length / 1MB, 1) + " MB")
    }
}
Write-Host ("  portable/ + " + [math]::Round((Get-Item $zip).Length / 1MB, 1) + " MB  " + $zip)

Write-Host "== 完成。便携目录 = dist/portable（exe + app/ + web/dist/，数据落 data/）。" -ForegroundColor Yellow
