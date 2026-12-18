# Neo Studio 打包：前端构建 + 宿主构建 -> Tauri 打包 -> 组装便携目录（exe + host/ + runtime/ + web/dist/）
#
# 用法：
#   powershell -ExecutionPolicy Bypass -File packaging\build.ps1
#   powershell -ExecutionPolicy Bypass -File packaging\build.ps1 -Bundle nsis -SkipFrontend
#
# 目录口径（与 host/src/core/paths.ts 一致）：安装目录 = exe 所在目录，
# 数据目录 = <安装目录>/data（输入 / 输出 / 日志 / 配置 / 握手全在里面，首次运行自动建）。
# 便携形态就是把 NeoStudio.exe + host/ + runtime/ + web/dist/ 放同一个文件夹，整个文件夹挪哪个盘都行。
#
# 运行时说明：Node 运行时随包（runtime/node.exe，壳的 resolve_node 探测链认这一份）；
# 引擎仍是 Python 子进程 —— 目标机器要有带引擎依赖的 Python（设置页「引擎解释器」可钉绝对路径）。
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
    Write-Host "== 1/4 前端 + 宿主构建（web -> web/dist；host -> host/dist）" -ForegroundColor Cyan
    # 无条件 npm ci（不做「node_modules 在就跳过」的存在性门控）：lock 漂移当场报错、
    # 绝不改写被跟踪的 package-lock.json，也避免 host/dist 对着旧 node_modules 构建、
    # 随包却是 npm ci 新树 —— 同一个包里两份版本。
    Push-Location (Join-Path $root "web")
    npm ci
    if ($LASTEXITCODE -ne 0) { Pop-Location; throw "前端依赖安装失败" }
    Pop-Location
    npm --prefix web run build
    if ($LASTEXITCODE -ne 0) { throw "前端构建失败" }
    Push-Location (Join-Path $root "host")
    npm ci
    if ($LASTEXITCODE -ne 0) { Pop-Location; throw "宿主依赖安装失败" }
    Pop-Location
    Push-Location (Join-Path $root "host")
    npm run build
    if ($LASTEXITCODE -ne 0) { Pop-Location; throw "宿主构建失败" }
    Pop-Location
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

# host/：Node 宿主产物（桌面壳按 exe 旁 host/dist/host.js 找服务）。
# 生产依赖走独立 staging + npm ci --omit=dev：只带运行时依赖，不把 devDependencies（tsx/vitest/typescript）装进包。
$hostEntry = Join-Path $root "host/dist/host.js"
if (-not (Test-Path -LiteralPath $hostEntry)) { throw "未找到宿主产物：$hostEntry（先跑构建，别用 -SkipFrontend）" }
$hostDst = Join-Path $portable "host"
$stage = Join-Path $out "host-stage"
if (Test-Path $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
New-Item -ItemType Directory -Force -Path $stage | Out-Null
Copy-Item -LiteralPath (Join-Path $root "host/package.json") -Destination $stage -Force
Copy-Item -LiteralPath (Join-Path $root "host/package-lock.json") -Destination $stage -Force
Push-Location $stage
npm ci --omit=dev
if ($LASTEXITCODE -ne 0) { Pop-Location; throw "宿主生产依赖安装失败" }
Pop-Location
New-Item -ItemType Directory -Force -Path $hostDst | Out-Null
Copy-Item -LiteralPath (Join-Path $stage "node_modules") -Destination (Join-Path $hostDst "node_modules") -Recurse -Force
Copy-Item -LiteralPath (Join-Path $stage "package.json") -Destination (Join-Path $hostDst "package.json") -Force
Copy-Item -LiteralPath (Join-Path $root "host/package-lock.json") -Destination (Join-Path $hostDst "package-lock.json") -Force
Copy-Item -LiteralPath (Join-Path $root "host/dist") -Destination (Join-Path $hostDst "dist") -Recurse -Force
Remove-Item -LiteralPath $stage -Recurse -Force
Write-Host "  宿主：host/（dist + 生产 node_modules）已随包" -ForegroundColor Green

# runtime/：Node 运行时（壳的 resolve_node 探测链认 exe 旁 runtime/node.exe）。
# 能力闸而不是版本号闸：宿主硬依赖 node:sqlite（task_center），22.5 起存在、22.13/23.4 起免旗标 ——
# 直接拿打包机这枚 node 试载，载不动就不许随包（版本号对照表会漂，能力不会）。
$nodeSrc = (Get-Command node -ErrorAction SilentlyContinue).Source
if (-not $nodeSrc) { throw "打包机 PATH 上没有 node —— 装 Node 22.13+ 再打包" }
$nodeVer = (& $nodeSrc --version).Trim()
& $nodeSrc -e "require('node:sqlite')" 2>$null
if ($LASTEXITCODE -ne 0) {
    throw "打包机 node（$nodeVer）用不了 node:sqlite —— 宿主要 Node 22.13+/23.4+，换运行时再打包"
}
New-Item -ItemType Directory -Force -Path (Join-Path $portable "runtime") | Out-Null
Copy-Item -LiteralPath $nodeSrc -Destination (Join-Path $portable "runtime/node.exe") -Force
Write-Host ("  运行时：runtime/node.exe（" + $nodeVer + "，node:sqlite 能力闸过）已随包") -ForegroundColor Green

# web/dist：前端产物（Node 宿主按 <安装目录>/web/dist 提供页面）
New-Item -ItemType Directory -Force -Path (Join-Path $portable "web") | Out-Null
Copy-Item -LiteralPath (Join-Path $root "web/dist") -Destination (Join-Path $portable "web") -Recurse -Force

# plugins/pose：3D 姿势扩展（neolab-pose-ext 仓库：manifest + host + web + dist；
# 加载器认 exe 同级 plugins/ 这一份，数据根 plugins/ 那份装了的扩展优先）。
# 数据根那份（tools\sync_pose_dist.ps1 灌的全量产物）不进包 —— 里面 Mixamo / SMPL 派生素体的
# 授权条款不在我们手里；随包这份是授权干净的最小副本（Apache-2.0 SPA + 两具 CC0 素体）。
# 扩展仓库落点：NEO_POSE_EXT 钉绝对路径，缺省 = neolab 仓库的同级 neolab-pose-ext。
$poseExt = if ($env:NEO_POSE_EXT) { $env:NEO_POSE_EXT } else { Join-Path (Split-Path -Parent (Split-Path -Parent $root)) "neolab-pose-ext" }
if (Test-Path -LiteralPath (Join-Path $poseExt "dist/index.html")) {
    # 自洽闸：MANIFEST 的 sha256 逐文件对得上才让打包过。半新半旧的副本（入口页换了、
    # assets 没换）装出去就是白屏，这一关不许放过去。刷新用 tools\build_pose_package.ps1。
    $pkgManifest = Join-Path $poseExt "dist/MANIFEST.json"
    if (-not (Test-Path -LiteralPath $pkgManifest)) {
        throw "扩展 dist 缺 MANIFEST.json —— 跑 tools\build_pose_package.ps1 重新生成"
    }
    $pkgBad = @()
    foreach ($pkgFile in (Get-Content -LiteralPath $pkgManifest -Raw | ConvertFrom-Json).files) {
        $pkgPath = Join-Path $poseExt ("dist/" + ($pkgFile.path -replace '/', '\'))
        if (-not (Test-Path -LiteralPath $pkgPath)) { $pkgBad += "$($pkgFile.path) 缺"; continue }
        $pkgHash = (Get-FileHash -LiteralPath $pkgPath -Algorithm SHA256).Hash.ToLower()
        if ($pkgHash -ne $pkgFile.sha256) { $pkgBad += "$($pkgFile.path) 内容不一致" }
    }
    if ($pkgBad.Count) {
        throw ("扩展 dist 与 MANIFEST 不符：`n  " + ($pkgBad -join "`n  ") + "`n刷新：tools\build_pose_package.ps1 -Source <3d-pose-art 仓库根>")
    }
    $extDst = Join-Path $portable "plugins\pose"
    New-Item -ItemType Directory -Force -Path $extDst | Out-Null
    foreach ($item in @("manifest.json", "host", "web", "dist", "README.md")) {
        $src = Join-Path $poseExt $item
        if (Test-Path -LiteralPath $src) { Copy-Item -LiteralPath $src -Destination $extDst -Recurse -Force }
    }
    Write-Host "  姿势扩展：plugins/pose 已随包" -ForegroundColor Green
} else {
    Write-Host "  姿势扩展缺件（neolab-pose-ext/dist/index.html 不在）：装出去的「3D 姿势」页不出（装扩展进数据根或补包）" -ForegroundColor Yellow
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

 运行时：Node 运行时已随包（runtime/node.exe），不用装 Node。
 引擎仍是 Python 子进程：本机要有 Python 3.10+（含引擎依赖）。找不到解释器时，
 设置页里「引擎解释器」填 python.exe 的绝对路径，重启生效；
 「Node 运行时」一格可钉 node.exe 绝对路径覆盖随包那份。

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

Write-Host "== 完成。便携目录 = dist/portable（exe + host/ + runtime/ + web/dist/，数据落 data/）。" -ForegroundColor Yellow
