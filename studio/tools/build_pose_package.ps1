# Neo-Studio · 姿势扩展随包副本生成器（M13 → 扩展机制）
#
# 为什么需要它：随包副本是「开箱能跑」那一级 —— 装出去的机器没有
# <数据根>/plugins/pose/dist（那是使用者自备完整包后 sync_pose_dist.ps1 灌进来的），
# 副本一缺，姿势页直接不可用。副本必须**可复现**，否则它会烂在仓库里没人发现：
# 2026-11-27 就出过一次，副本比姿势仓库产物旧一天、缺宿主模式那段注入，装出去的
# 应用直接露出姿势包自己的演示工具条。
#
# 落点：neolab-pose-ext 扩展仓库的 dist/（独立仓库，入库；packaging\build.ps1
# 校验 MANIFEST 后把整个扩展目录随包到 <安装目录>/plugins/pose/）。
#
# 白名单 = 许可干净的子集：Apache-2.0 的 SPA 产物 + CC0 标准素体 + 内置道具。
# Mixamo / SMPL 派生素体与姿势库（data/pose-lib）不在白名单里，随包副本不带。
#
# 用法：
#   tools/build_pose_package.ps1                          # 从姿势仓库现有产物刷新
#   tools/build_pose_package.ps1 -Build                   # 连 npm ci + npm run build 一起跑
#   tools/build_pose_package.ps1 -Check                   # 只比对：副本是否落后于姿势仓库产物
param(
    [string] $Source = '',
    [string] $Out = '',
    [switch] $Build,
    [switch] $Check
)

$ErrorActionPreference = 'Stop'
$RepoRoot = Split-Path -Parent $PSScriptRoot
# Pose repo default: sibling of the neolab repo (neolab/studio -> neolab -> projects),
# same derivation as $ExtRoot below - no machine-local drive letter. -Source overrides.
if ([string]::IsNullOrWhiteSpace($Source)) {
    $Source = Join-Path (Split-Path -Parent (Split-Path -Parent $RepoRoot)) '3d-pose-art'
}
# 扩展仓库落点：NEO_POSE_EXT 钉绝对路径，缺省 = neolab 仓库的同级 neolab-pose-ext
# （studio 的上上级才是 projects：neolab/studio → neolab → projects）
$ExtRoot = if ($env:NEO_POSE_EXT) { $env:NEO_POSE_EXT } else { Join-Path (Split-Path -Parent (Split-Path -Parent $RepoRoot)) 'neolab-pose-ext' }
# 缺省落点 = 扩展仓库的 dist/（项目相对描述，不写机器绝对路径）
if ([string]::IsNullOrWhiteSpace($Out)) { $Out = Join-Path $ExtRoot 'dist' }

$SrcDist = Join-Path $Source 'dist'
if (-not (Test-Path -LiteralPath $SrcDist)) {
    throw "找不到姿势仓库产物：$SrcDist（用 -Source 指到 3d-pose-art 仓库根）"
}

if ($Build) {
    Push-Location $Source
    try {
        & npm.cmd ci
        if ($LASTEXITCODE -ne 0) { throw "npm ci 失败（exit=$LASTEXITCODE）" }
        & npm.cmd run build
        if ($LASTEXITCODE -ne 0) { throw "npm run build 失败（exit=$LASTEXITCODE）" }
    } finally { Pop-Location }
}

# —— 白名单 ——
# SPA 产物：index.html 逐字节照搬；assets 整目录照搬（vite 产物名带 hash，整搬才不会半新半旧）
$SpaFiles = @('index.html')
$SpaDirs  = @('assets')
# 许可干净的模型子集：CC0 标准素体 + 内置道具（注册表由本脚本生成，不照搬源仓库那份全量表）
$ModelFiles = @(
    'models/ATTRIBUTION.md',
    'models/bodyFemale.glb',
    'models/bodyMale.glb',
    'models/props/stick.glb',
    'models/props/sword.glb',
    'models/props/preview/stick.png'
)
# 上游许可文本（逐字随包分发）在姿势仓库根
$RepoFiles = @('LICENSE')
# THIRD-PARTY.md 是 Neo-Studio 自己写的第三方出处说明（讲本包分发范围），模板放在
# 扩展仓库根（$ExtRoot）—— 姿势仓库里没有这份，它描述的是「随包带什么、不带什么」
$NstTemplates = [ordered]@{ 'THIRD-PARTY.md' = (Join-Path $ExtRoot 'THIRD-PARTY.md') }

# 内置道具注册表：只登记随包分发的两项（sword 标 hidden，面板不显示、老场景读得懂）
$PropsIndex = @'
{
  "_readme": [
    "GLB 道具注册表：把模型文件放进 public/models/props/，然后在这里登记一行。",
    "propKey = glb:<file>，写进场景文件（3dpose.scene/1）的 subjects[].propKey。",
    "file 必须是本目录下的文件名（不能带路径 / ..），scale 是注册表级缩放（与用户摆放时的 scale 相乘）。",
    "内置道具（builtin:chair 等）由 src/core/propKit.js 定义，不需要在这里登记 —— 空注册表也能用。",
    "grab / handleR / standing / guardFrac 等握点元数据由 npm run prop:bk 量测后写入（武器类立起来 + 归一化占比）；propKit 的 gripSpecOf 照 scale 还原成米。hidden: true = 面板不显示这一项，条目照旧保留（老场景文件里的 propKey 要读得懂、装得起来）。",
    "真实道具（CC0 扫描模型）用 npm run prop:cco 批量灌入：映射表在 scripts/lib/propCcoKit.mjs，产物名不带 prop- 前缀（带前缀的会被 .gitignore 的 prop-*.glb 挡在仓库外）。",
    "模型来源与授权请一并登记进 public/models/ATTRIBUTION.md（同素体的处理方式）。"
  ],
  "props": [
    {
      "file": "stick.glb",
      "label": "棍",
      "scale": 1,
      "preview": "preview/stick.png"
    },
    {
      "file": "sword.glb",
      "label": "剑（自制）",
      "scale": 1,
      "hidden": true
    }
  ]
}
'@

function Get-Sha([string] $Path) {
    (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLower()
}


# —— -Check：副本是不是落后于姿势仓库产物 ——
if ($Check) {
    $pkgIndex = Join-Path $Out 'index.html'
    if (-not (Test-Path -LiteralPath $pkgIndex)) {
        Write-Output "STALE: 随包副本不存在（$Out）"
        exit 2
    }
    $pairs = @()
    foreach ($rel in $SpaFiles) { $pairs += ,@($rel, (Join-Path $SrcDist ($rel -replace '/', '\'))) }
    foreach ($rel in $SpaDirs) {
        Get-ChildItem -LiteralPath (Join-Path $SrcDist ($rel -replace '/', '\')) -File |
            Where-Object { $_.Extension -ne '.map' } |
            ForEach-Object { $pairs += ,@("$rel/$($_.Name)", $_.FullName) }
    }
    $stale = @()
    foreach ($p in $pairs) {
        $pkgPath = Join-Path $Out ($p[0] -replace '/', '\')
        if (-not (Test-Path -LiteralPath $pkgPath)) { $stale += "$($p[0]) 缺"; continue }
        if ((Get-Sha $pkgPath) -ne (Get-Sha $p[1])) { $stale += "$($p[0]) 内容不一致" }
    }
    if ($stale.Count -eq 0) {
        Write-Output "FRESH: 随包副本与姿势仓库产物逐字节一致（$Out）"
        exit 0
    }
    Write-Output "STALE: 随包副本落后于姿势仓库产物"
    $stale | ForEach-Object { Write-Output "  - $_" }
    Write-Output "刷新：tools\build_pose_package.ps1 -Source $Source"
    exit 2
}

# —— 收集要拷的文件 ——
$plan = New-Object System.Collections.Generic.List[object]
foreach ($rel in $SpaFiles) {
    $plan.Add([pscustomobject]@{ rel = $rel; src = (Join-Path $SrcDist ($rel -replace '/', '\')); gen = $null })
}
foreach ($rel in $SpaDirs) {
    $dir = Join-Path $SrcDist ($rel -replace '/', '\')
    if (-not (Test-Path -LiteralPath $dir)) { throw "产物里缺 $rel 目录：$dir" }
    # .map 是 sourcemap（4.6MB 级），运行期用不上，不进随包副本
    Get-ChildItem -LiteralPath $dir -File |
        Where-Object { $_.Extension -ne '.map' } |
        Sort-Object Name | ForEach-Object {
            $plan.Add([pscustomobject]@{ rel = "$rel/$($_.Name)"; src = $_.FullName; gen = $null })
        }
}
foreach ($rel in $ModelFiles) {
    $plan.Add([pscustomobject]@{ rel = $rel; src = (Join-Path $SrcDist ($rel -replace '/', '\')); gen = $null })
}
foreach ($rel in $RepoFiles) {
    $plan.Add([pscustomobject]@{ rel = $rel; src = (Join-Path $Source $rel); gen = $null })
}
foreach ($rel in $NstTemplates.Keys) {
    $plan.Add([pscustomobject]@{ rel = $rel; src = $NstTemplates[$rel]; gen = $null })
}
$plan.Add([pscustomobject]@{ rel = 'models/props/index.json'; src = $null; gen = $PropsIndex })

foreach ($item in $plan) {
    if ($null -ne $item.src -and -not (Test-Path -LiteralPath $item.src)) {
        throw "白名单里的文件在源处不存在：$($item.rel)（$($item.src)）"
    }
}

# —— 落盘 ——
if (Test-Path -LiteralPath $Out) { Remove-Item -LiteralPath $Out -Recurse -Force }
New-Item -ItemType Directory -Path $Out -Force | Out-Null

$files = @()
foreach ($item in $plan) {
    $dst = Join-Path $Out ($item.rel -replace '/', '\')
    $dir = Split-Path -Parent $dst
    if (-not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    if ($null -ne $item.gen) {
        [System.IO.File]::WriteAllText($dst, $item.gen, (New-Object System.Text.UTF8Encoding($false)))
    } else {
        Copy-Item -LiteralPath $item.src -Destination $dst -Force
    }
    $fi = Get-Item -LiteralPath $dst
    $files += [pscustomobject]@{ path = $item.rel; bytes = [int]$fi.Length; sha256 = (Get-Sha $dst) }
}
$files = @($files | Sort-Object path)

$manifest = [ordered]@{
    format      = '3dpose.package/1'
    generator   = 'tools/build_pose_package.ps1'
    built_utc   = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    total_bytes = ($files | Measure-Object -Property bytes -Sum).Sum
    files       = $files
}
$mfPath = Join-Path $Out 'MANIFEST.json'
[System.IO.File]::WriteAllText($mfPath, ($manifest | ConvertTo-Json -Depth 6), (New-Object System.Text.UTF8Encoding($false)))

$total = ($files | Measure-Object -Property bytes -Sum).Sum
Write-Output "随包副本已生成：$Out"
Write-Output "  文件 $($files.Count) 个 · $total 字节"
Write-Output "  SPA 入口 sha256：$(($files | Where-Object { $_.path -eq 'index.html' }).sha256.Substring(0,12))…"
Write-Output "  清单：$mfPath"
Write-Output "说明：随包副本只含许可干净子集；完整包（含姿势库）由使用者自备后跑 tools\sync_pose_dist.ps1"
