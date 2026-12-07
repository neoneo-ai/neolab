# import_prompts.ps1 —— 把一份现成的提示词目录导进本机的自定义池（data\prompts\custom\）
#
# 用法（仓库根或任意目录都能跑，脚本自己找根）：
#   pwsh -File scripts\import_prompts.ps1 -Source F:\comfy\Comfyui-WF-2026.8.8\ComfyUI-Neo-Studio\data\prompts
#   pwsh -File scripts\import_prompts.ps1 -Source <目录> -Kind video     # 只导视频池
#   pwsh -File scripts\import_prompts.ps1 -Source <目录> -DryRun        # 只报会导哪些，不写盘
#
# 约定：
#   - 只写 custom/：预设池（presets/）是云端镜像的落点，手动导入不碰它（镜像会按云端删它）。
#   - 目录结构照搬：`人物/武士.txt` 进来还是 `人物/武士.txt`（扫描名 = 池内相对名）。
#   - 封面 sidecar（`<条>.jpg`）与指针（`<条>.cover.json`）跟着正文一起搬 —— 卡片的图位与
#     视频池的自动播都在它们身上。
#   - 以 `_` 开头的文件是索引与记账（`_tags_index.json` / `_kind_split.json`），不搬。
#   - 同名不覆盖：已存在的条目跳过，导完把跳过的列出来（要覆盖就自己先删）。
#   - 标签索引不搬：`_tags_index.json` 是缓存，写侧落地时自会重建。

param(
  [Parameter(Mandatory = $true)][string]$Source,
  [ValidateSet("all", "image", "video")][string]$Kind = "all",
  [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Dest = Join-Path $Root "data\prompts\custom"

function Note($msg) { Write-Host "[import-prompts] $msg" }
function Fail($msg) { Write-Host "[import-prompts] $msg" -ForegroundColor Yellow }

if (-not (Test-Path -LiteralPath $Source -PathType Container)) {
  Fail("源目录不存在：$Source")
  exit 2
}
New-Item -ItemType Directory -Force -Path $Dest | Out-Null

$srcRoot = (Get-Item -LiteralPath $Source).FullName
$files = Get-ChildItem -LiteralPath $srcRoot -Recurse -File -Filter *.txt |
  Where-Object { $_.Name -notlike "_*" }

$copied = 0
$skipped = 0
foreach ($file in $files) {
  $rel = $file.FullName.Substring($srcRoot.Length).TrimStart("\", "/")
  $pool = ($rel -split "\\")[0]
  if ($Kind -ne "all") {
    if ($Kind -eq "video" -and $pool -ne "video") { continue }
    if ($Kind -eq "image" -and $pool -eq "video") { continue }
  }
  $target = Join-Path $Dest $rel
  if (Test-Path -LiteralPath $target) {
    $skipped++
    Note("跳过（同名已存在）：$rel")
    continue
  }
  Note("导入：$rel")
  if ($DryRun) { $copied++; continue }
  New-Item -ItemType Directory -Force -Path (Split-Path -Parent $target) | Out-Null
  Copy-Item -LiteralPath $file.FullName -Destination $target
  # 封面 sidecar 与指针跟着正文走：卡片的图位与视频池的自动播都在它们身上
  $stem = [System.IO.Path]::GetFileNameWithoutExtension($file.FullName)
  foreach ($ext in @(".jpg", ".jpeg", ".png", ".webp", ".cover.json")) {
    $side = Join-Path $file.DirectoryName ($stem + $ext)
    if (Test-Path -LiteralPath $side) {
      Copy-Item -LiteralPath $side -Destination (Join-Path (Split-Path -Parent $target) ($stem + $ext))
    }
  }
  $copied++
}

Note("$(if ($DryRun) { '预演（未写盘）：' } else { '完成：' })导入 $copied 条 · 跳过 $skipped 条")
Note("落点：$Dest")
Note("云端镜像不在这一发里：进「提示词库」页点「同步云端提示词」，或 POST /studio/prompts/mirror")
if ($copied -eq 0 -and $skipped -eq 0) {
  Fail("源目录里没有可导入的 .txt（--Kind=$Kind 筛过之后为空）")
  exit 1
}
