<#
    测试 lane 入口（配合 `tests/conftest.py` 的资源门禁）。

    本机口径：常驻大模型（Strata/unsloth）时显存剩 ~2GB、物理内存剩 ~5GB。这时跑 `gpu` 件是
    撞显存 OOM，跑重件（真件权重装载/大前向）是抢内存把机器压死（实测卡死到重启）。lane 的
    切法就是按"吃不吃资源"切，闸门本身在 conftest 里（余量不足自动 skip，明账打在最前面）。

      fast  : -m "not gpu and not heavy"  —— 默认 lane，常驻大模型时也能跑
      heavy : -m "not gpu and heavy"      —— 重件（RAM window GO 时才真跑）
      gpu   : -m gpu                      —— 显存件（GPU window GO 时才真跑，先 nvidia-smi 看余量）
      all   : -m "gpu or not gpu"         —— 全量（要求 GPU + RAM window 双 GO）

    用法：
      powershell -NoProfile -File scripts/test.ps1                 # fast
      powershell -NoProfile -File scripts/test.ps1 -Lane gpu
      powershell -NoProfile -File scripts/test.ps1 -Filter tests/test_engine_families.py
      $env:NEO_TEST_THREADS = '8'     # CPU 线程压顶上限（conftest 默认 cores//4）
      $env:NEO_RUN_HEAVY = '1'        # 强制跑重件（人为确认过内存够）
      $env:NEO_GPU_WINDOW = '1'       # 强制开门（人为确认过显存够）
#>
param([ValidateSet('fast', 'heavy', 'gpu', 'all')] [string]$Lane = 'fast',
      [string]$Filter = '',
      [string]$Tail = '15')
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
New-Item -ItemType Directory -Force -Path "$root\tmp" | Out-Null
$expr = switch ($Lane) {
    'fast' { 'not gpu and not heavy' }
    'heavy' { 'not gpu and heavy' }
    'gpu' { 'gpu' }
    'all' { 'gpu or not gpu' }
}
$cmd = @('-m', 'pytest', '-m', $expr, '--durations', $Tail)
if ($Filter) { $cmd += $Filter }
Write-Output "lane=$Lane  expr=`"$expr`""
Write-Output "cmd: python $($cmd -join ' ')"
& python @cmd
exit $LASTEXITCODE
