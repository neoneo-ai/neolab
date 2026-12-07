param([string]$Marker = 'not gpu', [int]$Peek = 12, [string]$Tail = '60')
$root = 'd:\Work\projects\neo-engine-lab'
Set-Location $root
New-Item -ItemType Directory -Force -Path "$root\tmp" | Out-Null
$argLine = "-m pytest -q --durations=$Tail -m `"$Marker`""
Start-Process -FilePath python `
  -ArgumentList $argLine `
  -WorkingDirectory $root `
  -RedirectStandardOutput "$root\tmp\dur_out.log" `
  -RedirectStandardError "$root\tmp\dur_err.log" `
  -WindowStyle Hidden
Start-Sleep -Seconds $Peek
Write-Output "argLine: $argLine"
Write-Output '--- stdout tail ---'
Get-Content "$root\tmp\dur_out.log" -Tail 6
Write-Output '--- stderr tail ---'
Get-Content "$root\tmp\dur_err.log" -Tail 6


