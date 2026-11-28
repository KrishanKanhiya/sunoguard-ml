param(
    [string]$Config = "configs/fan_slider_6db.yaml",
    [int]$Seed = 42,
    [string[]]$Scope = @()
)

$ErrorActionPreference = "Stop"
$Python = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    $Python = "python"
}

$ScopeArgs = @()
foreach ($s in $Scope) {
    $ScopeArgs += "--scope"
    $ScopeArgs += $s
}

Write-Host "=== SunoGuard Training Pipeline ===" -ForegroundColor Cyan
Write-Host "Config: $Config | Seed: $Seed"

& $Python -m sunoguard.cli train --config $Config --seed $Seed @ScopeArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $Python -m sunoguard.cli evaluate --config $Config --seed $Seed @ScopeArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $Python -m sunoguard.cli export --config $Config --seed $Seed @ScopeArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $Python -m sunoguard.cli report --config $Config --seed $Seed
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== Complete! Check reports/ and artifacts/exported/ ===" -ForegroundColor Green
