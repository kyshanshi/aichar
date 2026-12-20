# Starts the AI character in the foreground. Logs appear in this window; press Ctrl+C to stop.
# Usage, in the project root:  .\scripts\start.ps1
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

foreach ($f in 'config\settings.yaml', 'config\persona.yaml', '.env') {
    if (-not (Test-Path $f)) {
        Write-Host "$f is missing. Copy the matching example file and edit it first (see README)." -ForegroundColor Red
        exit 1
    }
}

$pidFile = 'data\aichar.pid'
if (Test-Path $pidFile) {
    $old = Get-Content $pidFile
    if (Get-Process -Id $old -ErrorAction SilentlyContinue) {
        Write-Host "An instance is already running (process $old). Stop it before starting a new one." -ForegroundColor Yellow
        exit 1
    }
    Remove-Item $pidFile   # left over from a run that did not exit cleanly
}

$env:PYTHONPATH = Join-Path $root 'src'
$env:PYTHONUTF8 = '1'
& "$root\.venv\Scripts\python.exe" -m aichar
