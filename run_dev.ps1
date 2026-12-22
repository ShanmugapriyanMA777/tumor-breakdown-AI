# Start HistoVision AI backend (FastAPI) and frontend (Vite) on Windows PowerShell
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Write-Host "Starting HistoVision AI FastAPI backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
$backend = Start-Process -FilePath "python" -ArgumentList "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000" -WorkingDirectory $root -PassThru

Write-Host "Starting HistoVision AI React frontend on http://127.0.0.1:5173 ..." -ForegroundColor Cyan
$frontend = Start-Process -FilePath "cmd.exe" -ArgumentList "/c", "npm.cmd run dev" -WorkingDirectory (Join-Path $root "frontend") -PassThru

Write-Host "Both servers started. Backend PID=$($backend.Id), Frontend PID=$($frontend.Id). Press Ctrl+C to exit." -ForegroundColor Green
Wait-Process -Id $backend.Id, $frontend.Id
