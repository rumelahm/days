# One-time setup for Days on Windows.  Run from this folder in PowerShell:
#   powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
# Needs: Python 3.10+ and Ollama (https://ollama.com/download) already installed.

$ErrorActionPreference = "Stop"

Write-Host "1/4  Creating virtual environment..." -ForegroundColor Cyan
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip

Write-Host "2/4  Installing Python packages (a few minutes)..." -ForegroundColor Cyan
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt

Write-Host "3/4  Pulling models through Ollama (large downloads)..." -ForegroundColor Cyan
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    Write-Host "Ollama not found. Install it from https://ollama.com/download, then re-run this script." -ForegroundColor Yellow
} else {
    ollama pull qwen2.5vl:7b      # reads the screen + finds things to point at
    ollama pull qwen3:30b-a3b     # the thinking/chat brain (~18 GB, runs mostly from RAM)
}

Write-Host "4/4  Checking everything..." -ForegroundColor Cyan
& .\.venv\Scripts\python.exe -m days --check

Write-Host ""
Write-Host "Start it with:  .\run.bat" -ForegroundColor Green
Write-Host "Tip: if replies feel slow, set ""fast_mode"": true or use qwen3:8b as brain_model (see README)."
