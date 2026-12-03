@echo off
cd /d "%~dp0backend"
if not exist ..\.env copy ..\.env.example ..\.env >nul
echo Starting Stammer Coach on http://127.0.0.1:8000
start "" http://127.0.0.1:8000
.venv\Scripts\python -m stammer
