@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Python environment missing. Follow docs\QUICKSTART.md.
  pause
  exit /b 1
)
echo Footfall Lab - open http://127.0.0.1:8765
echo Keep this window open. Press Ctrl+C to stop.
".venv\Scripts\python.exe" -m footfall.cli serve
pause
