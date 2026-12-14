@echo off
cd /d "%~dp0"

start "Lunka Backend (FastAPI)" cmd /k ".venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000"
start "Lunka Frontend (Next.js)" cmd /k "pnpm --dir frontend run start:standalone"

timeout /t 4 /nobreak >nul
start http://localhost:3000