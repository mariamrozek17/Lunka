@echo off
cd /d "%~dp0"

start "Lunka Backend (FastAPI)" cmd /k ".venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000"
start "Lunka Frontend (Next.js)" cmd /k "pnpm --dir frontend run start:standalone"

echo Waiting for FastAPI backend at http://127.0.0.1:8000/api/v1/health ...
powershell -NoProfile -Command "for ($i = 0; $i -lt 30; $i++) { try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8000/api/v1/health' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } } catch {}; Start-Sleep -Seconds 1 }; exit 1"
if %errorlevel% neq 0 (
  echo Backend did not report healthy within 30s; opening http://localhost:3000 anyway...
)

start http://localhost:3000
