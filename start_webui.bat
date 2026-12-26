@echo off
setlocal
cd /d "%~dp0"

set "PY_EXE="
set "PY_ARG="
if exist "webui.local.json" (
  for /f "usebackq delims=" %%I in (`powershell -NoProfile -Command "$c = (Get-Content -Raw -Encoding UTF8 'webui.local.json' | ConvertFrom-Json).comfy; if ($c) { Join-Path $c '.venv\Scripts\python.exe' }"`) do (
    if exist "%%I" set "PY_EXE=%%I"
  )
)

if not defined PY_EXE if defined H3_COMFY (
  if exist "%H3_COMFY%\.venv\Scripts\python.exe" set "PY_EXE=%H3_COMFY%\.venv\Scripts\python.exe"
)

if not defined PY_EXE (
  where py >nul 2>nul && (
    set "PY_EXE=py"
    set "PY_ARG=-3"
  )
)

if not defined PY_EXE (
  set "PY_EXE=python"
)

echo Starting H3-LowVRAM WebUI...
if defined PY_ARG (
  "%PY_EXE%" %PY_ARG% -u webui.py %*
) else (
  "%PY_EXE%" -u webui.py %*
)
if errorlevel 1 (
  echo.
  echo WebUI exited with an error. Check Python / ComfyUI paths in webui.local.json.
  pause
)
