@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe py -3 -m venv .venv
if not exist .venv\Scripts\python.exe goto fail
fc /b requirements.txt .venv\requirements.installed >nul 2>&1
if errorlevel 1 (
  .venv\Scripts\python.exe -m pip install -r requirements.txt
  if errorlevel 1 goto fail
  copy /y requirements.txt .venv\requirements.installed >nul
)
.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py --server.address 127.0.0.1 --server.headless false
if errorlevel 1 goto fail
exit /b 0
:fail
echo Check the error above. Install Python 3.11 or newer with the Python launcher.
pause
exit /b 1
