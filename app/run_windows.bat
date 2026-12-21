@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe py -3 -m venv .venv
if errorlevel 1 goto failed
if not exist .venv\abms_installed.flag (
  .venv\Scripts\python.exe -m pip install -r requirements.txt
  if errorlevel 1 goto failed
  echo installed > .venv\abms_installed.flag
)
.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
if errorlevel 1 goto failed
exit /b
:failed
echo Setup failed. Check Python 3.10+ installation and internet connection.
pause
