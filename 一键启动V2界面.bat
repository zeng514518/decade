@echo off
chcp 65001 >nul
cd /d "%~dp0"
set MEDGUARD_DATASET=challenge2019_v2

rem If 8501 is already listening (app running), just open browser, no relaunch.
netstat -ano | findstr /C:":8501 " | findstr "LISTENING" >nul
if %errorlevel%==0 (
  echo App already running, opening browser: http://localhost:8501
  start http://localhost:8501
  exit /b 0
)

echo.
echo  ============================================
echo   MedGuard-ICU  ^|  v2 (real Challenge 2019)
echo  ============================================
echo.
echo   Starting app, open: http://localhost:8501
echo   Keep this window OPEN while using the app.
echo   Press Ctrl+C in this window to stop the app.
echo.
.venv\Scripts\streamlit.exe run src\demo\streamlit_app.py --server.port 8501 --server.headless true --browser.gatherUsageStats false
echo.
echo   App stopped.
pause
