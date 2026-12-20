@echo off
title VeriCheck Phone & LAN Server
cd /d "%~dp0"
set FLASK_HOST=0.0.0.0
set FLASK_PORT=5000
echo.
echo ============================================================
echo   VeriCheck Mobile ^& Local Wi-Fi Server
echo   Open the LAN URL shown below on your phone (same Wi-Fi)
echo   and tap "Install app" / "Add to Home Screen".
echo ============================================================
echo.
".venv\Scripts\python.exe" -c "import socket; s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); s.connect(('10.255.255.255',1)); print('  Phone URL: http://' + s.getsockname()[0] + ':5000\n'); s.close()"
".venv\Scripts\python.exe" app.py
pause
