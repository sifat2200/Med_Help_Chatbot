@echo off
title MedHelp chatbot
cd /d "%~dp0"
echo.
echo  MedHelp is starting. The first start takes about 30-60 seconds (loading Llama 2).
echo  Your browser will open at http://127.0.0.1:5055  - keep this window open while you use the chatbot.
echo  Tip: close heavy programs (browsers with many tabs, games) for faster answers on an 8 GB PC.
echo.
start /min cmd /c "timeout /t 40 >nul & start http://127.0.0.1:5055"
".venv311\Scripts\python.exe" app.py
pause
