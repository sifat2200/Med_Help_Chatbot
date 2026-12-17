@echo off
title MedHelp - rebuild knowledge base
cd /d "%~dp0"
echo Reading every PDF in data\ (scanned pages are OCR'd), then building the search index. This can take 10-20 minutes.
".venv311\Scripts\python.exe" -u store_index.py --no-pinecone
echo.
echo Done. Restart MedHelp (start_medhelp.bat) to use the new index.
pause
