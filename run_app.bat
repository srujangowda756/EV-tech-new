@echo off
echo Starting EV Diagnostic Assistant...
cd /d "%~dp0"
call .venv\Scripts\activate
streamlit run app.py
pause
