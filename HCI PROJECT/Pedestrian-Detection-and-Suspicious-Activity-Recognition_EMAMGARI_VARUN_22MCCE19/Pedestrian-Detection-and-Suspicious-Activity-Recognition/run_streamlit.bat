@echo off
REM Optional: the older Streamlit interface. Run run.bat once first to install packages.
cd /d "%~dp0"
call .venv\Scripts\activate.bat
REM Start Ollama (free local AI) if it is installed but not running
where ollama >nul 2>nul && (ollama list >nul 2>nul || (start "" /min ollama serve & timeout /t 5 /nobreak >nul))
streamlit run app.py
pause
