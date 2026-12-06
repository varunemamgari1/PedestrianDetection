@echo off
REM Windows: double-click this file, or run "run.bat" in Command Prompt inside the project folder
cd /d "%~dp0"
where python >nul 2>nul || (echo Python not found. Install Python 3.10-3.13 from python.org and tick "Add to PATH". & pause & exit /b 1)
if not exist .venv ( echo Creating virtual environment... & python -m venv .venv )
call .venv\Scripts\activate.bat
echo Installing packages (first run takes 5-15 minutes)...
python -m pip install --upgrade pip
pip install -r requirements.txt || (echo Install failed. & pause & exit /b 1)

REM ---- AI: a Claude key in .env is used first; otherwise free local AI through Ollama (no key)
if defined ANTHROPIC_API_KEY goto aidone
findstr /b /c:"ANTHROPIC_API_KEY=sk-" .env >nul 2>nul && goto aidone
where ollama >nul 2>nul
if errorlevel 1 goto noollama
ollama list >nul 2>nul
if errorlevel 1 (
  echo Starting Ollama...
  start "" /min ollama serve
  timeout /t 5 /nobreak >nul
)
ollama list | findstr /i "qwen3-vl qwen2.5vl gemma3 gemma4 llama3.2-vision llava minicpm-v moondream" >nul
if not errorlevel 1 (
  echo Free local AI: Ollama vision model found - no API key needed.
  goto aidone
)
echo.
echo Ollama is installed but has no model that can look at images.
choice /c YN /m "Download the free vision model qwen3-vl:4b now (about 3 GB, one time)"
if errorlevel 2 goto aidone
ollama pull qwen3-vl:4b
goto aidone
:noollama
echo.
echo ------------------------------------------------------------
echo  AI assistant: for FREE local AI (no key) install Ollama from
echo  https://ollama.com/download and run this file again.
echo  Or paste an Anthropic API key to use Claude instead.
echo  Press Enter to skip (offline summaries only).
echo ------------------------------------------------------------
set "AKEY="
set /p "AKEY=ANTHROPIC_API_KEY (optional): "
if not defined AKEY goto aidone
set AKEY=%AKEY:"=%
>> .env echo ANTHROPIC_API_KEY=%AKEY%
echo Saved to .env
:aidone
echo.
echo ============================================================
echo  Web app : http://localhost:8000
echo  API docs: http://localhost:8000/docs
echo  Press Ctrl+C in this window to stop.
echo ============================================================
start "" http://localhost:8000
uvicorn api:app --port 8000
pause
