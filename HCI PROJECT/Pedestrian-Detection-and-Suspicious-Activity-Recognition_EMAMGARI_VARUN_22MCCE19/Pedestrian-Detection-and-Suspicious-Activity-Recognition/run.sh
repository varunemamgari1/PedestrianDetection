#!/usr/bin/env bash
# macOS / Linux: run "bash run.sh" inside the project folder
set -e
cd "$(dirname "$0")"
PY=$(command -v python3 || command -v python) || { echo "Python not found. Install Python 3.10-3.13."; exit 1; }
[ -d .venv ] || { echo "Creating virtual environment..."; "$PY" -m venv .venv; }
source .venv/bin/activate
echo "Installing packages (first run takes 5-15 minutes)..."
pip install --upgrade pip
pip install -r requirements.txt
# ---- AI: a Claude key in .env is used first; otherwise free local AI through Ollama (no key)
if [ -z "${ANTHROPIC_API_KEY:-}" ] && ! grep -q '^ANTHROPIC_API_KEY=sk-' .env 2>/dev/null; then
  if command -v ollama >/dev/null 2>&1; then
    if ! ollama list >/dev/null 2>&1; then
      echo "Starting Ollama..."; (ollama serve >/dev/null 2>&1 &); sleep 5
    fi
    if ollama list 2>/dev/null | grep -qiE 'qwen3-vl|qwen2.5vl|gemma3|gemma4|llama3.2-vision|llava|minicpm-v|moondream'; then
      echo "Free local AI: Ollama vision model found - no API key needed."
    else
      echo "Ollama has no model that can look at images."
      read -r -p "Download the free vision model qwen3-vl:4b now (about 3 GB, one time)? [y/N] " ans || true
      case "$ans" in [Yy]*) ollama pull qwen3-vl:4b || true ;; esac
    fi
  else
    echo
    echo "AI assistant: for FREE local AI (no key) install Ollama from https://ollama.com/download"
    echo "and run this again. Or paste an Anthropic API key to use Claude (Enter to skip):"
    AKEY=""
    read -r -s AKEY || true
    AKEY="${AKEY//\"/}"
    if [ -n "$AKEY" ]; then
      printf 'ANTHROPIC_API_KEY=%s\n' "$AKEY" >> .env && chmod 600 .env && echo "Saved to .env"
    fi
  fi
fi
echo
echo "Web app : http://localhost:8000"
echo "API docs: http://localhost:8000/docs"
echo "Press Ctrl+C to stop."
( sleep 4; (command -v open >/dev/null && open http://localhost:8000) || (command -v xdg-open >/dev/null && xdg-open http://localhost:8000) ) >/dev/null 2>&1 &
uvicorn api:app --port 8000
