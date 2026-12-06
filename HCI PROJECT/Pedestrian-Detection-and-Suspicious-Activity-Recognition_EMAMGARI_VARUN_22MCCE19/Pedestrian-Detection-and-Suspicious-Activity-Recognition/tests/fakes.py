"""Test doubles: a fake Ollama server, a fake Whisper model and a fake Anthropic client."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace


# ------------------------------------------------------------------------------ Ollama
class FakeOllama:
    """Minimal Ollama HTTP API: GET /api/tags, POST /api/show, POST /api/chat.

    state["models"]  - {name: capabilities list or None (= /api/show fails)}
    state["reply"]   - text returned by /api/chat (str) or a callable(body) -> str
    state["fail"]    - HTTP status to return from /api/chat (e.g. 500), or None
    state["no_think"]- reject requests that contain "think" (like an older model)
    requests         - list of (path, body) received
    """

    def __init__(self):
        self.state = {"models": {"qwen3-vl:4b": ["completion", "vision"]}, "reply": "OK", "fail": None,
                      "no_think": False}
        self.requests: list = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, obj):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                fake.requests.append((self.path, None))
                if self.path == "/api/tags":
                    self._send(200, {"models": [{"name": n, "model": n} for n in fake.state["models"]]})
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                fake.requests.append((self.path, body))
                if self.path == "/api/show":
                    caps = fake.state["models"].get(body.get("model"))
                    if caps is None:
                        self._send(404, {"error": f"model '{body.get('model')}' not found"})
                    else:
                        self._send(200, {"capabilities": caps})
                elif self.path == "/api/chat":
                    if fake.state["fail"]:
                        self._send(fake.state["fail"], {"error": "model crashed"})
                    elif fake.state["no_think"] and "think" in body:
                        self._send(400, {"error": f"\"{body['model']}\" does not support thinking"})
                    else:
                        reply = fake.state["reply"]
                        text = reply(body) if callable(reply) else reply
                        self._send(200, {"message": {"role": "assistant", "content": text}, "done": True})
                else:
                    self._send(404, {"error": "not found"})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def chats(self) -> list:
        return [b for p, b in self.requests if p == "/api/chat"]


# ------------------------------------------------------------------------------ Whisper
class FakeWhisper:
    """Stands in for faster_whisper.WhisperModel: transcribe() returns (segments, info)."""

    def __init__(self):
        self.language = "en"
        self.lines = [(0.5, 2.0, "Hello, how are you?"), (2.5, 4.0, "Fine, thank you.")]
        self.english = None  # translated lines for task="translate"
        self.calls: list = []

    def set(self, language="en", lines=None, english=None):
        self.language = language
        if lines is not None:
            self.lines = lines
        self.english = english
        return self

    def transcribe(self, audio, language=None, task="transcribe", **kw):
        self.calls.append({"language": language, "task": task, "samples": len(audio), **kw})
        lines = self.english if task == "translate" and self.english is not None else self.lines
        segs = [SimpleNamespace(start=s, end=e, text=" " + t) for s, e, t in lines]
        info = SimpleNamespace(language=language or self.language, language_probability=0.97)
        return iter(segs), info


# ------------------------------------------------------------------------------ Anthropic
class FakeClaude:
    """Stands in for anthropic.Anthropic(): records calls to messages.create()."""

    def __init__(self, tool_input=None, text="Claude says hi.", error=None):
        self.calls: list = []
        self.tool_input = tool_input
        self.text = text
        self.error = error
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls.append(kw)
        if self.error:
            raise self.error
        if kw.get("tools") and self.tool_input is not None:
            return SimpleNamespace(content=[SimpleNamespace(type="tool_use", input=self.tool_input)])
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=self.text)])
