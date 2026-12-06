"""Free local AI through Ollama (https://ollama.com): no API key, no account, works offline.

The project finds Ollama automatically at http://localhost:11434 and picks an installed model
that can see images (e.g. qwen3-vl, gemma3, llama3.2-vision, llava). If only text models are
installed it still uses one for chat and descriptions, just without looking at the pictures.

One-time setup:   ollama pull qwen3-vl:4b        (about 3 GB; any vision model works)
Optional .env settings:
  OLLAMA_MODEL=qwen3-vl:4b        use this model instead of auto-picking
  OLLAMA_URL=http://localhost:11434
  OLLAMA_MAX_IMAGES=4             keyframes sent per video description (fewer = faster on CPU)
  OLLAMA_CHAT_FRAMES=2            images re-sent with each chat question (0 = none)
  OLLAMA_IMAGE_SIZE=768           longest image side sent to the model
  OLLAMA_TIMEOUT=600              seconds to wait for an answer (CPU-only laptops are slow)
  OLLAMA_NUM_CTX=8192             context window
"""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request

DEFAULT_PULL = "qwen3-vl:4b"
# Preferred vision models, best first (any installed model with the "vision" capability also works)
PREFERRED = ("qwen3-vl", "qwen2.5vl", "gemma3", "gemma4", "llama3.2-vision", "minicpm-v",
             "llava", "granite3.2-vision", "moondream", "bakllava", "llava-phi3")


class OllamaError(Exception):
    pass


def _host() -> str:
    h = (os.getenv("OLLAMA_URL") or os.getenv("OLLAMA_HOST") or "http://localhost:11434").strip().rstrip("/")
    if not h.startswith("http"):
        h = "http://" + h
    h = h.replace("0.0.0.0", "127.0.0.1")  # OLLAMA_HOST=0.0.0.0 is a server bind address, not a URL
    if h.count(":") < 2:  # no port given
        h += ":11434"
    return h


def shrink_jpeg_b64(b64: str, max_side: int) -> str:
    """Re-encode a base64 JPEG so its longest side is <= max_side (faster on CPU)."""
    try:
        import cv2
        import numpy as np
        img = cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return b64
        h, w = img.shape[:2]
        s = max_side / max(h, w)
        if s >= 1:
            return b64
        img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return base64.b64encode(buf.tobytes()).decode() if ok else b64
    except Exception:
        return b64


def pick_evenly(items: list, n: int) -> list:
    if n <= 0:
        return []
    if len(items) <= n:
        return list(items)
    step = len(items) / n
    return [items[int((i + 0.5) * step)] for i in range(n)]


class Ollama:
    def __init__(self):
        self.host = _host()
        self.model_pref = (os.getenv("OLLAMA_MODEL") or "").strip() or None
        self.timeout = float(os.getenv("OLLAMA_TIMEOUT", "600"))
        self.max_images = int(os.getenv("OLLAMA_MAX_IMAGES", "4"))
        self.chat_frames = int(os.getenv("OLLAMA_CHAT_FRAMES", "2"))
        self.image_side = int(os.getenv("OLLAMA_IMAGE_SIZE", "768"))
        self.num_ctx = int(os.getenv("OLLAMA_NUM_CTX", "8192"))
        self.model: str | None = None
        self.vision = False
        self.error: tuple[str, str] | None = ("not_checked", "Ollama not checked yet")
        self._checked = 0.0
        self._caps: dict = {}
        self._think_ok = True
        # Never send localhost requests through a college/company proxy
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    # ------------------------------------------------------------- HTTP helper
    def _req(self, method: str, path: str, body: dict | None = None, timeout: float = 5.0) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.host + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            with self._opener.open(req, timeout=timeout) as r:
                return json.loads(r.read().decode() or "{}")
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")
            try:
                msg = json.loads(msg).get("error", msg)
            except Exception:
                pass
            raise OllamaError(f"Ollama returned HTTP {e.code}: {msg}") from None
        except (urllib.error.URLError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise OllamaError(f"cannot reach Ollama at {self.host} ({reason})") from None

    # ---------------------------------------------------------- model discovery
    def _capabilities(self, name: str):
        if name not in self._caps:
            try:
                self._caps[name] = self._req("POST", "/api/show", {"model": name}, timeout=10).get("capabilities")
            except OllamaError:
                self._caps[name] = None
        return self._caps[name]

    def refresh(self, force: bool = False) -> None:
        """Find Ollama and choose a model. Cached: re-checked every 60 s when found, 15 s when not."""
        now = time.time()
        if not force and now - self._checked < (60 if self.model else 15):
            return
        self._checked = now
        try:
            tags = self._req("GET", "/api/tags", timeout=3)
        except OllamaError as e:
            self.model, self.vision = None, False
            self.error = ("not_running", f"Ollama is not running ({e}). Start the Ollama app, or run: ollama serve")
            return
        names = [m.get("name") or m.get("model") for m in tags.get("models", []) if m.get("name") or m.get("model")]
        caps = {n: self._capabilities(n) for n in names}

        def can_see(n):
            c = caps[n]
            return ("vision" in c) if c is not None else n.lower().startswith(PREFERRED)

        def can_chat(n):
            c = caps[n]
            return ("completion" in c) if c is not None else "embed" not in n.lower()

        if self.model_pref:
            match = [n for n in names if n in (self.model_pref, self.model_pref + ":latest")
                     or n.split(":")[0] == self.model_pref]
            if not match:
                self.model, self.vision = None, False
                self.error = ("model_missing", f"OLLAMA_MODEL={self.model_pref} is not installed. "
                                               f"Run: ollama pull {self.model_pref}")
                return
            self.model, self.vision, self.error = match[0], can_see(match[0]), None
            return

        def rank(n):
            return next((i for i, p in enumerate(PREFERRED) if n.lower().startswith(p)), len(PREFERRED))

        seeing = sorted([n for n in names if can_see(n)], key=rank)
        if seeing:
            self.model, self.vision, self.error = seeing[0], True, None
            return
        talking = [n for n in names if can_chat(n)]
        if talking:  # text-only model: still useful for chat and wording the detector results
            self.model, self.vision, self.error = talking[0], False, None
            return
        self.model, self.vision = None, False
        self.error = ("no_model", f"Ollama is running but has no chat model installed. Run: ollama pull {DEFAULT_PULL}")

    @property
    def available(self) -> bool:
        self.refresh()
        return self.model is not None

    def status(self) -> str:
        self.refresh()
        if self.model and self.vision:
            return f"Free local AI: Ollama model {self.model} (sees images, no key needed)."
        if self.model:
            return (f"Free local AI: Ollama model {self.model} (text only - it can't look at the pictures; "
                    f"for image descriptions run: ollama pull {DEFAULT_PULL}).")
        return self.error[1] if self.error else "Ollama not available."

    # ------------------------------------------------------------------- calls
    def chat(self, messages: list, schema: dict | None = None, max_tokens: int = 800) -> str:
        if not self.available:
            raise OllamaError(self.status())
        body = {"model": self.model, "messages": messages, "stream": False, "keep_alive": "15m",
                "options": {"temperature": 0.2, "num_predict": max_tokens, "num_ctx": self.num_ctx}}
        if schema:
            body["format"] = schema
        if self._think_ok:
            body["think"] = False  # skip "thinking" on reasoning models: much faster on CPU
        try:
            r = self._req("POST", "/api/chat", body, timeout=self.timeout)
        except OllamaError as e:
            if "think" in str(e).lower() and self._think_ok:  # model doesn't accept the think option
                self._think_ok = False
                body.pop("think", None)
                r = self._req("POST", "/api/chat", body, timeout=self.timeout)
            else:
                if "not found" in str(e).lower():
                    self._checked = 0  # model was removed: re-discover next time
                raise
        return ((r.get("message") or {}).get("content") or "").strip()

    def check(self) -> dict:
        """Find Ollama and run a tiny prompt (the first call also loads the model into memory)."""
        self.refresh(force=True)
        if not self.model:
            return {"ok": False, "reason": self.error[0] if self.error else "unavailable", "message": self.status()}
        try:
            t0 = time.time()
            self.chat([{"role": "user", "content": "Reply with the single word OK."}], max_tokens=5)
            return {"ok": True, "reason": "connected_local", "model": self.model, "vision": self.vision,
                    "seconds": round(time.time() - t0, 1), "message": self.status()}
        except OllamaError as e:
            return {"ok": False, "reason": "local_error", "message": f"Ollama model {self.model} failed: {e}"}
