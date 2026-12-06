"""local_ai.py (Ollama client) and the chatbot's Ollama path, against a fake Ollama server."""
import base64
import json

import cv2
import numpy as np
import pytest

import chatbot as C
import local_ai as L


# ------------------------------------------------------------------ helpers
@pytest.mark.parametrize("value,expected", [
    (None, "http://localhost:11434"),
    ("localhost:11434", "http://localhost:11434"),
    ("0.0.0.0", "http://127.0.0.1:11434"),
    ("http://192.168.1.5:9999/", "http://192.168.1.5:9999"),
    ("myserver", "http://myserver:11434"),
])
def test_host_parsing(monkeypatch, value, expected):
    monkeypatch.delenv("OLLAMA_URL", raising=False)
    if value is None:
        monkeypatch.delenv("OLLAMA_HOST", raising=False)
    else:
        monkeypatch.setenv("OLLAMA_HOST", value)
    assert L._host() == expected


@pytest.mark.parametrize("items,n,expected", [
    ([1, 2, 3, 4, 5, 6, 7, 8], 4, [2, 4, 6, 8]),
    ([1, 2, 3], 5, [1, 2, 3]),
    ([1, 2, 3], 0, []),
    (list(range(10)), 1, [5]),
])
def test_pick_evenly(items, n, expected):
    assert L.pick_evenly(items, n) == expected


def _jpeg_b64(w, h):
    ok, buf = cv2.imencode(".jpg", np.full((h, w, 3), 128, np.uint8))
    return base64.b64encode(buf.tobytes()).decode()


def test_shrink_jpeg_b64():
    out = L.shrink_jpeg_b64(_jpeg_b64(1600, 900), 400)
    img = cv2.imdecode(np.frombuffer(base64.b64decode(out), np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[:2] == (225, 400)


def test_shrink_keeps_small_and_invalid_images():
    small = _jpeg_b64(200, 100)
    assert L.shrink_jpeg_b64(small, 400) == small
    assert L.shrink_jpeg_b64("bm90IGFuIGltYWdl", 400) == "bm90IGFuIGltYWdl"


# ------------------------------------------------------------------ discovery
def test_not_running():
    o = L.Ollama()  # conftest points OLLAMA_URL at a closed port
    assert o.available is False and o.error[0] == "not_running"
    assert "ollama serve" in o.status()
    assert o.check()["reason"] == "not_running"


def test_picks_preferred_vision_model(fake_ollama):
    fake_ollama.state["models"] = {"llava:7b": ["completion", "vision"], "llama3.2:3b": ["completion"],
                                   "qwen3-vl:4b": ["completion", "vision"]}
    o = L.Ollama()
    assert o.available and o.model == "qwen3-vl:4b" and o.vision is True
    assert "sees images" in o.status()


def test_unknown_model_with_vision_capability(fake_ollama):
    fake_ollama.state["models"] = {"my-custom-vlm:latest": ["completion", "vision"], "phi3:mini": ["completion"]}
    o = L.Ollama()
    o.refresh()
    assert o.model == "my-custom-vlm:latest" and o.vision


def test_text_only_model_still_used(fake_ollama):
    fake_ollama.state["models"] = {"llama3.2:3b": ["completion"]}
    o = L.Ollama()
    assert o.available
    assert o.model == "llama3.2:3b" and o.vision is False
    assert "text only" in o.status() and "ollama pull qwen3-vl:4b" in o.status()


def test_only_embedding_model(fake_ollama):
    fake_ollama.state["models"] = {"nomic-embed-text:latest": ["embedding"]}
    o = L.Ollama()
    assert not o.available and o.error[0] == "no_model"


def test_capabilities_unknown_falls_back_to_name(fake_ollama):
    fake_ollama.state["models"] = {"gemma3:4b": None}  # /api/show fails: guess from the name
    o = L.Ollama()
    assert o.available
    assert o.model == "gemma3:4b" and o.vision is True


def test_ollama_model_setting(fake_ollama, monkeypatch):
    fake_ollama.state["models"] = {"qwen3-vl:4b": ["completion", "vision"], "llama3.2:3b": ["completion"]}
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.2")
    o = L.Ollama()
    assert o.available
    assert o.model == "llama3.2:3b" and o.vision is False
    monkeypatch.setenv("OLLAMA_MODEL", "minicpm-v")
    o2 = L.Ollama()
    assert not o2.available and o2.error[0] == "model_missing" and "ollama pull minicpm-v" in o2.status()


def test_refresh_is_cached(fake_ollama):
    o = L.Ollama()
    assert o.available
    n = len(fake_ollama.requests)
    assert o.available and len(fake_ollama.requests) == n  # no new request within 60 s
    o.refresh(force=True)
    assert len(fake_ollama.requests) > n


# ------------------------------------------------------------------ chat calls
def test_chat_sends_options_and_returns_text(fake_ollama):
    fake_ollama.state["reply"] = "  Two people are crossing.  "
    o = L.Ollama()
    text = o.chat([{"role": "user", "content": "hi"}], schema={"type": "object"}, max_tokens=50)
    assert text == "Two people are crossing."
    body = fake_ollama.chats()[-1]
    assert body["model"] == "qwen3-vl:4b" and body["stream"] is False and body["think"] is False
    assert body["format"] == {"type": "object"} and body["options"]["num_predict"] == 50


def test_chat_retries_without_think(fake_ollama):
    fake_ollama.state["no_think"] = True
    o = L.Ollama()
    assert o.chat([{"role": "user", "content": "hi"}]) == "OK"
    assert o._think_ok is False and "think" not in fake_ollama.chats()[-1]


def test_chat_http_error(fake_ollama):
    fake_ollama.state["fail"] = 500
    o = L.Ollama()
    with pytest.raises(L.OllamaError, match="HTTP 500"):
        o.chat([{"role": "user", "content": "hi"}])


def test_check_ok(fake_ollama):
    res = L.Ollama().check()
    assert res["ok"] and res["reason"] == "connected_local" and res["vision"] is True and res["seconds"] >= 0


# ------------------------------------------------------------------ chatbot through Ollama
REPORT = {"description": "**Scene** A street.", "people_count": 3, "people_count_note": "Same as the detector.",
          "suspicious_activities": [{"type": "unattended bag", "severity": "medium", "detail": "red suitcase"}],
          "overall_risk": "medium"}


def test_chatbot_describe_with_local_vision(fake_ollama):
    fake_ollama.state["reply"] = json.dumps(REPORT)
    bot = C.ProjectChatbot()
    assert bot.provider == "ollama:qwen3-vl:4b"
    images = [(f"Keyframe {i}:", _jpeg_b64(1600, 900)) for i in range(8)]
    out = bot.describe(images, {"video": {"duration_s": 20}, "rule_flags": []}, "video")
    assert out["provider"] == "ollama:qwen3-vl:4b" and out["people_count"] == 3 and out["overall_risk"] == "medium"
    body = fake_ollama.chats()[-1]
    user = body["messages"][-1]
    assert len(user["images"]) == 4  # OLLAMA_MAX_IMAGES default
    assert "Reply with only a JSON object" in user["content"] and body["format"]["type"] == "object"
    assert C.merge_suspicious([], out)["checked_by"] == "rules + local AI (qwen3-vl:4b)"


def test_chatbot_describe_parses_json_wrapped_in_text(fake_ollama):
    fake_ollama.state["reply"] = "Here you go:\n" + json.dumps(REPORT) + "\nHope this helps."
    out = C.ProjectChatbot().describe([("p", _jpeg_b64(100, 100))], {"rule_flags": []}, "image")
    assert out["people_count"] == 3


def test_chatbot_text_only_model_describes_from_detector(fake_ollama):
    fake_ollama.state["models"] = {"llama3.2:3b": ["completion"]}
    fake_ollama.state["reply"] = json.dumps(REPORT)
    out = C.ProjectChatbot().describe([("p", _jpeg_b64(100, 100))], {"rule_flags": []}, "image")
    user = fake_ollama.chats()[-1]["messages"][-1]
    assert "images" not in user and "You cannot see the images" in user["content"]
    assert "text only" in out["warning"]


def test_chatbot_chat_with_local_ai(fake_ollama):
    fake_ollama.state["reply"] = "YOLOv8 was fastest."
    out = C.ProjectChatbot().reply("which model was fastest?", {"frames": [("photo", _jpeg_b64(300, 200))] * 3},
                                   [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}])
    assert out == {"reply": "YOLOv8 was fastest.", "provider": "ollama:qwen3-vl:4b"}
    msgs = fake_ollama.chats()[-1]["messages"]
    assert msgs[0]["role"] == "system" and len(msgs[-1]["images"]) == 2  # OLLAMA_CHAT_FRAMES default


def test_chatbot_local_failure_falls_back_offline(fake_ollama):
    fake_ollama.state["fail"] = 500
    bot = C.ProjectChatbot()
    out = bot.reply("hello", {})
    assert out["provider"] == "offline" and "Local AI (Ollama qwen3-vl:4b) failed" in out["warning"]
    d = bot.describe([("p", _jpeg_b64(100, 100))], {"objects": {}, "rule_flags": []}, "image")
    assert d["provider"] == "offline" and "Used the offline summary" in d["warning"]


def test_chatbot_empty_local_answer_falls_back(fake_ollama):
    fake_ollama.state["reply"] = "   "
    out = C.ProjectChatbot().reply("hello", {})
    assert out["provider"] == "offline" and "empty answer" in out["warning"]


def test_check_connection_reports_local_ai(fake_ollama):
    res = C.ProjectChatbot().check_connection()
    assert res["ok"] and res["reason"] == "connected_local" and "First answer took" in res["message"]
