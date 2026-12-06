"""chatbot.py: settings, provider choice, structured reports, offline answers, Claude path (faked)."""
import os

import pytest

import chatbot as C
from fakes import FakeClaude


@pytest.fixture
def bot():
    b = C.ProjectChatbot()
    assert b.provider == "offline"  # conftest: no key, Ollama on a closed port
    return b


def claude_bot(**kw):
    b = C.ProjectChatbot()
    b.api_key, b._client, b.setup_error = "sk-ant-test-1234", FakeClaude(**kw), None
    return b


DET = {"confidence": 0.5, "results": {
    "YOLOv8": {"person_count": 3, "counts": {"person": 3, "bus": 1}, "latency_ms": 95.0, "detections": []},
    "SSD": {"person_count": 3, "counts": {"person": 3, "bus": 1}, "latency_ms": 760.0, "detections": []},
    "Faster R-CNN": {"person_count": 4, "counts": {"person": 4, "bus": 1}, "latency_ms": 4500.0, "detections": []}}}

VIDEO = {"mode": "tracked", "video": {"duration_s": 79.5, "width": 768, "height": 576}, "unique_people": 12,
         "peak_people_in_frame": 8, "params": {"radius_px": 144.0, "dwell_seconds": 10},
         "events": [{"track_id": 2, "start_s": 15.8, "flagged_at_s": 25.8}], "movement_events": [],
         "scene": {"keyframes_analyzed": 8, "peak_people_in_keyframe": 7, "busiest_keyframe_s": 24.8,
                   "objects": {"person": {"max_in_frame": 7, "keyframes_seen": 8}, "car": {"max_in_frame": 1, "keyframes_seen": 2}},
                   "keyframes": []}}


# ------------------------------------------------------------------ settings
@pytest.mark.parametrize("raw,clean", [(None, None), ("", None), ("  ", None), (' "sk-ant-x" ', "sk-ant-x"), ("'abc'", "abc")])
def test_clean(raw, clean):
    assert C._clean(raw) == clean


def test_load_env_file(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('# comment\nexport PDSAR_A="one"\nPDSAR_B=two\nPDSAR_C=from-file\nnot a setting\n', encoding="utf-8")
    monkeypatch.delenv("PDSAR_A", raising=False)
    monkeypatch.delenv("PDSAR_B", raising=False)
    monkeypatch.setenv("PDSAR_C", "from-env")
    C.load_env_file(str(env))
    assert os.environ["PDSAR_A"] == "one" and os.environ["PDSAR_B"] == "two"
    assert os.environ["PDSAR_C"] == "from-env"  # existing variables win


def test_load_env_file_missing_is_fine(tmp_path):
    C.load_env_file(str(tmp_path / "nope.env"))


def test_save_api_key_replaces_old_key(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("OTHER=1\nANTHROPIC_API_KEY=sk-ant-old\n", encoding="utf-8")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    C.save_api_key(' "sk-ant-new" ', str(env))
    text = env.read_text(encoding="utf-8")
    assert "OTHER=1" in text and "sk-ant-old" not in text and "ANTHROPIC_API_KEY=sk-ant-new" in text
    assert os.environ["ANTHROPIC_API_KEY"] == "sk-ant-new"


def test_placeholder_key_is_ignored():
    b = C.ProjectChatbot(api_key="sk-ant-...")
    assert b.api_key is None and b.setup_error == "no_key"


def test_default_model_and_override(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    assert C.ProjectChatbot().model == "claude-haiku-5-5"
    assert C.ProjectChatbot(model="claude-sonnet-5-5").model == "claude-sonnet-5-5"


# ------------------------------------------------------------------ provider choice
def test_offline_status_explains_why(bot):
    assert not bot.online
    msg = bot.status_message()
    assert "offline" in msg.lower() and "Ollama is not running" in msg and "no API key" in msg


def test_claude_preferred_when_configured():
    b = claude_bot()
    assert b.provider == "anthropic:" + b.model and b.online
    assert "key ...1234" in b.status_message()


def test_ai_provider_offline_forces_offline(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "offline")
    b = claude_bot()
    assert b.provider == "offline"


def test_non_standard_key_prefix_warns():
    b = claude_bot()
    b.api_key = "abc123"
    assert "normally start with 'sk-ant-'" in b._claude_status()


# ------------------------------------------------------------------ structured report
def test_normalize_non_dict_uses_fallback_text():
    r = C._normalize_report(None, "plain words")
    assert r["description"] == "plain words" and r["overall_risk"] is None and r["suspicious_activities"] is None


def test_normalize_cleans_fields():
    r = C._normalize_report({"description": " ok ", "people_count": "4", "overall_risk": "MEDIUM",
                             "suspicious_activities": [{"type": "fall", "severity": "HIGH", "time_s": "9.456"},
                                                       {"type": "bag", "severity": "weird", "time_s": "soon"},
                                                       {"severity": "low"}, "junk"]})
    assert r["description"] == "ok" and r["people_count"] == 4 and r["overall_risk"] == "medium"
    assert [a["type"] for a in r["suspicious_activities"]] == ["fall", "bag"]
    assert r["suspicious_activities"][0] == {"type": "fall", "severity": "high", "time_s": 9.46, "detail": "fall"}
    assert r["suspicious_activities"][1]["severity"] == "low" and "time_s" not in r["suspicious_activities"][1]


def test_normalize_risk_from_activities_when_missing_or_contradictory():
    acts = [{"type": "a", "severity": "low"}, {"type": "b", "severity": "medium"}]
    assert C._normalize_report({"suspicious_activities": acts})["overall_risk"] == "medium"
    assert C._normalize_report({"suspicious_activities": acts, "overall_risk": "none"})["overall_risk"] == "medium"
    assert C._normalize_report({"suspicious_activities": [], "overall_risk": "bogus"})["overall_risk"] == "none"


def test_normalize_bad_people_count():
    assert C._normalize_report({"people_count": "many"})["people_count"] is None


# ------------------------------------------------------------------ merging rule flags and AI check
RULES = [{"type": "loitering", "severity": "medium", "detail": "ID 2"}]


def test_merge_rules_only():
    m = C.merge_suspicious(RULES, {})
    assert m["overall_risk"] == "medium" and m["checked_by"].startswith("rules only")
    assert m["flags"][0]["source"] == "rules" and "possible loitering" in m["summary"]


def test_merge_ai_overrides_risk_and_adds_flags():
    ai = {"provider": "anthropic:claude-haiku-5-5", "overall_risk": "none", "suspicious_activities": []}
    m = C.merge_suspicious(RULES, ai)
    assert m["overall_risk"] == "none" and m["rule_risk"] == "medium" and m["ai_risk"] == "none"
    assert m["checked_by"] == "rules + Claude" and m["summary"] == "No suspicious activity detected."
    ai2 = {"provider": "ollama:qwen3-vl:4b", "overall_risk": "high",
           "suspicious_activities": [{"type": "fight", "severity": "high", "detail": "two people"}]}
    m2 = C.merge_suspicious([], ai2)
    assert m2["checked_by"] == "rules + local AI (qwen3-vl:4b)" and m2["flags"][0]["source"] == "ai"
    assert m2["summary"] == "High risk: fight."


def test_risk_summary_deduplicates_names():
    flags = [{"type": "running"}, {"type": "running"}, {"type": "crowd"}]
    assert C._risk_summary("low", flags) == "Low risk: person running / moving fast, crowd / gathering."


def test_suspicious_text():
    assert "Nothing suspicious" in C.suspicious_text(C.merge_suspicious([], {}), "video")
    t = C.suspicious_text(C.merge_suspicious(RULES, {}), "video")
    assert "**medium**" in t and "possible loitering" in t and "not proof" in t


# ------------------------------------------------------------------ offline descriptions
@pytest.mark.parametrize("count,label,text", [(1, "person", "1 person"), (3, "person", "3 people"), (2, "bus", "2 buses"),
                                              (2, "car", "2 cars"), (2, "knife", "2 knives"), (2, "sheep", "2 sheep")])
def test_plurals(count, label, text):
    assert C._n(count, label) == text


def test_offline_description_image():
    s = C.offline_description({"objects": {"person": 3, "bus": 1, "car": 2}, "image": {"width": 810, "height": 1080},
                               "rule_flags": []}, "image")
    assert s.startswith("The 810x1080 photo shows 3 people, along with 1 bus and 2 cars.")
    assert "found nothing suspicious" in s and "Offline summary" in s


def test_offline_description_empty_image():
    s = C.offline_description({"objects": {}, "rule_flags": None}, "image")
    assert "found no people or objects" in s


def test_offline_description_video_tracked_and_speech():
    facts = dict(VIDEO, rule_flags=[{"type": "loitering", "severity": "medium", "time_s": 25.8, "track_id": 2}],
                 speech={"segments": [{"start": 1, "end": 2, "text": "hola"}], "language_name": "Spanish", "text_en": "hello"})
    s = C.offline_description(facts, "video")
    assert "12 tracked people" in s and "at most 8" in s and "1 car" in s and "24.8 s" in s
    assert 'Speech (Spanish, 1 lines): "hello"' in s and "possible loitering (ID 2) at 25.8 s (medium)" in s


def test_offline_description_quick_video_no_audio():
    facts = {"video": {"duration_s": 10, "width": 640, "height": 360}, "unique_people": None,
             "scene": {"peak_people_in_keyframe": 2, "objects": {}, "keyframes": [{"t": 1.0, "counts": {"person": 2}}]},
             "speech": {"has_audio": False}, "rule_flags": []}
    s = C.offline_description(facts, "video")
    assert "showed up to 2 people at once" in s and "1.0 s – 2 people" in s and "no audio" in s


# ------------------------------------------------------------------ offline chat answers
def ask(bot, q, **ctx):
    return bot._offline(q, ctx)


def test_offline_greeting(bot):
    assert ask(bot, "hello").startswith("Hi!")


def test_offline_nothing_uploaded(bot):
    assert "Nothing has been uploaded" in ask(bot, "describe it")
    assert "don't have any results" in ask(bot, "what about this?")


def test_offline_describe_photo_from_comparison(bot):
    a = ask(bot, "describe the photo", detection=DET, last="image")
    assert a.startswith("Detections — YOLOv8: 3 person, 1 bus") and "POST /describe-image" in a


def test_offline_describe_uses_ai_description(bot):
    assert ask(bot, "what is happening in the video?", video=dict(VIDEO, ai_description="A busy street."),
               last="video") == "A busy street."


def test_offline_people_counts(bot):
    assert "Faster R-CNN: 4" in ask(bot, "how many people?", detection=DET, last="image")
    a = ask(bot, "how many people were there?", video=VIDEO, last="video")
    assert a.startswith("12 people were tracked across the 79.5 s video") and "busiest around 24.8 s" in a


def test_offline_fastest_model(bot):
    a = ask(bot, "which model was fastest?", detection=DET, last="image")
    assert a == ("On this image: YOLOv8 95 ms, SSD 760 ms, Faster R-CNN 4500 ms. YOLOv8 was fastest; "
                 "Faster R-CNN was slowest.")


def test_offline_compare_models(bot):
    a = ask(bot, "compare the models", detection=DET, last="image")
    assert "Faster R-CNN found 5 objects (4 people)" in a and "YOLOv8 is the practical choice" in a


def test_offline_loitering_answers(bot):
    assert "No video has been analysed yet" in ask(bot, "was anyone loitering?")
    quick = {"mode": "quick", "video": {"duration_s": 5}, "unique_people": None}
    assert "quick mode" in ask(bot, "was anyone loitering?", video=quick, last="video")
    a = ask(bot, "was anyone loitering?", video=VIDEO, last="video")
    assert "1 possible loitering event(s): ID 2 from 15.8 s (flagged at 25.8 s)" in a


def test_offline_suspicious_answers(bot):
    assert "only run through the model comparison" in ask(bot, "anything suspicious?", detection=DET, last="image")
    vid = dict(VIDEO, suspicious_activity=C.merge_suspicious(RULES, {}))
    assert "Overall risk for the video: **medium**" in ask(bot, "is it safe?", video=vid, last="video")


def test_offline_model_and_api_questions(bot):
    assert "two-stage detector" in ask(bot, "how does faster rcnn work?")
    assert "anchor-free" in ask(bot, "explain yolo")
    assert "POST /detect" in ask(bot, "which api endpoints are there?")


def test_offline_vehicle_question(bot):
    a = ask(bot, "which vehicles did you see?", video=VIDEO, last="video")
    assert a.startswith("Vehicles seen in the video: 1 car")


def test_offline_speech_answers(bot):
    assert "No speech has been transcribed" in ask(bot, "what did they say?")
    sp = {"available": True, "has_audio": True, "language": "te", "language_name": "Telugu", "model": "small", "translated": True,
          "segments": [{"start": 0.5, "end": 2.1, "text": "నమస్కారం", "text_en": "Hello"}]}
    a = ask(bot, "what are they talking about?", speech=sp, last="speech")
    assert "Speech in Telugu (1 line" in a and '[0.5s] నమస్కారం — "Hello"' in a


def test_reply_offline_provider(bot):
    out = bot.reply("hello", {})
    assert out["provider"] == "offline" and "warning" not in out


# ------------------------------------------------------------------ Claude path (fake client)
def test_claude_describe_structured_report():
    b = claude_bot(tool_input={"description": "**Scene** street", "people_count": 4, "people_count_note": "one more",
                               "suspicious_activities": [], "overall_risk": "none"})
    out = b.describe([("Uploaded photo:", "QUJD")], {"person_count": 3, "rule_flags": []}, "image")
    assert out["provider"] == "anthropic:" + b.model and out["people_count"] == 4 and out["overall_risk"] == "none"
    call = b._client.calls[0]
    assert call["tool_choice"] == {"type": "tool", "name": "surveillance_report"}
    blocks = call["messages"][0]["content"]
    assert blocks[0] == {"type": "text", "text": "Uploaded photo:"} and blocks[1]["type"] == "image"
    assert "Object detector output" in blocks[-1]["text"]


def test_claude_video_prompt_includes_speech():
    b = claude_bot(tool_input={"description": "d", "people_count": 1, "suspicious_activities": [], "overall_risk": "none"})
    facts = dict(VIDEO, rule_flags=[], speech={"available": True, "has_audio": True, "language_name": "English",
                                                "segments": [{"start": 1.0, "end": 2.0, "text": "watch out"}]})
    b.describe([("Keyframe 1/1 at 1.0 s:", "QUJD")], facts, "video")
    prompt = b._client.calls[0]["messages"][0]["content"][-1]["text"]
    assert "keyframes sampled evenly from a 79.5 s video" in prompt and "[1.0-2.0 s] watch out" in prompt


def test_claude_chat_reattaches_frames_and_history():
    b = claude_bot(text="The car is red.")
    hist = [{"role": "user", "content": f"q{i}"} if i % 2 == 0 else {"role": "assistant", "content": f"a{i}"} for i in range(14)]
    out = b.reply("what colour is the car?", {"frames": [("The uploaded photo:", "QUJD")], "detection": DET}, hist)
    assert out == {"reply": "The car is red.", "provider": "anthropic:" + b.model}
    msgs = b._client.calls[0]["messages"]
    assert len(msgs) == 11  # last 10 history messages + the question
    assert msgs[-1]["content"][1]["type"] == "image" and "<latest_results>" in msgs[-1]["content"][-1]["text"]


def test_claude_failure_falls_back_to_offline_with_warning():
    b = claude_bot(error=RuntimeError("boom"))
    out = b.reply("hello", {})
    assert out["provider"] == "offline" and "Claude failed" in out["warning"] and "boom" in out["warning"]
    d = b.describe([("x", "QUJD")], {"objects": {}, "rule_flags": []}, "image")
    assert d["provider"] == "offline" and "Used the offline summary" in d["warning"]


def test_describe_offline_warning_explains_status(bot):
    d = bot.describe([("x", "QUJD")], {"objects": {"person": 1}, "rule_flags": []}, "image")
    assert d["provider"] == "offline" and d["people_count"] is None and "Ollama is not running" in d["warning"]


# ------------------------------------------------------------------ error explanations
def _status_error(cls, code, msg="error"):
    import httpx
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls(msg, response=httpx.Response(code, request=req), body=None)


@pytest.mark.parametrize("name,code,msg,reason", [
    ("AuthenticationError", 401, "invalid x-api-key", "invalid_key"),
    ("PermissionDeniedError", 403, "forbidden", "permission_denied"),
    ("NotFoundError", 404, "model not found", "model_not_found"),
    ("RateLimitError", 429, "slow down", "rate_limited"),
    ("BadRequestError", 400, "Your credit balance is too low", "no_credit"),
    ("BadRequestError", 400, "messages: field required", "bad_request"),
    ("InternalServerError", 500, "overloaded", "http_500"),
])
def test_explain_status_errors(bot, name, code, msg, reason):
    import anthropic
    assert bot.explain_error(_status_error(getattr(anthropic, name), code, msg))["reason"] == reason


def test_explain_connection_errors(bot):
    import anthropic
    import httpx
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    assert bot.explain_error(anthropic.APIConnectionError(request=req))["reason"] == "no_internet"
    assert bot.explain_error(anthropic.APITimeoutError(request=req))["reason"] == "no_internet"


def test_explain_other_errors(bot):
    assert bot.explain_error(ValueError("odd"))["reason"] == "error"
    assert bot.explain_error(C.OllamaError("down"))["reason"] == "local_error"


def test_check_connection_offline(bot):
    res = bot.check_connection()
    assert res["ok"] is False and res["message"].startswith("No AI connected.")
    assert res["claude"]["reason"] == "no_key" and res["local_ai"]["reason"] == "not_running"


def test_check_connection_claude_ok():
    res = claude_bot().check_connection()
    assert res["ok"] is True and res["reason"] == "connected" and res["claude"]["ok"] is True


# ------------------------------------------------------------------ context trimming
def test_trim_removes_images_and_limits_sizes():
    ctx = {"frames": [("x", "b64")],
           "detection": {"results": {"YOLOv8": {"detections": list(range(40)), "image_base64": "zzz"}}},
           "image": {"image_base64": "zzz", "detections": list(range(30))},
           "video": {"tracks": list(range(100)), "timeline": [1, 2], "video_url": "/videos/x.mp4",
                     "events": [{"snapshot_jpeg_base64": "zzz"}],
                     "speech": {"segments": list(range(80)), "text": "t", "text_en": "e"}}}
    t = C._trim(ctx)
    assert "frames" not in t and "image_base64" not in t["detection"]["results"]["YOLOv8"]
    assert len(t["detection"]["results"]["YOLOv8"]["detections"]) == 15 and len(t["image"]["detections"]) == 15
    assert len(t["video"]["tracks"]) == 40 and "timeline" not in t["video"] and "video_url" not in t["video"]
    assert t["video"]["events"] == [{}] and len(t["video"]["speech"]["segments"]) == 60 and "text" not in t["video"]["speech"]
    assert ctx["frames"] and "image_base64" in ctx["image"]  # the original is not modified
