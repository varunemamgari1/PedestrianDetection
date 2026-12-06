"""speech.py: audio decoding, transcription (fake Whisper), translation alignment, speech rules."""
import pytest

import media
import speech as S


# ------------------------------------------------------------------ settings and status
def test_languages_include_indian_languages():
    for code, name in {"en": "English", "hi": "Hindi", "te": "Telugu", "ta": "Tamil", "kn": "Kannada", "ml": "Malayalam"}.items():
        assert S.LANGUAGES[code] == name


def test_model_name(monkeypatch):
    monkeypatch.delenv("WHISPER_MODEL", raising=False)
    assert S.model_name() == "small"
    monkeypatch.setenv("WHISPER_MODEL", " medium ")
    assert S.model_name() == "medium"


def test_device_choice(monkeypatch):
    monkeypatch.setenv("WHISPER_DEVICE", "cpu")
    assert S._device() == ("cpu", "int8")
    monkeypatch.setenv("WHISPER_DEVICE", "cuda")
    assert S._device() == ("cuda", "float16")


def test_status_fields():
    st = S.status()
    assert set(st) == {"engine", "installed", "model", "device", "loaded", "error"}
    assert st["engine"] == "faster-whisper" and st["loaded"] is False


def test_model_load_error_is_reported_and_retried(monkeypatch):
    assert S.get_model("small") is None
    assert "real Whisper disabled in tests" in S.status()["error"]
    calls = []
    monkeypatch.setattr(S, "_load_model", lambda name: calls.append(name) or "MODEL")
    assert S.get_model("small") is None and calls == []      # within the 60 s retry window
    S._errors["small"] = (0, "old error")                      # pretend the error is old
    assert S.get_model("small") == "MODEL" and calls == ["small"]
    assert S.status()["error"] is None


# ------------------------------------------------------------------ audio
def test_has_audio(tone_wav, static_video):
    assert S.has_audio(tone_wav) is True
    assert S.has_audio(static_video) is False


def test_has_audio_unreadable_file():
    with pytest.raises(ValueError):
        S.has_audio(media.corrupt_file("broken.wav"))


def test_load_audio_resamples_to_16k(tone_wav):
    a = S.load_audio(tone_wav)
    assert a.dtype.name == "float32" and abs(len(a) - 3 * S.SAMPLE_RATE) <= 400
    assert 0.2 < abs(a).max() <= 1.0


def test_load_audio_max_seconds(tone_wav):
    assert len(S.load_audio(tone_wav, max_seconds=1.0)) == S.SAMPLE_RATE


def test_load_audio_from_video(video_with_audio):
    if not video_with_audio:
        pytest.skip("ffmpeg not available to build the sample")
    assert abs(len(S.load_audio(video_with_audio)) - 2 * S.SAMPLE_RATE) < 0.2 * S.SAMPLE_RATE


def test_load_audio_video_without_audio(static_video):
    assert len(S.load_audio(static_video)) == 0


# ------------------------------------------------------------------ transcription
def test_transcribe_video_without_audio(static_video):
    out = S.transcribe(static_video)
    assert out["available"] and out["has_audio"] is False and out["segments"] == [] and "no audio track" in out["note"]


def test_transcribe_unknown_language(tone_wav):
    with pytest.raises(ValueError, match="Unknown language code"):
        S.transcribe(tone_wav, language="xx")


def test_transcribe_model_unavailable(tone_wav):
    out = S.transcribe(tone_wav)
    assert out["available"] is False and out["has_audio"] is True and "disabled in tests" in out["error"]


def test_transcribe_english(tone_wav, fake_whisper):
    out = S.transcribe(tone_wav)
    assert out["available"] and out["has_speech"] and out["language"] == "en" and out["language_name"] == "English"
    assert out["translated"] is False and [s["text"] for s in out["segments"]] == ["Hello, how are you?", "Fine, thank you."]
    assert out["text"] == "Hello, how are you? Fine, thank you." and out["speech_seconds"] == 3.0
    assert len(fake_whisper.calls) == 1 and fake_whisper.calls[0]["vad_filter"] is True


def test_transcribe_telugu_with_translation(tone_wav, fake_whisper):
    fake_whisper.set("te", lines=[(0.5, 2.1, "నమస్కారం, ఎలా ఉన్నారు?"), (2.5, 3.0, "బాగున్నాను")],
                     english=[(0.6, 2.0, "Hello, how are you?"), (2.4, 3.0, "I am fine")])
    out = S.transcribe(tone_wav)
    assert out["language_name"] == "Telugu" and out["translated"] is True
    assert [s["text_en"] for s in out["segments"]] == ["Hello, how are you?", "I am fine"]
    assert out["text_en"] == "Hello, how are you? I am fine"
    assert [c["task"] for c in fake_whisper.calls] == ["transcribe", "translate"]


def test_transcribe_without_translation(tone_wav, fake_whisper):
    fake_whisper.set("hi", lines=[(0.0, 1.0, "नमस्ते")])
    out = S.transcribe(tone_wav, translate=False)
    assert out["translated"] is False and "text_en" not in out["segments"][0] and len(fake_whisper.calls) == 1


def test_forced_language_passed_to_model(tone_wav, fake_whisper, monkeypatch):
    fake_whisper.set("ta", lines=[(0.0, 1.0, "வணக்கம்")], english=[(0.0, 1.0, "Hello")])
    out = S.transcribe(tone_wav, language="TA")
    assert fake_whisper.calls[0]["language"] == "ta" and out["language_forced"] is True
    monkeypatch.setenv("WHISPER_LANGUAGE", "ta")
    S.transcribe(tone_wav)
    assert fake_whisper.calls[-2]["language"] == "ta"


def test_max_seconds_note(tone_wav, fake_whisper):
    out = S.transcribe(tone_wav, max_seconds=1.0)
    assert out["audio_seconds"] == 1.0 and "Only the first 1 s" in out["note"]
    assert fake_whisper.calls[0]["samples"] == S.SAMPLE_RATE


def test_very_short_audio_has_no_speech(fake_whisper):
    short = media.tone_wav("short.wav", seconds=0.2)
    out = S.transcribe(short)
    assert out["has_speech"] is False and fake_whisper.calls == []


def test_silence_detected_as_no_speech(tone_wav, fake_whisper):
    fake_whisper.set("en", lines=[])
    out = S.transcribe(tone_wav)
    assert out["has_speech"] is False and out["segments"] == [] and out["translated"] is False


def test_attach_translation_overlap_and_leftovers():
    orig = [{"start": 0.0, "end": 2.0, "text": "a"}, {"start": 5.0, "end": 7.0, "text": "b"}]
    eng = [{"start": 0.2, "end": 1.8, "text": "A"}, {"start": 3.0, "end": 3.5, "text": "orphan"},
           {"start": 5.5, "end": 6.5, "text": "B"}]
    S._attach_translation(orig, eng)
    assert orig[0]["text_en"] == "A orphan" and orig[1]["text_en"] == "B"


# ------------------------------------------------------------------ speech rules
def _sp(lang, *lines):
    return {"language": lang, "segments": [dict(start=float(i), end=i + 1.0, **ln) for i, ln in enumerate(lines)]}


@pytest.mark.parametrize("text,flag", [
    ("Somebody help! Call the police!", "distress_speech"),
    ("Please let me go", "distress_speech"),
    ("Give me your wallet or else", "threatening_speech"),
    ("I'll kill you", "threatening_speech"),
    ("Don't move!", "threatening_speech"),
])
def test_english_speech_flags(text, flag):
    flags = S.speech_flags(_sp("en", {"text": text}))
    assert flag in [f["type"] for f in flags] and all(f["severity"] == "medium" for f in flags)


@pytest.mark.parametrize("text", ["Let's grab a coffee", "Nice weather today", "Can you help me find the station?"])
def test_ordinary_speech_not_flagged(text):
    flags = S.speech_flags(_sp("en", {"text": text}))
    assert "threatening_speech" not in [f["type"] for f in flags]
    if "help me" not in text.lower():
        assert flags == []


def test_translation_used_for_non_english():
    flags = S.speech_flags(_sp("es", {"text": "¡Ayuda! ¡Llamen a la policía!", "text_en": "Help! Call the police!"}))
    assert flags[0]["type"] == "distress_speech" and "Call the police" in flags[0]["detail"]


def test_native_script_keywords_without_translation():
    flags = S.speech_flags(_sp("te", {"text": "కాపాడండి!"}))
    assert flags and flags[0]["type"] == "distress_speech"
    flags = S.speech_flags(_sp("hi", {"text": "मैं तुम्हें जान से मार दूंगा"}))
    assert flags and flags[0]["type"] == "threatening_speech"


def test_speech_flags_group_lines():
    flags = S.speech_flags(_sp("en", {"text": "help me"}, {"text": "hello"}, {"text": "please help"}))
    assert len(flags) == 1 and flags[0]["seen_at_s"] == [0.0, 2.0] and "+1 more line" in flags[0]["detail"]


def test_speech_flags_empty():
    assert S.speech_flags(None) == [] and S.speech_flags({"segments": []}) == []


# ------------------------------------------------------------------ prompt text
def test_speech_summary_states():
    assert S.speech_summary(None) == "Speech: not transcribed."
    assert "could not be transcribed" in S.speech_summary({"available": False, "error": "x"})
    assert "no audio track" in S.speech_summary({"has_audio": False})
    assert "no speech was detected" in S.speech_summary({"has_audio": True, "segments": []})


def test_speech_summary_lines_and_limit():
    sp = {"has_audio": True, "model": "small", "language_name": "Hindi", "language_probability": 0.9, "translated": True,
          "segments": [{"start": i, "end": i + 1, "text": f"line {i}", "text_en": f"EN {i}"} for i in range(200)]}
    s = S.speech_summary(sp, limit=500)
    assert s.startswith("Speech transcript (Whisper small, detected language: Hindi 0.9, with English translation):")
    assert "[0.0-1.0 s] line 0  /  EN: EN 0" in s and "more lines not shown" in s and len(s) < 700
