"""Speech-to-text for videos and audio files - any language, free, runs on your computer.

Uses faster-whisper (OpenAI Whisper re-implemented on CTranslate2): no API key, works offline
once the model has been downloaded (first use downloads it from Hugging Face).

* transcribe()     - what people say, with timestamps, the detected language and (for
                     non-English speech) an English translation
* speech_flags()   - rule-based flags for cries for help and threats in the transcript
* speech_summary() - compact text version of a transcript for AI prompts

Settings (environment or .env):
  WHISPER_MODEL=small     tiny | base | small | medium | large-v3 | a local model folder
                          (bigger = more accurate, slower; Indian languages work much better
                          with medium or large-v3)
  WHISPER_DEVICE=auto     auto | cpu | cuda
  WHISPER_LANGUAGE=       force a language code (e.g. te, hi, ta, en); empty = auto-detect
  WHISPER_MAX_SECONDS=600 only the first N seconds of audio are transcribed

Whisper does not tell speakers apart, so the transcript is a list of timed lines, not
"person A said / person B said".
"""
from __future__ import annotations

import os
import re
import threading
import time

LANGUAGES = {
    "en": "English", "zh": "Chinese", "de": "German", "es": "Spanish", "ru": "Russian", "ko": "Korean",
    "fr": "French", "ja": "Japanese", "pt": "Portuguese", "tr": "Turkish", "pl": "Polish", "ca": "Catalan",
    "nl": "Dutch", "ar": "Arabic", "sv": "Swedish", "it": "Italian", "id": "Indonesian", "hi": "Hindi",
    "fi": "Finnish", "vi": "Vietnamese", "he": "Hebrew", "uk": "Ukrainian", "el": "Greek", "ms": "Malay",
    "cs": "Czech", "ro": "Romanian", "da": "Danish", "hu": "Hungarian", "ta": "Tamil", "no": "Norwegian",
    "th": "Thai", "ur": "Urdu", "hr": "Croatian", "bg": "Bulgarian", "lt": "Lithuanian", "la": "Latin",
    "mi": "Maori", "ml": "Malayalam", "cy": "Welsh", "sk": "Slovak", "te": "Telugu", "fa": "Persian",
    "lv": "Latvian", "bn": "Bengali", "sr": "Serbian", "az": "Azerbaijani", "sl": "Slovenian",
    "kn": "Kannada", "et": "Estonian", "mk": "Macedonian", "br": "Breton", "eu": "Basque",
    "is": "Icelandic", "hy": "Armenian", "ne": "Nepali", "mn": "Mongolian", "bs": "Bosnian",
    "kk": "Kazakh", "sq": "Albanian", "sw": "Swahili", "gl": "Galician", "mr": "Marathi", "pa": "Punjabi",
    "si": "Sinhala", "km": "Khmer", "sn": "Shona", "yo": "Yoruba", "so": "Somali", "af": "Afrikaans",
    "oc": "Occitan", "ka": "Georgian", "be": "Belarusian", "tg": "Tajik", "sd": "Sindhi", "gu": "Gujarati",
    "am": "Amharic", "yi": "Yiddish", "lo": "Lao", "uz": "Uzbek", "fo": "Faroese", "ht": "Haitian Creole",
    "ps": "Pashto", "tk": "Turkmen", "nn": "Nynorsk", "mt": "Maltese", "sa": "Sanskrit",
    "lb": "Luxembourgish", "my": "Myanmar", "bo": "Tibetan", "tl": "Tagalog", "mg": "Malagasy",
    "as": "Assamese", "tt": "Tatar", "haw": "Hawaiian", "ln": "Lingala", "ha": "Hausa", "ba": "Bashkir",
    "jw": "Javanese", "su": "Sundanese", "yue": "Cantonese",
}

SAMPLE_RATE = 16000

_lock = threading.Lock()
_models: dict = {}
_errors: dict = {}   # name -> (time, message); retried after a minute (e.g. no internet on first try)


class SpeechError(RuntimeError):
    pass


def model_name() -> str:
    return (os.getenv("WHISPER_MODEL") or "small").strip()


def _device() -> tuple[str, str]:
    dev = (os.getenv("WHISPER_DEVICE") or "auto").strip().lower()
    if dev == "auto":
        try:
            import ctranslate2
            dev = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        except Exception:
            dev = "cpu"
    return dev, ("float16" if dev == "cuda" else "int8")


def _load_model(name: str):
    from faster_whisper import WhisperModel
    device, compute = _device()
    return WhisperModel(name, device=device, compute_type=compute,
                        download_root=os.getenv("WHISPER_DIR") or None)


def get_model(name: str | None = None):
    """Return a cached WhisperModel, or None if it can't be loaded (reason in status())."""
    name = name or model_name()
    with _lock:
        if name in _models:
            return _models[name]
        err = _errors.get(name)
        if err and time.time() - err[0] < 60:
            return None
        try:
            _models[name] = _load_model(name)
            _errors.pop(name, None)
            return _models[name]
        except ImportError:
            _errors[name] = (time.time(), "faster-whisper is not installed (pip install -r requirements.txt)")
        except Exception as exc:  # no internet on first download, bad model name, out of memory ...
            _errors[name] = (time.time(), f"could not load Whisper model '{name}': {type(exc).__name__}: {exc}")
        return None


def status() -> dict:
    name = model_name()
    try:
        import faster_whisper  # noqa: F401
        installed = True
    except ImportError:
        installed = False
    err = _errors.get(name)
    return {"engine": "faster-whisper", "installed": installed, "model": name,
            "device": _device()[0], "loaded": name in _models, "error": err[1] if err else None}


# --------------------------------------------------------------------------- audio

def has_audio(path: str) -> bool:
    """True if the file has an audio stream. Raises ValueError if it can't be opened."""
    try:
        import av
        with av.open(path) as c:
            return any(s.type == "audio" for s in c.streams)
    except ImportError as exc:
        raise SpeechError("PyAV is not installed (pip install -r requirements.txt)") from exc
    except Exception as exc:
        raise ValueError(f"Could not read the media file: {exc}") from exc


def load_audio(path: str, max_seconds: float | None = None):
    """Decode the first audio track to 16 kHz mono float32 (works for video and audio files).

    Uses PyAV directly instead of faster_whisper.decode_audio: that helper passes
    `metadata_errors=` to av.open(), which PyAV 19+ no longer accepts (TypeError). Decoding
    also stops at max_seconds, so long videos are not decoded in full."""
    import av
    import numpy as np
    limit = int(max_seconds * SAMPLE_RATE) if max_seconds else None
    resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
    chunks, total = [], 0

    def keep(frames):
        nonlocal total
        for f in frames or []:
            arr = f.to_ndarray().reshape(-1)
            chunks.append(arr)
            total += arr.size

    with av.open(path, mode="r") as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            return np.zeros(0, np.float32)
        try:
            for frame in container.decode(stream):
                frame.pts = None  # avoid resampler errors on files with broken timestamps
                keep(resampler.resample(frame))
                if limit and total >= limit:
                    break
        except av.error.InvalidDataError:
            pass  # truncated / partly corrupt file: keep what was decoded
        keep(resampler.resample(None))  # flush
    audio = (np.concatenate(chunks) if chunks else np.zeros(0, np.int16)).astype(np.float32) / 32768.0
    return audio[:limit] if limit else audio


# --------------------------------------------------------------------------- transcription

def _segments(model, audio, language, task):
    segs, info = model.transcribe(audio, language=language, task=task, beam_size=5, vad_filter=True,
                                  condition_on_previous_text=False)
    out = [{"start": round(float(s.start), 2), "end": round(float(s.end), 2), "text": s.text.strip()}
           for s in segs if s.text and s.text.strip()]
    return out, info


def _attach_translation(original: list, english: list) -> None:
    """Give each original line the English text of the translated lines that overlap it in time."""
    used = set()
    for seg in original:
        parts = []
        for i, e in enumerate(english):
            if i in used:
                continue
            mid = (e["start"] + e["end"]) / 2
            overlap = min(seg["end"], e["end"]) - max(seg["start"], e["start"])
            if seg["start"] <= mid <= seg["end"] or overlap > 0.5 * max(0.01, e["end"] - e["start"]):
                parts.append(e["text"])
                used.add(i)
        seg["text_en"] = " ".join(parts)
    # translated lines that matched nothing go to the nearest original line
    for i, e in enumerate(english):
        if i not in used and original:
            mid = (e["start"] + e["end"]) / 2
            near = min(original, key=lambda s: abs((s["start"] + s["end"]) / 2 - mid))
            near["text_en"] = (near["text_en"] + " " + e["text"]).strip()


def transcribe(path: str, language: str | None = None, translate: bool = True,
               max_seconds: float | None = None, model: str | None = None) -> dict:
    """Transcribe the speech in a video or audio file.

    Returns {"available", "has_audio", "has_speech", "language", "language_name",
    "language_probability", "translated", "segments": [{"start", "end", "text", "text_en"?}],
    "text", "text_en", "audio_seconds", "speech_seconds", "seconds_taken", "model"}.
    Never raises for a missing model or a silent video: those come back as
    {"available": False, "error": ...} or has_audio / has_speech = False."""
    t0 = time.perf_counter()
    name = model or model_name()
    language = (language or os.getenv("WHISPER_LANGUAGE") or "").strip().lower() or None
    if language and language not in LANGUAGES:
        raise ValueError(f"Unknown language code '{language}'. Use e.g. en, hi, te, ta, or leave empty "
                         "for auto-detect.")
    if max_seconds is None:
        max_seconds = float(os.getenv("WHISPER_MAX_SECONDS", "600"))
    base = {"engine": "faster-whisper", "model": name}

    if not has_audio(path):
        return {**base, "available": True, "has_audio": False, "has_speech": False, "segments": [],
                "text": "", "note": "The file has no audio track, so there is no speech to transcribe."}
    m = get_model(name)
    if m is None:
        return {**base, "available": False, "has_audio": True, "has_speech": None, "segments": [],
                "error": status()["error"] or "Whisper model unavailable"}

    audio = load_audio(path, max_seconds)
    audio_s = round(len(audio) / SAMPLE_RATE, 2)
    out = {**base, "available": True, "has_audio": True, "audio_seconds": audio_s}
    if audio_s < 0.3:
        return {**out, "has_speech": False, "segments": [], "text": "", "seconds_taken": 0.0}

    segs, info = _segments(m, audio, language, "transcribe")
    lang = info.language
    out.update(language=lang, language_name=LANGUAGES.get(lang, lang),
               language_probability=round(float(getattr(info, "language_probability", 0) or 0), 3),
               language_forced=bool(language))
    translated = False
    if segs and translate and lang != "en":
        en, _ = _segments(m, audio, lang, "translate")
        _attach_translation(segs, en)
        translated = True
    out.update(
        has_speech=bool(segs), translated=translated, segments=segs,
        text=" ".join(s["text"] for s in segs),
        speech_seconds=round(sum(s["end"] - s["start"] for s in segs), 2),
        seconds_taken=round(time.perf_counter() - t0, 2),
    )
    if translated:
        out["text_en"] = " ".join(s.get("text_en", "") for s in segs).strip()
    if max_seconds and audio_s >= max_seconds - 0.01:
        out["note"] = f"Only the first {max_seconds:.0f} s of audio were transcribed (WHISPER_MAX_SECONDS)."
    return out


# --------------------------------------------------------------------------- rules on speech

# English phrases, matched on the English text (original for English speech, translation otherwise).
_DISTRESS_EN = [r"help me", r"somebody help", r"some ?one help", r"please help", r"save me", r"call the police",
                r"call police", r"call 911", r"call 100", r"call 112", r"let me go", r"leave me alone",
                r"get away from me", r"don'?t hurt me", r"stop it", r"stop thief", r"thief", r"he'?s got a gun",
                r"she'?s got a gun", r"he has a knife", r"i'?m being attacked", r"\bhelp\s*!", r"^help\b"]
_THREAT_EN = [r"i'?(ll| will) kill", r"kill you", r"i'?(ll| will) (hurt|beat|stab|shoot)", r"shoot you",
              r"stab you", r"give me (your|the|all)", r"hand (it|them|over)", r"empty your", r"your money",
              r"or else", r"don'?t move", r"\bbomb\b", r"get on the ground"]
# A few cries for help / threats written in the original script, so a hit is not lost when the
# translation is weak. Extend these lists for your languages.
_DISTRESS_NATIVE = ["बचाओ", "मदद करो", "पुलिस बुलाओ", "चोर", "కాపాడండి", "కాపాడు", "సహాయం చేయండి",
                    "దొంగ", "காப்பாத்துங்க", "காப்பாற்றுங்கள்", "திருடன்"]
_THREAT_NATIVE = ["मार डालूंगा", "जान से मार", "చంపేస్తా", "కొడతా", "கொன்னுடுவேன்"]


def _first_hit(text: str, patterns: list, regex: bool = True):
    low = text.lower()
    for p in patterns:
        if (re.search(r"(?<![a-z])" + p, low) if regex else p in text):
            return p
    return None


def speech_flags(speech: dict | None) -> list:
    """Flags for cries for help / threats in a transcript (heuristic keyword rules)."""
    if not speech or not speech.get("segments"):
        return []
    english = speech.get("language") == "en"
    found: dict = {}
    for s in speech["segments"]:
        en = s["text"] if english else s.get("text_en", "")
        for typ, en_pat, native in (("distress_speech", _DISTRESS_EN, _DISTRESS_NATIVE),
                                    ("threatening_speech", _THREAT_EN, _THREAT_NATIVE)):
            hit = (en and _first_hit(en, en_pat)) or _first_hit(s["text"], native, regex=False)
            if hit:
                found.setdefault(typ, []).append(s)
    flags = []
    for typ, segs in found.items():
        first = segs[0]
        quote = first["text"] if english or not first.get("text_en") else \
            f"{first['text']} (\"{first['text_en']}\")"
        what = "cry for help" if typ == "distress_speech" else "threatening words"
        flags.append({"type": typ, "severity": "medium", "time_s": first["start"],
                      "seen_at_s": [x["start"] for x in segs],
                      "detail": f"possible {what} at {first['start']} s: {quote[:160]}"
                                + (f" (+{len(segs) - 1} more line(s))" if len(segs) > 1 else "")})
    return flags


def speech_summary(speech: dict | None, limit: int = 3000) -> str:
    """Plain-text transcript for AI prompts: '[12.0-14.5 s] original / English'."""
    if not speech:
        return "Speech: not transcribed."
    if not speech.get("available", True):
        return f"Speech: could not be transcribed ({speech.get('error')})."
    if not speech.get("has_audio"):
        return "Speech: the video has no audio track."
    if not speech.get("segments"):
        return "Speech: no speech was detected in the audio."
    head = (f"Speech transcript (Whisper {speech.get('model')}, detected language: "
            f"{speech.get('language_name')} {speech.get('language_probability', '')}"
            + (", with English translation" if speech.get("translated") else "") + "):")
    lines = [head]
    used = len(head)
    for s in speech["segments"]:
        line = f"[{s['start']:.1f}-{s['end']:.1f} s] {s['text']}"
        if s.get("text_en") and s["text_en"] != s["text"]:
            line += f"  /  EN: {s['text_en']}"
        if used + len(line) > limit:
            lines.append(f"... ({len(speech['segments']) - len(lines) + 1} more lines not shown)")
            break
        lines.append(line)
        used += len(line) + 1
    return "\n".join(lines)
