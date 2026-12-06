"""Optional: real Whisper on your own clip (downloads the model on first use).

    RUN_REAL_WHISPER=1 SPEECH_SAMPLE=clip.mp4 python -m pytest tests/test_speech_real.py -s
"""
import os

import pytest

import speech as S

pytestmark = pytest.mark.skipif(os.getenv("RUN_REAL_WHISPER") != "1" or not os.getenv("SPEECH_SAMPLE"),
                                reason="set RUN_REAL_WHISPER=1 and SPEECH_SAMPLE=<file> to run real Whisper")


def test_real_whisper_on_sample():
    out = S.transcribe(os.environ["SPEECH_SAMPLE"])
    print("\n" + S.speech_summary(out))
    assert out["available"], out.get("error")
    assert out["has_audio"]
