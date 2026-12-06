"""Shared fixtures for the test suite.

The tests run offline and give the same result every time:
* Claude is never called (the API key is replaced by a placeholder the app ignores),
* Ollama is replaced by a small fake HTTP server (tests/fakes.py) or pointed at a closed port,
* Whisper is replaced by a fake model unless RUN_REAL_WHISPER=1,
* sample videos and audio are generated from the photo that ships with Ultralytics (tests/media.py).
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ---- isolate the AI settings BEFORE the project modules read them (a real .env must not leak in)
os.environ["ANTHROPIC_API_KEY"] = "sk-ant-...placeholder-for-tests"   # "..." = treated as "no key"
os.environ["OLLAMA_URL"] = "http://127.0.0.1:9"                       # closed port: Ollama "not running"
os.environ["AI_PROVIDER"] = "auto"
os.environ.pop("OLLAMA_MODEL", None)
os.environ.setdefault("WHISPER_MODEL", "small")
os.environ.pop("WHISPER_LANGUAGE", None)
if os.path.exists(os.path.join(ROOT, "yolov8n.pt")):
    os.environ.setdefault("YOLO_WEIGHTS", os.path.join(ROOT, "yolov8n.pt"))

import pytest  # noqa: E402

import media  # noqa: E402
from fakes import FakeOllama, FakeWhisper  # noqa: E402


# ------------------------------------------------------------------------------ detection models
STAND_INS: set = set()


@pytest.fixture(scope="session", autouse=True)
def detection_models():
    """Load the three detectors once. If SSD / Faster R-CNN weights cannot be downloaded,
    use untrained networks of the same architecture so the code paths are still tested."""
    import torchvision
    import detection as D
    for key, build in (("ssd", torchvision.models.detection.ssd300_vgg16),
                       ("faster_rcnn", torchvision.models.detection.fasterrcnn_resnet50_fpn)):
        if D.get_model(key) is None:
            D._models[key] = build(weights=None, weights_backbone=None).eval()
            D._errors.pop(key, None)
            STAND_INS.add(key)
    assert D.get_model("yolov8") is not None, f"YOLOv8 could not load: {D.model_status()}"
    return D


@pytest.fixture
def pretrained(request):
    """Skip a test that needs real SSD / Faster R-CNN detections when a stand-in is in use."""
    def need(key):
        if key in STAND_INS:
            pytest.skip(f"{key} weights not available offline (untrained stand-in in use)")
    return need


# ------------------------------------------------------------------------------ media
@pytest.fixture(scope="session")
def bus_path():
    return media.bus_image()


@pytest.fixture(scope="session")
def bus_image(bus_path):
    from PIL import Image
    return Image.open(bus_path).convert("RGB")


@pytest.fixture(scope="session")
def static_video():
    """12 s, 5 fps video of a street scene with 3-4 people standing still."""
    return media.static_video()


@pytest.fixture(scope="session")
def running_video():
    """A person crossing the frame at about 3.5 body heights per second."""
    return media.moving_person_video("running.mp4", body_heights_per_s=3.5)


@pytest.fixture(scope="session")
def walking_video():
    """A person crossing the frame at about 0.6 body heights per second."""
    return media.moving_person_video("walking.mp4", body_heights_per_s=0.6)


@pytest.fixture(scope="session")
def empty_video():
    return media.empty_video()


@pytest.fixture(scope="session")
def tone_wav():
    return media.tone_wav("tone.wav", seconds=3.0)


@pytest.fixture(scope="session")
def video_with_audio():
    return media.video_with_audio()


# ------------------------------------------------------------------------------ AI fakes
@pytest.fixture
def fake_ollama(monkeypatch):
    server = FakeOllama()
    server.start()
    monkeypatch.setenv("OLLAMA_URL", server.url)
    yield server
    server.stop()


@pytest.fixture(autouse=True)
def no_real_whisper(monkeypatch):
    """Never download or run the real Whisper model in tests (RUN_REAL_WHISPER=1 to allow)."""
    import speech as S
    S._models.clear()
    S._errors.clear()
    if os.getenv("RUN_REAL_WHISPER") != "1":
        def _blocked(name):
            raise RuntimeError("real Whisper disabled in tests")
        monkeypatch.setattr(S, "_load_model", _blocked)
    yield
    S._models.clear()
    S._errors.clear()


@pytest.fixture
def fake_whisper(monkeypatch):
    """Install a fake Whisper model; configure it with fake.set(...)."""
    import speech as S
    fake = FakeWhisper()
    monkeypatch.setattr(S, "_load_model", lambda name: fake)
    return fake


@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    import api
    api.SESSIONS.clear()
    with TestClient(api.app) as c:
        yield c
    api.SESSIONS.clear()
