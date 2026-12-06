"""Sample media for the tests, generated on demand into tests/media/ (git-ignored).

Everything is made from bus.jpg, the street photo that ships with Ultralytics, so the tests
need no downloads and no personal footage.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import wave

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "media")
# The man in the light coat in bus.jpg (YOLOv8 box), used as the moving "pedestrian"
PERSON_BOX = (48, 399, 244, 903)


def _out(name: str) -> str:
    os.makedirs(OUT, exist_ok=True)
    return os.path.join(OUT, name)


def bus_image() -> str:
    path = _out("bus.jpg")
    if not os.path.exists(path):
        from ultralytics.utils import ASSETS
        shutil.copy(os.path.join(str(ASSETS), "bus.jpg"), path)
    return path


def _writer(path: str, fps: float, size: tuple) -> cv2.VideoWriter:
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not w.isOpened():
        raise RuntimeError(f"OpenCV cannot write {path}")
    return w


def static_video(seconds: float = 12.0, fps: float = 5.0) -> str:
    """Street scene with people standing still for `seconds` (loitering test)."""
    path = _out("static_street.mp4")
    if os.path.exists(path):
        return path
    img = cv2.imread(bus_image())
    img = cv2.resize(img, (480, 640))
    w = _writer(path, fps, (480, 640))
    for _ in range(int(seconds * fps)):
        w.write(img)
    w.release()
    return path


def moving_person_video(name: str, body_heights_per_s: float, seconds: float = 4.0, fps: float = 30.0,
                        person_h: int = 110, size: tuple = (960, 360)) -> str:
    """One pedestrian (cut from bus.jpg) crossing a plain background at a given speed.

    30 fps like real CCTV: ByteTrack links boxes by overlap, so a fast runner filmed at a low
    frame rate jumps too far between frames to keep one ID."""
    path = _out(name)
    if os.path.exists(path):
        return path
    x1, y1, x2, y2 = PERSON_BOX
    crop = cv2.imread(bus_image())[y1:y2, x1:x2]
    pw = int(crop.shape[1] * person_h / crop.shape[0])
    crop = cv2.resize(crop, (pw, person_h))
    W, H = size
    bg = np.full((H, W, 3), 170, np.uint8)
    cv2.rectangle(bg, (0, H - 70), (W, H), (120, 120, 120), -1)  # a "pavement"
    speed = body_heights_per_s * person_h  # px per second
    w = _writer(path, fps, (W, H))
    n = int(seconds * fps)
    for i in range(n):
        frame = bg.copy()
        x = int(20 + speed * i / fps)
        if x + pw >= W:
            break
        y = H - 40 - person_h
        frame[y:y + person_h, x:x + pw] = crop
        w.write(frame)
    w.release()
    return path


def empty_video(seconds: float = 2.0, fps: float = 10.0) -> str:
    path = _out("empty.mp4")
    if not os.path.exists(path):
        w = _writer(path, fps, (320, 240))
        for _ in range(int(seconds * fps)):
            w.write(np.full((240, 320, 3), 90, np.uint8))
        w.release()
    return path


def tone_wav(name: str = "tone.wav", seconds: float = 3.0, rate: int = 16000, freq: float = 440.0) -> str:
    path = _out(name)
    if not os.path.exists(path):
        t = np.arange(int(seconds * rate)) / rate
        data = (0.3 * np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)
        with wave.open(path, "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(rate)
            f.writeframes(data.tobytes())
    return path


def ffmpeg_exe() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def video_with_audio() -> str | None:
    """Static street video with a 2 s audio tone (needs ffmpeg; None if unavailable)."""
    path = _out("with_audio.mp4")
    if os.path.exists(path):
        return path
    exe = ffmpeg_exe()
    if not exe:
        return None
    r = subprocess.run([exe, "-y", "-loglevel", "error", "-i", static_video(), "-i", tone_wav("tone2.wav", 2.0),
                        "-t", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", path],
                       capture_output=True)
    return path if r.returncode == 0 else None


def corrupt_file(name: str = "broken.mp4") -> str:
    path = _out(name)
    with open(path, "wb") as f:
        f.write(b"this is not a video" * 10)
    return path
