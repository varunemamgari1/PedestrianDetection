"""REST API for Pedestrian Detection & Suspicious Activity Recognition.

Run:   uvicorn api:app --host 0.0.0.0 --port 8000
Docs:  http://localhost:8000/docs

AI features use, in this order: Claude (if ANTHROPIC_API_KEY is set), free local AI through
Ollama (no key, no internet - just have the Ollama app running with a vision model such as
`ollama pull qwen3-vl:4b`), or an offline summary built from the detector:
  POST /describe-image  - people + object counts, suspicious-activity check, Claude's description
  POST /describe-video  - quick video summary from keyframes: counts + suspicious activity + description
  POST /analyze-video   - full people tracking, loitering, running; describe=true adds Claude
  POST /transcribe      - what people say in a video or audio file (any language, English translation)
  POST /chat            - ask follow-up questions; the photo/keyframes are re-attached for Claude
  GET  /ai/status       - tests which AI is connected (Claude / Ollama) and explains any problem
  GET  /speech/status   - which Whisper model is used for speech and whether it loaded
The video endpoints also transcribe speech (transcribe=true, default) with faster-whisper.
"""
from __future__ import annotations

import base64
import hashlib
import io
import os
import re
import tempfile
import uuid
from typing import Literal

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

import detection as D
import speech as S
from chatbot import ProjectChatbot, merge_suspicious

MAX_IMAGE_MB = 15
MAX_VIDEO_MB = 200
VIDEO_DIR = os.path.join(tempfile.gettempdir(), "pdsar_videos")
os.makedirs(VIDEO_DIR, exist_ok=True)
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

SWAGGER_DIR = os.path.join(STATIC_DIR, "swagger")  # local Swagger UI copy: /docs works offline too

app = FastAPI(
    title="Pedestrian Detection & Suspicious Activity Recognition API",
    version="1.1.0",
    docs_url=None,  # served below, from the local copy when it exists (a classroom may have no internet)
    description="Compare YOLOv8, SSD and Faster R-CNN on images, count people and objects in videos, "
                "flag loitering, get an AI (Claude) description of a photo or video, and ask an AI "
                "assistant about the results.",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

bot = ProjectChatbot()
print(f"[AI] {bot.status_message()}  Test it at GET /ai/status", flush=True)
# session_id -> {"detection", "image", "video", "last", "frames": {"image": [...], "video": [...]},
#                "history": [...]}
SESSIONS: dict[str, dict] = {}
MAX_SESSIONS = int(os.getenv("MAX_SESSIONS", "200"))  # oldest sessions are dropped beyond this


def _session(sid: str | None) -> tuple[str, dict]:
    sid = sid or uuid.uuid4().hex[:12]
    if sid not in SESSIONS:
        while len(SESSIONS) >= MAX_SESSIONS:  # dicts keep insertion order: drop the oldest
            SESSIONS.pop(next(iter(SESSIONS)))
    return sid, SESSIONS.setdefault(sid, {"history": []})


def _read_image(data: bytes) -> Image.Image:
    if len(data) > MAX_IMAGE_MB * 1024 * 1024:
        raise HTTPException(413, f"Image larger than {MAX_IMAGE_MB} MB")
    try:
        return Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError, ImportError, ValueError):
        raise HTTPException(415, "File is not a readable image")


def _save_video(file: UploadFile) -> str:
    """Write the upload to a temp file (caller deletes it) and return its path."""
    data = file.file.read()
    if len(data) > MAX_VIDEO_MB * 1024 * 1024:
        raise HTTPException(413, f"Video larger than {MAX_VIDEO_MB} MB")
    suffix = os.path.splitext(file.filename or "")[1] or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        return tmp.name


def _frames_for_chat(s: dict) -> list:
    f = s.get("frames") or {}
    return list(f.get("image") or []) + list(f.get("video") or [])


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000, examples=["Describe the video"])
    session_id: str | None = Field(None, description="Use the session_id returned by /detect, "
                                                      "/describe-image, /describe-video or /analyze-video")


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    provider: str
    warning: str | None = None


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/app/")


@app.get("/docs", include_in_schema=False)
def swagger_docs():
    from fastapi.openapi.docs import get_swagger_ui_html
    if os.path.exists(os.path.join(SWAGGER_DIR, "swagger-ui-bundle.js")):
        return get_swagger_ui_html(openapi_url=app.openapi_url, title=app.title + " - Docs",
                                   swagger_js_url="/app/swagger/swagger-ui-bundle.js",
                                   swagger_css_url="/app/swagger/swagger-ui.css",
                                   swagger_favicon_url="/app/swagger/favicon-32x32.png")
    return get_swagger_ui_html(openapi_url=app.openapi_url, title=app.title + " - Docs")


@app.get("/health")
def health():
    return {"status": "ok", "chat_provider": bot.provider, "ai_vision": bot.online,
            "ai_status": bot.status_message(), "speech": S.status()}


@app.get("/speech/status")
def speech_status(load: bool = Query(False, description="Load the Whisper model now (first time downloads it)")):
    if load:
        S.get_model()
    return S.status()


def _transcribe(path: str, language: str | None, translate: bool) -> dict:
    try:
        return S.transcribe(path, language=language, translate=translate)
    except ValueError as exc:  # bad language code or unreadable media
        raise HTTPException(422 if "language" in str(exc) else 415, str(exc))
    except Exception as exc:  # never lose the video analysis because speech failed
        return {"available": False, "has_audio": None, "segments": [],
                "error": f"{type(exc).__name__}: {exc}"}


@app.get("/ai/status")
def ai_status():
    """Runs a tiny prompt on each AI backend and explains in plain words which one is used and why
    the others aren't working (Ollama not running / no vision model; Claude: no key, invalid key,
    no API credit, no internet ...). The first local call also loads the model, so it can be slow."""
    return {**bot.check_connection(), "provider": bot.provider}


def _ai_fields(out: dict) -> dict:
    d = {"ai_description": out["description"], "ai_provider": out["provider"],
         "ai_people_count": out.get("people_count"), "ai_people_count_note": out.get("people_count_note")}
    if out.get("warning"):
        d["warning"] = out["warning"]
    return d


@app.get("/models")
def models(load: bool = Query(False, description="Try to load every model now")):
    if load:
        for k in D.MODEL_KEYS:
            D.get_model(k)
    return D.model_status()


@app.post("/detect")
async def detect(
    file: UploadFile = File(..., description="JPG or PNG image"),
    model: Literal["all", "yolov8", "ssd", "faster_rcnn"] = Query("all"),
    confidence: float = Query(0.5, ge=0.0, le=1.0),
    return_images: bool = Query(False, description="Include annotated images as base64 JPEG"),
    session_id: str | None = Query(None),
):
    data = await file.read()
    image = _read_image(data)

    keys = list(D.MODEL_KEYS) if model == "all" else [model]
    results = D.compare_models(image, confidence, keys)
    payload = {"image": {"filename": file.filename, "width": image.width, "height": image.height},
               "confidence": confidence, "results": {}}
    for name, r in results.items():
        d = r.to_dict()
        if return_images and not r.error:
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(D.draw_boxes(image, r), cv2.COLOR_RGB2BGR))
            d["image_base64"] = base64.b64encode(buf.tobytes()).decode()
        payload["results"][name] = d
    if all(v.get("error") for v in payload["results"].values()):
        raise HTTPException(503, {"message": "No model could run", "status": D.model_status()})

    sid, s = _session(session_id)
    s["detection"] = payload
    s["last"] = "image"
    # A different photo than the one last described: drop the old description and frame
    digest = hashlib.sha1(data).hexdigest()
    if (s.get("image") or {}).get("sha1") not in (None, digest):
        s.pop("image", None)
        (s.get("frames") or {}).pop("image", None)
    return {"session_id": sid, **payload}


# ---------------------------------------------------------------------------------- AI: photo
@app.post("/describe-image")
def describe_image(
    file: UploadFile = File(..., description="JPG or PNG image"),
    confidence: float = Query(0.4, ge=0.0, le=1.0, description="YOLOv8 threshold for the counts"),
    return_image: bool = Query(False, description="Include the YOLOv8-annotated image as base64 JPEG"),
    session_id: str | None = Query(None),
):
    """Count people/objects with YOLOv8, check for suspicious activity (rules: unattended bag,
    person lying down, weapon-like object, crowd; plus Claude's own check) and ask Claude (vision)
    to describe the photo.

    Without ANTHROPIC_API_KEY or internet, `ai_description` is an offline summary of the counts
    and `suspicious_activity` uses the rules only."""
    data = file.file.read()
    image = _read_image(data)
    r = D.run_model("yolov8", image, confidence)
    facts = {"image": {"filename": file.filename, "width": image.width, "height": image.height},
             "detector": "YOLOv8n (all COCO classes)", "confidence": confidence,
             "person_count": r.counts().get("person", 0), "objects": r.counts(),
             "rule_flags": D.image_rule_flags(r.detections, image.width, image.height)}
    if r.error:
        if not bot.online:
            raise HTTPException(503, {"message": "YOLOv8 could not run and no AI key is set",
                                      "status": D.model_status()})
        facts["detector_error"] = r.error[:200]
    frame_b64 = D.frame_to_jpeg_b64(cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR), max_side=1568)
    out = bot.describe([("Uploaded photo:", frame_b64)], facts, "image")

    payload = {**facts, "latency_ms": r.latency_ms,
               "detections": [d.__dict__ for d in r.detections][:100],
               "suspicious_activity": merge_suspicious(facts["rule_flags"], out), **_ai_fields(out)}

    sid, s = _session(session_id)
    s["image"] = {**payload, "sha1": hashlib.sha1(data).hexdigest()}
    s.setdefault("frames", {})["image"] = [("The uploaded photo:", frame_b64)]
    s["last"] = "image"
    if return_image and not r.error:
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(D.draw_boxes(image, r), cv2.COLOR_RGB2BGR))
        payload["image_base64"] = base64.b64encode(buf.tobytes()).decode()
    return {"session_id": sid, **payload}


# ---------------------------------------------------------------------------------- AI: video
def _video_facts(report: dict) -> dict:
    facts = {k: report.get(k) for k in ("video", "unique_people", "peak_people_in_frame",
                                        "people_count_method", "params")}
    if "events" in report:
        facts["events"] = [{k: v for k, v in e.items() if k != "snapshot_jpeg_base64"}
                           for e in report["events"]]
        facts["movement_events"] = report.get("movement_events")
    facts["scene"] = report.get("scene")
    if report.get("speech"):
        facts["speech"] = report["speech"]
    facts["rule_flags"] = D.video_rule_flags(report)
    return facts


def _describe_video(report: dict, frames: list | None, s: dict) -> None:
    """Rule-based suspicious-activity check for every video; with keyframes, also send them +
    the analysis facts to Claude for a description and its own check, and keep the keyframes
    in the session so /chat can answer visual follow-up questions."""
    facts = _video_facts(report)
    if not frames:
        report["suspicious_activity"] = merge_suspicious(facts["rule_flags"], {})
        (s.get("frames") or {}).pop("video", None)  # old keyframes belong to a different video
        return
    images = [(f"Keyframe {i + 1}/{len(frames)} at {t} s:", D.frame_to_jpeg_b64(f, max_side=1024))
              for i, (t, f) in enumerate(frames)]
    out = bot.describe(images, facts, "video")
    report["suspicious_activity"] = merge_suspicious(facts["rule_flags"], out)
    report.update(_ai_fields(out))
    s.setdefault("frames", {})["video"] = images


@app.post("/describe-video")
def describe_video(
    file: UploadFile = File(..., description="MP4/AVI/MOV video"),
    n_frames: int = Query(8, ge=1, le=16, description="Keyframes to sample (and send to Claude)"),
    confidence: float = Query(0.4, ge=0, le=1),
    transcribe: bool = Query(True, description="Transcribe what people say (any language) with Whisper"),
    language: str | None = Query(None, description="Speech language code (e.g. te, hi, en); empty = auto-detect"),
    translate: bool = Query(True, description="Add an English translation of non-English speech"),
    session_id: str | None = Query(None),
):
    """Quick mode: sample keyframes, count people and objects in them with YOLOv8, check them for
    suspicious activity, transcribe the speech, and ask the AI to describe what happens. Takes seconds instead of minutes because it does not track every
    frame, so people are counted as "most visible at once", not unique individuals - use
    /analyze-video?describe=true for a tracked count plus loitering."""
    path = _save_video(file)
    speech = None
    try:
        meta, frames = D.sample_keyframes(path, n_frames)
        scene = D.scene_inventory(frames, confidence)
        if transcribe:
            speech = _transcribe(path, language, translate)
    except ValueError as exc:
        raise HTTPException(415, str(exc))
    except RuntimeError as exc:
        raise HTTPException(503, str(exc))
    finally:
        os.unlink(path)
    report = {"mode": "quick", "video": meta,
              "unique_people": None,
              "peak_people_in_frame": scene["peak_people_in_keyframe"],
              "people_count_method": f"most people visible at once in {len(frames)} sampled keyframes "
                                     "(not unique individuals)",
              "objects": {k: v["max_in_frame"] for k, v in scene["objects"].items()},
              "scene": scene}
    if speech is not None:
        report["speech"] = speech
    sid, s = _session(session_id)
    _describe_video(report, frames, s)
    s["video"] = report
    s["last"] = "video"
    return {"session_id": sid, **report}


@app.post("/analyze-video")
def analyze_video(
    file: UploadFile = File(..., description="MP4/AVI/MOV video"),
    dwell_seconds: float = Query(10.0, gt=0, description="Seconds within the radius before flagging"),
    radius_frac: float = Query(0.15, gt=0, le=1, description="Radius as a fraction of the frame diagonal"),
    confidence: float = Query(0.4, ge=0, le=1),
    frame_stride: int = Query(1, ge=1, le=10, description="Process every Nth frame (speed-up)"),
    return_video: bool = Query(False, description="Keep an annotated video, downloadable from video_url"),
    snapshots: bool = Query(False, description="Attach a JPEG snapshot (base64) to each event"),
    run_speed: float = Query(2.0, gt=0, description="Flag running above this many body heights per "
                                                    "second (walking is about 1)"),
    describe: bool = Query(False, description="Also count all object types in keyframes and add an "
                                              "AI (Claude) description of the video"),
    n_frames: int = Query(8, ge=1, le=16, description="Keyframes for the description (describe=true)"),
    transcribe: bool = Query(True, description="Transcribe what people say (any language) with Whisper"),
    language: str | None = Query(None, description="Speech language code (e.g. te, hi, en); empty = auto-detect"),
    translate: bool = Query(True, description="Add an English translation of non-English speech"),
    session_id: str | None = Query(None),
):
    # Sync endpoint: FastAPI runs it in a worker thread, so a long video doesn't block other requests.
    path = _save_video(file)
    vid_id = uuid.uuid4().hex[:16] if return_video else None
    raw = os.path.join(VIDEO_DIR, f"{vid_id}_raw.mp4") if vid_id else None
    frames = None
    try:
        report = D.analyze_loitering(path, dwell_seconds, radius_frac, confidence, frame_stride,
                                     annotated_out=raw, snapshots=snapshots, run_speed=run_speed)
        if describe:
            _, frames = D.sample_keyframes(path, n_frames)
            report["scene"] = D.scene_inventory(frames, confidence)
            report["objects"] = {k: v["max_in_frame"] for k, v in report["scene"]["objects"].items()}
        if transcribe:
            report["speech"] = _transcribe(path, language, translate)
    except ValueError as exc:
        raise HTTPException(415, str(exc))
    except RuntimeError as exc:
        raise HTTPException(503, str(exc))
    finally:
        os.unlink(path)
    report["mode"] = "tracked"
    report["people_count_method"] = ("unique ByteTrack IDs (can over-count if a person is hidden and "
                                     "re-detected with a new ID)")
    if vid_id:
        final = os.path.join(VIDEO_DIR, f"{vid_id}.mp4")
        browser_ok = D.to_browser_mp4(raw, final)
        if browser_ok:
            os.unlink(raw)
        else:
            os.replace(raw, final)
        report["video_url"] = f"/videos/{vid_id}.mp4"
        report["video_browser_playable"] = browser_ok
        _prune_videos()
    sid, s = _session(session_id)
    _describe_video(report, frames, s)
    s["video"] = report
    s["last"] = "video"
    return {"session_id": sid, **report}


@app.get("/videos/{name}")
def get_video(name: str):
    if not re.fullmatch(r"[0-9a-f]{16}\.mp4", name):
        raise HTTPException(404, "Not found")
    path = os.path.join(VIDEO_DIR, name)
    if not os.path.exists(path):
        raise HTTPException(404, "Video expired or not found")
    return FileResponse(path, media_type="video/mp4", filename="annotated.mp4")


def _prune_videos(keep: int = 20):
    files = sorted((os.path.join(VIDEO_DIR, f) for f in os.listdir(VIDEO_DIR)), key=os.path.getmtime)
    for f in files[:-keep]:
        try:
            os.unlink(f)
        except OSError:
            pass


AUDIO_VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mp3", ".wav", ".m4a", ".aac", ".ogg",
                   ".oga", ".opus", ".flac", ".wma", ".3gp", ".amr"}


@app.post("/transcribe")
def transcribe(
    file: UploadFile = File(..., description="Video (MP4/AVI/MOV/MKV/WEBM) or audio (MP3/WAV/M4A/OGG/...)"),
    language: str | None = Query(None, description="Language code (e.g. te, hi, ta, en); empty = auto-detect"),
    translate: bool = Query(True, description="Add an English translation of non-English speech"),
    summarize: bool = Query(False, description="Also ask the AI to summarise the conversation"),
    session_id: str | None = Query(None),
):
    """What people say in a video or audio file, in any language (Whisper, runs locally, no key):
    detected language, timed lines in the original language, an English translation, and flags for
    cries for help or threats. Whisper does not separate speakers."""
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext and ext not in AUDIO_VIDEO_EXT:
        raise HTTPException(415, f"Unsupported file type '{ext}'")
    path = _save_video(file)
    try:
        result = _transcribe(path, language, translate)
    finally:
        os.unlink(path)
    if not result.get("available"):
        raise HTTPException(503, {"message": "Speech recognition is not available",
                                  "error": result.get("error"), "status": S.status()})
    flags = S.speech_flags(result)
    payload = {"filename": file.filename, "speech": result,
               "suspicious_activity": merge_suspicious(flags, {})}
    sid, s = _session(session_id)
    s["speech"] = result
    s["last"] = "speech"
    if summarize and result.get("segments"):
        out = bot.reply("Summarise this conversation in English in 3-5 sentences: the language, what "
                        "it is about, and anything worrying.", {"speech": result, "last": "speech"})
        payload.update(ai_summary=out["reply"], ai_provider=out["provider"])
        if out.get("warning"):
            payload["warning"] = out["warning"]
    return {"session_id": sid, **payload}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    sid, s = _session(req.session_id)
    ctx = {"detection": s.get("detection"), "video": s.get("video"), "image": s.get("image"),
           "speech": s.get("speech"), "last": s.get("last"), "frames": _frames_for_chat(s)}
    out = bot.reply(req.message, ctx, s["history"])
    s["history"] += [{"role": "user", "content": req.message},
                     {"role": "assistant", "content": out["reply"]}]
    s["history"] = s["history"][-20:]
    return ChatResponse(session_id=sid, **out)


class DetectionContext(BaseModel):
    confidence: float
    image: dict | None = None
    results: dict


@app.put("/sessions/{session_id}/detection")
def set_detection_context(session_id: str, ctx: DetectionContext):
    """Store a combined detection result for the assistant (used by the web app, which calls
    /detect once per model so each card appears as soon as its model finishes)."""
    _, s = _session(session_id)
    s["detection"] = ctx.model_dump()
    s["last"] = "image"
    return {"session_id": session_id, "models": list(ctx.results)}


@app.get("/sessions/{session_id}")
def get_session(session_id: str):
    """What the assistant currently knows for this session (without images)."""
    s = SESSIONS.get(session_id)
    if s is None:
        raise HTTPException(404, "Unknown session")
    frames = s.get("frames") or {}
    return {"session_id": session_id, "last_upload": s.get("last"),
            "has_detection": bool(s.get("detection")),
            "image_description": (s.get("image") or {}).get("ai_description"),
            "video_description": (s.get("video") or {}).get("ai_description"),
            "has_speech_transcript": bool((s.get("speech") or (s.get("video") or {}).get("speech") or {})
                                          .get("segments")),
            "frames_for_chat": {k: len(v) for k, v in frames.items()},
            "chat_turns": len(s.get("history", [])) // 2}


@app.delete("/sessions/{session_id}")
def clear_session(session_id: str):
    SESSIONS.pop(session_id, None)
    return {"cleared": session_id}


# Web application (static/index.html) at /app/
if os.path.isdir(STATIC_DIR):
    app.mount("/app", StaticFiles(directory=STATIC_DIR, html=True), name="app")
