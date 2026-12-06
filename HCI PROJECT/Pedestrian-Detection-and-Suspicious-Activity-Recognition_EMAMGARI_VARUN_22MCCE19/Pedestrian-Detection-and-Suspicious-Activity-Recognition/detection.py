"""Shared detection core used by both the Streamlit UI (app.py) and the REST API (api.py).

Models
------
* YOLOv8n      - Ultralytics, one-stage, anchor-free
* SSD300-VGG16 - torchvision, one-stage, anchor-based
* Faster R-CNN - torchvision, two-stage (ResNet-50 FPN)

All three are COCO-pretrained. Models are loaded lazily and cached, so a model whose
weights cannot be downloaded is reported as unavailable instead of crashing the app.
Set SSD_WEIGHTS / FRCNN_WEIGHTS to a local .pth file to load weights offline.

Scene understanding (for the AI description feature)
----------------------------------------------------
* sample_keyframes()  - pick N frames spread evenly across a video
* scene_inventory()   - run YOLOv8 on all 80 COCO classes in those frames and summarise
                        what is visible (people, vehicles, bags, animals ...)
* frame_to_jpeg_b64() - resize + JPEG-encode a frame so it can be sent to Claude's vision API
"""
from __future__ import annotations

import base64
import math
import os
import statistics
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field, asdict

import cv2
import numpy as np
import torch
import torchvision
from PIL import Image

COCO_CLASSES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'N/A', 'stop sign',
    'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'N/A', 'backpack', 'umbrella', 'N/A', 'N/A',
    'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'N/A', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl',
    'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza',
    'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'N/A', 'dining table',
    'N/A', 'N/A', 'toilet', 'N/A', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
    'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'N/A', 'book',
    'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]

MODEL_KEYS = {"yolov8": "YOLOv8", "ssd": "SSD", "faster_rcnn": "Faster R-CNN"}

# Classes the surveillance use case cares about (pedestrians and vehicles).
FOCUS_CLASSES = {"person", "bicycle", "car", "motorcycle", "bus", "truck"}

_lock = threading.Lock()
_models: dict = {}
_errors: dict = {}


HERE = os.path.dirname(os.path.abspath(__file__))


def _yolo_weights() -> str:
    """YOLO_WEIGHTS, or yolov8n.pt - preferring the copy next to this file, so the app works
    whatever folder it is started from (Ultralytics would otherwise download a new copy)."""
    w = os.getenv("YOLO_WEIGHTS", "yolov8n.pt")
    local = os.path.join(HERE, w)
    return local if not os.path.isabs(w) and not os.path.exists(w) and os.path.exists(local) else w


def _load(key: str):
    if key == "yolov8":
        from ultralytics import YOLO
        return YOLO(_yolo_weights())
    if key == "ssd":
        local = os.getenv("SSD_WEIGHTS")
        if local:
            m = torchvision.models.detection.ssd300_vgg16(weights=None, weights_backbone=None)
            m.load_state_dict(torch.load(local, map_location="cpu", weights_only=True))
        else:
            m = torchvision.models.detection.ssd300_vgg16(weights="SSD300_VGG16_Weights.DEFAULT")
        return m.eval()
    if key == "faster_rcnn":
        local = os.getenv("FRCNN_WEIGHTS")
        if local:
            m = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None)
            m.load_state_dict(torch.load(local, map_location="cpu", weights_only=True))
        else:
            m = torchvision.models.detection.fasterrcnn_resnet50_fpn(
                weights="FasterRCNN_ResNet50_FPN_Weights.DEFAULT")
        return m.eval()
    raise KeyError(f"Unknown model '{key}'. Use one of {list(MODEL_KEYS)}")


def get_model(key: str):
    """Return a cached model, or None (with the reason in model_status()) if it cannot load."""
    with _lock:
        if key in _models:
            return _models[key]
        if key in _errors:
            return None
        try:
            _models[key] = _load(key)
            return _models[key]
        except Exception as exc:  # network blocked, missing weights, etc.
            _errors[key] = f"{type(exc).__name__}: {exc}"
            return None


def model_status() -> dict:
    return {k: {"name": MODEL_KEYS[k],
                "loaded": k in _models,
                "error": _errors.get(k)} for k in MODEL_KEYS}


@dataclass
class Detection:
    label: str
    score: float
    box: list  # [x1, y1, x2, y2] in pixels


@dataclass
class ModelResult:
    model: str
    latency_ms: float
    detections: list = field(default_factory=list)
    error: str | None = None

    def counts(self) -> dict:
        c: dict = defaultdict(int)
        for d in self.detections:
            c[d.label] += 1
        return dict(sorted(c.items(), key=lambda kv: -kv[1]))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["counts"] = self.counts()
        d["person_count"] = self.counts().get("person", 0)
        return d


def run_model(key: str, image: Image.Image, conf: float = 0.5) -> ModelResult:
    model = get_model(key)
    name = MODEL_KEYS[key]
    if model is None:
        return ModelResult(name, 0.0, [], _errors.get(key, "model unavailable"))
    rgb = np.array(image.convert("RGB"))
    t0 = time.perf_counter()
    if key == "yolov8":
        pred = model(rgb, verbose=False, conf=min(conf, 0.25))[0]
        boxes = pred.boxes.xyxy.cpu().numpy()
        scores = pred.boxes.conf.cpu().numpy()
        labels = [model.names[int(c)] for c in pred.boxes.cls.cpu().numpy()]
    else:
        tensor = torchvision.transforms.functional.to_tensor(rgb).unsqueeze(0)
        with torch.no_grad():
            pred = model(tensor)[0]
        boxes = pred["boxes"].cpu().numpy()
        scores = pred["scores"].cpu().numpy()
        labels = [COCO_CLASSES[int(c)] for c in pred["labels"].cpu().numpy()]
    latency = (time.perf_counter() - t0) * 1000
    dets = [Detection(l, round(float(s), 4), [round(float(v), 1) for v in b])
            for b, s, l in zip(boxes, scores, labels) if s >= conf]
    return ModelResult(name, round(latency, 1), dets)


def draw_boxes(image: Image.Image, result: ModelResult) -> np.ndarray:
    img = np.array(image.convert("RGB")).copy()
    for d in result.detections:
        x1, y1, x2, y2 = map(int, d.box)
        color = (0, 200, 0) if d.label == "person" else (0, 120, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, f"{d.label}: {d.score:.2f}", (x1, max(15, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return img


def compare_models(image: Image.Image, conf: float = 0.5, keys=None) -> dict:
    return {MODEL_KEYS[k]: run_model(k, image, conf) for k in (keys or MODEL_KEYS)}


def _snapshot(frame_bgr: np.ndarray, width: int = 480) -> str:
    h, w = frame_bgr.shape[:2]
    if w > width:
        frame_bgr = cv2.resize(frame_bgr, (width, int(h * width / w)))
    ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buf.tobytes()).decode()


def _downsample(points: list, n: int) -> list:
    if len(points) <= n:
        return points
    step = len(points) / n
    return [points[int(i * step)] for i in range(n)]


def to_browser_mp4(src: str, dst: str) -> bool:
    """Re-encode OpenCV's mp4v output to H.264 so browsers can play it. Returns False if
    ffmpeg is unavailable (the mp4v file still plays in VLC and most desktop players)."""
    import shutil
    import subprocess
    exe = shutil.which("ffmpeg")
    if not exe:
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return False
    r = subprocess.run([exe, "-y", "-loglevel", "error", "-i", src, "-c:v", "libx264", "-preset", "veryfast",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", dst], capture_output=True)
    return r.returncode == 0


# --------------------------------------------------------------------------------------
# Suspicious activity: loitering detection on video
# --------------------------------------------------------------------------------------
def analyze_loitering(video_path: str, dwell_seconds: float = 10.0, radius_frac: float = 0.15,
                      conf: float = 0.4, frame_stride: int = 1, max_frames: int | None = None,
                      annotated_out: str | None = None, snapshots: bool = False,
                      run_speed: float = 2.0) -> dict:
    """Track people with YOLOv8 + ByteTrack and flag anyone who stays within a small area
    (radius = radius_frac * frame diagonal) for at least `dwell_seconds`.

    Also flags fast movement (possible running): a person whose centre moves at least
    `run_speed` of their own body heights per second, measured over ~1 s. Using body height
    instead of pixels makes the rule work for people near to and far from the camera
    (walking is roughly 0.8-1 body heights/s, running 2-4).

    Heuristic, not a trained activity classifier: a flag means "review this footage",
    not proof of wrongdoing.
    """
    model = get_model("yolov8")
    if model is None:
        raise RuntimeError(_errors.get("yolov8", "YOLOv8 unavailable"))
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Could not open video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    radius = radius_frac * math.hypot(w, h)
    writer = None
    if annotated_out:
        writer = cv2.VideoWriter(annotated_out, cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps / frame_stride, (w, h))

    tracks: dict = {}  # id -> {anchor, anchor_t, first_t, last_t, flagged, max_dwell, hist, ...}
    events = []
    movement_events = []
    pending_snaps: list = []
    timeline: list = []  # [time_s, people_in_frame] per processed frame
    frame_idx = 0; processed = 0; peak_people = 0
    t_start = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and processed >= max_frames):
            break
        if frame_idx % frame_stride:
            frame_idx += 1
            continue
        t = frame_idx / fps
        # persist=False on the first frame resets the tracker so IDs don't leak between videos
        res = model.track(frame, persist=processed > 0, classes=[0], conf=conf, verbose=False,
                          tracker="bytetrack.yaml")[0]
        ids = res.boxes.id
        people = 0
        if ids is not None:
            for box, tid in zip(res.boxes.xyxy.cpu().numpy(), ids.int().cpu().tolist()):
                people += 1
                cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                tr = tracks.setdefault(tid, {"anchor": (cx, cy), "anchor_t": t, "first_t": t,
                                             "last_t": t, "flagged": False, "max_dwell": 0.0,
                                             "hist": deque(), "running": False, "max_speed": 0.0})
                # --- speed over the last ~1 s, in body heights per second
                hist = tr["hist"]
                hist.append((t, cx, cy, float(box[3] - box[1])))
                while hist and t - hist[0][0] > 1.0:
                    hist.popleft()
                speed = 0.0
                if len(hist) >= 3 and t - hist[0][0] >= 0.6:
                    body_h = statistics.median(p[3] for p in hist)
                    if body_h > 0:
                        speed = math.hypot(cx - hist[0][1], cy - hist[0][2]) / body_h / (t - hist[0][0])
                        tr["max_speed"] = max(tr["max_speed"], speed)
                running_now = speed >= run_speed
                if running_now and not tr["running"]:
                    tr["running"] = True
                    movement_events.append({"track_id": tid, "type": "running", "t_s": round(t, 2),
                                            "speed_body_heights_per_s": round(speed, 2),
                                            "box": [round(float(v), 1) for v in box]})
                if math.hypot(cx - tr["anchor"][0], cy - tr["anchor"][1]) > radius:
                    tr["anchor"], tr["anchor_t"] = (cx, cy), t  # moved on: restart dwell clock
                tr["last_t"] = t
                dwell = t - tr["anchor_t"]
                tr["max_dwell"] = max(tr["max_dwell"], dwell)
                newly_flagged = False
                if dwell >= dwell_seconds and not tr["flagged"]:
                    tr["flagged"] = True
                    newly_flagged = True
                    events.append({"track_id": tid, "type": "loitering",
                                   "start_s": round(tr["anchor_t"], 2), "flagged_at_s": round(t, 2),
                                   "box": [round(float(v), 1) for v in box]})
                x1, y1, x2, y2 = map(int, box)
                col = (0, 0, 255) if tr["flagged"] else (0, 140, 255) if running_now else (0, 200, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
                tag = (f"ID {tid} {dwell:.0f}s" + (" LOITERING" if tr["flagged"] else "")
                       + (" RUNNING" if running_now else ""))
                cv2.putText(frame, tag, (x1, max(15, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
                if newly_flagged and snapshots:
                    pending_snaps.append(len(events) - 1)
        # snapshots are taken after all boxes are drawn so every person in the frame is labelled
        for ei in pending_snaps:
            events[ei]["snapshot_jpeg_base64"] = _snapshot(frame)
        pending_snaps.clear()
        timeline.append([round(t, 2), people])
        peak_people = max(peak_people, people)
        if writer is not None:
            writer.write(frame)
        frame_idx += 1; processed += 1
    cap.release()
    if writer is not None:
        writer.release()
    elapsed = time.perf_counter() - t_start
    return {
        "video": {"fps": round(fps, 2), "width": w, "height": h,
                  "duration_s": round(frame_idx / fps, 2), "frames_processed": processed},
        "params": {"dwell_seconds": dwell_seconds, "radius_px": round(radius, 1), "conf": conf,
                   "frame_stride": frame_stride, "run_speed_body_heights_per_s": run_speed},
        "processing_fps": round(processed / elapsed, 2) if elapsed else None,
        "unique_people": len(tracks),
        "peak_people_in_frame": peak_people,
        "events": events,                    # loitering events (kept separate for older clients)
        "movement_events": movement_events,  # running / fast movement
        "timeline": _downsample(timeline, 300),
        "tracks": [{"track_id": k, "visible_s": round(v["last_t"] - v["first_t"], 2),
                    "max_dwell_s": round(v["max_dwell"], 2), "flagged": v["flagged"],
                    "max_speed_body_heights_per_s": round(v["max_speed"], 2), "ran": v["running"]}
                   for k, v in sorted(tracks.items())],
    }


# --------------------------------------------------------------------------------------
# Scene understanding: keyframes + full-class object inventory (feeds the AI description)
# --------------------------------------------------------------------------------------
def frame_to_jpeg_b64(frame_bgr: np.ndarray, max_side: int = 1024, quality: int = 85) -> str:
    """Downscale so the longest side is <= max_side and return base64 JPEG (for Claude vision)."""
    h, w = frame_bgr.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        frame_bgr = cv2.resize(frame_bgr, (max(1, int(w * scale)), max(1, int(h * scale))),
                               interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("Could not encode frame as JPEG")
    return base64.b64encode(buf.tobytes()).decode()


def sample_keyframes(video_path: str, n: int = 8) -> tuple[dict, list]:
    """Return (video_meta, [(time_s, frame_bgr), ...]) with up to n frames spread evenly
    over the video. Each frame is taken from the middle of one of n equal segments, so the
    often-black first and last frames are skipped."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Could not open video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    def targets(count: int) -> list:
        return sorted({min(count - 1, int((i + 0.5) * count / n)) for i in range(n)})

    frames = []
    if total > 0:  # fast path: seek straight to each target frame
        for i in targets(total):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, f = cap.read()
            if ok:
                frames.append((round(i / fps, 2), f))
    if total <= 0 or len(frames) < len(targets(total)):
        # Frame count unknown or seeking unsupported by this codec: count frames, then
        # read through once and keep only the targets (memory stays bounded).
        cap.release()
        cap = cv2.VideoCapture(video_path)
        total = 0
        while cap.grab():
            total += 1
        cap.release()
        frames = []
        if total:
            want = set(targets(total))
            cap = cv2.VideoCapture(video_path)
            for i in range(total):
                if not cap.grab():
                    break
                if i in want:
                    ok, f = cap.retrieve()
                    if ok:
                        frames.append((round(i / fps, 2), f))
    cap.release()
    if not frames:
        raise ValueError("Video has no readable frames")
    meta = {"fps": round(fps, 2), "width": w, "height": h,
            "duration_s": round(total / fps, 2), "frame_count": total}
    return meta, frames


def scene_inventory(frames: list, conf: float = 0.4) -> dict:
    """Run YOLOv8 on all 80 COCO classes in each keyframe and summarise what is visible.

    `frames` is [(time_s, frame_bgr), ...]. For every class we report the most instances
    seen in a single keyframe and in how many keyframes it appeared."""
    if get_model("yolov8") is None:
        raise RuntimeError(_errors.get("yolov8", "YOLOv8 unavailable"))
    keyframes, agg = [], {}
    for t, f in frames:
        r = run_model("yolov8", Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)), conf)
        counts = r.counts()
        flags = image_rule_flags(r.detections, f.shape[1], f.shape[0])
        keyframes.append({"t": t, "counts": counts, "person_count": counts.get("person", 0),
                          "flags": flags})
        for label, c in counts.items():
            a = agg.setdefault(label, {"max_in_frame": 0, "keyframes_seen": 0})
            a["max_in_frame"] = max(a["max_in_frame"], c)
            a["keyframes_seen"] += 1
    busiest = max(keyframes, key=lambda k: k["person_count"], default=None)
    if len({k["person_count"] for k in keyframes}) < 2:
        busiest_t = None  # same number of people throughout: no "busiest" moment
    else:
        busiest_t = busiest["t"]
    return {
        "keyframes_analyzed": len(keyframes),
        "detector": f"YOLOv8n, all COCO classes, conf >= {conf}",
        "peak_people_in_keyframe": busiest["person_count"] if busiest else 0,
        "busiest_keyframe_s": busiest_t,
        "objects": dict(sorted(agg.items(), key=lambda kv: (-kv[1]["max_in_frame"], kv[0]))),
        "keyframes": keyframes,
    }


# --------------------------------------------------------------------------------------
# Suspicious-activity rules (offline, explainable). Claude reviews these flags when online.
# --------------------------------------------------------------------------------------
CROWD_MIN = int(os.getenv("CROWD_MIN", "8"))            # people in view to call it a crowd
BAG_CLASSES = {"backpack", "handbag", "suitcase"}
WEAPON_LIKE = {"knife": "medium", "scissors": "medium", "baseball bat": "low"}
SEVERITY_RANK = {"none": 0, "low": 1, "medium": 2, "high": 3}
FLAG_NAMES = {"loitering": "possible loitering", "running": "person running / moving fast",
              "group_running": "several people running at once", "crowd": "crowd / gathering",
              "unattended_bag": "unattended bag", "possible_fall": "person possibly lying on the ground",
              "weapon_like_object": "weapon-like object visible",
              "distress_speech": "possible cry for help in the speech",
              "threatening_speech": "possible threatening words in the speech"}


def _point_box_distance(px: float, py: float, box: list) -> float:
    x1, y1, x2, y2 = box
    dx = max(x1 - px, 0, px - x2)
    dy = max(y1 - py, 0, py - y2)
    return math.hypot(dx, dy)


def image_rule_flags(dets: list, w: int, h: int) -> list:
    """Rule-based flags for one photo / frame from its detections (Detection objects or dicts)."""
    def get(d, k):
        return d[k] if isinstance(d, dict) else getattr(d, k)

    people = [d for d in dets if get(d, "label") == "person"]
    flags = []
    if len(people) >= CROWD_MIN:
        flags.append({"type": "crowd", "severity": "medium" if len(people) >= 2 * CROWD_MIN else "low",
                      "detail": f"{len(people)} people in view (crowd threshold {CROWD_MIN})"})
    heights = sorted(get(p, "box")[3] - get(p, "box")[1] for p in people)
    body_h = heights[len(heights) // 2] if heights else None
    for d in dets:
        label, box = get(d, "label"), get(d, "box")
        if label in BAG_CLASSES:
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            if body_h:
                gap = min(_point_box_distance(cx, cy, get(p, "box")) for p in people) / body_h
            else:
                gap = float("inf")
            if gap > 1.0:
                flags.append({"type": "unattended_bag", "severity": "low", "box": box,
                              "detail": f"{label} with nobody within about one body length"
                                        if people else f"{label} with no person in view"})
        if label in WEAPON_LIKE:
            flags.append({"type": "weapon_like_object", "severity": WEAPON_LIKE[label], "box": box,
                          "detail": f"{label} detected (score {get(d, 'score'):.2f}) - check the context"})
    for p in people:
        x1, y1, x2, y2 = get(p, "box")
        bw, bh = x2 - x1, y2 - y1
        mx, my = 0.02 * w, 0.02 * h
        at_edge = x1 <= mx or y1 <= my or x2 >= w - mx or y2 >= h - my  # cut-off people look wide too
        close_up = bw > 0.6 * w                                           # someone leaning into the camera
        if bh > 0 and bw / bh >= 1.3 and not at_edge and not close_up and bh >= 0.03 * h:
            flags.append({"type": "possible_fall", "severity": "medium", "box": get(p, "box"),
                          "detail": "person's box is wider than tall - they may be lying on the ground"})
    return flags


def video_rule_flags(report: dict) -> list:
    """Combine tracking events (loitering, running), crowd size and keyframe flags for a video."""
    flags = []
    p = report.get("params") or {}
    for e in report.get("events") or []:
        flags.append({"type": "loitering", "severity": "medium", "time_s": e["flagged_at_s"],
                      "track_id": e["track_id"],
                      "detail": f"person ID {e['track_id']} stayed within {p.get('radius_px')} px "
                                f"from {e['start_s']} s to {e['flagged_at_s']} s"})
    runs = report.get("movement_events") or []
    for e in runs:
        flags.append({"type": "running", "severity": "low", "time_s": e["t_s"], "track_id": e["track_id"],
                      "detail": f"person ID {e['track_id']} moving at {e['speed_body_heights_per_s']} "
                                "body heights/s (walking is about 1)"})
    # 3+ different people starting to run within 3 s of each other: possible panic / fleeing
    times = sorted(e["t_s"] for e in runs)
    for i in range(len(times)):
        group = [t for t in times[i:] if t - times[i] <= 3.0]
        if len(group) >= 3:
            flags.append({"type": "group_running", "severity": "medium", "time_s": times[i],
                          "detail": f"{len(group)} people started running within 3 s"})
            break
    sc = report.get("scene") or {}
    peak = max(report.get("peak_people_in_frame") or 0, sc.get("peak_people_in_keyframe") or 0)
    if peak >= CROWD_MIN:
        flags.append({"type": "crowd", "severity": "medium" if peak >= 2 * CROWD_MIN else "low",
                      "detail": f"up to {peak} people in view at once (crowd threshold {CROWD_MIN})"})
    by_type: dict = {}
    for k in sc.get("keyframes") or []:
        for f in k.get("flags") or []:
            if f["type"] == "crowd":
                continue
            g = by_type.setdefault(f["type"], {"times": [], "severity": f["severity"], "detail": f["detail"]})
            g["times"].append(k["t"])
            if SEVERITY_RANK[f["severity"]] > SEVERITY_RANK[g["severity"]]:
                g["severity"], g["detail"] = f["severity"], f["detail"]
    for typ, g in by_type.items():
        ts = sorted(set(g["times"]))
        sev, detail = g["severity"], g["detail"]
        if typ == "unattended_bag" and len(ts) >= 2:
            sev = "medium"
            detail = f"a bag with nobody near it in {len(ts)} keyframes ({ts[0]} s to {ts[-1]} s)"
        flags.append({"type": typ, "severity": sev, "time_s": ts[0], "seen_at_s": ts,
                      "detail": detail + (f" (seen at {', '.join(map(str, ts))} s)" if typ != "unattended_bag" else "")})
    if report.get("speech"):
        from speech import speech_flags
        flags += speech_flags(report["speech"])
    return sorted(flags, key=lambda f: (f.get("time_s") is None, f.get("time_s") or 0))


def risk_level(flags: list) -> str:
    return max((f["severity"] for f in flags), key=SEVERITY_RANK.get, default="none")
