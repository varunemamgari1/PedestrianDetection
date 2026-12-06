"""detection.py: model loading, inference, drawing, keyframes, object inventory, tracking."""
import base64
import os

import cv2
import numpy as np
import pytest

import detection as D
import media


# ------------------------------------------------------------------ loading
def test_model_keys():
    assert D.MODEL_KEYS == {"yolov8": "YOLOv8", "ssd": "SSD", "faster_rcnn": "Faster R-CNN"}


def test_all_models_load():
    status = D.model_status()
    assert set(status) == set(D.MODEL_KEYS)
    assert all(s["loaded"] and s["error"] is None for s in status.values())


def test_get_model_is_cached():
    assert D.get_model("yolov8") is D.get_model("yolov8")


def test_unknown_model_key_raises():
    with pytest.raises(KeyError):
        D._load("not_a_model")


def test_load_failure_is_reported_not_raised(monkeypatch):
    monkeypatch.setitem(D.MODEL_KEYS, "broken", "Broken")
    monkeypatch.setattr(D, "_load", lambda key: (_ for _ in ()).throw(OSError("weights missing")))
    try:
        assert D.get_model("broken") is None
        assert "weights missing" in D.model_status()["broken"]["error"]
        r = D.run_model("broken", None)
        assert r.error and r.detections == [] and r.latency_ms == 0.0
    finally:
        D._errors.pop("broken", None)


def test_yolo_weights_found_next_to_module(monkeypatch, tmp_path):
    monkeypatch.delenv("YOLO_WEIGHTS", raising=False)
    monkeypatch.chdir(tmp_path)  # started from another folder
    assert D._yolo_weights() == os.path.join(D.HERE, "yolov8n.pt")


def test_yolo_weights_env_override(monkeypatch):
    monkeypatch.setenv("YOLO_WEIGHTS", "/some/where/custom.pt")
    assert D._yolo_weights() == "/some/where/custom.pt"


@pytest.mark.slow
def test_offline_weights_from_env(monkeypatch, tmp_path):
    """SSD_WEIGHTS loads a local state_dict instead of downloading."""
    import torch
    import torchvision
    path = tmp_path / "ssd.pth"
    torch.save(torchvision.models.detection.ssd300_vgg16(weights=None, weights_backbone=None).state_dict(), path)
    monkeypatch.setenv("SSD_WEIGHTS", str(path))
    m = D._load("ssd")
    assert not m.training and type(m).__name__ == "SSD"


# ------------------------------------------------------------------ inference
@pytest.mark.parametrize("key", list(D.MODEL_KEYS))
def test_run_model_returns_valid_result(key, bus_image):
    r = D.run_model(key, bus_image, 0.5)
    assert r.error is None and r.model == D.MODEL_KEYS[key] and r.latency_ms > 0
    w, h = bus_image.size
    for d in r.detections:
        x1, y1, x2, y2 = d.box
        assert 0 <= d.score <= 1 and d.score >= 0.5
        assert -1 <= x1 < x2 <= w + 1 and -1 <= y1 < y2 <= h + 1
        assert d.label in D.COCO_CLASSES or d.label in D.get_model("yolov8").names.values()


def test_yolo_finds_people_and_bus(bus_image):
    c = D.run_model("yolov8", bus_image, 0.5).counts()
    assert c.get("person", 0) >= 3 and c.get("bus") == 1


@pytest.mark.parametrize("key", ["ssd", "faster_rcnn"])
def test_pretrained_torchvision_models_find_people(key, bus_image, pretrained):
    pretrained(key)
    c = D.run_model(key, bus_image, 0.5).counts()
    assert c.get("person", 0) >= 3 and c.get("bus", 0) >= 1


def test_higher_confidence_never_adds_detections(bus_image):
    low = D.run_model("yolov8", bus_image, 0.3).detections
    high = D.run_model("yolov8", bus_image, 0.8).detections
    assert len(high) <= len(low)
    assert all(d.score >= 0.8 for d in high)


def test_counts_sorted_and_to_dict():
    r = D.ModelResult("X", 12.3, [D.Detection("car", 0.9, [0, 0, 1, 1]), D.Detection("person", 0.8, [0, 0, 1, 1]),
                                   D.Detection("person", 0.7, [0, 0, 1, 1])])
    assert list(r.counts().items()) == [("person", 2), ("car", 1)]
    d = r.to_dict()
    assert d["person_count"] == 2 and d["counts"] == {"person": 2, "car": 1} and len(d["detections"]) == 3


def test_compare_models_all_and_subset(bus_image):
    assert list(D.compare_models(bus_image, 0.5)) == ["YOLOv8", "SSD", "Faster R-CNN"]
    assert list(D.compare_models(bus_image, 0.5, ["yolov8"])) == ["YOLOv8"]


def test_draw_boxes_keeps_size_and_draws(bus_image):
    r = D.run_model("yolov8", bus_image, 0.5)
    out = D.draw_boxes(bus_image, r)
    assert out.shape == (bus_image.height, bus_image.width, 3)
    assert not np.array_equal(out, np.array(bus_image))


def test_draw_boxes_without_detections_is_unchanged(bus_image):
    out = D.draw_boxes(bus_image, D.ModelResult("X", 0.0, []))
    assert np.array_equal(out, np.array(bus_image))


# ------------------------------------------------------------------ JPEG / keyframes / inventory
def test_frame_to_jpeg_b64_downscales():
    frame = np.zeros((2000, 1000, 3), np.uint8)
    img = cv2.imdecode(np.frombuffer(base64.b64decode(D.frame_to_jpeg_b64(frame, 500)), np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[:2] == (500, 250)


def test_frame_to_jpeg_b64_keeps_small_frames():
    frame = np.zeros((100, 80, 3), np.uint8)
    img = cv2.imdecode(np.frombuffer(base64.b64decode(D.frame_to_jpeg_b64(frame, 500)), np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[:2] == (100, 80)


def test_sample_keyframes(static_video):
    meta, frames = D.sample_keyframes(static_video, 6)
    assert len(frames) == 6
    times = [t for t, _ in frames]
    assert times == sorted(times) and times[0] > 0 and times[-1] < meta["duration_s"]
    assert meta["width"] == 480 and meta["height"] == 640 and meta["fps"] == 5.0
    assert abs(meta["duration_s"] - 12.0) < 0.3


def test_sample_keyframes_more_than_available(empty_video):
    meta, frames = D.sample_keyframes(empty_video, 500)
    assert len(frames) == meta["frame_count"]


def test_sample_keyframes_bad_file():
    with pytest.raises(ValueError):
        D.sample_keyframes(media.corrupt_file(), 4)


def test_scene_inventory(static_video):
    _, frames = D.sample_keyframes(static_video, 4)
    sc = D.scene_inventory(frames, 0.4)
    assert sc["keyframes_analyzed"] == 4
    assert sc["peak_people_in_keyframe"] >= 3
    counts = {k["person_count"] for k in sc["keyframes"]}
    if len(counts) == 1:                                # same number of people in every keyframe
        assert sc["busiest_keyframe_s"] is None
    else:                                               # (video compression can reveal a 4th, cut-off person)
        assert sc["busiest_keyframe_s"] in [k["t"] for k in sc["keyframes"]]
    assert sc["objects"]["person"]["keyframes_seen"] == 4
    assert all("flags" in k and "counts" in k for k in sc["keyframes"])


def test_scene_inventory_empty(empty_video):
    _, frames = D.sample_keyframes(empty_video, 3)
    sc = D.scene_inventory(frames)
    assert sc["peak_people_in_keyframe"] == 0 and sc["objects"] == {}


# ------------------------------------------------------------------ tracking: loitering and running
@pytest.mark.slow
def test_loitering_flagged_for_people_standing_still(static_video, tmp_path):
    out = str(tmp_path / "annotated.mp4")
    rep = D.analyze_loitering(static_video, dwell_seconds=5, radius_frac=0.15, conf=0.4,
                              annotated_out=out, snapshots=True)
    assert rep["unique_people"] >= 3 and rep["peak_people_in_frame"] >= 3
    assert len(rep["events"]) == rep["unique_people"]
    e = rep["events"][0]
    assert e["type"] == "loitering" and e["flagged_at_s"] - e["start_s"] >= 5
    assert base64.b64decode(e["snapshot_jpeg_base64"])[:2] == b"\xff\xd8"  # a JPEG
    assert os.path.getsize(out) > 1000
    assert rep["params"]["radius_px"] == pytest.approx(0.15 * np.hypot(480, 640), abs=0.1)
    assert all(t["flagged"] for t in rep["tracks"])
    assert rep["timeline"][0][1] >= 3


@pytest.mark.slow
def test_no_loitering_when_dwell_longer_than_video(static_video):
    rep = D.analyze_loitering(static_video, dwell_seconds=60)
    assert rep["events"] == [] and rep["unique_people"] >= 3
    assert max(t["max_dwell_s"] for t in rep["tracks"]) < 60


@pytest.mark.slow
def test_frame_stride_processes_fewer_frames(static_video):
    rep = D.analyze_loitering(static_video, dwell_seconds=5, frame_stride=3)
    assert rep["video"]["frames_processed"] == 20  # 60 frames / 3
    assert rep["events"]


@pytest.mark.slow
def test_max_frames_limit(static_video):
    rep = D.analyze_loitering(static_video, max_frames=10)
    assert rep["video"]["frames_processed"] == 10


@pytest.mark.slow
def test_running_person_flagged(running_video):
    rep = D.analyze_loitering(running_video, conf=0.3, run_speed=2.0)
    assert rep["unique_people"] == 1
    assert len(rep["movement_events"]) == 1
    ev = rep["movement_events"][0]
    assert ev["type"] == "running" and ev["speed_body_heights_per_s"] == pytest.approx(3.5, abs=0.5)
    assert rep["tracks"][0]["ran"] is True


@pytest.mark.slow
def test_walking_person_not_flagged(walking_video):
    rep = D.analyze_loitering(walking_video, conf=0.3, run_speed=2.0)
    assert rep["unique_people"] == 1 and rep["movement_events"] == []
    assert rep["tracks"][0]["max_speed_body_heights_per_s"] == pytest.approx(0.6, abs=0.2)


def test_empty_video_has_no_people(empty_video):
    rep = D.analyze_loitering(empty_video)
    assert rep["unique_people"] == 0 and rep["events"] == [] and rep["peak_people_in_frame"] == 0


def test_analyze_bad_video():
    with pytest.raises(ValueError):
        D.analyze_loitering(media.corrupt_file())


# ------------------------------------------------------------------ browser video
def test_to_browser_mp4(static_video, tmp_path):
    dst = str(tmp_path / "out.mp4")
    if not media.ffmpeg_exe():
        pytest.skip("ffmpeg not available")
    assert D.to_browser_mp4(static_video, dst) is True
    cap = cv2.VideoCapture(dst)
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) > 0


def test_to_browser_mp4_without_ffmpeg(monkeypatch, tmp_path):
    import builtins
    import shutil
    monkeypatch.setattr(shutil, "which", lambda name: None)
    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "imageio_ffmpeg":
            raise ImportError("no imageio_ffmpeg")
        return real_import(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert D.to_browser_mp4("in.mp4", str(tmp_path / "out.mp4")) is False
