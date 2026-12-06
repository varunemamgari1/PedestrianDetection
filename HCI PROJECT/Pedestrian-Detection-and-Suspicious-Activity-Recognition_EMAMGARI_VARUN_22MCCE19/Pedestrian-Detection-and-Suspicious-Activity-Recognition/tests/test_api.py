"""api.py: every REST endpoint through FastAPI's TestClient (offline AI, fake Whisper)."""
import base64
import io

import pytest

import api
import media


def upload(path, name=None, mime="application/octet-stream"):
    return {"file": (name or path.split("/")[-1], open(path, "rb"), mime)}


# ------------------------------------------------------------------ service
def test_root_redirects_to_web_app(client):
    r = client.get("/", follow_redirects=False)
    assert r.status_code in (302, 307) and r.headers["location"] == "/app/"


def test_web_app_is_served(client):
    r = client.get("/app/")
    assert r.status_code == 200 and "SentryVision" in r.text and "/describe-image" in r.text


def test_openapi_docs(client):
    docs = client.get("/docs")
    assert docs.status_code == 200 and "/app/swagger/swagger-ui-bundle.js" in docs.text  # local copy: works offline
    assert client.get("/app/swagger/swagger-ui-bundle.js").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    for p in ("/detect", "/describe-image", "/describe-video", "/analyze-video", "/transcribe", "/chat", "/ai/status"):
        assert p in paths


def test_health(client):
    j = client.get("/health").json()
    assert j["status"] == "ok" and j["chat_provider"] == "offline" and j["ai_vision"] is False
    assert j["speech"]["engine"] == "faster-whisper"


def test_models(client):
    j = client.get("/models", params={"load": True}).json()
    assert set(j) == {"yolov8", "ssd", "faster_rcnn"} and all(m["loaded"] for m in j.values())


def test_ai_status_offline(client):
    j = client.get("/ai/status").json()
    assert j["ok"] is False and j["provider"] == "offline" and "No AI connected" in j["message"]


def test_speech_status(client):
    j = client.get("/speech/status").json()
    assert j["model"] and j["loaded"] is False
    j = client.get("/speech/status", params={"load": True}).json()
    assert "disabled in tests" in j["error"]


# ------------------------------------------------------------------ /detect
@pytest.mark.parametrize("model,name", [("yolov8", "YOLOv8"), ("ssd", "SSD"), ("faster_rcnn", "Faster R-CNN")])
def test_detect_single_model(client, bus_path, model, name):
    r = client.post("/detect", files=upload(bus_path, mime="image/jpeg"), params={"model": model})
    assert r.status_code == 200
    j = r.json()
    assert list(j["results"]) == [name] and j["image"] == {"filename": "bus.jpg", "width": 810, "height": 1080}
    res = j["results"][name]
    assert res["error"] is None and res["latency_ms"] > 0 and "person_count" in res and "image_base64" not in res


@pytest.mark.slow
def test_detect_all_with_images(client, bus_path):
    j = client.post("/detect", files=upload(bus_path), params={"model": "all", "return_images": True}).json()
    assert list(j["results"]) == ["YOLOv8", "SSD", "Faster R-CNN"]
    for res in j["results"].values():
        assert base64.b64decode(res["image_base64"])[:2] == b"\xff\xd8"
    assert j["session_id"] in api.SESSIONS and api.SESSIONS[j["session_id"]]["last"] == "image"


def test_detect_counts_people(client, bus_path):
    j = client.post("/detect", files=upload(bus_path), params={"model": "yolov8", "confidence": 0.5}).json()
    assert j["results"]["YOLOv8"]["person_count"] >= 3 and j["results"]["YOLOv8"]["counts"]["bus"] == 1


def test_detect_rejects_non_image(client):
    r = client.post("/detect", files={"file": ("x.jpg", io.BytesIO(b"not an image"), "image/jpeg")})
    assert r.status_code == 415


def test_detect_rejects_large_image(client, bus_path, monkeypatch):
    monkeypatch.setattr(api, "MAX_IMAGE_MB", 0.01)
    assert client.post("/detect", files=upload(bus_path)).status_code == 413


@pytest.mark.parametrize("params", [{"model": "resnet"}, {"confidence": 1.5}, {"confidence": -0.1}])
def test_detect_validates_parameters(client, bus_path, params):
    assert client.post("/detect", files=upload(bus_path), params=params).status_code == 422


def test_detect_requires_file(client):
    assert client.post("/detect").status_code == 422


def test_detect_reports_503_when_no_model_runs(client, bus_path, monkeypatch):
    import detection as D
    monkeypatch.setattr(D, "get_model", lambda key: None)
    r = client.post("/detect", files=upload(bus_path), params={"model": "yolov8"})
    assert r.status_code == 503 and r.json()["detail"]["message"] == "No model could run"


# ------------------------------------------------------------------ /describe-image
def test_describe_image(client, bus_path):
    j = client.post("/describe-image", files=upload(bus_path), params={"return_image": True}).json()
    assert j["person_count"] >= 3 and j["objects"]["bus"] == 1 and j["detector"].startswith("YOLOv8n")
    assert j["ai_provider"] == "offline" and "photo shows" in j["ai_description"] and j["ai_people_count"] is None
    sa = j["suspicious_activity"]
    assert sa["overall_risk"] == "none" and sa["checked_by"].startswith("rules only")
    assert base64.b64decode(j["image_base64"])[:2] == b"\xff\xd8" and "warning" in j
    s = api.SESSIONS[j["session_id"]]
    assert s["last"] == "image" and len(s["frames"]["image"]) == 1


def test_detect_after_describe_keeps_same_photo(client, bus_path):
    sid = client.post("/describe-image", files=upload(bus_path)).json()["session_id"]
    client.post("/detect", files=upload(bus_path), params={"model": "yolov8", "session_id": sid})
    assert "image" in api.SESSIONS[sid] and api.SESSIONS[sid]["frames"]["image"]


def test_detect_with_different_photo_drops_old_description(client, bus_path, tmp_path):
    from PIL import Image
    other = tmp_path / "flipped.jpg"
    Image.open(bus_path).transpose(Image.FLIP_LEFT_RIGHT).save(other)
    sid = client.post("/describe-image", files=upload(bus_path)).json()["session_id"]
    client.post("/detect", files=upload(str(other)), params={"model": "yolov8", "session_id": sid})
    assert "image" not in api.SESSIONS[sid] and "image" not in api.SESSIONS[sid]["frames"]


# ------------------------------------------------------------------ /describe-video
def test_describe_video_quick_mode(client, static_video):
    j = client.post("/describe-video", files=upload(static_video, mime="video/mp4"), params={"n_frames": 4}).json()
    assert j["mode"] == "quick" and j["unique_people"] is None and j["peak_people_in_frame"] >= 3
    assert j["objects"]["person"] >= 3 and j["scene"]["keyframes_analyzed"] == 4
    assert j["speech"]["has_audio"] is False and j["ai_provider"] == "offline"
    assert "most people visible at once" in j["people_count_method"]
    assert len(api.SESSIONS[j["session_id"]]["frames"]["video"]) == 4


def test_describe_video_without_transcription(client, static_video):
    j = client.post("/describe-video", files=upload(static_video), params={"n_frames": 2, "transcribe": False}).json()
    assert "speech" not in j


def test_describe_video_rejects_bad_file(client):
    assert client.post("/describe-video", files=upload(media.corrupt_file())).status_code == 415


def test_describe_video_rejects_large_file(client, static_video, monkeypatch):
    monkeypatch.setattr(api, "MAX_VIDEO_MB", 0.001)
    assert client.post("/describe-video", files=upload(static_video)).status_code == 413


def test_describe_video_bad_language(client, video_with_audio):
    if not video_with_audio:
        pytest.skip("ffmpeg not available")
    r = client.post("/describe-video", files=upload(video_with_audio), params={"language": "zz", "n_frames": 2})
    assert r.status_code == 422


# ------------------------------------------------------------------ /analyze-video
@pytest.mark.slow
def test_analyze_video_loitering_and_annotated_video(client, static_video):
    j = client.post("/analyze-video", files=upload(static_video),
                    params={"dwell_seconds": 4, "return_video": True, "snapshots": True}).json()
    assert j["mode"] == "tracked" and j["unique_people"] >= 3 and len(j["events"]) >= 3
    assert all(e["snapshot_jpeg_base64"] for e in j["events"])
    sa = j["suspicious_activity"]
    assert sa["overall_risk"] == "medium" and "possible loitering" in sa["summary"]
    r = client.get(j["video_url"])
    assert r.status_code == 200 and r.headers["content-type"] == "video/mp4" and len(r.content) > 1000


@pytest.mark.slow
def test_analyze_video_with_description(client, static_video):
    j = client.post("/analyze-video", files=upload(static_video),
                    params={"describe": True, "n_frames": 3, "frame_stride": 2}).json()
    assert j["scene"]["keyframes_analyzed"] == 3 and j["objects"]["person"] >= 3
    assert j["ai_provider"] == "offline" and "tracked people" in j["ai_description"]
    assert "video_url" not in j


@pytest.mark.slow
def test_analyze_video_running(client, running_video):
    j = client.post("/analyze-video", files=upload(running_video), params={"confidence": 0.3}).json()
    assert len(j["movement_events"]) == 1
    assert any(f["type"] == "running" for f in j["suspicious_activity"]["flags"])


def test_analyze_video_rejects_bad_file(client):
    assert client.post("/analyze-video", files=upload(media.corrupt_file())).status_code == 415


@pytest.mark.parametrize("params", [{"dwell_seconds": 0}, {"radius_frac": 2}, {"frame_stride": 11}, {"run_speed": 0}])
def test_analyze_video_validates_parameters(client, static_video, params):
    assert client.post("/analyze-video", files=upload(static_video), params=params).status_code == 422


@pytest.mark.parametrize("name", ["../secret.mp4", "abc.mp4", "0123456789abcdef.avi"])
def test_videos_endpoint_rejects_bad_names(client, name):
    assert client.get(f"/videos/{name}").status_code == 404


def test_videos_endpoint_unknown_id(client):
    assert client.get("/videos/0123456789abcdef.mp4").status_code == 404


# ------------------------------------------------------------------ /transcribe
def test_transcribe_rejects_unsupported_type(client):
    r = client.post("/transcribe", files={"file": ("notes.txt", io.BytesIO(b"hi"), "text/plain")})
    assert r.status_code == 415


def test_transcribe_503_when_whisper_unavailable(client, tone_wav):
    r = client.post("/transcribe", files=upload(tone_wav, mime="audio/wav"))
    assert r.status_code == 503 and r.json()["detail"]["message"] == "Speech recognition is not available"


def test_transcribe_with_fake_whisper(client, tone_wav, fake_whisper):
    fake_whisper.set("hi", lines=[(0.5, 1.5, "बचाओ! पुलिस बुलाओ")], english=[(0.5, 1.5, "Help! Call the police")])
    j = client.post("/transcribe", files=upload(tone_wav), params={"summarize": True}).json()
    assert j["speech"]["language_name"] == "Hindi" and j["speech"]["segments"][0]["text_en"] == "Help! Call the police"
    assert j["suspicious_activity"]["overall_risk"] == "medium"
    assert j["suspicious_activity"]["flags"][0]["type"] == "distress_speech"
    assert j["ai_provider"] == "offline" and "Speech in Hindi" in j["ai_summary"]
    assert api.SESSIONS[j["session_id"]]["last"] == "speech"


def test_transcribe_video_without_audio(client, static_video, fake_whisper):
    j = client.post("/transcribe", files=upload(static_video)).json()
    assert j["speech"]["has_audio"] is False and j["suspicious_activity"]["overall_risk"] == "none"


def test_transcribe_bad_language(client, tone_wav, fake_whisper):
    assert client.post("/transcribe", files=upload(tone_wav), params={"language": "klingon"}).status_code == 422


# ------------------------------------------------------------------ /chat and sessions
def test_chat_new_session(client):
    j = client.post("/chat", json={"message": "hello"}).json()
    assert j["provider"] == "offline" and j["reply"].startswith("Hi!") and len(j["session_id"]) == 12


def test_chat_about_detection_results(client, bus_path):
    sid = client.post("/detect", files=upload(bus_path), params={"model": "yolov8"}).json()["session_id"]
    j = client.post("/chat", json={"message": "How many people?", "session_id": sid}).json()
    assert "YOLOv8:" in j["reply"] and j["session_id"] == sid


def test_chat_history_is_capped(client):
    sid = client.post("/chat", json={"message": "hello"}).json()["session_id"]
    for i in range(12):
        client.post("/chat", json={"message": f"question {i}", "session_id": sid})
    assert len(api.SESSIONS[sid]["history"]) == 20


@pytest.mark.parametrize("body", [{"message": ""}, {"message": "x" * 2001}, {}])
def test_chat_validation(client, body):
    assert client.post("/chat", json=body).status_code == 422


def test_session_lifecycle(client, bus_path):
    assert client.get("/sessions/nope").status_code == 404
    sid = client.post("/describe-image", files=upload(bus_path)).json()["session_id"]
    client.post("/chat", json={"message": "hello", "session_id": sid})
    j = client.get(f"/sessions/{sid}").json()
    assert j["last_upload"] == "image" and j["image_description"] and j["frames_for_chat"] == {"image": 1}
    assert j["chat_turns"] == 1 and j["has_detection"] is False
    ctx = {"confidence": 0.5, "image": {"width": 1, "height": 1},
           "results": {"YOLOv8": {"person_count": 2, "counts": {"person": 2}, "latency_ms": 90, "detections": []}}}
    assert client.put(f"/sessions/{sid}/detection", json=ctx).json()["models"] == ["YOLOv8"]
    assert client.get(f"/sessions/{sid}").json()["has_detection"] is True
    assert "YOLOv8 90 ms" in client.post("/chat", json={"message": "which model was fastest?", "session_id": sid}).json()["reply"]
    assert client.delete(f"/sessions/{sid}").json() == {"cleared": sid}
    assert client.get(f"/sessions/{sid}").status_code == 404


def test_session_put_validation(client):
    assert client.put("/sessions/abc/detection", json={"results": {}}).status_code == 422


def test_sessions_are_capped(client, monkeypatch):
    monkeypatch.setattr(api, "MAX_SESSIONS", 3)
    ids = [client.post("/chat", json={"message": "hello"}).json()["session_id"] for _ in range(5)]
    assert list(api.SESSIONS) == ids[-3:]
