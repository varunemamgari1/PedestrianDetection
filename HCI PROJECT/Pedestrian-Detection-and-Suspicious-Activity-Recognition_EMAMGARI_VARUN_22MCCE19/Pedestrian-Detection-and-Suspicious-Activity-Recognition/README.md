# Pedestrian Detection and Suspicious Activity Recognition

**EMAMGARI VARUN** · Registration No. 22MCCE19 · University of Hyderabad, Hyderabad

Compare **YOLOv8n**, **SSD300-VGG16** and **Faster R-CNN (ResNet-50 FPN)** on images, **count people and
objects in videos**, check photos and videos for **suspicious activity** (loitering, running, people lying
on the ground, unattended bags, weapon-like objects, crowds, cries for help or threats in the speech - plus
the AI's own visual check), **transcribe what people say in a video or audio file in any language** (with an
English translation), get an **AI description of a photo or video**, and ask an **AI assistant** follow-up
questions about it. The AI runs
**free on your own computer through Ollama (no key, no internet needed)**, or through Claude if you add an API key.
Everything is available through a **web application (SentryVision)** served by a **FastAPI REST API**
(plus the original Streamlit UI).

## Quick start

* **Windows:** double-click `run.bat`  ·  **Mac/Linux:** `bash run.sh`
* If **Ollama** is installed, it is started and used automatically (it offers a one-time download of a
  vision model if you have none). Without Ollama it asks for an optional Anthropic API key (Enter to skip).
* Open **http://localhost:8000** for the web app and **http://localhost:8000/docs** for the API docs.
* Check the AI connection at **http://localhost:8000/ai/status**.

## Files

| File | What it does |
| --- | --- |
| `detection.py` | Shared core: lazy model loading, detection, drawing, loitering + running analyser, keyframe sampling, object inventory, suspicious-activity rules |
| `api.py` | FastAPI service (`/health`, `/ai/status`, `/models`, `/detect`, `/describe-image`, `/describe-video`, `/analyze-video`, `/videos/{id}.mp4`, `/chat`, `/sessions/{id}`); serves the web app at `/` |
| `static/index.html` | SentryVision web app: image comparison, video loitering with snapshots, timeline and annotated video, AI chat, API reference |
| `static/swagger/` | Local copy of Swagger UI (Apache-2.0) so `/docs` also works without internet |
| `requirements-dev.txt` | Test packages (pytest, httpx) |
| `chatbot.py` | AI assistant + describer: Claude (if a key is set) → free local Ollama → offline fallback; structured people-count + suspicious-activity report; reads `.env`; explains connection problems |
| `local_ai.py` | Ollama client: finds Ollama on `localhost:11434`, auto-picks an installed vision model, sends images, JSON-schema answers |
| `speech.py` | Speech-to-text with faster-whisper (local, ~100 languages): language detection, timed lines, English translation, cry-for-help / threat flags |
| `tests/` | pytest suite (255 tests: 254 pass, 1 optional real-Whisper test is skipped) for every module, endpoint and the Streamlit UI - see **Tests** below |
| `app.py` | Optional Streamlit UI (`run_streamlit.bat` or `streamlit run app.py`) with an API-key box, "Describe with AI", "Quick AI summary" and a risk panel |
| `.env.example` | Template for your `.env` (API key and options). `.env` itself is in `.gitignore` |
| `benchmark.py` | CPU/GPU latency benchmark of the three detectors |

## Setup

```bash
pip install -r requirements.txt
```

Model weights download automatically on first use (YOLOv8 from GitHub, SSD/Faster R-CNN from
download.pytorch.org). Offline? Put the `.pth` files somewhere and set `SSD_WEIGHTS=/path/ssd300_vgg16_coco-b556d3b4.pth`
and `FRCNN_WEIGHTS=/path/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth`.

## AI assistant: free local AI (Ollama) or Claude

The project tries these in order and falls back automatically:
**Claude** (only if `ANTHROPIC_API_KEY` is set) → **Ollama** (free, on your computer) → **offline summaries**.

### Free local AI with Ollama (no key, works without internet)

1. Install Ollama from https://ollama.com/download and open it (it runs in the background / system tray).
2. One time, download a model that can look at images (about 3 GB):
   ```bash
   ollama pull qwen3-vl:4b        # alternative: ollama pull gemma3:4b
   ```
   `run.bat` / `run.sh` offer to do this for you.
3. Start the project. The console prints `[AI] Free local AI: Ollama model qwen3-vl:4b ...` and
   `http://localhost:8000/ai/status` (Streamlit: **Test AI connection**) confirms it.

Any installed Ollama model with vision works (qwen3-vl, gemma3, llama3.2-vision, llava, minicpm-v ...);
set `OLLAMA_MODEL=...` in `.env` to choose one. With only a text model (e.g. `llama3.2`) the chat still works,
but descriptions are written from the detector results because the model can't see the pictures.

Speed: on a laptop without a graphics card a 4B vision model takes roughly 20-90 s per photo and a few
minutes per video description (the first call also loads the model). To make it faster send fewer images:
`OLLAMA_MAX_IMAGES=2`, `OLLAMA_IMAGE_SIZE=512`, `OLLAMA_CHAT_FRAMES=1` in `.env`. It needs about 4-6 GB of free RAM.

### Claude (optional, best quality, needs an API key and internet)

1. Create a key at **platform.claude.com → Settings → API keys** and add credit under **Billing**.
   A Claude.ai chat subscription (Pro etc.) is billed separately and does not cover API calls.
2. Put `ANTHROPIC_API_KEY=sk-ant-...` in `.env` (copy `.env.example`), or paste it in the Streamlit
   sidebar under **🤖 AI connection → Connect Claude**. Never share the key or commit `.env`.

### If it still says offline

`/ai/status` (or **Test AI connection**) explains why:

| Message / `reason` | Fix |
| --- | --- |
| Ollama is not running | Open the Ollama app, or run `ollama serve` |
| Ollama has no chat / vision model | `ollama pull qwen3-vl:4b` |
| `OLLAMA_MODEL=... is not installed` | `ollama pull <that model>` or remove `OLLAMA_MODEL` from `.env` |
| Claude `invalid_key` | Key rejected - copy a fresh one, without quotes or spaces |
| Claude `no_credit` | Add API credit under Billing |
| Claude `no_internet` | Check Wi-Fi, firewall, college proxy or VPN (Ollama keeps working offline) |
| `sdk_missing` | Run `pip install -r requirements.txt` inside the project's `.venv` |

Force one backend with `AI_PROVIDER=ollama`, `AI_PROVIDER=claude` or `AI_PROVIDER=offline` in `.env`.

Optional settings in `.env`: `ANTHROPIC_MODEL` (default `claude-haiku-5-5`), `CHAT_MAX_FRAMES` (photo/keyframes
re-sent with each chat question, default 6, 0 = none), `CROWD_MIN` (people counted as a crowd, default 8).

Without a key, or when the machine is offline, every AI feature still answers with an offline summary
and the rule-based suspicious-activity check, and the response says `"ai_provider": "offline"` with a
`warning` that explains why.

## Run

```bash
uvicorn api:app --port 8000          # web app -> http://localhost:8000 , API docs -> /docs
streamlit run app.py                 # optional Streamlit UI -> http://localhost:8501
```

## API examples

```bash
# Detect with all three models
curl -F file=@street.jpg "http://localhost:8000/detect?model=all&confidence=0.5"

# Loitering: flag anyone who stays within 15% of the frame diagonal for 10 s,
# keep an annotated video (download from video_url) and a snapshot per event
curl -F file=@cctv.mp4 "http://localhost:8000/analyze-video?dwell_seconds=10&radius_frac=0.15&frame_stride=2&return_video=true&snapshots=true&session_id=<id>"

# Ask the assistant about that session's results
curl -H "Content-Type: application/json" \
     -d '{"message":"Was anyone loitering?","session_id":"<id>"}' http://localhost:8000/chat
```

Python client:

```python
import requests
r = requests.post("http://localhost:8000/detect", files={"file": open("street.jpg", "rb")}).json()
sid = r["session_id"]
print(requests.post("http://localhost:8000/chat",
                    json={"message": "Which model was fastest?", "session_id": sid}).json()["reply"])
```

## AI description of photos and videos

| Endpoint | What you get | Speed |
| --- | --- | --- |
| `POST /describe-image` | YOLOv8 person + object counts, boxes, suspicious-activity check, Claude's description and people count | ~1-5 s |
| `POST /describe-video` | **Quick mode.** Samples `n_frames` keyframes (default 8), counts people and all object types, checks the keyframes for suspicious activity, and Claude describes what happens over time | seconds |
| `POST /analyze-video` | **Full mode.** Tracks every person: unique count, loitering, running; always returns `suspicious_activity`. `describe=true` adds keyframe checks + Claude | minutes on CPU |

```bash
# Describe a photo
curl -F file=@street.jpg "http://localhost:8000/describe-image"

# Quick video summary: people + objects + AI description
curl -F file=@cctv.mp4 "http://localhost:8000/describe-video?n_frames=8"

# Full analysis: tracked people count, loitering and AI description
curl -F file=@cctv.mp4 "http://localhost:8000/analyze-video?describe=true&frame_stride=2"

# Follow-up questions use the same session - the photo/keyframes are re-attached for Claude
curl -H "Content-Type: application/json" \
     -d '{"message":"What is the person near the bus stop doing?","session_id":"<id>"}' http://localhost:8000/chat
```

Key fields in the video response:

* `unique_people` – different people tracked (full mode only; `null` in quick mode)
* `peak_people_in_frame` – most people visible at the same time
* `people_count_method` – how the number above was obtained
* `objects` – every object type seen and the most at once, e.g. `{"person": 4, "car": 2, "bicycle": 1}`
* `scene.keyframes` – per-keyframe counts with timestamps
* `ai_description` / `ai_provider` – Claude's description (or the offline summary) and which one it was
* `ai_people_count` / `ai_people_count_note` – Claude's own people count and how it compares with the detector
* `movement_events` – people running (speed in body heights per second)
* `suspicious_activity` – see below

`GET /sessions/{id}` shows what the assistant currently knows for a session.

## Speech: what people say (any language)

Videos are transcribed automatically (`transcribe=true` is the default on `/describe-video` and
`/analyze-video`; in Streamlit tick **Transcribe speech**). Audio-only files (mp3, wav, m4a, ogg ...) go
to `POST /transcribe` or the Streamlit **Upload Audio** mode.

* Runs on your computer with **faster-whisper** (OpenAI Whisper) - free, no key, works offline after
  the first model download (~480 MB for the default `small` model, from Hugging Face).
* **Detects the language** (about 100 languages: Telugu, Hindi, Tamil, Kannada, Malayalam, English,
  Arabic, Chinese ...) or use `language=te` to force one.
* Returns **timed lines in the original language** plus an **English translation** (`translate=true`).
* The AI description gets a **What people say** section, the assistant can answer "what are they
  talking about?" / "translate what he said", and the rules flag **cries for help** and **threats**
  (`distress_speech`, `threatening_speech`) for review.
* Whisper does **not** separate speakers, so lines are not labelled "person A / person B".

```bash
curl -F file=@street_argument.mp4 "http://localhost:8000/transcribe?summarize=true"
curl -F file=@call.mp3 "http://localhost:8000/transcribe?language=te"
```

```json
{"speech": {"language": "te", "language_name": "Telugu", "language_probability": 0.97, "translated": true,
            "segments": [{"start": 0.5, "end": 2.1, "text": "నమస్కారం, ఎలా ఉన్నారు?", "text_en": "Hello, how are you?"}]},
 "suspicious_activity": {"overall_risk": "none", "...": "..."}}
```

Accuracy and speed: `small` is a good default on a laptop CPU (roughly real-time). For Indian
languages use `WHISPER_MODEL=medium` or `large-v3` in `.env` - noticeably better, but slower and
more RAM. With a NVIDIA GPU it uses CUDA automatically. `GET /speech/status?load=true` downloads and
checks the model.

## Suspicious activity

Every photo/video response has a `suspicious_activity` block:

```json
{"overall_risk": "medium", "rule_risk": "medium", "ai_risk": "medium", "checked_by": "rules + Claude",
 "summary": "Medium risk: possible loitering, person possibly lying on the ground.",
 "flags": [{"source": "rules", "type": "loitering", "severity": "medium", "time_s": 12.0, "detail": "..."},
           {"source": "ai", "type": "fall", "severity": "medium", "time_s": 9.0, "detail": "..."}],
 "note": "Flags are prompts for human review, not proof of wrongdoing."}
```

Rules (work offline, explainable):

| Flag | Rule | Where |
| --- | --- | --- |
| `loitering` | a tracked person stays within `radius_frac` of the frame diagonal for `dwell_seconds` | video |
| `running` | a person moves faster than `run_speed` body heights per second (default 2; walking is about 1) | video |
| `group_running` | 3+ people start running within 3 s (possible panic or fleeing) | video |
| `possible_fall` | a person's box is clearly wider than tall (lying down), not cut off at the frame edge | photo + keyframes |
| `unattended_bag` | backpack/handbag/suitcase with nobody within about one body length (medium if seen in 2+ keyframes) | photo + keyframes |
| `weapon_like_object` | knife or scissors (medium), baseball bat (low) - check the context | photo + keyframes |
| `crowd` | at least `CROWD_MIN` people in view (default 8) | photo + video |
| `distress_speech` | "help me", "call the police", "let me go" ... in the transcript or its English translation (plus a few Hindi/Telugu/Tamil words) | video + audio |
| `threatening_speech` | "I'll kill you", "give me your ...", "don't move" ... | video + audio |

When an AI is connected (local Ollama or Claude) it looks at the photo/keyframes, confirms or dismisses each rule flag (a "possible
fall" may just be someone sitting), adds what the rules cannot see (fights, climbing fences, vandalism,
tampering with vehicles or doors, theft-like behaviour) and sets `overall_risk`. The AI is told to judge actions
and objects only, never a person's appearance. YOLOv8n often misses people lying down, so the AI's visual check
matters most for falls. Small local models make more mistakes than Claude - treat their flags as hints.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q                  # everything (about 1-2 minutes on a laptop CPU)
python -m pytest -q -m "not slow"    # quick run, skips tracking / three-model tests
RUN_REAL_WHISPER=1 SPEECH_SAMPLE=clip.mp4 python -m pytest tests/test_speech_real.py -s   # real Whisper on your clip
```

The tests make their own sample videos from the photos that ship with Ultralytics, use a fake Ollama
server and a fake Whisper model, and never call Claude, so they run offline and give the same result
every time. If the SSD / Faster R-CNN weights can't be downloaded they use untrained stand-ins of the
same architecture (the code paths are tested; the detections are not meaningful).

## Benchmark

```bash
python benchmark.py street.jpg --runs 10
```

Measured on 1 Dec 2026 on a 2-core Intel Xeon CPU (no GPU), 810x1080 photo, 10 runs: YOLOv8n 98.7 ms/image (10.1 FPS),
SSD300 834.7 ms, Faster R-CNN 4115.8 ms. Full results are in `results/`.

## Notes

A suspicious-activity flag is a heuristic prompt for human review, not proof of wrongdoing. The system does no face
recognition, and the assistant is told not to identify people or guess their gender, age, ethnicity or intent.
Uploaded videos are deleted after analysis. Speech is transcribed locally with Whisper. With **Ollama, nothing leaves your computer**.
With Claude, the speech transcript is sent along with the keyframes. Recording and transcribing people's
conversations can be regulated where you live - only analyse footage you are allowed to use. With Claude,
`/describe-image`, `/describe-video` and `/analyze-video?describe=true` send the photo or the sampled keyframes
(resized, JPEG) to Anthropic's API, and `/chat` re-sends them for follow-up questions (set `CHAT_MAX_FRAMES=0`
to stop that). The other endpoints send only counts, boxes and times.
Before deployment add authentication, HTTPS and restrict CORS in `api.py`.
