import os
import tempfile

import cv2
import numpy as np
import streamlit as st
from PIL import Image

import detection as D
import speech as S
from chatbot import FLAG_NAMES, ProjectChatbot, merge_suspicious, save_api_key

st.set_page_config(
    page_title="Pedestrian Detection & Suspicious Activity Recognition",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Pedestrian Detection & Suspicious Activity Recognition 🚀")
st.write("Compare YOLOv8, SSD and Faster R-CNN on an image, count people and objects in a video, check photos "
         "and videos for suspicious activity, transcribe what people say (any language, with English translation), "
         "get an AI description (free local AI via Ollama, or Claude), and ask the AI assistant about the results.")

LANG_OPTIONS = ["Auto-detect"] + sorted(f"{name} ({code})" for code, name in S.LANGUAGES.items())


def lang_code(choice: str) -> str | None:
    return None if choice == "Auto-detect" else choice.rsplit("(", 1)[1].rstrip(")")


@st.cache_resource
def get_bot():
    return ProjectChatbot()


ss = st.session_state
ss.setdefault("ctx", {"detection": None, "video": None, "image": None, "speech": None, "last": None})
ss.setdefault("frames", {})      # {"image": [(label, b64)], "video": [(label, b64), ...]}
ss.setdefault("chat", [])
ss.setdefault("det_cache", {})   # (file_id, conf) -> results, so chat reruns don't re-run models
bot = ss.get("bot") or get_bot()

# ------------------------------------------------------------------ sidebar
st.sidebar.header("Configuration")
confidence_slider = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.5, 0.05)
input_option = st.sidebar.radio("Choose your input method:",
                                ("Upload an Image", "Upload a Video", "Upload Audio (speech only)"))

with st.sidebar.expander("🤖 AI connection", expanded=not bot.online):
    if ss.get("ai_msg"):
        st.success(ss.ai_msg)
    elif bot.online:
        st.success(bot.status_message())
    else:
        st.warning(bot.status_message())
    if st.button("Test AI connection", help="Runs a tiny prompt. The first local answer also loads the "
                                            "model into memory, so it can take a minute."):
        with st.spinner("Testing..."):
            res = bot.check_connection()
        (st.success if res["ok"] else st.error)(res["message"])

    st.markdown("**Free local AI (Ollama, no key)**  \n"
                "1. Open the Ollama app (it runs in the background)  \n"
                "2. One time, in a terminal: `ollama pull qwen3-vl:4b`  \n"
                "3. Click *Test AI connection* - it is picked up automatically")
    if st.button("Re-check Ollama"):
        bot.local.refresh(force=True)
        ss.pop("ai_msg", None)
        st.rerun()

    st.markdown("**Optional: Claude (needs an API key)**")
    key = st.text_input("Anthropic API key", type="password", placeholder="sk-ant-...",
                        help="Create one at platform.claude.com → Settings → API keys. API usage is billed "
                             "separately from a Claude.ai chat subscription.")
    remember = st.checkbox("Remember on this computer (saved in .env)", value=True)
    if st.button("Connect Claude", disabled=not key):
        new_bot = ProjectChatbot(api_key=key)
        res = new_bot.check_connection()
        claude = res.get("claude") or {}
        if claude.get("ok") or claude.get("reason") in ("no_internet", "rate_limited"):
            ss.bot = new_bot
            if remember:
                save_api_key(key)
            ss.ai_msg = (claude.get("message") or res["message"]) + (" Key saved in .env." if remember else "")
            st.rerun()
        else:
            st.error(claude.get("message") or res["message"])
st.sidebar.caption(f"Assistant: {bot.provider}")
_sp = S.status()
st.sidebar.caption(f"Speech: Whisper {_sp['model']} on {_sp['device']}"
                   + ("" if _sp["installed"] else " - faster-whisper not installed")
                   + (f" - {_sp['error']}" if _sp["error"] else ""))


def show_description(text: str, provider: str, warning: str | None = None):
    st.markdown("#### 🧠 AI description")
    st.markdown(text)
    st.caption(f"Source: {provider}")
    if warning:
        st.warning(warning)


def show_suspicious(sa: dict):
    st.markdown("#### 🚨 Suspicious activity check")
    risk = sa["overall_risk"]
    box = {"high": st.error, "medium": st.warning, "low": st.info}.get(risk, st.success)
    box(f"**Risk: {risk.upper()}** — {sa['summary']}  \nChecked by: {sa['checked_by']}")
    if sa["flags"]:
        st.table([{"severity": f["severity"], "what": FLAG_NAMES.get(f["type"], f["type"]),
                   "time (s)": "" if f.get("time_s") is None else str(f["time_s"]),
                   "detail": f["detail"], "found by": "AI" if f["source"] == "ai" else "rules"}
                  for f in sa["flags"]])
        st.caption(sa["note"])


def show_speech(sp: dict | None):
    st.markdown("#### 🗣️ What people say")
    if not sp:
        st.caption("Speech was not transcribed.")
        return
    if not sp.get("available", True):
        st.warning(f"Speech could not be transcribed: {sp.get('error')}")
        return
    if not sp.get("has_audio"):
        st.info("This file has no audio track.")
        return
    if not sp.get("segments"):
        st.info("No speech was detected in the audio.")
        return
    lang = f"{sp.get('language_name')} ({sp.get('language')})"
    prob = sp.get("language_probability")
    st.write(f"**Language:** {lang}" + (f" — {prob:.0%} sure" if prob and not sp.get("language_forced") else "")
             + f" · {len(sp['segments'])} lines · Whisper `{sp.get('model')}` · {sp.get('seconds_taken', 0):.0f} s")
    rows = [{"time": f"{s['start']:.1f}–{s['end']:.1f} s", "said": s["text"],
             **({"English": s.get("text_en", "")} if sp.get("translated") else {})} for s in sp["segments"]]
    st.dataframe(rows, width="stretch", hide_index=True)
    if sp.get("note"):
        st.caption(sp["note"])
    st.caption("Whisper can mishear words and does not tell speakers apart.")


def run_transcription(path: str, language: str | None, translate: bool) -> dict:
    try:
        return S.transcribe(path, language=language, translate=translate)
    except Exception as exc:
        return {"available": False, "has_audio": None, "segments": [], "error": f"{type(exc).__name__}: {exc}"}


# ------------------------------------------------------------------ image mode
if input_option == "Upload an Image":
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    image = None
    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file).convert("RGB")
        except Exception as exc:  # corrupt file, or e.g. an iPhone HEIC photo renamed to .jpg
            st.error(f"Could not open this image ({type(exc).__name__}). Please upload a JPG or PNG.")
    if image is not None:
        st.image(image, caption="Original Image", width="stretch")
        st.markdown("---")
        key = (uploaded_file.file_id, confidence_slider)
        if key not in ss.det_cache:
            with st.spinner("Loading models and processing image..."):
                ss.det_cache = {key: D.compare_models(image, confidence_slider)}
        results = ss.det_cache[key]
        cols = st.columns(len(results))
        for col, (name, r) in zip(cols, results.items()):
            with col:
                st.header(name)
                if r.error:
                    st.error(f"Model unavailable: {r.error[:200]}")
                    continue
                st.image(D.draw_boxes(image, r),
                         caption=f"{name}: {len(r.detections)} objects, {r.counts().get('person', 0)} people, "
                                 f"{r.latency_ms:.0f} ms", width="stretch")
        ss.ctx["detection"] = {"confidence": confidence_slider,
                               "results": {n: r.to_dict() for n, r in results.items()}}
        ss.ctx["last"] = "image"

        yolo = results.get("YOLOv8")
        dets = yolo.detections if yolo and not yolo.error else []
        counts = yolo.counts() if yolo and not yolo.error else {}
        rule_flags = D.image_rule_flags(dets, image.width, image.height)
        img_ctx = ss.ctx.get("image") or {}
        if img_ctx.get("file_id") != uploaded_file.file_id:
            ss.frames.pop("image", None)
            img_ctx = {"file_id": uploaded_file.file_id}
        facts = {"image": {"filename": uploaded_file.name, "width": image.width, "height": image.height},
                 "detector": "YOLOv8n (all COCO classes)", "confidence": confidence_slider,
                 "person_count": counts.get("person", 0), "objects": counts, "rule_flags": rule_flags}
        if "ai_description" not in img_ctx:  # rules-only check until the AI button is pressed
            img_ctx.update(facts, suspicious_activity=merge_suspicious(rule_flags, {}))
        if st.button("🧠 Describe this photo with AI (people count + suspicious activity)"):
            b64 = D.frame_to_jpeg_b64(cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR), max_side=1568)
            with st.spinner(f"Asking the AI ({bot.provider}) to describe the photo - local AI on a CPU can take a minute..."):
                out = bot.describe([("Uploaded photo:", b64)], facts, "image")
            img_ctx = {**facts, "file_id": uploaded_file.file_id,
                       "ai_description": out["description"], "ai_provider": out["provider"],
                       "ai_people_count": out.get("people_count"), "warning": out.get("warning"),
                       "suspicious_activity": merge_suspicious(rule_flags, out)}
            ss.frames["image"] = [("The uploaded photo:", b64)]
        ss.ctx["image"] = img_ctx

        m1, m2 = st.columns(2)
        m1.metric("People (YOLOv8)", counts.get("person", 0))
        if img_ctx.get("ai_people_count") is not None:
            m2.metric("People (AI)", img_ctx["ai_people_count"])
        show_suspicious(img_ctx["suspicious_activity"])
        if img_ctx.get("ai_description"):
            show_description(img_ctx["ai_description"], img_ctx["ai_provider"], img_ctx.get("warning"))

# ------------------------------------------------------------------ audio mode
elif input_option == "Upload Audio (speech only)":
    a1, a2 = st.columns(2)
    a_lang = a1.selectbox("Spoken language", LANG_OPTIONS, key="audio_lang")
    a_tr = a2.checkbox("Translate to English", True, key="audio_tr")
    aud = st.file_uploader("Choose an audio or video file...",
                           type=["mp3", "wav", "m4a", "aac", "ogg", "opus", "flac", "mp4", "mov", "mkv", "webm"])
    if st.button("🗣️ Transcribe speech", disabled=aud is None):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, os.path.basename(aud.name))
            with open(src, "wb") as f:
                f.write(aud.read())
            with st.spinner("Transcribing speech (first use downloads the Whisper model)..."):
                ss.ctx["speech"] = run_transcription(src, lang_code(a_lang), a_tr)
        ss.ctx["last"] = "speech"
    sp = ss.ctx.get("speech")
    if sp:
        show_speech(sp)
        if sp.get("segments"):
            show_suspicious(merge_suspicious(S.speech_flags(sp), {}))

# ------------------------------------------------------------------ video mode
else:
    c1, c2, c3, c4, c5 = st.columns(5)
    dwell = c1.number_input("Dwell time (s)", 1.0, 300.0, 10.0, 1.0)
    radius = c2.slider("Radius (% of frame diagonal)", 5, 50, 15) / 100
    stride = c3.number_input("Process every Nth frame", 1, 10, 2)
    run_speed = c4.number_input("Running speed (body heights/s)", 1.0, 10.0, 2.0, 0.5,
                                help="Walking is about 1 body height per second, running 2-4.")
    n_frames = c5.number_input("Keyframes for AI", 1, 16, 8)
    describe = st.checkbox("Add the AI description and AI suspicious-activity check (local Ollama, or Claude if a key is set)",
                           True)
    s1, s2, s3 = st.columns([1, 1, 1])
    do_speech = s1.checkbox("Transcribe speech (any language)", True)
    v_lang = s2.selectbox("Spoken language", LANG_OPTIONS, disabled=not do_speech)
    v_tr = s3.checkbox("Translate to English", True, disabled=not do_speech)
    vid = st.file_uploader("Choose a video...", type=["mp4", "avi", "mov", "mkv"])
    b1, b2 = st.columns(2)
    full = b1.button("Analyse video (count + track people, loitering, running)", disabled=vid is None)
    quick = b2.button("Quick AI summary (keyframes only, fast)", disabled=vid is None)
    if vid is not None and (full or quick):
        conf = max(0.25, confidence_slider * 0.8)
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, vid.name)
            out = os.path.join(tmp, "annotated.mp4")
            with open(src, "wb") as f:
                f.write(vid.read())
            try:
                if full:
                    with st.spinner("Tracking people..."):
                        report = D.analyze_loitering(src, dwell, radius, conf, int(stride), annotated_out=out,
                                                     run_speed=run_speed)
                    report["mode"] = "tracked"
                    with open(out, "rb") as f:
                        ss.video_bytes = f.read()
                else:
                    report = {"mode": "quick", "unique_people": None}
                    ss.video_bytes = None
                frames = None
                if quick or describe:
                    with st.spinner("Counting people and objects in keyframes..."):
                        meta, frames = D.sample_keyframes(src, int(n_frames))
                        scene = D.scene_inventory(frames, conf)
                    report.setdefault("video", meta)
                    report["scene"] = scene
                    if quick:
                        report["peak_people_in_frame"] = scene["peak_people_in_keyframe"]
                if do_speech:
                    with st.spinner("Transcribing what people say (first use downloads the Whisper model)..."):
                        report["speech"] = run_transcription(src, lang_code(v_lang), v_tr)
            except (ValueError, RuntimeError) as exc:
                st.error(str(exc))
                st.stop()
        ss.frames.pop("video", None)
        rule_flags = D.video_rule_flags(report)
        ai = {}
        if frames and (describe or quick):
            images = [(f"Keyframe {i + 1}/{len(frames)} at {t} s:", D.frame_to_jpeg_b64(fr, 1024))
                      for i, (t, fr) in enumerate(frames)]
            facts = {k: v for k, v in report.items() if k not in ("timeline", "tracks")}
            facts["rule_flags"] = rule_flags
            with st.spinner(f"Asking the AI ({bot.provider}) to describe the video - local AI on a CPU can take a few minutes..."):
                ai = bot.describe(images, facts, "video")
            report.update(ai_description=ai["description"], ai_provider=ai["provider"],
                          ai_people_count=ai.get("people_count"), warning=ai.get("warning"))
            ss.frames["video"] = images
        report["suspicious_activity"] = merge_suspicious(rule_flags, ai)
        ss.ctx["video"] = report
        ss.ctx["last"] = "video"

    report = ss.ctx.get("video")
    if report:
        m1, m2, m3, m4 = st.columns(4)
        if report.get("unique_people") is not None:
            m1.metric("Tracked people (unique)", report["unique_people"])
        m2.metric("Most people in one frame", report.get("peak_people_in_frame", 0))
        if report.get("ai_people_count") is not None:
            m3.metric("People (AI estimate)", report["ai_people_count"])
        if "events" in report:
            m4.metric("Loitering events", len(report["events"]))
        if report.get("scene"):
            objs = report["scene"]["objects"]
            st.write("**Seen in the video** (most at once): " +
                     (", ".join(f"{k} × {v['max_in_frame']}" for k, v in objs.items()) or "nothing"))
        show_suspicious(report["suspicious_activity"])
        if report.get("ai_description"):
            show_description(report["ai_description"], report["ai_provider"], report.get("warning"))
        if "speech" in report:
            show_speech(report["speech"])
        if ss.get("video_bytes"):
            st.download_button("Download annotated video", ss.video_bytes, "annotated.mp4")

# ------------------------------------------------------------------ assistant
st.markdown("---")
st.subheader("💬 AI Assistant")
for m in ss.chat:
    st.chat_message(m["role"]).write(m["content"])
if prompt := st.chat_input("Ask about the photo, the video, suspicious activity, the models or the API..."):
    st.chat_message("user").write(prompt)
    ctx = {**ss.ctx, "frames": list(ss.frames.get("image", [])) + list(ss.frames.get("video", []))}
    out = bot.reply(prompt, ctx, ss.chat)
    st.chat_message("assistant").write(out["reply"])
    if out.get("warning"):
        st.caption(out["warning"])
    ss.chat += [{"role": "user", "content": prompt}, {"role": "assistant", "content": out["reply"]}]
