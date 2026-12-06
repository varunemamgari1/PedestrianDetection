"""app.py: the Streamlit interface, run headless with streamlit.testing.AppTest."""
import os

import pytest
from streamlit.testing.v1 import AppTest

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")


@pytest.fixture
def at():
    a = AppTest.from_file(APP, default_timeout=120)
    a.run()
    assert not a.exception, [e.value for e in a.exception]
    return a


def test_app_starts(at):
    assert at.title[0].value.startswith("Pedestrian Detection & Suspicious Activity Recognition")
    assert at.sidebar.slider[0].value == 0.5


def test_input_modes(at):
    assert at.sidebar.radio[0].options == ["Upload an Image", "Upload a Video", "Upload Audio (speech only)"]
    for mode in at.sidebar.radio[0].options:
        at.sidebar.radio[0].set_value(mode).run()
        assert not at.exception, (mode, [e.value for e in at.exception])


def test_ai_connection_panel_explains_offline(at):
    texts = " ".join(w.value for w in at.sidebar.warning)
    assert "No AI connected" in texts and "Ollama" in texts
    assert any("Assistant: offline" in c.value for c in at.sidebar.caption)


def test_test_ai_connection_button(at):
    btn = next(b for b in at.sidebar.button if b.label == "Test AI connection")
    btn.click().run()
    assert not at.exception
    assert any("No AI connected" in e.value for e in at.sidebar.error)


def test_video_mode_controls(at):
    at.sidebar.radio[0].set_value("Upload a Video").run()
    labels = [b.label for b in at.button]
    assert "Analyse video (count + track people, loitering, running)" in labels
    assert all(b.disabled for b in at.button if b.label.startswith(("Analyse video", "Quick AI summary")))
    assert at.number_input[0].value == 10.0  # dwell time


def test_audio_mode_controls(at):
    at.sidebar.radio[0].set_value("Upload Audio (speech only)").run()
    assert at.selectbox[0].value == "Auto-detect" and "Telugu (te)" in at.selectbox[0].options
    assert next(b for b in at.button if b.label.startswith("🗣️")).disabled


def test_chat_answers_offline(at):
    at.chat_input[0].set_value("Which API endpoints are there?").run()
    assert not at.exception
    replies = [m for m in at.chat_message if m.name == "assistant"]
    assert replies and "POST /detect" in replies[-1].markdown[0].value
