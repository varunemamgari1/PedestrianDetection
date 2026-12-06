"""AI assistant for the Pedestrian Detection & Suspicious Activity Recognition project.

The assistant
* describes an uploaded photo or video (scene, people, objects, what happens over time),
* answers questions about the latest detection / loitering / description results, and
* answers questions about the project itself (models, metrics, how to use the API).

Provider:
* If ANTHROPIC_API_KEY is set and the machine is online, answers come from Claude via the
  Anthropic Messages API. Without a key (or if Claude fails), free local AI through Ollama is
  used when it is running (see local_ai.py) - no key, no internet needed. Photos and video keyframes are sent to Claude's vision input,
  together with the detector's counts and rule-based flags, so descriptions and the
  suspicious-activity check are grounded in both.
* Otherwise (no key, no internet, or an API error) a built-in offline assistant answers from
  the detector output, so the feature still works in a classroom demo.

The key is read from the environment or from a `.env` file next to this file
(ANTHROPIC_API_KEY=sk-ant-...). `check_connection()` explains exactly why Claude is not
reachable (no key, invalid key, no credit, no internet ...).
"""
from __future__ import annotations

import json
import os
import re

from local_ai import Ollama, OllamaError, pick_evenly, shrink_jpeg_b64
from speech import speech_summary

ENV_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")


def _clean(value: str | None) -> str | None:
    """Strip spaces and quotes: `set ANTHROPIC_API_KEY="sk-..."` on Windows keeps the quotes."""
    if value is None:
        return None
    value = value.strip().strip('"').strip("'").strip()
    return value or None


def load_env_file(path: str = ENV_FILE) -> None:
    """Load KEY=VALUE lines from .env into os.environ (existing variables win)."""
    if not os.path.isfile(path):
        return
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip().removeprefix("export ").strip()
            if k and not _clean(os.environ.get(k)):
                os.environ[k] = _clean(v) or ""


def save_api_key(key: str, path: str = ENV_FILE) -> None:
    """Write/replace ANTHROPIC_API_KEY in .env so the key is remembered on this computer."""
    lines = []
    if os.path.isfile(path):
        with open(path, encoding="utf-8-sig") as f:
            lines = [l for l in f.read().splitlines()
                     if not l.strip().removeprefix("export ").strip().startswith("ANTHROPIC_API_KEY")]
    lines.append(f"ANTHROPIC_API_KEY={_clean(key)}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    os.environ["ANTHROPIC_API_KEY"] = _clean(key) or ""


load_env_file()

SYSTEM_PROMPT = """You are the assistant inside a surveillance-analytics demo project called
"Pedestrian Detection and Suspicious Activity Recognition". The project compares three
COCO-pretrained detectors (YOLOv8n, SSD300-VGG16, Faster R-CNN ResNet-50 FPN) on uploaded
images, counts people and objects in videos, flags possible loitering by tracking people with
YOLOv8 + ByteTrack and measuring how long each person stays inside a small radius, and uses
you to describe photos and video keyframes.

Rules:
- Ground every statement about results in the JSON context and the images you are given.
  If the context has no result for the question, say so and tell the user which endpoint or
  UI action produces it.
- When you count people yourself, compare with the detector's count and point out any
  difference (e.g. people hidden behind others, far away, or cut off at the frame edge).
- Suspicious-activity flags (loitering, running, unattended bags, falls, weapon-like objects,
  crowds, and anything you notice) are prompts for human review, never proof that someone did
  something wrong. Judge only actions, objects and situations. Never treat someone as
  suspicious because of their appearance, clothing, race, gender, age or religion, do not try
  to identify anyone, and do not guess personal traits. You may mention visible clothing
  colours, carried items, position and actions so a reviewer can find a person in the footage.
- Videos may come with a speech transcript (Whisper, any language, with an English translation
  for non-English speech). Use it to say what people are talking about. Quote short lines in the
  original language and give the English meaning. The transcript has no speaker labels, so do
  not claim who said a line unless the images make it obvious; never guess identities. Whisper
  can mishear words, especially in noisy audio - say so when a line looks garbled.
- Keep answers short (2-6 sentences) unless the user asks for detail. Use plain language.
"""

SUSPICIOUS_GUIDE = """Suspicious-activity check - look for things a security reviewer would want to see:
physical fights or aggression, someone falling or lying on the ground, a bag or suitcase left
with nobody near it, a visible weapon, climbing fences/walls or entering a blocked-off area,
vandalism or damage, tampering with vehicles, doors or locks, grabbing or concealing items
(theft-like behaviour), people running away or panicking, a crowd forming, and someone
lingering in one spot for a long time. In the speech transcript (if given) look for cries for
help, threats, demands for money or valuables, and shouting matches; ordinary chatting, phone
calls, singing and jokes are NOT suspicious. The detector's rule-based flags are in "rule_flags":
confirm or dismiss each one by looking at the image(s) (e.g. a "possible fall" box may just be
someone sitting). Ordinary walking, standing, talking or shopping is NOT suspicious; if nothing
stands out return an empty list and overall_risk "none". Severity: high = possible harm happening
now (fight, weapon in use, person down), medium = needs a closer look, low = minor/unclear."""

REPORT_TOOL = {
    "name": "surveillance_report",
    "description": "Return the description, the people count and the suspicious-activity assessment.",
    "input_schema": {
        "type": "object",
        "properties": {
            "description": {"type": "string",
                            "description": "Markdown description using the headings requested."},
            "people_count": {"type": "integer",
                             "description": "Photo: people you can see. Video: your estimate of the "
                                            "number of different people across the keyframes."},
            "people_count_note": {"type": "string",
                                  "description": "One short sentence comparing your count with the detector's."},
            "suspicious_activities": {
                "type": "array",
                "items": {"type": "object", "properties": {
                    "type": {"type": "string", "description": "Short label, e.g. fight, fall, unattended bag, "
                                                              "weapon, trespassing, vandalism, theft, running, "
                                                              "crowd, loitering, distress speech, "
                                                              "threatening speech"},
                    "severity": {"type": "string", "enum": ["low", "medium", "high"]},
                    "detail": {"type": "string", "description": "What you see and where (and when, for video)."},
                    "time_s": {"type": "number", "description": "Video only: keyframe time in seconds."},
                }, "required": ["type", "severity", "detail"]},
            },
            "overall_risk": {"type": "string", "enum": ["none", "low", "medium", "high"]},
        },
        "required": ["description", "people_count", "suspicious_activities", "overall_risk"],
    },
}

DESCRIBE_IMAGE_PROMPT = """Describe this photo for a pedestrian-safety / surveillance report.

Object detector output (YOLOv8n, COCO classes):
{facts}

Write the description with these headings:
**Scene** - one or two sentences: type of place, indoor/outdoor, lighting, weather if visible.
**People** - how many you can see and what they are doing (walking, standing, sitting, riding,
crossing ...). Compare with the detector's person count.
**Objects & vehicles** - the main things in the picture.
**Suspicious activity** - what you found, or "Nothing suspicious."
Keep it under 200 words.

{guide}

Return everything through the surveillance_report tool."""

DESCRIBE_VIDEO_PROMPT = """These are {n} keyframes sampled evenly from a {duration} s video, in time order.

Analysis results from the detectors (people tracking, loitering rule, object inventory):
{facts}

Write the description with these headings:
**Overview** - what the video shows in one or two sentences (place, lighting, camera view).
**People** - how many people appear and what they do. Use the tracked count from the results
as the reference and say if the keyframes suggest something different.
**What happens** - a short timeline using the keyframe times (e.g. "0-10 s: ...").
**Objects & vehicles** - the main things seen.
**What people say** - from the speech transcript below: the language, what the conversation is
about, and 1-3 short quotes (original words + English meaning) with times. If there is no
transcript or no speech, say so in one line.
**Suspicious activity** - what you found (with times), or "Nothing suspicious." Remember a
flag is a prompt for review, not proof of wrongdoing.
Keep it under 350 words.

{speech}

{guide}

Return everything through the surveillance_report tool."""

PROJECT_FACTS = {
    "yolov8": "YOLOv8n is a one-stage, anchor-free detector (CSP backbone, PAN neck, decoupled head). "
              "It is the fastest of the three and the one used for real-time tracking, loitering and "
              "the object inventory behind the AI descriptions.",
    "ssd": "SSD300 with a VGG16 backbone predicts boxes from several feature-map scales in one pass. "
           "It resizes input to 300x300, so it is quick but weaker on small or distant people.",
    "faster_rcnn": "Faster R-CNN (ResNet-50 FPN) is a two-stage detector: a Region Proposal Network "
                   "proposes regions, then a head classifies and refines them. Usually the most "
                   "accurate on small objects but the slowest.",
    "loitering": "Loitering is flagged when a tracked person's centre stays within a radius "
                 "(default 15% of the frame diagonal) for at least the dwell time (default 10 s). "
                 "Moving outside the radius restarts the clock.",
    "speech": "Speech is transcribed on your computer with faster-whisper (OpenAI Whisper, about 100 "
              "languages, no key). It detects the language, writes timed lines in the original language "
              "and adds an English translation. Cries for help and threats are flagged for review. "
              "Whisper does not separate speakers. Set WHISPER_MODEL=medium or large-v3 for better "
              "accuracy in languages like Telugu, Tamil or Hindi.",
    "api": "Endpoints: GET /health, GET /models, POST /detect (compare models on an image), "
           "POST /describe-image (AI description of a photo), POST /describe-video (quick AI summary "
           "and people/object counts of a video, plus the speech transcript), POST /analyze-video (people "
           "tracking + loitering; add describe=true for an AI description), POST /transcribe (speech "
           "in a video or audio file, any language), GET /speech/status, POST /chat (this assistant), GET /ai/status "
           "(checks which AI is connected: Claude or free local Ollama). Docs at /docs.",
}

# Words that ask for a description of the photo / video
_DESCRIBE_RE = re.compile(
    r"\b(describe|description|caption|summar\w*|overview|explain the (video|image|photo|picture)|"
    r"what('?s| is| was| are)? (in|happening|going on|shown|there)|what happen\w*|scene)\b")
_SPEECH_RE = re.compile(
    r"\b(say|says|said|saying|talk\w*|speak\w*|spoke|speech|conversation|transcri\w*|"
    r"language|audio|voice|dialogue|told|shout\w*|translat\w*)\b")
_PLURAL = {"person": "people", "tracked person": "tracked people", "sheep": "sheep", "skis": "skis", "scissors": "scissors",
           "mouse": "mice", "knife": "knives", "bus": "buses", "bench": "benches",
           "wine glass": "wine glasses", "couch": "couches", "toothbrush": "toothbrushes"}


LOCAL_JSON_NOTE = ("Reply with only a JSON object with these keys: description (markdown text with the "
                   "headings above), people_count (integer), people_count_note (one sentence), "
                   "suspicious_activities (list of objects with type, severity = low|medium|high, detail, "
                   "time_s for video), overall_risk (none|low|medium|high).")


def _normalize_report(data, fallback_text: str = "") -> dict:
    """Clean up a structured report from Claude (tool use) or a local model (JSON)."""
    if not isinstance(data, dict):
        return {"description": (fallback_text or "").strip(), "people_count": None, "people_count_note": None,
                "suspicious_activities": None, "overall_risk": None}
    acts = [a for a in (data.get("suspicious_activities") or []) if isinstance(a, dict) and a.get("type")]
    for a in acts:
        a["severity"] = str(a.get("severity", "")).lower() if str(a.get("severity", "")).lower() in ("low", "medium", "high") else "low"
        a["detail"] = str(a.get("detail") or a["type"])
        if a.get("time_s") is not None:
            try:
                a["time_s"] = round(float(a["time_s"]), 2)
            except (TypeError, ValueError):
                a.pop("time_s")
    risk = str(data.get("overall_risk", "")).lower()
    risk = risk if risk in ("none", "low", "medium", "high") else (
        max((a["severity"] for a in acts), key=_RANK.get) if acts else "none")
    if risk == "none" and acts:  # a model listing activities but saying "none" contradicts itself
        risk = max((a["severity"] for a in acts), key=_RANK.get)
    try:
        people = int(data.get("people_count")) if data.get("people_count") is not None else None
    except (TypeError, ValueError):
        people = None
    return {"description": str(data.get("description") or fallback_text or "").strip(),
            "people_count": people, "people_count_note": data.get("people_count_note"),
            "suspicious_activities": acts, "overall_risk": risk}


_VEHICLES = {"bicycle", "car", "motorcycle", "bus", "truck", "train", "boat", "airplane"}


def _n(count: int, label: str) -> str:
    return f"{count} {label if count == 1 else _PLURAL.get(label, label + 's')}"


def _object_list(counts: dict, skip_person: bool = True, limit: int = 8) -> str:
    items = [_n(c, k) for k, c in counts.items() if not (skip_person and k == "person")][:limit]
    if not items:
        return ""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


class ProjectChatbot:
    """AI backends, tried in this order (AI_PROVIDER in .env can force one: claude / ollama / offline):
      1. Claude      - if ANTHROPIC_API_KEY is set (best quality, needs internet + API credit)
      2. Ollama      - free local AI on this computer, no key (see local_ai.py)
      3. offline     - rule-based answers from the detector output
    If a backend fails (no internet, no credit, Ollama stopped ...) the next one is used."""

    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = _clean(api_key) or _clean(os.getenv("ANTHROPIC_API_KEY"))
        if self.api_key and "..." in self.api_key:  # placeholder copied from .env.example
            self.api_key = None
        self.model = _clean(model) or _clean(os.getenv("ANTHROPIC_MODEL")) or "claude-haiku-5-5"
        self.max_chat_frames = int(os.getenv("CHAT_MAX_FRAMES", "6"))
        self.pref = (_clean(os.getenv("AI_PROVIDER")) or "auto").lower()
        self.local = Ollama()
        self._client = None
        self.setup_error = None
        if not self.api_key:
            self.setup_error = "no_key"
        else:
            try:
                import anthropic
                # Short timeout so a machine without internet falls back quickly
                self._client = anthropic.Anthropic(api_key=self.api_key, timeout=60.0, max_retries=1)
            except ImportError:
                self.setup_error = "sdk_missing"
            except Exception as exc:  # pragma: no cover
                self.setup_error = f"client_error: {exc}"

    # ------------------------------------------------------------ backends
    def _backends(self) -> list:
        out = []
        if self.pref in ("auto", "claude", "anthropic") and self._client:
            out.append("claude")
        if self.pref in ("auto", "ollama", "local") and self.local.available:
            out.append("ollama")
        return out

    def _label(self, backend: str) -> str:
        return f"anthropic:{self.model}" if backend == "claude" else f"ollama:{self.local.model}"

    @property
    def provider(self) -> str:
        b = self._backends()
        return self._label(b[0]) if b else "offline"

    @property
    def online(self) -> bool:
        return bool(self._backends())

    def _claude_status(self) -> str:
        if self._client:
            hint = "" if self.api_key.startswith("sk-ant-") else " (warning: Anthropic keys normally start with 'sk-ant-')"
            return f"Claude configured: {self.model}, key ...{self.api_key[-4:]}{hint}."
        if self.setup_error == "sdk_missing":
            return ("Claude: the 'anthropic' package is not installed in this Python environment "
                    "(run: pip install -r requirements.txt).")
        if self.setup_error == "no_key":
            return "Claude: no API key (optional)."
        return f"Claude client could not start: {self.setup_error}"

    def status_message(self) -> str:
        """Which AI is in use and why, without calling any model."""
        b = self._backends()
        if b and b[0] == "claude":
            extra = f" Fallback: {self.local.status()}" if "ollama" in b else ""
            return self._claude_status() + extra
        if b:
            return self.local.status()
        return (f"No AI connected - using offline summaries. Local AI: {self.local.status()} "
                f"{self._claude_status()}")

    def check_connection(self) -> dict:
        """Test every backend with a tiny prompt and explain any failure in plain words."""
        claude = None
        if self.pref in ("auto", "claude", "anthropic"):
            if not self._client:
                claude = {"ok": False, "reason": self.setup_error or "not_configured", "message": self._claude_status()}
            else:
                try:
                    self._client.messages.create(model=self.model, max_tokens=5,
                                                 messages=[{"role": "user", "content": "Reply with OK"}])
                    claude = {"ok": True, "reason": "connected", "message": f"Connected to Claude ({self.model})."}
                except Exception as exc:
                    claude = {"ok": False, **self.explain_error(exc)}
        local = self.local.check() if self.pref in ("auto", "ollama", "local") else None
        if claude and claude["ok"]:
            res = {"ok": True, "reason": "connected", "model": self.model,
                   "message": f"Connected to Claude ({self.model}). AI descriptions and chat are live."}
        elif local and local["ok"]:
            res = {"ok": True, "reason": "connected_local", "model": local["model"],
                   "message": local["message"] + f" First answer took {local['seconds']} s."}
        else:
            order = (claude, local) if self._client else (local, claude)  # a configured key matters most
            parts = [x["message"] for x in order if x]
            first = next((x for x in order if x), {})
            res = {"ok": False, "reason": first.get("reason", "offline"),
                   "message": "No AI connected. " + " ".join(parts)}
        return {**res, "claude": claude, "local_ai": local}

    def explain_error(self, exc: Exception) -> dict:
        """Turn an Anthropic SDK exception into {"reason", "message"} a student can act on."""
        if isinstance(exc, OllamaError):
            return {"reason": "local_error", "message": f"Local AI (Ollama {self.local.model}) failed: {exc}"}
        try:
            import anthropic
        except ImportError:
            return {"reason": "sdk_missing", "message": self._claude_status()}
        text = str(exc)
        if isinstance(exc, anthropic.AuthenticationError):
            return {"reason": "invalid_key",
                    "message": "The API key was rejected (401). Copy a fresh key from platform.claude.com "
                               "> Settings > API keys and paste it with no quotes or spaces."}
        if isinstance(exc, anthropic.PermissionDeniedError):
            return {"reason": "permission_denied",
                    "message": "This key is not allowed to use the API (403). Check the key in the Console."}
        if isinstance(exc, anthropic.NotFoundError):
            return {"reason": "model_not_found",
                    "message": f"Model '{self.model}' was not found (404). Remove ANTHROPIC_MODEL or set a "
                               "current model name, e.g. claude-haiku-5-5 or claude-sonnet-5-5."}
        if isinstance(exc, anthropic.RateLimitError):
            return {"reason": "rate_limited", "message": "Rate limit reached (429). Wait a minute and try again."}
        if isinstance(exc, (anthropic.APIConnectionError, anthropic.APITimeoutError)):
            return {"reason": "no_internet",
                    "message": "Could not reach api.anthropic.com - check the internet connection, "
                               f"firewall, VPN or proxy ({type(exc).__name__})."}
        if isinstance(exc, anthropic.BadRequestError):
            if "credit" in text.lower() or "billing" in text.lower():
                return {"reason": "no_credit",
                        "message": "Your Anthropic API account has no credit. Add credit at platform.claude.com "
                                   "> Billing (a Claude.ai chat subscription is billed separately from the API)."}
            return {"reason": "bad_request", "message": f"The API rejected the request: {text[:200]}"}
        if isinstance(exc, anthropic.APIStatusError):
            return {"reason": f"http_{exc.status_code}",
                    "message": f"Anthropic API error {exc.status_code}: {text[:200]}"}
        return {"reason": "error", "message": f"{type(exc).__name__}: {text[:200]}"}

    def _fail(self, backend: str, exc: Exception) -> str:
        who = "Claude" if backend == "claude" else f"Local AI (Ollama {self.local.model})"
        return f"{who} failed: " + self.explain_error(exc)["message"]

    # ------------------------------------------------------------- chat entry
    def reply(self, message: str, context: dict | None = None, history: list | None = None) -> dict:
        """context: {"detection", "video", "image", "last", "frames": [(label, jpeg_b64), ...]}"""
        context, history, warnings = context or {}, history or [], []
        for b in self._backends():
            try:
                text = self._llm(message, context, history) if b == "claude" else \
                    self._local_chat(message, context, history)
                if not text:
                    raise OllamaError("empty answer") if b == "ollama" else RuntimeError("empty answer")
                out = {"reply": text, "provider": self._label(b)}
                if warnings:
                    out["warning"] = " ".join(warnings)
                return out
            except Exception as exc:
                warnings.append(self._fail(b, exc))
        out = {"reply": self._offline(message, context), "provider": "offline"}
        if warnings:
            out["warning"] = " ".join(warnings) + " Used the offline answer."
        return out

    # -------------------------------------------------------- describe entry
    def describe(self, images: list, facts: dict, kind: str = "image") -> dict:
        """Describe a photo (kind="image") or a video from its keyframes (kind="video") and check
        it for suspicious activity.

        images: [(label, jpeg_base64), ...]; facts: detector output incl. "rule_flags".
        Returns {"description", "provider", "people_count", "people_count_note",
                 "suspicious_activities", "overall_risk"} (AI fields are None offline),
        plus "warning" if an AI backend failed or none is set up."""
        offline = {"description": offline_description(facts, kind), "provider": "offline",
                   "people_count": None, "people_count_note": None,
                   "suspicious_activities": None, "overall_risk": None}
        warnings = []
        backends = self._backends()
        for b in backends:
            try:
                rep = self._vision(images, facts, kind) if b == "claude" else self._local_describe(images, facts, kind)
                out = {**rep, "provider": self._label(b)}
                if b == "ollama" and not self.local.vision:
                    warnings.append(self.local.status())
                if warnings:
                    out["warning"] = " ".join(warnings)
                return out
            except Exception as exc:
                warnings.append(self._fail(b, exc))
        offline["warning"] = (" ".join(warnings) + " Used the offline summary.") if warnings else self.status_message()
        return offline

    # ---------------------------------------------------------------- Claude path
    @staticmethod
    def _image_blocks(images: list) -> list:
        blocks = []
        for label, b64 in images:
            blocks.append({"type": "text", "text": label})
            blocks.append({"type": "image",
                           "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}})
        return blocks

    def _text(self, resp) -> str:
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()

    @staticmethod
    def _prompt(images: list, facts: dict, kind: str, limit: int) -> str:
        speech = facts.get("speech")
        facts = {k: v for k, v in facts.items() if k != "speech"}  # sent separately, as readable text
        facts_json = json.dumps(facts, indent=1, default=str, ensure_ascii=False)[:limit]
        if kind == "video":
            return DESCRIBE_VIDEO_PROMPT.format(n=len(images), facts=facts_json, guide=SUSPICIOUS_GUIDE,
                                                speech=speech_summary(speech, limit=max(1500, limit // 2)),
                                                duration=(facts.get("video") or {}).get("duration_s", "?"))
        return DESCRIBE_IMAGE_PROMPT.format(facts=facts_json, guide=SUSPICIOUS_GUIDE)

    def _vision(self, images: list, facts: dict, kind: str) -> dict:
        if not images:
            raise RuntimeError("no images to describe")
        prompt = self._prompt(images[:20], facts, kind, 10000)
        content = self._image_blocks(images[:20]) + [{"type": "text", "text": prompt}]
        # Forced tool use = Claude must return the structured report (no free-form parsing)
        resp = self._client.messages.create(
            model=self.model, max_tokens=1500, system=SYSTEM_PROMPT,
            tools=[REPORT_TOOL], tool_choice={"type": "tool", "name": REPORT_TOOL["name"]},
            messages=[{"role": "user", "content": content}])
        data = next((b.input for b in resp.content if getattr(b, "type", "") == "tool_use"), None)
        return _normalize_report(data, fallback_text=self._text(resp))

    def _llm(self, message: str, context: dict, history: list) -> str:
        frames = list(context.get("frames") or [])[: max(0, self.max_chat_frames)]
        ctx = json.dumps(_trim(context), indent=1, ensure_ascii=False)[:12000]
        msgs = [{"role": m["role"], "content": m["content"]}
                for m in history[-10:] if m.get("role") in ("user", "assistant")]
        text = f"<latest_results>\n{ctx}\n</latest_results>\n\nQuestion: {message}"
        if frames:
            # Re-attach the photo / video keyframes so Claude can answer visual questions
            # ("what colour is the car?", "what is the person near the door doing?").
            content = self._image_blocks(frames) + [{"type": "text", "text": text}]
        else:
            content = text
        msgs.append({"role": "user", "content": content})
        resp = self._client.messages.create(model=self.model, max_tokens=600,
                                            system=SYSTEM_PROMPT, messages=msgs)
        return self._text(resp)

    # ---------------------------------------------------------- local (Ollama) path
    def _local_describe(self, images: list, facts: dict, kind: str) -> dict:
        loc = self.local
        sent = pick_evenly(images, loc.max_images) if loc.vision else []
        prompt = self._prompt(sent or images, facts, kind, 5000).replace(
            "Return everything through the surveillance_report tool.", LOCAL_JSON_NOTE)
        if sent:
            prompt = ("Images attached, in order: " + "; ".join(f"{i + 1}) {lbl.rstrip(':')}"
                                                              for i, (lbl, _) in enumerate(sent)) + "\n\n" + prompt)
        else:
            prompt = ("You cannot see the images. Base everything on the detector results below and say "
                      "that the description comes from the detector.\n\n" + prompt)
        msg = {"role": "user", "content": prompt}
        if sent:
            msg["images"] = [shrink_jpeg_b64(b64, loc.image_side) for _, b64 in sent]
        raw = loc.chat([{"role": "system", "content": SYSTEM_PROMPT}, msg],
                       schema=REPORT_TOOL["input_schema"], max_tokens=1000)
        try:
            data = json.loads(raw)
        except ValueError:  # small models sometimes wrap JSON in text
            m = re.search(r"\{.*\}", raw, re.S)
            data = json.loads(m.group(0)) if m else None
        return _normalize_report(data, fallback_text=raw)

    def _local_chat(self, message: str, context: dict, history: list) -> str:
        loc = self.local
        frames = pick_evenly(list(context.get("frames") or []), loc.chat_frames) if loc.vision else []
        ctx = json.dumps(_trim(context), default=str, ensure_ascii=False)[:6000]
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
        msgs += [{"role": m["role"], "content": m["content"]}
                 for m in history[-6:] if m.get("role") in ("user", "assistant")]
        text = f"<latest_results>\n{ctx}\n</latest_results>\n\n"
        if frames:
            text += "Attached images: " + "; ".join(lbl.rstrip(":") for lbl, _ in frames) + "\n\n"
        user = {"role": "user", "content": text + f"Question: {message}"}
        if frames:
            user["images"] = [shrink_jpeg_b64(b64, loc.image_side) for _, b64 in frames]
        return loc.chat(msgs + [user], max_tokens=500)

    # ------------------------------------------------------------ offline path
    def _offline(self, message: str, context: dict) -> str:
        q = message.lower()
        det = context.get("detection")      # output of /detect
        vid = context.get("video")          # output of /analyze-video or /describe-video
        img = context.get("image")          # output of /describe-image
        last = context.get("last")          # "image" or "video": the most recent upload
        results = (det or {}).get("results", {})
        ok = {k: v for k, v in results.items() if not v.get("error")}

        if re.search(r"\b(hi|hello|hey|help)\b", q) and len(q) < 30:
            return ("Hi! Ask me about your latest results, e.g. 'describe the video', 'how many people "
                    "were there?', 'which model was fastest?', 'was anyone loitering?', or about the API.")

        asks_video = bool(re.search(r"\b(video|clip|footage|frames?|cctv|recording)\b", q))
        asks_image = bool(re.search(r"\b(image|photo|picture|pic|pics|snapshot)\b", q))
        if asks_video and vid:
            target = "video"
        elif asks_image and (img or ok):
            target = "image"
        elif last == "video" and vid:
            target = "video"
        elif img or ok:
            target = "image"
        else:
            target = "video" if vid else None

        # 0. What people said (speech transcript)
        if _SPEECH_RE.search(q):
            sp = context.get("speech") if last == "speech" else None
            sp = sp or (vid or {}).get("speech") or context.get("speech")
            return speech_answer(sp)

        # 1. Describe / summarise
        if _DESCRIBE_RE.search(q):
            if target == "video":
                if vid.get("ai_description"):
                    return vid["ai_description"]
                return (offline_description(vid, "video") + " For a full AI description call "
                        "POST /describe-video or /analyze-video?describe=true.")
            if target == "image":
                if img and img.get("ai_description"):
                    return img["ai_description"]
                if ok:
                    return self._detections_summary(ok) + (" For a full AI description call "
                                                          "POST /describe-image.")
            return ("Nothing has been uploaded yet. Send a photo to POST /describe-image or a video to "
                    "POST /describe-video and I'll describe it.")

        # 2a. Suspicious activity in general
        if any(w in q for w in ("suspicious", "unusual", "threat", "danger", "risk", "alert", "safe",
                                "anything wrong", "abnormal", "fight", "fall", "weapon", "unattended",
                                "running", "crime", "theft", "security")):
            src = vid if target == "video" else img if target == "image" else None
            sa = (src or {}).get("suspicious_activity")
            if sa:
                return suspicious_text(sa, "video" if target == "video" else "photo")
            if src is None and ok and target == "image":
                return ("This photo was only run through the model comparison. Use POST /describe-image "
                        "(or 'Describe this photo with AI') to check it for suspicious activity.")
            if src is None:
                return ("Nothing has been checked yet. Upload a photo to POST /describe-image or a video to "
                        "POST /describe-video or /analyze-video and I'll check it for suspicious activity.")

        # 2b. Loitering
        if any(w in q for w in ("loiter", "track", "dwell", "linger")):
            if not vid:
                return ("No video has been analysed yet. Upload one via POST /analyze-video (or the "
                        "Video tab). " + PROJECT_FACTS["loitering"])
            if "events" not in vid:
                return ("This video was summarised in quick mode (keyframes only, no tracking), so "
                        "loitering was not checked. Run POST /analyze-video for that. "
                        + PROJECT_FACTS["loitering"])
            return self._loitering(vid)

        # 3. Model / API questions
        for key in ("faster_rcnn", "ssd", "yolov8"):
            names = {"faster_rcnn": ("faster", "rcnn", "r-cnn"), "ssd": ("ssd",), "yolov8": ("yolo",)}[key]
            if any(n in q for n in names) and any(w in q for w in ("what is", "explain", "how does", "about", "work")):
                return PROJECT_FACTS[key]
        if any(w in q for w in ("api", "endpoint", "curl", "docs")):
            return PROJECT_FACTS["api"]

        # 4. People counts
        if any(w in q for w in ("how many", "count", "people", "person", "pedestrian", "crowd")):
            if target == "video":
                return self._video_people(vid)
            if img:
                s = f"The photo has {_n(img.get('person_count', 0), 'person')} according to YOLOv8"
                if ok:
                    s += " (model comparison: " + ", ".join(f"{k} {v['person_count']}" for k, v in ok.items()) + ")"
                return s + "."
            if ok:
                s = ", ".join(f"{k}: {v['person_count']}" for k, v in ok.items())
                return f"People detected at confidence ≥ {det.get('confidence')}: {s}."

        # 5. Objects / vehicles
        if any(w in q for w in ("object", "vehicle", "car", "thing", "see", "found", "detect", "contain")):
            only_vehicles = any(w in q for w in ("vehicle", "car", "traffic"))
            keep = (lambda k: k in _VEHICLES) if only_vehicles else (lambda k: True)
            what = "Vehicles" if only_vehicles else "Objects"
            if target == "video" and vid.get("scene"):
                sc = vid["scene"]
                parts = [f"{_n(v['max_in_frame'], k)} at most at once (in {v['keyframes_seen']}/"
                         f"{sc['keyframes_analyzed']} keyframes)" for k, v in sc["objects"].items() if keep(k)]
                return (f"{what} seen in the video: " + "; ".join(parts) + ".") if parts else \
                    f"No {what.lower()} were detected in the sampled keyframes."
            if target == "image" and img:
                counts = {k: c for k, c in img.get("objects", {}).items() if keep(k)}
                found = _object_list(counts, skip_person=False)
                return f"{what} in the photo (YOLOv8): {found}." if found else \
                    f"No {what.lower()} were detected in the photo."

        if not ok:
            if any(w in q for w in ("fast", "speed", "slow", "latency", "which model", "compare")):
                return ("There is no model comparison yet. Run POST /detect?model=all on an image (or the "
                        "Image tab) to compare YOLOv8, SSD and Faster R-CNN.")
            if vid or img:
                return ("I can answer about people counts, objects, loitering and descriptions of your "
                        "uploads. Start Ollama (free, local) or set ANTHROPIC_API_KEY for free-form AI answers.")
            return ("I don't have any results yet. Upload an image (POST /detect or /describe-image) or a "
                    "video (POST /describe-video or /analyze-video) and then ask me about it. "
                    + PROJECT_FACTS["api"])

        # 6. Model comparison questions about the last image
        if any(w in q for w in ("fast", "speed", "slow", "latency", "time")):
            order = sorted(ok.items(), key=lambda kv: kv[1]["latency_ms"])
            s = ", ".join(f"{k} {v['latency_ms']:.0f} ms" for k, v in order)
            missing = [k for k in results if k not in ok]
            note = f" ({', '.join(missing)} could not run, so they are not compared.)" if missing else ""
            if len(order) == 1:
                return f"Only {order[0][0]} ran on this image: {s}.{note}"
            return f"On this image: {s}. {order[0][0]} was fastest; {order[-1][0]} was slowest.{note}"
        if any(w in q for w in ("agree", "differ", "compare", "best", "which model", "recommend")):
            parts = [f"{k} found {sum(v['counts'].values())} objects ({v['person_count']} people) in {v['latency_ms']:.0f} ms"
                     for k, v in ok.items()]
            return ("; ".join(parts) + ". For live video, YOLOv8 is the practical choice because of its "
                    "speed; Faster R-CNN is useful as a slower second opinion on crowded or small targets.")
        if any(w in q for w in ("what", "object", "detect", "see", "found")):
            return self._detections_summary(ok)
        return ("I can answer questions about object counts, people, model speed, model differences, "
                "loitering events and descriptions of your uploads. Start Ollama (free) or set ANTHROPIC_API_KEY for "
                "free-form AI answers.")

    @staticmethod
    def _detections_summary(ok: dict) -> str:
        parts = []
        for k, v in ok.items():
            c = ", ".join(f"{n} {lbl}" for lbl, n in list(v["counts"].items())[:6]) or "nothing above threshold"
            parts.append(f"{k}: {c}")
        return "Detections — " + "; ".join(parts) + "."

    @staticmethod
    def _loitering(vid: dict) -> str:
        ev = vid.get("events", [])
        base = (f"The video ({vid['video']['duration_s']} s) contained {vid['unique_people']} tracked "
                f"people, with at most {vid['peak_people_in_frame']} in one frame. ")
        if not ev:
            return base + (f"Nobody stayed within {vid['params']['radius_px']} px for "
                           f"{vid['params']['dwell_seconds']} s, so no loitering was flagged.")
        lines = "; ".join(f"ID {e['track_id']} from {e['start_s']} s (flagged at {e['flagged_at_s']} s)" for e in ev)
        return base + f"{len(ev)} possible loitering event(s): {lines}. Please review these clips; a flag is not proof of wrongdoing."

    @staticmethod
    def _video_people(vid: dict) -> str:
        parts = []
        if vid.get("unique_people") is not None:
            n = vid["unique_people"]
            parts.append(f"{_n(n, 'person')} {'was' if n == 1 else 'were'} tracked across the "
                         f"{vid['video']['duration_s']} s video, with at most {vid['peak_people_in_frame']} "
                         "in a single frame")
        sc = vid.get("scene")
        if sc:
            s = (f"in the {sc['keyframes_analyzed']} sampled keyframes up to "
                 f"{_n(sc['peak_people_in_keyframe'], 'person')} were visible at once")
            if sc.get("busiest_keyframe_s") is not None:
                s += f" (busiest around {sc['busiest_keyframe_s']} s)"
            parts.append(s)
        if not parts:
            return "There are no people counts for this video yet."
        out = "; ".join(parts) + "."
        out = out[0].upper() + out[1:]
        if vid.get("unique_people") is None:
            out += (" Quick mode counts people visible at the same time, not different individuals; "
                    "run POST /analyze-video for a tracked count.")
        return out


def offline_description(facts: dict, kind: str = "image") -> str:
    """Plain-language description built only from detector output (no AI needed)."""
    note = " (Offline summary from the detector - no AI connected, see the warning for why.)"
    if kind == "image":
        counts = facts.get("objects") or {}
        people = counts.get("person", 0)
        meta = facts.get("image") or {}
        size = f"{meta.get('width')}x{meta.get('height')} " if meta.get("width") else ""
        s = f"The {size}photo shows {_n(people, 'person')}"
        others = _object_list(counts)
        s += f", along with {others}." if others else "."
        if not counts:
            s = f"The detector found no people or objects above the confidence threshold in this {size}photo."
        return s + " " + _rule_sentence(facts.get("rule_flags")) + note

    v = facts.get("video") or {}
    sc = facts.get("scene") or {}
    s = f"The {v.get('duration_s', '?')} s video ({v.get('width')}x{v.get('height')})"
    if facts.get("unique_people") is not None:
        s += (f" contained {_n(facts['unique_people'], 'tracked person')} "
              f"with at most {facts.get('peak_people_in_frame', 0)} in one frame")
    elif sc:
        s += f" showed up to {_n(sc.get('peak_people_in_keyframe', 0), 'person')} at once"
    s += "."
    if sc:
        objs = {k: o["max_in_frame"] for k, o in (sc.get("objects") or {}).items()}
        others = _object_list(objs)
        if others:
            s += f" Also visible (most at once): {others}."
        if sc.get("busiest_keyframe_s") is not None:
            s += f" The busiest moment among {sc['keyframes_analyzed']} keyframes was around {sc['busiest_keyframe_s']} s."
        kf = sc.get("keyframes") or []
        if kf:
            s += " Timeline: " + "; ".join(
                f"{k['t']} s – {_object_list(k['counts'], skip_person=False, limit=4) or 'empty'}" for k in kf[:8]) + "."
    sp = facts.get("speech")
    if sp and sp.get("segments"):
        text = sp.get("text_en") or sp.get("text") or ""
        s += (f" Speech ({sp.get('language_name') or sp.get('language')}, {len(sp['segments'])} lines): "
              f"\"{text[:300]}{'...' if len(text) > 300 else ''}\".")
    elif sp and sp.get("has_audio") is False:
        s += " The video has no audio."
    elif sp and sp.get("available") and not sp.get("segments"):
        s += " No speech was detected in the audio."
    return s + " " + _rule_sentence(facts.get("rule_flags")) + note


def speech_answer(sp: dict | None, max_lines: int = 12) -> str:
    """Offline answer to "what are they saying?" from a transcript."""
    if not sp:
        return ("No speech has been transcribed yet. Upload a video with 'Transcribe speech' ticked, or "
                "send a video/audio file to POST /transcribe (also done by /describe-video and /analyze-video).")
    if not sp.get("available", True):
        return f"The speech could not be transcribed: {sp.get('error')}"
    if not sp.get("has_audio"):
        return "The video has no audio track, so there is nothing to transcribe."
    segs = sp.get("segments") or []
    if not segs:
        return "The audio was checked but no speech was detected."
    lines = []
    for s in segs[:max_lines]:
        line = f"- [{s['start']:.1f}s] {s['text']}"
        if s.get("text_en") and s["text_en"] != s["text"]:
            line += f' — "{s["text_en"]}"'
        lines.append(line)
    more = f"\n... and {len(segs) - max_lines} more lines." if len(segs) > max_lines else ""
    lang = sp.get("language_name") or sp.get("language")
    head = f"Speech in {lang} ({len(segs)} line{'s' if len(segs) != 1 else ''}, Whisper {sp.get('model')}"
    head += ", English translation after each line):" if sp.get("translated") else "):"
    return head + "\n" + "\n".join(lines) + more + \
        "\nWhisper can mishear words and does not tell speakers apart."


def _rule_sentence(flags) -> str:
    if flags is None:
        return ""
    if not flags:
        return "The rule-based check found nothing suspicious."
    parts = []
    for f in flags[:6]:
        when = f" at {f['time_s']} s" if f.get("time_s") is not None else ""
        who = f" (ID {f['track_id']})" if f.get("track_id") is not None else ""
        parts.append(f"{FLAG_NAMES.get(f['type'], f['type'])}{who}{when} ({f['severity']})")
    more = f" and {len(flags) - 6} more" if len(flags) > 6 else ""
    return f"Flagged for human review: {'; '.join(parts)}{more}."


FLAG_NAMES = {"loitering": "possible loitering", "running": "person running / moving fast",
              "group_running": "several people running at once", "crowd": "crowd / gathering",
              "unattended_bag": "unattended bag", "possible_fall": "person possibly lying on the ground",
              "weapon_like_object": "weapon-like object",
              "distress_speech": "possible cry for help in the speech",
              "threatening_speech": "possible threatening words in the speech"}
_RANK = {"none": 0, "low": 1, "medium": 2, "high": 3}


def _ai_name(provider) -> str:
    p = str(provider or "")
    if p.startswith("anthropic:"):
        return "Claude"
    if p.startswith("ollama:"):
        return f"local AI ({p.split(':', 1)[1]})"
    return "AI"


def merge_suspicious(rule_flags: list, ai: dict) -> dict:
    """Combine the detector's rule flags with the AI's assessment (Claude or local) into one block.

    When an AI is connected it has seen the images *and* the rule flags (and may have dismissed
    some, e.g. a "possible fall" that is really someone sitting), so its overall_risk is used;
    offline the highest rule severity is used."""
    rule_risk = max((f["severity"] for f in rule_flags), key=_RANK.get, default="none")
    ai_acts = ai.get("suspicious_activities")
    ai_risk = ai.get("overall_risk")
    flags = [{**f, "source": "rules"} for f in rule_flags]
    if ai_acts is not None:
        flags += [{**a, "source": "ai"} for a in ai_acts]
    overall = ai_risk if ai_risk else rule_risk
    return {"overall_risk": overall, "rule_risk": rule_risk, "ai_risk": ai_risk,
            "checked_by": f"rules + {_ai_name(ai.get('provider'))}" if ai_risk else "rules only - no AI connected",
            "flags": flags,
            "summary": _risk_summary(overall, flags if ai_risk is None else (ai_acts or [])),
            "note": "Flags are prompts for human review, not proof of wrongdoing."}


def _risk_summary(overall: str, flags: list) -> str:
    if overall == "none" or not flags:
        return "No suspicious activity detected."
    names = []
    for f in flags:
        n = FLAG_NAMES.get(f.get("type"), f.get("type"))
        if n not in names:
            names.append(n)
    return f"{overall.capitalize()} risk: " + ", ".join(names[:5]) + "."


def suspicious_text(sa: dict, what: str = "photo") -> str:
    """Chat answer for "was there anything suspicious?" built from a suspicious_activity block."""
    flags = sa.get("flags") or []
    if not flags or sa.get("overall_risk") == "none":
        out = f"Nothing suspicious was found in the {what} ({sa.get('checked_by')})."
        if any(f["source"] == "rules" for f in flags):
            out += " The AI reviewed the detector's flags and did not consider them suspicious."
        return out
    lines = []
    for f in flags[:8]:
        when = f" at {f['time_s']} s" if f.get("time_s") is not None else ""
        src = "AI" if f.get("source") == "ai" else "rule"
        lines.append(f"- [{f['severity']}] {FLAG_NAMES.get(f['type'], f['type'])}{when}: {f['detail']} ({src})")
    return (f"Overall risk for the {what}: **{sa['overall_risk']}** ({sa.get('checked_by')}).\n"
            + "\n".join(lines) + "\nThese are prompts for human review, not proof of wrongdoing.")


def _trim(ctx: dict) -> dict:
    """Keep the context small: no images, at most 15 boxes per model, 40 tracks."""
    out = json.loads(json.dumps({k: v for k, v in ctx.items() if k != "frames"}, default=str))
    for r in (out.get("detection") or {}).get("results", {}).values():
        if isinstance(r.get("detections"), list):
            r["detections"] = r["detections"][:15]
        r.pop("image_base64", None)
    img = out.get("image") or {}
    img.pop("image_base64", None)
    if isinstance(img.get("detections"), list):
        img["detections"] = img["detections"][:15]
    v = out.get("video") or {}
    if isinstance(v.get("tracks"), list):
        v["tracks"] = v["tracks"][:40]
    v.pop("timeline", None)
    v.pop("video_url", None)
    for e in v.get("events", []) or []:
        e.pop("snapshot_jpeg_base64", None)
    for sp in (v.get("speech"), out.get("speech")):  # keep long transcripts from flooding the prompt
        if isinstance(sp, dict) and isinstance(sp.get("segments"), list):
            sp["segments"] = sp["segments"][:60]
            sp.pop("text", None)
            sp.pop("text_en", None)
    return out
