"""Role-play voice.

Gemini TTS (GOOGLE_GEMINI_API_KEY) is used first: natural Urdu and English, and a style prompt makes the
character sound patient, brisk or impatient to match the difficulty level. If Gemini is not configured or busy,
Meta MMS-TTS runs locally as the fallback (more robotic, but offline).
"""
from __future__ import annotations

import logging
import threading
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .config import GEMINI_API_KEY, GEMINI_TTS_MODEL, GEMINI_TTS_VOICE, TTS_DIR

log = logging.getLogger("stammer.tts")
MMS_VOICES = {"ur": "facebook/mms-tts-urd-script_arabic", "en": "facebook/mms-tts-eng"}
_models: dict = {}
_lock = threading.Lock()
_gclient = None


def _gemini_client():
    global _gclient
    from google import genai
    from google.genai import types
    with _lock:
        if _gclient is None:
            # v1beta is required: the v1 endpoint rejects speech settings.
            _gclient = genai.Client(api_key=GEMINI_API_KEY, http_options=types.HttpOptions(
                api_version="v1beta", timeout=20000, retry_options=types.HttpRetryOptions(attempts=1)))
        return _gclient


def _rate(mime: str) -> int:
    for p in mime.split(";"):
        p = p.strip()
        if p.lower().startswith("rate="):
            try:
                return int(p.split("=", 1)[1])
            except ValueError:
                pass
    return 24000


def _speak_gemini(text: str, style: str | None) -> Path:
    from google.genai import types
    part = types.Part(text=text)
    if style:
        part = types.Part(text=text, speech_metadata=types.SpeechMetadata(style=f"Style: {style}"))
    cfg = types.GenerateContentConfig(
        temperature=1, response_modalities=["audio"],
        speech_config=types.SpeechConfig(voice_config=types.VoiceConfig(
            prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=GEMINI_TTS_VOICE))))
    data, mime = bytearray(), ""
    for ch in _gemini_client().models.generate_content_stream(
            model=GEMINI_TTS_MODEL, contents=[types.Content(role="user", parts=[part])], config=cfg):
        if ch.parts and ch.parts[0].inline_data and ch.parts[0].inline_data.data:
            data.extend(ch.parts[0].inline_data.data)
            mime = ch.parts[0].inline_data.mime_type or mime
    if not data:
        raise RuntimeError("Gemini TTS returned no audio")
    if "l16" not in mime.lower() and "pcm" not in mime.lower():
        raise RuntimeError(f"unexpected TTS format {mime}")
    pcm = np.frombuffer(bytes(data), dtype=np.int16)
    path = TTS_DIR / f"{uuid.uuid4().hex}.wav"
    sf.write(str(path), pcm, _rate(mime), subtype="PCM_16")
    return path


def _mms(lang: str):
    with _lock:
        if lang not in _models:
            from transformers import AutoTokenizer, VitsModel
            name = MMS_VOICES[lang]
            _models[lang] = (VitsModel.from_pretrained(name).eval(), AutoTokenizer.from_pretrained(name))
        return _models[lang]


@torch.inference_mode()
def _speak_mms(text: str, lang: str) -> Path:
    model, tok = _mms("ur" if lang == "ur" else "en")
    pieces = [p.strip() for p in text.replace("؟", "؟|").replace("۔", "۔|").replace("?", "?|")
              .replace(".", ".|").replace("!", "!|").split("|") if p.strip()]
    sr = model.config.sampling_rate
    out = []
    for p in pieces or [text]:
        ids = tok(p, return_tensors="pt")
        if ids["input_ids"].shape[1] == 0:
            continue
        out.append(model(**ids).waveform[0].numpy())
        out.append(np.zeros(int(0.15 * sr), dtype=np.float32))
    wav = np.concatenate(out) if out else np.zeros(sr // 2, dtype=np.float32)
    path = TTS_DIR / f"{uuid.uuid4().hex}.wav"
    sf.write(str(path), wav / (np.abs(wav).max() + 1e-6) * 0.9, sr, subtype="PCM_16")
    return path


def speak(text: str, lang: str, style: str | None = None) -> Path:
    if GEMINI_API_KEY:
        try:
            return _speak_gemini(text, style)
        except Exception as e:  # busy / network: fall back to the local voice so the role-play continues
            log.warning("Gemini TTS failed (%s: %s); using local MMS voice", type(e).__name__, str(e)[:120])
    return _speak_mms(text, lang)


def engine() -> str:
    return f"gemini:{GEMINI_TTS_MODEL}/{GEMINI_TTS_VOICE} (fallback: local MMS)" if GEMINI_API_KEY else "local MMS-TTS"
