"""Step 5 - transcribe (faster-whisper, local). Only the user's masked speech is ever passed in."""
from __future__ import annotations

import threading

import numpy as np

from .config import CACHE_DIR, CPU_THREADS, WHISPER_COMPUTE, WHISPER_MODEL

_model = None
_lock = threading.Lock()

# Whisper tends to "clean up" disfluencies. A disfluent prompt nudges it to write what was actually said.
VERBATIM_PROMPT = {
    "en": "Umm, I- I- I want to, uh, s-say that, you know, it's... it's fine.",
    "ur": "اممم، مم- میں، وہ، کہنا چاہتا ہوں کہ، یعنی... ٹھیک ہے۔",
}


def _get():
    global _model
    with _lock:
        if _model is None:
            from faster_whisper import WhisperModel
            _model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type=WHISPER_COMPUTE,
                                  cpu_threads=CPU_THREADS, download_root=str(CACHE_DIR / "whisper"))
        return _model


def transcribe(wav: np.ndarray, language: str | None) -> dict:
    """language: 'en' | 'ur' | None (auto). Returns text, detected language and word timings."""
    lang = language if language in ("en", "ur") else None
    segments, info = _get().transcribe(
        wav, language=lang, word_timestamps=True,
        # Whisper's own VAD drops a single short word; our audio is already VAD-cut and speaker-masked.
        vad_filter=len(wav) > 10 * 16000, beam_size=5,
        condition_on_previous_text=False, initial_prompt=VERBATIM_PROMPT.get(lang or "en"),
    )
    words, texts = [], []
    for seg in segments:
        texts.append(seg.text.strip())
        for w in seg.words or []:
            words.append({"word": w.word.strip(), "start": round(w.start, 2), "end": round(w.end, 2),
                          "prob": round(w.probability, 3)})
    return {"text": " ".join(texts).strip(), "language": info.language,
            "language_prob": round(info.language_probability, 3), "words": words}
