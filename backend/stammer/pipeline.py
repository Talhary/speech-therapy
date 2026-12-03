"""The analysis engine: the same six steps for every recording.

1 find the speech (VAD) -> 2 keep only the user (speaker check) -> 3 detect stammering events (custom model)
-> 4 measure tension (voice measures vs calm baselines) -> 5 transcribe (local Whisper) -> 6 coach (Claude).
"""
from __future__ import annotations

import logging
import queue
import re
import threading
import traceback
from collections import Counter
from pathlib import Path

import numpy as np

from . import audio, coach, db, detector, profile, prosody, speaker, transcribe, vad
from .config import CLIPS_DIR, KEEP_FULL_RECORDINGS, LABELS, RECORDINGS_DIR, WINDOW_S

log = logging.getLogger("stammer.pipeline")

FILLERS = {"um", "umm", "uh", "uhh", "er", "erm", "ah", "hmm", "mm", "like", "اں", "ام", "اممم", "وہ", "یعنی",
           "مطلب", "ہاں"}
EN_DIGRAPHS = ("th", "sh", "ch", "ph", "wh", "kn", "wr", "qu", "gr", "br", "pr", "tr", "st", "sp", "sk", "bl",
               "cl", "fl", "pl", "sl")
MAX_UNSURE_PER_REC = 3
MAX_CONFIDENT_PER_REC = 3


def _clean(w: str) -> str:
    return re.sub(r"[^\w؀-ۿ'-]", "", w.lower()).strip("-'")


def initial_sound(word: str) -> str | None:
    w = _clean(word).lstrip("-")
    w = w.split("-")[-1] if re.match(r"^(\w{1,3}-)+\w", w) else w  # "s-s-say" -> "say"
    if not w:
        return None
    if re.match(r"[؀-ۿ]", w):
        return w[:2] if len(w) > 1 and w[1] == "ھ" else w[0]  # aspirated Urdu consonants (بھ, کھ, ...)
    for d in EN_DIGRAPHS:
        if w.startswith(d):
            return d
    return w[0]


def _assign_word(ev: dict, words: list[dict]) -> tuple[dict | None, str | None]:
    """Pick the word in the event span the event most likely landed on, and its position in the phrase."""
    span = [(i, w) for i, w in enumerate(words) if w["end"] > ev["start"] and w["start"] < ev["end"]]
    if not span:
        return None, None
    pick = None
    label = ev["label"]
    if label == "filler":
        pick = next((x for x in span if _clean(x[1]["word"]) in FILLERS), None)
    elif label == "word_rep":
        for (i, a), (_, b) in zip(span, span[1:]):
            if _clean(a["word"]) and _clean(a["word"]) == _clean(b["word"]):
                pick = (i, a)
                break
    elif label == "sound_rep":
        pick = next((x for x in span if re.search(r"(\w+)-\s*\1", x[1]["word"].lower())), None)
    if pick is None and label in ("block", "sound_rep", "prolongation"):
        # a block often shows as a silent gap before the word; a prolongation as a stretched word
        def score(x):
            i, w = x
            gap = w["start"] - words[i - 1]["end"] if i > 0 else 0.0
            stretch = (w["end"] - w["start"]) / (len(_clean(w["word"])) + 1)
            return (gap if label == "block" else 0) + stretch * (3 if label == "prolongation" else 1)
        pick = max(span, key=score)
    if pick is None:
        pick = span[0]
    i, w = pick
    initial = i == 0 or (w["start"] - words[i - 1]["end"]) > 0.3
    return w, "phrase_initial" if initial else "phrase_medial"


def _save_clip(rec_id: int, wav: np.ndarray, start: float, source: str, probs: np.ndarray | None,
               language: str | None, uncertainty: float | None = None, labels: dict | None = None) -> int:
    path = CLIPS_DIR / f"r{rec_id}_{start:.2f}.wav"
    audio.save(path, audio.window(wav, start, WINDOW_S))
    return db.insert("clips", {
        "created_at": db.now(), "recording_id": rec_id, "start": start, "end": start + WINDOW_S,
        "path": str(path), "language": language, "source": source, "uncertainty": uncertainty,
        "model_probs_json": db.jdump(dict(zip(LABELS, map(float, probs)))) if probs is not None else None,
        "labels_json": db.jdump(labels) if labels else None,
    })


def analyse(rec_id: int, progress=lambda stage: None) -> dict:
    rec = db.one("SELECT * FROM recordings WHERE id=?", (rec_id,))
    wav = audio.load(Path(rec["audio_path"]))
    lang = rec["language"] or db.get_setting("default_language", "en")

    progress("finding speech")
    segs = vad.speech_segments(wav)

    progress("checking speaker")
    kept, spk_status = speaker.keep_user(wav, segs)
    masked = speaker.mask_others(wav, kept)
    audio.save(RECORDINGS_DIR / f"user_{rec_id}.wav", masked)

    progress("detecting stammers")
    events: list[dict] = []
    det_note = "not_installed"
    det_version = None
    starts: list[float] = []
    probs = np.zeros((0, len(LABELS)))
    if detector.base_available() and kept:
        regions = detector.merge_regions(kept)
        starts = detector.window_starts(regions, len(wav) / 16000)
        windows = np.stack([audio.window(masked, s) for s in starts]) if starts else np.zeros((0, 48000))
        _, probs = detector.infer(windows)
        # A window that is mostly silence (one short word, padding at the edges) looks like a block to a model
        # trained on continuous podcast speech. Blocks are only judged where the window has >= 1.2 s of speech.
        for i, s0 in enumerate(starts):
            cover = sum(max(0.0, min(e, s0 + WINDOW_S) - max(s, s0)) for s, e in regions) / WINDOW_S
            if cover < 0.4:
                probs[i, LABELS.index("block")] = 0.0
        events = detector.windows_to_events(starts, probs)
        det_version = detector.version()
        det_note = "ok"

    progress("measuring voice")
    m = prosody.analyse(masked, kept)
    base = profile.baselines()
    m["z"] = prosody.zscores(m, base)
    m["tension"] = prosody.tension_score(m["z"])

    progress("transcribing")
    tr = {"text": "", "words": [], "language": lang, "skipped": None}
    if lang == "pothwari":
        tr["skipped"] = "Pothwari transcription is not reliable, so word-level tracking is off for this recording."
    elif m["speech_seconds"] >= 0.5:
        tr = transcribe.transcribe(masked, lang)
        tr["skipped"] = None

    words = tr.get("words", [])
    sound_counts = Counter(s for s in (initial_sound(w["word"]) for w in words) if s)
    word_counts = Counter(c for c in (_clean(w["word"]) for w in words) if c)
    m["sound_counts"] = dict(sound_counts)
    m["word_counts"] = dict(word_counts)

    # Early warning: voice in the 3 s before each event vs calm baseline
    tl = m.get("timeline", [])
    pre_event = []
    for ev in events:
        pts = [p for p in tl if ev["start"] - 3.0 <= p["t"] < ev["start"]]
        if not pts or not base:
            continue
        z = {}
        rate = np.mean([p["rate"] for p in pts])
        if base.get("rate_sd"):
            z["rate_z"] = round(float((rate - base["rate_mean"]) / base["rate_sd"]), 2)
        pv = [p["pitch"] for p in pts if p.get("pitch")]
        if pv and base.get("pitch_sd"):
            z["pitch_z"] = round(float((np.mean(pv) - base["pitch_mean"]) / base["pitch_sd"]), 2)
        lv = [p["loud"] for p in pts if p.get("loud")]
        if lv and base.get("loud_sd"):
            z["loud_z"] = round(float((np.mean(lv) - base["loud_mean"]) / base["loud_sd"]), 2)
        prev_end = max([e for s, e in kept if e <= ev["start"] + 0.05] or [0.0])
        z["pause_before_s"] = round(ev["start"] - prev_end, 2) if prev_end else None
        pre_event.append(z)
    m["pre_event"] = pre_event

    # Save events (with their clip for review), then the most uncertain and most confident windows
    db.ex("DELETE FROM events WHERE recording_id=? AND source='model'", (rec_id,))
    for ev in events:
        w, pos = _assign_word(ev, words) if words else (None, None)
        wi = starts.index(ev["window_start"]) if ev["window_start"] in starts else None
        clip_id = _save_clip(rec_id, masked, ev["window_start"], "window", probs[wi] if wi is not None else None, lang)
        db.insert("events", {"recording_id": rec_id, "start": ev["start"], "end": ev["end"], "label": ev["label"],
                             "prob": round(ev["prob"], 3), "word": w["word"] if w else None,
                             "sound": initial_sound(w["word"]) if w else None, "word_position": pos,
                             "source": "model", "clip_id": clip_id})
    if len(starts):
        thr = np.array([detector.thresholds()[l] for l in LABELS])
        closeness = 1 - np.abs(probs - thr) / np.maximum(thr, 1 - thr)
        unc = closeness.max(axis=1)
        used = {ev["window_start"] for ev in events}
        for i in np.argsort(-unc)[:MAX_UNSURE_PER_REC]:
            if unc[i] > 0.6 and starts[i] not in used:
                _save_clip(rec_id, masked, starts[i], "window", probs[i], lang, uncertainty=float(unc[i]))
                used.add(starts[i])
        confident = [i for i in range(len(starts)) if ((probs[i] >= 0.95) | (probs[i] <= thr * 0.1)).all()
                     and starts[i] not in used]
        for i in confident[:MAX_CONFIDENT_PER_REC]:
            _save_clip(rec_id, masked, starts[i], "auto_confident", probs[i], lang,
                       labels={l: int(probs[i][k] >= 0.5) for k, l in enumerate(LABELS)})

    analysis = {
        "events": [{k: e[k] for k in ("label", "start", "end", "word", "sound", "word_position", "prob")}
                   for e in db.q("SELECT * FROM events WHERE recording_id=? AND status='active' ORDER BY start", (rec_id,))],
        "detector": det_note, "speaker_check": spk_status,
        "metrics": {k: v for k, v in m.items() if k not in ("timeline", "sound_counts", "word_counts")},
        "transcript": tr.get("text", ""), "transcript_note": tr.get("skipped"),
        "rate_per_100_syll": (round(100 * len(events) / m["syllables"], 2)
                              if m.get("syllables") and det_note == "ok" else None),
    }
    m["rate_per_100_syll"] = analysis["rate_per_100_syll"]
    db.update("recordings", rec_id, {
        "duration": m["duration"], "speech_seconds": m["speech_seconds"], "syllables": m.get("syllables", 0),
        "metrics_json": db.jdump(m), "transcript_json": db.jdump(tr), "detector_version": det_version,
        "speaker_check": spk_status,
    })
    return analysis


def finish_audio(rec_id: int, keep_user_audio: bool = True) -> None:
    """Delete the raw recording (it may contain other voices). The user-only masked copy is kept briefly so the
    review can play any moment and add missed stammers; prune_review_audio() removes it after the retention days."""
    rec = db.one("SELECT * FROM recordings WHERE id=?", (rec_id,))
    p = Path(rec["audio_path"]) if rec and rec["audio_path"] else None
    user_only = RECORDINGS_DIR / f"user_{rec_id}.wav"
    if KEEP_FULL_RECORDINGS or not p or p == user_only:
        return
    p.unlink(missing_ok=True)
    if keep_user_audio and db.get_setting("review_retention_days", 3) > 0 and user_only.exists():
        db.update("recordings", rec_id, {"audio_path": str(user_only)})
    else:
        user_only.unlink(missing_ok=True)
        db.update("recordings", rec_id, {"audio_path": None})


def prune_review_audio() -> int:
    from datetime import datetime, timedelta, timezone
    days = db.get_setting("review_retention_days", 3)
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
    rows = db.q("SELECT id, audio_path FROM recordings WHERE audio_path IS NOT NULL AND status='done' "
                "AND created_at < ?", (cutoff,))
    n = 0
    for r in rows:
        if KEEP_FULL_RECORDINGS:
            break
        Path(r["audio_path"]).unlink(missing_ok=True)
        db.update("recordings", r["id"], {"audio_path": None})
        n += 1
    return n


def _public_rec(rec: dict) -> dict:
    keep = ("id", "kind", "title", "language", "situation", "listener", "topic", "emotion", "technique",
            "created_at", "duration", "speech_seconds")
    return {k: rec[k] for k in keep}


def run_full(rec_id: int) -> None:
    """Background job for standalone recordings: analyse, coach, tidy audio."""
    def stage(s):
        db.update("recordings", rec_id, {"stage": s})
    try:
        db.update("recordings", rec_id, {"status": "processing", "stage": "starting", "error": None})
        rec = db.one("SELECT * FROM recordings WHERE id=?", (rec_id,))
        analysis = analyse(rec_id, stage)
        if rec["kind"] in ("baseline_reading", "baseline_free_talk"):
            profile.compute_baselines()
        feedback = None
        if coach.available():
            stage("writing feedback")
            try:
                feedback = coach.recording_feedback(_public_rec(rec), analysis, profile.build())
            except coach.CoachUnavailable as e:
                feedback = {"error": str(e)}
        else:
            feedback = {"error": "Coaching is off: set GOOGLE_GEMINI_API_KEY in .env."}
        db.update("recordings", rec_id, {"feedback_json": db.jdump(feedback), "status": "done", "stage": None})
        stage("tidying audio")
        finish_audio(rec_id)
        db.update("recordings", rec_id, {"stage": None})
    except Exception as e:  # keep the worker alive; surface the error in the UI
        log.exception("analysis failed for %s", rec_id)
        db.update("recordings", rec_id, {"status": "error", "error": f"{type(e).__name__}: {e}",
                                         "stage": traceback.format_exc()[-300:]})


class Worker:
    def __init__(self):
        self.q: queue.Queue[int] = queue.Queue()
        self.t = threading.Thread(target=self._loop, daemon=True, name="analysis-worker")

    def start(self):
        for r in db.q("SELECT id FROM recordings WHERE status IN ('queued','processing') ORDER BY id"):
            self.q.put(r["id"])
        self.t.start()

    def submit(self, rec_id: int):
        self.q.put(rec_id)

    def _loop(self):
        while True:
            run_full(self.q.get())


worker = Worker()
