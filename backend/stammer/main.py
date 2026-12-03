"""Stammer Coach API + web client. Run: python -m stammer (from backend/)."""
from __future__ import annotations

import logging
import threading
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import audio, coach, db, detector, personalize, pipeline, profile, speaker, tts
from .config import (BASE_MODEL_DIR, LABELS, RECORDINGS_DIR, TTS_DIR, WHISPER_MODEL, WINDOW_S)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("stammer")

WEB_DIR = Path(__file__).resolve().parents[1] / "web"
app = FastAPI(title="Stammer Coach")
_stop = threading.Event()
_warm = {"state": "starting", "detail": ""}

RAINBOW = ("When the sunlight strikes raindrops in the air, they act as a prism and form a rainbow. The rainbow is a "
           "division of white light into many beautiful colors. These take the shape of a long round arch, with its "
           "path high above, and its two ends apparently beyond the horizon. There is, according to legend, a boiling "
           "pot of gold at one end. People look, but no one ever finds it. When a man looks for something beyond his "
           "reach, his friends say he is looking for the pot of gold at the end of the rainbow.")


# ---------------------------------------------------------------- startup

def _warmup():
    try:
        _warm.update(state="loading", detail="voice activity detector")
        from . import vad, transcribe
        import numpy as np
        vad.speech_segments(np.zeros(16000, dtype="float32"))
        _warm["detail"] = "speaker model"
        speaker._get()
        _warm["detail"] = f"Whisper {WHISPER_MODEL}"
        transcribe._get()
        if detector.base_available():
            _warm["detail"] = "stammer detector"
            detector._load()
        _warm.update(state="ready", detail="")
    except Exception as e:  # noqa: BLE001
        log.exception("warmup failed")
        _warm.update(state="error", detail=f"{type(e).__name__}: {e}")


@app.on_event("startup")
def _startup():
    db.init()
    pipeline.worker.start()
    threading.Thread(target=_warmup, daemon=True).start()
    threading.Thread(target=personalize.scheduler_loop, args=(_stop,), daemon=True).start()


@app.on_event("shutdown")
def _shutdown():
    _stop.set()


# ---------------------------------------------------------------- helpers

def _save_upload(f: UploadFile, stem: str) -> Path:
    suffix = Path(f.filename or "audio.webm").suffix or ".webm"
    raw = RECORDINGS_DIR / f"{stem}_raw{suffix}"
    with raw.open("wb") as out:
        while chunk := f.file.read(1 << 20):
            out.write(chunk)
    wav = RECORDINGS_DIR / f"{stem}.wav"
    try:
        audio.to_wav16k(raw, wav)
    finally:
        raw.unlink(missing_ok=True)
    return wav


def _new_recording(f: UploadFile, **fields) -> int:
    rid = db.insert("recordings", {"created_at": db.now(), "status": "queued", **fields})
    try:
        wav = _save_upload(f, f"rec_{rid}")
    except Exception as e:
        db.update("recordings", rid, {"status": "error", "error": str(e)})
        raise HTTPException(400, f"Could not read audio: {e}")
    db.update("recordings", rid, {"audio_path": str(wav), "duration": round(len(audio.load(wav)) / 16000, 2)})
    return rid


def _rec_full(rid: int) -> dict:
    r = db.one("SELECT * FROM recordings WHERE id=?", (rid,))
    if not r:
        raise HTTPException(404, "recording not found")
    out = {k: v for k, v in r.items() if not k.endswith("_json")}
    out["metrics"] = db.jget(r, "metrics_json", {})
    out["transcript"] = db.jget(r, "transcript_json", {})
    out["feedback"] = db.jget(r, "feedback_json")
    out["has_audio"] = bool(r["audio_path"]) and Path(r["audio_path"]).exists()
    out["events"] = db.q("SELECT * FROM events WHERE recording_id=? ORDER BY start", (rid,))
    out["audio_path"] = None
    return out


def _coach_or_error(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except coach.CoachUnavailable as e:
        raise HTTPException(503, str(e))


def _holdout(clip_id: int) -> int:
    return 1 if clip_id % 5 == 0 else 0


# ---------------------------------------------------------------- status & settings

@app.get("/api/status")
def status():
    unsure = db.one("SELECT COUNT(*) n FROM clips WHERE labels_json IS NULL AND uncertainty IS NOT NULL")["n"]
    return {
        "warmup": _warm,
        "coach": {"available": coach.available(), **coach.provider_info()},
        "tts": tts.engine(),
        "detector": detector.status(),
        "whisper_model": WHISPER_MODEL,
        "enrolled": speaker.enrolled() is not None,
        "enroll_stats": db.get_setting("enroll_stats"),
        "baselines": profile.baselines(),
        "settings": settings_get(),
        "unsure_clips": unsure,
        "queue": db.q("SELECT id, kind, status, stage FROM recordings WHERE status IN ('queued','processing')"),
    }


class Settings(BaseModel):
    user_name: str | None = None
    feedback_language: str | None = None
    default_language: str | None = None
    review_retention_days: int | None = None


@app.get("/api/settings")
def settings_get():
    return {"user_name": db.get_setting("user_name", ""), "feedback_language": db.get_setting("feedback_language", "en"),
            "default_language": db.get_setting("default_language", "en"),
            "review_retention_days": db.get_setting("review_retention_days", 3)}


@app.post("/api/settings")
def settings_set(s: Settings):
    for k, v in s.model_dump(exclude_none=True).items():
        db.set_setting(k, v)
    return settings_get()


@app.post("/api/enroll")
def enroll(files: list[UploadFile] = File(...)):
    wavs = []
    for i, f in enumerate(files):
        p = _save_upload(f, f"enroll_{uuid.uuid4().hex[:8]}_{i}")
        wavs.append(audio.load(p))
        p.unlink(missing_ok=True)
    try:
        return speaker.enroll(wavs)
    except ValueError as e:
        raise HTTPException(400, str(e))


# ---------------------------------------------------------------- recordings & review

@app.post("/api/recordings")
def create_recording(file: UploadFile = File(...), kind: str = Form("free_talk"), title: str = Form(""),
                     prompt_text: str = Form(""), language: str = Form(""), situation: str = Form(""),
                     listener: str = Form(""), topic: str = Form(""), emotion: str = Form(""),
                     technique: str = Form(""), session_id: int | None = Form(None),
                     mood: str = Form(""), tension: int | None = Form(None)):
    lang = language or db.get_setting("default_language", "en")
    rid = _new_recording(file, kind=kind, title=title or None, prompt_text=prompt_text or None, language=lang,
                         situation=situation or None, listener=listener or None, topic=topic or None,
                         emotion=emotion or None, technique=technique or None, session_id=session_id)
    if mood or tension is not None:
        db.insert("self_reports", {"created_at": db.now(), "recording_id": rid, "session_id": session_id,
                                   "kind": "checkin", "mood": mood or None, "tension": tension})
    pipeline.worker.submit(rid)
    return {"id": rid}


@app.get("/api/recordings")
def list_recordings(limit: int = 50, kind: str | None = None):
    sql = ("SELECT r.id, r.created_at, r.kind, r.title, r.language, r.situation, r.emotion, r.status, r.stage, "
           "r.duration, r.speech_seconds, r.syllables, r.error, "
           "(SELECT COUNT(*) FROM events e WHERE e.recording_id=r.id AND e.status='active') AS events "
           "FROM recordings r WHERE r.kind != 'roleplay_turn' AND r.kind != 'therapy_item'")
    params: list = []
    if kind:
        sql += " AND r.kind=?"
        params.append(kind)
    return db.q(sql + " ORDER BY r.id DESC LIMIT ?", [*params, limit])


@app.get("/api/recordings/{rid}")
def get_recording(rid: int):
    return _rec_full(rid)


@app.delete("/api/recordings/{rid}")
def delete_recording(rid: int):
    r = db.one("SELECT audio_path FROM recordings WHERE id=?", (rid,))
    if not r:
        raise HTTPException(404)
    if r["audio_path"]:
        Path(r["audio_path"]).unlink(missing_ok=True)
    for c in db.q("SELECT path FROM clips WHERE recording_id=? AND labels_json IS NULL", (rid,)):
        Path(c["path"]).unlink(missing_ok=True)
    db.ex("DELETE FROM clips WHERE recording_id=? AND labels_json IS NULL", (rid,))
    db.ex("DELETE FROM events WHERE recording_id=?", (rid,))
    db.ex("DELETE FROM recordings WHERE id=?", (rid,))
    return {"ok": True}


@app.post("/api/recordings/{rid}/retry")
def retry_recording(rid: int):
    r = db.one("SELECT audio_path FROM recordings WHERE id=?", (rid,))
    if not r or not r["audio_path"] or not Path(r["audio_path"]).exists():
        raise HTTPException(400, "The audio for this recording is no longer stored.")
    db.update("recordings", rid, {"status": "queued", "error": None})
    pipeline.worker.submit(rid)
    return {"ok": True}


@app.get("/api/recordings/{rid}/audio")
def recording_audio(rid: int):
    r = db.one("SELECT audio_path FROM recordings WHERE id=?", (rid,))
    if not r or not r["audio_path"] or not Path(r["audio_path"]).exists():
        raise HTTPException(404, "audio no longer stored")
    return FileResponse(r["audio_path"], media_type="audio/wav")


@app.get("/api/clips/{cid}/audio")
def clip_audio(cid: int):
    c = db.one("SELECT path FROM clips WHERE id=?", (cid,))
    if not c or not Path(c["path"]).exists():
        raise HTTPException(404)
    return FileResponse(c["path"], media_type="audio/wav")


def _label_clip(clip_id: int, labels: dict, source: str):
    c = db.one("SELECT * FROM clips WHERE id=?", (clip_id,))
    merged = {**(db.jget(c, "labels_json", {}) if c["source"] != "auto_confident" else {}), **labels}
    db.update("clips", clip_id, {"labels_json": db.jdump(merged), "source": source, "holdout": _holdout(clip_id)})


@app.post("/api/events/{eid}/confirm")
def confirm_event(eid: int):
    e = db.one("SELECT * FROM events WHERE id=?", (eid,))
    if not e:
        raise HTTPException(404)
    if e["clip_id"]:
        _label_clip(e["clip_id"], {e["label"]: 1}, "confirm")
    db.update("events", eid, {"source": "user", "status": "active"})
    return {"ok": True}


@app.post("/api/events/{eid}/reject")
def reject_event(eid: int):
    e = db.one("SELECT * FROM events WHERE id=?", (eid,))
    if not e:
        raise HTTPException(404)
    if e["clip_id"]:
        _label_clip(e["clip_id"], {e["label"]: 0}, "correction")
    db.update("events", eid, {"status": "rejected"})
    return {"ok": True}


class Relabel(BaseModel):
    label: str


@app.post("/api/events/{eid}/relabel")
def relabel_event(eid: int, body: Relabel):
    if body.label not in LABELS:
        raise HTTPException(400, "unknown label")
    e = db.one("SELECT * FROM events WHERE id=?", (eid,))
    if not e:
        raise HTTPException(404)
    if e["clip_id"]:
        _label_clip(e["clip_id"], {e["label"]: 0, body.label: 1}, "correction")
    db.update("events", eid, {"label": body.label, "source": "user", "status": "active"})
    return {"ok": True}


class AddEvent(BaseModel):
    time: float
    label: str


@app.post("/api/recordings/{rid}/events")
def add_missed_event(rid: int, body: AddEvent):
    if body.label not in LABELS:
        raise HTTPException(400, "unknown label")
    r = db.one("SELECT * FROM recordings WHERE id=?", (rid,))
    if not r or not r["audio_path"] or not Path(r["audio_path"]).exists():
        raise HTTPException(400, "The audio for this recording is no longer stored, so a clip cannot be cut.")
    wav = audio.load(Path(r["audio_path"]))
    start = max(0.0, min(body.time - WINDOW_S / 2, len(wav) / 16000 - WINDOW_S))
    cid = pipeline._save_clip(rid, wav, start, "correction", None, r["language"], labels={body.label: 1})
    db.update("clips", cid, {"holdout": _holdout(cid)})
    words = db.jget(r, "transcript_json", {}).get("words", [])
    ev = {"label": body.label, "start": round(body.time - 0.5, 2), "end": round(body.time + 0.5, 2)}
    w, pos = pipeline._assign_word(ev, words) if words else (None, None)
    eid = db.insert("events", {"recording_id": rid, **ev, "prob": None, "word": w["word"] if w else None,
                               "sound": pipeline.initial_sound(w["word"]) if w else None, "word_position": pos,
                               "source": "user", "clip_id": cid})
    return {"id": eid}


@app.get("/api/review/queue")
def review_queue(limit: int = 5):
    """Clips the model was least sure about; answering them teaches it the most per label."""
    rows = db.q("SELECT id, recording_id, start, language, model_probs_json, uncertainty FROM clips "
                "WHERE labels_json IS NULL AND uncertainty IS NOT NULL ORDER BY uncertainty DESC LIMIT ?", (limit,))
    for r in rows:
        r["model_probs"] = db.jget(r, "model_probs_json")
        r.pop("model_probs_json")
    return rows


class ClipLabels(BaseModel):
    labels: list[str]   # subset of LABELS, or ["fluent"]


@app.post("/api/clips/{cid}/label")
def label_clip(cid: int, body: ClipLabels):
    if not db.one("SELECT id FROM clips WHERE id=?", (cid,)):
        raise HTTPException(404)
    if "fluent" in body.labels:
        lab = {"fluent": 1, **{l: 0 for l in LABELS}}
    else:
        lab = {l: int(l in body.labels) for l in LABELS}
    db.update("clips", cid, {"labels_json": db.jdump(lab), "source": "confirm", "holdout": _holdout(cid),
                             "asked_at": db.now()})
    return {"ok": True}


@app.post("/api/clips/{cid}/skip")
def skip_clip(cid: int):
    db.update("clips", cid, {"uncertainty": None, "asked_at": db.now()})
    return {"ok": True}


# ---------------------------------------------------------------- self reports, profile, progress

class SelfReport(BaseModel):
    kind: str = "reflection"
    mood: str | None = None
    tension: int | None = None
    avoided_words: str | None = None
    swapped_words: str | None = None
    note: str | None = None
    session_id: int | None = None
    recording_id: int | None = None


@app.post("/api/self-reports")
def add_self_report(r: SelfReport):
    return {"id": db.insert("self_reports", {"created_at": db.now(), **r.model_dump()})}


@app.get("/api/self-reports")
def list_self_reports(limit: int = 30):
    return db.q("SELECT * FROM self_reports ORDER BY id DESC LIMIT ?", (limit,))


@app.get("/api/profile")
def get_profile(days: int | None = None):
    return profile.build(days)


@app.get("/api/progress")
def get_progress(days: int = 56):
    return {"trend": profile.trend(days), "profile": profile.build(), "recent_14": profile.build(14)}


@app.post("/api/baselines/recompute")
def recompute_baselines():
    b = profile.compute_baselines()
    if not b:
        raise HTTPException(400, "No calm recordings yet (do the baseline reading and free talk first).")
    return b


# ---------------------------------------------------------------- practice studio

class MaterialReq(BaseModel):
    kind: str = "reading"
    language: str = "en"
    topic: str | None = None


@app.post("/api/practice/material")
def practice_material(req: MaterialReq):
    if req.kind not in ("reading", "speech", "free_talk"):
        raise HTTPException(400, "kind must be reading, speech or free_talk")
    return _coach_or_error(coach.practice_material, req.kind, req.language, profile.build(), req.topic)


# ---------------------------------------------------------------- therapy sessions

class TherapyStart(BaseModel):
    language: str = "en"
    mood: str | None = None
    tension: int | None = None


@app.post("/api/therapy/start")
def therapy_start(req: TherapyStart):
    plan = _coach_or_error(coach.plan_therapy_session, profile.build(), req.language)
    sid = db.insert("sessions", {"kind": "therapy", "created_at": db.now(), "language": req.language,
                                 "technique": plan["technique"], "plan_json": db.jdump(plan)})
    if req.mood or req.tension is not None:
        db.insert("self_reports", {"created_at": db.now(), "session_id": sid, "kind": "checkin",
                                   "mood": req.mood, "tension": req.tension})
    return {"session_id": sid, "plan": plan}


def _analyse_now(rid: int) -> dict:
    db.update("recordings", rid, {"status": "processing"})
    try:
        a = pipeline.analyse(rid, lambda s: db.update("recordings", rid, {"stage": s}))
    except Exception as e:
        db.update("recordings", rid, {"status": "error", "error": f"{type(e).__name__}: {e}"})
        raise HTTPException(500, f"Analysis failed: {e}")
    db.update("recordings", rid, {"status": "done", "stage": None})
    pipeline.finish_audio(rid)
    return a


@app.post("/api/therapy/{sid}/item")
def therapy_item(sid: int, file: UploadFile = File(...), item_text: str = Form(...),
                 exercise: int = Form(0), item: int = Form(0)):
    s = db.one("SELECT * FROM sessions WHERE id=?", (sid,))
    if not s:
        raise HTTPException(404)
    rid = _new_recording(file, kind="therapy_item", session_id=sid, prompt_text=item_text, language=s["language"],
                         technique=s["technique"], title=f"ex{exercise}-item{item}", situation="practice")
    a = _analyse_now(rid)
    fb = None
    if coach.available():
        try:
            fb = coach.therapy_item_feedback(s["technique"], item_text, a, profile.build())
        except coach.CoachUnavailable as e:
            fb = {"error": str(e)}
    db.update("recordings", rid, {"feedback_json": db.jdump(fb)})
    return {"recording_id": rid, "analysis": a, "feedback": fb}


@app.post("/api/therapy/{sid}/finish")
def therapy_finish(sid: int, stopped_early: bool = False):
    s = db.one("SELECT * FROM sessions WHERE id=?", (sid,))
    if not s:
        raise HTTPException(404)
    items = []
    for r in db.q("SELECT * FROM recordings WHERE session_id=? AND status='done' ORDER BY id", (sid,)):
        m = db.jget(r, "metrics_json", {})
        items.append({"item": r["prompt_text"], "events": db.q("SELECT label, word FROM events WHERE recording_id=? "
                                                               "AND status='active'", (r["id"],)),
                      "rate": m.get("articulation_rate"), "pauses": m.get("pause_count"),
                      "tension": m.get("tension")})
    summary = _coach_or_error(coach.therapy_review, s, items, profile.build()) if items else {
        "headline": "Session ended before any items were recorded.", "summary": "", "technique_effect": "",
        "next_session": ""}
    db.update("sessions", sid, {"ended_at": db.now(), "summary_json": db.jdump(summary),
                                "stopped_early": int(stopped_early)})
    profile.snapshot()
    return summary


@app.get("/api/sessions")
def list_sessions(limit: int = 30):
    rows = db.q("SELECT * FROM sessions ORDER BY id DESC LIMIT ?", (limit,))
    for r in rows:
        r["plan"] = db.jget(r, "plan_json")
        r["summary"] = db.jget(r, "summary_json")
        r.pop("plan_json")
        r.pop("summary_json")
    return rows


# ---------------------------------------------------------------- pressure role-plays

class RoleplayStart(BaseModel):
    persona: str = "interviewer"
    difficulty: int = 1
    language: str = "en"
    scenario: str | None = None
    baseline: bool = False
    mood: str | None = None
    tension: int | None = None


VOICE_LEVEL = {
    1: "warm, friendly and patient, relaxed pace",
    2: "polite but a little brisk and businesslike",
    3: "impatient, slightly fast, a hint of irritation",
    4: "irritated and pushy, clipped sentences, faster pace",
    5: "heated and confrontational, fast and forceful (never mocking)",
}


def _voice_style(s: dict) -> str:
    who = coach.PERSONAS.get(s["persona"], s["persona"])
    phone = " Sounds like it is on a phone line." if s["persona"] == "phone_caller" else ""
    return f"Natural conversational speech as {who}; {VOICE_LEVEL[int(s['difficulty'])]}.{phone}"


def _ai_turn(sid: int, last_turn: dict | None) -> dict:
    s = db.one("SELECT * FROM sessions WHERE id=?", (sid,))
    turns = db.q("SELECT role, text FROM roleplay_turns WHERE session_id=? AND role IN ('user','ai') ORDER BY idx",
                 (sid,))
    history = [{"speaker": "user" if t["role"] == "user" else "character", "text": t["text"]} for t in turns]
    out = _coach_or_error(coach.roleplay_turn, s, history, last_turn)
    wav = tts.speak(out["reply"], s["language"], _voice_style(s))
    idx = (db.one("SELECT MAX(idx) m FROM roleplay_turns WHERE session_id=?", (sid,))["m"] or 0) + 1
    db.insert("roleplay_turns", {"session_id": sid, "idx": idx, "role": "ai", "text": out["reply"],
                                 "audio_path": str(wav), "created_at": db.now()})
    if out.get("coach_hint"):
        db.insert("roleplay_turns", {"session_id": sid, "idx": idx, "role": "coach", "text": out["coach_hint"],
                                     "created_at": db.now()})
    return {"reply": out["reply"], "audio_url": f"/api/tts/{wav.name}", "coach_hint": out.get("coach_hint", ""),
            "end_scene": out.get("end_scene", False)}


@app.get("/api/roleplay/personas")
def personas():
    return {"personas": coach.PERSONAS, "ladder": coach.LADDER}


@app.post("/api/roleplay/start")
def roleplay_start(req: RoleplayStart):
    if req.persona not in coach.PERSONAS:
        raise HTTPException(400, "unknown persona")
    if not 1 <= req.difficulty <= 5:
        raise HTTPException(400, "difficulty is 1-5")
    if not coach.available():
        raise HTTPException(503, "Role-plays need an AI key: set GOOGLE_GEMINI_API_KEY in D:\\speech\\.env and restart.")
    sid = db.insert("sessions", {"kind": "roleplay", "created_at": db.now(), "language": req.language,
                                 "persona": req.persona, "difficulty": req.difficulty,
                                 "plan_json": db.jdump({"scenario": req.scenario or "", "baseline": req.baseline})})
    if req.mood or req.tension is not None:
        db.insert("self_reports", {"created_at": db.now(), "session_id": sid, "kind": "checkin",
                                   "mood": req.mood, "tension": req.tension})
    return {"session_id": sid, **_ai_turn(sid, None)}


@app.post("/api/roleplay/{sid}/turn")
def roleplay_turn(sid: int, file: UploadFile = File(...)):
    s = db.one("SELECT * FROM sessions WHERE id=?", (sid,))
    if not s or s["ended_at"]:
        raise HTTPException(400, "session not active")
    persona_tag = "phone" if s["persona"] == "phone_caller" else "conversation"
    rid = _new_recording(file, kind="roleplay_turn", session_id=sid, language=s["language"],
                         situation=f"roleplay_{persona_tag}", listener=s["persona"],
                         topic=f"level_{s['difficulty']}", title=f"turn in session {sid}")
    a = _analyse_now(rid)
    idx = (db.one("SELECT MAX(idx) m FROM roleplay_turns WHERE session_id=?", (sid,))["m"] or 0) + 1
    db.insert("roleplay_turns", {"session_id": sid, "idx": idx, "role": "user", "text": a["transcript"],
                                 "recording_id": rid, "created_at": db.now()})
    brief = {"events": [{"label": e["label"], "word": e["word"]} for e in a["events"]],
             "tension": a["metrics"].get("tension"), "pace": a["metrics"].get("articulation_rate")}
    return {"user_text": a["transcript"], "analysis": brief, **_ai_turn(sid, brief)}


class Level(BaseModel):
    difficulty: int


@app.post("/api/roleplay/{sid}/level")
def roleplay_level(sid: int, body: Level):
    if not 1 <= body.difficulty <= 5:
        raise HTTPException(400, "difficulty is 1-5")
    db.update("sessions", sid, {"difficulty": body.difficulty})
    return {"ok": True}


@app.post("/api/roleplay/{sid}/stop")
def roleplay_stop(sid: int, early: bool = False):
    s = db.one("SELECT * FROM sessions WHERE id=?", (sid,))
    if not s:
        raise HTTPException(404)
    db.update("sessions", sid, {"ended_at": db.now(), "stopped_early": int(early)})
    s = db.one("SELECT * FROM sessions WHERE id=?", (sid,))
    turns = []
    for t in db.q("SELECT * FROM roleplay_turns WHERE session_id=? ORDER BY idx, id", (sid,)):
        d = {"speaker": t["role"], "text": t["text"]}
        if t["recording_id"]:
            r = db.one("SELECT metrics_json FROM recordings WHERE id=?", (t["recording_id"],))
            m = db.jget(r, "metrics_json", {})
            d["events"] = db.q("SELECT label, word FROM events WHERE recording_id=? AND status='active'",
                               (t["recording_id"],))
            d["tension"] = m.get("tension")
            d["pace"] = m.get("articulation_rate")
        turns.append(d)
    if not any(t["speaker"] == "user" for t in turns):
        summary = {"headline": "Stopped before you spoke - that's fine.", "what_went_well": [], "hard_moments": [],
                   "calm_toolkit": "Take three slow breaths, longer out than in.", "try_next": [],
                   "suggest_level": s["difficulty"]}
    else:
        summary = _coach_or_error(coach.roleplay_review, s, turns, profile.build())
    db.update("sessions", sid, {"summary_json": db.jdump(summary)})
    profile.snapshot()
    return summary


@app.get("/api/roleplay/{sid}")
def roleplay_get(sid: int):
    s = db.one("SELECT * FROM sessions WHERE id=?", (sid,))
    if not s:
        raise HTTPException(404)
    return {"session": {k: v for k, v in s.items() if not k.endswith("_json")},
            "summary": db.jget(s, "summary_json"),
            "turns": db.q("SELECT idx, role, text, recording_id FROM roleplay_turns WHERE session_id=? ORDER BY idx, id",
                          (sid,))}


@app.get("/api/tts/{name}")
def tts_audio(name: str):
    p = TTS_DIR / Path(name).name
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="audio/wav")


# ---------------------------------------------------------------- baseline week

BASELINE_TASKS = [
    {"key": "enroll", "title": "Enrol your voice", "per_week": 1},
    {"key": "baseline_reading", "title": "Read a passage aloud", "per_week": 7},
    {"key": "baseline_free_talk", "title": "Talk freely for 2 minutes", "per_week": 7},
    {"key": "conversation", "title": "Easy conversation (role-play level 1)", "per_week": 2},
    {"key": "phone", "title": "Mock phone call (level 1)", "per_week": 2},
    {"key": "pressured", "title": "Mildly pressured conversation (level 2)", "per_week": 3},
]


@app.get("/api/baseline")
def baseline_status():
    started = db.get_setting("baseline_started")
    done = {
        "enroll": 1 if speaker.enrolled() is not None else 0,
        "baseline_reading": db.one("SELECT COUNT(*) n FROM recordings WHERE kind='baseline_reading' AND status='done'")["n"],
        "baseline_free_talk": db.one("SELECT COUNT(*) n FROM recordings WHERE kind='baseline_free_talk' AND status='done'")["n"],
    }
    rp = db.q("SELECT persona, difficulty, plan_json FROM sessions WHERE kind='roleplay' AND ended_at IS NOT NULL")
    rp = [r for r in rp if db.jget(r, "plan_json", {}).get("baseline")]
    done["conversation"] = sum(1 for r in rp if r["persona"] != "phone_caller" and r["difficulty"] == 1)
    done["phone"] = sum(1 for r in rp if r["persona"] == "phone_caller")
    done["pressured"] = sum(1 for r in rp if r["difficulty"] >= 2)
    day = None
    if started:
        day = (date.today() - datetime.fromisoformat(started).date()).days + 1
    return {"started": started, "day": day, "reading_text": RAINBOW,
            "tasks": [{**t, "done": done[t["key"]]} for t in BASELINE_TASKS]}


@app.post("/api/baseline/start")
def baseline_start():
    if not db.get_setting("baseline_started"):
        db.set_setting("baseline_started", db.now())
    return baseline_status()


# ---------------------------------------------------------------- evening review & export

@app.post("/api/day-review")
def day_review(day: str | None = None):
    d = day or date.today().isoformat()
    start = datetime.fromisoformat(d).astimezone().astimezone(timezone.utc)  # local midnight, in UTC
    end = start + timedelta(days=1)
    recs = db.q("SELECT * FROM recordings WHERE status='done' AND created_at>=? AND created_at<?",
                (start.isoformat(), end.isoformat()))
    if not recs:
        raise HTTPException(400, "No analysed recordings for that day.")
    items = []
    for r in recs:
        m = db.jget(r, "metrics_json", {})
        items.append({"kind": r["kind"], "situation": r["situation"], "listener": r["listener"], "emotion": r["emotion"],
                      "minutes": round((r["speech_seconds"] or 0) / 60, 1), "tension": m.get("tension"),
                      "rate_per_100_syll": m.get("rate_per_100_syll"),
                      "events": db.q("SELECT label, word, sound FROM events WHERE recording_id=? AND status='active'",
                                     (r["id"],))})
    reports = db.q("SELECT * FROM self_reports WHERE created_at>=? AND created_at<?", (start.isoformat(), end.isoformat()))
    review = _coach_or_error(coach.day_review, items, reports, profile.build())
    db.set_setting(f"day_review_{d}", review)
    return review


@app.get("/api/export/therapist", response_class=HTMLResponse)
def export_therapist():
    p = profile.build()
    t = profile.trend(84)
    s = _coach_or_error(coach.therapist_summary, p, t)
    import html

    def esc(x):
        return html.escape(str(x or ""))
    rows = "".join(f"<tr><td>{esc(w['week'])}</td><td>{esc(w['speech_minutes'])}</td><td>{esc(w['events'])}</td>"
                   f"<td>{esc(w['rate_per_100_syll'])}</td><td>{esc(w['avg_tension'])}</td></tr>" for w in t["weeks"])
    sounds = "".join(f"<li>{esc(h['sound'])}: {esc(h['events'])} of {esc(h['occurrences'])}</li>" for h in p["hard_sounds"])
    qs = "".join(f"<li>{esc(q)}</li>" for q in s["questions_for_therapist"])
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Stammer Coach progress summary</title>
<style>body{{font:15px/1.55 system-ui,sans-serif;max-width:760px;margin:40px auto;padding:0 16px;color:#222}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ccc;padding:4px 8px;text-align:left}}
h1{{font-size:22px}}h2{{font-size:17px;margin-top:28px}}.note{{color:#666;font-size:13px}}</style></head><body>
<h1>Speech progress summary</h1><p class="note">Generated {esc(date.today())} by Stammer Coach. Stammer events are
automatic estimates from a speech model and the user's own corrections; they are not a clinical assessment.</p>
<h2>Overview</h2><p>{esc(s['overview'])}</p><h2>Pattern</h2><p>{esc(s['patterns'])}</p>
<h2>Triggers</h2><p>{esc(s['triggers'])}</p><h2>Techniques</h2><p>{esc(s['techniques'])}</p>
<h2>Emotional side</h2><p>{esc(s['emotional_side'])}</p>
<h2>Hard sounds (stammered / total occurrences)</h2><ul>{sounds}</ul>
<h2>Weekly figures</h2><table><tr><th>Week</th><th>Speech min</th><th>Events</th><th>Per 100 syllables</th>
<th>Avg tension</th></tr>{rows}</table><h2>Questions to discuss</h2><ul>{qs}</ul></body></html>"""


# ---------------------------------------------------------------- model management

@app.get("/api/model")
def model_info():
    vs = db.q("SELECT * FROM model_versions ORDER BY id DESC")
    for v in vs:
        v["metrics"] = db.jget(v, "metrics_json")
        v.pop("metrics_json")
    labelled = db.one("SELECT COUNT(*) n FROM clips WHERE labels_json IS NOT NULL AND source!='auto_confident'")["n"]
    holdout = db.one("SELECT COUNT(*) n FROM clips WHERE labels_json IS NOT NULL AND holdout=1 "
                     "AND source!='auto_confident'")["n"]
    return {"detector": detector.status(), "versions": vs, "labelled_clips": labelled, "holdout_clips": holdout,
            "last_retrain": db.get_setting("last_retrain"), "base_dir": str(BASE_MODEL_DIR)}


_retrain_state: dict = {"running": False, "result": None}


@app.post("/api/model/retrain")
def model_retrain():
    if _retrain_state["running"]:
        return {"status": "already_running"}

    def run():
        _retrain_state["running"] = True
        try:
            _retrain_state["result"] = personalize.retrain("manual")
        except Exception as e:  # noqa: BLE001
            log.exception("retrain failed")
            _retrain_state["result"] = {"status": "error", "error": str(e)}
        finally:
            _retrain_state["running"] = False
    threading.Thread(target=run, daemon=True).start()
    return {"status": "started"}


@app.get("/api/model/retrain")
def model_retrain_status():
    return _retrain_state


class Activate(BaseModel):
    version_id: int | None = None


@app.post("/api/model/activate")
def model_activate(body: Activate):
    personalize.activate(body.version_id)
    return model_info()


@app.post("/api/model/reload")
def model_reload():
    detector.reload()
    return detector.status()


# ---------------------------------------------------------------- web client

app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/", response_class=HTMLResponse)
def index():
    return (WEB_DIR / "index.html").read_text(encoding="utf-8")
