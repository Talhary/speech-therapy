"""The personal profile: one structured record every session updates and every piece of feedback reads."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

import numpy as np

from . import db
from .config import LABELS

CALM_KINDS = ("baseline_reading", "baseline_free_talk", "baseline_enroll")


def _rate(events: int, syllables: int) -> float | None:
    return round(100.0 * events / syllables, 2) if syllables else None


def _done_recordings(since: str | None = None) -> list[dict]:
    sql = "SELECT * FROM recordings WHERE status='done'"
    params: list = []
    if since:
        sql += " AND created_at >= ?"
        params.append(since)
    return db.q(sql + " ORDER BY created_at", params)


def _events(rec_ids: list[int]) -> list[dict]:
    if not rec_ids:
        return []
    qs = ",".join("?" * len(rec_ids))
    return db.q(f"SELECT * FROM events WHERE status='active' AND recording_id IN ({qs})", rec_ids)


def compute_baselines() -> dict | None:
    """Calm baselines from baseline-week reading/free talk and any recording the user rated low-tension."""
    calm_ids = {r["id"] for r in db.q(
        f"SELECT id FROM recordings WHERE status='done' AND kind IN ({','.join('?' * len(CALM_KINDS))})", CALM_KINDS)}
    for r in db.q("SELECT recording_id FROM self_reports WHERE tension IS NOT NULL AND tension<=2 AND recording_id IS NOT NULL"):
        calm_ids.add(r["recording_id"])
    for r in db.q("""SELECT r.id FROM recordings r JOIN self_reports s ON s.session_id=r.session_id
                     WHERE r.status='done' AND s.kind='checkin' AND s.tension<=2"""):
        calm_ids.add(r["id"])
    recs = [db.one("SELECT * FROM recordings WHERE id=?", (i,)) for i in calm_ids]
    recs = [r for r in recs if r and r["metrics_json"]]
    if not recs:
        return None
    rates, pitches, louds, pauses, breaths = [], [], [], [], []
    for r in recs:
        m = db.jget(r, "metrics_json", {})
        for p in m.get("timeline", []):
            rates.append(p["rate"])
            if p.get("pitch"):
                pitches.append(p["pitch"])
            if p.get("loud"):
                louds.append(p["loud"])
        if m.get("pause_mean"):
            pauses.append(m["pause_mean"])
        if m.get("breath_group_mean"):
            breaths.append(m["breath_group_mean"])

    def ms(vals, min_sd_frac=0.1):
        if not vals:
            return None, None
        mu = float(np.mean(vals))
        sd = float(np.std(vals)) if len(vals) > 2 else 0.0
        return round(mu, 3), round(max(sd, abs(mu) * min_sd_frac, 1e-3), 3)

    out = {"n_recordings": len(recs), "updated": db.now()}
    for name, vals, frac in (("rate", rates, 0.1), ("pitch", pitches, 0.05), ("loud", louds, 0.03),
                             ("pause", pauses, 0.25), ("breath", breaths, 0.25)):
        out[f"{name}_mean"], out[f"{name}_sd"] = ms(vals, frac)
    db.set_setting("baselines", out)
    return out


def baselines() -> dict | None:
    return db.get_setting("baselines")


def build(days: int | None = None) -> dict:
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat() if days else None
    recs = _done_recordings(since)
    ids = [r["id"] for r in recs]
    evs = _events(ids)
    # Stammer rates only count recordings the detector analysed; without it "0 events" would mean nothing.
    syll = lambda r: (r["syllables"] or 0) if r.get("detector_version") else 0
    syll_total = sum(syll(r) for r in recs)

    # Stammer pattern
    counts = Counter(e["label"] for e in evs)
    total = sum(counts.values())
    pattern = {l: {"count": counts.get(l, 0), "share": round(counts.get(l, 0) / total, 3) if total else 0.0}
               for l in LABELS}

    # Hard sounds and words (rate = stammered occurrences / all occurrences of that sound or word)
    sound_occ, word_occ = Counter(), Counter()
    for r in recs:
        m = db.jget(r, "metrics_json", {})
        sound_occ.update(m.get("sound_counts", {}))
        word_occ.update(m.get("word_counts", {}))
    # One stammered word instance can carry several event types (e.g. block + sound repetition): count it once.
    instances = {(e["recording_id"], (e["word"] or "").lower(), int(e["start"] // 3)): e for e in evs if e["word"]}
    sound_ev = Counter(e["sound"] for e in instances.values() if e["sound"])
    word_ev = Counter((e["word"] or "").lower() for e in instances.values())
    pos_ev = Counter(e["word_position"] for e in evs if e["word_position"])
    hard_sounds = sorted(
        ({"sound": s, "events": n, "occurrences": sound_occ.get(s, 0),
          "rate": round(min(1.0, n / sound_occ[s]), 3) if sound_occ.get(s) else None}
         for s, n in sound_ev.items()),
        key=lambda x: (-(x["rate"] or 0) if x["occurrences"] >= 5 else 1, -x["events"]))[:12]
    hard_words = sorted(
        ({"word": w, "events": n, "occurrences": word_occ.get(w, 0)} for w, n in word_ev.items()),
        key=lambda x: -x["events"])[:15]
    name = (db.get_setting("user_name") or "").strip().lower()
    name_stats = None
    if name:
        name_stats = {"name": name, "events": word_ev.get(name, 0), "occurrences": word_occ.get(name, 0)}

    # Trigger map
    by_rec_events = Counter(e["recording_id"] for e in evs)
    trigger: dict = {}
    for dim in ("situation", "listener", "topic", "emotion", "kind", "language"):
        agg = defaultdict(lambda: {"recordings": 0, "events": 0, "syllables": 0, "tension": []})
        for r in recs:
            v = r.get(dim)
            if not v:
                continue
            a = agg[v]
            a["recordings"] += 1
            a["events"] += by_rec_events.get(r["id"], 0)
            a["syllables"] += syll(r)
            t = db.jget(r, "metrics_json", {}).get("tension")
            if t is not None:
                a["tension"].append(t)
        trigger[dim] = {k: {"recordings": a["recordings"], "events": a["events"],
                            "rate_per_100_syll": _rate(a["events"], a["syllables"]),
                            "avg_tension": round(float(np.mean(a["tension"])), 2) if a["tension"] else None}
                        for k, a in agg.items()}

    # Early warning signs: how the user's voice differs in the 3 s before a stammer
    pre = defaultdict(list)
    for r in recs:
        for p in db.jget(r, "metrics_json", {}).get("pre_event", []):
            for k, v in p.items():
                if isinstance(v, (int, float)):
                    pre[k].append(v)
    warning = {k: {"mean_z": round(float(np.mean(v)), 2), "n": len(v)} for k, v in pre.items() if len(v) >= 3}

    # Technique results: stammer rate while using a technique vs the user's overall rate on the same kinds
    overall_rate = _rate(total, syll_total)
    tech = defaultdict(lambda: {"events": 0, "syllables": 0, "recordings": 0})
    for r in recs:
        if r.get("technique"):
            t = tech[r["technique"]]
            t["events"] += by_rec_events.get(r["id"], 0)
            t["syllables"] += syll(r)
            t["recordings"] += 1
    no_tech = [r for r in recs if not r.get("technique")]
    ref_rate = _rate(sum(by_rec_events.get(r["id"], 0) for r in no_tech), sum(syll(r) for r in no_tech))
    technique_results = {}
    for k, t in tech.items():
        rr = _rate(t["events"], t["syllables"])
        technique_results[k] = {"recordings": t["recordings"], "rate_per_100_syll": rr,
                                "reduction_vs_no_technique": round(1 - rr / ref_rate, 3) if rr is not None and ref_rate else None}

    sessions = db.q("SELECT id, kind, created_at, technique, persona, difficulty, stopped_early, summary_json "
                    "FROM sessions ORDER BY id DESC LIMIT 10")
    for s in sessions:
        s["summary"] = db.jget(s, "summary_json")
        s.pop("summary_json", None)

    reports = db.q("SELECT * FROM self_reports ORDER BY id DESC LIMIT 30")
    avoided = Counter()
    swapped = Counter()
    for r in reports:
        avoided.update(w.strip().lower() for w in (r["avoided_words"] or "").split(",") if w.strip())
        swapped.update(w.strip().lower() for w in (r["swapped_words"] or "").split(",") if w.strip())

    return {
        "window_days": days,
        "recordings": len(recs),
        "speech_minutes": round(sum(r["speech_seconds"] or 0 for r in recs) / 60, 1),
        "syllables": syll_total,
        "events_total": total,
        "rate_per_100_syll": overall_rate,
        "stammer_pattern": pattern,
        "hard_sounds": hard_sounds,
        "hard_words": hard_words,
        "word_position": dict(pos_ev),
        "name_stats": name_stats,
        "trigger_map": trigger,
        "early_warning_signs": warning,
        "technique_results": technique_results,
        "baselines": baselines(),
        "recent_sessions": sessions,
        "self_reports": {"recent": [{k: r[k] for k in ("created_at", "kind", "mood", "tension", "avoided_words",
                                                         "swapped_words", "note")} for r in reports[:8]],
                         "avoided_words": avoided.most_common(10), "swapped_words": swapped.most_common(10)},
        "corrections": db.one("SELECT COUNT(*) n FROM clips WHERE labels_json IS NOT NULL AND source IN ('correction','confirm')")["n"],
    }


def trend(days: int = 56) -> dict:
    """Weekly series for the progress view."""
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    recs = _done_recordings(since)
    evs = _events([r["id"] for r in recs])
    ev_by_rec = defaultdict(list)
    for e in evs:
        ev_by_rec[e["recording_id"]].append(e)
    weeks: dict = defaultdict(lambda: {"syllables": 0, "events": Counter(), "tension": [], "minutes": 0.0,
                                       "sounds": Counter()})
    for r in recs:
        d = datetime.fromisoformat(r["created_at"])
        wk = (d - timedelta(days=d.weekday())).date().isoformat()
        w = weeks[wk]
        w["syllables"] += (r["syllables"] or 0) if r.get("detector_version") else 0
        w["minutes"] += (r["speech_seconds"] or 0) / 60
        for e in ev_by_rec[r["id"]]:
            w["events"][e["label"]] += 1
            if e["sound"]:
                w["sounds"][e["sound"]] += 1
        t = db.jget(r, "metrics_json", {}).get("tension")
        if t is not None:
            w["tension"].append(t)
    out = []
    for wk in sorted(weeks):
        w = weeks[wk]
        n = sum(w["events"].values())
        out.append({"week": wk, "speech_minutes": round(w["minutes"], 1), "events": n,
                    "rate_per_100_syll": _rate(n, w["syllables"]),
                    "by_label": {l: _rate(w["events"].get(l, 0), w["syllables"]) for l in LABELS},
                    "avg_tension": round(float(np.mean(w["tension"])), 2) if w["tension"] else None,
                    "top_sounds": w["sounds"].most_common(5)})
    return {"weeks": out}


def snapshot() -> dict:
    p = build()
    db.insert("profile_snapshots", {"created_at": db.now(), "profile_json": db.jdump(p)})
    return p
