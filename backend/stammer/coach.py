"""Step 6 - coach. The LLM writes feedback, plans sessions, writes practice material and plays role-play partners.

Provider: Gemini (GOOGLE_GEMINI_API_KEY) by default, Claude (ANTHROPIC_API_KEY) as the alternative.
Only numbers, transcripts of the user's own speech and tags are sent. Raw audio never leaves the machine.
"""
from __future__ import annotations

import json
import logging
import threading
import time

from . import db
from .config import (ANTHROPIC_API_KEY, CLAUDE_MODEL, GEMINI_API_KEY, GEMINI_FALLBACKS, GEMINI_MODEL,
                     LLM_PROVIDER)

log = logging.getLogger("stammer.coach")
_clients: dict = {}
_lock = threading.Lock()
_model_health: dict[str, float] = {}   # model -> time it last failed with overload; skipped for a while


class CoachUnavailable(RuntimeError):
    pass


def available() -> bool:
    return LLM_PROVIDER in ("gemini", "anthropic")


def provider_info() -> dict:
    if LLM_PROVIDER == "gemini":
        return {"provider": "gemini", "model": GEMINI_MODEL, "fallbacks": GEMINI_FALLBACKS}
    if LLM_PROVIDER == "anthropic":
        return {"provider": "anthropic", "model": CLAUDE_MODEL}
    return {"provider": None, "model": None}


def _gemini(timeout_ms: int):
    from google import genai
    from google.genai import types
    key = ("gemini", timeout_ms)
    with _lock:
        if key not in _clients:
            _clients[key] = genai.Client(api_key=GEMINI_API_KEY, http_options=types.HttpOptions(
                api_version="v1beta", timeout=timeout_ms, retry_options=types.HttpRetryOptions(attempts=1)))
        return _clients[key]


def _anthropic():
    import anthropic
    with _lock:
        if "anthropic" not in _clients:
            _clients["anthropic"] = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY, max_retries=3)
        return _clients["anthropic"]


GEMINI_THINKING = {"low": "low", "medium": "medium", "high": "high"}


def _call_gemini(system: str, msgs: list, schema: dict, effort: str, max_tokens: int, fast: bool) -> dict:
    from google.genai import errors, types
    contents = [types.Content(role="model" if m["role"] == "assistant" else "user",
                              parts=[types.Part(text=m["content"])]) for m in msgs]
    cfg = types.GenerateContentConfig(
        system_instruction=system, max_output_tokens=max(max_tokens, 8192),
        response_mime_type="application/json", response_json_schema=schema,
        thinking_config=types.ThinkingConfig(thinking_level=GEMINI_THINKING.get(effort, "medium")))
    # Live role-play turns get a short per-model timeout so an overloaded model is skipped quickly.
    client = _gemini(12000 if fast else 40000)
    models = [GEMINI_MODEL, *GEMINI_FALLBACKS]
    recent_fail = [m for m in models if time.time() - _model_health.get(m, 0) < 300]
    models = [m for m in models if m not in recent_fail] + recent_fail  # healthy models first
    last = None
    # Non-live calls get a second pass after a short wait: free-tier quotas (429) refill within seconds.
    attempts = models if fast else models + ["__wait__"] + models
    for model in attempts:
        if model == "__wait__":
            time.sleep(8)
            continue
        try:
            r = client.models.generate_content(model=model, contents=contents, config=cfg)
        except errors.APIError as e:
            code = getattr(e, "code", None)
            if code in (401, 403) or (code == 400 and "API key" in str(e)):
                raise CoachUnavailable("Gemini API key was rejected; check GOOGLE_GEMINI_API_KEY.") from e
            if code in (429, 500, 502, 503, 504):
                log.warning("gemini %s unavailable (%s), trying next model", model, code)
                _model_health[model] = time.time()
                last = e
                continue
            raise CoachUnavailable(f"Gemini error: {str(e)[:200]}") from e
        except Exception as e:  # network timeouts surface as httpx errors
            log.warning("gemini %s failed (%s), trying next model", model, type(e).__name__)
            _model_health[model] = time.time()
            last = e
            continue
        cand = (r.candidates or [None])[0]
        reason = str(getattr(cand, "finish_reason", "") or "")
        if not r.text:
            if "SAFETY" in reason or "PROHIBITED" in reason:
                raise CoachUnavailable("Gemini declined this request.")
            last = RuntimeError(f"empty response ({reason})")
            continue
        if "MAX_TOKENS" in reason:
            raise CoachUnavailable("Gemini's answer was cut off (max tokens).")
        _model_health.pop(model, None)
        return json.loads(r.text)
    raise CoachUnavailable(f"All Gemini models are busy right now ({type(last).__name__}). Try again in a minute.")


def _call_anthropic(system: str, msgs: list, schema: dict, effort: str, max_tokens: int) -> dict:
    import anthropic
    try:
        resp = _anthropic().beta.messages.create(
            model=CLAUDE_MODEL, max_tokens=max_tokens,
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=msgs,
            output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
        )
    except anthropic.AuthenticationError as e:
        raise CoachUnavailable("Anthropic API key was rejected; check ANTHROPIC_API_KEY.") from e
    except anthropic.RateLimitError as e:
        raise CoachUnavailable("Anthropic rate limit reached; try again in a minute.") from e
    except anthropic.APIConnectionError as e:
        raise CoachUnavailable("Could not reach the Anthropic API (network).") from e
    if resp.stop_reason == "refusal":
        raise CoachUnavailable("Claude declined this request.")
    if resp.stop_reason == "max_tokens":
        raise CoachUnavailable("Claude's answer was cut off (max_tokens).")
    return json.loads("".join(b.text for b in resp.content if b.type == "text"))


COACH_SYSTEM = """You are the coach inside Stammer Coach, a personal app used by one person who stammers.

Who the user is:
- Their stammer is driven mostly by pressure and emotion, not by the mechanics of speaking. Speech is easier when \
calm and breaks down under uncomfortable questions, anger or strong feeling.
- They speak Urdu and Pothwari day to day and are comfortable in English.

How you coach:
- Personal, never generic. Every point must come from the data you are given: this recording's events, tension \
measures and transcript, and the user's profile and history. Quote numbers and compare with their history \
("blocks on m-words are down from 9 to 4 in two weeks").
- Calm and specific. Describe what happened and what to try. Never use the words failure, failed, bad, wrong, \
poor or worse about the user's speech. A rough day gets a review, not a score.
- Train two things together: speech techniques (easy onset, light contact, pacing, pausing, pull-outs, \
cancellations) and staying in control when pressure arrives (pausing before answering, phrases that buy time, \
breathing resets, what to do when anger starts).
- Give at most two things to try next, each concrete enough to do in the next conversation.
- The goal is easier, more confident speech and less fear of stammering, not zero stammering. You are not a \
replacement for a speech therapist or CBT therapist; when emotional strain is clearly high, gently suggest one.
- Detection is automatic and can be mistaken. If something looks off, say so and invite the user to correct it in \
the review.
- If the stammer detector is not installed, events will be missing: base feedback on tension measures, pauses, \
transcript and self-reports, and do not invent stammer counts.
- Write in the language requested in the input (English, or Urdu in Urdu script)."""


def _language() -> str:
    return db.get_setting("feedback_language", "en")


def _call(task: str, payload: dict, schema: dict, effort: str = "medium", max_tokens: int = 16000,
          system: str = COACH_SYSTEM, messages: list | None = None, fast: bool = False) -> dict:
    if not available():
        raise CoachUnavailable("No AI key set: add GOOGLE_GEMINI_API_KEY (or ANTHROPIC_API_KEY) to D:\\speech\\.env")
    user = f"Task: {task}\n\nInput (JSON):\n{json.dumps(payload, ensure_ascii=False, default=str)}"
    msgs = (messages or []) + [{"role": "user", "content": user}]
    if LLM_PROVIDER == "gemini":
        return _call_gemini(system, msgs, schema, effort, max_tokens, fast)
    return _call_anthropic(system, msgs, schema, effort, max_tokens)


def _obj(props: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": props, "required": required or list(props), "additionalProperties": False}


STR = {"type": "string"}
STRS = {"type": "array", "items": STR}

FEEDBACK_SCHEMA = _obj({
    "headline": STR,
    "what_happened": STR,
    "likely_trigger": STR,
    "try_next": STRS,
    "history_note": STR,
    "calm_note": STR,
})


def recording_feedback(rec: dict, analysis: dict, profile: dict) -> dict:
    return _call(
        "Write feedback on this one recording. 'what_happened': 2-4 sentences on the events, where they landed and "
        "how tension moved. 'likely_trigger': your best reading of the trigger from tags, tension and history (say "
        "if unclear). 'try_next': one or two concrete things. 'history_note': one sentence comparing with the "
        "profile. 'calm_note': one short supportive sentence; if the session was hard, offer a breathing reset or an "
        "easy exercise instead of a judgement.",
        {"language": _language(), "recording": rec, "analysis": analysis, "profile": profile},
        FEEDBACK_SCHEMA)


ITEM_SCHEMA = _obj({"feedback": STR, "technique_used_well": {"type": "boolean"}, "tip": STR})


def therapy_item_feedback(technique: str, item: str, analysis: dict, profile: dict) -> dict:
    return _call(
        f"The user just practised the technique '{technique}' on this item. Give 1-2 sentences of specific "
        "feedback from the events and voice measures, whether the technique looked used well (judge from pace, "
        "pauses and events; say if it is unclear), and one short tip for the next attempt.",
        {"language": _language(), "item": item, "analysis": analysis, "profile_summary": _brief(profile)},
        ITEM_SCHEMA, effort="low", max_tokens=4000)


SESSION_SCHEMA = _obj({
    "technique": {"type": "string", "enum": ["easy_onset", "light_contact", "pacing", "pausing", "pull_out",
                                             "cancellation", "breathing_reset"]},
    "title": STR,
    "why": STR,
    "explanation": STR,
    "exercises": {"type": "array", "items": _obj({
        "title": STR, "instruction": STR, "items": STRS, "minutes": {"type": "integer"}})},
    "closing": STR,
})


def plan_therapy_session(profile: dict, language: str) -> dict:
    return _call(
        "Plan today's 10-15 minute guided technique session. Pick ONE technique using the profile: technique "
        "results (what has helped this user), hard sounds and words, recent sessions and self-reports. Prefer "
        "building on recent sessions over jumping around. 'explanation' teaches the technique in plain words. "
        "Give 3-4 exercises that step up gradually: single words starting with the user's hard sounds, then phrases, "
        "then sentences, then a short answer to a mildly pressured question. Each exercise has 4-6 items the user "
        f"will say aloud. Practice items must be in {'Urdu (Urdu script)' if language == 'ur' else 'English'}. "
        "'why' says in one sentence why this technique today, from the data.",
        {"language": _language(), "practice_language": language, "profile": profile}, SESSION_SCHEMA)


MATERIAL_SCHEMA = _obj({"title": STR, "text": STR, "focus_sounds": STRS, "note": STR})


def practice_material(kind: str, language: str, profile: dict, topic: str | None) -> dict:
    task = {
        "reading": "Write a reading passage of about 150-200 words, natural and interesting, loaded with the user's "
                   "hard sounds and words (especially at word starts).",
        "speech": "Write a speech prompt: a topic and 3-4 bullet points the user can speak about for 2 minutes, "
                  "chosen so the natural answer uses their hard sounds and words. Put the bullets in 'text'.",
        "free_talk": "Write an open question that invites 2-3 minutes of free talking about everyday life, "
                     "with a couple of follow-up angles. Put them in 'text'.",
    }[kind]
    return _call(task + f" Language: {'Urdu in Urdu script' if language == 'ur' else 'English'}."
                 + (f" Topic wanted by the user: {topic}." if topic else "")
                 + " 'note' tells the user in one sentence which sounds were packed in and why.",
                 {"language": _language(), "profile": _brief(profile)}, MATERIAL_SCHEMA, max_tokens=6000)


# ---------- Role-plays ----------

PERSONAS = {
    "interviewer": "a job interviewer",
    "boss": "the user's manager asking about a delayed task",
    "relative": "an older relative who keeps asking personal questions (marriage, job, money)",
    "shopkeeper": "a busy shopkeeper or customer-service agent",
    "phone_caller": "a caller on the phone (bank, delivery, or office) who needs details quickly",
    "argument": "someone the user disagrees with, who pushes back and gets heated",
    "stranger": "a stranger asking for directions or making small talk",
}

LADDER = {
    1: "Friendly and patient. Simple questions. Never interrupts.",
    2: "Polite but a little brisk. Asks a mildly uncomfortable question once or twice.",
    3: "Impatient. Asks uncomfortable questions, asks the user to repeat or clarify, occasionally finishes their "
       "sentence.",
    4: "Pushes back, interrupts sometimes, shows irritation, asks pointed personal questions.",
    5: "Confrontational and fast. Interrupts, challenges answers, raises the emotional temperature (but never "
       "abusive, never mocks the stammer).",
}

ROLEPLAY_SYSTEM = """You play a character in a spoken pressure-practice role-play inside Stammer Coach, an app that \
helps one person who stammers practise staying in control under pressure. You are speaking out loud, so reply as \
the character would talk: short spoken sentences, no stage directions, no emojis, no lists.

Hard rules:
- Never mock, imitate or comment on the stammer. Pressure comes from the situation (questions, impatience, \
disagreement), never from how the user speaks.
- Stay at the difficulty level you are given. The user controls the level and can stop at any moment.
- Keep each reply under 45 words so the conversation moves.
- If the user says they want to stop, or sounds distressed, step out of character kindly.

You also return a private 'coach_hint' for the user's screen (never spoken): empty unless the latest turn showed \
rising tension or stammers, in which case give one short calm-toolkit cue (pause before answering, a phrase that \
buys time, a breathing reset, easy onset on the first word)."""

ROLEPLAY_SCHEMA = _obj({"reply": STR, "coach_hint": STR, "end_scene": {"type": "boolean"}})


def roleplay_turn(session: dict, history: list[dict], last_turn: dict | None) -> dict:
    lang = session["language"]
    scene = {
        "character": PERSONAS.get(session["persona"], session["persona"]),
        "difficulty_level": session["difficulty"],
        "difficulty_behaviour": LADDER[int(session["difficulty"])],
        "language": "Urdu (Urdu script, conversational)" if lang == "ur" else "English",
        "scenario_notes": db.jget(session, "plan_json", {}).get("scenario", ""),
        "conversation_so_far": history,
        "latest_user_turn_analysis": last_turn,
    }
    task = ("Open the scene with your first line." if not history else
            "Reply to the user's latest line as the character. Set end_scene true only if the scene has reached a "
            "natural end (about 8-12 exchanges).")
    return _call(task, scene, ROLEPLAY_SCHEMA, effort="low", max_tokens=3000, system=ROLEPLAY_SYSTEM, fast=True)


ROLEPLAY_REVIEW_SCHEMA = _obj({
    "headline": STR, "what_went_well": STRS, "hard_moments": STRS,
    "calm_toolkit": STR, "try_next": STRS, "suggest_level": {"type": "integer"},
})


def roleplay_review(session: dict, turns: list[dict], profile: dict) -> dict:
    return _call(
        "Review this pressure role-play. Look at where tension rose and stammers happened relative to the "
        "character's lines (questions, interruptions, push-back). 'hard_moments' names the specific lines that "
        "raised pressure and what happened in the user's voice. 'calm_toolkit' says which calm tools would have "
        "helped at those moments. 'suggest_level' recommends the next difficulty (1-5); it is only a suggestion - "
        "the user chooses. If the session was stopped early or was rough, lead with a breathing reset and an easy "
        "next step, not a verdict.",
        {"language": _language(), "session": {k: session[k] for k in ("persona", "difficulty", "language",
                                                                      "stopped_early")},
         "turns": turns, "profile": _brief(profile)}, ROLEPLAY_REVIEW_SCHEMA)


SESSION_REVIEW_SCHEMA = _obj({"headline": STR, "summary": STR, "technique_effect": STR, "next_session": STR})


def therapy_review(session: dict, items: list[dict], profile: dict) -> dict:
    return _call(
        "Summarise this technique session: how the technique went across the items (use events per item and "
        "pace/pauses), whether it reduced stammering compared with the user's usual rate, and what the next "
        "session should focus on.",
        {"language": _language(), "plan": db.jget(session, "plan_json"), "items": items, "profile": _brief(profile)},
        SESSION_REVIEW_SCHEMA)


DAY_SCHEMA = _obj({"headline": STR, "summary": STR, "moments": STRS, "patterns": STR, "try_tomorrow": STRS})


def day_review(recordings: list[dict], reports: list[dict], profile: dict) -> dict:
    return _call(
        "Write the evening review of today: what happened across today's recordings and conversations, which "
        "situations were hardest (from tags and tension), any pattern compared with the profile, and one or two "
        "things to try tomorrow. No score.",
        {"language": _language(), "recordings": recordings, "self_reports": reports, "profile": profile}, DAY_SCHEMA)


EXPORT_SCHEMA = _obj({"overview": STR, "patterns": STR, "triggers": STR, "techniques": STR, "emotional_side": STR,
                      "questions_for_therapist": STRS})


def therapist_summary(profile: dict, trend: dict) -> dict:
    return _call(
        "Write a progress summary the user can share with a speech therapist or CBT therapist. Neutral clinical "
        "tone, plain language, numbers from the data, clearly stating that detections are automatic estimates. "
        "Cover the stammer pattern, hard sounds/words, trigger map, technique results and trends, and the emotional "
        "side from self-reports. End with questions the user may want to ask the therapist. Write in English.",
        {"profile": profile, "trend": trend}, EXPORT_SCHEMA)


def _brief(profile: dict) -> dict:
    keep = ("rate_per_100_syll", "stammer_pattern", "hard_sounds", "hard_words", "early_warning_signs",
            "technique_results", "baselines", "name_stats")
    return {k: profile.get(k) for k in keep}
