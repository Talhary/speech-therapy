# Stammer Coach

Personal stammer coach built from the "Stammer Coach: Project Spec". This repo covers Phases 1–3 as a PC web app:
the analysis engine, the profile and baseline week, therapy sessions, pressure role-plays and progress.
Phase 4 (Android app) and Phase 5 (in-app calls) come later.

## Run it

1. Put your Google AI Studio key in `D:\speech\.env`: `GOOGLE_GEMINI_API_KEY=AIza...`
2. Double-click `start.bat`. The app opens at http://127.0.0.1:8000.
3. Go to **Baseline → Enrol your voice** and read the passage alone for 30–45 s.

The first start downloads the local speech models (about 1 GB) into `D:\speech\.cache`.

## Train the stammer detector (Kaggle, free GPU)

Until this is done, recordings get voice measures, transcripts and coaching, but no stammer events.

1. Go to kaggle.com → Create → New Notebook → File → Import Notebook → `training/stammer_detector_kaggle.ipynb`.
2. Sidebar: Accelerator **GPU T4** (or P100), Internet **On** (phone-verified account needed).
3. Run All (about 1–2 h). The last cells print test scores on SEP-28k-E test and FluencyBank.
4. Output tab → download `stammer_detector.zip` → unzip into `D:\speech\data\models\base\`.
5. In the app: Settings → Reload model.

## How it maps to the spec

| Spec | Where |
|---|---|
| Six-step analysis (VAD → speaker check → detector → tension → transcript → coach) | `backend/stammer/pipeline.py` |
| Silero VAD / ECAPA speaker check / WavLM detector | `vad.py`, `speaker.py`, `detector.py` |
| Voice measures (pace, pitch, loudness, pauses, breath groups) vs calm baselines | `prosody.py` |
| Whisper (local, faster-whisper `small` by default), verbatim prompt to keep disfluencies | `transcribe.py` |
| Coaching, session plans, practice material, role-play characters, reviews (Gemini `gemini-3.8-flash` with automatic fallback to 3.6 / 3.5 / 2.5-flash when busy; Claude optional) | `coach.py` |
| Profile + trigger map, hard sounds/words, early warning signs, technique results | `profile.py` |
| Weekly improvement loop (corrections, unsure-clip questions, capped self-labels, hold-out test, rollback) | `personalize.py` |
| Role-play voice: Gemini TTS (`gemini-3.8-flash-tts`, voice Tavi, style follows the difficulty level), local MMS-TTS fallback | `tts.py` |
| Web client | `backend/web/` |

## Privacy

- Other people's speech is cut out at the speaker check. It is silenced before transcription and is never stored or sent anywhere.
- Raw recordings are deleted right after analysis. A **user-voice-only** copy is kept for 3 days (Settings, can be 0)
  so you can replay moments and add missed stammers in the review. The spec says to delete right away, but then you
  couldn't correct the review.
- Only numbers, your own transcripts and tags go to the AI (Gemini). Your audio never leaves the PC; only the
  character's lines are sent to Gemini TTS to be voiced.
- 3-second clips you label are kept, because they are the training data.
