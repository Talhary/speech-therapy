"""Central configuration. Reads D:\\speech\\.env and keeps every cache on the project drive."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]  # D:\speech
load_dotenv(ROOT / ".env")

DATA_DIR = Path(os.getenv("STAMMER_DATA_DIR", ROOT / "data"))
CACHE_DIR = Path(os.getenv("STAMMER_CACHE_DIR", ROOT / ".cache"))

# Keep model downloads off the (nearly full) C: drive. Must be set before HF/torch imports.
os.environ.setdefault("HF_HOME", str(CACHE_DIR / "hf"))
os.environ.setdefault("TORCH_HOME", str(CACHE_DIR / "torch"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

DB_PATH = DATA_DIR / "stammer.db"
RECORDINGS_DIR = DATA_DIR / "recordings"
CLIPS_DIR = DATA_DIR / "clips"
TTS_DIR = DATA_DIR / "tts"
MODELS_DIR = DATA_DIR / "models"
BASE_MODEL_DIR = MODELS_DIR / "base"          # unzip the Kaggle output here
PERSONAL_DIR = MODELS_DIR / "personal"        # versions of the personal head
ENROLL_DIR = DATA_DIR / "enrollment"

for d in (DATA_DIR, RECORDINGS_DIR, CLIPS_DIR, TTS_DIR, MODELS_DIR, PERSONAL_DIR, ENROLL_DIR, CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")

GEMINI_API_KEY = os.getenv("GOOGLE_GEMINI_API_KEY", "") or os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
# Tried in order when the main model is overloaded (503/504/429) - keeps live role-plays moving.
GEMINI_FALLBACKS = [m.strip() for m in os.getenv("GEMINI_FALLBACKS", "gemini-3.6-flash,gemini-3.5-flash,gemini-2.5-flash").split(",") if m.strip()]
GEMINI_TTS_MODEL = os.getenv("GEMINI_TTS_MODEL", "gemini-3.8-flash-tts")
GEMINI_TTS_VOICE = os.getenv("GEMINI_TTS_VOICE", "Tavi")
# "gemini" | "anthropic" | "" (auto: Gemini if its key is set, else Claude)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "") or ("gemini" if GEMINI_API_KEY else "anthropic" if ANTHROPIC_API_KEY else "")

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")        # tiny|base|small|medium|large-v3
WHISPER_COMPUTE = os.getenv("WHISPER_COMPUTE", "int8")
CPU_THREADS = int(os.getenv("CPU_THREADS", str(max(1, (os.cpu_count() or 4) - 1))))

SPEAKER_THRESHOLD = float(os.getenv("SPEAKER_THRESHOLD", "0.30"))
SAMPLE_RATE = 16000
WINDOW_S = 3.0      # SEP-28k clips are 3 s
HOP_S = 1.0

KEEP_FULL_RECORDINGS = os.getenv("KEEP_FULL_RECORDINGS", "false").lower() == "true"
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))

LABELS = ["block", "prolongation", "sound_rep", "word_rep", "filler"]
