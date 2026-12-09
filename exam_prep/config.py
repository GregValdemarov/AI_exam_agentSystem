"""Project configuration and paths."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CACHE_DIR = OUTPUT_DIR / "cache"
LOG_DIR = OUTPUT_DIR / "logs"
REPORT_DIR = OUTPUT_DIR / "reports"

for _directory in (DATA_DIR, OUTPUT_DIR, CACHE_DIR, LOG_DIR, REPORT_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("EXAM_MODEL", "mistral:latest")
USE_LLM = os.getenv("EXAM_USE_LLM", "1").strip().lower() not in {"0", "false", "no"}
# Generation-heavy stages default to the reviewed bank/curated explanations so
# the demo is reproducible on CPU. Enable them to regenerate content live.
USE_LLM_QUESTIONS = os.getenv("EXAM_LLM_QUESTIONS", "0").strip().lower() in {"1", "true", "yes"}
USE_LLM_EXPLANATIONS = os.getenv("EXAM_LLM_EXPLANATIONS", "0").strip().lower() in {"1", "true", "yes"}
USE_LLM_FEEDBACK = os.getenv("EXAM_LLM_FEEDBACK", "0").strip().lower() in {"1", "true", "yes"}
USE_LLM_FINAL_SUMMARY = os.getenv("EXAM_LLM_FINAL_SUMMARY", "0").strip().lower() in {"1", "true", "yes"}
LLM_TEMPERATURE = float(os.getenv("EXAM_LLM_TEMPERATURE", "0.15"))
LLM_NUM_CTX = int(os.getenv("EXAM_LLM_NUM_CTX", "2048"))
LLM_NUM_THREAD = int(os.getenv("EXAM_LLM_NUM_THREAD", "0")) or None

MAX_ATTEMPTS_PER_TOPIC = 2
MAX_STEPS = 90
MAX_REPLANS = 2
FINAL_TICKET_SIZE = 5
TICKET_VARIANTS = 3
TICKET_QUESTIONS = 5


def project_path(*parts: str) -> Path:
    return PROJECT_ROOT.joinpath(*parts)
