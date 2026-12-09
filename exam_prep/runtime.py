"""Runtime factory: load data, tools, Ollama and a student profile."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

from .agents import AgentRuntime, run_single_agent
from .config import (
    CACHE_DIR,
    DATA_DIR,
    OUTPUT_DIR,
    OLLAMA_MODEL,
    USE_LLM,
    USE_LLM_EXPLANATIONS,
    USE_LLM_FEEDBACK,
    USE_LLM_FINAL_SUMMARY,
    USE_LLM_QUESTIONS,
)
from .graph import run_exam
from .llm import LLMService
from .models import StudentProfile, Topic
from .tools import FileStore, PastExamRAG


def ensure_deps_on_path() -> Path:
    """Allow ``python -m exam_prep.cli`` without activating a virtualenv."""
    workspace = Path(__file__).resolve().parents[2]
    deps = workspace / ".deps"
    if deps.exists() and str(deps) not in sys.path:
        sys.path.insert(0, str(deps))
    return deps


def _read_json(name: str) -> Any:
    with (DATA_DIR / name).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_topics() -> list[Topic]:
    return [Topic.model_validate(item) for item in _read_json("topics.json")]


def load_student(level: str) -> StudentProfile:
    profiles = _read_json("student_profiles.json")
    if level not in profiles:
        raise ValueError(f"Unknown student level {level!r}; choose from {sorted(profiles)}")
    return StudentProfile.model_validate(profiles[level])


def load_curated_questions() -> dict[str, list[dict[str, Any]]]:
    return _read_json("curated_questions.json")


def load_explanations() -> dict[str, dict[str, Any]]:
    return _read_json("explanations.json")


def load_past_exams() -> list[dict[str, Any]]:
    return _read_json("past_exams.json")


def build_runtime(
    level: str = "medium",
    model: str = OLLAMA_MODEL,
    use_llm: bool = USE_LLM,
    answer_fn: Callable[[dict[str, Any]], str] | None = None,
    use_llm_questions: bool = USE_LLM_QUESTIONS,
    use_llm_explanations: bool = USE_LLM_EXPLANATIONS,
    use_llm_feedback: bool = USE_LLM_FEEDBACK,
    use_llm_final_summary: bool = USE_LLM_FINAL_SUMMARY,
) -> AgentRuntime:
    ensure_deps_on_path()
    topics = load_topics()
    student = load_student(level)
    store = FileStore(OUTPUT_DIR)
    llm = LLMService(model=model, enabled=use_llm, cache_path=CACHE_DIR / "llm_cache.json")
    rag = PastExamRAG(load_past_exams())
    return AgentRuntime(
        llm=llm,
        store=store,
        rag=rag,
        topics=topics,
        student=student,
        curated=load_curated_questions(),
        explanations=load_explanations(),
        answer_fn=answer_fn,
        use_llm_questions=use_llm_questions,
        use_llm_explanations=use_llm_explanations,
        use_llm_feedback=use_llm_feedback,
        use_llm_final_summary=use_llm_final_summary,
    )


def run_scenario(
    level: str = "medium",
    days_until_exam: int = 5,
    hours_per_day: float = 2.0,
    mode: str = "simulation",
    model: str = OLLAMA_MODEL,
    use_llm: bool = USE_LLM,
    answer_fn: Callable[[dict[str, Any]], str] | None = None,
    use_llm_questions: bool = USE_LLM_QUESTIONS,
    use_llm_explanations: bool = USE_LLM_EXPLANATIONS,
    use_llm_feedback: bool = USE_LLM_FEEDBACK,
    use_llm_final_summary: bool = USE_LLM_FINAL_SUMMARY,
) -> dict[str, Any]:
    runtime = build_runtime(
        level=level,
        model=model,
        use_llm=use_llm,
        answer_fn=answer_fn,
        use_llm_questions=use_llm_questions,
        use_llm_explanations=use_llm_explanations,
        use_llm_feedback=use_llm_feedback,
        use_llm_final_summary=use_llm_final_summary,
    )
    return run_exam(runtime, days_until_exam=days_until_exam, hours_per_day=hours_per_day, mode=mode, answer_fn=answer_fn)


def run_baseline(
    level: str = "medium",
    days_until_exam: int = 5,
    hours_per_day: float = 2.0,
    model: str = OLLAMA_MODEL,
    use_llm: bool = USE_LLM,
) -> dict[str, Any]:
    runtime = build_runtime(level=level, model=model, use_llm=use_llm)
    return run_single_agent(runtime, days_until_exam=days_until_exam, hours_per_day=hours_per_day)
