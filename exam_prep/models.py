"""Typed state and domain models for the exam-preparation MAS."""
from __future__ import annotations

import operator
from datetime import datetime, timezone
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field, field_validator

Difficulty = Literal["basic", "medium", "advanced"]
StudentLevel = Literal["weak", "medium", "strong"]
TopicStatus = Literal["passed", "needs_review", "skipped"]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Topic(BaseModel):
    id: str
    name: str
    summary: str = ""
    base_difficulty: int = Field(3, ge=1, le=5)
    base_importance: int = Field(3, ge=1, le=5)
    lecture: str = ""


class PlanItem(BaseModel):
    topic_id: str
    topic: str
    difficulty: int = Field(3, ge=1, le=5)
    importance: int = Field(3, ge=1, le=5)
    hours: float = Field(1.0, ge=0.0)
    priority: float = Field(0.0, ge=0.0)
    rationale: str = ""
    kind: Literal["study", "review"] = "study"
    status: Literal["planned", "in_progress", "done", "needs_review"] = "planned"


class Plan(BaseModel):
    version: int = 1
    total_hours: float = 0.0
    study_hours: float = 0.0
    review_hours: float = 0.0
    items: list[PlanItem] = Field(default_factory=list)
    replanned: bool = False
    reason: str = ""
    created_by: str = "Planner"


class Question(BaseModel):
    id: str
    topic_id: str
    difficulty: Difficulty
    text: str
    answer_key: str
    keywords: list[str] = Field(default_factory=list)
    source: str = "curated"
    rag_matches: list[dict[str, Any]] = Field(default_factory=list)

    @field_validator("difficulty", mode="before")
    @classmethod
    def normalize_difficulty(cls, value: str) -> str:
        aliases = {
            "базовый": "basic",
            "easy": "basic",
            "средний": "medium",
            "intermediate": "medium",
            "продвинутый": "advanced",
            "hard": "advanced",
        }
        return aliases.get(str(value).strip().lower(), str(value).strip().lower())


class Explanation(BaseModel):
    topic_id: str
    topic: str
    question: str
    simple: str
    example: str = ""
    analogy: str = ""
    mnemonic: str = ""
    pitfall: str = ""
    source: str = "fallback"


class Attempt(BaseModel):
    attempt_no: int
    question_id: str
    question: str
    difficulty: Difficulty
    answer: str
    score: float = Field(ge=0.0, le=10.0)
    feedback: str = ""
    keywords_hit: list[str] = Field(default_factory=list)
    keywords_missing: list[str] = Field(default_factory=list)
    llm_feedback: str = ""


class TopicResult(BaseModel):
    topic_id: str
    topic: str
    attempts: list[Attempt] = Field(default_factory=list)
    best_score: float = 0.0
    status: TopicStatus = "needs_review"
    explanations: list[Explanation] = Field(default_factory=list)
    needs_review: bool = True
    skipped: bool = False


class Ticket(BaseModel):
    id: str
    title: str
    questions: list[Question] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)
    variant: int = 1


class FinalExamResult(BaseModel):
    ticket: Ticket | None = None
    answers: list[str] = Field(default_factory=list)
    scores: list[float] = Field(default_factory=list)
    average: float = 0.0
    grade: str = "не оценено"
    feedback: str = ""
    topic_scores: dict[str, float] = Field(default_factory=dict)


class StudentProfile(BaseModel):
    level: StudentLevel
    name: str
    description: str
    target_score: float = 5.0


class Event(BaseModel):
    ts: str = Field(default_factory=utc_now)
    step: int = 0
    agent: str
    action: str
    topic: str = ""
    details: dict[str, Any] = Field(default_factory=dict)
    next_node: str = ""
    latency_ms: int = 0

    def compact(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class ExamState(TypedDict, total=False):
    """LangGraph state.

    The state is intentionally explicit: every field used by a node is listed
    here and all nested payloads have Pydantic schemas above. ``events`` is an
    append-only channel, which makes the graph trace auditable even after a
    feedback cycle.
    """

    run_id: str
    started_at: str
    mode: Literal["simulation", "human"]
    student: dict[str, Any]
    topics: list[dict[str, Any]]
    days_until_exam: int
    hours_per_day: float
    plan: dict[str, Any]
    plan_version: int
    replan_count: int
    current_topic_index: int
    current_topic_id: str
    attempts_on_topic: int
    max_attempts: int
    question_bank: dict[str, list[dict[str, Any]]]
    used_question_ids: list[str]
    current_question: dict[str, Any]
    current_answer: str
    current_attempt_no: int
    last_score: float
    last_feedback: str
    explanations: list[dict[str, Any]]
    topic_results: list[dict[str, Any]]
    failed_streak: int
    failed_streak_topics: list[str]
    total_steps: int
    max_steps: int
    phase: str
    events: Annotated[list[dict[str, Any]], operator.add]
    final_ticket: dict[str, Any]
    final_answers: list[str]
    final_result: dict[str, Any]
    tickets: list[dict[str, Any]]
    report: dict[str, Any]
    llm_calls: int
    llm_cache_hits: int
    llm_fallbacks: int
    status: Literal["running", "finished", "failed", "step_limit"]
    error: str
    summary: str
