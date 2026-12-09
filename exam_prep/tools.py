"""Tools used by the agents: file store, Qdrant RAG, rubric grader, tickets."""
from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from .config import FINAL_TICKET_SIZE, TICKET_QUESTIONS, TICKET_VARIANTS
from .models import Question, Ticket, Topic, utc_now


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").lower().replace("ё", "е")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


class FileStore:
    """Small filesystem tool used by every agent for durable artifacts."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def read_json(self, relative: str, default: Any = None) -> Any:
        path = self.root / relative
        if not path.exists():
            return default
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def write_json(self, relative: str, payload: Any) -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        return path

    def append_jsonl(self, relative: str, payload: dict[str, Any]) -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        return path

    def write_text(self, relative: str, text: str) -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path


class HashEmbedding:
    """Deterministic, dependency-free dense embedding.

    This is intentionally simple: character n-grams plus tokens are hashed into
    a fixed-size vector. It is not a replacement for a neural encoder, but it
    gives Qdrant a real vector index and works fully offline alongside Ollama.
    """

    def __init__(self, dimensions: int = 256):
        self.dimensions = dimensions

    def _features(self, text: str) -> list[str]:
        normalized = normalize_text(text)
        tokens = re.findall(r"[a-zа-я0-9_+*().]+", normalized)
        features: list[str] = []
        for token in tokens:
            features.append(f"w:{token}")
            padded = f"#{token}#"
            for index in range(max(1, len(padded) - 2)):
                features.append(f"c:{padded[index:index + 3]}")
        return features

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for feature in self._features(text):
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[bucket] += sign
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


class PastExamRAG:
    """Qdrant-backed retrieval tool for similar questions from past exams."""

    def __init__(self, past_exams: list[dict[str, Any]], collection: str = "past_exams"):
        self.embedding = HashEmbedding()
        self.client = QdrantClient(":memory:")
        self.collection = collection
        self.client.create_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=self.embedding.dimensions, distance=Distance.COSINE),
        )
        points = [
            PointStruct(
                id=index,
                vector=self.embedding.embed(item["text"] + " " + item.get("answer_key", "")),
                payload=item,
            )
            for index, item in enumerate(past_exams)
        ]
        if points:
            self.client.upsert(collection_name=collection, points=points)

    @property
    def size(self) -> int:
        return int(self.client.count(self.collection, exact=True).count)

    def search(self, query: str, topic_id: str | None = None, limit: int = 2) -> list[dict[str, Any]]:
        response = self.client.query_points(
            collection_name=self.collection,
            query=self.embedding.embed(query),
            limit=max(limit * 4, 8),
            with_payload=True,
        )
        results: list[dict[str, Any]] = []
        for point in response.points:
            payload = dict(point.payload or {})
            if topic_id and payload.get("topic_id") != topic_id:
                continue
            payload["score"] = round(float(point.score), 4)
            results.append(payload)
            if len(results) >= limit:
                break
        return results


@dataclass
class GradeResult:
    score: float
    keywords_hit: list[str]
    keywords_missing: list[str]
    coverage: float
    details: dict[str, float]


class RubricGrader:
    """Explainable 0-10 rubric used by Examiner.

    A local LLM is used for natural-language feedback, while the numeric score
    stays deterministic. This makes scenarios reproducible and prevents a small
    7B model from drifting between runs.
    """

    def __init__(self, max_keywords: int = 4):
        self.max_keywords = max_keywords

    def grade(self, answer: str, question: Question) -> GradeResult:
        normalized_answer = normalize_text(answer)
        keywords = [keyword for keyword in question.keywords if normalize_text(keyword)]
        matched = [keyword for keyword in keywords if normalize_text(keyword) in normalized_answer]
        denominator = min(self.max_keywords, max(1, len(keywords)))
        coverage = min(1.0, len(matched) / denominator)
        length_score = min(1.0, len(normalized_answer) / 220.0)
        structural_markers = ("потому", "например", "если", "следовательно", "но", "зависит")
        structure = min(1.0, sum(marker in normalized_answer for marker in structural_markers) / 3.0)
        penalty = 0.0
        if any(marker in normalized_answer for marker in ("не знаю", "не помню", "не уверен", "не могу")):
            # Explicit "I cannot answer" must not be rescued by one accidental
            # keyword match; this is what distinguishes the weak persona.
            penalty = 1.2
        elif "сложно" in normalized_answer and coverage < 0.5:
            penalty = 0.8
        raw = 6.4 * coverage + 2.1 * length_score + 1.5 * structure - penalty
        score = round(max(0.0, min(10.0, raw)), 1)
        missing = [keyword for keyword in keywords if keyword not in matched]
        return GradeResult(
            score=score,
            keywords_hit=matched,
            keywords_missing=missing,
            coverage=round(coverage, 2),
            details={
                "coverage": round(coverage, 2),
                "length": round(length_score, 2),
                "structure": round(structure, 2),
                "penalty": penalty,
            },
        )


class TicketGenerator:
    """Builds final tickets and lecture-topic variants from the question bank."""

    DIFFICULTY_ORDER = ("basic", "medium", "advanced")

    def _question_for(self, bank: dict[str, list[dict[str, Any]]], topic_id: str, difficulty: str) -> dict[str, Any] | None:
        candidates = bank.get(topic_id, [])
        for question in candidates:
            if question.get("difficulty") == difficulty:
                return question
        return candidates[0] if candidates else None

    def final_ticket(self, bank: dict[str, list[dict[str, Any]]], topics: list[Topic]) -> Ticket:
        questions: list[dict[str, Any]] = []
        for index, topic in enumerate(topics[:FINAL_TICKET_SIZE]):
            difficulty = self.DIFFICULTY_ORDER[index % len(self.DIFFICULTY_ORDER)]
            question = self._question_for(bank, topic.id, difficulty)
            if question:
                questions.append(question)
        return Ticket(
            id="final-ticket",
            title="Итоговый экзаменационный билет",
            questions=[Question(**question) for question in questions],
            topics=[question["topic_id"] for question in questions],
            variant=0,
        )

    def variants(
        self,
        bank: dict[str, list[dict[str, Any]]],
        topics: list[Topic],
        count: int = TICKET_VARIANTS,
        questions_per_ticket: int = TICKET_QUESTIONS,
    ) -> list[Ticket]:
        tickets: list[Ticket] = []
        selected_topics = topics[:questions_per_ticket]
        for variant in range(count):
            questions: list[dict[str, Any]] = []
            for index, topic in enumerate(selected_topics):
                difficulty = self.DIFFICULTY_ORDER[(index + variant) % len(self.DIFFICULTY_ORDER)]
                question = self._question_for(bank, topic.id, difficulty)
                if question:
                    questions.append(question)
            tickets.append(
                Ticket(
                    id=f"variant-{variant + 1}",
                    title=f"Вариант билета №{variant + 1}",
                    questions=[Question(**question) for question in questions],
                    topics=[question["topic_id"] for question in questions],
                    variant=variant + 1,
                )
            )
        return tickets


def format_ticket(ticket: Ticket, topic_names: dict[str, str] | None = None) -> str:
    topic_names = topic_names or {}
    lines = [f"### {ticket.title}", ""]
    for number, question in enumerate(ticket.questions, start=1):
        topic = topic_names.get(question.topic_id, question.topic_id)
        lines.append(f"{number}. [{topic}; {question.difficulty}] {question.text}")
    return "\n".join(lines)


def plan_to_rows(plan: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in plan.get("items", []):
        rows.append(
            {
                "Тема": item["topic"],
                "Тип": item.get("kind", "study"),
                "Сложность": item.get("difficulty"),
                "Важность": item.get("importance"),
                "Часы": item.get("hours"),
                "Приоритет": round(float(item.get("priority", 0)), 2),
            }
        )
    return rows


def write_markdown_report(path: Path, state: dict[str, Any]) -> Path:
    """Filesystem tool: serialise a readable report next to the JSON artifacts."""
    plan = state.get("plan", {})
    student = state.get("student", {})
    lines = [
        f"# Отчёт о подготовке: {student.get('name', 'студент')}",
        "",
        f"- Уровень: **{student.get('level', 'unknown')}**",
        f"- Дней до экзамена: **{state.get('days_until_exam')}**, часов в день: **{state.get('hours_per_day')}**",
        f"- Версия плана: **{plan.get('version')}**, всего часов: **{plan.get('total_hours')}** "
        f"(повторение: **{plan.get('review_hours')}**)",
        f"- LLM-вызовов: **{state.get('llm_calls', 0)}**, кэш-попаданий: **{state.get('llm_cache_hits', 0)}**",
        f"- Причина плана: {plan.get('reason', '—')}",
        "",
        "## План",
        "",
        "| Тема | Тип | Сложность | Важность | Часы |",
        "|---|---|---:|---:|---:|",
    ]
    for item in plan.get("items", []):
        lines.append(
            f"| {item.get('topic')} | {item.get('kind')} | {item.get('difficulty')} | "
            f"{item.get('importance')} | {item.get('hours')} |"
        )
    lines.extend(["", "## Результаты по темам", "", "| Тема | Попытки | Лучший балл | Статус |", "|---|---:|---:|---|"])
    for result in state.get("topic_results", []):
        lines.append(
            f"| {result.get('topic')} | {len(result.get('attempts', []))} | "
            f"{result.get('best_score')} | {result.get('status')} |"
        )
    lines.extend(["", "## Объяснения Explainer", ""])
    for explanation in state.get("explanations", []):
        lines.append(f"### {explanation.get('topic')}")
        lines.append(explanation.get("simple", ""))
        lines.append("")
        if explanation.get("example"):
            lines.append("**Пример:**")
            lines.append("```python")
            lines.append(explanation["example"])
            lines.append("```")
        if explanation.get("mnemonic"):
            lines.append(f"**Мнемоника:** {explanation['mnemonic']}")
        lines.append("")
    final = state.get("final_result", {})
    ticket_data = state.get("final_ticket", {})
    lines.extend(["## Итоговый экзамен", ""])
    if ticket_data:
        lines.extend([f"### {ticket_data.get('title', 'Билет')}", ""])
        for index, question in enumerate(ticket_data.get("questions", []), start=1):
            lines.append(
                f"{index}. **{question.get('topic_id')} / {question.get('difficulty')}**: "
                f"{question.get('text')}"
            )
        lines.append("")
    for index, answer in enumerate(state.get("final_answers", []), start=1):
        lines.append(f"**Ответ {index}.** {answer}")
        lines.append("")
    if final.get("scores"):
        lines.append(f"Баллы за вопросы: {final['scores']}")
        lines.append("")
    lines.extend(
        [
            f"- Средний балл: **{final.get('average', 0)} / 10**",
            f"- Оценка: **{final.get('grade', '—')}**",
            f"- Комментарий: {final.get('feedback', '—')}",
            "",
            "## Трассировка графа",
            "",
        ]
    )
    for event in state.get("events", []):
        lines.append(
            f"- `{event.get('step'):02d}` **{event.get('agent')}** → `{event.get('next_node') or '—'}`: "
            f"{event.get('action')} ({event.get('topic', '')})"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def save_events(store: FileStore, run_id: str, events: Iterable[dict[str, Any]]) -> Path:
    path = store.root / "logs" / f"graph_{run_id}.jsonl"
    for event in events:
        store.append_jsonl(f"logs/{path.name}", event)
    return path
