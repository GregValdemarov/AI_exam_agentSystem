"""Agent roles and LangGraph node implementations."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .config import MAX_ATTEMPTS_PER_TOPIC, MAX_REPLANS
from .llm import LLMResponse, LLMService
from .models import (
    Attempt,
    Event,
    ExamState,
    Explanation,
    FinalExamResult,
    Plan,
    PlanItem,
    Question,
    StudentProfile,
    Ticket,
    Topic,
    TopicResult,
)
from .prompts import (
    explainer_prompt,
    feedback_prompt,
    final_summary_prompt,
    planner_prompt,
    questioner_prompt,
    single_agent_prompt,
)
from .tools import FileStore, GradeResult, PastExamRAG, RubricGrader, TicketGenerator


def _clamp(value: Any, default: int, low: int = 1, high: int = 5) -> int:
    try:
        number = int(round(float(value)))
    except (TypeError, ValueError):
        return default
    return max(low, min(high, number))


def _stats(state: dict[str, Any], *responses: LLMResponse | None) -> dict[str, int]:
    calls = state.get("llm_calls", 0)
    cache_hits = state.get("llm_cache_hits", 0)
    fallbacks = state.get("llm_fallbacks", 0)
    for response in responses:
        if response is None:
            continue
        if response.used_llm:
            calls += 1
        elif response.used_cache:
            cache_hits += 1
        elif response.source == "fallback":
            fallbacks += 1
    return {"llm_calls": calls, "llm_cache_hits": cache_hits, "llm_fallbacks": fallbacks}


def _event(
    state: dict[str, Any],
    agent: str,
    action: str,
    next_node: str,
    topic: str = "",
    details: dict[str, Any] | None = None,
    latency_ms: int = 0,
) -> tuple[int, dict[str, Any]]:
    step = state.get("total_steps", 0) + 1
    event = Event(
        step=step,
        agent=agent,
        action=action,
        topic=topic,
        details=details or {},
        next_node=next_node,
        latency_ms=latency_ms,
    )
    return step, event.compact()


@dataclass
class AgentRuntime:
    llm: LLMService
    store: FileStore
    rag: PastExamRAG
    topics: list[Topic]
    student: StudentProfile
    curated: dict[str, list[dict[str, Any]]]
    explanations: dict[str, dict[str, Any]]
    answer_fn: Callable[[dict[str, Any]], str] | None = None
    memory_bank: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    use_llm_questions: bool = False
    use_llm_explanations: bool = False
    use_llm_feedback: bool = False
    use_llm_final_summary: bool = False

    @property
    def topic_by_id(self) -> dict[str, Topic]:
        return {topic.id: topic for topic in self.topics}

    @property
    def topic_names(self) -> dict[str, str]:
        return {topic.id: topic.name for topic in self.topics}


class PlannerAgent:
    name = "Planner"

    def __init__(self, runtime: AgentRuntime):
        self.runtime = runtime

    def assess(self, topics: list[Topic]) -> tuple[dict[str, dict[str, Any]], LLMResponse]:
        system, user = planner_prompt(topics)
        fallback = {
            "topics": [
                {
                    "topic_id": topic.id,
                    "difficulty": topic.base_difficulty,
                    "importance": topic.base_importance,
                    "rationale": f"Экспертная оценка: сложность {topic.base_difficulty}/5, важность {topic.base_importance}/5.",
                }
                for topic in topics
            ]
        }
        response = self.runtime.llm.generate_json(
            "planner.assess",
            system,
            user,
            fallback=lambda: fallback,
            num_predict=500,
        )
        data = response.data if isinstance(response.data, dict) else {}
        rows = data.get("topics", [])
        by_id: dict[str, dict[str, Any]] = {}
        by_name: dict[str, dict[str, Any]] = {topic.name.lower(): topic.model_dump() for topic in topics}
        for item in rows if isinstance(rows, list) else []:
            if not isinstance(item, dict):
                continue
            topic_id = str(item.get("topic_id", "")).strip()
            if topic_id not in {topic.id for topic in topics}:
                matched = by_name.get(str(item.get("name", "")).strip().lower())
                topic_id = matched["id"] if matched else ""
            if not topic_id:
                continue
            by_id[topic_id] = {
                "difficulty": _clamp(item.get("difficulty"), 3),
                "importance": _clamp(item.get("importance"), 3),
                "rationale": str(item.get("rationale", ""))[:240] or "Оценка Planner.",
            }
        for topic in topics:
            if topic.id not in by_id:
                by_id[topic.id] = {
                    "difficulty": topic.base_difficulty,
                    "importance": topic.base_importance,
                    "rationale": "Оценка по умолчанию: тема из учебного плана.",
                }
        return by_id, response

    def build_plan(
        self,
        topics: list[Topic],
        assessment: dict[str, dict[str, Any]],
        days_until_exam: int,
        hours_per_day: float,
        level: str,
    ) -> Plan:
        total_hours = max(0.5, float(days_until_exam) * float(hours_per_day))
        review_ratio = {"weak": 0.30, "medium": 0.22, "strong": 0.15}.get(level, 0.22)
        review_hours = round(total_hours * review_ratio, 1)
        study_hours = round(total_hours - review_hours, 1)
        weights = {
            topic.id: 0.55 * assessment[topic.id]["difficulty"] + 0.45 * assessment[topic.id]["importance"]
            for topic in topics
        }
        weight_sum = sum(weights.values()) or 1.0
        raw_hours = {
            topic.id: max(0.5, round(study_hours * weights[topic.id] / weight_sum * 2) / 2)
            for topic in topics
        }
        difference = round(study_hours - sum(raw_hours.values()), 1)
        guard = 0
        while abs(difference) >= 0.5 and guard < 60:
            guard += 1
            if difference > 0:
                target = max(raw_hours, key=raw_hours.get)
                raw_hours[target] = round(raw_hours[target] + 0.5, 1)
                difference = round(difference - 0.5, 1)
            else:
                candidates = [key for key, value in raw_hours.items() if value > 0.5]
                if not candidates:
                    break
                target = max(candidates, key=raw_hours.get)
                raw_hours[target] = round(raw_hours[target] - 0.5, 1)
                difference = round(difference + 0.5, 1)

        items: list[PlanItem] = []
        for topic in topics:
            priority = round(weights[topic.id] / max(weights.values()), 2)
            items.append(
                PlanItem(
                    topic_id=topic.id,
                    topic=topic.name,
                    difficulty=assessment[topic.id]["difficulty"],
                    importance=assessment[topic.id]["importance"],
                    hours=raw_hours[topic.id],
                    priority=priority,
                    rationale=assessment[topic.id]["rationale"],
                    kind="study",
                )
            )
        items.sort(key=lambda item: (-item.priority, -item.difficulty))
        return Plan(
            version=1,
            total_hours=round(total_hours, 1),
            study_hours=round(sum(item.hours for item in items), 1),
            review_hours=review_hours,
            items=items,
            replanned=False,
            reason="Базовый план: приоритет = 0.55 × сложность + 0.45 × важность; резерв на повторение.",
            created_by=self.name,
        )

    def revise(self, plan_payload: dict[str, Any], failed_topic_ids: list[str]) -> Plan:
        plan = Plan.model_validate(plan_payload)
        topics = self.runtime.topic_by_id
        existing = {item.topic_id for item in plan.items if item.kind == "review"}
        added = 0.0
        for topic_id in failed_topic_ids:
            if topic_id in existing or topic_id not in topics:
                continue
            original = next((item for item in plan.items if item.topic_id == topic_id and item.kind == "study"), None)
            base_hours = original.hours if original else 1.0
            hours = max(0.5, round(base_hours * 0.5 * 2) / 2)
            plan.items.append(
                PlanItem(
                    topic_id=topic_id,
                    topic=topics[topic_id].name,
                    difficulty=original.difficulty if original else 3,
                    importance=original.importance if original else 4,
                    hours=hours,
                    priority=1.0,
                    rationale="Добавлено Planner после двух провалов подряд: диагностическое повторение.",
                    kind="review",
                )
            )
            added += hours
            existing.add(topic_id)
        plan.version += 1
        plan.replanned = True
        plan.review_hours = round(plan.review_hours + added, 1)
        plan.total_hours = round(plan.total_hours + added, 1)
        plan.reason = (
            "Адаптивная ревизия: две темы подряд ниже 4/10. "
            f"Добавлены блоки повторения: {', '.join(topics[tid].name for tid in failed_topic_ids if tid in topics)}."
        )
        return plan


class QuestionerAgent:
    name = "Questioner"

    DIFFICULTY_SEQUENCE = ("basic", "medium", "advanced")

    def __init__(self, runtime: AgentRuntime):
        self.runtime = runtime
        self.grader = RubricGrader()
        self.tickets = TicketGenerator()

    def _valid_question(
        self,
        item: dict[str, Any],
        topic_id: str,
        index: int,
        source: str = "llm",
    ) -> dict[str, Any] | None:
        if not isinstance(item, dict):
            return None
        text = str(item.get("text", "")).strip()
        answer_key = str(item.get("answer_key", "")).strip()
        if len(text) < 15 or len(answer_key) < 12:
            return None
        try:
            difficulty = Question(
                id="tmp", topic_id=topic_id, difficulty=item.get("difficulty", "basic"),
                text=text, answer_key=answer_key, keywords=[],
            ).difficulty
        except Exception:  # noqa: BLE001
            return None
        keywords = item.get("keywords", [])
        if isinstance(keywords, str):
            keywords = [part.strip() for part in keywords.split(",")]
        keywords = [str(keyword).strip() for keyword in keywords if str(keyword).strip()]
        if len(keywords) < 3:
            return None
        return {
            "id": f"{topic_id}-{difficulty}-{index}",
            "topic_id": topic_id,
            "difficulty": difficulty,
            "text": text,
            "answer_key": answer_key,
            "keywords": keywords[:8],
            "source": source,
            "rag_matches": [],
        }

    def _curated(self, topic_id: str) -> list[dict[str, Any]]:
        return [dict(item) for item in self.runtime.curated.get(topic_id, [])]

    def generate_bank(self, topic: Topic) -> tuple[list[dict[str, Any]], LLMResponse | None, list[dict[str, Any]]]:
        if topic.id in self.runtime.memory_bank:
            return self.runtime.memory_bank[topic.id], None, []
        rag_matches = self.runtime.rag.search(f"{topic.name}. {topic.summary}", topic_id=topic.id, limit=2)
        curated = self._curated(topic.id)
        if not self.runtime.use_llm_questions or not self.runtime.llm.enabled:
            for item in curated:
                item["rag_matches"] = rag_matches
            self.runtime.memory_bank[topic.id] = curated
            return curated, None, rag_matches

        system, user = questioner_prompt(topic, rag_matches)
        fallback = {"questions": curated}
        response = self.runtime.llm.generate_json(
            f"questioner.generate.{topic.id}",
            system,
            user,
            fallback=lambda: fallback,
            num_predict=700,
        )
        raw = response.data.get("questions", []) if isinstance(response.data, dict) else []
        generated: dict[str, dict[str, Any]] = {}
        source_label = "curated" if response.source == "fallback" else "llm"
        for index, item in enumerate(raw if isinstance(raw, list) else []):
            valid = self._valid_question(item, topic.id, index, source=source_label)
            if valid and valid["difficulty"] not in generated:
                valid["rag_matches"] = rag_matches
                generated[valid["difficulty"]] = valid
        chosen: list[dict[str, Any]] = []
        for difficulty in self.DIFFICULTY_SEQUENCE:
            if difficulty in generated:
                chosen.append(generated[difficulty])
            else:
                match = next((item for item in curated if item["difficulty"] == difficulty), None)
                if match:
                    match = dict(match)
                    match["rag_matches"] = rag_matches
                    chosen.append(match)
        if len(chosen) < len(self.DIFFICULTY_SEQUENCE):
            for item in curated:
                if len(chosen) >= len(self.DIFFICULTY_SEQUENCE):
                    break
                if item["id"] not in {question["id"] for question in chosen}:
                    chosen.append(dict(item))
        self.runtime.memory_bank[topic.id] = chosen
        self.runtime.store.write_json(
            f"cache/bank_{topic.id}.json",
            {"topic_id": topic.id, "source": response.source, "questions": chosen},
        )
        return chosen, response, rag_matches

    def select(self, bank: list[dict[str, Any]], attempt_no: int, used: list[str]) -> dict[str, Any] | None:
        desired = self.DIFFICULTY_SEQUENCE[min(max(attempt_no - 1, 0), len(self.DIFFICULTY_SEQUENCE) - 1)]
        unused = [item for item in bank if item.get("id") not in used]
        for item in unused:
            if item.get("difficulty") == desired:
                return item
        return unused[0] if unused else (bank[0] if bank else None)


class StudentAgent:
    """Deterministic simulated student with three preparation levels.

    Keeping the student deterministic makes the comparison between weak,
    medium and strong profiles reproducible. The persona is applied to the
    reference answer, deliberately dropping or preserving key terms.
    """

    name = "Student"

    def answer(self, question: dict[str, Any], level: str, attempt_no: int, had_explanation: bool) -> str:
        answer_key = str(question.get("answer_key", "")).strip()
        keywords = [str(item) for item in question.get("keywords", [])]
        first_sentence = answer_key.split(".")[0].strip()
        if first_sentence and not first_sentence.endswith("."):
            first_sentence += "."
        seed = int(hashlib.sha1(str(question.get("id", "")).encode("utf-8")).hexdigest()[:8], 16)
        intro = ["Сразу скажу:", "Если коротко:", "Попробую объяснить:"][seed % 3]

        if level == "strong":
            example = (
                f" Например, для темы «{question.get('topic_id')}» это видно на типичном примере: "
                "достаточно сравнить поведение объекта до и после операции."
            )
            return f"{answer_key}{example}"
        if level == "medium":
            if had_explanation and attempt_no > 1:
                return f"{intro} {first_sentence} {answer_key.split('.')[1].strip() if '.' in answer_key else ''} " \
                       f"Главное — не забыть про {', '.join(keywords[:3])}."
            return f"{intro} {first_sentence} В целом механизм помню, но детали вроде {', '.join(keywords[1:3])} могу путать."
        # weak
        if had_explanation and attempt_no > 1:
            # The explanation helps a little, but a weak student still cannot
            # reproduce a medium/advanced answer. This is what makes the
            # "two failures in a row -> revise the plan" branch observable.
            if question.get("difficulty") == "basic":
                return (
                    f"{intro} после объяснения стало понятнее: {first_sentence} "
                    f"Но пример привести всё ещё сложно, помню только {keywords[0] if keywords else 'идею'}."
                )
            return (
                f"{intro} после объяснения я понял(а), что это про "
                f"{keywords[0] if keywords else 'тему'}, но собрать полный ответ всё равно не могу."
            )
        return f"Не уверен(а). Кажется, это связано с {keywords[0] if keywords else 'темой'}, но точный механизм не помню."


class ExaminerAgent:
    name = "Examiner"

    def __init__(self, runtime: AgentRuntime):
        self.runtime = runtime
        self.grader = RubricGrader()

    def grade(self, question: dict[str, Any], answer: str) -> tuple[GradeResult, str, LLMResponse | None]:
        parsed = Question.model_validate(question)
        result = self.grader.grade(answer, parsed)
        template = (
            f"Засчитано: {', '.join(result.keywords_hit) if result.keywords_hit else 'ключевых идей нет'}. "
            f"Не хватило: {', '.join(result.keywords_missing[:3]) if result.keywords_missing else 'существенных пробелов нет'}."
        )
        response: LLMResponse | None = None
        if self.runtime.use_llm_feedback and result.score < 6 and self.runtime.llm.enabled:
            system, user = feedback_prompt(parsed, answer, result.score, result.keywords_missing)
            response = self.runtime.llm.generate_json(
                f"examiner.feedback.{parsed.id}",
                system,
                user,
                fallback=lambda: {"feedback": template},
                num_predict=110,
            )
            if isinstance(response.data, dict) and response.data.get("feedback"):
                template = str(response.data["feedback"]).strip()
        return result, template, response


class ExplainerAgent:
    name = "Explainer"

    def __init__(self, runtime: AgentRuntime):
        self.runtime = runtime

    ANALOGIES = {
        "types": "Список — коробка, куда можно докладывать вещи; кортеж — запечатанный набор, где можно менять только внешние ссылки.",
        "functions": "Функция — мини-завод, а области видимости — склады, к которым у завода есть доступ.",
        "oop": "Класс — чертёж, экземпляр — построенный дом; наследование — достройка, композиция — сборка из готовых блоков.",
        "exceptions": "Исключение — пожарная сигнализация; finally — дверь, которую нужно закрыть при любом исходе.",
        "complexity": "list — стопка бумаг, set — шкаф с подписанными ящиками: по хешу сразу попадаешь в нужный ящик.",
    }

    def explain(self, topic: Topic, question: Question, answer: str, feedback: str) -> tuple[Explanation, LLMResponse | None]:
        base = self.runtime.explanations.get(topic.id, {})
        fallback = {
            "simple": base.get("simple", f"Тема «{topic.name}»: начни с определения и одного примера."),
            "analogy": base.get("analogy") or self.ANALOGIES.get(topic.id, "Представь, что это правило дорожного движения: оно задаёт порядок действий."),
            "example": base.get("example", ""),
            "mnemonic": base.get("mnemonic", ""),
            "pitfall": base.get("pitfall", ""),
        }
        if not self.runtime.use_llm_explanations or not self.runtime.llm.enabled:
            merged = fallback
            return (
                Explanation(
                    topic_id=topic.id,
                    topic=topic.name,
                    question=question.text,
                    simple=merged["simple"],
                    analogy=merged["analogy"],
                    example=merged["example"],
                    mnemonic=merged["mnemonic"],
                    pitfall=merged["pitfall"],
                    source="curated",
                ),
                None,
            )
        system, user = explainer_prompt(topic, question, answer, feedback, self.runtime.student.level)
        response = self.runtime.llm.generate_json(
            f"explainer.{topic.id}.{question.id}",
            system,
            user,
            fallback=lambda: fallback,
            num_predict=320,
        )
        data = response.data if isinstance(response.data, dict) else {}
        merged = {key: str(data.get(key, "") or fallback.get(key, "")) for key in fallback}
        explanation = Explanation(
            topic_id=topic.id,
            topic=topic.name,
            question=question.text,
            simple=merged["simple"],
            analogy=merged["analogy"],
            example=merged["example"],
            mnemonic=merged["mnemonic"],
            pitfall=merged["pitfall"],
            source=response.source,
        )
        return explanation, response


class TicketAgent:
    name = "TicketBuilder"

    def __init__(self, runtime: AgentRuntime):
        self.runtime = runtime
        self.generator = TicketGenerator()

    def build(self, bank: dict[str, list[dict[str, Any]]], run_id: str) -> tuple[Ticket, list[Ticket]]:
        final_ticket = self.generator.final_ticket(bank, self.runtime.topics)
        tickets = self.generator.variants(bank, self.runtime.topics)
        self.runtime.store.write_json(
            f"reports/tickets_{run_id}.json",
            {
                "final": final_ticket.model_dump(mode="json"),
                "variants": [ticket.model_dump(mode="json") for ticket in tickets],
            },
        )
        return final_ticket, tickets


# ---------------------------------------------------------------------------
# LangGraph nodes
# ---------------------------------------------------------------------------


def planner_node(state: ExamState, runtime: AgentRuntime) -> dict[str, Any]:
    started = time.perf_counter()
    topics = [Topic.model_validate(item) for item in state.get("topics", [])]
    planner = PlannerAgent(runtime)
    assessment, response = planner.assess(topics)
    plan = planner.build_plan(
        topics,
        assessment,
        int(state.get("days_until_exam", 7)),
        float(state.get("hours_per_day", 2)),
        runtime.student.level,
    )
    next_node = "questioner"
    step, event = _event(
        state,
        "Planner",
        "Анализирует сложность/важность и строит план",
        next_node,
        details={
            "plan_version": plan.version,
            "total_hours": plan.total_hours,
            "topics": len(plan.items),
            "llm_source": response.source,
        },
        latency_ms=int((time.perf_counter() - started) * 1000),
    )
    return {
        "plan": plan.model_dump(mode="json"),
        "plan_version": plan.version,
        "replan_count": state.get("replan_count", 0),
        "current_topic_index": 0,
        "current_topic_id": plan.items[0].topic_id if plan.items else "",
        "attempts_on_topic": 0,
        "phase": "planned",
        "total_steps": step,
        "events": [event],
        **_stats(state, response),
    }


def questioner_node(state: ExamState, runtime: AgentRuntime) -> dict[str, Any]:
    started = time.perf_counter()
    topic_id = state.get("current_topic_id", "")
    topic = runtime.topic_by_id.get(topic_id)
    if topic is None:
        return {
            "status": "failed",
            "error": f"Questioner: unknown topic {topic_id!r}",
            "phase": "failed",
            **_stats(state),
        }
    questioner = QuestionerAgent(runtime)
    bank, response, rag_matches = questioner.generate_bank(topic)
    attempt_no = state.get("attempts_on_topic", 0) + 1
    used = list(state.get("used_question_ids", []))
    question = questioner.select(bank, attempt_no, used)
    if question is None:
        return {
            "status": "failed",
            "error": f"Questioner: empty bank for {topic_id!r}",
            "phase": "failed",
            **_stats(state, response),
        }
    used.append(question["id"])
    bank_by_topic = dict(state.get("question_bank", {}))
    bank_by_topic[topic_id] = bank
    action = (
        "Генерирует вопрос (RAG + LLM)"
        if runtime.use_llm_questions
        else "Подбирает вопрос из проверенного банка (RAG-контекст)"
    )
    step, event = _event(
        state,
        "Questioner",
        action,
        "examiner_ask",
        topic=topic.name,
        details={
            "question_id": question["id"],
            "difficulty": question["difficulty"],
            "rag_matches": len(rag_matches),
            "bank_size": len(bank),
            "question_source": question.get("source", "curated"),
            "llm_source": response.source if response else "bank",
        },
        latency_ms=int((time.perf_counter() - started) * 1000),
    )
    return {
        "question_bank": bank_by_topic,
        "used_question_ids": used,
        "current_question": question,
        "current_attempt_no": attempt_no,
        "phase": "asking",
        "total_steps": step,
        "events": [event],
        **_stats(state, response),
    }


def examiner_ask_node(state: ExamState, runtime: AgentRuntime) -> dict[str, Any]:
    started = time.perf_counter()
    question = state.get("current_question", {})
    attempt_no = state.get("attempts_on_topic", 0) + 1
    topic = runtime.topic_by_id.get(state.get("current_topic_id", ""), None)
    step, event = _event(
        state,
        "Examiner",
        "Задаёт вопрос студенту",
        "student",
        topic=topic.name if topic else "",
        details={"question_id": question.get("id"), "attempt": attempt_no},
        latency_ms=int((time.perf_counter() - started) * 1000),
    )
    return {
        "attempts_on_topic": attempt_no,
        "current_attempt_no": attempt_no,
        "phase": "awaiting_answer",
        "total_steps": step,
        "events": [event],
        **_stats(state),
    }


def student_node(state: ExamState, runtime: AgentRuntime) -> dict[str, Any]:
    started = time.perf_counter()
    question = state.get("current_question", {})
    topic_id = state.get("current_topic_id", "")
    topic = runtime.topic_by_id.get(topic_id, None)
    had_explanation = any(item.get("topic_id") == topic_id for item in state.get("explanations", []))
    if state.get("mode") == "human" and runtime.answer_fn is not None:
        answer = runtime.answer_fn(question)
    else:
        answer = StudentAgent().answer(
            question,
            runtime.student.level,
            int(state.get("current_attempt_no", 1)),
            had_explanation,
        )
    step, event = _event(
        state,
        "Student",
        "Отвечает на вопрос",
        "examiner_grade",
        topic=topic.name if topic else "",
        details={
            "level": runtime.student.level,
            "answer_preview": answer[:180],
            "after_explanation": had_explanation,
        },
        latency_ms=int((time.perf_counter() - started) * 1000),
    )
    return {
        "current_answer": answer,
        "phase": "answering",
        "total_steps": step,
        "events": [event],
        **_stats(state),
    }


def examiner_grade_node(state: ExamState, runtime: AgentRuntime) -> dict[str, Any]:
    started = time.perf_counter()
    question = Question.model_validate(state.get("current_question", {}))
    topic_id = state.get("current_topic_id", "")
    topic = runtime.topic_by_id.get(topic_id, None)
    answer = state.get("current_answer", "")
    attempts_on_topic = int(state.get("attempts_on_topic", 1))
    max_attempts = int(state.get("max_attempts", MAX_ATTEMPTS_PER_TOPIC))
    examiner = ExaminerAgent(runtime)
    grade, feedback, response = examiner.grade(question.model_dump(mode="json"), answer)

    results = [TopicResult.model_validate(item) for item in state.get("topic_results", [])]
    result = next((item for item in results if item.topic_id == topic_id), None)
    if result is None:
        result = TopicResult(topic_id=topic_id, topic=topic.name if topic else topic_id)
        results.append(result)
    attempt = Attempt(
        attempt_no=attempts_on_topic,
        question_id=question.id,
        question=question.text,
        difficulty=question.difficulty,
        answer=answer,
        score=grade.score,
        feedback=feedback,
        keywords_hit=grade.keywords_hit,
        keywords_missing=grade.keywords_missing,
        llm_feedback=feedback if response and response.used_llm else "",
    )
    result.attempts.append(attempt)
    result.best_score = max(result.best_score, grade.score)
    failed_streak = int(state.get("failed_streak", 0))
    failed_topics = list(state.get("failed_streak_topics", []))
    phase = "passed"
    next_node = "advance"
    step_limit = int(state.get("total_steps", 0)) >= int(state.get("max_steps", 48))

    if step_limit:
        phase = "step_limit"
        next_node = "reporter"
        result.needs_review = True
        result.status = "needs_review"
        if topic_id not in failed_topics:
            failed_topics.append(topic_id)
    elif grade.score >= 4:
        result.needs_review = False
        result.status = "passed"
        failed_streak = 0
        failed_topics = []
    else:
        result.needs_review = True
        result.status = "needs_review"
        if attempts_on_topic < max_attempts:
            phase = "remediation"
            next_node = "explainer"
        else:
            failed_streak += 1
            if topic_id not in failed_topics:
                failed_topics.append(topic_id)
            phase = "needs_review"

    updated_results = [item.model_dump(mode="json") for item in results]
    step, event = _event(
        state,
        "Examiner",
        "Оценивает ответ по рубрике 0-10",
        next_node,
        topic=topic.name if topic else "",
        details={
            "score": grade.score,
            "attempt": attempts_on_topic,
            "max_attempts": max_attempts,
            "coverage": grade.coverage,
            "feedback": feedback,
            "rubric": grade.details,
        },
        latency_ms=int((time.perf_counter() - started) * 1000),
    )
    return {
        "topic_results": updated_results,
        "last_score": grade.score,
        "last_feedback": feedback,
        "failed_streak": failed_streak,
        "failed_streak_topics": failed_topics,
        "phase": phase,
        "total_steps": step,
        "events": [event],
        **_stats(state, response),
    }


def explainer_node(state: ExamState, runtime: AgentRuntime) -> dict[str, Any]:
    started = time.perf_counter()
    topic_id = state.get("current_topic_id", "")
    topic = runtime.topic_by_id.get(topic_id, None)
    if topic is None:
        return {"status": "failed", "error": "Explainer: unknown topic", "phase": "failed", **_stats(state)}
    question = Question.model_validate(state.get("current_question", {}))
    explainer = ExplainerAgent(runtime)
    explanation, response = explainer.explain(
        topic,
        question,
        state.get("current_answer", ""),
        state.get("last_feedback", ""),
    )
    explanations = [dict(item) for item in state.get("explanations", [])]
    explanations.append(explanation.model_dump(mode="json"))
    results = [TopicResult.model_validate(item) for item in state.get("topic_results", [])]
    result = next((item for item in results if item.topic_id == topic_id), None)
    if result:
        result.explanations.append(explanation)
    step, event = _event(
        state,
        "Explainer",
        "Объясняет тему просто, с аналогией и мнемоникой",
        "questioner",
        topic=topic.name,
        details={
            "source": explanation.source,
            "has_analogy": bool(explanation.analogy),
            "has_mnemonic": bool(explanation.mnemonic),
        },
        latency_ms=int((time.perf_counter() - started) * 1000),
    )
    return {
        "explanations": explanations,
        "topic_results": [item.model_dump(mode="json") for item in results],
        "phase": "explained",
        "total_steps": step,
        "events": [event],
        **_stats(state, response),
    }


def advance_node(state: ExamState, runtime: AgentRuntime) -> dict[str, Any]:
    started = time.perf_counter()
    plan = Plan.model_validate(state.get("plan", {}))
    current_topic_id = state.get("current_topic_id", "")
    results = [TopicResult.model_validate(item) for item in state.get("topic_results", [])]
    current_result = next((item for item in results if item.topic_id == current_topic_id), None)
    current_status = current_result.status if current_result else "needs_review"
    for item in plan.items:
        if item.topic_id == current_topic_id and item.kind == "study":
            item.status = "done" if current_status == "passed" else "needs_review"

    if int(state.get("total_steps", 0)) >= int(state.get("max_steps", 48)):
        step, event = _event(
            state, "Supervisor", "Достигнут лимит шагов, завершаем", "reporter",
            details={"step_limit": state.get("max_steps")},
            latency_ms=int((time.perf_counter() - started) * 1000),
        )
        return {
            "plan": plan.model_dump(mode="json"),
            "phase": "step_limit",
            "status": "step_limit",
            "total_steps": step,
            "events": [event],
            **_stats(state),
        }

    failed_streak = int(state.get("failed_streak", 0))
    failed_topics = list(state.get("failed_streak_topics", []))
    replan_count = int(state.get("replan_count", 0))
    if failed_streak >= 2 and replan_count < MAX_REPLANS:
        step, event = _event(
            state,
            "Supervisor",
            "Два провала подряд: запускаем адаптивную ревизию плана",
            "adaptive_planner",
            details={"failed_streak_topics": failed_topics, "replan_count": replan_count},
            latency_ms=int((time.perf_counter() - started) * 1000),
        )
        return {
            "plan": plan.model_dump(mode="json"),
            "phase": "replan",
            "total_steps": step,
            "events": [event],
            **_stats(state),
        }

    study_items = [item for item in plan.items if item.kind == "study"]
    next_index = int(state.get("current_topic_index", 0)) + 1
    if next_index < len(study_items):
        next_topic = study_items[next_index]
        step, event = _event(
            state,
            "Supervisor",
            "Переход к следующей теме",
            "questioner",
            topic=next_topic.topic,
            details={"next_index": next_index, "status": current_status},
            latency_ms=int((time.perf_counter() - started) * 1000),
        )
        return {
            "plan": plan.model_dump(mode="json"),
            "current_topic_index": next_index,
            "current_topic_id": next_topic.topic_id,
            "attempts_on_topic": 0,
            "current_question": {},
            "current_answer": "",
            "current_attempt_no": 0,
            "phase": "next_topic",
            "total_steps": step,
            "events": [event],
            **_stats(state),
        }
    step, event = _event(
        state,
        "Supervisor",
        "Все темы пройдены, собираем итоговый билет",
        "ticket_builder",
        details={"topics_done": len(study_items), "needs_review": [item.topic_id for item in results if item.needs_review]},
        latency_ms=int((time.perf_counter() - started) * 1000),
    )
    return {
        "plan": plan.model_dump(mode="json"),
        "phase": "final",
        "total_steps": step,
        "events": [event],
        **_stats(state),
    }


def adaptive_planner_node(state: ExamState, runtime: AgentRuntime) -> dict[str, Any]:
    started = time.perf_counter()
    planner = PlannerAgent(runtime)
    failed_topics = list(state.get("failed_streak_topics", []))
    plan = planner.revise(state.get("plan", {}), failed_topics)
    step, event = _event(
        state,
        "Planner",
        "Пересматривает план и добавляет повторение",
        "advance",
        details={
            "plan_version": plan.version,
            "added_review_topics": failed_topics,
            "review_hours": plan.review_hours,
            "reason": plan.reason,
        },
        latency_ms=int((time.perf_counter() - started) * 1000),
    )
    return {
        "plan": plan.model_dump(mode="json"),
        "plan_version": plan.version,
        "replan_count": int(state.get("replan_count", 0)) + 1,
        "failed_streak": 0,
        "failed_streak_topics": [],
        "phase": "after_replan",
        "total_steps": step,
        "events": [event],
        **_stats(state),
    }


def ticket_builder_node(state: ExamState, runtime: AgentRuntime) -> dict[str, Any]:
    started = time.perf_counter()
    bank = dict(state.get("question_bank", {}))
    # A topic can be skipped by the step limit. Fill missing banks from curated
    # data without spending another LLM call at the very end.
    for topic in runtime.topics:
        if topic.id not in bank or len(bank[topic.id]) < 1:
            bank[topic.id] = [dict(item) for item in runtime.curated.get(topic.id, [])]
    agent = TicketAgent(runtime)
    final_ticket, tickets = agent.build(bank, state.get("run_id", "run"))
    step, event = _event(
        state,
        "TicketBuilder",
        "Собирает итоговый билет и 3 варианта по темам лекций",
        "final_student",
        details={
            "final_questions": len(final_ticket.questions),
            "variants": len(tickets),
            "questions_per_variant": len(tickets[0].questions) if tickets else 0,
        },
        latency_ms=int((time.perf_counter() - started) * 1000),
    )
    return {
        "question_bank": bank,
        "final_ticket": final_ticket.model_dump(mode="json"),
        "tickets": [ticket.model_dump(mode="json") for ticket in tickets],
        "phase": "final_student",
        "total_steps": step,
        "events": [event],
        **_stats(state),
    }


def final_student_node(state: ExamState, runtime: AgentRuntime) -> dict[str, Any]:
    started = time.perf_counter()
    ticket = Ticket.model_validate(state.get("final_ticket", {}))
    answers: list[str] = []
    explained_topics = {item.get("topic_id") for item in state.get("explanations", [])}
    student = StudentAgent()
    for question in ticket.questions:
        answers.append(
            student.answer(
                question.model_dump(mode="json"),
                runtime.student.level,
                attempt_no=1,
                had_explanation=question.topic_id in explained_topics,
            )
        )
    step, event = _event(
        state,
        "Student",
        "Отвечает на итоговый билет из 5 вопросов",
        "final_examiner",
        details={"questions": len(ticket.questions), "answers": len(answers)},
        latency_ms=int((time.perf_counter() - started) * 1000),
    )
    return {
        "final_answers": answers,
        "phase": "final_grading",
        "total_steps": step,
        "events": [event],
        **_stats(state),
    }


def final_examiner_node(state: ExamState, runtime: AgentRuntime) -> dict[str, Any]:
    started = time.perf_counter()
    ticket = Ticket.model_validate(state.get("final_ticket", {}))
    answers = list(state.get("final_answers", []))
    examiner = ExaminerAgent(runtime)
    scores: list[float] = []
    topic_scores: dict[str, float] = {}
    for index, question in enumerate(ticket.questions):
        answer = answers[index] if index < len(answers) else ""
        grade, _, _ = examiner.grade(question.model_dump(mode="json"), answer)
        scores.append(grade.score)
        topic_scores[question.topic_id] = grade.score
    average = round(sum(scores) / len(scores), 1) if scores else 0.0
    if average >= 8.5:
        grade_label = "отлично (5)"
    elif average >= 6.5:
        grade_label = "хорошо (4)"
    elif average >= 4.5:
        grade_label = "удовлетворительно (3)"
    else:
        grade_label = "неудовлетворительно (2)"
    topic_results = [TopicResult.model_validate(item) for item in state.get("topic_results", [])]
    weak_topics = [result.topic for result in topic_results if result.needs_review]
    if weak_topics:
        fallback = (
            f"Итог: {average}/10. Слабые темы: " + ", ".join(weak_topics)
            + ". Повтори их перед экзаменом."
        )
    else:
        fallback = (
            f"Итог: {average}/10. Существенных провалов нет; "
            "закрепи сложные темы и потренируй объяснение граничных случаев."
        )
    response = None
    if runtime.use_llm_final_summary and runtime.llm.enabled:
        system, user = final_summary_prompt(runtime.student, state.get("topic_results", []), {
            "average": average, "grade": grade_label,
        })
        response = runtime.llm.generate_json(
            "examiner.final_summary",
            system,
            user,
            fallback=lambda: {"feedback": fallback},
            num_predict=150,
        )
        feedback = (
            str(response.data.get("feedback", "")).strip()
            if isinstance(response.data, dict) and response.data.get("feedback")
            else fallback
        )
    else:
        feedback = fallback
    result = FinalExamResult(
        ticket=ticket,
        answers=answers,
        scores=scores,
        average=average,
        grade=grade_label,
        feedback=feedback,
        topic_scores=topic_scores,
    )
    step, event = _event(
        state,
        "Examiner",
        "Проверяет итоговый билет и выставляет оценку",
        "reporter",
        details={
            "scores": scores,
            "average": average,
            "grade": grade_label,
            "llm_source": response.source if response else "curated",
        },
        latency_ms=int((time.perf_counter() - started) * 1000),
    )
    return {
        "final_result": result.model_dump(mode="json"),
        "phase": "reported",
        "total_steps": step,
        "events": [event],
        **_stats(state, response),
    }


def reporter_node(state: ExamState, runtime: AgentRuntime) -> dict[str, Any]:
    started = time.perf_counter()
    from .tools import write_markdown_report

    run_id = state.get("run_id", time.strftime("run-%Y%m%d-%H%M%S"))
    result = state.get("final_result", {})
    topic_results = state.get("topic_results", [])
    passed = sum(1 for item in topic_results if item.get("status") == "passed")
    report = {
        "run_id": run_id,
        "student": runtime.student.model_dump(mode="json"),
        "plan": state.get("plan", {}),
        "topic_results": topic_results,
        "explanations": state.get("explanations", []),
        "final_result": result,
        "metrics": {
            "llm_calls": state.get("llm_calls", 0),
            "llm_cache_hits": state.get("llm_cache_hits", 0),
            "llm_fallbacks": state.get("llm_fallbacks", 0),
            "steps": state.get("total_steps", 0),
            "topics_passed": passed,
            "topics_total": len(topic_results),
            "replans": state.get("replan_count", 0),
        },
    }
    report_path = runtime.store.write_json(f"reports/result_{run_id}.json", report)
    markdown_path = write_markdown_report(runtime.store.root / "reports" / f"report_{run_id}.md", {
        **state,
        "student": runtime.student.model_dump(mode="json"),
    })
    step, event = _event(
        state,
        "Reporter",
        "Сохраняет отчёт и JSON-артефакты",
        "END",
        details={
            "json": str(report_path),
            "markdown": str(markdown_path),
            "topics_passed": f"{passed}/{len(topic_results)}",
        },
        latency_ms=int((time.perf_counter() - started) * 1000),
    )
    feedback = result.get("feedback", "")
    summary = (
        f"Подготовка завершена. Пройдено тем: {passed}/{len(topic_results)}. "
        f"Итоговый балл: {result.get('average', 0)}/10, оценка: {result.get('grade', '—')}. "
        f"{feedback}"
    )
    return {
        "report": report,
        "status": "finished",
        "phase": "done",
        "summary": summary,
        "total_steps": step,
        "events": [event],
        **_stats(state),
    }


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------


def route_after_grade(state: ExamState) -> str:
    if state.get("phase") == "step_limit":
        return "reporter"
    if state.get("phase") == "remediation":
        return "explainer"
    return "advance"


def route_after_advance(state: ExamState) -> str:
    phase = state.get("phase")
    if phase == "replan":
        return "adaptive_planner"
    if phase == "next_topic":
        return "questioner"
    if phase == "step_limit":
        return "reporter"
    return "ticket_builder"


def route_after_final(state: ExamState) -> str:
    return "reporter"


# ---------------------------------------------------------------------------
# Single-agent baseline
# ---------------------------------------------------------------------------


def run_single_agent(
    runtime: AgentRuntime,
    days_until_exam: int,
    hours_per_day: float,
) -> dict[str, Any]:
    """One prompt, one agent, no hand-offs and no feedback loop."""
    started = time.perf_counter()
    system, user = single_agent_prompt(runtime.topics, runtime.student, days_until_exam, hours_per_day)
    fallback = {
        "plan": [{"topic": topic.name, "hours": round(days_until_exam * hours_per_day / len(runtime.topics), 1)} for topic in runtime.topics],
        "questions": [{"topic": topic.name, "text": f"Базовый вопрос по теме «{topic.name}»", "predicted_score": 5.0} for topic in runtime.topics],
        "predicted_average": 5.0,
        "predicted_grade": "удовлетворительно (3)",
        "note": "Детерминированный fallback: один агент не проверяет ответы и не адаптируется.",
    }
    response = runtime.llm.generate_json(
        "baseline.single_agent",
        system,
        user,
        fallback=lambda: fallback,
        num_predict=500,
    )
    data = response.data if isinstance(response.data, dict) else fallback
    return {
        "mode": "single-agent",
        "model": runtime.llm.model,
        "llm_source": response.source,
        "latency_ms": int((time.perf_counter() - started) * 1000),
        "plan": data.get("plan", []),
        "questions": data.get("questions", []),
        "predicted_average": float(data.get("predicted_average", 0) or 0),
        "predicted_grade": str(data.get("predicted_grade", "—")),
        "note": str(data.get("note", "")),
        "calls": 1 if response.used_llm else 0,
        "cache_hits": 1 if response.used_cache else 0,
        "fallbacks": 1 if response.source == "fallback" else 0,
    }
