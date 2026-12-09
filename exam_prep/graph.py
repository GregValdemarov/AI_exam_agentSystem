"""LangGraph wiring and execution with an explicit update trace."""
from __future__ import annotations

import copy
import secrets
import time
import traceback
from typing import Any, Callable

from langgraph.graph import END, START, StateGraph

from .agents import (
    AgentRuntime,
    adaptive_planner_node,
    advance_node,
    examiner_ask_node,
    examiner_grade_node,
    explainer_node,
    final_examiner_node,
    final_student_node,
    planner_node,
    questioner_node,
    reporter_node,
    route_after_advance,
    route_after_grade,
    student_node,
    ticket_builder_node,
)
from .config import MAX_ATTEMPTS_PER_TOPIC, MAX_STEPS

# Five topics x two attempts x five graph nodes + remediation + final exam.
# The explicit cap is a safety net; normal runs finish well below it.
GRAPH_RECURSION_LIMIT = 160
from .models import ExamState, utc_now


def build_graph(runtime: AgentRuntime):
    builder = StateGraph(ExamState)
    builder.add_node("planner", lambda state: planner_node(state, runtime))
    builder.add_node("questioner", lambda state: questioner_node(state, runtime))
    builder.add_node("examiner_ask", lambda state: examiner_ask_node(state, runtime))
    builder.add_node("student", lambda state: student_node(state, runtime))
    builder.add_node("examiner_grade", lambda state: examiner_grade_node(state, runtime))
    builder.add_node("explainer", lambda state: explainer_node(state, runtime))
    builder.add_node("advance", lambda state: advance_node(state, runtime))
    builder.add_node("adaptive_planner", lambda state: adaptive_planner_node(state, runtime))
    builder.add_node("ticket_builder", lambda state: ticket_builder_node(state, runtime))
    builder.add_node("final_student", lambda state: final_student_node(state, runtime))
    builder.add_node("final_examiner", lambda state: final_examiner_node(state, runtime))
    builder.add_node("reporter", lambda state: reporter_node(state, runtime))

    builder.add_edge(START, "planner")
    builder.add_edge("planner", "questioner")
    builder.add_edge("questioner", "examiner_ask")
    builder.add_edge("examiner_ask", "student")
    builder.add_edge("student", "examiner_grade")
    builder.add_conditional_edges(
        "examiner_grade",
        route_after_grade,
        {"explainer": "explainer", "advance": "advance", "reporter": "reporter"},
    )
    builder.add_edge("explainer", "questioner")
    builder.add_conditional_edges(
        "advance",
        route_after_advance,
        {
            "adaptive_planner": "adaptive_planner",
            "questioner": "questioner",
            "ticket_builder": "ticket_builder",
            "reporter": "reporter",
        },
    )
    builder.add_edge("adaptive_planner", "advance")
    builder.add_edge("ticket_builder", "final_student")
    builder.add_edge("final_student", "final_examiner")
    builder.add_edge("final_examiner", "reporter")
    builder.add_edge("reporter", END)
    return builder.compile()


def make_initial_state(
    runtime: AgentRuntime,
    days_until_exam: int,
    hours_per_day: float,
    mode: str = "simulation",
) -> ExamState:
    run_id = time.strftime("%Y%m%d-%H%M%S") + f"-{runtime.student.level}-{secrets.token_hex(3)}"
    return {
        "run_id": run_id,
        "started_at": utc_now(),
        "mode": "human" if mode == "human" else "simulation",
        "student": runtime.student.model_dump(mode="json"),
        "topics": [topic.model_dump(mode="json") for topic in runtime.topics],
        "days_until_exam": int(days_until_exam),
        "hours_per_day": float(hours_per_day),
        "plan": {},
        "plan_version": 0,
        "replan_count": 0,
        "current_topic_index": 0,
        "current_topic_id": "",
        "attempts_on_topic": 0,
        "max_attempts": MAX_ATTEMPTS_PER_TOPIC,
        "question_bank": {},
        "used_question_ids": [],
        "current_question": {},
        "current_answer": "",
        "current_attempt_no": 0,
        "last_score": 0.0,
        "last_feedback": "",
        "explanations": [],
        "topic_results": [],
        "failed_streak": 0,
        "failed_streak_topics": [],
        "total_steps": 0,
        "max_steps": MAX_STEPS,
        "phase": "start",
        "events": [],
        "final_ticket": {},
        "final_result": {},
        "tickets": [],
        "report": {},
        "llm_calls": 0,
        "llm_cache_hits": 0,
        "llm_fallbacks": 0,
        "status": "running",
        "error": "",
        "summary": "",
    }


def run_exam(
    runtime: AgentRuntime,
    days_until_exam: int = 5,
    hours_per_day: float = 2.0,
    mode: str = "simulation",
    answer_fn: Callable[[dict[str, Any]], str] | None = None,
) -> dict[str, Any]:
    """Execute the graph and return the final state plus an update trace.

    ``stream_mode="updates"`` gives the actual node hand-off order. The graph
    state is reconstructed here so the notebook can display both the state and
    the event log without relying on LangSmith or an external tracer.
    """
    if answer_fn is not None:
        runtime.answer_fn = answer_fn
    graph = build_graph(runtime)
    initial = make_initial_state(runtime, days_until_exam, hours_per_day, mode)
    state: dict[str, Any] = copy.deepcopy(initial)
    trace: list[dict[str, Any]] = []
    error = ""
    started = time.perf_counter()
    last_chunk_at = started
    try:
        for chunk in graph.stream(initial, stream_mode="updates", config={"recursion_limit": GRAPH_RECURSION_LIMIT}):
            now = time.perf_counter()
            chunk_elapsed = int((now - last_chunk_at) * 1000)
            last_chunk_at = now
            for node, delta in chunk.items():
                if not isinstance(delta, dict):
                    continue
                for key, value in delta.items():
                    if key == "events":
                        state.setdefault("events", []).extend(value or [])
                    else:
                        state[key] = value
                trace.append(
                    {
                        "node": node,
                        "keys": sorted(delta.keys()),
                        "phase": state.get("phase"),
                        "topic": state.get("current_topic_id"),
                        "elapsed_ms": chunk_elapsed,
                    }
                )
    except Exception as exc:  # noqa: BLE001 - surface the failure in the notebook
        error = f"{type(exc).__name__}: {exc}"
        state["status"] = "failed"
        state["error"] = error
        state.setdefault("events", []).append(
            {
                "step": state.get("total_steps", 0) + 1,
                "agent": "Graph",
                "action": "Ошибка выполнения графа",
                "details": {"error": error, "traceback": traceback.format_exc()[-2000:]},
                "next_node": "END",
                "topic": state.get("current_topic_id", ""),
                "latency_ms": 0,
            }
        )

    runtime.store.write_json(f"logs/trace_{state['run_id']}.json", trace)
    for event in state.get("events", []):
        runtime.store.append_jsonl(f"logs/graph_{state['run_id']}.jsonl", event)
    state["trace"] = trace
    state["elapsed_ms"] = int((time.perf_counter() - started) * 1000)
    state["graph_error"] = error
    return {"state": state, "trace": trace, "graph": graph}


def graph_mermaid(runtime: AgentRuntime) -> str:
    return build_graph(runtime).get_graph().draw_mermaid()
