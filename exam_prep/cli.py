"""Command-line prototype for the exam preparation MAS."""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

# Make the workspace-local dependency directory importable before langgraph.
_WORKSPACE = Path(__file__).resolve().parents[2]
_DEPS = _WORKSPACE / ".deps"
if _DEPS.exists() and str(_DEPS) not in sys.path:
    sys.path.insert(0, str(_DEPS))

from .config import MAX_STEPS, OLLAMA_MODEL, OUTPUT_DIR
from .models import Plan, Ticket, TopicResult
from .runtime import build_runtime, run_baseline, run_scenario


def wrap(text: str, width: int = 100) -> str:
    return "\n".join(textwrap.wrap(text, width=width)) if text else ""


def print_header(title: str) -> None:
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def print_plan(plan_payload: dict) -> None:
    plan = Plan.model_validate(plan_payload)
    print(f"\nПлан v{plan.version}: {plan.study_hours} ч учёбы + {plan.review_hours} ч повторения = {plan.total_hours} ч")
    print(f"Причина: {plan.reason}")
    print(f"{'Тема':42} {'Тип':7} {'Сложн.':6} {'Важн.':6} {'Часы':5} {'Приоритет':9}")
    print("-" * 100)
    for item in plan.items:
        print(f"{item.topic[:42]:42} {item.kind:7} {item.difficulty:^6} {item.importance:^6} {item.hours:^5} {item.priority:^9}")
    print("\nОбоснование Planner:")
    for item in plan.items:
        if item.kind == "study":
            print(f"- {item.topic}: {wrap(item.rationale, 92)}")


def print_trace(trace: list[dict]) -> None:
    print("\nТрассировка графа (фактические передачи управления):")
    for index, step in enumerate(trace, start=1):
        print(f"{index:02d}. {step['node']:<18} -> phase={step.get('phase', '—'):<16} topic={step.get('topic') or '—'}")


def print_events(events: list[dict]) -> None:
    print("\nСобытия агентов:")
    for event in events:
        details = event.get("details", {})
        extra = ""
        if "score" in details:
            extra = f" score={details['score']}"
        elif "question_id" in details:
            extra = f" question={details['question_id']}"
        elif "plan_version" in details:
            extra = f" plan=v{details['plan_version']}"
        print(
            f"{event.get('step'):02d}. [{event.get('agent'):12}] {event.get('action')}"
            f" -> {event.get('next_node') or 'END'}{extra}"
        )


def print_topic_results(results: list[dict]) -> None:
    print("\nРезультаты по темам:")
    for item in results:
        parsed = TopicResult.model_validate(item)
        scores = ", ".join(f"{attempt.score}" for attempt in parsed.attempts)
        print(f"- {parsed.topic}: баллы [{scores}], лучший {parsed.best_score}, статус {parsed.status}")


def print_explanations(explanations: list[dict]) -> None:
    if not explanations:
        return
    print("\nОбъяснения Explainer:")
    for item in explanations:
        print(f"\n--- {item['topic']} ---")
        print(wrap(item["simple"]))
        if item.get("analogy"):
            print("Аналогия:", wrap(item["analogy"]))
        if item.get("example"):
            print("Пример:\n" + item["example"])
        if item.get("mnemonic"):
            print("Мнемоника:", wrap(item["mnemonic"]))
        if item.get("pitfall"):
            print("Типичная ошибка:", wrap(item["pitfall"]))


def print_final(state: dict) -> None:
    final = state.get("final_result", {})
    ticket_data = state.get("final_ticket", {})
    if ticket_data:
        ticket = Ticket.model_validate(ticket_data)
        print("\nИтоговый экзаменационный билет:")
        for index, question in enumerate(ticket.questions, start=1):
            print(f"{index}. [{question.topic_id}/{question.difficulty}] {wrap(question.text, 96)}")
    if state.get("final_answers"):
        print("\nОтветы студента:")
        for index, answer in enumerate(state["final_answers"], start=1):
            print(f"{index}. {wrap(answer, 96)}")
    if final:
        print(f"\nОценки за билет: {final.get('scores')}")
        print(f"Средний балл: {final.get('average')}/10")
        print(f"Итоговая оценка: {final.get('grade')}")
        print("Комментарий Examiner:", wrap(final.get("feedback", "")))
    tickets = state.get("tickets", [])
    if tickets:
        print("\nВарианты билетов по темам лекций:")
        for ticket in tickets:
            print(f"\n{ticket['title']}")
            for index, question in enumerate(ticket["questions"], start=1):
                print(f"  {index}. [{question['topic_id']}/{question['difficulty']}] {wrap(question['text'], 92)}")
    print("\n" + wrap(state.get("summary", "")))


def print_run(result: dict, show_events: bool = True) -> None:
    state = result["state"]
    if state.get("graph_error"):
        print("ОШИБКА ГРАФА:", state["graph_error"])
    print(f"\nСтудент: {state['student']['name']} ({state['student']['level']})")
    print(f"Шагов: {state.get('total_steps')}, LLM-вызовов: {state.get('llm_calls')}, "
          f"кэш: {state.get('llm_cache_hits')}, fallback: {state.get('llm_fallbacks')}, "
          f"время: {state.get('elapsed_ms')} мс")
    print_plan(state.get("plan", {}))
    if show_events:
        print_events(state.get("events", []))
    print_trace(state.get("trace", []))
    print_topic_results(state.get("topic_results", []))
    print_explanations(state.get("explanations", []))
    print_final(state)


def print_comparison(multi_state: dict, baseline: dict) -> None:
    final = multi_state.get("final_result", {})
    print("\n" + "-" * 100)
    print("Сравнение: один агент vs мультиагентная система")
    print("-" * 100)
    rows = [
        ("Роли", "1 универсальный агент", "Planner + Questioner + Examiner + Explainer + Student"),
        ("Передача управления", "нет", f"{len(multi_state.get('trace', []))} переходов в графе"),
        ("Цикл обратной связи", "нет", f"объяснений: {len(multi_state.get('explanations', []))}"),
        ("Адаптация плана", "нет", f"ревизий плана: {multi_state.get('replan_count', 0)}"),
        (
            "Обращения к модели",
            f"LLM {baseline.get('calls', 0)}, кэш {baseline.get('cache_hits', 0)}",
            f"LLM {multi_state.get('llm_calls', 0)}, кэш {multi_state.get('llm_cache_hits', 0)}",
        ),
        ("Итоговый балл", f"прогноз {baseline.get('predicted_average')}", f"факт {final.get('average')}"),
        ("Оценка", baseline.get("predicted_grade"), final.get("grade")),
    ]
    for label, left, right in rows:
        print(f"{label:24} | {str(left):32} | {right}")
    print(f"\nОдиночный агент: {baseline.get('note', '')}")
    print(f"Стоимость: baseline {baseline.get('latency_ms')} мс, MAS {multi_state.get('elapsed_ms')} мс.")


def ask_human(question: dict) -> str:
    print("\n" + "-" * 100)
    print("ВОПРОС:", question.get("text"))
    print(f"Сложность: {question.get('difficulty')}")
    return input("Ваш ответ: ").strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Мультиагентный помощник подготовки к экзамену")
    parser.add_argument("--scenario", choices=["weak", "medium", "strong", "all"], default="medium")
    parser.add_argument("--days", type=int, default=5, help="дней до экзамена")
    parser.add_argument("--hours", type=float, default=2.0, help="часов в день")
    parser.add_argument("--human", action="store_true", help="отвечать на вопросы вручную")
    parser.add_argument("--no-llm", action="store_true", help="не вызывать Ollama, использовать fallback")
    parser.add_argument("--model", default=OLLAMA_MODEL)
    parser.add_argument("--compare", action="store_true", help="сравнить с одиночным агентом")
    parser.add_argument("--baseline-llm", action="store_true", help="разрешить baseline один вызов Ollama")
    parser.add_argument("--single", action="store_true", help="запустить только одиночный агент")
    parser.add_argument("--quiet", action="store_true", help="не печатать события агентов")
    args = parser.parse_args(argv)

    if args.single:
        result = run_baseline("medium", args.days, args.hours, model=args.model, use_llm=args.baseline_llm and not args.no_llm)
        print_header("ОДИНОЧНЫЙ АГЕНТ")
        print(json.dumps(result, ensure_ascii=False, indent=2)[:8000])
        return 0

    levels = ["weak", "medium", "strong"] if args.scenario == "all" else [args.scenario]
    summaries: list[dict] = []
    comparison_baseline = None
    for level in levels:
        print_header(f"СЦЕНАРИЙ: {level.upper()} | {args.days} дней x {args.hours} ч/день")
        runtime = build_runtime(level=level, model=args.model, use_llm=not args.no_llm, answer_fn=ask_human if args.human else None)
        info = runtime.llm.info()
        print(f"Ollama: {info['model']} @ {info['base_url']} | available={info['available']} | enabled={info['enabled']}")
        if info["health_error"]:
            print("Причина fallback:", info["health_error"])
        print(f"Qdrant: {runtime.rag.size} вопросов прошлых экзаменов в коллекции past_exams")
        result = run_scenario(
            level=level,
            days_until_exam=args.days,
            hours_per_day=args.hours,
            mode="human" if args.human else "simulation",
            model=args.model,
            use_llm=not args.no_llm,
            answer_fn=ask_human if args.human else None,
        )
        print_run(result, show_events=not args.quiet)
        state = result["state"]
        summaries.append(
            {
                "level": level,
                "steps": state.get("total_steps"),
                "llm_calls": state.get("llm_calls"),
                "cache_hits": state.get("llm_cache_hits"),
                "replans": state.get("replan_count"),
                "explanations": len(state.get("explanations", [])),
                "passed": sum(1 for item in state.get("topic_results", []) if item.get("status") == "passed"),
                "average": state.get("final_result", {}).get("average"),
                "grade": state.get("final_result", {}).get("grade"),
                "elapsed_ms": state.get("elapsed_ms"),
                "run_id": state.get("run_id"),
            }
        )
        if args.compare and level == "medium":
            comparison_baseline = run_baseline(
                level,
                args.days,
                args.hours,
                model=args.model,
                use_llm=args.baseline_llm and not args.no_llm,
            )
            print_comparison(state, comparison_baseline)

    if len(levels) > 1:
        print_header("СВОДКА ПО СЦЕНАРИЯМ")
        print(f"{'Уровень':9} {'Шаги':5} {'LLM':5} {'Кэш':5} {'Ревизии':8} {'Объясн.':8} {'Темы':8} {'Балл':6} {'Оценка':24}")
        for item in summaries:
            print(
                f"{item['level']:9} {item['steps']:^5} {item['llm_calls']:^5} {item['cache_hits']:^5} "
                f"{item['replans']:^8} {item['explanations']:^8} {item['passed']:^8} "
                f"{str(item['average']):^6} {item['grade']:24}"
            )
        path = OUTPUT_DIR / "reports" / "scenarios_summary.json"
        path.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nСводка сохранена: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
