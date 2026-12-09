"""Fast regression tests; no Ollama required."""
from __future__ import annotations

import os
import unittest

os.environ["EXAM_USE_LLM"] = "0"

from exam_prep.runtime import build_runtime, run_baseline, run_scenario  # noqa: E402
from exam_prep.tools import RubricGrader, TicketGenerator  # noqa: E402
from exam_prep.models import Question, Topic  # noqa: E402


class TestDataAndTools(unittest.TestCase):
    def test_topics_and_rag(self):
        runtime = build_runtime("medium", use_llm=False)
        self.assertEqual(len(runtime.topics), 5)
        self.assertEqual(runtime.rag.size, 10)
        hits = runtime.rag.search("изменяемый список и кортеж", topic_id="types", limit=2)
        self.assertTrue(hits)
        self.assertTrue(all(hit["topic_id"] == "types" for hit in hits))

    def test_rubric_differentiates_levels(self):
        question = Question(
            id="q",
            topic_id="types",
            difficulty="medium",
            text="Почему список нельзя использовать как ключ словаря?",
            answer_key="Список изменяемый и не хешируемый, поэтому не может быть ключом.",
            keywords=["список", "изменяемый", "хешируемый", "ключ"],
        )
        grader = RubricGrader()
        weak = grader.grade("Не помню, кажется, это про список.", question)
        strong = grader.grade(
            "Список изменяемый, у него нет стабильного хеша, поэтому он не хешируемый и не может быть ключом словаря.",
            question,
        )
        self.assertLess(weak.score, 4)
        self.assertGreaterEqual(strong.score, 7)

    def test_plan_and_ticket_coverage(self):
        runtime = build_runtime("medium", use_llm=False)
        from exam_prep.agents import PlannerAgent

        planner = PlannerAgent(runtime)
        assessment = {
            topic.id: {"difficulty": topic.base_difficulty, "importance": topic.base_importance, "rationale": "test"}
            for topic in runtime.topics
        }
        plan = planner.build_plan(runtime.topics, assessment, 5, 2.0, "medium")
        study = [item for item in plan.items if item.kind == "study"]
        self.assertEqual(len(study), 5)
        self.assertAlmostEqual(sum(item.hours for item in study), plan.study_hours, places=1)
        bank = {topic.id: runtime.curated[topic.id] for topic in runtime.topics}
        generator = TicketGenerator()
        final = generator.final_ticket(bank, runtime.topics)
        self.assertEqual(len(final.questions), 5)
        self.assertEqual(len({question.topic_id for question in final.questions}), 5)
        variants = generator.variants(bank, runtime.topics)
        self.assertEqual(len(variants), 3)
        self.assertTrue(all(len(variant.questions) == 5 for variant in variants))


class TestGraph(unittest.TestCase):
    def test_medium_scenario_completes(self):
        result = run_scenario("medium", days_until_exam=5, hours_per_day=2, use_llm=False)
        state = result["state"]
        self.assertEqual(state["status"], "finished")
        self.assertEqual(len(state["final_answers"]), 5)
        self.assertEqual(len(state["topic_results"]), 5)
        self.assertIn("average", state["final_result"])

    def test_weak_scenario_triggers_adaptive_plan(self):
        result = run_scenario("weak", days_until_exam=5, hours_per_day=2, use_llm=False)
        state = result["state"]
        self.assertGreaterEqual(state["replan_count"], 1)
        self.assertGreater(state["plan"]["version"], 1)
        self.assertGreaterEqual(len(state["explanations"]), 2)

    def test_strong_scenario_passes_all(self):
        result = run_scenario("strong", days_until_exam=5, hours_per_day=2, use_llm=False)
        state = result["state"]
        passed = [item for item in state["topic_results"] if item["status"] == "passed"]
        self.assertEqual(len(passed), 5)
        self.assertGreaterEqual(state["final_result"]["average"], 8.5)

    def test_baseline_is_one_agent(self):
        baseline = run_baseline("medium", days_until_exam=5, hours_per_day=2, use_llm=False)
        self.assertEqual(baseline["mode"], "single-agent")
        self.assertEqual(baseline["calls"], 0)
        self.assertIn("predicted_average", baseline)


if __name__ == "__main__":
    unittest.main()
