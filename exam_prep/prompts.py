"""Prompt templates for the local Ollama model."""
from __future__ import annotations

from typing import Any

from .models import Question, StudentProfile, Topic


def planner_prompt(topics: list[Topic]) -> tuple[str, str]:
    system = (
        "Ты Planner — методист экзамена по программированию на Python. "
        "Оцени каждую тему по сложности и важности для экзамена. "
        "Пиши по-русски. Верни только валидный JSON без markdown."
    )
    topic_lines = "\n".join(
        f"- id={topic.id}; тема={topic.name}; содержание={topic.summary}"
        for topic in topics
    )
    user = (
        "Оцени темы по шкале 1-5. Сложность — насколько трудно освоить тему. "
        "Важность — насколько она вероятна и полезна на экзамене.\n"
        f"{topic_lines}\n\n"
        'Формат: {"topics":[{"topic_id":"types","difficulty":2,"importance":5,'
        '"rationale":"краткое обоснование"}]}. Верни все темы.'
    )
    return system, user


def questioner_prompt(topic: Topic, rag_matches: list[dict[str, Any]]) -> tuple[str, str]:
    system = (
        "Ты Questioner — преподаватель Python, который составляет экзаменационные вопросы. "
        "Вопросы должны проверять понимание, а не угадывание одного слова. "
        "Пиши по-русски, используй точную терминологию Python 3. "
        "Верни только валидный JSON без markdown."
    )
    examples = "\n".join(
        f"- {match.get('text', '')}" for match in rag_matches[:2]
    ) or "Похожих вопросов нет."
    user = (
        f"Тема: {topic.name}.\n"
        f"Что важно проверить: {topic.summary}.\n"
        f"Похожие вопросы прошлых экзаменов (образец стиля, не копируй дословно):\n{examples}\n\n"
        "Составь ровно 3 вопроса: basic, medium, advanced. "
        "В basic проверь базовое определение или различие; в medium — механизм или типичную ошибку; "
        "в advanced — анализ кода, граничный случай или сравнение подходов. "
        "Для каждого вопроса дай эталонный ответ на 2-4 предложения и 4-7 ключевых терминов.\n"
        'Формат: {"questions":[{"difficulty":"basic","text":"...",'
        '"answer_key":"...","keywords":["...","..."]}]}'
    )
    return system, user


def explainer_prompt(topic: Topic, question: Question, answer: str, feedback: str, level: str) -> tuple[str, str]:
    system = (
        "Ты Explainer — терпеливый преподаватель. Объясняй просто, без снисходительности. "
        "Используй бытовую аналогию, короткий пример на Python и мнемонику. "
        "Пиши по-русски. Верни только валидный JSON без markdown."
    )
    user = (
        f"Студент уровня {level} не справился с вопросом по теме «{topic.name}».\n"
        f"Вопрос: {question.text}\n"
        f"Ответ студента: {answer}\n"
        f"Обратная связь Examiner: {feedback}\n\n"
        "Объясни тему заново: одно простое объяснение, одна аналогия, один короткий пример, "
        "мнемоника и типичная ошибка. Не повторяй текст вопроса дословно.\n"
        'Формат: {"simple":"...","analogy":"...","example":"...","mnemonic":"...","pitfall":"..."}'
    )
    return system, user


def feedback_prompt(question: Question, answer: str, score: float, missing: list[str]) -> tuple[str, str]:
    system = (
        "Ты Examiner. Дай краткую обратную связь студенту по-русски: 1-2 предложения, "
        "что получилось и что конкретно улучшить. Без оценок и без воды. "
        "Верни только JSON без markdown."
    )
    user = (
        f"Вопрос: {question.text}\n"
        f"Эталон: {question.answer_key}\n"
        f"Ответ: {answer}\n"
        f"Балл: {score}/10. Не раскрыты термины: {', '.join(missing[:4]) or 'нет'}.\n"
        'Формат: {"feedback":"..."}'
    )
    return system, user


def final_summary_prompt(
    student: StudentProfile,
    topic_results: list[dict[str, Any]],
    final_result: dict[str, Any],
) -> tuple[str, str]:
    system = (
        "Ты Examiner. Подведи итог экзамена по-русски: 2-4 предложения. "
        "Назови сильные стороны, слабые темы и что повторить. Без markdown. "
        "Верни только JSON."
    )
    results = "; ".join(
        f"{item['topic']}: {item['best_score']}/10 ({item['status']})" for item in topic_results
    )
    user = (
        f"Студент: {student.name} ({student.level}).\n"
        f"Результаты по темам: {results}.\n"
        f"Итоговый билет: {final_result.get('average')}/10, оценка {final_result.get('grade')}.\n"
        'Формат: {"feedback":"..."}'
    )
    return system, user


def single_agent_prompt(
    topics: list[Topic],
    student: StudentProfile,
    days_until_exam: int,
    hours_per_day: float,
) -> tuple[str, str]:
    system = (
        "Ты один универсальный агент-репетитор. У тебя нет отдельных ролей и цикла обратной связи. "
        "За один ответ составь план, придумай по одному вопросу на тему и предположи, как студент "
        "ответит и какой балл получит. Пиши по-русски. Верни только валидный JSON без markdown."
    )
    topic_lines = "\n".join(f"- {topic.name}: {topic.summary}" for topic in topics)
    user = (
        f"Студент: {student.name}, уровень {student.level}. "
        f"До экзамена {days_until_exam} дней по {hours_per_day} часов.\n"
        f"Темы:\n{topic_lines}\n\n"
        "Сделай компактный план на все темы, по одному вопросу на тему, предполагаемые ответы "
        "и баллы 0-10, итоговую оценку. Формат:\n"
        '{"plan":[{"topic":"...","hours":1.5}],'
        '"questions":[{"topic":"...","text":"...","predicted_score":6}],'
        '"predicted_average":6.0,"predicted_grade":"хорошо (4)","note":"..."}'
    )
    return system, user
