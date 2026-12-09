"""Multi-agent exam preparation system on LangGraph + Ollama."""
from __future__ import annotations

import sys
from pathlib import Path

_DEPS = Path(__file__).resolve().parents[2] / ".deps"
if _DEPS.exists() and str(_DEPS) not in sys.path:
    sys.path.insert(0, str(_DEPS))

from .graph import build_graph, graph_mermaid, run_exam
from .runtime import build_runtime, run_baseline, run_scenario
from .models import ExamState

__all__ = [
    "ExamState",
    "build_graph",
    "build_runtime",
    "graph_mermaid",
    "run_baseline",
    "run_exam",
    "run_scenario",
]
