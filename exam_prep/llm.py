"""Local Ollama client with JSON parsing, retries and a durable response cache."""
from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .config import (
    CACHE_DIR,
    LLM_NUM_CTX,
    LLM_NUM_THREAD,
    LLM_TEMPERATURE,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    USE_LLM,
)


@dataclass
class LLMResponse:
    data: Any
    source: str
    latency_ms: int
    raw: str = ""
    error: str = ""

    @property
    def used_llm(self) -> bool:
        return self.source == "llm"

    @property
    def used_cache(self) -> bool:
        return self.source == "cache"


def extract_json(text: str) -> Any:
    """Parse JSON even if the model wrapped it in prose or code fences."""
    cleaned = (text or "").strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    starts = [index for index in (cleaned.find("{"), cleaned.find("[")) if index >= 0]
    if not starts:
        raise ValueError("no JSON object in model output")
    start = min(starts)
    end = max(cleaned.rfind("}"), cleaned.rfind("]"))
    if end <= start:
        raise ValueError("unbalanced JSON in model output")
    return json.loads(cleaned[start:end + 1])


class LLMService:
    """Thin layer around ChatOllama.

    The cache is deliberate: a 7B model on CPU can take tens of seconds per
    question, while demos and notebooks must be repeatable. Cache hits are
    reported separately from live model calls so the metrics stay honest.
    """

    def __init__(
        self,
        model: str = OLLAMA_MODEL,
        base_url: str = OLLAMA_BASE_URL,
        enabled: bool = USE_LLM,
        cache_path: Path | None = None,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.requested_enabled = enabled
        self.cache_path = cache_path or (CACHE_DIR / "llm_cache.json")
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache: dict[str, dict[str, Any]] = self._load_cache()
        self.available, self.health_error = self._check_health()
        self.enabled = bool(enabled and self.available)
        self.calls = 0
        self.cache_hits = 0
        self.fallbacks = 0
        self.last_error = ""

    def _load_cache(self) -> dict[str, dict[str, Any]]:
        if not self.cache_path.exists():
            return {}
        try:
            with self.cache_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            return payload if isinstance(payload, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _save_cache(self) -> None:
        temporary = self.cache_path.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(self.cache, handle, ensure_ascii=False, indent=2)
        temporary.replace(self.cache_path)

    def _check_health(self) -> tuple[bool, str]:
        try:
            with urllib.request.urlopen(f"{self.base_url}/api/tags", timeout=4) as response:
                payload = json.loads(response.read().decode("utf-8"))
            names = {item.get("name") for item in payload.get("models", [])}
            if self.model not in names:
                return False, f"model {self.model!r} not found; available: {sorted(names)}"
            return True, ""
        except Exception as exc:  # noqa: BLE001 - health probe must never crash a demo
            return False, f"{type(exc).__name__}: {exc}"

    def info(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "base_url": self.base_url,
            "available": self.available,
            "enabled": self.enabled,
            "health_error": self.health_error,
            "cache_entries": len(self.cache),
        }

    def _key(self, task: str, system: str, user: str, temperature: float, num_predict: int) -> str:
        payload = json.dumps(
            {
                "task": task,
                "model": self.model,
                "system": system,
                "user": user,
                "temperature": temperature,
                "num_predict": num_predict,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _invoke(self, system: str, user: str, temperature: float, num_predict: int, json_mode: bool) -> str:
        from langchain_ollama import ChatOllama  # imported lazily for offline fallback

        kwargs: dict[str, Any] = {
            "model": self.model,
            "base_url": self.base_url,
            "temperature": temperature,
            "num_ctx": LLM_NUM_CTX,
            "num_predict": num_predict,
            "keep_alive": "30m",
        }
        if LLM_NUM_THREAD:
            kwargs["num_thread"] = LLM_NUM_THREAD
        if json_mode:
            kwargs["format"] = "json"
        llm = ChatOllama(**kwargs)
        response = llm.invoke([("system", system), ("human", user)])
        return str(response.content)

    def generate_json(
        self,
        task: str,
        system: str,
        user: str,
        fallback: Callable[[], Any],
        num_predict: int = 320,
        temperature: float | None = None,
    ) -> LLMResponse:
        temperature = LLM_TEMPERATURE if temperature is None else temperature
        key = self._key(task, system, user, temperature, num_predict)
        if key in self.cache:
            self.cache_hits += 1
            entry = self.cache[key]
            return LLMResponse(
                data=entry["data"],
                source="cache",
                latency_ms=0,
                raw=entry.get("raw", ""),
            )
        if not self.enabled:
            self.fallbacks += 1
            return LLMResponse(
                data=fallback(),
                source="fallback",
                latency_ms=0,
                error=self.health_error or "LLM disabled",
            )

        started = time.perf_counter()
        self.calls += 1
        try:
            raw = self._invoke(system, user, temperature, num_predict, json_mode=True)
            data = extract_json(raw)
            latency = int((time.perf_counter() - started) * 1000)
            self.cache[key] = {
                "task": task,
                "model": self.model,
                "data": data,
                "raw": raw[:4000],
                "latency_ms": latency,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            self._save_cache()
            return LLMResponse(data=data, source="llm", latency_ms=latency, raw=raw)
        except Exception as exc:  # noqa: BLE001 - fallback is part of the contract
            self.fallbacks += 1
            self.last_error = f"{type(exc).__name__}: {exc}"
            return LLMResponse(
                data=fallback(),
                source="fallback",
                latency_ms=int((time.perf_counter() - started) * 1000),
                error=self.last_error,
            )

    def generate_text(
        self,
        task: str,
        system: str,
        user: str,
        fallback: Callable[[], str],
        num_predict: int = 220,
        temperature: float | None = None,
    ) -> LLMResponse:
        temperature = LLM_TEMPERATURE if temperature is None else temperature
        key = self._key(task, system, user, temperature, num_predict)
        if key in self.cache:
            self.cache_hits += 1
            entry = self.cache[key]
            return LLMResponse(data=entry["data"], source="cache", latency_ms=0, raw=entry.get("raw", ""))
        if not self.enabled:
            self.fallbacks += 1
            return LLMResponse(data=fallback(), source="fallback", latency_ms=0, error=self.health_error)
        started = time.perf_counter()
        self.calls += 1
        try:
            raw = self._invoke(system, user, temperature, num_predict, json_mode=False)
            data = raw.strip()
            latency = int((time.perf_counter() - started) * 1000)
            self.cache[key] = {
                "task": task,
                "model": self.model,
                "data": data,
                "raw": raw[:4000],
                "latency_ms": latency,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            self._save_cache()
            return LLMResponse(data=data, source="llm", latency_ms=latency, raw=raw)
        except Exception as exc:  # noqa: BLE001
            self.fallbacks += 1
            self.last_error = f"{type(exc).__name__}: {exc}"
            return LLMResponse(
                data=fallback(),
                source="fallback",
                latency_ms=int((time.perf_counter() - started) * 1000),
                error=self.last_error,
            )

    def stats_snapshot(self) -> dict[str, int]:
        return {
            "llm_calls": self.calls,
            "cache_hits": self.cache_hits,
            "fallbacks": self.fallbacks,
        }
