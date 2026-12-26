from __future__ import annotations

import csv
import inspect
import os
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, Optional


_FIELDNAMES = [
    "timestamp",
    "run_id",
    "model",
    "benchmark",
    "task",
    "phase",
    "spec_source",
    "image_count",
    "sampling_seed",
    "caller",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "llm_seconds",
    "finish_reason",
    "prompt_cache_hit_tokens",
    "prompt_cache_miss_tokens",
    "reasoning_tokens",
]

_state = threading.local()
_default_path = Path("result") / "token_usage.csv"
_task_totals: Dict[str, Dict[str, float]] = {}


def task_totals(task: str) -> Dict[str, float]:
    """Per-task sums of LLM calls, tokens and seconds since the process started."""
    return dict(_task_totals.get(task, {"llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "llm_seconds": 0.0, "calls_at_cap": 0}))


# DeepSeek Flash off-peak prices, USD per token (api-docs.deepseek.com, Dec 2026).
_DEEPSEEK_USD = {"hit": 0.003e-6, "miss": 0.15e-6, "out": 0.6e-6}


def current_task_usd() -> float:
    """Approximate paid-API spend of the task now running (0 for local models)."""
    task = str(getattr(_state, "context", {}).get("task", ""))
    return float(_task_totals.get(task, {}).get("usd", 0.0))


def configure_token_tracker(path: str | Path, **context: Any) -> None:
    """Set output CSV path and optional default context for subsequent LLM calls."""

    _state.path = Path(path)
    if not hasattr(_state, "context"):
        _state.context = {}
    _state.context.update({k: v for k, v in context.items() if v is not None})


def set_token_context(**context: Any) -> None:
    if not hasattr(_state, "context"):
        _state.context = {}
    _state.context.update({k: v for k, v in context.items() if v is not None})


@contextmanager
def token_context(**context: Any) -> Iterator[None]:
    previous = dict(getattr(_state, "context", {}))
    set_token_context(**context)
    try:
        yield
    finally:
        _state.context = previous


def _usage_value(usage: Any, key: str) -> int:
    if usage is None:
        return 0
    if isinstance(usage, dict):
        return int(usage.get(key, 0) or 0)
    return int(getattr(usage, key, 0) or 0)


def _caller_name() -> str:
    for frame in inspect.stack()[2:]:
        module = inspect.getmodule(frame.frame)
        module_name = module.__name__ if module else Path(frame.filename).stem
        if module_name not in {"token_tracker", "utils"}:
            return f"{module_name}.{frame.function}"
    return ""


def log_token_usage(
    *,
    model: str,
    usage: Any,
    phase: Optional[str] = None,
    seconds: Optional[float] = None,
    finish_reason: Optional[str] = None,
    **context: Any,
) -> None:
    """Append one token-usage row. Missing usage fields are recorded as 0."""

    path = Path(os.environ.get("TOKEN_USAGE_CSV", str(getattr(_state, "path", _default_path))))
    merged: Dict[str, Any] = dict(getattr(_state, "context", {}))
    merged.update({k: v for k, v in context.items() if v is not None})
    if phase is not None:
        merged["phase"] = phase

    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_id": merged.get("run_id", ""),
        "model": model,
        "benchmark": merged.get("benchmark", ""),
        "task": merged.get("task", ""),
        "phase": merged.get("phase", ""),
        "spec_source": merged.get("spec_source", ""),
        "image_count": merged.get("image_count", ""),
        "sampling_seed": merged.get("sampling_seed", ""),
        "caller": _caller_name(),
        "prompt_tokens": _usage_value(usage, "prompt_tokens"),
        "completion_tokens": _usage_value(usage, "completion_tokens"),
        "total_tokens": _usage_value(usage, "total_tokens"),
        "llm_seconds": "" if seconds is None else round(seconds, 2),
        "finish_reason": finish_reason or "",
        # DeepSeek's API reports cache hits/misses (billed differently) and
        # thinking tokens; other backends leave these at 0.
        "prompt_cache_hit_tokens": _usage_value(usage, "prompt_cache_hit_tokens"),
        "prompt_cache_miss_tokens": _usage_value(usage, "prompt_cache_miss_tokens"),
        "reasoning_tokens": _usage_value(
            getattr(usage, "completion_tokens_details", None)
            if not isinstance(usage, dict) else usage.get("completion_tokens_details"),
            "reasoning_tokens",
        ),
    }
    totals = _task_totals.setdefault(
        str(row["task"]),
        {"llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "llm_seconds": 0.0, "calls_at_cap": 0},
    )
    totals["llm_calls"] += 1
    totals["prompt_tokens"] += row["prompt_tokens"]
    totals["completion_tokens"] += row["completion_tokens"]
    totals["llm_seconds"] += seconds or 0.0
    totals["calls_at_cap"] += int(finish_reason == "length")
    if str(model).startswith("deepseek"):
        totals["usd"] = totals.get("usd", 0.0) + (
            row["prompt_cache_hit_tokens"] * _DEEPSEEK_USD["hit"]
            + row["prompt_cache_miss_tokens"] * _DEEPSEEK_USD["miss"]
            + row["completion_tokens"] * _DEEPSEEK_USD["out"]
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    fieldnames = _FIELDNAMES
    if not write_header:
        # Keep appending in the file's own column layout (older runs lack the
        # newer columns), so a resumed run never misaligns rows.
        with path.open(newline="", encoding="utf-8") as existing:
            fieldnames = next(csv.reader(existing), _FIELDNAMES) or _FIELDNAMES
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)
