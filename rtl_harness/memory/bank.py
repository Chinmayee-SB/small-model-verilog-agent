"""Frozen memory banks (M1–M6) with a fixed retrieved-token budget.

A bank is a JSONL file, one lesson per line:

    {"id": "...", "text": "lesson text", "design_class": "fsm",
     "bug_class": "reset", "source": "deepseek-flash", "verified": true}

Only "id" and "text" are required. Lessons are ranked by embedding similarity
to the task spec and added until the token budget is used up, so every memory
condition gets the same amount of context.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from rtl_harness.core.embeddings import VectorStore


def approx_tokens(text: str) -> int:
    # ~4 characters per token for English/Verilog with the Qwen tokenizer.
    return max(1, len(text) // 4)


@dataclass
class RetrievedLesson:
    id: str
    text: str
    score: float


class MemoryBank:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.entries = [
            json.loads(line)
            for line in self.path.read_text(encoding="utf-8").split("\n")
            if line.strip()
        ]
        for i, e in enumerate(self.entries):
            e.setdefault("id", f"lesson_{i}")
            if not str(e.get("text", "")).strip():
                raise ValueError(f"{self.path}: entry {e['id']} has no text")
        self._store: Optional[VectorStore] = None
        # Optional precomputed ranking (<bank>.rank.json, from
        # scripts/phase5/precompute_retrieval.py): sha256(query) -> [[id, score]].
        # Lets parallel workers skip loading the embedding model.
        rank_path = self.path.with_suffix(".rank.json")
        self._rank = json.loads(rank_path.read_text()) if rank_path.exists() else {}
        self._by_id = {e["id"]: e for e in self.entries}

    @staticmethod
    def query_key(query: str) -> str:
        return hashlib.sha256(query.encode("utf-8")).hexdigest()

    def rank(self, query: str, top_k: int = 20) -> list[tuple[float, dict]]:
        cached = self._rank.get(self.query_key(query))
        if cached is not None:
            return [(score, self._by_id[i]) for i, score in cached[:top_k]]
        return list(self._index().query(query, top_k=top_k))

    def _index(self) -> VectorStore:
        if self._store is None:
            self._store = VectorStore.build(self.entries, text_key="text")
        return self._store

    def retrieve(
        self, query: str, token_cap: int, top_k: int = 20, mode: str = "similar", seed: int = 1
    ) -> list[RetrievedLesson]:
        """mode "similar" ranks by embedding similarity; "random" (M6) takes
        lessons in an order fixed by the query and seed, ignoring relevance,
        under the same token cap."""
        if not self.entries or token_cap <= 0:
            return []
        if mode == "random":
            h = hashlib.sha256(f"{seed}:{query}".encode()).hexdigest()
            order = list(self.entries)
            random.Random(int(h[:16], 16)).shuffle(order)
            ranked = [(0.0, e) for e in order]
        elif mode == "similar":
            ranked = self.rank(query, top_k=top_k)
        else:
            raise ValueError(f"unknown retrieval mode {mode!r}")
        picked, used = [], 0
        for score, entry in ranked:
            cost = approx_tokens(entry["text"])
            if used + cost > token_cap:
                continue
            picked.append(RetrievedLesson(entry["id"], entry["text"].strip(), score))
            used += cost
        return picked


def cap_lessons(lessons: list[tuple[str, str]], token_cap: int) -> list[tuple[str, str]]:
    """Keep (id, text) pairs, newest last, within token_cap (drops oldest first)."""
    kept, used = [], 0
    for lesson_id, text in reversed(lessons):
        cost = approx_tokens(text)
        if used + cost > token_cap:
            continue
        kept.append((lesson_id, text))
        used += cost
    return list(reversed(kept))


def format_lessons(lessons: list[tuple[str, str]]) -> str:
    if not lessons:
        return ""
    lines = [
        "\n[Lessons from memory]",
        "These lessons come from other, previously solved design tasks. Use them only when relevant; do not copy unrelated RTL.",
    ]
    lines += [f"- {text}" for _, text in lessons]
    return "\n".join(lines) + "\n"


def export_bank(success_insights: dict[str, tuple[str, str]], path: Path, source: str) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for task_id, (_, text) in success_insights.items():
            if (text or "").strip():
                f.write(json.dumps({"id": task_id, "text": text.strip(), "source": source}, ensure_ascii=False) + "\n")
                n += 1
    return n
