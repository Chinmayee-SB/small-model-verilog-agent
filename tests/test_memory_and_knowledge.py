from __future__ import annotations

import importlib.util
from pathlib import Path

from rtl_harness.memory.bank import approx_tokens, cap_lessons, format_lessons

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cap_lessons_keeps_newest_within_budget():
    lessons = [(f"t{i}", "x" * 400) for i in range(5)]  # ~100 tokens each
    kept = cap_lessons(lessons, token_cap=250)
    assert [lid for lid, _ in kept] == ["t3", "t4"]
    assert sum(approx_tokens(t) for _, t in kept) <= 250


def test_format_lessons_empty_and_nonempty():
    assert format_lessons([]) == ""
    block = format_lessons([("a", "Reset every register.")])
    assert "[Lessons from memory]" in block and "Reset every register." in block


def test_knowledge_chunking_overlaps():
    kb = _load_script("build_knowledge_index")
    words = " ".join(f"w{i}" for i in range(1000))
    chunks = kb.chunk(words, words=350, overlap=50)
    assert all(len(c.split()) <= 350 for c in chunks)
    assert chunks[0].split()[-50:] == chunks[1].split()[:50]
    assert chunks[-1].split()[-1] == "w999"


def test_random_retrieval_is_seeded_and_capped(tmp_path):
    import json
    from rtl_harness.memory.bank import MemoryBank

    bank = tmp_path / "b.jsonl"
    bank.write_text("".join(json.dumps({"id": f"l{i}", "text": "y" * 400}) + "\n" for i in range(10)))
    mb = MemoryBank(bank)
    a = [l.id for l in mb.retrieve("spec A", token_cap=250, mode="random", seed=1)]
    assert len(a) == 2
    assert a == [l.id for l in mb.retrieve("spec A", token_cap=250, mode="random", seed=1)]
    picks = {tuple(l.id for l in mb.retrieve(f"spec {i}", 250, mode="random", seed=1)) for i in range(8)}
    assert len(picks) > 1
