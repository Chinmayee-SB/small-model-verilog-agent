"""Precompute each frozen bank's lesson ranking for every task of a benchmark.

Writes data/banks/<bank>.rank.json (sha256(task spec) -> [[id, score], ...]).
MemoryBank uses it instead of embedding at run time, so 32 parallel Kaggle
workers do not each load the embedding model (that ran the host out of RAM
and killed a vLLM server on 2026-12-30). Rerun after changing a bank.

  python scripts/phase5/precompute_retrieval.py --benchmark VDB_DEV
"""
import argparse, json, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from rtl_harness.benchmarks.registry import BenchmarkRegistry  # noqa: E402
from rtl_harness.memory.bank import MemoryBank  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", action="append", required=True)
    ap.add_argument("--banks", nargs="*", default=None)
    ap.add_argument("--top-k", type=int, default=20)
    a = ap.parse_args()
    banks = [Path(b) for b in a.banks] if a.banks else sorted((REPO / "data/banks").glob("m*.jsonl"))
    reg = BenchmarkRegistry()
    specs = []
    for bm in a.benchmark:
        loader = reg.loader(bm)
        specs += [loader.load_task(t).spec for t in loader.list_tasks()]
    for bp in banks:
        bank = MemoryBank(bp)
        out = bp.with_suffix(".rank.json")
        table = json.loads(out.read_text()) if out.exists() else {}
        bank._rank = {}  # rank fresh, not from the old file
        for s in specs:
            table[bank.query_key(s)] = [[e["id"], round(float(sc), 6)] for sc, e in bank.rank(s, a.top_k)]
        out.write_text(json.dumps(table))
        print(f"{bp.name}: {len(table)} queries -> {out.name}")


if __name__ == "__main__":
    main()
