"""Phase 3 dev benchmark: references pass, a planted bug fails.

data/VDB_DEV is generated from VerilogDB (not in git), so these tests skip
when it has not been built (scripts/phase3/make_dev_benchmark.py).
"""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DEV = REPO_ROOT / "data" / "VDB_DEV"
sys.path.insert(0, str(REPO_ROOT / "scripts" / "phase3"))

pytestmark = pytest.mark.skipif(
    shutil.which("iverilog") is None or not DEV.exists(), reason="needs Icarus and data/VDB_DEV"
)


def _tasks(n=5):
    return sorted(p.name for p in DEV.iterdir() if p.is_dir())[:n]


def _ref(task: str) -> str:
    code = (REPO_ROOT / "data" / "VDB_DEV_WAVE" / task / f"verified_{task}.v").read_text()
    return re.sub(r"\bmodule\s+verified_", "module ", code, count=1)


def test_references_pass_scoring_testbench(tmp_path):
    from rtl_harness.benchmarks import BenchmarkRegistry
    from rtl_harness.evaluators.registry import EvaluatorRegistry

    loader = BenchmarkRegistry().loader("VDB_DEV")
    scorer = EvaluatorRegistry().scoring_evaluator("VDB_DEV")
    for task in _tasks():
        code = _ref(task)
        path = tmp_path / f"{task}.v"
        path.write_text(code)
        res = scorer.evaluate(loader.load_task(task), path, code)
        assert res.function_pass, (task, res.sim_log[-500:])


def test_difftb_catches_planted_bug():
    import difftb

    for task in _tasks(20):
        code = _ref(task)
        mutant = re.sub(r"\+ *1\b", "+ 2", code, count=1)
        if mutant == code:
            continue
        res = difftb.simulate(code, mutant, task)
        if res.get("why") == "compile":
            continue
        assert not res["ok"], task
        return
    pytest.skip("no task with a '+ 1' to mutate")
