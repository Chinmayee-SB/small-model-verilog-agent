"""Five known RTLLM v2 tasks run end to end with the offline stub model.

Checks that the pipeline runs, writes per-task logs, and that --resume skips
finished tasks. No model server, API key or network is needed.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
from pathlib import Path

import pytest

from rtl_harness.controllers.main_loop import HarnessConfig, HarnessController

REPO_ROOT = Path(__file__).resolve().parents[1]
KNOWN5 = ["JC_counter", "ROM", "adder_8bit", "adder_bcd", "RAM"]

pytestmark = pytest.mark.skipif(
    shutil.which("iverilog") is None, reason="needs Icarus Verilog"
)


@pytest.fixture()
def workdir(tmp_path, monkeypatch):
    # The harness uses repo-relative paths (data/, result/); run it in a temp
    # dir that points at the repo's data so results never land in the repo.
    (tmp_path / "data").symlink_to(REPO_ROOT / "data")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _config(**overrides) -> HarnessConfig:
    base = dict(
        model="stub",
        benchmark="RTLLM2",
        design_names=list(KNOWN5),
        run_id="known5",
        temperature=0.0,
        top_p=1.0,
        max_tokens=3072,
        enable_knowledge=False,
        enable_candidate_select=False,
        enable_wave_research=False,
        memory_mode="online",
    )
    base.update(overrides)
    return HarnessConfig(**base)


def test_known5_run_and_logs(workdir):
    results = HarnessController(_config()).run()

    assert set(results) == set(KNOWN5)
    for task_id, row in results.items():
        assert row["func_success"] == 1, task_id
        assert row["fail_stage"] == "pass"
        assert row["llm_calls"] >= 1
        assert row["completion_tokens"] > 0
        assert row["wall_seconds"] >= 0

    summary = list(csv.DictReader(open(workdir / "result" / "known5.csv")))
    assert {r["design_name"] for r in summary} == set(KNOWN5)
    assert all(r["fail_stage"] == "pass" for r in summary)

    tokens = list(csv.DictReader(open(workdir / "result" / "known5_token_usage.csv")))
    assert {r["task"] for r in tokens} >= set(KNOWN5)
    assert all(r["llm_seconds"] != "" for r in tokens)

    checkpoint = json.loads((workdir / "result" / "known5_checkpoint.json").read_text())
    assert checkpoint["finished_tasks"] == KNOWN5
    assert checkpoint["memory_mode"] == "online"
    # Online memory stores one lesson per solved task.
    assert len(checkpoint["success_insights"]) == len(KNOWN5)

    run_config = json.loads((workdir / "result" / "known5_run_config.json").read_text())
    assert run_config["harness_config"]["model"] == "stub"
    assert run_config["model_profile"]["backend"] == "stub"

    for task_id in KNOWN5:
        trace_dir = workdir / "result" / "harness_traces" / "known5" / task_id
        assert (trace_dir / "trace.jsonl").exists()
        best = (trace_dir / "best_code.v").read_text()
        assert "endmodule" in best and "```" not in best


def test_resume_skips_finished_tasks(workdir):
    HarnessController(_config()).run()
    usage = workdir / "result" / "known5_token_usage.csv"
    calls_before = len(usage.read_text().splitlines())

    results = HarnessController(_config(resume=True)).run()

    assert len(usage.read_text().splitlines()) == calls_before  # no new LLM calls
    assert all(r["func_success"] == 1 for r in results.values())


def test_frozen_memory_adds_nothing(workdir, monkeypatch):
    bank = workdir / "bank.jsonl"
    bank.write_text(
        json.dumps({"id": "l1", "text": "Use nonblocking assignments in clocked always blocks."}) + "\n"
    )
    monkeypatch.setattr(
        "rtl_harness.memory.bank.MemoryBank.retrieve",
        lambda self, query, token_cap, top_k=20, **kw: [
            type("L", (), {"id": e["id"], "text": e["text"], "score": 1.0})()
            for e in self.entries
        ],
    )
    HarnessController(
        _config(run_id="frozen", memory_mode="frozen", memory_bank=bank)
    ).run()
    checkpoint = json.loads((workdir / "result" / "frozen_checkpoint.json").read_text())
    assert checkpoint["success_insights"] == {}
    prompt = (
        workdir / "result" / "harness_traces" / "frozen" / "ROM" / "attempt_1" / "generation_prompt.md"
    ).read_text()
    assert "Use nonblocking assignments" in prompt
