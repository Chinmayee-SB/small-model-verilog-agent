"""Offline stand-in for an LLM, used by the test suite.

Answers every request with the task's reference design in a ```verilog block,
so the whole harness (retrieval off) can run end to end with no model server.
Select it with a profile whose backend is "stub".
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]


def _reference(task: str, benchmark: str) -> str:
    if benchmark in {"RTLLM2", "RTLLM"}:
        path = REPO_ROOT / "data" / "RTLLM_v2" / task / f"verified_{task}.v"
        code = path.read_text(encoding="utf-8")
        return re.sub(rf"\bmodule\s+verified_{re.escape(task)}\b", f"module {task}", code)
    if benchmark in ("VDB_DEV", "VDB_BUILD"):
        path = REPO_ROOT / "data" / f"{benchmark}_WAVE" / task / f"verified_{task}.v"
        return re.sub(r"\bmodule\s+verified_", "module ", path.read_text(encoding="utf-8"), count=1)
    if benchmark == "verilogEval":
        ref = REPO_ROOT / "data" / "verilog_Eval_v2" / "dataset_dumpall" / f"{task}_ref.sv"
        return re.sub(r"\bmodule\s+RefModule\b", "module TopModule", ref.read_text(encoding="utf-8"))
    return "module stub; endmodule"


class _Completions:
    def create(self, **kwargs):
        from token_tracker import _state

        ctx = dict(getattr(_state, "context", {}))
        try:
            code = _reference(str(ctx.get("task", "")), str(ctx.get("benchmark", "")))
        except FileNotFoundError:
            code = "module stub; endmodule"
        content = f"```verilog\n{code}\n```"
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=len(content) // 4, total_tokens=10 + len(content) // 4)
        message = SimpleNamespace(content=content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=usage)


class StubClient:
    def __init__(self) -> None:
        self.chat = SimpleNamespace(completions=_Completions())
