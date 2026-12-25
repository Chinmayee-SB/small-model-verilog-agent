from __future__ import annotations

from pathlib import Path

from rtl_harness.evaluators.base import Evaluator
from rtl_harness.evaluators.legacy import (
    IverilogVvpEvaluator,
    RTLLMEvaluator,
    RealBenchVerilatorEvaluator,
)


class EvaluatorRegistry:
    """Select the current project's concrete evaluator/backend automatically."""

    def debug_evaluator(self, benchmark: str) -> Evaluator:
        if benchmark == "RTLLM":
            return RTLLMEvaluator()
        if benchmark == "RTLLM2":
            return IverilogVvpEvaluator(
                "RTLLM",
                Path("data") / "RTLLM_V2_WAVE",
            )
        if benchmark in ("VDB_DEV", "VDB_BUILD"):
            return IverilogVvpEvaluator("RTLLM", Path("data") / f"{benchmark}_WAVE")
        if benchmark == "verilogEval":
            return IverilogVvpEvaluator("verilogEval")
        if benchmark == "realbench_module":
            return RealBenchVerilatorEvaluator("module")
        if benchmark == "realbench_system":
            return RealBenchVerilatorEvaluator("system")
        raise ValueError(f"Unsupported benchmark: {benchmark}")

    def scoring_evaluator(self, benchmark: str) -> Evaluator:
        """Return the evaluator used for reported final pass rates.

        RTLLM2 uses the corrected RTLLM_v2 self-checking harness for final
        scoring. Its waveform extension is reserved for iterative diagnosis.
        Other benchmarks use the same evaluator for debugging and scoring.
        """

        if benchmark == "RTLLM2":
            return IverilogVvpEvaluator(
                "RTLLM",
                Path("data") / "RTLLM_v2",
                include_reference=False,
            )
        if benchmark in ("VDB_DEV", "VDB_BUILD"):
            return IverilogVvpEvaluator("RTLLM", Path("data") / benchmark, include_reference=False)
        return self.debug_evaluator(benchmark)

    def evaluator(self, benchmark: str) -> Evaluator:
        """Backward-compatible alias for the iterative/debug evaluator."""

        return self.debug_evaluator(benchmark)

