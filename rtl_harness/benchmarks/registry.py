from __future__ import annotations

from pathlib import Path
from typing import Optional

from rtl_harness.benchmarks.base import BenchmarkLoader
from rtl_harness.benchmarks.realbench import RealBenchLoader
from rtl_harness.benchmarks.rtllm import RTLLM2Loader, RTLLMLoader, VDBBuildLoader, VDBDevLoader
from rtl_harness.benchmarks.verilog_eval import VerilogEvalLoader


class BenchmarkRegistry:
    """Factory for benchmark-specific task loaders."""

    def __init__(
        self,
        *,
        verilog_eval_dir: Path = Path("data") / "verilog_Eval_v2" / "dataset_dumpall",
        realbench_system: Optional[str] = None,
        realbench_spec_source: str = "original",
    ):
        self.verilog_eval_dir = Path(verilog_eval_dir)
        self.realbench_system = realbench_system
        self.realbench_spec_source = realbench_spec_source

    def loader(self, benchmark: str) -> BenchmarkLoader:
        if benchmark == "RTLLM":
            return RTLLMLoader()
        if benchmark == "RTLLM2":
            return RTLLM2Loader()
        if benchmark == "VDB_DEV":
            return VDBDevLoader()
        if benchmark == "VDB_BUILD":
            return VDBBuildLoader()
        if benchmark == "verilogEval":
            return VerilogEvalLoader(self.verilog_eval_dir)
        if benchmark == "realbench_module":
            return RealBenchLoader(
                "module",
                system=self.realbench_system,
                spec_source=self.realbench_spec_source,
            )
        if benchmark == "realbench_system":
            return RealBenchLoader("system", spec_source=self.realbench_spec_source)
        raise ValueError(f"Unsupported benchmark: {benchmark}")

