from __future__ import annotations

from pathlib import Path

from rtl_harness.benchmarks.base import BenchmarkLoader
from rtl_harness.core.task import HarnessTask


class RTLLMLoader(BenchmarkLoader):
    benchmark = "RTLLM"

    def __init__(self, root: Path = Path("data") / "RTLLM"):
        self.root = Path(root)

    def list_tasks(self) -> list[str]:
        if not self.root.exists():
            return []
        return sorted(
            path.name
            for path in self.root.iterdir()
            if path.is_dir() and (path / "design_description.txt").exists()
        )

    def load_task(self, task_id: str) -> HarnessTask:
        design_dir = self.root / task_id
        spec_path = design_dir / "design_description.txt"
        spec = spec_path.read_text(encoding="utf-8", errors="replace")
        return HarnessTask(
            task_id=task_id,
            benchmark=self.benchmark,
            spec=spec,
            design_dir=design_dir,
            prompt_path=spec_path,
        )


class RTLLM2Loader(RTLLMLoader):
    benchmark = "RTLLM2"

    def __init__(self, root: Path = Path("data") / "RTLLM_V2_WAVE"):
        super().__init__(root=root)



class VDBDevLoader(RTLLMLoader):
    """Phase 3 dev set built from VerilogDB (scripts/phase3/make_dev_benchmark.py).
    Same layout as RTLLM v2; the folder is generated locally and not in git."""

    benchmark = "VDB_DEV"

    def __init__(self, root: Path = Path("data") / "VDB_DEV"):
        super().__init__(root=root)


class VDBBuildLoader(RTLLMLoader):
    """A sample of the Phase 3 build split, same layout as VDB_DEV
    (make_dev_benchmark.py --name VDB_BUILD). Used only to build memory banks."""

    benchmark = "VDB_BUILD"

    def __init__(self, root: Path = Path("data") / "VDB_BUILD"):
        super().__init__(root=root)
