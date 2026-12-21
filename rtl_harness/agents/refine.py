from __future__ import annotations

from pathlib import Path


class RefineAgent:
    def run(
        self,
        *,
        task_id: str,
        spec: str,
        rtl_code: str,
        model: str,
        code_path: Path,
        use_knowledge: bool,
        benchmark: str,
        fixed_context: str = "",
        repair_context: str = "",
        syntax_locked: bool = False,
        knowledge_allowed: bool = True,
    ) -> str:
        from refine import getMyRefine

        try:
            refined = getMyRefine(
                task_id,
                spec,
                rtl_code,
                model,
                result_code_path=str(code_path),
                use_knowledge=use_knowledge,
                benchmark=benchmark,
                fixed_context=fixed_context,
                repair_context=repair_context,
                syntax_locked=syntax_locked,
                knowledge_allowed=knowledge_allowed,
            )
        except Exception as exc:  # noqa: BLE001 - evaluator can provide objective feedback
            print(f"[Refine fallback] refinement failed: {type(exc).__name__}: {exc}")
            return rtl_code
        if not refined or "endmodule" not in refined:
            print("[Refine fallback] refined response was empty or incomplete; using pre-refine RTL.")
            return rtl_code
        return refined
