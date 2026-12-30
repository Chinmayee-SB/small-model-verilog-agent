from __future__ import annotations

import csv
import difflib
import hashlib
import json
import random
import re
import platform
import subprocess
import sys
import time
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

from token_tracker import configure_token_tracker, set_token_context, task_totals
from rtl_harness.core.sampling import configure_llm_sampling, llm_sampling_config

from rtl_harness.agents.candidate import CandidateSelectionAgent, extract_generation_code
from rtl_harness.agents.generation import InitialGenerationAgent
from rtl_harness.agents.insight import InsightAgent
from rtl_harness.agents.knowledge import KnowledgeAgent
from rtl_harness.agents.refine import RefineAgent
from rtl_harness.agents.reflection import ReflectionAgent
from rtl_harness.agents.wave_debug import WaveDebugAgentPair
from rtl_harness.benchmarks import BenchmarkRegistry
from rtl_harness.core.run_context import RunContext, make_run_id
from rtl_harness.core.model_config import get_profile
from rtl_harness.core.embeddings import embedding_model_name
from rtl_harness.core.task import AttemptRecord, EvaluationResult, HarnessTask
from rtl_harness.core.trace import TraceLogger
from rtl_harness.context import build_verification_contract
from rtl_harness.evaluators import EvaluatorRegistry
from rtl_harness.memory.store import JsonlMemoryStore
from rtl_harness.memory.bank import MemoryBank, cap_lessons, export_bank, format_lessons
from rtl_harness.multimodal import multimodal_context


@dataclass
class HarnessConfig:
    model: str = "deepseek-v4-flash"
    sampling_seed: int = 1
    temperature: float = 1.0
    top_p: float = 1.0
    max_tokens: int = 32768
    benchmark: str = "RTLLM2"
    design_names: Optional[list[str]] = None
    data_dir: Path = Path("data") / "verilog_Eval_v2" / "dataset_dumpall"
    realbench_system: Optional[str] = "aes"
    realbench_spec_source: str = "original"
    max_tasks: Optional[int] = None
    start_task: Optional[str] = None
    task_order: str = "original"
    task_seed: int = 0
    max_outer_iterations: int = 3
    max_wave_iterations: int = 3
    max_wave_calls_per_signature: int = 2
    wave_debug_mode: str = "pair"
    enable_knowledge: bool = True
    enable_candidate_select: bool = True
    enable_refine: bool = True
    enable_wave_debug: bool = True
    enable_reflection: bool = True
    enable_insight: bool = True
    enable_semantic_evidence: bool = True
    enable_wave_memory: bool = True
    enable_wave_research: bool = True
    accept_policy: str = "best"
    candidate_compatibility: str = "strict"
    realbench_contract: str = "strict"
    repair_base_policy: str = "best_syntax"
    max_local_patch_lines: int = 80
    max_local_patch_ratio: float = 0.25
    run_id: Optional[str] = None
    resume: bool = False
    stop_after_minutes: Optional[float] = None
    # Cross-task memory. online = VeriMA (lessons from solved tasks in this run
    # are added as the run goes); frozen = read-only bank, nothing is added;
    # off = no cross-task memory (M0).
    memory_mode: str = "online"
    memory_bank: Optional[Path] = None
    memory_token_cap: int = 600
    # "similar" = embedding retrieval; "random" = M6 control (same bank and cap)
    memory_retrieval: str = "similar"
    memory_export: Optional[Path] = None


def _slice_from_start_task(tasks: list[str], start_task: Optional[str]) -> list[str]:
    if not start_task:
        return tasks
    if start_task not in tasks:
        raise ValueError(f"--start_task {start_task!r} is not in selected tasks: {tasks}")
    return tasks[tasks.index(start_task) :]


def _apply_task_order(tasks: list[str], order: str, seed: int) -> list[str]:
    ordered = list(tasks)
    if order == "original":
        return ordered
    if order == "reverse":
        return list(reversed(ordered))
    if order == "random":
        rng = random.Random(seed)
        rng.shuffle(ordered)
        return ordered
    raise ValueError("task_order must be 'original', 'reverse', or 'random'")


def _format_success_insights(success_insights: dict[str, tuple[str, str]]) -> str:
    if not success_insights:
        return ""
    lines = [
        "\n[Prior successful design insights]",
        "The following concise insights were extracted from previously solved tasks in this run. Use them only when relevant; do not copy unrelated RTL.",
    ]
    for task_id, (_, insight_text) in list(success_insights.items())[-8:]:
        insight_text = (insight_text or "").strip()
        if insight_text:
            lines.append(f"- {task_id}: {insight_text}")
    if len(lines) <= 2:
        return ""
    return "\n".join(lines) + "\n"


def _fail_stage(result: dict) -> str:
    """Where the task ended up: pass, generation, syntax, function, function_after_debug."""
    if result.get("func_success"):
        return "pass"
    status = str(result.get("final_scoring_status", ""))
    if status in {"no_candidate_code", "not_run"}:
        return "generation"
    if not result.get("syntax_success"):
        return "syntax"
    return "function_after_debug" if result.get("entered_wave_debug") else "function"


def _code_hash(code: str) -> str:
    return hashlib.sha1(code.encode("utf-8", errors="replace")).hexdigest()[:12]


def _git_revision() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
    except Exception:  # noqa: BLE001 - provenance is best effort
        return ""


def _summarize_log(text: str, max_chars: int = 2000) -> str:
    text = text or ""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n[truncated]\n"


def _compile_error_count(result: EvaluationResult) -> int:
    text = result.compile_log or ""
    matches = re.findall(r"(?im)^(?:%Error|error[:\s])", text)
    return len(matches) if matches else int(not result.syntax_pass)


def _evaluation_rank(result: EvaluationResult) -> tuple[int, int, int, int, int]:
    mismatch_score = (
        -result.mismatch_count
        if result.mismatch_count is not None
        else -10**12
    )
    completed_evaluation = int(result.status != "error")
    return (
        int(result.function_pass),
        int(result.syntax_pass),
        completed_evaluation,
        mismatch_score if result.syntax_pass else -10**12,
        -_compile_error_count(result),
    )


def _failure_signature(result: EvaluationResult) -> str:
    text = result.sim_log or result.compile_log or ""
    relevant_lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if re.search(
            r"(?i)(mismatch|first mismatch|syntax_pass=|function_pass=|"
            r"^%Error|^error[:\s])",
            stripped,
        ):
            relevant_lines.append(stripped)
    payload = json.dumps(
        {
            "status": result.status,
            "syntax_pass": result.syntax_pass,
            "function_pass": result.function_pass,
            "mismatch_count": result.mismatch_count,
            "details": relevant_lines,
        },
        sort_keys=True,
        ensure_ascii=True,
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def _wave_debug_key(code: str, result: EvaluationResult) -> tuple[str, str]:
    return _code_hash(code), _failure_signature(result)


def _patch_size(before: str, after: str) -> tuple[int, float]:
    before_lines = before.splitlines()
    after_lines = after.splitlines()
    changed = 0
    for line in difflib.ndiff(before_lines, after_lines):
        if line.startswith("+ ") or line.startswith("- "):
            changed += 1
    denominator = max(len(before_lines), 40)
    return changed, changed / denominator


def _is_local_patch(
    before: str,
    after: str,
    *,
    max_changed_lines: int,
    max_changed_ratio: float,
) -> tuple[bool, int, float]:
    changed, ratio = _patch_size(before, after)
    allowed = changed <= max_changed_lines and ratio <= max_changed_ratio
    return allowed, changed, ratio


@dataclass
class BestAttempt:
    attempt_id: int
    phase: str
    code: str
    evaluation: EvaluationResult
    candidate_id: str


class HarnessController:
    """Main compatibility controller for the existing MeM RTL agent flow."""

    def __init__(self, config: HarnessConfig):
        self.config = config
        if config.accept_policy not in {"best", "last"}:
            raise ValueError("accept_policy must be 'best' or 'last'")
        if config.candidate_compatibility not in {"strict", "off"}:
            raise ValueError("candidate_compatibility must be 'strict' or 'off'")
        if config.realbench_contract not in {"strict", "off"}:
            raise ValueError("realbench_contract must be 'strict' or 'off'")
        if config.repair_base_policy not in {"best_syntax", "off"}:
            raise ValueError("repair_base_policy must be 'best_syntax' or 'off'")
        if config.max_local_patch_lines < 0:
            raise ValueError("max_local_patch_lines must be non-negative")
        if not 0.0 <= config.max_local_patch_ratio <= 1.0:
            raise ValueError("max_local_patch_ratio must be between 0 and 1")
        if config.max_wave_calls_per_signature <= 0:
            raise ValueError("max_wave_calls_per_signature must be positive")
        if config.wave_debug_mode not in {"pair", "single"}:
            raise ValueError("wave_debug_mode must be 'pair' or 'single'")
        if config.task_order not in {"original", "reverse", "random"}:
            raise ValueError("task_order must be 'original', 'reverse', or 'random'")
        if config.memory_mode not in {"online", "frozen", "off"}:
            raise ValueError("memory_mode must be 'online', 'frozen' or 'off'")
        if config.memory_retrieval not in {"similar", "random"}:
            raise ValueError("memory_retrieval must be 'similar' or 'random'")
        if config.memory_mode == "frozen" and config.memory_bank is None:
            raise ValueError("memory_mode 'frozen' needs memory_bank")
        self.memory_bank = (
            MemoryBank(config.memory_bank)
            if config.memory_bank is not None and config.memory_mode != "off"
            else None
        )
        if config.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if not 0.0 <= config.temperature <= 2.0:
            raise ValueError("temperature must be between 0 and 2")
        if not 0.0 < config.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if (
            config.benchmark in {"realbench_module", "realbench_system"}
            and
            config.realbench_spec_source == "multimodal"
            and "gemini-" not in config.model.lower()
        ):
            raise ValueError(
                "RealBench multimodal specifications require a Gemini model, "
                "for example --model gemini-2.5-flash"
            )
        self.benchmarks = BenchmarkRegistry(
            verilog_eval_dir=config.data_dir,
            realbench_system=None if config.realbench_system == "all" else config.realbench_system,
            realbench_spec_source=config.realbench_spec_source,
        )
        self.evaluators = EvaluatorRegistry()
        self.knowledge_agent = KnowledgeAgent()
        self.generation_agent = InitialGenerationAgent()
        self.candidate_agent = CandidateSelectionAgent()
        self.refine_agent = RefineAgent()
        self.reflection_agent = ReflectionAgent()
        self.insight_agent = InsightAgent()
        self.wave_agent = WaveDebugAgentPair()

    def selected_task_ids(self) -> list[str]:
        loader = self.benchmarks.loader(self.config.benchmark)
        tasks = self.config.design_names or loader.list_tasks()
        tasks = _apply_task_order(tasks, self.config.task_order, self.config.task_seed)
        tasks = _slice_from_start_task(tasks, self.config.start_task)
        if self.config.max_tasks is not None:
            if self.config.max_tasks <= 0:
                raise ValueError("max_tasks must be positive")
            tasks = tasks[: self.config.max_tasks]
        return tasks

    def run(self) -> dict[str, dict[str, object]]:
        task_ids = self.selected_task_ids()
        random.seed(self.config.sampling_seed)
        configure_llm_sampling(
            temperature=self.config.temperature,
            top_p=self.config.top_p,
            max_tokens=self.config.max_tokens,
            seed=self.config.sampling_seed,
        )
        run_id = self.config.run_id or make_run_id(
            self.config.model,
            self.config.benchmark,
            task_ids,
            datetime.now().strftime("%m%d_%H%M%S"),
        )
        context = RunContext(
            model=self.config.model,
            benchmark=self.config.benchmark,
            run_id=run_id,
        )
        context.code_dir().mkdir(parents=True, exist_ok=True)
        resumed = self._load_resume_state(context) if self.config.resume else None
        if resumed is None:
            self._write_run_config(context, task_ids)
        configure_token_tracker(
            context.token_usage_path(),
            run_id=run_id,
            model=self.config.model,
            benchmark=self.config.benchmark,
            sampling_seed=self.config.sampling_seed,
        )

        results: dict[str, dict[str, object]] = {
            task_id: {
                "syntax_success": 0,
                "func_success": 0,
                "debug_syntax_success": 0,
                "debug_func_success": 0,
                "entered_wave_debug": 0,
                "recovered_by_wave_debug": 0,
                "outer_attempts": 0,
                "wave_debug_iter": 0,
                "last_wave_debug_iter": 0,
                "total_wave_debug_iter": 0,
                "num_wave_debug_calls": 0,
            }
            for task_id in task_ids
        }
        success_insights: dict[str, tuple[str, str]] = {}
        finished: list[str] = []
        if resumed is not None:
            finished = [t for t in resumed["finished_tasks"] if t in results]
            for t in finished:
                results[t] = resumed["result_dic"][t]
            success_insights.update(
                {k: tuple(v) for k, v in resumed["success_insights"].items()}
            )
            print(
                f"[resume] {context.run_id}: {len(finished)} of {len(task_ids)} "
                "tasks already done, skipping them"
            )
        self._finished_tasks = list(finished)
        self._success_insights_ref = success_insights

        run_started = time.monotonic()
        for task_id in task_ids:
            if task_id in finished:
                continue
            if (
                self.config.stop_after_minutes is not None
                and time.monotonic() - run_started > self.config.stop_after_minutes * 60
            ):
                print(
                    f"[time limit] {self.config.stop_after_minutes} min reached; "
                    f"stopping before {task_id}. Rerun with --resume to continue."
                )
                break
            task_started = time.monotonic()
            task = self.benchmarks.loader(self.config.benchmark).load_task(task_id)
            set_token_context(
                task=task.task_id,
                phase="",
                spec_source=task.metadata.get("realbench_spec_source", ""),
                image_count=len(task.attachments),
            )
            task_trace = TraceLogger(context.trace_dir(task.task_id))
            memory = JsonlMemoryStore(context.trace_dir(task.task_id) / "memory.jsonl")
            task_trace.event("task_start", task=task)
            if task.attachments:
                task_trace.write_artifact("multimodal_spec.md", task.spec)
                task_trace.write_artifact(
                    "multimodal_request_manifest.json",
                    json.dumps(
                        {
                            "model": self.config.model,
                            "spec_source": task.metadata.get(
                                "realbench_spec_source"
                            ),
                            "images": [
                                attachment.to_manifest()
                                for attachment in task.attachments
                            ],
                            "unresolved_images": task.metadata.get(
                                "unresolved_images", []
                            ),
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                )
            with multimodal_context(task.attachments):
                task_result = self._run_task(
                    task,
                    context,
                    task_trace,
                    memory,
                    success_insights,
                )
            task_result["wall_seconds"] = round(time.monotonic() - task_started, 1)
            totals = task_totals(task.task_id)
            task_result.update(
                {
                    "llm_calls": int(totals["llm_calls"]),
                    "prompt_tokens": int(totals["prompt_tokens"]),
                    "completion_tokens": int(totals["completion_tokens"]),
                    "llm_seconds": round(totals["llm_seconds"], 1),
                    "calls_at_cap": int(totals["calls_at_cap"]),
                    "fail_stage": _fail_stage(task_result),
                }
            )
            results[task.task_id] = task_result
            self._finished_tasks.append(task.task_id)
            self._save_checkpoint(context, results, finished_task=task.task_id)
            task_trace.event("task_end", result=task_result)

        self._write_summary_csv(context, results)
        if self.config.memory_export is not None:
            n = export_bank(success_insights, self.config.memory_export, source=self.config.model)
            print(f"[memory] exported {n} lessons to {self.config.memory_export}")
        return results

    def _run_task(
        self,
        task: HarnessTask,
        context: RunContext,
        trace: TraceLogger,
        memory: JsonlMemoryStore,
        success_insights: dict[str, tuple[str, str]],
    ) -> dict[str, object]:
        code_path = context.code_path(task.task_id)
        reflections: list[str] = []
        wave_debug_iter = 0
        total_wave_debug_iter = 0
        num_wave_debug_calls = 0
        entered_wave_debug = False
        outer_attempts = 0
        final_eval: EvaluationResult | None = None
        history = ""
        best_attempt: BestAttempt | None = None
        debug_evaluator = self.evaluators.debug_evaluator(task.benchmark)
        scoring_evaluator = self.evaluators.scoring_evaluator(task.benchmark)
        wave_failure_attempts: dict[tuple[str, str], int] = {}
        wave_failure_history: dict[
            tuple[str, str],
            list[dict],
        ] = {}
        verification_contract = (
            build_verification_contract(task)
            if self.config.realbench_contract == "strict"
            else None
        )
        fixed_context = (
            verification_contract.text
            if verification_contract and verification_contract.available
            else ""
        )
        if fixed_context:
            trace.write_artifact("verification_contract.md", fixed_context)
            trace.event(
                "verification_contract",
                verification_dir=str(verification_contract.verification_dir),
                required_includes=verification_contract.required_includes,
                macros=verification_contract.macros,
                modules=[module.name for module in verification_contract.modules],
            )

        def consider_attempt(
            *,
            attempt_id: int,
            phase: str,
            code: str,
            evaluation: EvaluationResult,
            candidate_id: str,
        ) -> bool:
            nonlocal best_attempt
            current = BestAttempt(
                attempt_id=attempt_id,
                phase=phase,
                code=code,
                evaluation=deepcopy(evaluation),
                candidate_id=candidate_id,
            )
            accepted = (
                self.config.accept_policy == "last"
                or best_attempt is None
                or _evaluation_rank(current.evaluation)
                > _evaluation_rank(best_attempt.evaluation)
            )
            if accepted:
                previous = best_attempt
                best_attempt = current
                trace.event(
                    "candidate_accepted",
                    attempt_id=attempt_id,
                    phase=phase,
                    candidate_id=candidate_id,
                    rank=_evaluation_rank(current.evaluation),
                    previous_attempt_id=previous.attempt_id if previous else None,
                    previous_phase=previous.phase if previous else None,
                )
                memory.append(
                    "accept_policy",
                    {
                        "task_id": task.task_id,
                        "attempt_id": attempt_id,
                        "phase": phase,
                        "decision": "accepted",
                        "rank": _evaluation_rank(current.evaluation),
                    },
                )
                trace.write_artifact("best_code.v", code)
                return True

            trace.event(
                "candidate_rejected",
                attempt_id=attempt_id,
                phase=phase,
                candidate_id=candidate_id,
                rank=_evaluation_rank(current.evaluation),
                best_attempt_id=best_attempt.attempt_id,
                best_phase=best_attempt.phase,
                best_rank=_evaluation_rank(best_attempt.evaluation),
            )
            memory.append(
                "accept_policy",
                {
                    "task_id": task.task_id,
                    "attempt_id": attempt_id,
                    "phase": phase,
                    "decision": "rejected",
                    "rank": _evaluation_rank(current.evaluation),
                    "best_attempt_id": best_attempt.attempt_id,
                    "best_rank": _evaluation_rank(best_attempt.evaluation),
                },
            )
            return False

        for attempt_id in range(1, self.config.max_outer_iterations + 1):
            outer_attempts = attempt_id
            set_token_context(task=task.task_id, phase="")
            insight_prompt, lesson_ids = self._memory_prompt(task, success_insights)
            if insight_prompt:
                trace.event(
                    "insight_context_used",
                    attempt_id=attempt_id,
                    prior_task_count=len(success_insights),
                    memory_mode=self.config.memory_mode,
                    lesson_ids=lesson_ids,
                )
                memory.append(
                    "insight_context",
                    {
                        "task_id": task.task_id,
                        "attempt_id": attempt_id,
                        "prior_task_count": len(success_insights),
                    },
                )
            reflection_prompt = ""
            if reflections:
                reflection_prompt = (
                    "\n Here are the reflections summarized from the previous trial:"
                    + str(reflections)
                    + "\n"
                )

            syntax_locked = bool(
                self.config.repair_base_policy == "best_syntax"
                and best_attempt is not None
                and best_attempt.evaluation.syntax_pass
                and not best_attempt.evaluation.function_pass
            )
            repair_context = ""
            if syntax_locked:
                candidate_id = "syntax_lock_best"
                rtl_code = best_attempt.code
                selection = None
                use_knowledge = False
                repair_context = (
                    "Syntax Lock is active. Start from the supplied current RTL. "
                    "Make only a local repair; do not regenerate or redesign the module.\n"
                    "Current functional feedback:\n"
                    + (best_attempt.evaluation.sim_log or best_attempt.evaluation.compile_log)
                    + reflection_prompt
                )
                trace.event(
                    "syntax_lock",
                    attempt_id=attempt_id,
                    base_attempt_id=best_attempt.attempt_id,
                    base_phase=best_attempt.phase,
                    base_code_hash=_code_hash(best_attempt.code),
                )
                memory.append(
                    "repair_policy",
                    {
                        "task_id": task.task_id,
                        "attempt_id": attempt_id,
                        "decision": "reuse_best_syntax",
                        "base_attempt_id": best_attempt.attempt_id,
                        "base_phase": best_attempt.phase,
                    },
                )
            else:
                knowledge_docs = ""
                use_knowledge = False
            if not syntax_locked and self.config.enable_knowledge:
                use_knowledge = self.knowledge_agent.should_use(
                    task.spec,
                    force=attempt_id > 1,
                )
                if use_knowledge:
                    set_token_context(phase="knowledge_query")
                    knowledge_docs, knowledge_query, knowledge_prompt = self.knowledge_agent.retrieve_for_generation(
                        spec=task.spec,
                        model=context.model,
                        reflection_prompt=reflection_prompt,
                        insights=insight_prompt,
                    )
                    set_token_context(phase="")
                    trace.event("knowledge_retrieved", query=knowledge_query)
                    trace.write_artifact(f"attempt_{attempt_id}/knowledge_prompt.md", knowledge_prompt)
                    trace.write_artifact(f"attempt_{attempt_id}/knowledge_docs.md", knowledge_docs)
                    memory.append(
                        "retrieval",
                        {
                            "task_id": task.task_id,
                            "attempt_id": attempt_id,
                            "query": knowledge_query,
                            "phase": "generation",
                        },
                    )
                else:
                    trace.event("knowledge_skipped", attempt_id=attempt_id)

            if not syntax_locked:
                set_token_context(phase="initial_generation")
                answer, generation_prompt = self.generation_agent.run(
                    spec=task.spec,
                    model=context.model,
                    knowledge_docs=knowledge_docs,
                    reflection_prompt=reflection_prompt,
                    insights=insight_prompt,
                    fixed_context=fixed_context,
                )
                set_token_context(phase="")
                history = generation_prompt + "\n" + answer
                trace.write_artifact(f"attempt_{attempt_id}/generation_prompt.md", generation_prompt)
                trace.write_artifact(f"attempt_{attempt_id}/generation_answer.md", answer)

                if self.config.enable_candidate_select:
                    set_token_context(phase="candidate_select")
                    selection = self.candidate_agent.select(
                        answer=answer,
                        spec=task.spec,
                        task_id=task.task_id,
                        model=context.model,
                        benchmark=task.benchmark,
                        compatibility_mode=self.config.candidate_compatibility,
                    )
                    set_token_context(phase="")
                    candidate_id, rtl_code = selection.candidate_id, selection.rtl_code
                else:
                    # Upstream passed the raw chat answer (markdown fences and
                    # prose) to iverilog here, so every run with candidate
                    # selection off failed syntax. Extract the code block, and
                    # keep the raw answer only if it already looks like bare RTL.
                    candidate_id = "llm_answer"
                    rtl_code = extract_generation_code(answer)
                    if not rtl_code and "```" not in answer and "endmodule" in answer:
                        rtl_code = answer.strip()
                    selection = None
                trace.event(
                    "candidate_selected",
                    attempt_id=attempt_id,
                    candidate_id=candidate_id,
                    source=selection.source if selection else "llm_answer",
                    compatibility=(
                        selection.compatibility.to_dict() if selection else None
                    ),
                    retrieved_candidate_id=(
                        selection.retrieved_candidate_id if selection else ""
                    ),
                    retrieved_compatibility=(
                        selection.retrieved_compatibility.to_dict()
                        if selection and selection.retrieved_compatibility
                        else None
                    ),
                    generation_compatibility=(
                        selection.generation_compatibility.to_dict()
                        if selection and selection.generation_compatibility
                        else None
                    ),
                )
                memory.append(
                    "candidate",
                    {
                        "task_id": task.task_id,
                        "attempt_id": attempt_id,
                        "candidate_id": candidate_id,
                        "source": selection.source if selection else "llm_answer",
                        "compatibility": (
                            selection.compatibility.to_dict() if selection else None
                        ),
                    },
                )

            if not rtl_code.strip():
                final_eval = EvaluationResult(
                    task_id=task.task_id,
                    benchmark=task.benchmark,
                    backend="none",
                    status="no_candidate_code",
                    syntax_pass=False,
                    function_pass=False,
                    compile_log="No usable RTL code was produced by generation or candidate fallback.",
                    sim_log="",
                )
                trace.event("agent_failure", attempt_id=attempt_id, agent="candidate", failure_type="no_candidate_code")
                memory.append(
                    "agent_failure",
                    {
                        "task_id": task.task_id,
                        "attempt_id": attempt_id,
                        "agent": "candidate",
                        "failure_type": "no_candidate_code",
                        "decision": "retry_outer_attempt" if attempt_id < self.config.max_outer_iterations else "fail_task",
                    },
                )
                if attempt_id >= self.config.max_outer_iterations:
                    break
                if self.config.enable_reflection:
                    set_token_context(phase="reflection")
                    reflection_text = self.reflection_agent.run(
                        history=history,
                        model=context.model,
                        log=final_eval.compile_log,
                    )
                    set_token_context(phase="")
                    if reflection_text:
                        reflections.append(reflection_text)
                    memory.append(
                        "reflection",
                        {
                            "task_id": task.task_id,
                            "attempt_id": attempt_id,
                            "reflection": reflection_text,
                        },
                    )
                    trace.write_artifact(f"attempt_{attempt_id}/reflection.md", reflection_text)
                continue

            code_path.parent.mkdir(parents=True, exist_ok=True)
            code_path.write_text(rtl_code, encoding="utf-8", errors="replace")
            trace.write_artifact(f"attempt_{attempt_id}/candidate_code.v", rtl_code)

            if self.config.enable_refine:
                set_token_context(phase="refine")
                code = self.refine_agent.run(
                    task_id=task.task_id,
                    spec=task.spec,
                    rtl_code=rtl_code,
                    model=context.model,
                    code_path=code_path,
                    use_knowledge=use_knowledge,
                    benchmark=task.benchmark,
                    fixed_context=fixed_context,
                    repair_context=repair_context,
                    syntax_locked=syntax_locked,
                    knowledge_allowed=self.config.enable_knowledge,
                )
                set_token_context(phase="")
            else:
                code = rtl_code

            if syntax_locked:
                allowed, changed_lines, changed_ratio = _is_local_patch(
                    rtl_code,
                    code,
                    max_changed_lines=self.config.max_local_patch_lines,
                    max_changed_ratio=self.config.max_local_patch_ratio,
                )
                trace.event(
                    "local_patch_checked",
                    attempt_id=attempt_id,
                    phase="refine",
                    accepted=allowed,
                    changed_lines=changed_lines,
                    changed_ratio=changed_ratio,
                )
                if not allowed:
                    trace.event(
                        "local_patch_rejected",
                        attempt_id=attempt_id,
                        phase="refine",
                        changed_lines=changed_lines,
                        changed_ratio=changed_ratio,
                    )
                    code = rtl_code

            code_path.write_text(code, encoding="utf-8", errors="replace")
            trace.write_artifact(f"attempt_{attempt_id}/refined_code.v", code)

            eval_result = debug_evaluator.evaluate(task, code_path, code)
            final_eval = eval_result
            trace.event("evaluation", attempt_id=attempt_id, result=eval_result)
            memory.append(
                "evaluation",
                {
                    "task_id": task.task_id,
                    "attempt_id": attempt_id,
                    "backend": eval_result.backend,
                    "status": eval_result.status,
                    "syntax_pass": eval_result.syntax_pass,
                    "function_pass": eval_result.function_pass,
                    "mismatch_count": eval_result.mismatch_count,
                    "wave_path": eval_result.wave_path,
                },
            )
            trace.event(
                "attempt_record",
                record=AttemptRecord(
                    task_id=task.task_id,
                    benchmark=task.benchmark,
                    attempt_id=attempt_id,
                    phase="evaluate",
                    code_path=str(code_path),
                    code_hash=_code_hash(code),
                    candidate_id=candidate_id,
                    syntax_pass=eval_result.syntax_pass,
                    function_pass=eval_result.function_pass,
                    status=eval_result.status,
                    compile_log_summary=_summarize_log(eval_result.compile_log),
                    sim_log_summary=_summarize_log(eval_result.sim_log),
                    wave_path=eval_result.wave_path,
                ),
            )
            consider_attempt(
                attempt_id=attempt_id,
                phase="evaluate",
                code=code,
                evaluation=eval_result,
                candidate_id=candidate_id,
            )

            wave_key = _wave_debug_key(code, eval_result)
            should_wave_debug = (
                self.config.enable_wave_debug
                and eval_result.syntax_pass
                and not eval_result.function_pass
                and task.benchmark != "realbench_system"
            )
            prior_wave_calls = wave_failure_attempts.get(wave_key, 0)
            if (
                should_wave_debug
                and prior_wave_calls >= self.config.max_wave_calls_per_signature
            ):
                trace.event(
                    "wave_debug_skipped_limit",
                    attempt_id=attempt_id,
                    code_hash=wave_key[0],
                    failure_signature=wave_key[1],
                    mismatch_count=eval_result.mismatch_count,
                    prior_calls=prior_wave_calls,
                    max_calls=self.config.max_wave_calls_per_signature,
                )
                memory.append(
                    "repair_policy",
                    {
                        "task_id": task.task_id,
                        "attempt_id": attempt_id,
                        "decision": "skip_wave_debug_call_limit",
                        "code_hash": wave_key[0],
                        "failure_signature": wave_key[1],
                        "prior_calls": prior_wave_calls,
                    },
                )
            elif should_wave_debug:
                entered_wave_debug = True
                previous_debug_history = wave_failure_history.get(wave_key, [])
                wave_failure_attempts[wave_key] = prior_wave_calls + 1
                if previous_debug_history:
                    trace.event(
                        "wave_debug_continued",
                        attempt_id=attempt_id,
                        code_hash=wave_key[0],
                        failure_signature=wave_key[1],
                        call_index=prior_wave_calls + 1,
                        prior_history_items=len(previous_debug_history),
                    )
                set_token_context(phase="wave_debug")
                after_wave_code, func_success, wave_debug_iter, debug_history = self.wave_agent.run(
                    benchmark=task.benchmark,
                    task_id=task.task_id,
                    spec=task.spec,
                    code=code,
                    code_path=str(code_path),
                    func_log=eval_result.sim_log,
                    wave_path=eval_result.wave_path or str(task.wave_path),
                    model=context.model,
                    max_iteration=self.config.max_wave_iterations,
                    mode=self.config.wave_debug_mode,
                    fixed_context=fixed_context,
                    previous_debug_history=(
                        previous_debug_history
                        if self.config.enable_wave_memory
                        else []
                    ),
                    use_semantic_evidence=self.config.enable_semantic_evidence,
                    use_wave_memory=self.config.enable_wave_memory,
                    use_online_research=self.config.enable_wave_research,
                )
                set_token_context(phase="")
                wave_failure_history.setdefault(wave_key, []).extend(debug_history)
                if syntax_locked:
                    allowed, changed_lines, changed_ratio = _is_local_patch(
                        code,
                        after_wave_code,
                        max_changed_lines=self.config.max_local_patch_lines,
                        max_changed_ratio=self.config.max_local_patch_ratio,
                    )
                    trace.event(
                        "local_patch_checked",
                        attempt_id=attempt_id,
                        phase="wave_debug",
                        accepted=allowed,
                        changed_lines=changed_lines,
                        changed_ratio=changed_ratio,
                    )
                    if not allowed:
                        trace.event(
                            "local_patch_rejected",
                            attempt_id=attempt_id,
                            phase="wave_debug",
                            changed_lines=changed_lines,
                            changed_ratio=changed_ratio,
                        )
                        after_wave_code = code
                        func_success = 0
                code = after_wave_code
                num_wave_debug_calls += 1
                total_wave_debug_iter += wave_debug_iter
                code_path.write_text(code, encoding="utf-8", errors="replace")
                trace.write_artifact(f"attempt_{attempt_id}/wave_debug_code.v", code)
                memory.append(
                    "wave_debug",
                    {
                        "task_id": task.task_id,
                        "attempt_id": attempt_id,
                        "function_pass": bool(func_success),
                        "wave_debug_iter": wave_debug_iter,
                        "last_wave_debug_iter": wave_debug_iter,
                        "total_wave_debug_iter": total_wave_debug_iter,
                        "num_wave_debug_calls": num_wave_debug_calls,
                        "debug_history": debug_history,
                    },
                )
                trace.event(
                    "wave_debug",
                    attempt_id=attempt_id,
                    wave_debug_iter=wave_debug_iter,
                    total_wave_debug_iter=total_wave_debug_iter,
                    num_wave_debug_calls=num_wave_debug_calls,
                    debug_history=debug_history,
                )
                wave_eval = debug_evaluator.evaluate(task, code_path, code)
                final_eval = wave_eval
                trace.event(
                    "wave_debug_evaluation",
                    attempt_id=attempt_id,
                    reported_function_pass=bool(func_success),
                    result=wave_eval,
                )
                memory.append(
                    "evaluation",
                    {
                        "task_id": task.task_id,
                        "attempt_id": attempt_id,
                        "phase": "wave_debug",
                        "backend": wave_eval.backend,
                        "status": wave_eval.status,
                        "syntax_pass": wave_eval.syntax_pass,
                        "function_pass": wave_eval.function_pass,
                        "mismatch_count": wave_eval.mismatch_count,
                        "wave_path": wave_eval.wave_path,
                    },
                )
                trace.event(
                    "attempt_record",
                    record=AttemptRecord(
                        task_id=task.task_id,
                        benchmark=task.benchmark,
                        attempt_id=attempt_id,
                        phase="wave_debug_evaluate",
                        code_path=str(code_path),
                        code_hash=_code_hash(code),
                        candidate_id=candidate_id,
                        syntax_pass=wave_eval.syntax_pass,
                        function_pass=wave_eval.function_pass,
                        status=wave_eval.status,
                        compile_log_summary=_summarize_log(wave_eval.compile_log),
                        sim_log_summary=_summarize_log(wave_eval.sim_log),
                        wave_path=wave_eval.wave_path,
                    ),
                )
                consider_attempt(
                    attempt_id=attempt_id,
                    phase="wave_debug",
                    code=code,
                    evaluation=wave_eval,
                    candidate_id=candidate_id,
                )

            if best_attempt and best_attempt.evaluation.function_pass:
                debug_final_eval = best_attempt.evaluation
                code = best_attempt.code
                code_path.write_text(code, encoding="utf-8", errors="replace")
                final_eval = scoring_evaluator.evaluate(task, code_path, code)
                trace.event("final_scoring", result=final_eval)
                memory.append(
                    "final_scoring",
                    {
                        "task_id": task.task_id,
                        "status": final_eval.status,
                        "syntax_pass": final_eval.syntax_pass,
                        "function_pass": final_eval.function_pass,
                        "benchmark_dir": final_eval.raw.get("benchmark_dir", ""),
                    },
                )
                if (
                    final_eval.function_pass
                    and self.config.enable_insight
                    and self.config.memory_mode == "online"
                ):
                    set_token_context(phase="insight")
                    insight_text = self.insight_agent.run(history=history, model=context.model)
                    set_token_context(phase="")
                    success_insights[task.task_id] = (code, insight_text)
                    memory.append(
                        "insight",
                        {
                            "task_id": task.task_id,
                            "attempt_id": attempt_id,
                            "insight": insight_text,
                        },
                    )
                    trace.write_artifact(f"attempt_{attempt_id}/insight.md", insight_text)
                return self._task_metrics(
                    final_eval=final_eval,
                    debug_eval=debug_final_eval,
                    entered_wave_debug=entered_wave_debug,
                    outer_attempts=outer_attempts,
                    wave_debug_iter=wave_debug_iter,
                    total_wave_debug_iter=total_wave_debug_iter,
                    num_wave_debug_calls=num_wave_debug_calls,
                )

            if attempt_id >= self.config.max_outer_iterations:
                break

            if self.config.enable_reflection and final_eval is not None:
                set_token_context(phase="reflection")
                reflection_text = self.reflection_agent.run(
                    history=history,
                    model=context.model,
                    log=final_eval.compile_log + final_eval.sim_log,
                )
                set_token_context(phase="")
                if reflection_text:
                    reflections.append(reflection_text)
                memory.append(
                    "reflection",
                    {
                        "task_id": task.task_id,
                        "attempt_id": attempt_id,
                        "reflection": reflection_text,
                    },
                )
                trace.write_artifact(f"attempt_{attempt_id}/reflection.md", reflection_text)

        if best_attempt is not None:
            debug_final_eval = best_attempt.evaluation
            code_path.write_text(
                best_attempt.code,
                encoding="utf-8",
                errors="replace",
            )
            trace.event(
                "rollback_to_best",
                attempt_id=best_attempt.attempt_id,
                phase=best_attempt.phase,
                candidate_id=best_attempt.candidate_id,
                rank=_evaluation_rank(best_attempt.evaluation),
                code_hash=_code_hash(best_attempt.code),
            )
            final_eval = scoring_evaluator.evaluate(
                task,
                code_path,
                best_attempt.code,
            )
            trace.event("final_scoring", result=final_eval)
            memory.append(
                "final_scoring",
                {
                    "task_id": task.task_id,
                    "status": final_eval.status,
                    "syntax_pass": final_eval.syntax_pass,
                    "function_pass": final_eval.function_pass,
                    "benchmark_dir": final_eval.raw.get("benchmark_dir", ""),
                },
            )
        else:
            debug_final_eval = final_eval

        return self._task_metrics(
            final_eval=final_eval,
            debug_eval=debug_final_eval,
            entered_wave_debug=entered_wave_debug,
            outer_attempts=outer_attempts,
            wave_debug_iter=wave_debug_iter,
            total_wave_debug_iter=total_wave_debug_iter,
            num_wave_debug_calls=num_wave_debug_calls,
        )

    @staticmethod
    def _task_metrics(
        *,
        final_eval: EvaluationResult | None,
        debug_eval: EvaluationResult | None,
        entered_wave_debug: bool,
        outer_attempts: int,
        wave_debug_iter: int,
        total_wave_debug_iter: int,
        num_wave_debug_calls: int,
    ) -> dict[str, object]:
        debug_func = bool(debug_eval and debug_eval.function_pass)
        final_func = bool(final_eval and final_eval.function_pass)
        return {
            "syntax_success": int(bool(final_eval and final_eval.syntax_pass)),
            "func_success": int(final_func),
            "debug_syntax_success": int(bool(debug_eval and debug_eval.syntax_pass)),
            "debug_func_success": int(debug_func),
            "entered_wave_debug": int(entered_wave_debug),
            "recovered_by_wave_debug": int(entered_wave_debug and final_func),
            "outer_attempts": outer_attempts,
            "wave_debug_iter": wave_debug_iter,
            "last_wave_debug_iter": wave_debug_iter,
            "total_wave_debug_iter": total_wave_debug_iter,
            "num_wave_debug_calls": num_wave_debug_calls,
            "debug_mismatch_count": (
                debug_eval.mismatch_count if debug_eval is not None else None
            ),
            "final_mismatch_count": (
                final_eval.mismatch_count if final_eval is not None else None
            ),
            "final_scoring_status": final_eval.status if final_eval else "not_run",
        }

    def _memory_prompt(
        self, task: HarnessTask, success_insights: dict[str, tuple[str, str]]
    ) -> tuple[str, list[str]]:
        """Build the cross-task memory block under one token budget."""
        if not self.config.enable_insight or self.config.memory_mode == "off":
            return "", []
        cap = self.config.memory_token_cap
        lessons: list[tuple[str, str]] = []
        if self.memory_bank is not None:
            lessons += [
                (l.id, l.text)
                for l in self.memory_bank.retrieve(
                    task.spec,
                    token_cap=cap,
                    mode=self.config.memory_retrieval,
                    seed=self.config.sampling_seed,
                )
            ]
        if self.config.memory_mode == "online":
            used = sum(len(t) // 4 for _, t in lessons)
            recent = [
                (tid, (text or "").strip())
                for tid, (_, text) in list(success_insights.items())[-8:]
                if (text or "").strip()
            ]
            lessons += cap_lessons(recent, max(0, cap - used))
        return format_lessons(lessons), [lid for lid, _ in lessons]

    def _save_checkpoint(
        self,
        context: RunContext,
        result_dic: dict[str, dict[str, int]],
        *,
        finished_task: str,
    ) -> Path:
        context.result_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = context.result_dir / f"{context.run_id}_checkpoint.json"
        payload = {
            "model": context.model,
            "benchmark": context.benchmark,
            "run_id": context.run_id,
            "task_order": self.config.task_order,
            "task_seed": self.config.task_seed,
            "sampling_seed": self.config.sampling_seed,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "max_tokens": self.config.max_tokens,
            "realbench_system": self.config.realbench_system,
            "realbench_spec_source": self.config.realbench_spec_source,
            "accept_policy": self.config.accept_policy,
            "candidate_compatibility": self.config.candidate_compatibility,
            "realbench_contract": self.config.realbench_contract,
            "repair_base_policy": self.config.repair_base_policy,
            "wave_debug_mode": self.config.wave_debug_mode,
            "enable_knowledge": self.config.enable_knowledge,
            "enable_candidate_select": self.config.enable_candidate_select,
            "enable_refine": self.config.enable_refine,
            "enable_wave_debug": self.config.enable_wave_debug,
            "enable_reflection": self.config.enable_reflection,
            "enable_insight": self.config.enable_insight,
            "enable_semantic_evidence": self.config.enable_semantic_evidence,
            "enable_wave_memory": self.config.enable_wave_memory,
            "enable_wave_research": self.config.enable_wave_research,
            "max_local_patch_lines": self.config.max_local_patch_lines,
            "max_local_patch_ratio": self.config.max_local_patch_ratio,
            "max_wave_calls_per_signature": self.config.max_wave_calls_per_signature,
            "memory_mode": self.config.memory_mode,
            "memory_bank": str(self.config.memory_bank or ""),
            "memory_token_cap": self.config.memory_token_cap,
            "memory_retrieval": self.config.memory_retrieval,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "finished_design": finished_task,
            "finished_tasks": list(getattr(self, "_finished_tasks", [])),
            "success_insights": {
                k: list(v)
                for k, v in getattr(self, "_success_insights_ref", {}).items()
            },
            "result_dic": result_dic,
        }
        # Write to a temp file then rename, so a kill mid-write never
        # leaves a half-written checkpoint behind.
        tmp_path = checkpoint_path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp_path.replace(checkpoint_path)
        return checkpoint_path

    def _load_resume_state(self, context: RunContext) -> Optional[dict]:
        checkpoint_path = context.result_dir / f"{context.run_id}_checkpoint.json"
        if not checkpoint_path.exists():
            print(f"[resume] no checkpoint at {checkpoint_path}; starting fresh")
            return None
        data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if data.get("model") != context.model or data.get("benchmark") != context.benchmark:
            raise ValueError(
                "checkpoint was written for a different model or benchmark: "
                f"{data.get('model')}/{data.get('benchmark')}"
            )
        data.setdefault("finished_tasks", [])
        data.setdefault("success_insights", {})
        return data

    def _write_run_config(self, context: RunContext, task_ids: list[str]) -> Path:
        context.result_dir.mkdir(parents=True, exist_ok=True)
        path = context.result_dir / f"{context.run_id}_run_config.json"
        payload = {
            "run_id": context.run_id,
            "model": self.config.model,
            "benchmark": self.config.benchmark,
            "task_ids": task_ids,
            "design_names": self.config.design_names,
            "data_dir": str(self.config.data_dir),
            "max_tasks": self.config.max_tasks,
            "start_task": self.config.start_task,
            "sampling": llm_sampling_config(),
            "harness_config": json.loads(json.dumps(asdict(self.config), default=str)),
            "model_profile": json.loads(
                json.dumps(asdict(get_profile(self.config.model)) if get_profile(self.config.model) else None)
            ),
            "embeddings": embedding_model_name(),
            "task_order": self.config.task_order,
            "task_seed": self.config.task_seed,
            "realbench_system": self.config.realbench_system,
            "realbench_spec_source": self.config.realbench_spec_source,
            "realbench_contract": self.config.realbench_contract,
            "max_outer_iterations": self.config.max_outer_iterations,
            "max_wave_iterations": self.config.max_wave_iterations,
            "max_wave_calls_per_signature": self.config.max_wave_calls_per_signature,
            "wave_debug_mode": self.config.wave_debug_mode,
            "accept_policy": self.config.accept_policy,
            "candidate_compatibility": self.config.candidate_compatibility,
            "repair_base_policy": self.config.repair_base_policy,
            "max_local_patch_lines": self.config.max_local_patch_lines,
            "max_local_patch_ratio": self.config.max_local_patch_ratio,
            "controls": {
                "knowledge": self.config.enable_knowledge,
                "candidate_select": self.config.enable_candidate_select,
                "refine": self.config.enable_refine,
                "wave_debug": self.config.enable_wave_debug,
                "reflection": self.config.enable_reflection,
                "insight": self.config.enable_insight,
                "semantic_evidence": self.config.enable_semantic_evidence,
                "wave_memory": self.config.enable_wave_memory,
                "wave_research": self.config.enable_wave_research,
            },
            "rtllm2_debug_dataset": "data/RTLLM_V2_WAVE",
            "rtllm2_scoring_dataset": "data/RTLLM_v2",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "runtime": {
                "python": sys.version,
                "platform": platform.platform(),
                "git_commit": _git_revision(),
            },
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return path

    def _write_summary_csv(self, context: RunContext, result_dic: dict[str, dict[str, object]]) -> Path:
        context.result_dir.mkdir(parents=True, exist_ok=True)
        path = context.result_dir / f"{context.run_id}.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "design_name",
                    "syntax_success",
                    "func_success",
                    "debug_syntax_success",
                    "debug_func_success",
                    "entered_wave_debug",
                    "recovered_by_wave_debug",
                    "outer_attempts",
                    "wave_debug_iter",
                    "last_wave_debug_iter",
                    "total_wave_debug_iter",
                    "num_wave_debug_calls",
                    "debug_mismatch_count",
                    "final_mismatch_count",
                    "final_scoring_status",
                    "wall_seconds",
                    "llm_calls",
                    "prompt_tokens",
                    "completion_tokens",
                    "llm_seconds",
                    "calls_at_cap",
                    "fail_stage",
                ],
                extrasaction="ignore",
            )
            writer.writeheader()
            for task_id, row in result_dic.items():
                writer.writerow({"design_name": task_id, **row})
        return path
