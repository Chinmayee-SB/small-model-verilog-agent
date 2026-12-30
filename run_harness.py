from __future__ import annotations

import argparse
import json
from pathlib import Path

from rtl_harness.controllers.main_loop import HarnessConfig, HarnessController
from rtl_harness.core.model_config import get_profile


DEFAULT_DESIGN_ARG = "'kmap1','zero'"


def parse_design_names(raw_text: str) -> list[str]:
    return [
        item.strip().strip("'").strip('"')
        for item in raw_text.split(",")
        if item.strip()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Componentized RTL agent harness",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        default="deepseek-v4-flash",
        help="a profile name from configs/models.toml, or a raw provider model name",
    )
    # None means: take the value from the model profile (or the paper default).
    parser.add_argument("--sampling-seed", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument(
        "--benchmark",
        default="RTLLM2",
        choices=["RTLLM2", "verilogEval", "realbench_module", "VDB_DEV", "VDB_BUILD"],
    )
    parser.add_argument("--data_dir", default=r"data/verilog_Eval_v2/dataset_dumpall")
    parser.add_argument("--design_name", default=DEFAULT_DESIGN_ARG)
    parser.add_argument(
        "--realbench_group",
        dest="realbench_system",
        default="aes",
        choices=["all", "aes", "sdc", "e203_hbirdv2"],
        help="RealBench module task group",
    )
    parser.add_argument("--max_tasks", type=int, default=None)
    parser.add_argument(
        "--task-file",
        default=None,
        help="file with one task id per line (or a JSON list); overrides --design_name",
    )
    parser.add_argument(
        "--stop-after-minutes",
        type=float,
        default=None,
        help="start no new task after this many minutes (finish the current one, then exit cleanly)",
    )
    parser.add_argument("--start_task", default=None)
    parser.add_argument(
        "--task_order",
        default="original",
        choices=["original", "reverse", "random"],
        help="task traversal order for order-sensitivity experiments",
    )
    parser.add_argument(
        "--task_seed",
        type=int,
        default=0,
        help="random seed used when --task_order random",
    )
    parser.add_argument("--max_outer_iterations", type=int, default=3)
    parser.add_argument("--max_wave_iterations", type=int, default=3)
    parser.add_argument(
        "--max-wave-calls-per-signature",
        type=int,
        default=2,
        help="maximum outer wave-debug calls for unchanged RTL and failure signature",
    )
    parser.add_argument(
        "--wave-debug-mode",
        default="pair",
        choices=["pair", "single"],
        help="wave-debug ablation mode: two-agent diagnosis/repair pair or single diagnosis+repair agent",
    )
    parser.add_argument("--no_knowledge", action="store_true")
    parser.add_argument("--no_candidate_select", action="store_true")
    parser.add_argument("--no_refine", action="store_true")
    parser.add_argument("--no_wave_debug", action="store_true")
    parser.add_argument("--no_reflection", action="store_true")
    parser.add_argument("--no_insight", action="store_true")
    parser.add_argument(
        "--no-semantic-evidence",
        action="store_true",
        help="keep the two wave agents but withhold structured diagnosis evidence from the repair agent",
    )
    parser.add_argument(
        "--no-wave-memory",
        action="store_true",
        help="disable cross-iteration and cross-call wave-debug history",
    )
    parser.add_argument(
        "--no-all-memory",
        action="store_true",
        help="disable insight, reflection, and loop-local wave memory together",
    )
    parser.add_argument(
        "--no-all-knowledge",
        action="store_true",
        help="disable retrieval, candidate selection, and waveform online research together",
    )
    parser.add_argument(
        "--no-online-research",
        action="store_true",
        help="disable online research inside waveform root-cause analysis",
    )
    parser.add_argument(
        "--accept-policy",
        default="best",
        choices=["best", "last"],
        help="retain the best evaluated RTL or preserve legacy last-attempt behavior",
    )
    parser.add_argument(
        "--candidate-compatibility",
        default="strict",
        choices=["strict", "off"],
        help="validate retrieved candidate compatibility before it replaces generated RTL",
    )
    parser.add_argument(
        "--realbench-contract",
        default="strict",
        choices=["strict", "off"],
        help=(
            "control task-local verification context: strict (default) injects "
            "include, macro, parameter, and module-interface contracts derived "
            "from reference assets; off supplies only the textual specification"
        ),
    )
    parser.add_argument(
        "--repair-base-policy",
        default="best_syntax",
        choices=["best_syntax", "off"],
        help="after syntax pass, repair only from the best syntax-passing RTL",
    )
    parser.add_argument("--max-local-patch-lines", type=int, default=80)
    parser.add_argument("--max-local-patch-ratio", type=float, default=0.25)
    parser.add_argument("--run_id", default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="with --run_id: skip tasks already finished in that run's checkpoint",
    )
    parser.add_argument(
        "--memory-mode",
        default="online",
        choices=["online", "frozen", "off"],
        help="online = VeriMA (learn during the run); frozen = read-only bank (test time); off = M0",
    )
    parser.add_argument("--memory-bank", default=None, help="JSONL bank of lessons (M1-M6)")
    parser.add_argument(
        "--memory-token-cap",
        type=int,
        default=600,
        help="max approx. tokens of retrieved memory per prompt, same for every condition",
    )
    parser.add_argument(
        "--memory-retrieval",
        default="similar",
        choices=["similar", "random"],
        help="similar = embedding retrieval; random = M6 control (random lessons, same cap)",
    )
    parser.add_argument(
        "--memory-export",
        default=None,
        help="write this run's lessons from solved tasks to a JSONL bank (to build M1)",
    )
    args = parser.parse_args()
    if args.resume and not args.run_id:
        parser.error("--resume needs --run_id of the run to continue")

    profile = get_profile(args.model)
    paper = {"sampling_seed": 1, "temperature": 1.0, "top_p": 1.0, "max_tokens": 32768}
    if profile is not None:
        paper = {
            "sampling_seed": profile.seed,
            "temperature": profile.temperature,
            "top_p": profile.top_p,
            "max_tokens": profile.max_tokens,
        }
        print(
            f"[model] profile={profile.name} backend={profile.backend} "
            f"model_id={profile.model_id} quant={profile.quant or '-'}"
        )
    for key in paper:
        if getattr(args, key) is None:
            setattr(args, key, paper[key])

    design_names = None
    if args.design_name != DEFAULT_DESIGN_ARG:
        design_names = parse_design_names(args.design_name)
    if args.task_file:
        text = Path(args.task_file).read_text(encoding="utf-8").strip()
        design_names = (
            json.loads(text) if text.startswith("[") else [t.strip() for t in text.splitlines() if t.strip()]
        )

    controller = HarnessController(
        HarnessConfig(
            model=args.model,
            sampling_seed=args.sampling_seed,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            benchmark=args.benchmark,
            design_names=design_names,
            data_dir=Path(args.data_dir),
            realbench_system=args.realbench_system,
            realbench_spec_source="original",
            max_tasks=args.max_tasks,
            start_task=args.start_task,
            task_order=args.task_order,
            task_seed=args.task_seed,
            max_outer_iterations=args.max_outer_iterations,
            max_wave_iterations=args.max_wave_iterations,
            max_wave_calls_per_signature=args.max_wave_calls_per_signature,
            wave_debug_mode=args.wave_debug_mode,
            enable_knowledge=not (args.no_knowledge or args.no_all_knowledge),
            enable_candidate_select=not (
                args.no_candidate_select or args.no_all_knowledge
            ),
            enable_refine=not args.no_refine,
            enable_wave_debug=not args.no_wave_debug,
            enable_reflection=not (args.no_reflection or args.no_all_memory),
            enable_insight=not (args.no_insight or args.no_all_memory),
            enable_semantic_evidence=not args.no_semantic_evidence,
            enable_wave_memory=not (
                args.no_wave_memory or args.no_all_memory
            ),
            enable_wave_research=not (
                args.no_online_research or args.no_all_knowledge
            ),
            accept_policy=args.accept_policy,
            candidate_compatibility=args.candidate_compatibility,
            realbench_contract=args.realbench_contract,
            repair_base_policy=args.repair_base_policy,
            max_local_patch_lines=args.max_local_patch_lines,
            max_local_patch_ratio=args.max_local_patch_ratio,
            run_id=args.run_id,
            resume=args.resume,
            stop_after_minutes=args.stop_after_minutes,
            memory_mode=args.memory_mode,
            memory_bank=Path(args.memory_bank) if args.memory_bank else None,
            memory_token_cap=args.memory_token_cap,
            memory_retrieval=args.memory_retrieval,
            memory_export=Path(args.memory_export) if args.memory_export else None,
        )
    )
    results = controller.run()
    print(results)


if __name__ == "__main__":
    main()

