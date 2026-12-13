# VeriMA RTL Toolkit

This repository provides the RTL generation toolkit used in the VeriMA
experiments. It combines LLM-based RTL generation, local RTL retrieval, Icarus
Verilog evaluation, waveform-guided debugging, reflection, and trace logging.

## Installation

Create a Python environment, install the Python dependencies, and make sure
Icarus Verilog is available on `PATH`:

```bash
pip install -r requirements.txt
```

For an editable command-line install:

```bash
pip install -e .
```

Then configure credentials locally:

```bash
cp .env.example .env
```

On Windows PowerShell, copy the file manually or run:

```powershell
Copy-Item .env.example .env
```

Set at least one LLM provider key in your shell environment. The default model
uses OpenRouter:

```bash
export OPENROUTER_API_KEY=...
```

On Windows PowerShell:

```powershell
$env:OPENROUTER_API_KEY="..."
```

Use `OPENAI_API_KEY` when running OpenAI models or regenerating
`text-embedding-3-large` embeddings.

## External Tools

The Python packages in `requirements.txt` are platform-independent. The
external EDA tools are system-level dependencies.

The main paper evaluation benchmarks, RTLLM_v2 and VerilogEval2, require:

- Python 3.10+
- Icarus Verilog (`iverilog` and `vvp`)

The RTLLM_v2, RTLLM_V2_WAVE, and VerilogEval2 flows also use Icarus Verilog.
Verilator, WSL, and Cygwin are not required for these standard flows. The
legacy RTLLM_v1 dataset is not bundled or exposed as a public toolkit entry.

The toolkit supports module-level RealBench tasks through the
`realbench_module` flow. Install the original RealBench toolchain separately:

- `make`
- `bash` or Cygwin bash on Windows
- Verilator
- RealBench data under `data/RealBench`, or `REALBENCH_ROOT` pointing to a RealBench checkout
- optional `CYGWIN_BASH` and `REALBENCH_VERILATOR_ROOT` on Windows

RealBench data, Cygwin, and Verilator are not bundled with this repository due
to size, licensing, and platform-specific installation requirements. On
Windows, install Cygwin/Verilator separately and set `CYGWIN_BASH` if `bash` is
not already available on `PATH`.

The RealBench module flow uses the original `problems` specifications with
Markdown image links removed before prompting. By default,
`--realbench-contract strict` derives a verification contract from task-local
reference assets and supplies the extracted headers, macros, parameters, and
module interfaces as structural context. It does not expose reference
implementation logic or testbench behavior. Use `--realbench-contract off`
to exclude this reference-derived context and supply only the textual
specification; verification assets remain available to the evaluator.

The repository is validated for the Windows workflow used in the paper. Linux
or macOS should work for the Icarus-based flows when `iverilog` and `vvp` are
available, but the RealBench module flow is documented as Windows/Cygwin-first.

## Quick Start

Run a fast local readiness check before launching LLM experiments:

```bash
python scripts/smoke_check.py
```

Run one RTLLM_v2 task:

```bash
python run_harness.py --benchmark RTLLM2 --max_tasks 1
```

Or, after editable installation:

```bash
rtl-harness --benchmark RTLLM2 --max_tasks 1
```

Useful switches:

```bash
python run_harness.py --benchmark RTLLM2 --max_tasks 1 --no_wave_debug
python run_harness.py --benchmark verilogEval --design_name "'zero'"
python run_harness.py --benchmark realbench_module --realbench_group aes --max_tasks 1
python run_harness.py --benchmark RTLLM2 --max_tasks 1 --no_knowledge --no_candidate_select
python run_harness.py --benchmark RTLLM2 --run_id wave_single_agent --wave-debug-mode single
python run_harness.py --benchmark RTLLM2 --sampling-seed 1 --temperature 1.0 --top-p 1.0 --max-tokens 32768
python run_harness.py --benchmark RTLLM2 --no-semantic-evidence
python run_harness.py --benchmark RTLLM2 --no-wave-memory
python run_harness.py --benchmark RTLLM2 --no-all-memory
python run_harness.py --benchmark RTLLM2 --no-all-knowledge
```

For task-order sensitivity experiments:

```bash
python run_harness.py --benchmark RTLLM2 --task_order original
python run_harness.py --benchmark RTLLM2 --task_order reverse
python run_harness.py --benchmark RTLLM2 --task_order random --task_seed 0
```

Each run writes generated RTL, an explicit `*_run_config.json`, expanded CSV
metrics, checkpoints, per-call token usage, and structured traces under
`result/` and model-specific output directories. The sampling seed is sent to
the provider; `--task_seed` controls only randomized task order.

See `docs/ablation_controls.md` for the exact mapping from paper ablations to
CLI switches.

To score generated RTL outputs with the common RTLLM2 final evaluator:

```bash
python scripts/score_rtllm2_outputs.py path/to/generated_rtl --output result/baseline_rtllm2.csv
```

## Knowledge Retrieval

Knowledge retrieval is optional and uses a Pinecone-hosted textbook/design
knowledge index. To enable it, configure:

```bash
export PINECONE_API_KEY=...
export PINECONE_INDEX_HOST=...
export OPENAI_API_KEY=...
```

If Pinecone is not configured or retrieval fails, the harness falls back to an
empty retrieved-knowledge context and continues the run. Use
`--no_knowledge` to disable this stage explicitly.

## Prompts

Prompt templates for six core VeriMA agents are available in [`prompts/`](prompts/):

- [Insight Agent](prompts/insight_agent.md)
- [Reflection Agent](prompts/reflection_agent.md)
- [Candidate Selection Agent](prompts/candidate_selection_agent.md)
- [Refinement Agent](prompts/refinement_agent.md)
- [Diagnosis Agent](prompts/diagnosis_agent.md)
- [Repair Agent](prompts/repair_agent.md)

## Tests

Install the lightweight test dependency and run the local readiness tests:

```bash
pip install -r requirements-dev.txt
pytest -q
```

RealBench loader checks are skipped unless `REALBENCH_ROOT` is set or the data
is placed under `data/RealBench`.

## Database Audit

The bundled RTL vector database contains 50 records. To verify that the local
RTL database does not overlap with the included benchmarks by task id, module
name, or exact reference code:

```bash
python scripts/audit_rtl_database_overlap.py --fail-on-overlap
```

To verify that both RTLLM2 harnesses accept all 50 golden designs:

```bash
python scripts/validate_rtllm2_golden.py --all
```

To regenerate missing database embeddings after editing `data/RTL_database`,
set `OPENAI_API_KEY` and run:

```bash
python scripts/augment_rtl_vector_database.py --write
```

## License

This toolkit is released under the MIT License. See `LICENSE` for details.

## Citation

If you find this work useful, please cite our paper:

```bibtex
@inproceedings{zhao2027verima,
  title     = {{VeriMA}: Memory-Enhanced {LLM} Agents for Verilog Code Generation},
  author    = {Zhao, Yuxin and Zhang, Zhiqin and Zhang, Ni and Hu, Jinhai and Lin, Zhuoyi and Cao, Zhiguang},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1},
  year      = {2027},
  doi       = {10.1145/3862868.3871687}
}
```

## Benchmark Policy

`RTLLM_V2_WAVE` drives iterative waveform debugging. The final RTL selected by
every method is independently scored with the corrected `RTLLM_v2` harness;
reported syntax and functional pass rates use this final evaluation. See
`docs/benchmark_evaluation_policy.md` for the eight corrected tasks and
evaluation protocol, and `docs/release_manifest.md` for release contents.
