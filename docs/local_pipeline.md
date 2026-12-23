# Local pipeline (small models)

How to run the VeriMA harness with local models, and the switches added for
this project. Everything here runs with no API key.

## One-time setup (Mac)

```bash
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -r requirements.txt -r requirements-dev.txt fastembed "tokenizers<1"
brew install icarus-verilog ollama
ollama pull qwen2.5-coder:7b-instruct-q4_K_M
ollama pull qwen2.5-coder:1.5b-instruct-q4_K_M
python scripts/build_rtl_index.py            # starting-design index, local embeddings
```

Start the model server (the default Ollama context window is too small):

```bash
OLLAMA_CONTEXT_LENGTH=16384 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve
```

## Model config

All model settings live in `configs/models.toml`. Pass a profile name as
`--model`: `qwen7b-ollama`, `qwen1.5b-ollama`, `qwen7b-mlx`, `qwen7b-vllm`,
`qwen1.5b-vllm`, `deepseek-flash` (paid, needs `DEEPSEEK_API_KEY`) or `stub`
(offline tests). CLI sampling flags override the profile.

The default output cap is 3,072 tokens. It is provisional: it was sized from RTLLM v2 reference designs, and the plan tunes settings on the dev set only, so confirm it there (Phase 5). The largest RTLLM v2 reference design
is 1,691 Qwen tokens; every answer that hit the old 4,096 cap was a repetition
loop with no `endmodule`.

Embeddings (`[embeddings]`) default to `BAAI/bge-base-en-v1.5` via fastembed on
CPU, so the Mac, the 3050 and Kaggle produce the same vectors. Rebuild every
index after changing the model.

## Retrieval

- Starting designs: `scripts/build_rtl_index.py [--source data/RTL_database]`
  writes `data/indexes/rtl_designs.*`. Candidate selection uses it when present.
- Knowledge: `scripts/build_knowledge_index.py path/to/docs` (txt, md, pdf)
  writes `data/indexes/knowledge.*`. With no index and no Pinecone keys, the
  knowledge stage is skipped with no LLM calls. Indexes are git-ignored; do not
  commit copyrighted source text.

## Memory

| Flag | Meaning |
|---|---|
| `--memory-mode online` | VeriMA default: lessons from tasks solved in this run are reused later in the run. |
| `--memory-mode frozen --memory-bank M.jsonl` | Read-only bank, nothing added during the run (test time). |
| `--memory-mode off` | No cross-task memory (M0). |
| `--memory-token-cap 600` | Same retrieved-memory budget for every condition. |
| `--memory-export M1.jsonl` | Save this run's lessons as a bank (build M1 on the build split). |

A bank is JSONL, one lesson per line: `{"id", "text", "design_class"?,
"bug_class"?, "source"?, "verified"?}`. Lessons are ranked by embedding
similarity to the task spec and added until the token cap is reached.

Conditions: M0 `off`; M1 to M6 are `frozen` with the bank files built in Phase 5.

## Runs, resume and logs

```bash
python run_harness.py --model qwen7b-ollama --benchmark RTLLM2 --max_tasks 10 \
  --no-all-knowledge --memory-mode off --run_id my_run --resume
```

`--resume` with the same `--run_id` skips tasks already in
`result/<run_id>_checkpoint.json` and restores online memory.

Per task, `result/<run_id>.csv` has pass/fail, `fail_stage` (pass, generation,
syntax, function, function_after_debug), `wall_seconds`, `llm_calls`,
`prompt_tokens`, `completion_tokens`, `llm_seconds` and `calls_at_cap`.
`result/<run_id>_token_usage.csv` has one row per LLM call with its seconds
and finish reason. `result/<run_id>_run_config.json` records the full
configuration, model profile and embedding model.

## Tests

```bash
python -m pytest -q
```

`tests/test_known5_pipeline.py` runs five RTLLM v2 tasks end to end with the
offline stub model (answers with the reference design), checks the logs, and
checks that `--resume` makes no new LLM calls.

## Fixes to the upstream toolkit

1. With candidate selection off, the raw chat answer (markdown fences and
   prose) was written as the `.v` file and failed syntax.
2. Refine switched on knowledge retrieval after any syntax error even when
   knowledge was disabled; without Pinecone keys this crashed refine and
   skipped the syntax-repair loop.

## Formal tools (Mac)

eqy and SymbiYosys come from the OSS CAD Suite, unpacked at
`~/tools/oss-cad-suite`. It is deliberately not on `PATH`, because it ships its
own yosys and iverilog that would shadow the Homebrew ones used for scoring.
Call the tools by full path, for example `~/tools/oss-cad-suite/bin/eqy` and
`~/tools/oss-cad-suite/bin/sby` (solvers: yices, z3, boolector, bitwuzla).
