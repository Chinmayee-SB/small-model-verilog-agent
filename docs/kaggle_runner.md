# Kaggle runner

Run harness jobs on Kaggle's free GPUs (2× T4, about 30 GPU hours a week,
12-hour sessions) from the Mac with one command per step.

**Status:** written and tested locally with the offline stub model. It has not
run on Kaggle yet: the first real push needs the Kaggle API token. Things to
confirm on that first run are listed at the end.

## One-time setup

1. kaggle.com > Settings > API > Create New Token. Save it as
   `~/.kaggle/kaggle.json` (`chmod 600`), or export `KAGGLE_API_TOKEN`.
2. `uv pip install kaggle` (already in the project venv).

## Workflow

```bash
# 1. Describe the run (copy and edit configs/kaggle_job.example.json)
python scripts/kaggle_jobs.py plan configs/my_run.json

# 2. For each chunk: upload code + start the job
python scripts/kaggle_jobs.py push   my_run 0
python scripts/kaggle_jobs.py status my_run 0
python scripts/kaggle_jobs.py pull   my_run 0      # also logs GPU hours

# 3. Combine chunks, find gaps, check quota
python scripts/kaggle_jobs.py merge my_run          # -> result/my_run_merged.csv
python scripts/kaggle_jobs.py rerun-missing my_run  # after all chunks ran
python scripts/kaggle_jobs.py quota
```

## How it works

- **plan** splits the task list into chunks that fit in `budget_hours`
  (default 11, under Kaggle's 12-hour limit), using `est_seconds_per_task`
  and the number of parallel workers. Chunk files go in `kaggle_jobs/<run>/`;
  commit them so the run is reproducible.
- **package** bundles `git HEAD` (uncommitted changes are left out, with a
  warning), the chunk's `job.json`, the built `data/indexes`, and any results
  already pulled for this chunk (so a rerun resumes instead of starting over).
- **push** uploads the bundle as a private dataset and pushes
  `kaggle/run_job.py` as a private script kernel on `NvidiaTeslaT4` (2× T4),
  with internet on.
- **run_job.py** on Kaggle installs Icarus and vLLM, checks all 50 RTLLM v2
  reference designs on Kaggle's Icarus (preflight), starts one vLLM server per
  GPU, and runs `gpus × workers_per_gpu` harness workers on disjoint task
  shards. Each shard has a fixed run id and `--resume`, and stops starting new
  tasks at `stop_after_minutes`, so results are saved before the session ends.
- **pull** downloads `/kaggle/working/out` into `kaggle_results/<run>/c<k>/`
  and appends the session hours to `kaggle_jobs/ledger.csv`.

## Packing several experiments into one session

A spec can list `variants`; each one adds its own `harness_args` to the
shared ones. All variants use the same model servers:

```json
"harness_args": ["--no-all-knowledge", "--memory-mode", "frozen"],
"variants": [
  {"name": "bankA-seed1", "harness_args": ["--memory-bank", "banks/a.jsonl", "--sampling-seed", "1"]},
  {"name": "bankA-seed2", "harness_args": ["--memory-bank", "banks/a.jsonl", "--sampling-seed", "2"]}
],
"cost_from": "base_qwen7b_rtllm50_refl"
```

- Every (variant, task) pair is one work item with run id
  `<run>_c<k>_<variant>_t<i>`. Workers pull items from a shared queue, slowest
  first (`cost_from` reads per-task times from an earlier pulled run), so one
  slow task no longer holds up the rest.
- A variant with online memory runs as one item that does its tasks in order.
- `merge` writes one `result/<run>_<variant>_merged.csv` per variant.
- Variant names: letters, digits and `-` only.

## Rules

- Parallel workers only work with memory that does not change during the run
  (`--memory-mode frozen` or `off`). `plan` refuses to shard online memory;
  online runs (E1 reproduction, building M1) use `gpus: 1, workers_per_gpu: 1`.
- Every chunk records the git commit, the full harness config and the model
  profile, so merged results can be traced to exact settings.

## To confirm on the first real run (Phase 2 test)

1. vLLM on T4 (compute capability 7.5): `--dtype half` is required; check
   that AWQ loads and note the attention backend in `vllm_gpu0.log`.
2. Kaggle's Icarus version differs from the Mac's 13.0; the preflight in
   `golden_check.json` must show all 50 references passing.
3. Throughput: the 45 GPU-hour estimate assumed about 300 tok/s per T4 on 7B.
   Measure it from the token-usage CSVs and update `est_seconds_per_task`.
4. Whether Kaggle counts a 2× T4 session hour as 1 or 2 quota hours (the ledger
   records session hours; Kaggle's settings page is the authority).
5. The 10-task Phase 0 run should give the same pass/fail as on the Mac,
   allowing for sampling differences between Ollama and vLLM.

## First real run (2026-12-22, `p2test_qwen7b_rtllm10`)

- Works end to end: install (~6 min, mostly `pip install vllm`), preflight,
  2 vLLM servers, 4 shards, pull, merge. 10 tasks took 10.6 min of model
  time; the whole session was about 19 min.
- Kaggle's Icarus is 12.0 (Mac: 13.0). All 50 RTLLM v2 references pass on it.
- vLLM 0.35 loaded the AWQ model with Marlin kernels on the T4, but logged
  "Using Transformers modeling backend" rather than its native Qwen2 path.
  Generation was ~27 tok/s per request with only 2 requests per GPU, far
  below the 300 tok/s assumed. Next: more workers per GPU, and check why the
  native backend was not used.
- `session_hours` in the ledger starts after setup, so it undercounts by the
  install time (~8 min per session).
- Result: 2/10 vs 4/10 on the Mac; one sample per task is noisy.
- With `--no-all-memory`, reflection is off, so each outer attempt reruns the
  same generation prompt with no feedback; traces show the same code
  evaluated in every attempt.

## Second run (`p2test_qwen7b_rtllm10_refl`): reflection on, cross-task memory off

- Still 2/10. With reflection on, retries after a syntax failure now produce
  different code, so the reflection path works as designed.
- 8 workers (4 per GPU): model time still ~11 min, because the slowest task
  sets the end time. Ten tasks are too few to measure
  throughput; a full 50-task run is needed for that.
- Setup is ~8 min per session, 6 of it `pip install vllm`.

> Test-set (RTLLM v2, VerilogEval v2) per-task results and failure analysis
> are kept out of this repo until the expert rules are frozen with a dated tag.

## First full baseline (`base_qwen7b_rtllm50_refl`)

- Qwen 7B AWQ, reflection on, cross-task memory off, no knowledge, 12 workers:
  **20/50**.
- Model time 57 min, session 66 min. 268.7k output tokens -> about 78 tok/s
  across both GPUs (11.7 tok/s per request), not the 300 tok/s per GPU
  assumed. At this rate a 50-task run costs about 1.1 GPU-session hours.
- Why it may be slow: vLLM 0.35 used its generic Transformers backend for
  Qwen2 and Triton attention (no FlashAttention on T4). To try: `--model-impl
  vllm`, or an older vLLM.
- Sampling parity: vLLM applied the model's generation_config.json defaults
  (repetition_penalty 1.1, top_k 20) on top of our temperature/top_p. Add
  `--generation-config vllm` so only configs/models.toml settings apply.

## Speed test (`kaggle/speedtest`, 2026-12-23)

Same 32 real generation prompts, 512 output tokens each, one T4 per config:

| requests at once | 1 | 4 | 12 | 32 |
|---|---|---|---|---|
| A: as in baseline runs (tok/s per GPU) | 38 | 137 | 250 | 436 |
| B: `--model-impl vllm --generation-config vllm` | 34 | 115 | 236 | 421 |

- `--model-impl vllm` is accepted but vLLM 0.35 still uses the Transformers
  backend for Qwen2, so it changes nothing. `--generation-config vllm` works
  (no more repetition_penalty 1.1 / top_k 20 from the model's defaults) and is
  now in the example spec; use it in every run from here on.
- The speed lever is concurrency: one T4 gives ~11x more tokens/s at 32
  requests than at 1. The baseline ran 6 workers per GPU, and workers also
  wait on Icarus, so the GPUs were mostly idle (~40 tok/s each).
- A single run's end time is set by its slowest task (about 30 min for 7B on
  RTLLM), so pack several runs (seeds, configs) into one session to keep
  ~32 requests per GPU busy.

## Prefill speed (2026-12-23/24)

The packed baseline was limited by prompt processing: prompts are ~5x the
completions, wave-debug prompts are 70-80% of all prompt tokens, and vLLM 0.35
processed only ~250 prompt tok/s per T4. Tests (`kaggle/prefill_test_template.py`,
prompts built from VerilogDB build records, 16 requests at once):

| setup | prompt tok/s per T4 (~7k-token prompts) |
|---|---|
| vLLM 0.35, AWQ (as in the baseline) | 272 |
| + `--max-num-batched-tokens 8192`, or `--quantization awq` | 271-278 |
| vLLM 0.35, GPTQ-Int4 | 270 |
| vLLM 0.35, fp16 split over 2 GPUs | 251 per GPU |
| **vLLM 0.8.5 (V0 engine, xformers), AWQ** | **686** |

On ~3k-token prompts: 414 (0.35) vs 571 (0.8.5). vLLM >= 0.9 has no fast
attention path for compute capability 7.5; 0.8.5 falls back to the V0 engine
with xformers. Use it with `"vllm_venv_python": "3.12"` and
`"vllm_pip": "vllm==0.8.5.post1 transformers==4.51.3"` (see
`configs/kaggle_devspeed_v085.json`).

Harness check on the 80 dev tasks (`devspeed_v085_qwen7b_vdb80`, 32 workers,
one seed): 1.24 session hours, 433 processed tok/s per GPU vs 294 in the
packed RTLLM baseline, so about 1.5x. Differences to note:
- vLLM 0.8.5 rejects a request when prompt + max_tokens exceeds 16,384
  (3 requests in this run) where 0.35 accepted it; and one task hit the
  client timeout and has no result.
- Sampling differs between engines, so results are comparable only within
  one engine version.
- Both are fixed: `utils._create_completion` retries once with a smaller
  `max_tokens`, and the vLLM model profiles use `request_timeout_s = 1800`.

RTLLM baseline rerun on 0.8.5 (`base3v085_qwen7b_rtllm50`, seeds 2-4, packed):
1.43 session hours vs 2.75 on 0.35, about 483 prompt tok/s per GPU, all
150 task runs finished, 30 over-long requests recovered by the retry, no
timeouts. The pass count changed by +1 in total over the 3 seeds, within
seed noise. The 0.35 results are kept for reference; new runs use 0.8.5.

## DeepSeek runs (local, paid)

Run on the Mac with `.env` loaded (`set -a; source .env; set +a`), off-peak
only (DeepSeek peak: Mon-Fri 01:00-04:00 and 06:00-10:00 UTC).
- E1 seed 1 (RTLLM, online memory, full VeriMA): 45/50 passed, $1.26, 2.7 h.
- M2 build run (`--benchmark VDB_BUILD`, 300-problem seeded sample from
  `make_dev_benchmark.py --name VDB_BUILD --sample 300`): stopped by the
  balance guard after 41 problems, 31 lessons, $3.32. Most of the cost was a
  few problems whose thinking hit the 32k output cap in wave debug.
  `TASK_COST_CAP_USD=0.05` now stops paid calls for a problem past 5 cents
  (on that run: about $0.02 per problem, 3 of 31 lessons lost).
