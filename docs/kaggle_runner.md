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
