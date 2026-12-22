"""Kaggle job entry point (the "notebook"). Also runs locally for testing.

On Kaggle it:
  1. unpacks the code bundle from the attached dataset,
  2. installs Icarus Verilog, vLLM and Python deps,
  3. checks the testbenches with the reference designs (preflight),
  4. starts one vLLM server per GPU,
  5. runs the harness in parallel shards, each with its own run id and
     --resume, so a stopped job continues where it left off,
  6. writes everything to /kaggle/working/out as it goes.

Local test (no GPU, no Kaggle):
    python kaggle/run_job.py --job kaggle_jobs/<run>/chunk_0.json --local --server none
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


def log(msg: str) -> None:
    print(f"[job {datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def sh(cmd: str, check: bool = True) -> int:
    log(f"$ {cmd}")
    return subprocess.run(cmd, shell=True, check=check).returncode


def unpack_bundle(workdir: Path) -> None:
    """Unpack the code bundle. Kaggle auto-extracts .tar.gz uploads, so also accept
    an already-extracted tree (the folder holding job.json and run_harness.py)."""
    hits = glob.glob("/kaggle/input/**/code.bundle", recursive=True) or glob.glob(
        "/kaggle/input/**/code.tar.gz", recursive=True
    )
    if hits and Path(hits[0]).is_file():
        with tarfile.open(hits[0]) as tar:
            tar.extractall(workdir)
        return
    for jf in glob.glob("/kaggle/input/**/job.json", recursive=True):
        root = Path(jf).parent
        if (root / "run_harness.py").exists():
            shutil.copytree(root, workdir, dirs_exist_ok=True)
            return
    sys.exit("code bundle not found under /kaggle/input; is the code dataset attached?")


def wait_for_server(url: str, timeout_s: int = 1200) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/models", timeout=5):
                return
        except Exception:  # noqa: BLE001 - server still starting
            time.sleep(10)
    raise RuntimeError(f"model server at {url} did not come up in {timeout_s}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", default=None, help="job spec JSON (default: the one in the bundle)")
    ap.add_argument("--local", action="store_true", help="run from the current checkout, skip installs")
    ap.add_argument("--server", choices=["vllm", "none"], default="vllm")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    started = time.time()
    if args.local:
        workdir = Path.cwd()
        out = Path(args.out or "kaggle_local_out")
    else:
        workdir = Path("/tmp/verima_code")  # outside /kaggle/working, so it is not saved as output
        out = Path(args.out or "/kaggle/working/out")
        workdir.mkdir(parents=True, exist_ok=True)
        unpack_bundle(workdir)
    os.chdir(workdir)
    sys.path.insert(0, str(workdir))  # this script runs from /kaggle/src, not the repo
    job = json.loads(Path(args.job or "job.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    run_id = job["run_id"]
    log(f"run {run_id}, chunk {job.get('chunk', 0)}: {len(job['tasks'])} tasks, profile {job['profile']}")

    # Results pulled from an earlier, unfinished run of this chunk.
    if Path("resume_results").exists():
        shutil.copytree("resume_results", "result", dirs_exist_ok=True)
        log("restored earlier results for --resume")

    if not args.local:
        sh("apt-get -qq update && apt-get -qq install -y iverilog > /dev/null")
        sh(f"{sys.executable} -m pip install -q -r requirements.txt fastembed")
        if args.server == "vllm":
            sh(f"{sys.executable} -m pip install -q {job.get('vllm_pip', 'vllm')}")
    iverilog_version = subprocess.run(["iverilog", "-V"], capture_output=True, text=True).stdout.splitlines()[:1]

    meta = {
        "run_id": run_id,
        "chunk": job.get("chunk", 0),
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "iverilog": iverilog_version,
        "gpus": job.get("gpus", 1) if args.server == "vllm" else 0,
    }
    (out / "job_meta.json").write_text(json.dumps(meta, indent=2))

    # Preflight: the reference designs must pass on this machine's simulator.
    if job.get("preflight", True) and job.get("benchmark") == "RTLLM2":
        rc = sh(f"{sys.executable} scripts/validate_rtllm2_golden.py --all --output {out}/golden_check.json", check=False)
        if rc != 0:
            log("WARNING: golden-design preflight failed; results on this machine may differ from the Mac")

    # Indexes are git-ignored; build the starting-design index if the bundle lacks it.
    if not Path("data/indexes/rtl_designs.jsonl").exists() and "--no-all-knowledge" not in job["harness_args"]:
        sh(f"{sys.executable} scripts/build_rtl_index.py")

    servers: list[subprocess.Popen] = []
    urls: list[str] = []
    if args.server == "vllm":
        from rtl_harness.core.model_config import get_profile

        profile = get_profile(job["profile"])
        for gpu in range(job.get("gpus", 1)):
            port = 8000 + gpu
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
            cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
                   "--model", profile.model_id, "--port", str(port), *job.get("vllm_args", [])]
            log("starting vLLM: " + " ".join(cmd))
            servers.append(subprocess.Popen(cmd, env=env, stdout=open(out / f"vllm_gpu{gpu}.log", "w"), stderr=subprocess.STDOUT))
            urls.append(f"http://localhost:{port}/v1")
        for url in urls:
            wait_for_server(url)
        log("model servers ready")

    # Shard tasks across workers. Each shard keeps a fixed run id so --resume works.
    n_shards = max(1, job.get("workers_per_gpu", 1) * max(1, len(urls) or 1))
    tasks = job["tasks"]
    procs = []
    for s in range(n_shards):
        shard_tasks = tasks[s::n_shards]
        if not shard_tasks:
            continue
        shard_id = f"{run_id}_s{s}"
        task_file = Path(f"tasks_{shard_id}.txt")
        task_file.write_text("\n".join(shard_tasks) + "\n")
        env = dict(os.environ)
        if urls:
            env["RTL_BASE_URL"] = urls[s % len(urls)]
        cmd = [sys.executable, "-u", "run_harness.py", "--model", job["profile"],
               "--benchmark", job["benchmark"], "--task-file", str(task_file),
               "--run_id", shard_id, "--resume",
               "--stop-after-minutes", str(job.get("stop_after_minutes", 660)),
               *job["harness_args"]]
        log(f"shard {s}: {len(shard_tasks)} tasks -> {shard_id}")
        procs.append(subprocess.Popen(cmd, env=env, stdout=open(out / f"{shard_id}.log", "w"), stderr=subprocess.STDOUT))

    codes = [p.wait() for p in procs]
    for srv in servers:
        srv.send_signal(signal.SIGINT)

    # Copy results out (Kaggle only keeps /kaggle/working).
    res_out = out / "result"
    res_out.mkdir(parents=True, exist_ok=True)
    for f in glob.glob(f"result/{run_id}_s*"):
        shutil.copy(f, res_out)
    for d in glob.glob(f"result/harness_traces/{run_id}_s*"):
        shutil.copytree(d, res_out / "harness_traces" / Path(d).name, dirs_exist_ok=True)
    for d in glob.glob(f"{job['profile']}/{run_id}_s*"):
        shutil.copytree(d, out / "generated" / Path(d).name, dirs_exist_ok=True)
    meta.update(
        {
            "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "session_hours": round((time.time() - started) / 3600, 3),
            "shard_exit_codes": codes,
        }
    )
    (out / "job_meta.json").write_text(json.dumps(meta, indent=2))
    log(f"done in {meta['session_hours']} h; shard exit codes {codes}")


if __name__ == "__main__":
    main()
