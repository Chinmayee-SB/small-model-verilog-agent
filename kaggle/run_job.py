"""Kaggle job entry point (the "notebook"). Also runs locally for testing.

On Kaggle it:
  1. unpacks the code bundle from the attached dataset,
  2. installs Icarus Verilog, vLLM and Python deps,
  3. checks the testbenches with the reference designs (preflight),
  4. starts one vLLM server per GPU,
  5. runs every (variant, task) pair from a shared work queue on
     gpus x workers_per_gpu workers; each item has a fixed run id and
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


def is_online(args: list[str]) -> bool:
    if "--no-all-memory" in args or "--no_insight" in args:
        return False
    if "--memory-mode" in args:
        return args[args.index("--memory-mode") + 1] == "online"
    return True  # the harness default


def variants_of(job: dict) -> list[dict]:
    """Experiments packed into this session. All share the model servers.
    Without "variants" the job is one experiment, named "main"."""
    out = []
    for v in job.get("variants") or [{"name": "main", "harness_args": []}]:
        name = v["name"]
        if not name.replace("-", "").isalnum():
            raise SystemExit(f"variant name {name!r}: use letters, digits and '-' only")
        out.append({"name": name, "harness_args": [*job.get("harness_args", []), *v.get("harness_args", [])]})
    return out


def run_work_queue(job: dict, urls: list[str], out: Path) -> list[int]:
    """Run every (variant, task) pair on a pool of workers.

    Frozen/off memory: each task is its own harness process with run id
    <run>_<variant>_t<i>, pulled from a shared queue, slowest tasks first (from
    job["task_cost"] when given). A worker picks the next task as soon as it is
    free, so one slow task no longer holds up a whole shard, and many packed
    experiments keep the GPUs busy. Online memory must see tasks in order, so
    such a variant runs as one sequential process (<run>_<variant>_s0).
    Each run id is fixed and uses --resume, so a rerun skips finished work.
    """
    import queue
    import threading

    run_id = job["run_id"]
    tasks = job["tasks"]
    cost = job.get("task_cost") or {}
    deadline = time.time() + 60 * float(job.get("stop_after_minutes", 660))
    n_workers = max(1, job.get("workers_per_gpu", 1) * max(1, len(urls) or 1))

    items = []  # (cost, run id, task list, args)
    for v in variants_of(job):
        if is_online(v["harness_args"]):
            items.append((float("inf"), f"{run_id}_{v['name']}_s0", tasks, v["harness_args"]))
        else:
            for i, t in enumerate(tasks):
                items.append((float(cost.get(t, 0)), f"{run_id}_{v['name']}_t{i}", [t], v["harness_args"]))
    items.sort(key=lambda x: -x[0])
    q: "queue.Queue" = queue.Queue()
    for it in items:
        q.put(it)
    log(f"{len(items)} work items ({len(variants_of(job))} variant(s) x {len(tasks)} tasks) on {n_workers} workers")

    codes: list[int] = []
    lock = threading.Lock()

    def healthy(url: str) -> bool:
        import urllib.request

        try:
            with urllib.request.urlopen(url.rstrip("/") + "/models", timeout=10) as r:
                return r.status == 200
        except Exception:
            return False

    def live_url(w: int):
        # Prefer this worker's own server; fall back to any live one.
        order = urls[w % len(urls):] + urls[: w % len(urls)]
        return next((u for u in order if healthy(u)), None)

    def worker(w: int) -> None:
        env = dict(os.environ)
        while True:
            try:
                item = q.get_nowait()
            except queue.Empty:
                return
            _, rid, ts, hargs = item
            if urls:
                url = live_url(w)
                if url is None:
                    # No model server left: stop instead of failing every item.
                    q.put(item)
                    log(f"worker {w}: no live model server; stopping")
                    return
                env["RTL_BASE_URL"] = url
            if time.time() > deadline:
                log(f"time budget reached; leaving {rid} for a rerun")
                continue
            task_file = Path(f"tasks_{rid}.txt")
            task_file.write_text("\n".join(ts) + "\n")
            left = max(1, int((deadline - time.time()) / 60))
            cmd = [sys.executable, "-u", "run_harness.py", "--model", job["profile"],
                   "--benchmark", job["benchmark"], "--task-file", str(task_file),
                   "--run_id", rid, "--resume", "--stop-after-minutes", str(left), *hargs]
            with open(out / "logs" / f"{rid}.log", "w") as fh:
                rc = subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
            if rc != 0 and urls and not healthy(env["RTL_BASE_URL"]):
                # The server died under this item: put it back for a live one.
                log(f"{rid}: server {env['RTL_BASE_URL']} down; requeued")
                q.put(item)
                continue
            with lock:
                codes.append(rc)
                done = len(codes)
            if rc != 0 or done % 10 == 0 or done == len(items):
                log(f"[{done}/{len(items)}] {rid} rc={rc}")

    (out / "logs").mkdir(parents=True, exist_ok=True)
    threads = [threading.Thread(target=worker, args=(w,)) for w in range(n_workers)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return codes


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
        if args.server == "vllm" and job.get("vllm_venv_python"):
            # vLLM in its own venv (outside /kaggle/working, so it is not
            # saved as output). vLLM >= 0.9 has no fast attention on T4;
            # 0.8.5 uses the V0 engine with xformers: ~2.5x faster prefill.
            sh(f"{sys.executable} -m pip install -q uv")
            sh(f"uv venv -q --python {job['vllm_venv_python']} /tmp/vllmenv")
            sh(f"uv pip install -q --python /tmp/vllmenv/bin/python {job.get('vllm_pip', 'vllm')}")
        elif args.server == "vllm":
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
            vpy = "/tmp/vllmenv/bin/python" if job.get("vllm_venv_python") else sys.executable
            cmd = [vpy, "-m", "vllm.entrypoints.openai.api_server",
                   "--model", profile.model_id, "--port", str(port), *job.get("vllm_args", [])]
            log("starting vLLM: " + " ".join(cmd))
            servers.append(subprocess.Popen(cmd, env=env, stdout=open(out / f"vllm_gpu{gpu}.log", "w"), stderr=subprocess.STDOUT))
            urls.append(f"http://localhost:{port}/v1")
        for url in urls:
            wait_for_server(url)
        log("model servers ready")

    codes = run_work_queue(job, urls, out)
    for srv in servers:
        srv.send_signal(signal.SIGINT)

    # Copy results out (Kaggle only keeps /kaggle/working).
    res_out = out / "result"
    res_out.mkdir(parents=True, exist_ok=True)
    for f in glob.glob(f"result/{run_id}_*"):
        if Path(f).is_file():
            shutil.copy(f, res_out)
    for d in glob.glob(f"result/harness_traces/{run_id}_*"):
        shutil.copytree(d, res_out / "harness_traces" / Path(d).name, dirs_exist_ok=True)
    for d in glob.glob(f"{job['profile']}/{run_id}_*"):
        shutil.copytree(d, out / "generated" / Path(d).name, dirs_exist_ok=True)
    meta.update(
        {
            "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "session_hours": round((time.time() - started) / 3600, 3),
            "exit_codes_nonzero": sum(1 for c in codes if c), "work_items_done": len(codes),
        }
    )
    (out / "job_meta.json").write_text(json.dumps(meta, indent=2))
    log(f"done in {meta['session_hours']} h; {len(codes)} items, {meta['exit_codes_nonzero']} non-zero exits")


if __name__ == "__main__":
    main()
