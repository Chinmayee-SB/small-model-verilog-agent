"""Run harness jobs on Kaggle GPUs from the Mac.

    python scripts/kaggle_jobs.py plan    configs/kaggle_job.example.json
    python scripts/kaggle_jobs.py package <run_id> <chunk>
    python scripts/kaggle_jobs.py push    <run_id> <chunk>      # needs the Kaggle token
    python scripts/kaggle_jobs.py status  <run_id> <chunk>
    python scripts/kaggle_jobs.py pull    <run_id> <chunk>
    python scripts/kaggle_jobs.py merge   <run_id>
    python scripts/kaggle_jobs.py rerun-missing <run_id>
    python scripts/kaggle_jobs.py quota

Layout:
    kaggle_jobs/<run_id>/chunk_<k>.json        planned chunks (commit these)
    kaggle_build/<run_id>/c<k>/{dataset,kernel} upload folders (generated)
    kaggle_results/<run_id>/c<k>/              pulled outputs
    kaggle_jobs/ledger.csv                      session hours per pulled chunk
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

JOBS = REPO / "kaggle_jobs"
BUILD = REPO / "kaggle_build"
RESULTS = REPO / "kaggle_results"
LEDGER = JOBS / "ledger.csv"
WEEKLY_QUOTA_HOURS = 30.0
SESSION_LIMIT_HOURS = 12.0


# ---------------------------------------------------------------- helpers
def kaggle_user(spec: dict | None = None) -> str:
    if spec and spec.get("kaggle_user"):
        return spec["kaggle_user"]
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    cred = Path.home() / ".kaggle" / "kaggle.json"
    if cred.exists():
        return json.loads(cred.read_text())["username"]
    sys.exit("Kaggle username unknown: set KAGGLE_USERNAME, add ~/.kaggle/kaggle.json, or put kaggle_user in the spec")


def require_token() -> None:
    home = Path.home() / ".kaggle"
    if not (
        os.environ.get("KAGGLE_KEY")
        or os.environ.get("KAGGLE_API_TOKEN")
        or (home / "kaggle.json").exists()
        or (home / "access_token").exists()
    ):
        sys.exit("No Kaggle API token found (~/.kaggle/kaggle.json or KAGGLE_API_TOKEN). Create one at kaggle.com > Settings > API.")


def kaggle(*args: str, capture: bool = False) -> str:
    exe = shutil.which("kaggle") or str(Path(sys.executable).parent / "kaggle")
    cmd = [exe, *args]
    print("$ " + " ".join(cmd))
    res = subprocess.run(cmd, check=True, text=True, capture_output=capture)
    return res.stdout if capture else ""


def slug(text: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in text.lower()).strip("-")[:50]


def chunk_path(run_id: str, chunk: int) -> Path:
    return JOBS / run_id / f"chunk_{chunk}.json"


def load_chunk(run_id: str, chunk: int) -> dict:
    return json.loads(chunk_path(run_id, chunk).read_text())


def kernel_id(job: dict) -> str:
    return f"{kaggle_user(job)}/{slug('verima-' + job['parent_run_id'])}"


def dataset_id(job: dict) -> str:
    return f"{kaggle_user(job)}/{slug('verima-code-' + job['parent_run_id'])}"


def all_tasks(benchmark: str) -> list[str]:
    from rtl_harness.benchmarks import BenchmarkRegistry

    reg = BenchmarkRegistry(verilog_eval_dir=REPO / "data" / "verilog_Eval_v2" / "dataset_dumpall")
    return reg.loader(benchmark).list_tasks()


def memory_is_online(harness_args: list[str]) -> bool:
    if "--no-all-memory" in harness_args or "--no_insight" in harness_args:
        return False
    if "--memory-mode" in harness_args:
        return harness_args[harness_args.index("--memory-mode") + 1] == "online"
    return True  # the harness default


# ---------------------------------------------------------------- commands
def cmd_plan(args) -> None:
    spec = json.loads(Path(args.spec).read_text())
    run_id = spec["run_id"]
    tasks = spec.get("tasks") or all_tasks(spec["benchmark"])
    gpus = int(spec.get("gpus", 2))
    workers = int(spec.get("workers_per_gpu", 4))
    shards = gpus * workers
    variants = spec.get("variants") or [{"name": "main", "harness_args": []}]
    for v in variants:
        if not v["name"].replace("-", "").isalnum():
            sys.exit(f"variant name {v['name']!r}: use letters, digits and '-' only")
        if memory_is_online([*spec.get("harness_args", []), *v.get("harness_args", [])]):
            print(f"note: variant {v['name']} uses online memory; it runs its tasks in order on one worker")
    if spec.get("cost_from"):
        spec["task_cost"] = task_costs(spec["cost_from"])
    budget_h = float(spec.get("budget_hours", 11.0))
    if budget_h >= SESSION_LIMIT_HOURS:
        sys.exit(f"budget_hours must stay under Kaggle's {SESSION_LIMIT_HOURS} h session limit")
    est = float(spec["est_seconds_per_task"])
    setup_h = float(spec.get("setup_hours", 0.5))
    per_chunk = max(1, int((budget_h - setup_h) * 3600 * shards / est / len(variants)))
    chunks = [tasks[i : i + per_chunk] for i in range(0, len(tasks), per_chunk)]
    out_dir = JOBS / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, chunk_tasks in enumerate(chunks):
        job = {
            **{key: v for key, v in spec.items() if key not in {"tasks"}},
            "parent_run_id": run_id,
            "run_id": f"{run_id}_c{k}",
            "chunk": k,
            "tasks": chunk_tasks,
            "stop_after_minutes": int((budget_h - setup_h) * 60),
        }
        chunk_path(run_id, k).write_text(json.dumps(job, indent=2))
    est_h = len(tasks) * len(variants) * est / shards / 3600
    print(
        f"{run_id}: {len(variants)} variant(s) x {len(tasks)} tasks -> {len(chunks)} chunk(s) of <= {per_chunk} tasks; "
        f"{shards} workers; est. {est_h:.1f} h of model time + {setup_h} h setup per chunk"
    )


def cmd_package(args) -> Path:
    job = load_chunk(args.run_id, args.chunk)
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    if dirty:
        print("WARNING: uncommitted changes are NOT in the bundle (it is built from git HEAD):\n" + dirty)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()

    base = BUILD / args.run_id / f"c{args.chunk}"
    if base.exists():
        shutil.rmtree(base)
    ds, kn = base / "dataset", base / "kernel"
    ds.mkdir(parents=True)
    kn.mkdir(parents=True)

    archive = base / "head.tar"
    subprocess.run(["git", "archive", "--format=tar", "-o", str(archive), "HEAD"], cwd=REPO, check=True)
    # Named .bundle, not .tar.gz: Kaggle auto-extracts known archive types.
    with tarfile.open(ds / "code.bundle", "w:gz") as out, tarfile.open(archive) as src:
        for member in src.getmembers():
            out.addfile(member, src.extractfile(member) if member.isfile() else None)
        job_bytes = json.dumps({**job, "git_commit": commit}, indent=2).encode()
        info = tarfile.TarInfo("job.json")
        info.size = len(job_bytes)
        import io

        out.addfile(info, io.BytesIO(job_bytes))
        if (REPO / "data" / "indexes").exists():
            out.add(REPO / "data" / "indexes", arcname="data/indexes")
        # Generated, git-ignored benchmark folders (VerilogDB dev set) go in
        # the private dataset only when the job needs them.
        if job.get("benchmark") == "VDB_DEV":
            for name in ("VDB_DEV", "VDB_DEV_WAVE"):
                if not (REPO / "data" / name).exists():
                    raise SystemExit(f"data/{name} missing: run scripts/phase3/make_dev_benchmark.py")
                out.add(REPO / "data" / name, arcname=f"data/{name}")
        # Frozen memory banks (git-ignored) go in only when the job uses them.
        if "data/banks/" in json.dumps(job):
            if not (REPO / "data" / "banks").exists():
                raise SystemExit("data/banks missing: run scripts/phase5/build_banks.py")
            out.add(REPO / "data" / "banks", arcname="data/banks")
        prior = RESULTS / args.run_id / f"c{args.chunk}" / "out" / "result"
        if prior.exists():
            out.add(prior, arcname="resume_results")
            print(f"included earlier results from {prior} for --resume")
    archive.unlink()

    (ds / "dataset-metadata.json").write_text(
        json.dumps(
            {"title": f"verima-code-{job['parent_run_id']}"[:50], "id": dataset_id(job), "licenses": [{"name": "other"}]},
            indent=2,
        )
    )
    shutil.copy(REPO / "kaggle" / "run_job.py", kn / "run_job.py")
    (kn / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": kernel_id(job),
                "title": slug("verima-" + job["parent_run_id"]),
                "code_file": "run_job.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": True,
                "enable_internet": True,
                "dataset_sources": [dataset_id(job)],
                "competition_sources": [],
                "kernel_sources": [],
            },
            indent=2,
        )
    )
    print(f"packaged {job['run_id']} (commit {commit}) -> {base}")
    return base


def cmd_push(args) -> None:
    require_token()
    base = cmd_package(args)
    job = load_chunk(args.run_id, args.chunk)
    ds = base / "dataset"
    try:
        kaggle("datasets", "version", "-p", str(ds), "-m", job["run_id"], "-r", "skip", "-d")
    except subprocess.CalledProcessError:
        # First push for this run: the dataset does not exist yet.
        kaggle("datasets", "create", "-p", str(ds), "-r", "skip")
    # A new dataset version takes a little while to process; a kernel pushed
    # before it is ready runs without its data source.
    import time
    time.sleep(30)  # status can still report the previous version as ready
    for _ in range(60):
        state = kaggle("datasets", "status", dataset_id(job), capture=True).strip().lower()
        if "ready" in state:
            break
        time.sleep(10)
    else:
        sys.exit(f"dataset {dataset_id(job)} not ready after 10 minutes: {state}")
    # Kill the session soon after the planned budget, so a hang can't burn a full 12 h of quota.
    timeout = int(min(SESSION_LIMIT_HOURS, float(job.get("budget_hours", 11.0)) + 1.0) * 3600)
    kaggle("kernels", "push", "-p", str(base / "kernel"), "--accelerator", job.get("accelerator", "NvidiaTeslaT4"), "-t", str(timeout))
    print(f"pushed. Check with: python scripts/kaggle_jobs.py status {args.run_id} {args.chunk}")


def cmd_status(args) -> None:
    require_token()
    print(kaggle("kernels", "status", kernel_id(load_chunk(args.run_id, args.chunk)), capture=True))


def cmd_pull(args) -> None:
    require_token()
    job = load_chunk(args.run_id, args.chunk)
    dest = RESULTS / args.run_id / f"c{args.chunk}"
    dest.mkdir(parents=True, exist_ok=True)
    kaggle("kernels", "output", kernel_id(job), "-p", str(dest), "-o")
    meta_path = dest / "out" / "job_meta.json"
    if not meta_path.exists():
        found = list(dest.rglob("job_meta.json"))
        meta_path = found[0] if found else meta_path
    if meta_path.exists():
        record_ledger(json.loads(meta_path.read_text()))
    print(f"pulled into {dest}")


def record_ledger(meta: dict) -> None:
    JOBS.mkdir(exist_ok=True)
    new = not LEDGER.exists()
    rows = [] if new else list(csv.DictReader(LEDGER.open()))
    key = (meta["run_id"], meta.get("started_utc", ""))
    if any((r["run_id"], r["started_utc"]) == key for r in rows):
        return
    with LEDGER.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run_id", "started_utc", "finished_utc", "session_hours", "gpus"])
        if new:
            w.writeheader()
        w.writerow({k: meta.get(k, "") for k in w.fieldnames})


def cmd_quota(args) -> None:
    if not LEDGER.exists():
        print("no Kaggle runs recorded yet")
        return
    since = datetime.now(timezone.utc) - timedelta(days=7)
    used = 0.0
    for r in csv.DictReader(LEDGER.open()):
        if r["started_utc"] and datetime.fromisoformat(r["started_utc"]) >= since:
            used += float(r["session_hours"] or 0)
    print(f"last 7 days: {used:.1f} of ~{WEEKLY_QUOTA_HOURS:.0f} GPU hours ({WEEKLY_QUOTA_HOURS - used:.1f} left)")
    print("Kaggle's own counter (kaggle.com > Settings) is the authority; this ledger only sees pulled runs.")


# Summary CSVs: <run>_c<k>[_<variant>]_(s|t)<n>.csv. No variant = "main" (older runs).
def _summary_re(run_id: str) -> re.Pattern:
    return re.compile(rf"^{re.escape(run_id)}_c\d+(?:_(?P<v>[A-Za-z0-9-]+))?_[st]\d+(?P<ck>_checkpoint\.json|\.csv)$")


def _collect(run_id: str) -> tuple[dict[str, dict[str, dict]], list[str]]:
    """rows[variant][task] for every pulled result, and the planned task list."""
    rows: dict[str, dict[str, dict]] = {}
    pat = _summary_re(run_id)
    files = sorted(RESULTS.glob(f"{run_id}/c*/**/result/{run_id}_c*"))
    for f in files:
        m = pat.match(f.name)
        if m and m["ck"] == ".csv":
            for r in csv.DictReader(f.open()):
                rows.setdefault(m["v"] or "main", {})[r["design_name"]] = r
    # Items stopped by the time limit have no CSV yet; fall back to checkpoints.
    for f in files:
        m = pat.match(f.name)
        if m and m["ck"] != ".csv":
            ck = json.loads(f.read_text())
            for t in ck.get("finished_tasks", []):
                rows.setdefault(m["v"] or "main", {}).setdefault(t, {"design_name": t, **ck["result_dic"][t]})
    planned = []
    for f in sorted((JOBS / run_id).glob("chunk_*.json")):
        planned += json.loads(f.read_text())["tasks"]
    return rows, planned


def task_costs(run_id: str) -> dict[str, float]:
    """Per-task wall seconds from an earlier pulled run, to start slow tasks first."""
    rows, _ = _collect(run_id)
    cost: dict[str, float] = {}
    for per_task in rows.values():
        for t, r in per_task.items():
            try:
                cost[t] = max(cost.get(t, 0.0), float(r.get("wall_seconds") or 0))
            except ValueError:
                pass
    return cost


def cmd_merge(args) -> None:
    rows, planned = _collect(args.run_id)
    if not rows:
        sys.exit(f"no pulled results for {args.run_id} under {RESULTS}")
    for variant, per_task in sorted(rows.items()):
        name = args.run_id if variant == "main" else f"{args.run_id}_{variant}"
        out = REPO / "result" / f"{name}_merged.csv"
        out.parent.mkdir(exist_ok=True)
        fields = list(next(iter(per_task.values())).keys())
        with out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for t in planned:
                if t in per_task:
                    w.writerow(per_task[t])
        passed = sum(int(r.get("func_success", 0) or 0) for r in per_task.values())
        missing = [t for t in planned if t not in per_task]
        print(f"{name}: {len(per_task)}/{len(planned)} tasks done, {passed} passed -> {out}")
        if missing:
            print(f"  {len(missing)} missing: {', '.join(missing[:10])}{' ...' if len(missing) > 10 else ''}")
    if any(t not in per for per in rows.values() for t in planned):
        print(f"rerun missing tasks with: python scripts/kaggle_jobs.py rerun-missing {args.run_id}")


def cmd_rerun_missing(args) -> None:
    rows, planned = _collect(args.run_id)
    variants = [v["name"] for v in (json.loads(sorted((JOBS / args.run_id).glob("chunk_*.json"))[0].read_text()).get("variants") or [{"name": "main"}])]
    missing = [t for t in planned if any(t not in rows.get(v, {}) for v in variants)]
    if not missing:
        print("nothing missing")
        return
    existing = sorted((JOBS / args.run_id).glob("chunk_*.json"))
    template = json.loads(existing[0].read_text())
    k = len(existing)
    job = {**template, "run_id": f"{args.run_id}_c{k}", "chunk": k, "tasks": missing}
    chunk_path(args.run_id, k).write_text(json.dumps(job, indent=2))
    print(f"chunk {k}: {len(missing)} missing tasks. Push with: python scripts/kaggle_jobs.py push {args.run_id} {k}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("spec")
    p.set_defaults(fn=cmd_plan)
    for name, fn in [("package", cmd_package), ("push", cmd_push), ("status", cmd_status), ("pull", cmd_pull)]:
        p = sub.add_parser(name)
        p.add_argument("run_id")
        p.add_argument("chunk", type=int)
        p.set_defaults(fn=fn)
    for name, fn in [("merge", cmd_merge), ("rerun-missing", cmd_rerun_missing)]:
        p = sub.add_parser(name)
        p.add_argument("run_id")
        p.set_defaults(fn=fn)
    sub.add_parser("quota").set_defaults(fn=cmd_quota)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
