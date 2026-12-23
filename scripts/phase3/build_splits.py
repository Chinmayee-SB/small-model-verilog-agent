#!/usr/bin/env python3
"""Phase 3: build the build split and the dev set from VerilogDB.

VerilogDB stays outside the repo (upstream licences). This script reads the
raw JSON records, filters them, removes anything that leaks from the test
benchmarks (RTLLM v2, VerilogEval v2) and writes:

  <out>/build.jsonl      records the big model may learn from (memory build)
  <out>/dev.jsonl        60-100 tuning tasks, graded by differential testbench
  <out>/leak_report.json what was dropped for leakage and why
  <out>/manifest.json    counts, thresholds, seed, input hash

Only record ids and the reports are meant to be committed (splits/ in repo).

Leak criteria, any one drops the record's whole module-name group:
  1. name: record module name == a benchmark task name or a module name
     defined in a benchmark reference (normalised)
  2. exact code: normalised code hash equals a benchmark reference
  3. code similarity: token 5-gram Jaccard >= --code-sim vs any reference
  4. spec similarity: description word Jaccard >= --spec-sim vs any
     benchmark prompt
Groups (all records sharing a normalised module name) never straddle splits.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phase3"))
import difftb  # noqa: E402
import mutation_check  # noqa: E402

STOP = set(
    "a an the and or of to in on for with by is are be this that it its as at from "
    "module design input inputs output outputs signal signals when which while based "
    "using value values bit bits each into".split()
)
SPEC_CONTAIN = 0.85  # description-in-prompt containment that counts as the same task
NAME_FUZZ = 0.88     # name similarity (difflib ratio) that counts as the same name
CELL_LIB = re.compile(r"^(sky130|gf180|tsmc|cell_|lvt_|hvt_|sg13|ihp)", re.I)


def norm_name(text: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")


def strip_comments(code: str) -> str:
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
    return re.sub(r"//.*", "", code)


def norm_code(code: str) -> str:
    return re.sub(r"\s+", "", strip_comments(code)).lower()


TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_$]*|\d+'[sS]?[bBoOdDhH][0-9a-fA-F_xXzZ?]+|\d+|\S")


def shingles(code: str, n: int = 5) -> frozenset:
    toks = TOKEN.findall(strip_comments(code))
    if len(toks) < n:
        return frozenset([tuple(toks)])
    return frozenset(tuple(toks[i : i + n]) for i in range(len(toks) - n + 1))


def words(text: str) -> frozenset:
    return frozenset(
        w for w in re.findall(r"[a-z][a-z0-9_]+", text.lower()) if w not in STOP and len(w) > 2
    )


def jaccard(a: frozenset, b: frozenset) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def module_names(code: str) -> set[str]:
    return {norm_name(m) for m in re.findall(r"\bmodule\s+([A-Za-z_][A-Za-z0-9_$]*)", code)}


# --------------------------------------------------------------------------- benchmarks
def load_benchmarks(root: Path) -> dict:
    tasks, refs, prompts = set(), [], []
    for rel in ["data/RTLLM_v2", "data/RTLLM_V2_WAVE"]:
        base = root / rel
        if not base.exists():
            continue
        for child in sorted(base.iterdir()):
            if not child.is_dir():
                continue
            tasks.add(norm_name(child.name))
            for f in list(child.glob("verified*.v")) + list(child.glob("*ref*.v")):
                refs.append((f"{rel}/{child.name}/{f.name}", f.read_text(errors="ignore")))
            d = child / "design_description.txt"
            if d.exists():
                prompts.append((f"{rel}/{child.name}", d.read_text(errors="ignore")))
    ve = root / "data/verilog_Eval_v2/dataset_dumpall"
    for p in sorted(ve.glob("Prob*_prompt.txt")):
        task = re.sub(r"^Prob\d+_", "", p.stem).removesuffix("_prompt")
        tasks.add(norm_name(task))
        prompts.append((f"VerilogEval/{p.stem}", p.read_text(errors="ignore")))
    for r in sorted(ve.glob("*_ref.sv")):
        refs.append((f"VerilogEval/{r.name}", r.read_text(errors="ignore")))
    ref_modules = set()
    for _, code in refs:
        ref_modules |= module_names(code)
    ref_modules -= {"refmodule", "topmodule", "ref_module", "top_module"}
    return {
        "tasks": tasks,
        "ref_modules": ref_modules,
        "ref_hashes": {hashlib.sha1(norm_code(c).encode()).hexdigest(): n for n, c in refs},
        "ref_shingles": [(n, shingles(c)) for n, c in refs],
        "prompt_words": [(n, words(t)) for n, t in prompts],
    }


# --------------------------------------------------------------------------- records
def parse_ports(raw) -> list[dict] | None:
    if isinstance(raw, list):
        return raw
    try:
        import ast

        v = ast.literal_eval(raw)
        return v if isinstance(v, list) else None
    except Exception:
        return None


def load_records(raw_dir: Path) -> list[dict]:
    recs = []
    for f in sorted(raw_dir.glob("*.json")):
        r = json.loads(f.read_text(errors="ignore"))
        r["id"] = f.stem
        r["group"] = norm_name(r.get("module_name") or f.stem)
        r["ports_list"] = parse_ports(r.get("ports"))
        try:
            r["tokens"] = int(r.get("token_count") or 0)
        except ValueError:
            r["tokens"] = 0
        recs.append(r)
    return recs


def compiles(code: str) -> bool:
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "m.v"
        src.write_text(code)
        try:
            res = subprocess.run(
                ["iverilog", "-g2012", "-o", str(Path(td) / "a.out"), str(src)],
                capture_output=True,
                timeout=20,
            )
        except subprocess.TimeoutExpired:
            return False
        return res.returncode == 0


def basic_reason(r: dict) -> str | None:
    code = r.get("verilog_code") or ""
    if not code.strip():
        return "no_code"
    if len(re.findall(r"\bmodule\b", strip_comments(code))) != 1:
        return "not_single_module"
    if "`include" in code:
        return "include"
    if CELL_LIB.match(r.get("module_name") or ""):
        return "cell_library"
    return None


# --------------------------------------------------------------------------- leak
def leak_check(r: dict, bench: dict, code_sim: float, spec_sim: float) -> list[dict]:
    hits = []
    code = r.get("verilog_code") or ""
    if r["group"] in bench["tasks"]:
        hits.append({"why": "name=task", "match": r["group"]})
    if r["group"] in bench["ref_modules"]:
        hits.append({"why": "name=ref_module", "match": r["group"]})
    h = hashlib.sha1(norm_code(code).encode()).hexdigest()
    if h in bench["ref_hashes"]:
        hits.append({"why": "exact_code", "match": bench["ref_hashes"][h]})
    sh = shingles(code)
    best = max(((jaccard(sh, s), n) for n, s in bench["ref_shingles"]), default=(0.0, ""))
    if best[0] >= code_sim:
        hits.append({"why": "code_sim", "match": best[1], "score": round(best[0], 3)})
    desc = r.get("description") or ""
    if desc:
        wd = words(desc)
        bestp = max(((jaccard(wd, s), n) for n, s in bench["prompt_words"]), default=(0.0, ""))
        if bestp[0] >= spec_sim:
            hits.append({"why": "spec_sim", "match": bestp[1], "score": round(bestp[0], 3)})
        # VerilogDB descriptions are one sentence and benchmark prompts are long,
        # so Jaccard stays low even for the same task. Containment (share of the
        # description's words found in one prompt) catches a one-line summary
        # of a benchmark task.
        if len(wd) >= 6:
            bestc = max(((len(wd & s) / len(wd), n) for n, s in bench["prompt_words"]), default=(0.0, ""))
            if bestc[0] >= SPEC_CONTAIN:
                hits.append({"why": "spec_contain", "match": bestc[1], "score": round(bestc[0], 3)})
    # near-miss names, such as a misspelling of a benchmark task name
    if len(r["group"]) >= 6:
        for t in bench["tasks"]:
            if len(t) >= 6 and t != r["group"] and SequenceMatcher(None, r["group"], t).ratio() >= NAME_FUZZ:
                hits.append({"why": "name_fuzzy", "match": t})
                break
    r["max_code_sim"] = round(best[0], 3)
    return hits


_BENCH = None


def _init(bench):
    global _BENCH
    _BENCH = bench


def _work(args):
    r, code_sim, spec_sim = args
    reason = basic_reason(r)
    out = {"id": r["id"], "reason": reason, "leak": [], "compiles": False, "max_code_sim": 0.0}
    if reason is None:
        out["leak"] = leak_check(r, _BENCH, code_sim, spec_sim)
        out["max_code_sim"] = r.get("max_code_sim", 0.0)
        out["compiles"] = compiles(r["verilog_code"])
        if out["compiles"]:
            out["dev_ok"], out["dev_why"] = difftb.dev_candidate(r)
            out["_clk"], out["_top"] = r.get("_clk"), r.get("_top")
    return out


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path.home() / "data/verilogdb/raw")
    ap.add_argument("--out", type=Path, default=Path.home() / "data/verilogdb/splits/v1")
    ap.add_argument("--ids-out", type=Path, default=ROOT / "splits/verilogdb_v1")
    ap.add_argument("--code-sim", type=float, default=0.5)
    ap.add_argument("--spec-sim", type=float, default=0.5)
    ap.add_argument("--dev-size", type=int, default=80)
    ap.add_argument("--min-kill", type=float, default=0.6,
                    help="dev task needs its testbench to catch this share of mutants")
    ap.add_argument("--near-dup", type=float, default=0.5,
                    help="5-gram Jaccard at which two designs count as the same circuit")
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N records")
    args = ap.parse_args()

    bench = load_benchmarks(ROOT)
    recs = load_records(args.raw)
    if args.limit:
        recs = recs[: args.limit]
    by_id = {r["id"]: r for r in recs}
    print(f"records {len(recs)}, benchmark tasks {len(bench['tasks'])}, refs {len(bench['ref_shingles'])}")

    with ProcessPoolExecutor(args.jobs, initializer=_init, initargs=(bench,)) as ex:
        res = list(ex.map(_work, [(r, args.code_sim, args.spec_sim) for r in recs], chunksize=64))

    stats = Counter()
    leaked_groups: dict[str, list] = defaultdict(list)
    for o in res:
        if o["leak"]:
            leaked_groups[by_id[o["id"]]["group"]].append({"id": o["id"], "hits": o["leak"]})
    # exact-duplicate code inside VerilogDB: keep one record per normalised hash
    seen_hash: dict[str, str] = {}
    keep: list[dict] = []
    for o in res:
        r = by_id[o["id"]]
        if o["reason"]:
            stats[o["reason"]] += 1
            continue
        if r["group"] in leaked_groups:
            stats["leak_group"] += 1
            continue
        if not o["compiles"]:
            stats["no_compile"] += 1
            continue
        h = hashlib.sha1(norm_code(r["verilog_code"]).encode()).hexdigest()
        if h in seen_hash:
            stats["dup_code"] += 1
            continue
        seen_hash[h] = r["id"]
        r.update({k: o.get(k) for k in ("dev_ok", "dev_why", "max_code_sim", "_clk", "_top")})
        keep.append(r)
    stats["kept"] = len(keep)
    dev_why = Counter(r["dev_why"] for r in keep if not r["dev_ok"])

    # ---- dev selection: whole groups, stratified sequential / combinational
    rng = random.Random(args.seed)
    groups: dict[str, list] = defaultdict(list)
    for r in keep:
        groups[r["group"]].append(r)
    cand = []
    for g, rs in groups.items():
        ok = [r for r in rs if r["dev_ok"]]
        if ok:
            cand.append((g, rng.choice(sorted(ok, key=lambda r: r["id"]))))
    seq = sorted([c for c in cand if difftb.is_sequential(c[1])], key=lambda c: c[0])
    comb = sorted([c for c in cand if not difftb.is_sequential(c[1])], key=lambda c: c[0])
    rng.shuffle(seq)
    rng.shuffle(comb)
    # greedy pick: skip a candidate that is a near-copy of a dev task already
    # chosen (same circuit under another name), so the dev set stays diverse
    def pick(pool, k, chosen):
        out = []
        for g, r in pool:
            if len(out) >= k:
                break
            sh = shingles(r["verilog_code"])
            if any(jaccard(sh, s2) >= args.near_dup for _, _, s2 in chosen):
                continue
            mc = mutation_check.one(r)  # weak testbench -> not a dev task
            if not mc["total"] or mc["caught"] / mc["total"] < args.min_kill:
                weak.append(r["id"])
                continue
            r["mutants"] = {"total": mc["total"], "caught": mc["caught"]}
            chosen.append((g, r, sh))
            out.append((g, r))
        return out

    chosen: list = []
    weak: list = []
    n_seq_target = args.dev_size * 6 // 10
    dev = pick(seq, n_seq_target, chosen)
    n_seq = len(dev)
    dev += pick(comb, args.dev_size - n_seq, chosen)
    dev_groups = {g for g, _ in dev}
    dev_sh = [s2 for _, _, s2 in chosen]
    build, near = [], 0
    for r in keep:
        if r["group"] in dev_groups:
            continue
        sh = shingles(r["verilog_code"])
        if any(jaccard(sh, s2) >= args.near_dup for s2 in dev_sh):
            near += 1  # near-copy of a dev task: kept out of build
            continue
        build.append(r)
    stats["build_dropped_near_dev"] = near
    stats["dev_rejected_weak_tb"] = len(weak)

    args.out.mkdir(parents=True, exist_ok=True)
    args.ids_out.mkdir(parents=True, exist_ok=True)
    fields = ("id", "module_name", "_top", "_clk", "mutants", "dev_ok", "dev_why", "description", "verilog_code", "ports_list", "classification", "tokens")
    with open(args.out / "build.jsonl", "w") as f:
        for r in build:
            f.write(json.dumps({k: r.get(k) for k in fields}) + "\n")
    with open(args.out / "dev.jsonl", "w") as f:
        for _, r in dev:
            f.write(json.dumps({k: r.get(k) for k in fields}) + "\n")
    (args.ids_out / "build_ids.txt").write_text("\n".join(sorted(r["id"] for r in build)) + "\n")
    # build tasks the differential testbench can grade: the big model can run
    # the full VeriMA loop on these to write memory (others are text-only)
    (args.ids_out / "build_testable_ids.txt").write_text(
        "\n".join(sorted(r["id"] for r in build if r.get("dev_ok"))) + "\n")
    (args.ids_out / "dev_ids.txt").write_text("\n".join(sorted(r["id"] for _, r in dev)) + "\n")

    leak = {
        "criteria": {"code_sim_5gram_jaccard": args.code_sim, "spec_sim_word_jaccard": args.spec_sim,
                     "dev_build_near_dup_jaccard": args.near_dup,
                     "spec_containment": SPEC_CONTAIN, "name_fuzzy_ratio": NAME_FUZZ},
        "leaked_groups": len(leaked_groups),
        "leaked_records": sum(len(v) for v in leaked_groups.values()),
        "by_reason": Counter(h["why"] for v in leaked_groups.values() for x in v for h in x["hits"]),
        "groups": dict(sorted(leaked_groups.items())),
        "max_code_sim_kept": max((r["max_code_sim"] or 0 for r in keep), default=0),
    }
    raw_hash = hashlib.sha1("".join(sorted(by_id)).encode()).hexdigest()
    manifest = {
        "input_records": len(recs),
        "input_ids_sha1": raw_hash,
        "seed": args.seed,
        "filter_counts": dict(stats),
        "dev_not_ok_reasons": dict(dev_why.most_common()),
        "dev_candidates": {"sequential": len(seq), "combinational": len(comb)},
        "build": {"records": len(build), "groups": len({r['group'] for r in build}),
                  "testable": sum(bool(r.get("dev_ok")) for r in build),
                  "with_description": sum(bool(r.get("description")) for r in build)},
        "dev": {"tasks": len(dev), "sequential": n_seq, "combinational": len(dev) - n_seq},
        "leak": {k: v for k, v in leak.items() if k != "groups"},
    }
    # Full report (which benchmark item each dropped group matched) stays
    # outside git; the repo copy keeps only the counts, so it names no test task.
    (args.out / "leak_report.json").write_text(json.dumps(leak, indent=1, default=list) + "\n")
    summary = {k: v for k, v in leak.items() if k != "groups"}
    (args.ids_out / "leak_report.json").write_text(json.dumps(summary, indent=1, default=list) + "\n")
        (p / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
