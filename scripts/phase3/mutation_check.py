#!/usr/bin/env python3
"""How strong is the differential testbench? Make simple one-operator
mutants of each dev reference and count how many the testbench catches.
Mutants that do not compile are skipped. Some survivors are equivalent
mutants (no behaviour change), so 100% is not expected.

  mutation_check.py --dev ~/data/verilogdb/splits/v1/dev.jsonl [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import difftb  # noqa: E402

MUTATIONS = [
    (r"\+(?!\+)", "-"),
    (r"(?<!&)&(?!&)", "|"),
    (r"==", "!="),
    (r"1'b0", "1'b1"),
    (r"<(?![=<])", ">"),
    (r"\^", "&"),
    (r"\|\|", "&&"),
    (r"~", ""),
]


def mutants(code: str):
    start = code.find(";", code.find("module"))
    for pat, rep in MUTATIONS:
        hits = list(re.finditer(pat, code[start:]))
        if hits:
            k = hits[len(hits) // 2].start() + start
            yield pat, code[:k] + re.sub(pat, rep, code[k:], count=1)


def one(r: dict) -> dict:
    code, top = r["verilog_code"], r["_top"]
    out = {"id": r["id"], "total": 0, "caught": 0, "missed": []}
    for pat, mut in mutants(code):
        res = difftb.simulate(code, mut, top)
        if res.get("why") == "compile":
            continue
        out["total"] += 1
        if res.get("ok"):
            out["missed"].append(pat)
        else:
            out["caught"] += 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", type=Path, default=Path.home() / "data/verilogdb/splits/v1/dev.jsonl")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    recs = [json.loads(l) for l in a.dev.read_text().splitlines() if l.strip()]
    with ProcessPoolExecutor(a.jobs) as ex:
        res = list(ex.map(one, recs))
    tot = sum(r["total"] for r in res)
    caught = sum(r["caught"] for r in res)
    weak = [r["id"] for r in res if r["total"] and r["caught"] / r["total"] < 0.5]
    summary = {"tasks": len(res), "mutants": tot, "caught": caught,
               "rate": round(caught / tot, 3) if tot else None, "weak_tasks": weak}
    print(json.dumps(summary, indent=1))
    if a.json:
        a.json.write_text(json.dumps({"summary": summary, "per_task": res}, indent=1) + "\n")


if __name__ == "__main__":
    main()
