#!/usr/bin/env python3
"""Turn dev.jsonl into a benchmark the harness can run (--benchmark VDB_DEV).

Writes two folders in the RTLLM v2 layout:

  <root>/VDB_DEV_WAVE/<task>/  design_description.txt, verified_<task>.v,
                               testbench.v (differential, dumps wave.vcd)
                               -> used for wave debug inside the loop
  <root>/VDB_DEV/<task>/       design_description.txt, testbench.v with the
                               reference inlined -> final pass/fail

The reference is renamed verified_<top>. The task prompt is the VerilogDB
description plus the exact module interface (name, ports, widths, parameter
defaults), because the candidate is wired to the testbench by port name.
The folders hold VerilogDB code, so they stay out of git (data/VDB_DEV*).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import difftb  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def params_of(code: str) -> list[str]:
    """Parameter declarations as written, e.g. 'parameter WIDTH = 8'."""
    out = []
    head = code[: code.find(";", code.find("module"))]
    for m in re.finditer(r"parameter\s+(?:integer\s+)?(?:\[[^\]]*\]\s*)?([A-Za-z_]\w*)\s*=\s*([^,;)]+)", code):
        decl = f"{m.group(1)} = {m.group(2).strip()}"
        if decl not in out:
            out.append(decl)
    return out if "#" in head else []


def spec_text(r: dict, top: str, ports: dict) -> str:
    lines = [r["description"].strip(), "", f"Module name: {top}", ""]
    ps = params_of(r["verilog_code"])
    if ps:
        lines.append("Parameters (keep these defaults):")
        lines += [f"  {p}" for p in ps]
        lines.append("")
    lines.append("Ports:")
    for p, (d, w) in ports.items():
        rng = f"[{w-1}:0] " if w > 1 else ""
        lines.append(f"  {d} {rng}{p}")
    lines += ["", f"Write the complete Verilog module `{top}` with exactly these port names and widths."]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", type=Path, default=Path.home() / "data/verilogdb/splits/v1/dev.jsonl")
    ap.add_argument("--root", type=Path, default=ROOT / "data")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--name", default="VDB_DEV", help="VDB_DEV, or VDB_BUILD for a build-split sample")
    ap.add_argument("--sample", type=int, default=None, help="use this many random records (seeded)")
    ap.add_argument("--sample-seed", type=int, default=7)
    a = ap.parse_args()
    wave_root, final_root = a.root / f"{a.name}_WAVE", a.root / a.name
    for d in (wave_root, final_root):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    n = 0
    mapping: dict[str, str] = {}
    lines = [ln for ln in a.dev.read_text().splitlines() if ln.strip()]
    if a.sample is not None:
        import random
        random.Random(a.sample_seed).shuffle(lines)
    for line in lines:
        if a.sample is not None and n >= a.sample:
            break
        r = json.loads(line)
        if not (r.get("description") or "").strip():
            continue  # some build records have no description
        code = r["verilog_code"]
        info = difftb.ports_of(code, r.get("_top"))
        if info is None:
            print("skip (ports)", r["id"])
            continue
        top, ports = info
        clk, rst, low = difftb.classify(ports, code)
        cycles = difftb.SEQ_COMB_CYCLES[0 if clk else 1]
        ref = difftb.rename_module(code, top, f"verified_{top}")
        # task id = module name, as in RTLLM: the harness checks the candidate's
        # module name against the task id and names the testbench <task>_tb
        tid = top
        if tid.lower() in {k.lower() for k in mapping}:  # macOS folders ignore case
            print("skip (duplicate module name)", r["id"], tid)
            continue
        mapping[tid] = r["id"]
        spec = spec_text(r, top, ports)
        common = dict(top=top, ports=ports, clk=clk, rst=rst, low=low, seed=a.seed,
                      cycles=cycles, consts=difftb.constants(code), ref_name=f"verified_{top}", tb_name=f"{top}_tb")
        w = wave_root / tid
        w.mkdir()
        (w / "design_description.txt").write_text(spec)
        (w / f"verified_{tid}.v").write_text(ref)
        (w / "testbench.v").write_text(difftb.make_tb(**common, wave=True))
        f = final_root / tid
        f.mkdir()
        (f / "design_description.txt").write_text(spec)
        (f / "testbench.v").write_text(difftb.make_tb(**common, wave=False) + "\n" + ref)
        # the evaluator looks the reference file up even when it does not
        # concatenate it; the copy inside testbench.v is the one compiled
        (f / f"verified_{tid}.v").write_text(ref)
        n += 1
    (final_root / "tasks.json").write_text(json.dumps(mapping, indent=1, sort_keys=True) + "\n")
    print(f"wrote {n} tasks to {wave_root} and {final_root}")


if __name__ == "__main__":
    main()
