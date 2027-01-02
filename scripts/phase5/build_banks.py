"""Write the frozen memory banks used at test time (M2 to M5) into data/banks/.

M2  big-model raw lessons, the same 57 tasks as M3 (so M3 vs M2 is format only)
M3  the same lessons rewritten into the ECE schema (build_m3_bank.py)
M4  expert rules (memory_banks/m4_expert_rules.jsonl)
M5  M3 + M4
M6  is not a file: it is the M3 bank run with --memory-retrieval random

Structured entries carry their tags in the text the model sees, so the
harness needs no special case. data/banks/ is git-ignored (lessons are
derived from VerilogDB build tasks); bank_manifest.json records the hashes.

  python scripts/phase5/build_banks.py                 # v0 -> m2..m5.jsonl
  python scripts/phase5/build_banks.py --version v1    # v1 -> m3_v1, m4_v1, m5_v1

v1 = rules memory_banks/m4_expert_rules_v1.jsonl (36 rules) and lessons
result/m3build/m3_bank_v1.jsonl (the ECE lead's tag changes). v0 files are
left untouched because the Gate 2 v0 run used them.
"""
import argparse, hashlib, json, subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "data" / "banks"


def load(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def structured(e):
    head = (f"[design: {e['design_class']} | bug: {e['bug_class']} | "
            f"symptom: {e['failure_signature']}]")
    return {**e, "text": f"{head}\nWhen: {e['trigger'].strip()}\n{e['text'].strip()}"}


def write(name, entries):
    p = OUT / f"{name}.jsonl"
    p.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries))
    return {"file": str(p.relative_to(REPO)), "entries": len(entries),
            "approx_tokens_mean": round(sum(len(e["text"]) for e in entries) / 4 / len(entries)),
            "sha1": hashlib.sha1(p.read_bytes()).hexdigest()[:12]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=["v0", "v1"], default="v0")
    ver = ap.parse_args().version
    sfx = "" if ver == "v0" else f"_{ver}"
    OUT.mkdir(parents=True, exist_ok=True)
    m3 = load(REPO / f"result/m3build/m3_bank{sfx}.jsonl")
    ids = {e["id"] for e in m3}
    m2 = [e for e in load(REPO / "result/m2build/m2_bank_raw.jsonl") if e["id"] in ids]
    rules_path = REPO / f"memory_banks/m4_expert_rules{sfx}.jsonl"
    m4 = load(rules_path)
    rules_commit = subprocess.run(["git", "log", "-1", "--format=%h", "--", str(rules_path)],
                                  cwd=REPO, capture_output=True, text=True).stdout.strip()
    m3s = [structured(e) for e in m3]
    m4s = [structured(e) for e in m4]
    manifest = {
        "rules_version": f"{ver} (commit {rules_commit or 'uncommitted'}, not frozen)",
        "M3": write(f"m3{sfx}", m3s),
        "M4": write(f"m4{sfx}", m4s),
        "M5": write(f"m5{sfx}", m3s + m4s),
        "M6": f"data/banks/m3{sfx}.jsonl with --memory-retrieval random",
    }
    if ver == "v0":
        manifest = {"M2": write("m2", m2), **manifest}
    (OUT / f"bank_manifest{sfx}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
