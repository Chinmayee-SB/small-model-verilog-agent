"""Write the frozen memory banks used at test time (M2 to M5) into data/banks/.

M2  big-model raw lessons, the same 57 tasks as M3 (so M3 vs M2 is format only)
M3  the same lessons rewritten into the ECE schema (build_m3_bank.py)
M4  expert rules (memory_banks/m4_expert_rules.jsonl)
M5  M3 + M4
M6  is not a file: it is the M3 bank run with --memory-retrieval random

Structured entries carry their tags in the text the model sees, so the
harness needs no special case. data/banks/ is git-ignored (lessons are
derived from VerilogDB build tasks); bank_manifest.json records the hashes.

  python scripts/phase5/build_banks.py
"""
import hashlib, json, subprocess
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
    OUT.mkdir(parents=True, exist_ok=True)
    m3 = load(REPO / "result/m3build/m3_bank.jsonl")
    ids = {e["id"] for e in m3}
    m2 = [e for e in load(REPO / "result/m2build/m2_bank_raw.jsonl") if e["id"] in ids]
    rules_path = REPO / "memory_banks/m4_expert_rules.jsonl"
    m4 = load(rules_path)
    rules_commit = subprocess.run(["git", "log", "-1", "--format=%h", "--", str(rules_path)],
                                  cwd=REPO, capture_output=True, text=True).stdout.strip()
    m3s = [structured(e) for e in m3]
    m4s = [structured(e) for e in m4]
    manifest = {
        "rules_version": f"v0 (commit {rules_commit}, not frozen)",
        "M2": write("m2", m2),
        "M3": write("m3", m3s),
        "M4": write("m4", m4s),
        "M5": write("m5", m3s + m4s),
        "M6": "data/banks/m3.jsonl with --memory-retrieval random",
    }
    (OUT / "bank_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
