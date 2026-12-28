#!/usr/bin/env python3
"""Build the M4 expert-rules bank from the ECE lead's rules document.

Input: `pdftotext -layout "Classes for Verilog Agent Memory.pdf"` output.
Output: JSONL, one rule per line, in the memory-bank format
(id, text, design_class, bug_class, failure_signature, trigger, source).
The text field (what the model sees) is the rule title, explanation and code.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def parse(text: str) -> list[dict]:
    body = text[re.search(r"^\W*Rules\s*$", text, re.M).start() :]
    # rule headers look like "    7.\u200b Use N-1 ..." (the PDF keeps a zero-width space)
    parts = re.split(r"\n\s*(\d+)\.\u200b?\s*", body)
    rules = []
    for num, chunk in zip(parts[1::2], parts[2::2]):
        lines = chunk.rstrip().split("\n")
        title = lines[0].strip()
        fields, rest = {}, []
        for ln in lines[1:]:
            m = re.match(r"\s*(Trigger|Design class|Bug class|Failure signature|Source):\s*(.*)", ln)
            if m:
                fields[m.group(1)] = m.group(2).strip()
            elif "Trigger" not in fields:
                rest.append(ln.rstrip())
        # prose lines start at column 0, code lines are indented
        expl = [ln for ln in rest if ln and not ln[0].isspace()]
        code = [ln for ln in rest if ln[:1].isspace() and ln.strip()]
        text_out = f"Rule: {title}. " + " ".join(s.strip() for s in expl if s.strip())
        if code:
            text_out += "\nExample:\n" + "\n".join(code).strip("\n")
        rules.append({
            "id": f"M4_R{int(num):02d}",
            "text": text_out.strip(),
            "design_class": fields.get("Design class", ""),
            "bug_class": fields.get("Bug class", ""),
            "failure_signature": fields.get("Failure signature", ""),
            "trigger": fields.get("Trigger", ""),
            "source": fields.get("Source", ""),
            "verified": True,
        })
    return rules


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("txt", type=Path)
    ap.add_argument("--out", type=Path, default=Path("memory_banks/m4_expert_rules.jsonl"))
    a = ap.parse_args()
    rules = parse(a.txt.read_text(encoding="utf-8"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", encoding="utf-8") as f:
        for r in rules:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rules)} rules to {a.out}")


if __name__ == "__main__":
    main()
