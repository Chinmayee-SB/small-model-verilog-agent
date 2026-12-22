"""Build the starting-design (candidate) index with the configured embedding model.

    python scripts/build_rtl_index.py                       # from rtl_vector_database.json
    python scripts/build_rtl_index.py --source data/RTL_database   # from per-design JSON files

Writes data/indexes/rtl_designs.{jsonl,npz}.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rtl_harness.core.embeddings import VectorStore  # noqa: E402

DEFAULT_OUT = Path("data/indexes/rtl_designs")


def from_vector_db(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [
        {"id": r["id"], "text": r["description_text"], "verilog_code": r["verilog_code"]}
        for r in data["records"]
    ]


def from_design_dir(path: Path) -> list[dict]:
    records = []
    for f in sorted(path.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        ports = ", ".join(
            f"{p.get('direction', '')} {p.get('name', '')}[{p.get('bit_width', 1)}]"
            for p in d.get("ports", [])
        )
        text = f"Module: {d.get('module_name', f.stem)}\nDescription: {d.get('description', '')}\nPorts: {ports}"
        records.append({"id": f.stem, "text": text, "verilog_code": d.get("verilog_code", "")})
    return records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="rtl_vector_database.json")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    src = Path(args.source)
    records = from_design_dir(src) if src.is_dir() else from_vector_db(src)
    store = VectorStore.build(records, text_key="text")
    store.save(Path(args.out))
    print(f"indexed {len(records)} designs with {store.model} -> {args.out}.jsonl/.npz")


if __name__ == "__main__":
    main()
