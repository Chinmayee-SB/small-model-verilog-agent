"""Build the local knowledge index from a folder of documents.

    python scripts/build_knowledge_index.py path/to/docs [--words 350 --overlap 60]

Reads .txt, .md and .pdf files (PDF needs PyPDF2), splits them into passages
of about --words words with --overlap words shared between neighbours, embeds
them with the model in configs/models.toml and writes
data/indexes/knowledge.{jsonl,npz}. Keep source documents out of git when
their licence does not allow redistribution.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rtl_harness.core.embeddings import VectorStore  # noqa: E402


def read_doc(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from PyPDF2 import PdfReader

        return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8", errors="replace")


def clean(text: str) -> str:
    text = re.sub(r"-\n(\w)", r"\1", text)  # re-join hyphenated line breaks
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def chunk(text: str, words: int, overlap: int) -> list[str]:
    tokens = text.split()
    step = max(1, words - overlap)
    return [
        " ".join(tokens[i : i + words])
        for i in range(0, max(1, len(tokens) - overlap), step)
        if tokens[i : i + words]
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("docs")
    ap.add_argument("--words", type=int, default=350)
    ap.add_argument("--overlap", type=int, default=60)
    ap.add_argument("--out", default="data/indexes/knowledge")
    args = ap.parse_args()
    records = []
    for path in sorted(Path(args.docs).rglob("*")):
        if path.suffix.lower() not in {".txt", ".md", ".pdf"}:
            continue
        for n, passage in enumerate(chunk(clean(read_doc(path)), args.words, args.overlap)):
            records.append({"id": f"{path.stem}#{n}", "source": path.name, "text": passage})
    if not records:
        sys.exit(f"no .txt/.md/.pdf text found under {args.docs}")
    store = VectorStore.build(records, text_key="text")
    store.save(Path(args.out))
    print(f"indexed {len(records)} passages from {args.docs} with {store.model}")


if __name__ == "__main__":
    main()
