"""Build prompts/prompts.jsonl from UltraChat 200k (MIT), pinned revision.

Takes the first user turn of the first N rows of the ``test_sft`` split,
skipping very long prompts so every request fits a small context window.
Requires ``huggingface_hub`` and ``pyarrow``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = "HuggingFaceH4/ultrachat_200k"
REVISION = "8049631c405ae6576f93f445c6b8166f76f5505a"
FILE = "data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--max-chars", type=int, default=1200)
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("prompts.jsonl"))
    args = ap.parse_args()

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(REPO, FILE, repo_type="dataset", revision=REVISION)
    table = pq.read_table(path, columns=["messages"])
    rows = []
    for i, messages in enumerate(table.column("messages").to_pylist()):
        first = messages[0]
        text = first["content"].strip()
        if first["role"] != "user" or not text or len(text) > args.max_chars:
            continue
        rows.append({"id": f"uc-{i:05d}", "text": text, "source": f"{REPO}@{REVISION}:test_sft[{i}]"})
        if len(rows) == args.n:
            break
    args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"wrote {len(rows)} prompts to {args.out}")


if __name__ == "__main__":
    main()
