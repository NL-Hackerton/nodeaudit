"""Transcript format exchanged between an untrusted provider and the verifier.

A transcript records what a provider claims it computed: the exact prompt
token ids, the generated token ids, and the log-probability the provider
reports for each generated token under the claimed model (raw logits,
temperature 1, before any sampling transform).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator


@dataclass
class Transcript:
    prompt_id: str
    prompt_ids: list[int]
    output_ids: list[int]
    logprobs: list[float]
    claimed_model: str
    claimed_revision: str
    decoding: str  # "greedy" or "sample:T=<temp>,seed=<seed>"
    provider: str  # free-form label of the provider configuration
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.output_ids) != len(self.logprobs):
            raise ValueError(
                f"{self.prompt_id}: {len(self.output_ids)} tokens but {len(self.logprobs)} logprobs"
            )

    def digest(self) -> str:
        """SHA-256 over the fields a receipt commits to."""
        payload = json.dumps(
            {
                "prompt_ids": self.prompt_ids,
                "output_ids": self.output_ids,
                "logprobs": [round(x, 6) for x in self.logprobs],
                "claimed_model": self.claimed_model,
                "claimed_revision": self.claimed_revision,
                "decoding": self.decoding,
            },
            separators=(",", ":"),
        ).encode()
        return hashlib.sha256(payload).hexdigest()


def write_jsonl(path: Path, rows: Iterable[Transcript]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(asdict(row)) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> Iterator[Transcript]:
    with path.open() as f:
        for line in f:
            if line.strip():
                yield Transcript(**json.loads(line))
