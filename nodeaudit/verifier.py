"""Spot-check verification of provider transcripts against a trusted reference.

The verifier holds the claimed open-weight model. For each audited
transcript it runs one teacher-forced forward pass over prompt+output and
compares, at positions chosen with a verifier-private seed:

* ``lp_dev``    mean |reported logprob - reference logprob| (detects a node
                 that ran different weights and reported its own logprobs)
* ``margin``    mean reference log-prob gap between the reference argmax and
                 the emitted token. This is the temperature-0 Token-DiFR score
                 of Karvonen et al. (2025, arXiv:2511.20621), re-implemented
                 here; it is 0 when the node emitted the reference argmax.
* ``mismatch``  fraction of positions where the emitted token is not the
                 reference argmax (greedy decoding only; catches a node that
                 generated with cheaper weights even if it forged logprobs)
* ``ref_nll``   mean reference negative log-likelihood of emitted tokens
                 (sampling decoding; text sampled from a weaker model is less
                 likely under the reference)
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass

from .provider import rescore
from .transcript import Transcript

STATISTICS = ("lp_dev", "margin", "mismatch", "ref_nll")


@dataclass
class Check:
    prompt_id: str
    provider: str
    honest: bool | None  # None when the ground truth is unknown (real endpoint)
    n_tokens: int
    positions: list[int]
    lp_dev: float
    lp_dev_max: float
    margin: float
    mismatch: float
    ref_nll: float
    seconds: float
    # Per-position values, kept so the analysis can subsample positions.
    abs_dev: list[float]
    gap: list[float]
    is_mismatch: list[int]
    ref_lp: list[float]


def choose_positions(n_tokens: int, k: int, rng: random.Random) -> list[int]:
    if n_tokens <= k:
        return list(range(n_tokens))
    return sorted(rng.sample(range(n_tokens), k))


def per_position(t: Transcript, ref_lp: list[float], ref_arg: list[int], ref_top: list[float]) -> dict:
    return {
        "abs_dev": [abs(a - b) for a, b in zip(t.logprobs, ref_lp)],
        "gap": [top - lp for top, lp in zip(ref_top, ref_lp)],
        "is_mismatch": [int(tok != arg) for tok, arg in zip(t.output_ids, ref_arg)],
        "ref_lp": ref_lp,
    }


def summarize(values: dict, pos: list[int]) -> dict:
    n = max(len(pos), 1)
    pick = {key: [values[key][i] for i in pos] for key in values}
    return {
        "lp_dev": sum(pick["abs_dev"]) / n,
        "lp_dev_max": max(pick["abs_dev"], default=0.0),
        "margin": sum(pick["gap"]) / n,
        "mismatch": sum(pick["is_mismatch"]) / n,
        "ref_nll": -sum(pick["ref_lp"]) / n,
    }


def check(model, t: Transcript, device: str, k: int, rng: random.Random) -> Check:
    t0 = time.perf_counter()
    ref_lp, ref_arg, ref_top = rescore(model, t, device)
    seconds = time.perf_counter() - t0
    values = per_position(t, ref_lp, ref_arg, ref_top)
    pos = choose_positions(len(t.output_ids), k, rng)
    return Check(
        prompt_id=t.prompt_id,
        provider=t.provider,
        honest=t.meta.get("honest"),
        n_tokens=len(t.output_ids),
        positions=pos,
        seconds=seconds,
        **summarize(values, pos),
        **values,
    )
