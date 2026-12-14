"""Collect transcripts from a remote OpenAI-compatible completions endpoint.

Works with vLLM's OpenAI server (``return_tokens_as_token_ids`` lets the
verifier recover exact token ids). The prompt is sent as token ids so the
verifier and the node tokenize identically.
"""

from __future__ import annotations

import json
import time
import urllib.request

from .transcript import Transcript


def _post(url: str, body: dict, api_key: str | None, timeout: float) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {api_key}"} if api_key else {})},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def _token_id(tok: str) -> int:
    if not tok.startswith("token_id:"):
        raise ValueError(f"endpoint did not return token ids (got {tok!r}); vLLM needs return_tokens_as_token_ids")
    return int(tok.split(":", 1)[1])


def collect(
    base_url: str,
    served_model: str,
    prompts: list[tuple[str, list[int]]],
    claimed_model: str,
    claimed_revision: str,
    max_new_tokens: int,
    temperature: float = 0.0,
    seed: int = 0,
    api_key: str | None = None,
    label: str = "endpoint",
    timeout: float = 120.0,
) -> tuple[list[Transcript], float]:
    url = base_url.rstrip("/") + "/completions"
    rows: list[Transcript] = []
    t0 = time.perf_counter()
    for i, (pid, ids) in enumerate(prompts):
        body = {
            "model": served_model,
            "prompt": ids,
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "seed": seed + i,
            "logprobs": 1,
            "return_tokens_as_token_ids": True,
            # Neutral sampling: vLLM otherwise applies the model's generation_config
            # defaults (Qwen2.5: repetition_penalty=1.1, top_k=20, top_p=0.8).
            "repetition_penalty": 1.0,
            "top_p": 1.0,
            "top_k": -1,
        }
        data = _post(url, body, api_key, timeout)
        lp = data["choices"][0]["logprobs"]
        rows.append(
            Transcript(
                prompt_id=pid,
                prompt_ids=list(ids),
                output_ids=[_token_id(t) for t in lp["tokens"]],
                logprobs=[float(x) for x in lp["token_logprobs"]],
                claimed_model=claimed_model,
                claimed_revision=claimed_revision,
                decoding="greedy" if temperature == 0 else f"sample:T={temperature},seed={seed + i}",
                provider=label,
                meta={"honest": None, "endpoint": base_url},
            )
        )
    return rows, time.perf_counter() - t0
