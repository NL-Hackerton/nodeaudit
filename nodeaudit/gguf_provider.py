"""GGUF provider through llama-cpp-python (the engine behind Ollama-style serving).

Decoding is done token by token so the reported log-probabilities come from
the raw llama.cpp logits, exactly like the HF provider. Qwen2.5 GGUF files
keep the Hugging Face token ids, so transcripts are directly comparable.
"""

from __future__ import annotations

import time

import numpy as np

from .transcript import Transcript


def load_gguf(path: str, n_ctx: int = 2048, n_gpu_layers: int = -1, seed: int = 0):
    from llama_cpp import Llama, llama_supports_gpu_offload

    if not llama_supports_gpu_offload():
        n_gpu_layers = 0  # CPU-only wheel
    return Llama(model_path=path, n_ctx=n_ctx, n_gpu_layers=n_gpu_layers, seed=seed, verbose=False)


def _last_logits(llm) -> np.ndarray:
    # Read the logits of the last evaluated token straight from the context.
    # (With logits_all=False, Llama.scores is not filled and stays zero.)
    import llama_cpp

    ptr = llama_cpp.llama_get_logits_ith(llm.ctx, -1)
    return np.ctypeslib.as_array(ptr, shape=(llm.n_vocab(),)).copy()


def _log_softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    m = x.max()
    return x - m - np.log(np.exp(x - m).sum())


def generate_gguf(
    llm,
    label: str,
    prompts: list[tuple[str, list[int]]],
    claimed_model: str,
    claimed_revision: str,
    max_new_tokens: int,
    eos_ids: set[int],
    honest: bool | None,
    temperature: float = 0.0,
    seed: int = 0,
) -> tuple[list[Transcript], float]:
    decoding = "greedy" if temperature == 0 else f"sample:T={temperature},seed={seed}"
    rows: list[Transcript] = []
    t0 = time.perf_counter()
    for idx, (pid, ids) in enumerate(prompts):
        rng = np.random.default_rng(seed + idx)
        llm.reset()
        llm.eval(list(ids))
        out: list[int] = []
        lps: list[float] = []
        for _ in range(max_new_tokens):
            logits = _last_logits(llm)
            lp = _log_softmax(logits)
            if temperature == 0:
                tok = int(lp.argmax())
            else:
                p = np.exp(_log_softmax(logits / temperature))
                tok = int(rng.choice(len(p), p=p))
            out.append(tok)
            lps.append(float(lp[tok]))
            if tok in eos_ids:
                break
            llm.eval([tok])
        rows.append(
            Transcript(
                prompt_id=pid,
                prompt_ids=list(ids),
                output_ids=out,
                logprobs=lps,
                claimed_model=claimed_model,
                claimed_revision=claimed_revision,
                decoding=decoding,
                provider=label,
                meta={"honest": honest, "engine": "llama.cpp"},
            )
        )
    return rows, time.perf_counter() - t0
