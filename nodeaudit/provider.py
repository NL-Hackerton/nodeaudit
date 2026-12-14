"""In-process providers used to simulate honest and dishonest GPU nodes.

Every provider claims to serve ``claimed_model`` at ``claimed_revision``.
Honest providers really do, but may differ in hardware, dtype, batch size
or attention kernel. Dishonest providers substitute a cheaper model
(quantized weights or a smaller sibling) while keeping the claim.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .transcript import Transcript


@dataclass(frozen=True)
class ProviderSpec:
    label: str
    model: str
    revision: str = "main"
    dtype: str = "float16"  # float16 | bfloat16 | float32
    quant: str = "none"  # none | int8 | nf4
    attn: str = "sdpa"  # sdpa | eager
    device: str = "cuda"
    batch_size: int = 1
    honest: bool = True
    # Score-forging attack: tokens come from this provider's model, but the
    # reported logprobs are recomputed with ``forge_scorer`` (the claimed model).
    forge_scorer: "ProviderSpec | None" = None


_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


def load_model(spec: ProviderSpec):
    kwargs: dict = {"revision": spec.revision, "attn_implementation": spec.attn}
    if spec.quant == "none":
        kwargs["torch_dtype"] = _DTYPES[spec.dtype]
    else:
        from transformers import BitsAndBytesConfig

        if spec.quant == "int8":
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        elif spec.quant == "nf4":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=_DTYPES[spec.dtype],
            )
        else:
            raise ValueError(f"unknown quant {spec.quant}")
        kwargs["device_map"] = {"": spec.device}
    model = AutoModelForCausalLM.from_pretrained(spec.model, **kwargs)
    if spec.quant == "none":
        model = model.to(spec.device)
    model.eval()
    return model


def load_tokenizer(model_id: str, revision: str = "main"):
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def chat_prompt_ids(tok, text: str) -> list[int]:
    return tok.apply_chat_template(
        [{"role": "user", "content": text}], add_generation_prompt=True, tokenize=True
    )


def _truncate_at_eos(ids: list[int], lps: list[float], eos_ids: set[int]) -> tuple[list[int], list[float]]:
    for i, t in enumerate(ids):
        if t in eos_ids:
            return ids[: i + 1], lps[: i + 1]
    return ids, lps


@torch.no_grad()
def generate(
    spec: ProviderSpec,
    model,
    tok,
    prompts: list[tuple[str, list[int]]],
    claimed_model: str,
    claimed_revision: str,
    max_new_tokens: int,
    temperature: float = 0.0,
    seed: int = 0,
) -> tuple[list[Transcript], float]:
    """Generate for (prompt_id, prompt_ids) pairs; return transcripts and wall seconds.

    Reported logprobs are log-softmax of the raw logits (temperature 1),
    whatever decoding temperature is used.
    """
    eos_ids = {tok.eos_token_id}
    if getattr(model.generation_config, "eos_token_id", None) is not None:
        e = model.generation_config.eos_token_id
        eos_ids |= set(e if isinstance(e, list) else [e])
    decoding = "greedy" if temperature == 0 else f"sample:T={temperature},seed={seed}"
    out_rows: list[Transcript] = []
    t0 = time.perf_counter()
    for start in range(0, len(prompts), spec.batch_size):
        chunk = prompts[start : start + spec.batch_size]
        width = max(len(ids) for _, ids in chunk)
        input_ids = torch.full((len(chunk), width), tok.pad_token_id, dtype=torch.long)
        attn = torch.zeros((len(chunk), width), dtype=torch.long)
        for i, (_, ids) in enumerate(chunk):
            input_ids[i, width - len(ids) :] = torch.tensor(ids)
            attn[i, width - len(ids) :] = 1
        input_ids = input_ids.to(spec.device)
        attn = attn.to(spec.device)
        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            output_logits=True,
            return_dict_in_generate=True,
            pad_token_id=tok.pad_token_id,
        )
        # Qwen2.5's generation_config.json ships repetition_penalty=1.1, top_k=20,
        # top_p=0.8; neutralise every logits processor so the emitted token is a
        # function of the raw logits only (the same logits the logprobs come from).
        gen_kwargs.update(repetition_penalty=1.0, top_p=1.0, top_k=0)
        if temperature == 0:
            gen_kwargs.update(do_sample=False, temperature=None)
        else:
            torch.manual_seed(seed + start)
            gen_kwargs.update(do_sample=True, temperature=temperature)
        out = model.generate(input_ids=input_ids, attention_mask=attn, **gen_kwargs)
        new = out.sequences[:, width:]
        chosen = torch.empty(new.shape, dtype=torch.float32, device=new.device)
        for step, logits in enumerate(out.logits):
            lp = logits.float().log_softmax(-1)
            chosen[:, step] = lp.gather(-1, new[:, step : step + 1]).squeeze(-1)
        for i, (pid, ids) in enumerate(chunk):
            oids, lps = _truncate_at_eos(new[i].tolist(), chosen[i].tolist(), eos_ids)
            out_rows.append(
                Transcript(
                    prompt_id=pid,
                    prompt_ids=list(ids),
                    output_ids=oids,
                    logprobs=lps,
                    claimed_model=claimed_model,
                    claimed_revision=claimed_revision,
                    decoding=decoding,
                    provider=spec.label,
                    meta={"honest": spec.honest},
                )
            )
    if spec.device.startswith("cuda"):
        torch.cuda.synchronize()
    return out_rows, time.perf_counter() - t0


@torch.no_grad()
def rescore(model, transcript: Transcript, device: str) -> tuple[list[float], list[int], list[float]]:
    """Teacher-forced single forward pass over prompt+output.

    Returns, for each output position, the model's log-probability of the
    emitted token, its argmax token, and the log-probability of that argmax.
    """
    p, o = transcript.prompt_ids, transcript.output_ids
    ids = torch.tensor([p + o], device=device)
    logits = model(input_ids=ids).logits[0, len(p) - 1 : len(p) - 1 + len(o)]
    lp = logits.float().log_softmax(-1)
    target = torch.tensor(o, device=device)
    chosen = lp.gather(-1, target[:, None]).squeeze(-1)
    top = lp.max(-1)
    return chosen.tolist(), top.indices.tolist(), top.values.tolist()


def forge(
    transcripts: list[Transcript], scorer, device: str, label: str, first_n: int | None = None
) -> list[Transcript]:
    """Score-forging attack: keep the cheap model's tokens, report the claimed model's logprobs.

    With ``first_n`` the attacker only pays to forge the first ``first_n``
    positions (betting that auditors look at the start of a response) and
    reports the cheap model's own logprobs for the rest.
    """
    forged = []
    for t in transcripts:
        if first_n is None:
            lps, _, _ = rescore(scorer, t, device)
        else:
            head = Transcript(**{**t.__dict__, "output_ids": t.output_ids[:first_n], "logprobs": t.logprobs[:first_n]})
            lps = rescore(scorer, head, device)[0] + t.logprobs[first_n:]
        forged.append(
            Transcript(
                prompt_id=t.prompt_id,
                prompt_ids=t.prompt_ids,
                output_ids=t.output_ids,
                logprobs=lps,
                claimed_model=t.claimed_model,
                claimed_revision=t.claimed_revision,
                decoding=t.decoding,
                provider=label,
                meta={"honest": False, "forged_from": t.provider, "forged_first_n": first_n},
            )
        )
    return forged
