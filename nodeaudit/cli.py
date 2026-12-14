"""Command line entry point.

    nodeaudit audit --base-url http://NODE:8000/v1 --served-model qwen \
        --model Qwen/Qwen2.5-1.5B-Instruct --prompts prompts.jsonl --n 16

Sends ``n`` greedy requests to an OpenAI-compatible completions endpoint
(vLLM with token-id output), re-scores every response locally with the
claimed open-weight model, and compares each statistic with the thresholds
measured in this repository's experiments (``thresholds.json``).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

DEFAULT_THRESHOLDS = Path(__file__).with_name("thresholds.json")


def _audit(args: argparse.Namespace) -> int:
    import torch

    from .endpoint import collect
    from .provider import ProviderSpec, chat_prompt_ids, load_model, load_tokenizer
    from .verifier import check

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = load_tokenizer(args.model, args.revision)
    raw = [json.loads(line) for line in Path(args.prompts).read_text().splitlines() if line.strip()]
    rng = random.Random(args.seed)
    rng.shuffle(raw)  # the node cannot predict which prompts are audits
    prompts = [(p["id"], chat_prompt_ids(tok, p["text"])) for p in raw[: args.n]]

    transcripts, gen_s = collect(
        args.base_url, args.served_model, prompts, args.model, args.revision,
        max_new_tokens=args.max_new_tokens, api_key=args.api_key, label="audited-node",
    )
    ref = load_model(ProviderSpec(label="reference", model=args.model, revision=args.revision,
                                  dtype=args.dtype, device=device))
    checks = [check(ref, t, device, args.k, rng) for t in transcripts]

    thresholds = json.loads(Path(args.thresholds).read_text())["greedy"]
    means = {s: sum(getattr(c, s) for c in checks) / len(checks) for s in thresholds}
    failed = [s for s, thr in thresholds.items() if means[s] > thr]
    report = {
        "endpoint": args.base_url,
        "claimed_model": args.model,
        "claimed_revision": args.revision,
        "responses": len(checks),
        "tokens": sum(c.n_tokens for c in checks),
        "statistics": {s: {"value": round(means[s], 6), "threshold": thresholds[s]} for s in thresholds},
        "verdict": "FAIL" if failed else "PASS",
        "failed_statistics": failed,
        "generation_seconds": round(gen_s, 2),
        "verification_seconds": round(sum(c.seconds for c in checks), 2),
        "transcript_digests": [t.digest() for t in transcripts],
    }
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(text)
    print(text)
    return 1 if failed else 0


def _collect(args: argparse.Namespace) -> int:
    """Save an endpoint's transcripts so honest nodes can be used for calibration."""
    from .endpoint import collect
    from .provider import chat_prompt_ids, load_tokenizer
    from .transcript import write_jsonl

    tok = load_tokenizer(args.model, args.revision)
    raw = [json.loads(line) for line in Path(args.prompts).read_text().splitlines() if line.strip()]
    prompts = [(p["id"], chat_prompt_ids(tok, p["text"])) for p in raw[: args.n]]
    rows, secs = collect(
        args.base_url, args.served_model, prompts, args.model, args.revision,
        max_new_tokens=args.max_new_tokens, temperature=args.temperature, seed=args.seed,
        api_key=args.api_key, label=args.label,
    )
    for r in rows:
        r.meta["honest"] = {"yes": True, "no": False, "unknown": None}[args.honest]
    n = write_jsonl(Path(args.out), rows)
    print(f"wrote {n} transcripts to {args.out} in {secs:.1f}s")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="nodeaudit")
    sub = ap.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--base-url", required=True, help="e.g. https://<id>.node.k8s.prd.nos.ci/v1")
    common.add_argument("--served-model", required=True, help="model name the endpoint expects")
    common.add_argument("--model", required=True, help="claimed Hugging Face model id")
    common.add_argument("--revision", default="main")
    common.add_argument("--prompts", required=True, help="JSONL with {id, text}")
    common.add_argument("--max-new-tokens", type=int, default=128)
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--api-key", default=None)

    a = sub.add_parser("audit", parents=[common], help="audit an OpenAI-compatible endpoint")
    a.add_argument("--n", type=int, default=16)
    a.add_argument("--k", type=int, default=64, help="positions checked per response")
    a.add_argument("--dtype", default="float32")
    a.add_argument("--device", default=None)
    a.add_argument("--thresholds", default=str(DEFAULT_THRESHOLDS))
    a.add_argument("--out", default=None)

    c = sub.add_parser("collect", parents=[common], help="save transcripts from an endpoint")
    c.add_argument("--n", type=int, default=120)
    c.add_argument("--temperature", type=float, default=0.0)
    c.add_argument("--label", required=True, help="provider label, e.g. honest_vllm_rtx3090")
    c.add_argument("--honest", choices=("yes", "no", "unknown"), default="unknown")
    c.add_argument("--out", required=True, help="e.g. results/<run>/transcripts/<label>.greedy.jsonl")

    args = ap.parse_args(argv)
    if args.cmd == "audit":
        return _audit(args)
    if args.cmd == "collect":
        return _collect(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
