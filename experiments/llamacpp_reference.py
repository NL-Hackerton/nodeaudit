"""Engine-matched check: re-score GGUF transcripts with a llama.cpp fp16 reference.

The main experiment scores every node against a Hugging Face fp32 reference.
This script asks the follow-up question: if the verifier runs the same engine
as the node (llama.cpp, fp16 GGUF), can it separate a Q8_0 or Q4_K_M node from
an honest fp16 one?

Usage:
    python experiments/llamacpp_reference.py --run results/r3090 \
        --labels honest_gguf_fp16 cheat_gguf_q8_0 cheat_gguf_q4_k_m --out results/r3090/llamacpp_ref
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze import auc  # noqa: E402
from nodeaudit.transcript import read_jsonl  # noqa: E402

REPO = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
FILE = "qwen2.5-1.5b-instruct-fp16.gguf"
REVISION = "91cad51170dc346986eccefdc2dd33a9da36ead9"


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--honest", default="honest_gguf_fp16")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-gpu-layers", type=int, default=-1)
    args = ap.parse_args()

    import llama_cpp
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(REPO, FILE, revision=REVISION)
    llm = llama_cpp.Llama(model_path=path, n_ctx=2048, n_gpu_layers=args.n_gpu_layers,
                          logits_all=True, verbose=False)
    args.out.mkdir(parents=True, exist_ok=True)
    stats: dict[str, dict[str, list[float]]] = {}
    t0 = time.perf_counter()
    with (args.out / "checks.jsonl").open("w") as f:
        for label in args.labels:
            stats[label] = {"lp_dev": [], "margin": [], "mismatch": []}
            for t in read_jsonl(args.run / "transcripts" / f"{label}.greedy.jsonl"):
                p, o = t.prompt_ids, t.output_ids
                llm.reset()
                llm.eval(p + o)
                rows = np.asarray(llm.scores[len(p) - 1 : len(p) - 1 + len(o)])
                lp = log_softmax(rows)
                ref = lp[np.arange(len(o)), o]
                dev = np.abs(np.asarray(t.logprobs) - ref)
                gap = lp.max(axis=-1) - ref
                mis = (lp.argmax(axis=-1) != np.asarray(o)).astype(float)
                row = {"provider": label, "prompt_id": t.prompt_id, "n_tokens": len(o),
                       "lp_dev": float(dev.mean()), "margin": float(gap.mean()), "mismatch": float(mis.mean())}
                f.write(json.dumps(row) + "\n")
                for k in stats[label]:
                    stats[label][k].append(row[k])
    seconds = time.perf_counter() - t0

    honest = stats[args.honest]
    lines = ["| node | mean lp_dev | mean margin | mismatch | AUC lp_dev vs honest | AUC margin vs honest |",
             "|---|---|---|---|---|---|"]
    summary = {"reference": f"llama.cpp {llama_cpp.__version__} {FILE}@{REVISION}", "platform": platform.platform(),
               "machine": platform.machine(), "seconds": round(seconds, 1), "nodes": {}}
    for label, s in stats.items():
        a_dev = auc(np.array(s["lp_dev"]), np.array(honest["lp_dev"])) if label != args.honest else float("nan")
        a_gap = auc(np.array(s["margin"]), np.array(honest["margin"])) if label != args.honest else float("nan")
        summary["nodes"][label] = {k: float(np.mean(v)) for k, v in s.items()} | {"auc_lp_dev": a_dev, "auc_margin": a_gap}
        lines.append(f"| {label} | {np.mean(s['lp_dev']):.4f} | {np.mean(s['margin']):.4f} | {np.mean(s['mismatch']):.3f} | "
                     f"{a_dev:.3f} | {a_gap:.3f} |")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"{seconds:.1f}s on {platform.machine()}")


if __name__ == "__main__":
    main()
