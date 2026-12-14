"""Figures for the write-up, built from analyze.py outputs.

Usage:
    python experiments/figures.py --run results/r3090 --out figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

NICE = {
    "honest_fp32_b1": "honest · HF fp32 · RTX 3090",
    "honest_fp16_b1": "honest · HF fp16 · RTX 3090 · batch 1",
    "honest_fp16_b8": "honest · HF fp16 · RTX 3090 · batch 8",
    "honest_3080ti_fp16_b1": "honest · HF fp16 · RTX 3080 Ti · batch 1",
    "honest_3080ti_fp16_b8": "honest · HF fp16 · RTX 3080 Ti · batch 8",
    "honest_fp32_eager": "honest · HF fp32 · eager attention",
    "honest_gguf_fp16": "honest · llama.cpp fp16 (same weights)",
    "honest_vllm_float16": "honest · vLLM fp16 · RTX 4000 Ada",
    "gray_bf16_b1": "gray · HF bf16",
    "honest_vllm": "gray · vLLM default (bf16)",
    "cheat_int8": "swap · bitsandbytes int8",
    "cheat_gguf_q8_0": "swap · GGUF Q8_0",
    "cheat_gguf_q4_k_m": "swap · GGUF Q4_K_M",
    "cheat_nf4": "swap · bitsandbytes NF4",
    "cheat_0.5b": "swap · Qwen2.5-0.5B",
    "cheat_0.5b_forged": "forge · 0.5B tokens, 1.5B logprobs",
    "cheat_0.5b_forged_first32": "forge · first 32 tokens only",
}
ORDER = list(NICE)


def color(e: dict) -> str:
    if e["provider"] == "honest_gguf_fp16":
        return "#e69f00"
    if e["honest"] is True:
        return "#009e73"
    if e["honest"] is None:
        return "#999999"
    return "#d55e00"


def extra_rows(run: Path) -> list[dict]:
    """vLLM runs live in sibling result folders; summarise their greedy checks."""
    rows = []
    for name, label, honest in (("vllm", "honest_vllm", None), ("vllm_fp16", "honest_vllm_float16", True)):
        path = run.parent / name / "checks.jsonl"
        if path.exists():
            vals = [json.loads(line)["lp_dev"] for line in path.read_text().splitlines() if line.strip()]
            rows.append({"provider": label, "honest": honest, "lp_dev_mean": sum(vals) / len(vals), "temperature": 0.0})
    return rows


def fig_flow(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 2.6))
    ax.axis("off")
    boxes = [
        (0.02, "Untrusted node\n(vLLM, llama.cpp, ...)\nclaims model X"),
        (0.23, "Transcript\nprompt ids, output ids,\nreported log-probs"),
        (0.44, "Verifier holds X\none fp32 forward pass\nover prompt + output"),
        (0.65, "Scores\nlp_dev: reported vs ref.\nmargin: argmax gap"),
        (0.86, "Threshold for the\nnode's engine + dtype\n-> PASS / FAIL"),
    ]
    for x, text in boxes:
        ax.add_patch(matplotlib.patches.FancyBboxPatch((x, 0.22), 0.15, 0.56, boxstyle="round,pad=0.01",
                                                       fc="#eef6f1", ec="#2b6e4f"))
        ax.text(x + 0.075, 0.5, text, ha="center", va="center", fontsize=8)
    for x, _ in boxes[:-1]:
        ax.annotate("", xy=(x + 0.205, 0.5), xytext=(x + 0.165, 0.5), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.set_xlim(0, 1.03)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out / "fig0_flow.png", dpi=170)
    plt.close(fig)


def fig_drift(run: Path, out: Path) -> None:
    rows = [e for e in json.loads((run / "analysis_hf" / "summary.json").read_text()) if e["temperature"] == 0]
    rows += extra_rows(run)
    rows = sorted(rows, key=lambda e: ORDER.index(e["provider"]), reverse=True)
    fig, ax = plt.subplots(figsize=(9, 5.8))
    vals = [max(e["lp_dev_mean"], 1e-6) for e in rows]
    ax.barh([NICE[e["provider"]] for e in rows], vals, color=[color(e) for e in rows])
    for y, v in enumerate(vals):
        ax.text(v * 1.15, y, f"{v:.4f}" if v >= 1e-4 else "<0.0001", va="center", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlim(1e-6, 2)
    ax.set_xlabel("mean |reported − reference| log-prob per token (log scale; greedy; 120 prompts)")
    ax.set_title("Qwen2.5-1.5B-Instruct: honest drift vs. substituted models")
    fig.tight_layout()
    fig.savefig(out / "fig1_drift.png", dpi=170)
    plt.close(fig)


def fig_calibration(run: Path, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    for ax, name, title in ((axes[0], "analysis_hf", "threshold from HF fp16 nodes only"),
                            (axes[1], "analysis", "threshold from all honest nodes (incl. llama.cpp)")):
        audits = json.loads((run / name / "audits.json").read_text())
        for lab, c in (("cheat_int8", "#d55e00"), ("cheat_gguf_q8_0", "#cc79a7"), ("cheat_nf4", "#0072b2")):
            pts = [a for a in audits if a["temperature"] == 0 and a["statistic"] == "lp_dev" and a["dishonest"] == lab]
            pts.sort(key=lambda a: a["responses"])
            ax.plot([a["responses"] for a in pts], [a["tpr_test"] for a in pts], marker="o", color=c, label=NICE[lab])
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 4, 16], ["1", "4", "16"])
        ax.set_xlabel("responses per audit")
        ax.set_title(title, fontsize=10)
        ax.set_ylim(-0.03, 1.03)
    axes[0].set_ylabel("detection rate at 1% false positives")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Same detector, two calibrations (lp_dev, greedy, held-out prompts)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig2_calibration.png", dpi=170)
    plt.close(fig)


def fig_forgery(run: Path, out: Path) -> None:
    det = json.loads((run / "analysis_hf" / "detection.json").read_text())
    cases = [("cheat_0.5b", "plain swap"), ("cheat_0.5b_forged", "forged logprobs"),
             ("cheat_0.5b_forged_first32", "forged first 32")]
    stats = [(0.0, "lp_dev", "logprob check, T=0"), (0.0, "margin", "argmax margin, T=0"),
             (0.7, "lp_dev", "logprob check, T=0.7"), (0.7, "ref_nll", "likelihood, T=0.7")]
    fig, ax = plt.subplots(figsize=(9, 4.3))
    width = 0.2
    for i, (temp, stat, label) in enumerate(stats):
        ys = []
        for lab, _ in cases:
            hit = [d for d in det if d["temperature"] == temp and d["statistic"] == stat and d["dishonest"] == lab]
            ys.append(hit[0]["tpr_test"] if hit else 0)
        ax.bar([x + (i - 1.5) * width for x in range(len(cases))], ys, width, label=label)
    ax.set_xticks(range(len(cases)), [c[1] for c in cases])
    ax.set_ylabel("detection rate per response\n(1% false positives)")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.set_title("Node generates with Qwen2.5-0.5B but claims 1.5B")
    fig.tight_layout()
    fig.savefig(out / "fig3_forgery.png", dpi=170)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fig_flow(args.out)
    fig_drift(args.run, args.out)
    fig_calibration(args.run, args.out)
    fig_forgery(args.run, args.out)


if __name__ == "__main__":
    main()
