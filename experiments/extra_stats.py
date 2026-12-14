"""Numbers quoted in the write-up that analyze.py does not print directly.

Usage:
    python experiments/extra_stats.py --run results/r3090 --vllm results/vllm [--vllm results/vllm_fp16 ...]

Writes <run>/extra_stats.json with:
* greedy outputs identical to the HF fp16 RTX 3090 batch-1 node, per provider
* AUCs under the HF fp32 reference: GGUF Q8_0 / Q4_K_M against the honest llama.cpp fp16 node
* for each vLLM run: mean statistics and the share of honest responses above
  the bundled per-response thresholds (nodeaudit/thresholds.json)
* per-response generation and verification seconds from the timing runs
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from analyze import auc

ROOT = Path(__file__).resolve().parents[1]


def outputs(path: Path) -> dict[str, list[int]]:
    return {r["prompt_id"]: r["output_ids"] for r in map(json.loads, path.read_text().splitlines()) if r}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--vllm", type=Path, nargs="*", default=[])
    args = ap.parse_args()

    rows = [json.loads(line) for line in (args.run / "checks.jsonl").read_text().splitlines() if line.strip()]
    tdir = args.run / "transcripts"
    base = outputs(tdir / "honest_fp16_b1.greedy.jsonl")
    identical = {}
    for f in sorted(tdir.glob("*.greedy.jsonl")):
        other = outputs(f)
        identical[f.name[: -len(".greedy.jsonl")]] = sum(base[k] == other.get(k) for k in base)

    def values(label: str, stat: str, temp: float = 0.0) -> np.ndarray:
        return np.array([r[stat] for r in rows if r["provider"] == label and r["temperature"] == temp])

    same_engine = {}
    for cheat in ("cheat_gguf_q8_0", "cheat_gguf_q4_k_m"):
        for stat in ("lp_dev", "margin"):
            same_engine[f"{cheat}:{stat}"] = auc(values(cheat, stat), values("honest_gguf_fp16", stat))

    thresholds = json.loads((ROOT / "nodeaudit" / "thresholds.json").read_text())["greedy"]
    vllm = {}
    for d in args.vllm:
        vr = [json.loads(line) for line in (d / "checks.jsonl").read_text().splitlines() if line.strip()]
        entry = {s: float(np.mean([r[s] for r in vr])) for s in ("lp_dev", "margin", "mismatch")}
        entry["share_above_threshold"] = {s: float(np.mean([r[s] > thresholds[s] for r in vr])) for s in ("lp_dev", "margin")}
        vout = outputs(next((d / "transcripts").glob("*.greedy.jsonl")))
        entry["identical_to_hf_fp16_b1"] = sum(base[k] == vout.get(k) for k in base)
        log = (d / "collect.log").read_text()
        entry["collect_log"] = log.strip().splitlines()[-1]
        vllm[d.name] = entry

    timing = {}
    with (args.run / "timing" / "timing.all.csv").open() as f:
        for r in csv.DictReader(f):
            timing[f"{r['phase']}:{r['temperature']}"] = float(r["seconds"]) / int(r["transcripts"])

    out = {"identical_greedy_outputs_vs_hf_fp16_b1_rtx3090": identical,
           "hf_reference_auc_vs_honest_llamacpp_fp16": same_engine,
           "vllm_runs": vllm,
           "seconds_per_response_rtx3090_hf": timing}
    (args.run / "extra_stats.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
