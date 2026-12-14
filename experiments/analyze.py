"""Turn checks.jsonl into the tables and figures used in the write-up.

Usage:
    python experiments/analyze.py --run results/<run> [--fpr 0.01]

Protocol: prompts are split in two halves by a hash of the prompt id. The
detection threshold for each statistic is the (1 - fpr) quantile of honest
transcripts on the calibration half; false-positive and detection rates are
reported on the held-out half only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

STATS = ("lp_dev", "margin", "mismatch", "ref_nll")
GREEDY_ONLY = {"margin", "mismatch"}  # argmax-based scores assume temperature 0
PER_POSITION = {"lp_dev": ("abs_dev", 1.0), "margin": ("gap", 1.0), "mismatch": ("is_mismatch", 1.0), "ref_nll": ("ref_lp", -1.0)}
K_GRID = (1, 2, 4, 8, 16, 32, 64)
AUDIT_SIZES = (1, 4, 16)


def wilson(hits: int, n: int, z: float = 1.96) -> list[float]:
    """95% Wilson score interval for a binomial proportion."""
    if n == 0:
        return [float("nan"), float("nan")]
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(max(0.0, centre - half)), float(min(1.0, centre + half))]


def split(prompt_id: str) -> str:
    return "cal" if int(hashlib.sha256(prompt_id.encode()).hexdigest(), 16) % 2 == 0 else "test"


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score_dishonest > score_honest) with ties counted half (Mann-Whitney U)."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sorted_v = allv[order]
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    r_pos = ranks[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def stat_at_k(row: dict, stat: str, k: int, rng: np.random.Generator) -> float:
    n = row["n_tokens"]
    if n == 0:
        return 0.0
    idx = rng.choice(n, size=min(k, n), replace=False)
    key, sign = PER_POSITION[stat]
    return float(sign * np.mean(np.asarray(row[key])[idx]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--fpr", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--honest", nargs="*", default=None,
                    help="calibrate only on these honest providers (e.g. one serving engine)")
    ap.add_argument("--name", default="analysis", help="output sub-directory")
    args = ap.parse_args()

    rows = [json.loads(line) for line in (args.run / "checks.jsonl").read_text().splitlines() if line.strip()]
    by = defaultdict(list)  # (temperature, label) -> rows
    for r in rows:
        by[(r["temperature"], r["provider"])].append(r)
    honest_labels = {r["provider"] for r in rows if r["honest"] is True}
    if args.honest:
        honest_labels &= set(args.honest)
    dishonest_labels = {r["provider"] for r in rows if r["honest"] is False}
    temps = sorted({r["temperature"] for r in rows})

    summary = []
    for (temp, label), rs in sorted(by.items()):
        entry = {"temperature": temp, "provider": label, "honest": rs[0]["honest"], "n": len(rs),
                 "tokens_mean": float(np.mean([r["n_tokens"] for r in rs]))}
        for s in STATS:
            v = np.array([r[s] for r in rs])
            entry[f"{s}_mean"] = float(v.mean())
            entry[f"{s}_p50"] = float(np.median(v))
            entry[f"{s}_p99"] = float(np.quantile(v, 0.99))
        entry["max_abs_dev_any_token"] = float(max(max(r["abs_dev"], default=0) for r in rs))
        summary.append(entry)

    detection = []
    k_curve = []
    audits = []
    thresholds: dict[str, dict[str, float]] = {}
    rng = np.random.default_rng(args.seed)
    for temp in temps:
        hon = [r for lab in honest_labels for r in by.get((temp, lab), [])]
        hon_cal = [r for r in hon if split(r["prompt_id"]) == "cal"]
        hon_test = [r for r in hon if split(r["prompt_id"]) == "test"]
        for s in STATS:
            if s in GREEDY_ONLY and temp != 0:
                continue  # argmax agreement is only meaningful for greedy decoding
            thr = float(np.quantile([r[s] for r in hon_cal], 1 - args.fpr))
            fpr_test = float(np.mean([r[s] > thr for r in hon_test]))
            for lab in sorted(dishonest_labels):
                dis = by.get((temp, lab), [])
                dis_test = [r for r in dis if split(r["prompt_id"]) == "test"]
                if not dis_test:
                    continue
                tpr_hits = int(sum(r[s] > thr for r in dis_test))
                detection.append({
                    "temperature": temp, "statistic": s, "dishonest": lab,
                    "threshold": thr, "fpr_test": fpr_test,
                    "tpr_test": tpr_hits / len(dis_test),
                    "tpr_ci95": wilson(tpr_hits, len(dis_test)),
                    "auc": auc(np.array([r[s] for r in dis_test]), np.array([r[s] for r in hon_test])),
                    "n_honest_test": len(hon_test), "n_dishonest_test": len(dis_test),
                })
                for k in K_GRID:
                    h = np.array([stat_at_k(r, s, k, rng) for r in hon_test])
                    hc = np.array([stat_at_k(r, s, k, rng) for r in hon_cal])
                    d = np.array([stat_at_k(r, s, k, rng) for r in dis_test])
                    thr_k = float(np.quantile(hc, 1 - args.fpr))
                    k_curve.append({"temperature": temp, "statistic": s, "dishonest": lab, "k": k,
                                    "auc": auc(d, h), "tpr_test": float(np.mean(d > thr_k)),
                                    "fpr_test": float(np.mean(h > thr_k))})
                # Audit = mean statistic over n responses; threshold from bootstrapped honest
                # calibration audits, rates from bootstrapped held-out audits.
                hc_v = np.array([r[s] for r in hon_cal])
                ht_v = np.array([r[s] for r in hon_test])
                dt_v = np.array([r[s] for r in dis_test])
                for n in AUDIT_SIZES:
                    boot = lambda v: rng.choice(v, size=(2000, n), replace=True).mean(axis=1)  # noqa: E731
                    thr_n = float(np.quantile(boot(hc_v), 1 - args.fpr))
                    audits.append({"temperature": temp, "statistic": s, "dishonest": lab, "responses": n,
                                   "threshold": thr_n, "fpr_test": float(np.mean(boot(ht_v) > thr_n)),
                                   "tpr_test": float(np.mean(boot(dt_v) > thr_n))})
        # Thresholds shipped with the CLI: all honest transcripts, per-response statistic.
        kind = "greedy" if temp == 0 else "sampled"
        thresholds[kind] = {s: float(np.quantile([r[s] for r in hon], 1 - args.fpr))
                            for s in STATS if not (s in GREEDY_ONLY and temp != 0)}

    out = args.run / args.name
    out.mkdir(exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "detection.json").write_text(json.dumps(detection, indent=2))
    (out / "k_curve.json").write_text(json.dumps(k_curve, indent=2))
    (out / "audits.json").write_text(json.dumps(audits, indent=2))
    (out / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
    _write_md(out / "tables.md", summary, detection)
    _plot(out, summary, k_curve)
    print((out / "tables.md").read_text())


def _write_md(path: Path, summary: list[dict], detection: list[dict]) -> None:
    lines = ["## Per-provider statistics", "",
             "| T | provider | honest | n | tokens | lp_dev mean | lp_dev p99 | margin mean | mismatch mean | ref_nll mean | max |dlp| any token |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in summary:
        lines.append(f"| {e['temperature']} | {e['provider']} | {e['honest']} | {e['n']} | {e['tokens_mean']:.0f} | "
                     f"{e['lp_dev_mean']:.4f} | {e['lp_dev_p99']:.4f} | {e['margin_mean']:.4f} | {e['mismatch_mean']:.3f} | "
                     f"{e['ref_nll_mean']:.3f} | {e['max_abs_dev_any_token']:.3f} |")
    lines += ["", "## Detection on held-out prompts (threshold from calibration half)", "",
              "| T | statistic | dishonest provider | threshold | FPR | TPR | AUC |", "|---|---|---|---|---|---|---|"]
    for d in detection:
        lines.append(f"| {d['temperature']} | {d['statistic']} | {d['dishonest']} | {d['threshold']:.4f} | "
                     f"{d['fpr_test']:.3f} | {d['tpr_test']:.3f} | {d['auc']:.3f} |")
    path.write_text("\n".join(lines) + "\n")


def _plot(out: Path, summary: list[dict], k_curve: list[dict]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    greedy = [e for e in summary if e["temperature"] == 0]
    if greedy:
        fig, ax = plt.subplots(figsize=(8, 4))
        labels = [e["provider"] for e in greedy]
        vals = [e["lp_dev_mean"] for e in greedy]
        colors = ["tab:green" if e["honest"] else "tab:red" for e in greedy]
        ax.barh(labels, vals, color=colors)
        ax.set_xscale("log")
        ax.set_xlabel("mean |reported - reference| log-prob (log scale)")
        ax.set_title("Honest drift (green) vs substituted models (red), greedy decoding")
        fig.tight_layout()
        fig.savefig(out / "lp_dev_by_provider.png", dpi=160)
        plt.close(fig)
    for temp in sorted({c["temperature"] for c in k_curve}):
        fig, ax = plt.subplots(figsize=(7, 4))
        for (s, lab) in sorted({(c["statistic"], c["dishonest"]) for c in k_curve if c["temperature"] == temp}):
            pts = [c for c in k_curve if c["temperature"] == temp and c["statistic"] == s and c["dishonest"] == lab]
            ax.plot([p["k"] for p in pts], [p["tpr_test"] for p in pts], marker="o", label=f"{lab} [{s}]")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("positions checked per response (k)")
        ax.set_ylabel("detection rate at 1% FPR (held-out)")
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=7)
        ax.set_title(f"Detection vs. positions checked (T={temp})")
        fig.tight_layout()
        fig.savefig(out / f"k_curve_T{temp}.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()
