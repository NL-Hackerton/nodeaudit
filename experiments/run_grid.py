"""Run the honest/dishonest provider grid and verify every transcript.

Usage:
    python experiments/run_grid.py --grid experiments/grid.json --out results/<run>

Writes:
    <out>/transcripts/<label>.<decoding>.jsonl   provider transcripts
    <out>/checks.jsonl                            per-transcript verification
    <out>/timing.csv                              generation / verification wall time
    <out>/env.json                                hardware and library versions
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import random
import sys
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nodeaudit.provider import (  # noqa: E402
    ProviderSpec,
    chat_prompt_ids,
    forge,
    generate,
    load_model,
    load_tokenizer,
)
from nodeaudit.transcript import read_jsonl, write_jsonl  # noqa: E402
from nodeaudit.verifier import check  # noqa: E402


def env_info(device: str) -> dict:
    import transformers

    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "platform": platform.platform(),
        "cpu": platform.processor(),
    }
    if device.startswith("cuda") and torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["driver_capability"] = list(torch.cuda.get_device_capability(0))
    try:
        import bitsandbytes

        info["bitsandbytes"] = bitsandbytes.__version__
    except ImportError:
        pass
    return info


def free(model) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N prompts")
    ap.add_argument("--only", nargs="*", default=None, help="run only these provider labels")
    ap.add_argument("--phase", choices=("all", "generate", "forge", "verify"), default="all")
    ap.add_argument("--max-new-tokens", type=int, default=None, help="override the grid value (smoke tests)")
    args = ap.parse_args()

    grid = json.loads(args.grid.read_text())
    claimed = grid["claimed_model"]
    revision = grid.get("claimed_revision", "main")
    out = args.out
    (out / "transcripts").mkdir(parents=True, exist_ok=True)

    prompts_raw = [json.loads(line) for line in Path(grid["prompts"]).read_text().splitlines() if line.strip()]
    if args.limit:
        prompts_raw = prompts_raw[: args.limit]
    tok = load_tokenizer(claimed, revision)
    prompts = [(p["id"], chat_prompt_ids(tok, p["text"])) for p in prompts_raw]

    decodings = grid.get("decodings", [{"temperature": 0.0}])
    max_new = args.max_new_tokens or grid.get("max_new_tokens", 128)
    timing_rows: list[dict] = []
    specs = [ProviderSpec(**s) for s in grid["providers"]]
    ggufs = grid.get("gguf_providers", [])
    forgeries = grid.get("forgeries", [])
    if args.only:
        keep = set(args.only)
        specs = [s for s in specs if s.label in keep]
        ggufs = [g for g in ggufs if g["label"] in keep]
        forgeries = [f for f in forgeries if f["label"] in keep]

    def tpath(label: str, dec: dict) -> Path:
        name = "greedy" if dec["temperature"] == 0 else f"t{dec['temperature']}"
        return out / "transcripts" / f"{label}.{name}.jsonl"

    def record(label: str, dec: dict, rows, secs: float) -> None:
        write_jsonl(tpath(label, dec), rows)
        n_tok = sum(len(r.output_ids) for r in rows)
        timing_rows.append({"phase": "generate", "label": label, "temperature": dec["temperature"],
                            "transcripts": len(rows), "tokens": n_tok, "seconds": round(secs, 3)})
        print(f"[gen] {label} T={dec['temperature']}: {len(rows)} rows, {n_tok} tok, {secs:.1f}s", flush=True)

    if args.phase in ("all", "generate"):
        for spec in specs:
            model = load_model(spec)
            for dec in decodings:
                rows, secs = generate(
                    spec, model, tok, prompts, claimed, revision, max_new,
                    temperature=dec["temperature"], seed=dec.get("seed", 0),
                )
                record(spec.label, dec, rows, secs)
            free(model)

        for g in ggufs:
            from huggingface_hub import hf_hub_download

            from nodeaudit.gguf_provider import generate_gguf, load_gguf

            path = hf_hub_download(g["repo"], g["file"], revision=g.get("revision", "main"))
            layers = int(os.environ.get("GGUF_GPU_LAYERS", g.get("n_gpu_layers", -1)))
            llm = load_gguf(path, n_gpu_layers=layers)
            eos = {tok.eos_token_id, *tok.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])}
            for dec in decodings:
                rows, secs = generate_gguf(
                    llm, g["label"], prompts, claimed, revision, max_new, eos, g.get("honest", False),
                    temperature=dec["temperature"], seed=dec.get("seed", 0),
                )
                record(g["label"], dec, rows, secs)
            del llm

    if args.phase in ("all", "forge"):
        # Score-forging attack: cheap tokens, logprobs recomputed with the claimed model.
        for f in forgeries:
            scorer = load_model(ProviderSpec(**f["scorer"]))
            for dec in decodings:
                src = list(read_jsonl(tpath(f["source"], dec)))
                rows = forge(src, scorer, f["scorer"].get("device", "cuda"), f["label"], first_n=f.get("first_n"))
                write_jsonl(tpath(f["label"], dec), rows)
                print(f"[forge] {f['label']} from {f['source']} T={dec['temperature']}", flush=True)
            free(scorer)

    env_name = f"env.{args.phase}.{'_'.join(args.only or ['all'])}.json"
    if args.phase not in ("all", "verify"):
        _write_timing(out, timing_rows, f"timing.{args.phase}.{'_'.join(args.only or ['all'])}.csv")
        (out / env_name).write_text(json.dumps(env_info("cuda" if torch.cuda.is_available() else "cpu"), indent=2))
        return

    # Every transcript file in <out>/transcripts/ is verified, including ones
    # produced on other machines, so all providers face the same reference.
    ref_spec = ProviderSpec(**grid["reference"])
    ref = load_model(ref_spec)
    rng = random.Random(grid.get("verifier_seed", 1234))
    k = grid.get("k_positions", 32)
    with (out / "checks.jsonl").open("w") as fout:
        for path in sorted((out / "transcripts").glob("*.jsonl")):
            secs_total, n, temp = 0.0, 0, None
            for t in read_jsonl(path):
                c = check(ref, t, ref_spec.device, k, rng)
                temp = 0.0 if t.decoding == "greedy" else float(t.decoding.split("T=")[1].split(",")[0])
                row = asdict(c)
                row["temperature"] = temp
                fout.write(json.dumps(row) + "\n")
                secs_total += c.seconds
                n += 1
            timing_rows.append({"phase": "verify", "label": path.stem, "temperature": temp,
                                "transcripts": n, "tokens": "", "seconds": round(secs_total, 3)})
            print(f"[verify] {path.stem}: {n} checks, {secs_total:.1f}s", flush=True)
    free(ref)

    _write_timing(out, timing_rows, f"timing.{args.phase}.csv")
    (out / env_name).write_text(json.dumps(env_info(ref_spec.device), indent=2))
    (out / "grid.json").write_text(json.dumps(grid, indent=2))


def _write_timing(out: Path, rows: list[dict], name: str) -> None:
    with (out / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["phase", "label", "temperature", "transcripts", "tokens", "seconds"])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
