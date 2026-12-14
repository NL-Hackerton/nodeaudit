# nodeaudit

Spot-check whether an untrusted GPU node really served the open-weight model it claims.

You send a handful of prompts to a node (for example a vLLM container on a decentralized GPU market such as Nosana), the node returns tokens and per-token log-probabilities, and `nodeaudit` re-scores those exact tokens with the claimed model in one teacher-forced forward pass. Honest nodes differ from the reference only by floating-point noise; nodes that quietly swapped in a quantized or smaller model drift much further, and nodes that forge log-probabilities still emit tokens the claimed model would not have chosen.

This repository contains the tool and the experiment that calibrates it: the same model served honestly on different GPUs, batch sizes, attention kernels, dtypes and engines, compared against int8, NF4, GGUF Q8_0/Q4_K_M and smaller-model substitutions.

## Install

```bash
pip install "nodeaudit @ git+https://github.com/NL-Hackerton/nodeaudit"
# experiments also need: pip install "nodeaudit[quant,plots] @ git+https://github.com/NL-Hackerton/nodeaudit" llama-cpp-python datasets
```

## Audit an endpoint

The endpoint must speak the OpenAI completions API and return token ids with log-probabilities (vLLM: `--return-tokens-as-token-ids --logprobs-mode raw_logprobs --generation-config vllm`).

```bash
nodeaudit audit \
  --base-url https://<deployment>.node.k8s.prd.nos.ci/v1 \
  --served-model qwen2.5-1.5b-instruct \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --prompts prompts/prompts.jsonl --n 16
```

The command prints a JSON report (per-statistic value vs. threshold, PASS/FAIL, timing, transcript digests) and exits non-zero on FAIL. `nosana/vllm-qwen2.5-1.5b.json` is a Nosana job definition that serves the model in the expected mode.

**Calibrate per serving engine.** The bundled `nodeaudit/thresholds.json` was calibrated on honest Hugging Face Transformers fp16 nodes (RTX 3090 and RTX 3080 Ti, batch 1 and 8). Our measurements show that the serving engine moves log-probabilities far more than the GPU does: honest llama.cpp fp16 drifts as much as a Q8_0 swap. Before auditing nodes that run another engine, save honest transcripts from a node you control and recompute thresholds:

```bash
nodeaudit collect --base-url http://<trusted-node>:8000/v1 --served-model qwen2.5-1.5b-instruct \
  --model Qwen/Qwen2.5-1.5B-Instruct --prompts prompts/prompts.jsonl \
  --label honest_vllm --honest yes --out results/<run>/transcripts/honest_vllm.greedy.jsonl
python experiments/run_grid.py --grid experiments/grid.json --out results/<run> --phase verify
python experiments/analyze.py --run results/<run> --honest honest_vllm --name analysis_vllm
# then pass --thresholds results/<run>/analysis_vllm/thresholds.json to nodeaudit audit
```

## Statistics

| name | what it compares | catches |
|---|---|---|
| `lp_dev` | reported vs. reference log-probability of each emitted token | nodes that run other weights and report their own log-probabilities |
| `margin` | reference log-probability gap between the argmax and the emitted token (temperature-0 Token-DiFR score) | nodes that generate with other weights, even if they forge log-probabilities |
| `mismatch` | fraction of emitted tokens that are not the reference argmax (greedy only) | same as `margin`, coarser |
| `ref_nll` | reference negative log-likelihood of emitted tokens | sampled text from a weaker model |

## Results (Qwen2.5-1.5B-Instruct, 120 prompts, greedy)

| node | mean \|Δ log-prob\| per token |
|---|---|
| honest, HF fp32, RTX 3090 | <0.0001 |
| honest, HF fp16, RTX 3090 / RTX 3080 Ti, batch 1 or 8 | 0.0016–0.0017 |
| gray, HF bf16 | 0.0132 |
| honest, vLLM 0.10.2 default (bf16), audited through the OpenAI API | 0.0120 |
| honest, vLLM 0.10.2 `--dtype float16` (RTX 4000 Ada) | 0.0015 |
| honest, llama.cpp fp16 (same weights) | 0.0524 |
| swap: bitsandbytes int8 / GGUF Q8_0 / GGUF Q4_K_M / NF4 / Qwen2.5-0.5B | 0.0388 / 0.0505 / 0.1104 / 0.1609 / 0.4275 |
| forge: 0.5B tokens with 1.5B log-probs | 0.0023 |

Full tables, held-out detection rates with Wilson intervals, and audit-size curves are in `results/r3090/analysis_hf/` (calibrated on HF fp16 nodes) and `results/r3090/analysis/` (calibrated on all honest nodes). Figures: `figures/`. The vLLM run (`results/vllm/`) includes the CLI audit report `audit.json`: the honest bf16 vLLM node FAILs against the bundled HF fp16 thresholds, which is why per-engine, per-dtype calibration matters. The same vLLM with `--dtype float16` (`results/vllm_fp16/`) PASSes. `results/llamacpp_ref/` re-scores the GGUF transcripts with a llama.cpp fp16 reference (`experiments/llamacpp_reference.py`): Q8_0 vs honest llama.cpp fp16 reaches AUC 0.89, against 0.50 under the HF reference. `results/r3090/extra_stats.json` (from `experiments/extra_stats.py`) holds the other derived numbers quoted in the write-up. GPU spend is logged in `results/COSTS.md`. Raw transcripts: `results/r3090/transcripts/`; per-token checks: `results/r3090/checks.jsonl.gz` (gunzip before re-running `analyze.py`).

## Reproduce the experiment

```bash
python prompts/make_prompts.py --n 120          # or use the committed prompts/prompts.jsonl
bash experiments/gpu_grid.sh results/<run>       # any CUDA GPU with >= 16 GB
python experiments/analyze.py --run results/<run>
```

The run in `results/r3090` used Python 3.11, PyTorch 2.4.1+cu124, Transformers 4.57.1, bitsandbytes 0.45.5 and llama-cpp-python 0.3.37 built from source (`CMAKE_ARGS="-DGGML_CUDA=on -DGGML_NATIVE=on"`; the prebuilt CUDA wheel crashed with an illegal-instruction error on an AVX2-only CPU). The RTX 3080 Ti transcripts were generated with `--only honest_fp16_b1 honest_fp16_b8` on a second machine and relabelled `honest_3080ti_*` before verification.

`experiments/grid.json` lists every provider configuration. Transcripts produced on other machines can be copied into `results/<run>/transcripts/` and verified with `python experiments/run_grid.py --grid experiments/grid.json --out results/<run> --phase verify`, so every node is judged by the same reference.

## Credits

The verification ideas are not new and this project builds on them:

- Token-DiFR: A. Karvonen, D. Reuter, R. Rinberg, L. Marks, A. Garriga-Alonso, K. Warr, "DiFR: Inference Verification Despite Nondeterminism", arXiv:2511.20621 (2025). The `margin` statistic re-implements its temperature-0 score.
- LOGIC: A. Singh, F. Virga, S. Smith, S. Hogan, "LOGIC: Trustless Inference through Log-Probability Verification", Inference.net (2025).
- TOPLOC: J. M. Ong et al., arXiv:2501.16007 (2025).
- H. He and Thinking Machines Lab, "Defeating Nondeterminism in LLM Inference" (2025).

Software and data: PyTorch, Hugging Face Transformers, bitsandbytes, llama.cpp / llama-cpp-python, NumPy, Matplotlib, Qwen2.5 weights and official GGUF files (Apache-2.0), UltraChat 200k `test_sft` prompts (MIT).

## License

MIT
