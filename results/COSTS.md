# Compute log

All GPU time was rented on Runpod Community Cloud by the hour. Prices are the hourly rates the API reported when each pod was created.

| Run | GPU | Rate | What ran |
|---|---|---|---|
| `r3090` | RTX 3090 (24 GB) | $0.22/h | Full grid: all providers, forgeries, verification, timing run, CPU attempt (stopped) |
| `r3090` (honest tier 2) | RTX 3080 Ti (12 GB) | $0.18/h | `honest_fp16_b1`, `honest_fp16_b8`, both decodings; relabelled `honest_3080ti_*` |
| `vllm` | RTX 3090 (24 GB) | $0.22/h | vLLM 0.10.2 (default dtype, bf16), `nodeaudit collect` + `nodeaudit audit` + verification |
| `vllm_fp16`, `llamacpp_ref` | RTX 4000 Ada (20 GB) | $0.20/h | vLLM 0.10.2 `--dtype float16` collect + audit + verification; llama.cpp (CUDA build) fp16 reference over the GGUF transcripts; an HF fp16 generation on this card was started and stopped for budget |
| two discarded pods | RTX 3090 | $0.22/h | Host could not download from PyPI; terminated after a few minutes |

The account balance went from $1.40 to $0.50 across the `r3090` runs (including the discarded pods), i.e. about $0.90, to $0.39 after the `vllm` run, and to $0.10 after the RTX 4000 Ada run. Total GPU spend: about $1.30.
