#!/usr/bin/env bash
# Follow-up checks on one rented GPU (run from /work with vLLM, llama-cpp-python
# and the r3090 transcripts in /work/r3090/transcripts):
#   1. vLLM fp16 control (separates the engine effect from the dtype effect)
#   2. engine-matched llama.cpp reference for the GGUF nodes (CPU build)
#   3. a third GPU tier for honest HF fp16 generation, verified on this card
#      together with the RTX 3090 transcripts (reference-hardware check)
set -uo pipefail
cd /work
VLLM_DTYPE=float16 OUT=/work/out/vllm_fp16 bash experiments/vllm_pod.sh
python3 experiments/llamacpp_reference.py --run /work/r3090 --n-gpu-layers 0 \
  --labels honest_gguf_fp16 cheat_gguf_q8_0 cheat_gguf_q4_k_m --out /work/out/llamacpp_ref > /work/out/llamacpp_ref.log 2>&1
python3 experiments/run_grid.py --grid experiments/grid.json --out /work/out/tier3 --phase generate --only honest_fp16_b1 > /work/out/tier3_gen.log 2>&1
mkdir -p /work/out/tier3/transcripts_3090
for f in /work/out/tier3/transcripts/*.jsonl; do mv "$f" "${f%/*}/$(basename "$f" | sed 's/^honest_fp16_b1/honest_tier3_fp16_b1/')"; done
sed -i 's/"provider": "honest_fp16_b1"/"provider": "honest_tier3_fp16_b1"/' /work/out/tier3/transcripts/*.jsonl
cp /work/r3090/transcripts/honest_fp16_b1.*.jsonl /work/r3090/transcripts/cheat_int8.*.jsonl /work/out/tier3/transcripts/
python3 experiments/run_grid.py --grid experiments/grid.json --out /work/out/tier3 --phase verify > /work/out/tier3_verify.log 2>&1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > /work/out/tier3/gpu.csv
echo DONE > /work/out/DONE
