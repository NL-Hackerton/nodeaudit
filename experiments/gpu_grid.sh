#!/usr/bin/env bash
# Full grid on one GPU with >= 16 GB: three generation processes share the card.
# Usage: bash experiments/gpu_grid.sh <out-dir>
set -euo pipefail
OUT=${1:?out dir}
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$OUT/gpu.csv"
[ -f prompts/prompts.jsonl ] || python prompts/make_prompts.py --n 120
G=experiments/grid.json
python experiments/run_grid.py --grid $G --out "$OUT" --phase generate --only honest_fp16_b1 honest_fp32_eager cheat_int8 gray_bf16_b1 > "$OUT/gen_a.log" 2>&1 &
python experiments/run_grid.py --grid $G --out "$OUT" --phase generate --only honest_fp16_b8 honest_fp32_b1 cheat_nf4 cheat_0.5b > "$OUT/gen_b.log" 2>&1 &
python experiments/run_grid.py --grid $G --out "$OUT" --phase generate --only honest_gguf_fp16 cheat_gguf_q8_0 cheat_gguf_q4_k_m > "$OUT/gen_c.log" 2>&1 &
wait
python experiments/run_grid.py --grid $G --out "$OUT" --phase forge > "$OUT/forge.log" 2>&1
python experiments/run_grid.py --grid $G --out "$OUT" --phase verify > "$OUT/verify.log" 2>&1
python experiments/analyze.py --run "$OUT" > "$OUT/analyze.log" 2>&1
# Clean timing (the grid above shares the GPU): honest generation vs verification, alone on the card.
python experiments/run_grid.py --grid $G --out "$OUT/timing" --phase all --only honest_fp16_b1 --limit 30 > "$OUT/timing.log" 2>&1
echo DONE > "$OUT/DONE"
