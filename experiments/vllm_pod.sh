#!/usr/bin/env bash
# One-shot GPU pod job: serve the model with vLLM, collect honest transcripts
# through the OpenAI API, audit the endpoint with the CLI, verify the
# transcripts with the fp32 reference.
# Expects the repository in /work and vLLM installed; VLLM_DTYPE picks the dtype (default auto).
set -uo pipefail
cd /work
OUT=${OUT:-/work/out}
mkdir -p $OUT/transcripts
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > $OUT/gpu.csv
python3 -c "import vllm, torch, transformers; print(vllm.__version__, torch.__version__, transformers.__version__)" > $OUT/versions.txt 2>&1
vllm serve Qwen/Qwen2.5-1.5B-Instruct --served-model-name qwen2.5-1.5b-instruct --port 8000 \
  --max-model-len 4096 --gpu-memory-utilization 0.45 --generation-config vllm --dtype ${VLLM_DTYPE:-auto} > $OUT/vllm.log 2>&1 &
for i in $(seq 1 120); do curl -sf localhost:8000/health > /dev/null && break; sleep 5; done
URL=http://localhost:8000/v1
COMMON="--base-url $URL --served-model qwen2.5-1.5b-instruct --model Qwen/Qwen2.5-1.5B-Instruct --prompts prompts/prompts.jsonl"
python3 -m nodeaudit.cli collect $COMMON --label honest_vllm_${VLLM_DTYPE:-auto} --honest yes --out $OUT/transcripts/honest_vllm_${VLLM_DTYPE:-auto}.greedy.jsonl > $OUT/collect.log 2>&1
python3 -m nodeaudit.cli audit $COMMON --n 16 --out $OUT/audit.json > $OUT/audit.log 2>&1
echo "audit exit $?" >> $OUT/audit.log
python3 experiments/run_grid.py --grid experiments/grid.json --out $OUT --phase verify > $OUT/verify.log 2>&1
echo DONE > $OUT/DONE
