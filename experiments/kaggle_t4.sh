# Steps for the Kaggle "GPU T4 x2" kernel (one command per line).
nvidia-smi
pip install -q -U bitsandbytes datasets accelerate 2>&1 | tail -n 2
pip install -q llama-cpp-python==0.3.37 --only-binary=:all: --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124 || pip install -q llama-cpp-python --only-binary=:all: --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
python -c "import torch, transformers, bitsandbytes, llama_cpp; print(torch.__version__, transformers.__version__, bitsandbytes.__version__, llama_cpp.__version__, llama_cpp.llama_supports_gpu_offload())"
python prompts/make_prompts.py --n 120
# Smoke test: two prompts, eight tokens, every provider, forge, verify, analyze.
python experiments/run_grid.py --grid experiments/grid.json --out /kaggle/working/out/smoke --limit 2 --max-new-tokens 8
python experiments/analyze.py --run /kaggle/working/out/smoke > /kaggle/working/out/smoke/analyze.log 2>&1 || true
# Full grid: providers split over the two T4s.
CUDA_VISIBLE_DEVICES=0 python experiments/run_grid.py --grid experiments/grid.json --out /kaggle/working/out/t4 --phase generate --only honest_fp16_b1 honest_fp16_eager cheat_int8 > /kaggle/working/out/gen_gpu0.log 2>&1 & CUDA_VISIBLE_DEVICES=1 python experiments/run_grid.py --grid experiments/grid.json --out /kaggle/working/out/t4 --phase generate --only honest_fp16_b8 cheat_nf4 cheat_0.5b honest_gguf_fp16 cheat_gguf_q8_0 cheat_gguf_q4_k_m > /kaggle/working/out/gen_gpu1.log 2>&1 & wait
tail -n 5 /kaggle/working/out/gen_gpu0.log /kaggle/working/out/gen_gpu1.log
CUDA_VISIBLE_DEVICES=0 python experiments/run_grid.py --grid experiments/grid.json --out /kaggle/working/out/t4 --phase forge
CUDA_VISIBLE_DEVICES=0 python experiments/run_grid.py --grid experiments/grid.json --out /kaggle/working/out/t4 --phase verify
python experiments/analyze.py --run /kaggle/working/out/t4
