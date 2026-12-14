# Steps for a Kaggle CPU kernel: honest float32 transcripts on CPU (verified later on GPU).
pip install -q "transformers>=4.46,<5" 2>&1 | tail -n 2
python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.get_num_threads())"
env | grep -i -E "^HF_|TRANSFORMERS" || true
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 python experiments/run_grid.py --grid experiments/grid_cpu.json --out /kaggle/working/out/cpu --phase generate
