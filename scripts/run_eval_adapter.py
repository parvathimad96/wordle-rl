"""Benchmark a saved LoRA adapter (e.g. the SFT one) with fast vLLM generation. One GPU.

  CUDA_VISIBLE_DEVICES=1 python scripts/run_eval_adapter.py --adapter /kaggle/input/.../sft_lora --name "after SFT" --games 500
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="unsloth/Qwen3-4B-Instruct-2507")
ap.add_argument("--adapter", default=None)
ap.add_argument("--name", default="after SFT")
ap.add_argument("--file-tag", default="sft500")
ap.add_argument("--rank", type=int, default=32)
ap.add_argument("--games", type=int, default=500)
ap.add_argument("--out", default="/kaggle/working/results")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

os.environ.setdefault("UNSLOTH_VLLM_STANDBY", "1")
import unsloth  # noqa: E402,F401

from wordle_rl.evaluate import benchmark_secrets, play_games, save_results  # noqa: E402
from wordle_rl.grpo_utils import attach_sft_weights, find_sft_adapter, load_policy, make_vllm_generate_fn  # noqa: E402

adapter = a.adapter or find_sft_adapter()
print(f"### EVAL: loading {a.model} + {adapter}", flush=True)
model, tokenizer = load_policy(a.model, rank=a.rank)
attach_sft_weights(model, adapter)
tmp = "/tmp/eval_lora"
model.save_lora(tmp)
print(f"### EVAL: playing {a.games} games", flush=True)
t1 = time.time()
recs = play_games(make_vllm_generate_fn(model, tokenizer, model.load_lora(tmp)), benchmark_secrets(a.games))
s = save_results(os.path.join(a.out, f"{a.file_tag}_{a.model.split('/')[-1]}.json"),
                 f"{a.model.split('/')[-1]} {a.name}", recs, {"play_s": round(time.time() - t1, 1)})
print("### EVAL: RESULT " + json.dumps(s), flush=True)
