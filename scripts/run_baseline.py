"""Benchmark one untouched model. Run one copy per GPU to test two models at once:

  CUDA_VISIBLE_DEVICES=0 python scripts/run_baseline.py --model unsloth/Qwen3-4B-Instruct-2507
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--games", type=int, default=50)
ap.add_argument("--max-new-tokens", type=int, default=1024)
ap.add_argument("--batch-size", type=int, default=24)
ap.add_argument("--out", default="/kaggle/working/results")
ap.add_argument("--tag", default=None, help="file name suffix; defaults to the model name")
a = ap.parse_args()

import unsloth  # noqa: E402,F401  (must come before transformers)

from wordle_rl.evaluate import benchmark_secrets, play_games, save_results  # noqa: E402
from wordle_rl.hf_eval import load_model, make_generate_fn  # noqa: E402

os.makedirs(a.out, exist_ok=True)
tag = a.tag or a.model.split("/")[-1]
print(f"### {tag}: loading", flush=True)
t0 = time.time()
model, tokenizer = load_model(a.model)
gen = make_generate_fn(model, tokenizer, batch_size=a.batch_size, max_new_tokens=a.max_new_tokens)
load_s = round(time.time() - t0, 1)
print(f"### {tag}: loaded in {load_s}s, playing {a.games} games", flush=True)
t1 = time.time()
records = play_games(gen, benchmark_secrets(a.games))
s = save_results(os.path.join(a.out, f"baseline_{tag}.json"), tag, records,
                 {"load_s": load_s, "play_s": round(time.time() - t1, 1),
                  "max_new_tokens": a.max_new_tokens})
print(f"### {tag}: RESULT " + json.dumps(s), flush=True)
