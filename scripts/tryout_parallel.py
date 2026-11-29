"""Baseline tryout on both Kaggle T4s at once: two models per GPU, run one after the other.

Prints a progress line per minute, then the results table.
  python scripts/tryout_parallel.py [--games 50] [--max-new-tokens 1024]
"""
import argparse
import glob
import json
import os
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = "/kaggle/working/results"

ap = argparse.ArgumentParser()
ap.add_argument("--games", type=int, default=50)
ap.add_argument("--max-new-tokens", type=int, default=1024)
a = ap.parse_args()

QUEUES = {  # GPU -> models, balanced so both GPUs finish around the same time
    0: ["unsloth/Qwen3-4B-Instruct-2507", "unsloth/gemma-4-E2B-it"],
    1: ["unsloth/Qwen3-1.7B", "unsloth/Qwen3.5-4B"],
}

os.makedirs(OUT, exist_ok=True)
for old in glob.glob(f"{OUT}/baseline_*.json"):
    os.rename(old, old.replace(".json", ".384cap.json.bak"))  # keep the first (truncated) run

procs = {}
for gpu, models in QUEUES.items():
    cmds = " ; ".join(
        f"python {ROOT}/scripts/run_baseline.py --model {m} --games {a.games} "
        f"--max-new-tokens {a.max_new_tokens}" for m in models)
    log = open(f"{OUT}/log_gpu{gpu}.txt", "w")
    procs[gpu] = subprocess.Popen(cmds, shell=True, stdout=log, stderr=subprocess.STDOUT,
                                  env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)})
print("Started:", {g: [m.split('/')[-1] for m in ms] for g, ms in QUEUES.items()}, flush=True)


def last_status(gpu):
    try:
        lines = open(f"{OUT}/log_gpu{gpu}.txt", errors="ignore").read().splitlines()
    except FileNotFoundError:
        return "starting"
    keep = [l for l in lines if l.startswith("###") or l.startswith("  guess") or l.startswith("  done")
            or "Error" in l or "error" in l[:40]]
    return keep[-1][:150] if keep else (lines[-1][:150] if lines else "starting")


t0 = time.time()
while any(p.poll() is None for p in procs.values()):
    time.sleep(60)
    mins = (time.time() - t0) / 60
    print(f"[{mins:4.0f} min] GPU0: {last_status(0)}\n           GPU1: {last_status(1)}", flush=True)

print("\nAll done in %.0f min. Full logs: %s/log_gpu*.txt\n" % ((time.time() - t0) / 60, OUT))
print("| Model | Win rate | Avg guesses (wins) | Avg guesses (all, loss=7) | Rejected replies: no guess tag | "
      "Rejected replies: not a word | Turns lost | Guesses that fit feedback | Minutes |")
print("|---|---|---|---|---|---|---|---|---|")
rows = []
for path in sorted(glob.glob(f"{OUT}/baseline_*.json")):
    if path.endswith(".bak") or "summary" in path:
        continue
    s = json.load(open(path))["summary"]
    rows.append(s)
    print(f"| {s['name']} | {s['win_rate']:.0%} | {s['avg_guesses_wins']} | {s['avg_guesses_all']} | "
          f"{s['no_guess_tag_rate']:.0%} | {s['not_a_word_rate']:.0%} | {s['turns_lost_rate']:.0%} | {s['consistent_rate']:.0%} | "
          f"{s['play_s'] / 60:.0f} |")
json.dump(rows, open(f"{OUT}/baseline_summary.json", "w"), indent=1)
missing = [m.split("/")[-1] for ms in QUEUES.values() for m in ms
           if not os.path.exists(f"{OUT}/baseline_{m.split('/')[-1]}.json")]
if missing:
    print("\nNo result for:", missing, "-> see the end of log_gpu0.txt / log_gpu1.txt for the error")
