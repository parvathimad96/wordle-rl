"""Generate the Kaggle notebooks in notebooks/ (keeps them reviewable as plain Python).

Usage: python scripts/build_notebooks.py
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
REPO_URL = "https://github.com/parvathimad96/wordle-rl.git"

INSTALL_NEW_STACK = r'''%%capture
# Same install recipe as Unsloth's Gemma 4 notebook: a recent transformers (5.5) that
# supports Qwen3, Qwen3.5 and Gemma 4 alike. Takes ~3-5 minutes.
!pip install unsloth
!pip install --no-deps transformers==5.5.0 "tokenizers>=0.22.0,<=0.23.0"
!pip install "huggingface_hub>=1.5.0,<2.0"
!pip install --no-deps --upgrade timm
'''

CLONE = f'''import os, sys
# Get the project code (game engine, prompts, benchmark). Re-run this cell to pull updates.
if not os.path.exists("/kaggle/working/wordle-rl"):
    !git clone --depth 1 {REPO_URL} /kaggle/working/wordle-rl
else:
    !git -C /kaggle/working/wordle-rl pull
sys.path.insert(0, "/kaggle/working/wordle-rl")
os.makedirs("/kaggle/working/results", exist_ok=True)
'''


def md(s):
    return nbf.v4.new_markdown_cell(s)


def code(s):
    return nbf.v4.new_code_cell(s)


def baseline_notebook():
    cells = [
        md("""# 01 - Baseline tryout: how well do untouched models play Wordle?

Plays **50 full games** (6 guesses max) for each of four candidate models against a fixed sample
of our held-out test words, using exactly the prompt and scoring we will use after training.
Two models run at a time, one per T4 GPU.

**Before running:** Settings panel -> Accelerator **GPU T4 x2**, Internet **on**. Then *Run All*.
Expect ~5 min of installs, then ~50-60 min. A progress line prints every minute.

**Benchmark rules** (same for every model): greedy decoding, non-thinking mode, up to 1024 new
tokens per guess (each reply stops at `</guess>`), an unparseable or non-word guess uses up the turn.

**What to send back:** the table printed at the end."""),
        code(INSTALL_NEW_STACK),
        code(CLONE),
        md("### Run the tryout (both GPUs)"),
        code('''!python /kaggle/working/wordle-rl/scripts/tryout_parallel.py --games 50 --max-new-tokens 1024'''),
        md("### Look at a few games (the best write-up material is here)"),
        code('''import glob, json
for path in sorted(glob.glob("/kaggle/working/results/baseline_*.json")):
    if "summary" in path or path.endswith(".bak"):
        continue
    data = json.load(open(path))
    print("=" * 80, "\\n", data["summary"]["name"])
    for g in data["games"][:2]:
        print(f"\\nSecret: {g['secret'].upper()}  won={g['won']}")
        for guess, fb in zip(g["guesses"], g["feedback"]):
            print(f"  {guess.upper():<22} {fb}")
        print("  turn-2 reply:", (g["raw_outputs"][1] if len(g["raw_outputs"]) > 1 else "")[:600])
'''),
    ]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def sft_notebook():
    cells = [
        md("""# 02 - Overnight run: SFT (GPU 0) + untrained baseline (GPU 1)

Two independent background jobs, one per T4, so a failure in one never stops the other:

- **GPU 0 - SFT:** Qwen3-4B-Instruct-2507 learns from 3,000 solver demonstrations (LoRA rank 32 on all
  attention + MLP layers, 1 epoch), saves the adapter, then plays the benchmark (100 test games).
- **GPU 1 - baseline:** the untrained Qwen3-4B-Instruct-2507 plays the same 100 games under the same rules.

**How to run it so it is not paused:** Accelerator **GPU T4 x2**, Internet **on**, then
**Save Version -> Save & Run All (Commit) -> Save**. That runs on Kaggle's servers; you can close the
laptop. Expect ~5 min install + ~90-120 min of work. A progress line prints every 2 minutes.

**Outputs** (Output tab of the version): `sft_lora/` (the adapter, needed for GRPO), `results/`."""),
        code(INSTALL_NEW_STACK),
        code(CLONE),
        md("### Download the model once (so the two jobs don't download it at the same time)"),
        code('''from huggingface_hub import snapshot_download
MODEL = "unsloth/Qwen3-4B-Instruct-2507"
print(snapshot_download(MODEL))'''),
        md("### Start both jobs"),
        code('''import subprocess, os, time
R = "/kaggle/working/wordle-rl"
OUT = "/kaggle/working/results"
os.makedirs(OUT, exist_ok=True)
jobs = {
    "SFT (GPU 0)": ("0", f"python {R}/scripts/run_sft.py --model {MODEL} --n-train 3000 --eval-games 100 --out {OUT}",
                    f"{OUT}/log_sft.txt"),
    "baseline (GPU 1)": ("1", f"python {R}/scripts/run_baseline.py --model {MODEL} --games 100 --max-new-tokens 1024 "
                              f"--tag untrained_{MODEL.split('/')[-1]} --out {OUT}", f"{OUT}/log_baseline.txt"),
}
procs = {}
for name, (gpu, cmd, log) in jobs.items():
    procs[name] = subprocess.Popen(cmd, shell=True, stdout=open(log, "w"), stderr=subprocess.STDOUT,
                                   env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu})
    print("started", name)'''),
        md("### Progress (prints every 2 minutes until both jobs finish)"),
        code('''def status(log):
    try:
        lines = open(log, errors="ignore").read().splitlines()
    except FileNotFoundError:
        return "starting"
    keep = [l for l in lines if l.startswith("###") or l.startswith("  guess") or l.startswith("  done")]
    return (keep[-1] if keep else (lines[-1] if lines else "starting"))[:160]

t0 = time.time()
while any(p.poll() is None for p in procs.values()):
    time.sleep(120)
    print(f"[{(time.time()-t0)/60:4.0f} min]")
    for name, (_, _, log) in jobs.items():
        print(f"   {name:17} {status(log)}")
for name, p in procs.items():
    print(name, "finished with exit code", p.returncode)
    if p.returncode != 0:
        print(f"---- last 40 lines of {jobs[name][2]} ----")
        print("\\n".join(open(jobs[name][2], errors="ignore").read().splitlines()[-40:]))'''),
        md("### Results: untrained vs after SFT (paste this into the chat)"),
        code('''import json, glob
rows = []
for path in [f"{OUT}/baseline_untrained_{MODEL.split('/')[-1]}.json", f"{OUT}/sft_{MODEL.split('/')[-1]}.json"]:
    if os.path.exists(path):
        rows.append(json.load(open(path))["summary"])
    else:
        print("missing:", path)
print("| Model | Win rate | Avg guesses (wins) | Avg guesses (all, loss=7) | Rejected replies | Turns lost | Guesses that fit feedback | Minutes |")
print("|---|---|---|---|---|---|---|---|")
for s in rows:
    print(f"| {s['name']} | {s['win_rate']:.0%} | {s['avg_guesses_wins']} | {s['avg_guesses_all']} | "
          f"{s['invalid_rate']:.0%} | {s['turns_lost_rate']:.0%} | {s['consistent_rate']:.0%} | {s['play_s']/60:.0f} |")
if os.path.exists(f"{OUT}/sft_config.json"):
    print("\\nSFT config:", json.load(open(f"{OUT}/sft_config.json")))'''),
        md("### A few games from each (write-up material)"),
        code('''for path in sorted(glob.glob(f"{OUT}/*Qwen3-4B*.json")):
    data = json.load(open(path))
    print("=" * 80, "\\n", data["summary"]["name"])
    for g in data["games"][:3]:
        print(f"\\nSecret: {g['secret'].upper()}  won={g['won']}  replies={g.get('replies')}")
        for guess, fb in zip(g["guesses"], g["feedback"]):
            print(f"  {guess.upper():<22} {fb}")
        print("  last reply:", (g["raw_outputs"] or [""])[-1][:500])'''),
    ]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


if __name__ == "__main__":
    out = ROOT / "notebooks"
    out.mkdir(exist_ok=True)
    nbf.write(baseline_notebook(), out / "01_baseline_tryout.ipynb")
    nbf.write(sft_notebook(), out / "02_sft.ipynb")
    print("wrote notebooks 01, 02")
