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

Plays **100 full games** (6 guesses max) for each candidate model against words from our
held-out test set, using exactly the prompt and scoring we will use after training.

**Before running:** Settings panel on the right -> Accelerator **GPU T4 x2**, Internet **on**.
Then *Run All*. Expect roughly 10-15 minutes per model.

**Rules of the benchmark** (same for every model): greedy decoding, non-thinking mode, at most
384 new tokens per guess, an unparseable or non-word guess uses up the turn.

**What to send back:** the table printed by the last cell (paste it into the chat), or download
`/kaggle/working/results/` from the Output tab."""),
        code(INSTALL_NEW_STACK),
        code(CLONE),
        code('''# ---- Settings -------------------------------------------------------------
MODELS = [
    "unsloth/Qwen3-4B-Instruct-2507",
    "unsloth/Qwen3-1.7B",
    "unsloth/Qwen3.5-4B",
    "unsloth/gemma-4-E2B-it",
]
N_GAMES = 100          # a fixed sample of the 500 test words, same for every model
BATCH_SIZE = 24        # halves itself automatically if the GPU runs out of memory
MAX_NEW_TOKENS = 384
'''),
        code('''import unsloth  # must be imported before transformers
import json, gc, torch
from wordle_rl.evaluate import benchmark_secrets, play_games, save_results
from wordle_rl.hf_eval import load_model, make_generate_fn, render_prompt, clear_gpu, Timer
from wordle_rl.prompts import build_messages

secrets = benchmark_secrets(N_GAMES)   # fixed random sample of the held-out test words
print(len(secrets), "test games per model; GPU:", torch.cuda.get_device_name(0))
'''),
        md("""### Run every model
Each model is loaded, checked on one example (so you can see the prompt and its reply),
then plays all games. If one model fails to load, the error is printed and the loop moves on."""),
        code('''summaries = []
for name in MODELS:
    print("=" * 80, "\\n", name)
    try:
        with Timer() as t_load:
            model, tokenizer = load_model(name)
        gen = make_generate_fn(model, tokenizer, batch_size=BATCH_SIZE, max_new_tokens=MAX_NEW_TOKENS)

        # Sanity check: what the model actually sees, and what it says, on an opening move
        example = build_messages([])
        print("---- rendered prompt (first 600 chars) ----\\n", render_prompt(tokenizer, example)[:600])
        print("---- reply ----\\n", gen([example])[0][:600])

        with Timer() as t_play:
            records = play_games(gen, secrets)
        tag = name.split("/")[-1]
        s = save_results(f"/kaggle/working/results/baseline_{tag}.json", tag, records,
                         {"load_s": t_load.seconds, "play_s": t_play.seconds})
        summaries.append(s)
        print(json.dumps(s, indent=1))
        del model, tokenizer, gen
    except Exception as e:
        import traceback; traceback.print_exc()
        summaries.append({"name": name.split("/")[-1], "error": repr(e)[:300]})
    clear_gpu()
'''),
        md("### Results table (paste this into the chat)"),
        code('''print("| Model | Win rate | Avg guesses (wins) | Avg guesses (all, loss=7) | Invalid guesses | Guesses that fit feedback | Minutes |")
print("|---|---|---|---|---|---|---|")
for s in summaries:
    if "error" in s:
        print(f"| {s['name']} | ERROR: {s['error'][:80]} | | | | | |")
        continue
    print(f"| {s['name']} | {s['win_rate']:.0%} | {s['avg_guesses_wins']} | {s['avg_guesses_all']} | "
          f"{s['invalid_rate']:.0%} | {s['consistent_rate']:.0%} | {s['play_s']/60:.1f} |")
json.dump(summaries, open("/kaggle/working/results/baseline_summary.json", "w"), indent=1)
'''),
        md("### Look at a few games (the best write-up material is here)"),
        code('''import glob
for path in sorted(glob.glob("/kaggle/working/results/baseline_*.json")):
    if path.endswith("summary.json"):
        continue
    data = json.load(open(path))
    print("=" * 80, "\\n", data["summary"]["name"])
    for g in data["games"][:2]:
        print(f"\\nSecret: {g['secret'].upper()}  won={g['won']}")
        for guess, fb in zip(g["guesses"], g["feedback"]):
            print(f"  {guess.upper():<8} {fb}")
        print("  first raw reply:", g["raw_outputs"][0][:300].replace("\\n", " | "))
'''),
    ]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


if __name__ == "__main__":
    out = ROOT / "notebooks"
    out.mkdir(exist_ok=True)
    nbf.write(baseline_notebook(), out / "01_baseline_tryout.ipynb")
    print("wrote notebooks/01_baseline_tryout.ipynb")
