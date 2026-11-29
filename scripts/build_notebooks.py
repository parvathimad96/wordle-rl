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


def sft_notebook():
    cells = [
        md("""# 02 - Supervised fine-tuning (SFT) on solver demonstrations

The model imitates the entropy solver: for each game position it learns to write short, correct
notes about what the feedback has ruled out, then the solver's guess. Only the answer part is
trained on; the prompt is masked out of the loss.

**Before running:** Accelerator **GPU T4 x2**, Internet **on**. Best run with
**Save Version -> Save & Run All**: it runs in the background (you can close the laptop) and the
log is readable while it runs. Expect ~30-50 min of training plus ~10 min of evaluation.

**Output:** the LoRA adapter in `/kaggle/working/sft_lora` (the GRPO notebook starts from it) and
`/kaggle/working/results/sft_*.json`."""),
        code(INSTALL_NEW_STACK),
        code(CLONE),
        code('''# ---- Settings -------------------------------------------------------------
MODEL = "unsloth/Qwen3-4B-Instruct-2507"   # set from the baseline tryout
N_TRAIN = 3000        # of 5,075 examples; ~190 optimizer steps at batch 16
EPOCHS = 1
LEARNING_RATE = 2e-4
LORA_RANK = 32
BATCH_SIZE, GRAD_ACCUM = 4, 4   # effective batch 16
MAX_LEN = 1024
EVAL_GAMES = 100      # same fixed sample as the baseline, so the numbers compare directly
'''),
        code('''import unsloth  # must be imported before transformers
import json, torch
from unsloth import FastModel
from wordle_rl.hf_eval import load_model, make_generate_fn, clear_gpu, Timer
from wordle_rl.train_utils import build_sft_features, load_jsonl, render_full

model, tokenizer = load_model(MODEL, max_seq_length=MAX_LEN)

# Attach LoRA adapters to every attention and MLP layer (the base weights stay frozen)
try:
    model = FastModel.get_peft_model(
        model, r=LORA_RANK, lora_alpha=LORA_RANK, lora_dropout=0, bias="none",
        finetune_vision_layers=False, finetune_language_layers=True,
        finetune_attention_modules=True, finetune_mlp_modules=True,
        use_gradient_checkpointing="unsloth", random_state=3407)
except TypeError:
    model = FastModel.get_peft_model(
        model, r=LORA_RANK, lora_alpha=LORA_RANK, lora_dropout=0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=3407)
model.print_trainable_parameters()
'''),
        md("""### Build the training set
Each example becomes token ids plus labels. Prompt tokens get the label -100, which means
"ignore" in the loss, so the model is graded only on its answer. The cell prints one example
so you can see exactly where the mask starts."""),
        code('''from datasets import Dataset
rows = load_jsonl("/kaggle/working/wordle-rl/data/sft.jsonl", limit=N_TRAIN)
feats = build_sft_features(tokenizer, rows, max_len=MAX_LEN)
train_ds = Dataset.from_list(feats)
lens = [len(f["input_ids"]) for f in feats]
print(f"{len(feats)} examples, tokens per example: mean {sum(lens)/len(lens):.0f}, max {max(lens)}")

p, a = render_full(tokenizer, rows[0]["messages"])
print("---- ...end of prompt (NOT trained on) ----\\n", p[-250:])
print("---- answer (trained on) ----\\n", a)
'''),
        code('''from transformers import Trainer, TrainingArguments, DataCollatorForSeq2Seq
from wordle_rl.hf_eval import _text_tokenizer
tok = _text_tokenizer(tokenizer)
tok.padding_side = "right"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

bf16 = torch.cuda.is_bf16_supported()
args = TrainingArguments(
    output_dir="/kaggle/working/sft_checkpoints",
    per_device_train_batch_size=BATCH_SIZE, gradient_accumulation_steps=GRAD_ACCUM,
    num_train_epochs=EPOCHS, learning_rate=LEARNING_RATE, warmup_steps=10,
    lr_scheduler_type="linear", optim="adamw_8bit", weight_decay=0.0,
    fp16=not bf16, bf16=bf16, logging_steps=10, save_strategy="no",
    report_to="none", seed=3407,
)
trainer = Trainer(model=model, args=args, train_dataset=train_ds,
                  data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100,
                                                       pad_to_multiple_of=8))
with Timer() as t_train:
    stats = trainer.train()
print(f"training took {t_train.seconds/60:.1f} min")
'''),
        md("### Training loss\nLoss should fall fast in the first ~50 steps (learning the format) and then flatten."),
        code('''import matplotlib.pyplot as plt
hist = [h for h in trainer.state.log_history if "loss" in h]
plt.figure(figsize=(7, 3))
plt.plot([h["step"] for h in hist], [h["loss"] for h in hist])
plt.xlabel("step"); plt.ylabel("training loss"); plt.title("SFT loss"); plt.grid(alpha=.3)
plt.savefig("/kaggle/working/results/sft_loss.png", dpi=150, bbox_inches="tight"); plt.show()
'''),
        code('''# Save the adapter first (the GRPO notebook starts from it)
model.save_pretrained("/kaggle/working/sft_lora")
tokenizer.save_pretrained("/kaggle/working/sft_lora")
json.dump({"model": MODEL, "n_train": len(feats), "epochs": EPOCHS, "lr": LEARNING_RATE,
           "lora_rank": LORA_RANK, "train_minutes": round(t_train.seconds/60, 1),
           "final_loss": hist[-1]["loss"] if hist else None},
          open("/kaggle/working/results/sft_config.json", "w"), indent=1)
print("saved /kaggle/working/sft_lora")
'''),
        md("### Benchmark after SFT\nSame 100 games, same rules as the baseline tryout."),
        code('''from wordle_rl.evaluate import benchmark_secrets, play_games, save_results
FastModel.for_inference(model)
gen = make_generate_fn(model, tokenizer, batch_size=24, max_new_tokens=384)
with Timer() as t_play:
    records = play_games(gen, benchmark_secrets(EVAL_GAMES))
s = save_results(f"/kaggle/working/results/sft_{MODEL.split('/')[-1]}.json", "after SFT", records,
                 {"play_s": t_play.seconds})
print(json.dumps(s, indent=1))
print(f"\\n| after SFT | {s['win_rate']:.0%} | {s['avg_guesses_wins']} | {s['avg_guesses_all']} | "
      f"{s['invalid_rate']:.0%} | {s['consistent_rate']:.0%} |")
'''),
        code('''# Two example games, for the write-up
for g in records[:3]:
    print(f"\\nSecret: {g.secret.upper()}  won={g.won}")
    for guess, fb in zip(g.guesses, g.feedback):
        print(f"  {guess.upper():<8} {fb}")
print("\\nexample reply:\\n", records[0].raw_outputs[-1])
'''),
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
