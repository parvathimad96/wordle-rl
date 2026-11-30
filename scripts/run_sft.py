"""Supervised fine-tuning on solver demonstrations, then the benchmark. One GPU.

  CUDA_VISIBLE_DEVICES=0 python scripts/run_sft.py --model unsloth/Qwen3-4B-Instruct-2507

Writes to --out: sft_lora/ (adapter), sft_config.json, sft_loss.json, sft_loss.png,
sft_<model>.json (benchmark after SFT). Each stage prints a '### SFT:' line for the monitor.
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
ap.add_argument("--n-train", type=int, default=3000, help="-1 = all examples")
ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--rank", type=int, default=32)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--grad-accum", type=int, default=4)
ap.add_argument("--max-len", type=int, default=1024)
ap.add_argument("--eval-games", type=int, default=100, help="0 = skip the benchmark")
ap.add_argument("--data", default="data/sft.jsonl", help="training file, relative to the repo root")
ap.add_argument("--seed", type=int, default=3407, help="LoRA init + data order (3407 = all earlier runs)")
ap.add_argument("--out", default="/kaggle/working/results")
ap.add_argument("--max-steps", type=int, default=-1, help="for a quick smoke test")
ap.add_argument("--label", default="after SFT", help="row name in the results table, e.g. 'after SFT v2'")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


def stage(msg):
    print(f"### SFT: {msg}", flush=True)


import unsloth  # noqa: E402,F401  (before transformers)
import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from transformers import DataCollatorForSeq2Seq, Trainer, TrainerCallback, TrainingArguments  # noqa: E402
from unsloth import FastModel  # noqa: E402

from wordle_rl.evaluate import benchmark_secrets, play_games, save_results  # noqa: E402
from wordle_rl.hf_eval import _text_tokenizer, load_model, make_generate_fn  # noqa: E402
from wordle_rl.train_utils import build_sft_features, load_jsonl, render_full  # noqa: E402

t0 = time.time()
stage(f"loading {a.model}")
model, tokenizer = load_model(a.model, max_seq_length=a.max_len, for_inference=False)

stage("attaching LoRA adapters to all attention + MLP layers")
try:
    model = FastModel.get_peft_model(
        model, r=a.rank, lora_alpha=a.rank, lora_dropout=0, bias="none",
        finetune_vision_layers=False, finetune_language_layers=True,
        finetune_attention_modules=True, finetune_mlp_modules=True,
        use_gradient_checkpointing="unsloth", random_state=a.seed)
except Exception as e:  # older/other signatures
    print("  falling back to explicit target_modules:", repr(e)[:120], flush=True)
    model = FastModel.get_peft_model(
        model, r=a.rank, lora_alpha=a.rank, lora_dropout=0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=a.seed)
try:
    model.print_trainable_parameters()
except Exception:
    pass

stage("building the training set")
rows = load_jsonl(os.path.join(ROOT, a.data), limit=None if a.n_train < 0 else a.n_train)
feats = build_sft_features(tokenizer, rows, max_len=a.max_len)
lens = [len(f["input_ids"]) for f in feats]
p, ans = render_full(tokenizer, rows[0]["messages"])
print("---- end of prompt (masked out of the loss) ----\n" + p[-300:], flush=True)
print("---- answer (trained on) ----\n" + ans, flush=True)
n_trained = sum(1 for x in feats[0]["labels"] if x != -100)
print(f"{len(feats)} examples; tokens/example mean {sum(lens) / len(lens):.0f}, max {max(lens)}; "
      f"example 0 trains on {n_trained} answer tokens", flush=True)
assert 5 < n_trained < 400, "loss mask looks wrong"

tok = _text_tokenizer(tokenizer)
tok.padding_side = "right"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

total_steps = a.max_steps if a.max_steps > 0 else int(len(feats) * a.epochs / (a.batch * a.grad_accum))


class Progress(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kw):
        if logs and "loss" in logs:
            el = (time.time() - t_train) / 60
            stage(f"training step {state.global_step}/{total_steps}  loss {logs['loss']:.3f}  ({el:.0f} min)")


bf16 = torch.cuda.is_bf16_supported()
args = TrainingArguments(
    output_dir="/tmp/sft_checkpoints",
    per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.grad_accum,
    num_train_epochs=a.epochs, max_steps=a.max_steps, learning_rate=a.lr, warmup_steps=10,
    lr_scheduler_type="linear", optim="adamw_8bit", weight_decay=0.0,
    fp16=not bf16, bf16=bf16, logging_steps=10, save_strategy="no",
    report_to="none", seed=a.seed, remove_unused_columns=False,
)
trainer = Trainer(model=model, args=args, train_dataset=Dataset.from_list(feats),
                  data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100,
                                                       pad_to_multiple_of=8),
                  callbacks=[Progress()])
stage(f"training: {len(feats)} examples, ~{total_steps} steps")
t_train = time.time()
trainer.train()
train_min = round((time.time() - t_train) / 60, 1)

hist = [h for h in trainer.state.log_history if "loss" in h]
json.dump(hist, open(os.path.join(a.out, "sft_loss.json"), "w"))
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(7, 3))
    plt.plot([h["step"] for h in hist], [h["loss"] for h in hist])
    plt.xlabel("step"); plt.ylabel("training loss"); plt.title("SFT loss"); plt.grid(alpha=.3)
    plt.savefig(os.path.join(a.out, "sft_loss.png"), dpi=150, bbox_inches="tight")
except Exception as e:
    print("loss plot skipped:", e, flush=True)

stage(f"training done in {train_min} min; saving adapter")
adapter_dir = os.path.join(os.path.dirname(a.out.rstrip("/")), "sft_lora")
model.save_pretrained(adapter_dir)
tokenizer.save_pretrained(adapter_dir)
json.dump({"model": a.model, "n_train": len(feats), "epochs": a.epochs, "lr": a.lr, "lora_rank": a.rank,
           "effective_batch": a.batch * a.grad_accum, "train_minutes": train_min,
           "final_loss": hist[-1]["loss"] if hist else None, "adapter_dir": adapter_dir},
          open(os.path.join(a.out, "sft_config.json"), "w"), indent=1)

if a.eval_games <= 0:
    stage(f"all done in {(time.time() - t0) / 60:.0f} min (benchmark skipped)")
    sys.exit(0)
stage(f"benchmark after SFT: {a.eval_games} games")
FastModel.for_inference(model)
gen = make_generate_fn(model, tokenizer, batch_size=24, max_new_tokens=1024)
t1 = time.time()
records = play_games(gen, benchmark_secrets(a.eval_games))
tag = a.model.split("/")[-1]
s = save_results(os.path.join(a.out, f"sft_{tag}.json"), f"{tag} {a.label}", records,
                 {"play_s": round(time.time() - t1, 1), "max_new_tokens": 1024})
print(f"### SFT: RESULT " + json.dumps(s), flush=True)
stage(f"all done in {(time.time() - t0) / 60:.0f} min")
