"""GRPO on single game positions, starting from the SFT adapter. One GPU. Then the benchmark.

  CUDA_VISIBLE_DEVICES=0 python scripts/run_grpo.py --sft-adapter /kaggle/input/.../sft_lora

Stages print '### GRPO:' lines for the notebook monitor. Saves a LoRA checkpoint every
--save-every steps, so a crash late in training still leaves a usable adapter.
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
ap.add_argument("--sft-adapter", default=None, help="directory with adapter_model.safetensors (auto-found if omitted)")
ap.add_argument("--rank", type=int, default=32)
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--num-generations", type=int, default=4)
ap.add_argument("--lr", type=float, default=5e-6)
ap.add_argument("--max-completion", type=int, default=256)
ap.add_argument("--save-every", type=int, default=50)
ap.add_argument("--check-games", type=int, default=30, help="quick benchmark before training (sanity check)")
ap.add_argument("--eval-games", type=int, default=500)
ap.add_argument("--out", default="/kaggle/working/results")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
WORK = os.path.dirname(a.out.rstrip("/"))


def stage(msg):
    print(f"### GRPO: {msg}", flush=True)


os.environ.setdefault("UNSLOTH_VLLM_STANDBY", "1")
import unsloth  # noqa: E402,F401
from datasets import Dataset  # noqa: E402
from transformers import TrainerCallback  # noqa: E402
from trl import GRPOConfig, GRPOTrainer  # noqa: E402
from vllm import SamplingParams  # noqa: E402

from wordle_rl.evaluate import benchmark_secrets, play_games, save_results, summarize  # noqa: E402
from wordle_rl.grpo_utils import attach_sft_weights, find_sft_adapter, load_policy, make_vllm_generate_fn  # noqa: E402
from wordle_rl.rewards import ALL_REWARDS  # noqa: E402
from wordle_rl.train_utils import load_jsonl  # noqa: E402

t0 = time.time()
sft_dir = a.sft_adapter or find_sft_adapter()
stage(f"loading {a.model} (+vLLM); SFT adapter: {sft_dir}")
model, tokenizer = load_policy(a.model, rank=a.rank)
attach_sft_weights(model, sft_dir)

tag = a.model.split("/")[-1]
start_dir = os.path.join(WORK, "grpo_start_lora")
model.save_lora(start_dir)
stage(f"sanity check: SFT starting point on {a.check_games} games (should match the SFT run)")
recs = play_games(make_vllm_generate_fn(model, tokenizer, model.load_lora(start_dir)),
                  benchmark_secrets(a.check_games), verbose=False)
chk = summarize(recs)
stage(f"start check: win {chk['win_rate']:.0%}, avg guesses {chk['avg_guesses_wins']}, "
      f"rejected {chk['invalid_rate']:.0%}, fits feedback {chk['consistent_rate']:.0%}")

rows = load_jsonl(os.path.join(ROOT, "data", "grpo_states.jsonl"))
ds = Dataset.from_list([{"prompt": r["prompt"], "secret": r["secret"], "history": r["history"]} for r in rows])
def _n_tokens(msgs):
    ids = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    if hasattr(ids, "keys"):  # some versions return a BatchEncoding
        ids = ids["input_ids"]
    return len(ids)


prompt_lens = [_n_tokens(r["prompt"]) for r in rows[:400]]
max_prompt = max(prompt_lens) + 16
stage(f"{len(ds)} training positions; longest prompt ~{max(prompt_lens)} tokens")

steps_seen = {"t": time.time()}


class Progress(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kw):
        if not logs or state.global_step % 5:
            return
        parts = [f"step {state.global_step}/{a.steps}"]
        for k, v in logs.items():
            if k == "reward" or (k.startswith("rewards/") and k.endswith("/mean")) or k in ("kl", "completion_length"):
                name = k.replace("rewards/", "").replace("/mean", "").replace("_reward", "")
                parts.append(f"{name} {v:.2f}" if isinstance(v, float) else f"{name} {v}")
        parts.append(f"({(time.time() - t_train) / 60:.0f} min)")
        stage("  ".join(parts))

    def on_save(self, args, state, control, **kw):
        d = os.path.join(WORK, f"grpo_lora_step{state.global_step}")
        model.save_lora(d)
        stage(f"checkpoint saved: {d}")


cfg = GRPOConfig(
    vllm_sampling_params=SamplingParams(min_p=0.1, top_p=1.0, top_k=-1, seed=3407,
                                        stop=[tokenizer.eos_token], include_stop_str_in_output=True),
    temperature=1.0, learning_rate=a.lr, weight_decay=0.001, warmup_ratio=0.1,
    lr_scheduler_type="linear", optim="adamw_8bit", logging_steps=1,
    per_device_train_batch_size=1, gradient_accumulation_steps=1,
    num_generations=a.num_generations, max_prompt_length=max_prompt,
    max_completion_length=a.max_completion, max_steps=a.steps, save_steps=a.save_every,
    report_to="none", output_dir="/tmp/grpo_outputs",
)
trainer = GRPOTrainer(model=model, processing_class=tokenizer, reward_funcs=ALL_REWARDS,
                      args=cfg, train_dataset=ds, callbacks=[Progress()])
stage(f"training {a.steps} steps x {a.num_generations} attempts per position")
t_train = time.time()
trainer.train()
train_min = round((time.time() - t_train) / 60, 1)

final_dir = os.path.join(WORK, "grpo_lora")
model.save_lora(final_dir)
logs = [h for h in trainer.state.log_history if "reward" in h]
json.dump(logs, open(os.path.join(a.out, "grpo_log.json"), "w"))
json.dump({"model": a.model, "sft_adapter": sft_dir, "steps": a.steps, "num_generations": a.num_generations,
           "lr": a.lr, "rank": a.rank, "lora_alpha": a.rank, "max_completion": a.max_completion,
           "train_minutes": train_min, "start_check": chk},
          open(os.path.join(a.out, "grpo_config.json"), "w"), indent=1)
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(7, 3))
    plt.plot([h["step"] for h in logs], [h["reward"] for h in logs], alpha=.3, label="per step")
    w = 20
    sm = [sum(h["reward"] for h in logs[max(0, i - w):i + 1]) / len(logs[max(0, i - w):i + 1]) for i in range(len(logs))]
    plt.plot([h["step"] for h in logs], sm, label=f"{w}-step average")
    plt.xlabel("step"); plt.ylabel("total reward"); plt.title("GRPO reward"); plt.legend(); plt.grid(alpha=.3)
    plt.savefig(os.path.join(a.out, "grpo_reward.png"), dpi=150, bbox_inches="tight")
except Exception as e:
    print("reward plot skipped:", e, flush=True)

stage(f"training done in {train_min} min; benchmark after GRPO on {a.eval_games} games")
t1 = time.time()
recs = play_games(make_vllm_generate_fn(model, tokenizer, model.load_lora(final_dir)),
                  benchmark_secrets(a.eval_games))
s = save_results(os.path.join(a.out, f"grpo_{tag}.json"), f"{tag} after SFT+GRPO", recs,
                 {"play_s": round(time.time() - t1, 1), "max_new_tokens": 1024})
print("### GRPO: RESULT " + json.dumps(s), flush=True)
stage(f"all done in {(time.time() - t0) / 60:.0f} min")
