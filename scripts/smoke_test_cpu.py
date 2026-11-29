"""CPU smoke test of the SFT + eval code paths with a tiny random Qwen3-architecture model."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from transformers import (PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM, Trainer, TrainingArguments,
                          DataCollatorForSeq2Seq, TrainerCallback)
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from wordle_rl.train_utils import build_sft_features, load_jsonl, render_full
from wordle_rl.hf_eval import make_generate_fn, _text_tokenizer
from wordle_rl.evaluate import play_games, summarize, benchmark_secrets

rows = load_jsonl(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "sft.jsonl"), limit=64)
# tiny byte-level BPE tokenizer trained on our own data + Qwen-style chat template
specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
tk = Tokenizer(models.BPE()); tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False); tk.decoder = decoders.ByteLevel()
texts = [m["content"] for r in rows for m in r["messages"]]
tk.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=800, special_tokens=specials,
                                                   initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>", pad_token="<|endoftext|>")
tok.chat_template = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
                     "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")

feats = build_sft_features(tok, rows, max_len=1024)
f0 = feats[0]; n_ans = sum(1 for x in f0["labels"] if x != -100)
p, a = render_full(tok, rows[0]["messages"])
assert tok.decode([t for t, l in zip(f0["input_ids"], f0["labels"]) if l != -100]) == a.replace("", ""), "mask mismatch"
print(f"features ok: {len(feats)} examples, ex0 {len(f0['input_ids'])} tokens, {n_ans} trained; answer ends with: {a[-30:]!r}")

cfg = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=2048,
                  eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, tie_word_embeddings=True)
model = Qwen3ForCausalLM(cfg)
model = get_peft_model(model, LoraConfig(r=8, lora_alpha=8, target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]))
model.print_trainable_parameters()

t = _text_tokenizer(tok); t.padding_side = "right"
class P(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kw):
        if logs and "loss" in logs: print("step", state.global_step, "loss", round(logs["loss"], 3))
args = TrainingArguments(output_dir="/tmp/sft_checkpoints", per_device_train_batch_size=4, gradient_accumulation_steps=4,
                         num_train_epochs=1, max_steps=-1, learning_rate=2e-3, warmup_steps=1, lr_scheduler_type="linear",
                         optim="adamw_torch", weight_decay=0.0, fp16=False, bf16=False, logging_steps=1,
                         save_strategy="no", report_to="none", seed=3407, remove_unused_columns=False, use_cpu=True)
tr = Trainer(model=model, args=args, train_dataset=Dataset.from_list(feats),
             data_collator=DataCollatorForSeq2Seq(t, padding=True, label_pad_token_id=-100, pad_to_multiple_of=8),
             callbacks=[P()])
tr.train()
model.save_pretrained("/tmp/smoke_lora"); tok.save_pretrained("/tmp/smoke_lora")
print("saved:", sorted(os.listdir("/tmp/smoke_lora")))

model.eval()
gen = make_generate_fn(model, tok, batch_size=3, max_new_tokens=24)
recs = play_games(gen, benchmark_secrets(4), verbose=True)
s = summarize(recs)
print("eval ran:", {k: s[k] for k in ["games", "win_rate", "invalid_rate", "turns_lost_rate"]})
print("replies per game:", [r.replies for r in recs], "turns used:", [r.turns_used for r in recs])
print("sample raw output:", repr(recs[0].raw_outputs[0][:80]))
