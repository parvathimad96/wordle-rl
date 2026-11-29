"""GPU helpers for the GRPO stage (Unsloth + vLLM, following Unsloth's tested Qwen3 GRPO recipe on T4).

Key detail: the SFT adapter was trained with lora_alpha == rank (32). The GRPO LoRA must use the
same rank and alpha, otherwise the loaded SFT weights would be applied at the wrong strength.
"""
from __future__ import annotations

import glob
import os

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def find_sft_adapter(search_root: str = "/kaggle/input") -> str:
    """Locate sft_lora/ inside an attached notebook output (Kaggle mounts inputs under /kaggle/input)."""
    hits = sorted(glob.glob(os.path.join(search_root, "**", "adapter_model.safetensors"), recursive=True))
    hits = [h for h in hits if "sft_lora" in h] or hits
    hits = [h for h in hits if "ablation" not in h] or hits  # notebook 04 also saves a 1-epoch ablation
    if not hits:
        raise FileNotFoundError(f"No adapter_model.safetensors under {search_root}. Attach the overnight "
                                f"SFT notebook's output via Add Input -> Your Work -> Notebooks.")
    return os.path.dirname(hits[0])


def load_policy(model_name: str, rank: int = 32, max_seq_length: int = 1024, gpu_mem: float = 0.9):
    from unsloth import FastLanguageModel
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name, max_seq_length=max_seq_length, load_in_4bit=False,
        fast_inference=True, max_lora_rank=rank, gpu_memory_utilization=gpu_mem,
    )
    model = FastLanguageModel.get_peft_model(
        model, r=rank, target_modules=TARGETS, lora_alpha=rank,  # alpha == rank, as in SFT
        use_gradient_checkpointing="unsloth", random_state=3407,
    )
    return model, tokenizer


def attach_sft_weights(model, sft_dir: str) -> int:
    """Copy the SFT LoRA weights into the freshly created LoRA. Returns the number of tensors loaded."""
    import json

    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    cfg = json.load(open(os.path.join(sft_dir, "adapter_config.json")))
    print(f"SFT adapter config: r={cfg.get('r')} alpha={cfg.get('lora_alpha')} "
          f"targets={sorted(cfg.get('target_modules') or [])}", flush=True)
    sd = load_file(os.path.join(sft_dir, "adapter_model.safetensors"))
    res = set_peft_model_state_dict(model, sd)
    unexpected = list(getattr(res, "unexpected_keys", []) or [])
    lora_missing = [k for k in (getattr(res, "missing_keys", []) or []) if "lora_" in k]
    print(f"loaded {len(sd)} SFT tensors; unexpected={len(unexpected)} missing_lora={len(lora_missing)}", flush=True)
    if unexpected or lora_missing:
        print("  e.g.", (unexpected or lora_missing)[:3], flush=True)
        raise RuntimeError("SFT adapter did not line up with the GRPO LoRA - stopping rather than "
                           "training from the wrong starting point")
    return len(sd)


def make_vllm_generate_fn(model, tokenizer, lora_request, max_new_tokens: int = 1024):
    """Benchmark generation through vLLM: greedy, stops at </guess>. Much faster than HF generate."""
    from vllm import SamplingParams

    from .hf_eval import render_prompt
    sp = SamplingParams(temperature=0.0, max_tokens=max_new_tokens, stop=["</guess>"],
                        include_stop_str_in_output=True)

    def fn(batch_messages):
        prompts = [render_prompt(tokenizer, m) for m in batch_messages]
        outs = model.fast_generate(prompts, sampling_params=sp, lora_request=lora_request)
        return [o.outputs[0].text for o in outs]

    return fn
