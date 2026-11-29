"""GPU helpers: turn a Hugging Face / Unsloth model into a `generate_fn` for the benchmark.

Used by the Kaggle notebooks. Not imported by the CPU-only code, so the rest of the
package works without torch.

Decoding is greedy (no sampling) so a model's score is repeatable and models are
compared on equal terms. All models run in non-thinking mode: the answer format asks
for short notes, and long hidden reasoning would cost minutes per guess on a T4.
"""
from __future__ import annotations

import gc
import time


def _text_tokenizer(tok):
    """Processors (multimodal models) wrap a text tokenizer; plain tokenizers are their own."""
    return getattr(tok, "tokenizer", tok)


def _is_processor(tok) -> bool:
    return hasattr(tok, "image_processor") or (hasattr(tok, "tokenizer") and tok is not getattr(tok, "tokenizer"))


def render_prompt(tokenizer, messages: list[dict]) -> str:
    """Chat-template a conversation into the exact prompt text, ready for generation."""
    msgs = messages
    if _is_processor(tokenizer):
        msgs = [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in messages]
    kwargs = dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
    try:
        return tokenizer.apply_chat_template(msgs, **kwargs)
    except Exception:
        # Some templates reject a separate system turn: fold it into the user turn.
        sys_txt, rest = messages[0]["content"], messages[1:]
        merged = [{"role": "user", "content": sys_txt + "\n\n" + rest[0]["content"]}] + rest[1:]
        if _is_processor(tokenizer):
            merged = [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in merged]
        return tokenizer.apply_chat_template(merged, **kwargs)


def make_generate_fn(model, tokenizer, batch_size: int = 24, max_new_tokens: int = 1024,
                     stop_at_guess: bool = True):
    """Batched greedy generation. Halves the batch automatically on out-of-memory.

    Each reply stops as soon as it writes </guess>, so a batch only waits for replies
    that are genuinely long, not for text after the answer."""
    import torch
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()  # silences the harmless max_length/max_new_tokens warning
    tok = _text_tokenizer(tokenizer)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    state = {"bs": batch_size, "stop": stop_at_guess}

    def generate_fn(batch_messages: list[list[dict]]) -> list[str]:
        prompts = [render_prompt(tokenizer, m) for m in batch_messages]
        outs: list[str] = []
        i = 0
        while i < len(prompts):
            chunk = prompts[i:i + state["bs"]]
            enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            kw = dict(max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
            if state["stop"]:
                kw.update(stop_strings=["</guess>"], tokenizer=tok)
            try:
                with torch.no_grad():
                    gen = model.generate(**enc, **kw)
            except (TypeError, ValueError) as e:
                if state["stop"]:
                    print(f"  stop_strings not supported here ({str(e)[:80]}); generating without it")
                    state["stop"] = False
                    continue
                raise
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if state["bs"] == 1:
                    raise
                state["bs"] = max(1, state["bs"] // 2)
                print(f"  OOM: batch size -> {state['bs']}")
                continue
            new_tokens = gen[:, enc["input_ids"].shape[1]:]
            outs.extend(tok.batch_decode(new_tokens, skip_special_tokens=True))
            i += len(chunk)
        return outs

    return generate_fn


def load_model(model_name: str, max_seq_length: int = 2048, load_in_4bit: bool = False,
               for_inference: bool = True):
    """Load any supported model (Qwen3, Qwen3.5, Gemma 4) through Unsloth's generic loader.
    Pass for_inference=False when the model is about to be trained."""
    from unsloth import FastModel

    model, tokenizer = FastModel.from_pretrained(
        model_name=model_name, max_seq_length=max_seq_length,
        load_in_4bit=load_in_4bit, dtype=None, full_finetuning=False,
    )
    if for_inference:
        try:
            FastModel.for_inference(model)
        except Exception:
            pass
    return model, tokenizer


def clear_gpu() -> None:
    """Call after `del model, tokenizer` to hand GPU memory back before the next model."""
    import torch
    gc.collect()
    torch.cuda.empty_cache()


class Timer:
    def __enter__(self):
        self.t = time.time()
        return self

    def __exit__(self, *a):
        self.seconds = round(time.time() - self.t, 1)
