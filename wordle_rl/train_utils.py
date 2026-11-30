"""SFT helpers used by notebooks/02_sft.ipynb.

We tokenize the data ourselves so the loss mask is explicit and works the same for every
model family (Qwen, Gemma): the prompt tokens get label -100 (ignored), and the model is
trained only on the assistant answer (<notes>...</notes><guess>WORD</guess> + end-of-turn).
"""
from __future__ import annotations

import json

from .hf_eval import _is_processor, _text_tokenizer, render_prompt


def render_full(tokenizer, messages: list[dict]) -> tuple[str, str]:
    """(prompt_text, answer_text) for a conversation whose last message is the assistant's.

    The answer text is whatever the chat template appends after the generation prompt,
    which includes the model's end-of-turn token, so the model learns to stop.
    """
    prompt = render_prompt(tokenizer, messages[:-1])
    msgs = messages
    if _is_processor(tokenizer):
        msgs = [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in messages]
    try:
        full = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False,
                                             enable_thinking=False)
    except Exception:
        sys_txt = messages[0]["content"]
        merged = [{"role": "user", "content": sys_txt + "\n\n" + messages[1]["content"]}] + messages[2:]
        if _is_processor(tokenizer):
            merged = [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in merged]
        full = tokenizer.apply_chat_template(merged, tokenize=False, add_generation_prompt=False,
                                             enable_thinking=False)
    if not full.startswith(prompt):
        # Some templates add an empty thinking block or similar on generation; fall back to
        # locating the answer text itself.
        answer = messages[-1]["content"]
        cut = full.rfind(answer)
        if cut < 0:
            raise ValueError("Could not align prompt and answer in the chat template output")
        return full[:cut], full[cut:]
    return prompt, full[len(prompt):]


def build_sft_features(tokenizer, rows: list[dict], max_len: int = 1024) -> list[dict]:
    tok = _text_tokenizer(tokenizer)
    feats, skipped = [], 0
    for r in rows:
        prompt, answer = render_full(tokenizer, r["messages"])
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(answer, add_special_tokens=False)["input_ids"]
        ids = p_ids + a_ids
        if len(ids) > max_len:
            skipped += 1
            continue
        feats.append({"input_ids": ids, "attention_mask": [1] * len(ids),
                      "labels": [-100] * len(p_ids) + a_ids})
    if skipped:
        print(f"skipped {skipped} examples longer than {max_len} tokens")
    return feats


def load_jsonl(path: str, limit: int | None = None) -> list[dict]:
    import gzip
    rows = []
    with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as f:
        for line in f:
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows
