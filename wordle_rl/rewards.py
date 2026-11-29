"""GRPO reward functions.

Each function follows TRL's signature: (prompts, completions, **dataset_columns) -> list[float].
Our GRPO dataset has two extra columns that TRL passes through as keyword lists:
  secret  - the hidden word for that state
  history - JSON list of [guess, feedback_string] pairs already played

Rewards are deliberately split into separate functions so TRL logs each one; that is how
you spot reward hacking (e.g. format reward climbing while win reward stays flat).

Scale (per completion):
  format       +0.5 ok     / -1.0 no parseable <guess>
  valid_word   +0.5 word   / -1.0 not in the allowed list        (0 if no guess)
  consistent   +1.0 fits   / -1.0 contradicts earlier feedback   (0 if invalid)
  information  0 .. +1.5   expected share of remaining uncertainty removed
  win          +2.0 if the guess is the secret
"""
from __future__ import annotations

import json
from functools import lru_cache

from .game import filter_candidates, is_consistent, is_valid_word, load_words, str_to_fb
from .prompts import parse_guess
from .solvers import info_score


def _text(completion) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion and isinstance(completion[0], dict):
        return completion[0].get("content", "")
    return str(completion)


@lru_cache(maxsize=50_000)
def _state(history_json: str):
    hist = [(g, str_to_fb(f)) for g, f in json.loads(history_json)]
    cands = filter_candidates(load_words()[0], hist)
    return hist, tuple(cands)


def format_reward(prompts, completions, **kw) -> list[float]:
    return [0.5 if parse_guess(_text(c)) else -1.0 for c in completions]


def valid_word_reward(prompts, completions, **kw) -> list[float]:
    out = []
    for c in completions:
        g = parse_guess(_text(c))
        out.append(0.0 if g is None else (0.5 if is_valid_word(g) else -1.0))
    return out


def consistency_reward(prompts, completions, history, **kw) -> list[float]:
    out = []
    for c, h in zip(completions, history):
        g = parse_guess(_text(c))
        if g is None or not is_valid_word(g):
            out.append(0.0)
            continue
        hist, _ = _state(h)
        out.append(1.0 if is_consistent(g, hist) else -1.0)
    return out


def information_reward(prompts, completions, history, **kw) -> list[float]:
    out = []
    for c, h in zip(completions, history):
        g = parse_guess(_text(c))
        if g is None or not is_valid_word(g):
            out.append(0.0)
            continue
        _, cands = _state(h)
        out.append(1.5 * info_score(g, list(cands)))
    return out


def win_reward(prompts, completions, secret, **kw) -> list[float]:
    return [2.0 if parse_guess(_text(c)) == s else 0.0 for c, s in zip(completions, secret)]


ALL_REWARDS = [format_reward, valid_word_reward, consistency_reward, information_reward, win_reward]
