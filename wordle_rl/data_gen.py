"""Build the SFT and GRPO datasets from simulated games on TRAIN secrets only.

SFT example  = (state, teacher answer). The teacher answer is the entropy solver's guess
               plus short, true notes summarising the constraints.
GRPO example = (state, secret). No answer is given; the reward functions judge
               whatever the model writes.

States come from a mix of players (optimal-ish, noisy, random) so the model sees
messy histories too, not only the teacher's tidy ones.
"""
from __future__ import annotations

import json
import random

from .game import History, feedback, fb_to_str, filter_candidates, load_words
from .prompts import build_messages, format_answer, teacher_notes
from .solvers import EntropySolver, NoisySolver, RandomConsistentSolver, best_entropy_guess


def _states_from_game(player, secret: str) -> list[tuple[History, list[str]]]:
    """All (history, candidates) states a player passes through before solving."""
    answers = load_words()[0]
    hist: History = []
    cands = list(answers)
    states = []
    for _ in range(6):
        states.append((list(hist), list(cands)))
        g = player.next_guess(hist, cands)
        fb = feedback(g, secret)
        hist.append((g, fb))
        if g == secret:
            break
        cands = filter_candidates(cands, [(g, fb)])
    return states


def _hist_json(hist: History) -> str:
    return json.dumps([[g, fb_to_str(fb)] for g, fb in hist])


def _fake_word(word: str, allowed: set[str], rng: random.Random) -> str:
    """A word-shaped non-word near `word` (like the ones SFT v1 invented: FEWEN, FEWLY)."""
    letters = "abcdefghijklmnopqrstuvwxyz"
    while True:
        w = list(word)
        for i in rng.sample(range(5), rng.choice([1, 2])):
            w[i] = rng.choice(letters)
        w = "".join(w)
        if w not in allowed:
            return w


def build_sft(secrets: list[str], seed: int = 0, max_openers: int = 60, retry_frac: float = 0.1) -> list[dict]:
    """retry_frac: share of examples shown right after 1-2 rejected non-words ("Not accepted: ...
    try again"), so the model has seen that message before and answers it with a real word."""
    rng = random.Random(seed)
    allowed = load_words()[2]
    players = [EntropySolver(), NoisySolver(0.5, seed), RandomConsistentSolver(seed)]
    rows, openers = [], 0
    for i, secret in enumerate(secrets):
        player = players[i % len(players)]
        for hist, cands in _states_from_game(player, secret):
            if not hist:
                if openers >= max_openers:
                    continue
                openers += 1
            target = best_entropy_guess(cands, hist)  # teacher label, whatever the player did
            rejected = []
            if rng.random() < retry_frac:
                rejected = [_fake_word(target, allowed, rng) for _ in range(rng.choice([1, 1, 2]))]
            msgs = build_messages(hist, rejected_now=rejected) + [
                {"role": "assistant", "content": format_answer(teacher_notes(hist, cands, target), target)}
            ]
            rows.append({"messages": msgs, "secret": secret, "turn": len(hist) + 1,
                         "retry": len(rejected)})
    rng.shuffle(rows)
    return rows


def build_grpo(secrets: list[str], seed: int = 1, per_secret: int = 2, max_openers: int = 40) -> list[dict]:
    rng = random.Random(seed)
    players = [NoisySolver(0.6, seed), RandomConsistentSolver(seed + 1)]
    rows, openers = [], 0
    for i, secret in enumerate(secrets):
        states = _states_from_game(players[i % 2], secret)
        later = [s for s in states if s[0]]
        picks = rng.sample(later, min(per_secret, len(later)))
        if openers < max_openers:
            picks.append(states[0])
            openers += 1
        for hist, cands in picks:
            rows.append({
                "prompt": build_messages(hist),
                "secret": secret,
                "history": _hist_json(hist),
                "turn": len(hist) + 1,
                "n_candidates": len(cands),
            })
    rng.shuffle(rows)
    return rows


def write_jsonl(path: str, rows: list[dict]) -> None:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
