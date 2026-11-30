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


def _realistic_fake(hist: History, target: str, answers: list[str], allowed, rng: random.Random) -> str:
    """A non-word that FITS the clues, one letter away from a real candidate - the kind of word
    SFT v2 actually invented (CAPBY for C A _ _ Y, GALLE for _ A _ _ E). Falls back to a random
    near-miss of the target when no such string is found."""
    from .game import is_consistent
    cands = filter_candidates(answers, hist) if hist else []
    letters = "abcdefghijklmnopqrstuvwxyz"
    for _ in range(60):
        if not cands:
            break
        base = list(rng.choice(cands))
        i = rng.randrange(5)
        base[i] = rng.choice(letters)
        w = "".join(base)
        if w not in allowed and is_consistent(w, hist):
            return w
    return _fake_word(target, allowed, rng)


def build_sft(secrets: list[str], seed: int = 0, max_openers: int = 60, retry_frac: float = 0.1,
              realistic_fakes: bool = False, players: list | None = None) -> list[dict]:
    """retry_frac: share of examples shown right after 1-2 rejected non-words ("Not accepted: ...
    try again"), so the model has seen that message before and answers it with a real word.
    realistic_fakes: the rejected words fit the clues (v3) instead of being random near-misses (v2)."""
    rng = random.Random(seed)
    answers, _, allowed = load_words()
    players = players or [EntropySolver(), NoisySolver(0.5, seed), RandomConsistentSolver(seed)]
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
                make = ((lambda: _realistic_fake(hist, target, answers, allowed, rng)) if realistic_fakes
                        else (lambda: _fake_word(target, allowed, rng)))
                rejected = []
                for _ in range(rng.choice([1, 1, 2])):
                    w = make()
                    if w not in rejected:
                        rejected.append(w)
            msgs = build_messages(hist, rejected_now=rejected) + [
                {"role": "assistant", "content": format_answer(teacher_notes(hist, cands, target), target)}
            ]
            rows.append({"messages": msgs, "secret": secret, "turn": len(hist) + 1,
                         "retry": len(rejected)})
    rng.shuffle(rows)
    return rows


def build_drill(words: list[str], seed: int = 2, per_word: int = 2, max_candidates: int = 15,
                retry_frac: float = 0.15, max_tries: int = 80) -> list[dict]:
    """Vocabulary drill in game format: late-game positions with a NARROW pattern, where the answer
    is a real word that fits. Every drill word is the target `per_word` times (balanced across the
    vocabulary), unlike game data where targets are the solver's favourite words.
    Histories are 1-3 random answer-word guesses against the target, kept only when 1..max_candidates
    answer words still fit (the situation where SFT v2 invents words)."""
    rng = random.Random(seed)
    answers, _, allowed = load_words()
    rows = []
    for target in words:
        made = 0
        for _ in range(max_tries):
            if made >= per_word:
                break
            hist: History = []
            for g in rng.sample(answers, rng.choice([1, 2, 2, 3, 3])):
                if g == target:
                    continue
                hist.append((g, feedback(g, target)))
            if not hist:
                continue
            cands = filter_candidates(answers, hist)
            if not (1 <= len(cands) <= max_candidates) or target not in cands:
                continue
            rejected = []
            if rng.random() < retry_frac:
                rejected = [_realistic_fake(hist, target, answers, allowed, rng)]
            msgs = build_messages(hist, rejected_now=rejected) + [
                {"role": "assistant", "content": format_answer(teacher_notes(hist, cands, target), target)}
            ]
            rows.append({"messages": msgs, "secret": target, "turn": len(hist) + 1,
                         "retry": len(rejected), "drill": True, "n_candidates": len(cands)})
            made += 1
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
