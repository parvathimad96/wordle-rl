"""Classical (non-LLM) Wordle players.

They serve two purposes:
1. Reference rows in the benchmark table (what "good" looks like).
2. The teacher that generates SFT demonstrations.

Both play "consistent-only" Wordle: every guess is a word that could still be the
answer. That is the style we want the LLM to learn, because the model can check it.
"""
from __future__ import annotations

import math
import random
from collections import Counter

from .game import History, feedback, filter_candidates, load_words, pattern_id

# Best consistent opener by partition entropy over the 2,309 answers
# (computed by scripts/run_reference_solvers.py; cached here to save ~30 s).
OPENER = "raise"


def partition_entropy(guess: str, candidates: list[str]) -> float:
    """Bits of information the guess is expected to reveal, if every candidate is equally likely."""
    n = len(candidates)
    if n <= 1:
        return 0.0
    counts = Counter(pattern_id(feedback(guess, c)) for c in candidates)
    return -sum((k / n) * math.log2(k / n) for k in counts.values())


def info_score(guess: str, candidates: list[str]) -> float:
    """Expected information as a fraction of what is left to learn, in [0, 1]."""
    n = len(candidates)
    if n <= 1:
        return 1.0 if candidates and guess == candidates[0] else 0.0
    return min(1.0, partition_entropy(guess, candidates) / math.log2(n))


def best_entropy_guess(candidates: list[str], history: History) -> str:
    if not history:
        return OPENER
    if len(candidates) <= 2:
        return candidates[0]
    # Tie-break toward guesses that are themselves likely (all equal here) then alphabetical.
    return max(candidates, key=lambda g: (round(partition_entropy(g, candidates), 9), -ord(g[0])))


class EntropySolver:
    """Greedy max-information player restricted to words that could be the answer."""
    name = "entropy (consistent words only)"

    def next_guess(self, history: History, candidates: list[str]) -> str:
        return best_entropy_guess(candidates, history)


class RandomConsistentSolver:
    """Picks a random word that fits all feedback. A 'careful but strategy-free' player."""
    name = "random consistent word"

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def next_guess(self, history: History, candidates: list[str]) -> str:
        return self.rng.choice(candidates)


class NoisySolver:
    """Entropy solver that sometimes plays a random consistent word (for diverse RL states)."""
    name = "noisy entropy"

    def __init__(self, epsilon: float = 0.4, seed: int = 0):
        self.eps = epsilon
        self.rng = random.Random(seed)

    def next_guess(self, history: History, candidates: list[str]) -> str:
        if not history:
            return self.rng.choice(["raise", "slate", "crane", "arise", "stare", "audio", "trace", "irate"])
        if self.rng.random() < self.eps:
            return self.rng.choice(candidates)
        return best_entropy_guess(candidates, history)


def play_solver(solver, secret: str, max_turns: int = 6) -> History:
    answers, _, _ = load_words()
    history: History = []
    candidates = list(answers)
    for _ in range(max_turns):
        guess = solver.next_guess(history, candidates)
        fb = feedback(guess, secret)
        history.append((guess, fb))
        if guess == secret:
            break
        candidates = filter_candidates(candidates, [(guess, fb)])
    return history
