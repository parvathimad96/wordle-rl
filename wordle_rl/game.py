"""Core Wordle rules: feedback, consistency checks, candidate filtering.

Feedback is a tuple of 5 ints: 0 = absent (gray), 1 = present (yellow), 2 = correct (green).
Duplicate letters follow the official rules: greens are assigned first, then yellows
left to right, and only as many yellows as there are unmatched copies in the secret.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from importlib import resources

ABSENT, PRESENT, CORRECT = 0, 1, 2
WORD_LEN = 5
MAX_TURNS = 6
SOLVED = (CORRECT,) * WORD_LEN

# History = list of (guess, feedback) pairs, guesses lowercase.
History = list[tuple[str, tuple[int, ...]]]


@lru_cache(maxsize=2_000_000)
def feedback(guess: str, secret: str) -> tuple[int, ...]:
    """Return the Wordle feedback for `guess` against `secret` (both lowercase)."""
    result = [ABSENT] * WORD_LEN
    unmatched = Counter()
    for i, (g, s) in enumerate(zip(guess, secret)):
        if g == s:
            result[i] = CORRECT
        else:
            unmatched[s] += 1
    for i, g in enumerate(guess):
        if result[i] != CORRECT and unmatched[g] > 0:
            result[i] = PRESENT
            unmatched[g] -= 1
    return tuple(result)


def pattern_id(fb: tuple[int, ...]) -> int:
    """Encode feedback as an int in [0, 243) - handy for grouping."""
    n = 0
    for v in fb:
        n = n * 3 + v
    return n


def fb_to_str(fb: tuple[int, ...]) -> str:
    """Compact string form, e.g. 'G.Y..' (G = correct, Y = present, . = absent)."""
    return "".join("G" if v == CORRECT else "Y" if v == PRESENT else "." for v in fb)


def str_to_fb(s: str) -> tuple[int, ...]:
    return tuple(CORRECT if c == "G" else PRESENT if c == "Y" else ABSENT for c in s)


def is_consistent(word: str, history: History) -> bool:
    """True if `word` could still be the secret given everything seen so far."""
    return all(feedback(g, word) == fb for g, fb in history)


def filter_candidates(words: list[str], history: History) -> list[str]:
    return [w for w in words if is_consistent(w, history)]


@lru_cache(maxsize=1)
def load_words() -> tuple[list[str], list[str], frozenset[str]]:
    """(answers, allowed_guesses, allowed_set). Answers are the 2,309 NYT answer words."""
    pkg = resources.files("wordle_rl") / "data"
    answers = (pkg / "answers.txt").read_text().split()
    allowed = (pkg / "allowed.txt").read_text().split()
    return answers, allowed, frozenset(allowed)


def is_valid_word(word: str) -> bool:
    return word in load_words()[2]
