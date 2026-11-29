"""How a game state is shown to the model, and how its answer is parsed.

The model sees the raw guess/feedback history only. It is NOT given a summary of
what it has learned: tracking the constraints is part of the skill being trained.
"""
from __future__ import annotations

import re

from .game import ABSENT, CORRECT, MAX_TURNS, PRESENT, History

SYSTEM_PROMPT = """You are playing Wordle. Find the secret 5-letter English word in at most 6 guesses.

After each guess you get feedback for every letter, by position (1st to 5th):
- correct: the letter is in the secret word, in this position
- present: the letter is in the secret word, but in a different position
- absent: the letter is not in the secret word (if you used a letter twice and the word has it once, the extra copy is marked absent)

Rules:
- Every guess must be a real 5-letter English word. If it is not, you will be asked to try again.
- Use all the feedback so far: your guess should be a word that could still be the secret.

Reply in exactly this format:
<notes>
Brief notes: what you know so far and which words still fit.
</notes>
<guess>WORD</guess>"""

_LABEL = {CORRECT: "correct", PRESENT: "present", ABSENT: "absent"}
_ORD = ["1st", "2nd", "3rd", "4th", "5th"]
GUESS_RE = re.compile(r"<guess>\s*([A-Za-z]+)\s*</guess>", re.IGNORECASE)


def _describe_rejection(w: str) -> str:
    if w.startswith("("):
        return "no answer in <guess>WORD</guess> format"
    return f"{w.upper()} is not a valid 5-letter word"


def render_history(history: History, lost: list[str] | None = None,
                   rejected_now: list[str] | None = None) -> str:
    """User-turn text for the current state.

    history      - valid guesses with feedback, positions spelled out
    lost         - turns used up after too many rejected replies in a row
    rejected_now - replies rejected during the current turn (these did not use a turn)
    """
    lost, rejected_now = lost or [], rejected_now or []
    turn = len(history) + len(lost) + 1
    lines = []
    if not history and not lost:
        lines.append("No guesses yet.")
    else:
        lines.append("Your guesses so far:")
        for i, (g, fb) in enumerate(history, 1):
            parts = ", ".join(f"{o} {c.upper()} {_LABEL[v]}" for o, c, v in zip(_ORD, g, fb))
            lines.append(f"{i}. {g.upper()}: {parts}")
        for w in lost:
            lines.append(f"- a turn was used up: replies kept being rejected ({_describe_rejection(w)})")
    for w in rejected_now:
        lines.append(f"\nNot accepted: {_describe_rejection(w)}. This did not use up a turn; try again.")
    lines.append(f"\nThis is guess {turn} of {MAX_TURNS}. Make your next guess.")
    return "\n".join(lines)


def build_messages(history: History, lost: list[str] | None = None,
                   rejected_now: list[str] | None = None) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": render_history(history, lost, rejected_now)},
    ]


def parse_guess(text: str) -> str | None:
    """Return the lowercase 5-letter guess, or None if the format is wrong."""
    matches = GUESS_RE.findall(text or "")
    if len(matches) != 1:
        return None
    word = matches[0].lower()
    return word if len(word) == 5 else None


# ---------------------------------------------------------------------------
# Teacher notes for SFT targets: a short, *true* summary of the constraints.
# ---------------------------------------------------------------------------
def summarize_constraints(history: History) -> dict:
    """Everything the feedback so far proves about the secret, letter by letter.

    greens     - letter fixed at each position ('_' if unknown)
    min_count  - each letter is in the word at least this many times
    exact      - letters whose exact count is known (a guess showed an extra copy as absent)
    not_at     - positions where a letter is known NOT to be
    misplaced  - letters still to place: {letter: (copies still to place, positions ruled out)}
    absent     - letters not in the word at all
    """
    greens = ["_"] * 5
    min_count: dict[str, int] = {}
    exact: dict[str, int] = {}
    not_at: dict[str, set[int]] = {}
    for g, fb in history:
        hits: dict[str, int] = {}
        for c, v in zip(g, fb):
            if v in (CORRECT, PRESENT):
                hits[c] = hits.get(c, 0) + 1
        for i, (c, v) in enumerate(zip(g, fb)):
            if v == CORRECT:
                greens[i] = c
            else:  # yellow and grey both mean "not in this position"
                not_at.setdefault(c, set()).add(i)
            min_count[c] = max(min_count.get(c, 0), hits.get(c, 0))
            if v == ABSENT:  # this guess had more copies than the word: count is exact
                exact[c] = hits.get(c, 0)
    absent = sorted(c for c, n in exact.items() if n == 0)
    misplaced = {}
    for c, n in sorted(min_count.items()):
        extra = n - greens.count(c)
        if extra > 0:
            misplaced[c] = (extra, sorted(p for p in not_at.get(c, ()) if greens[p] != c))
    no_extra = sorted(c for c, n in exact.items() if n > 0)
    return {"greens": greens, "min_count": min_count, "exact": exact, "not_at": not_at,
            "misplaced": misplaced, "absent": absent, "no_extra": no_extra}


def _misplaced_phrase(c: str, extra: int, n_green: int, ruled_out: list[int]) -> str:
    ordinal = ["1st", "2nd", "3rd", "4th", "5th"]
    copy = ["a second", "a third", "a fourth"]
    if n_green == 0:
        who = c.upper() if extra == 1 else f"{c.upper()} ({extra} copies)"
    else:
        who = f"{copy[n_green - 1] if n_green - 1 < len(copy) else 'another'} {c.upper()}"
        if extra > 1:
            who += f" (and {extra - 1} more)"
    if ruled_out:
        return f"{who} (not {', '.join(ordinal[i] for i in ruled_out)})"
    return who


def teacher_notes(history: History, candidates: list[str] | None = None, guess: str | None = None) -> str:
    """Short, TRUE bookkeeping of the clues so far. Deliberately no list of candidate words:
    the model cannot search the dictionary in its head, and asking it to list words taught it
    to invent them (SFT v1). `candidates` and `guess` are accepted for backward compatibility."""
    if not history:
        return ("No feedback yet. Open with a common word that tests frequent letters "
                "in different positions.")
    s = summarize_constraints(history)
    lines = [f"Known positions: {' '.join(c.upper() for c in s['greens'])}"]
    if s["misplaced"]:
        mis = "; ".join(_misplaced_phrase(c, extra, s["greens"].count(c), ruled_out)
                        for c, (extra, ruled_out) in s["misplaced"].items())
        lines.append(f"In the word, position unknown: {mis}")
    if s["absent"]:
        lines.append(f"Not in the word: {' '.join(c.upper() for c in s['absent'])}")
    if s["no_extra"]:
        times = {1: "once", 2: "twice", 3: "three times"}
        lines.append("Exact letter counts: " + ", ".join(
            f"{c.upper()} {times.get(s['exact'][c], str(s['exact'][c]) + ' times')}" for c in s["no_extra"]))
    return "\n".join(lines)


def format_answer(notes: str, guess: str) -> str:
    return f"<notes>\n{notes}\n</notes>\n<guess>{guess.upper()}</guess>"
