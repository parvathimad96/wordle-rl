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
    greens = ["_"] * 5
    present: dict[str, set[int]] = {}
    absent: set[str] = set()
    confirmed: set[str] = set()
    for g, fb in history:
        for i, (c, v) in enumerate(zip(g, fb)):
            if v == CORRECT:
                greens[i] = c
                confirmed.add(c)
            elif v == PRESENT:
                present.setdefault(c, set()).add(i)
                confirmed.add(c)
    for g, fb in history:
        for c, v in zip(g, fb):
            if v == ABSENT and c not in confirmed:
                absent.add(c)
    # a letter shown yellow that later turned green is no longer "misplaced"
    misplaced = {c: pos for c, pos in present.items() if c not in greens}
    return {"greens": greens, "misplaced": misplaced, "absent": sorted(absent)}


def teacher_notes(history: History, candidates: list[str], guess: str, max_examples: int = 5) -> str:
    if not history:
        return ("No feedback yet. Open with a common word that tests frequent letters "
                "in different positions.")
    s = summarize_constraints(history)
    ordinal = ["1st", "2nd", "3rd", "4th", "5th"]
    lines = [f"Known positions: {' '.join(c.upper() for c in s['greens'])}"]
    if s["misplaced"]:
        mis = "; ".join(
            f"{c.upper()} (not {', '.join(ordinal[i] for i in sorted(pos))})"
            for c, pos in sorted(s["misplaced"].items())
        )
        lines.append(f"In the word, position unknown: {mis}")
    if s["absent"]:
        lines.append(f"Not in the word: {' '.join(c.upper() for c in s['absent'])}")
    examples = [guess] + [w for w in candidates if w != guess][: max_examples - 1]
    if len(candidates) == 1:
        lines.append(f"Only one word fits: {guess.upper()}.")
    else:
        lines.append(f"Words that still fit include: {', '.join(w.upper() for w in examples)}.")
        lines.append(f"{guess.upper()} fits and best splits the remaining options.")
    return "\n".join(lines)


def format_answer(notes: str, guess: str) -> str:
    return f"<notes>\n{notes}\n</notes>\n<guess>{guess.upper()}</guess>"
