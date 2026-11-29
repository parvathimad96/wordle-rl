"""The benchmark: play full 6-turn games and report win rate and guesses.

Games run in lockstep: every turn, all unfinished games are sent to the model as one
batch. That makes LLM evaluation ~6 batched generation calls instead of thousands of
single calls, which is what keeps a 500-game eval at minutes on a free T4.

`generate_fn(list_of_message_lists) -> list_of_texts` is the only thing a model
needs to provide.

Scoring rules (stated in the write-up):
- Real-Wordle rule: a reply with no parseable <guess> or a non-word is rejected and does
  NOT use up a turn; the model is told why and asked again. To stop endless loops, after
  MAX_RETRIES rejections in a row the turn is used up. The invalid-reply rate is reported.
- A loss counts as 7 guesses in `avg_guesses_all`.
"""
from __future__ import annotations

import json
import statistics
from dataclasses import asdict, dataclass, field
from typing import Callable

from .game import MAX_TURNS, History, feedback, fb_to_str, is_consistent, is_valid_word
from .prompts import build_messages, format_answer, parse_guess, teacher_notes

MAX_RETRIES = 2  # rejected replies allowed per turn before the turn is used up


@dataclass
class GameRecord:
    secret: str
    guesses: list[str] = field(default_factory=list)       # one per USED turn (incl. lost turns)
    feedback: list[str] = field(default_factory=list)      # 'G.Y..', or 'INVALID' for a lost turn
    consistent: list[bool] = field(default_factory=list)   # for valid guesses only
    raw_outputs: list[str] = field(default_factory=list)
    invalid_reasons: list[str] = field(default_factory=list)  # every rejected reply: 'no_guess_tag' / 'not_a_word'
    replies: int = 0                                       # all replies, accepted or not
    lost: list[str] = field(default_factory=list)          # turns used up by repeated rejections
    rejected_now: list[str] = field(default_factory=list)  # rejections during the current turn
    won: bool = False

    @property
    def turns_used(self) -> int:
        return len(self.feedback)


GenerateFn = Callable[[list[list[dict]]], list[str]]


def benchmark_secrets(n: int | None = None) -> list[str]:
    """The held-out test words in a fixed shuffled order, so the first n are a fair sample
    (the file itself is alphabetical). Every run uses this same order."""
    import random
    from importlib import resources
    words = (resources.files("wordle_rl") / "data" / "test_secrets.txt").read_text().split()
    random.Random(7).shuffle(words)
    return words if n is None else words[:n]


def apply_reply(r: GameRecord, history: History, text: str, keep_raw: bool = True,
                max_retries: int = MAX_RETRIES) -> None:
    """Score one reply and advance that game (the single source of the rules)."""
    r.replies += 1
    if keep_raw:
        r.raw_outputs.append(text)
    guess = parse_guess(text)
    if guess is None or not is_valid_word(guess):
        r.invalid_reasons.append("no_guess_tag" if guess is None else "not_a_word")
        shown = guess if guess else "(no guess given)"
        if len(r.rejected_now) < max_retries:
            r.rejected_now.append(shown)          # rejected, turn NOT used
            return
        r.rejected_now = []                        # too many in a row: the turn is used up
        r.lost.append(shown)
        r.guesses.append(shown)
        r.feedback.append("INVALID")
        return
    r.rejected_now = []
    r.consistent.append(is_consistent(guess, history))
    fb = feedback(guess, r.secret)
    history.append((guess, fb))
    r.guesses.append(guess)
    r.feedback.append(fb_to_str(fb))
    if guess == r.secret:
        r.won = True


def play_games(generate_fn: GenerateFn, secrets: list[str], max_turns: int = MAX_TURNS,
               keep_raw: bool = True, verbose: bool = True,
               max_retries: int = MAX_RETRIES) -> list[GameRecord]:
    records = [GameRecord(secret=s) for s in secrets]
    histories: list[History] = [[] for _ in secrets]
    for _round in range(max_turns * (max_retries + 1)):   # hard ceiling on model calls
        active = [i for i, r in enumerate(records) if not r.won and r.turns_used < max_turns]
        if not active:
            break
        if verbose:
            won = sum(r.won for r in records)
            retrying = sum(1 for i in active if records[i].rejected_now)
            turn = min(records[i].turns_used for i in active) + 1
            print(f"  guess {turn}: {len(active)} games still playing ({retrying} retrying), "
                  f"{won} won so far", flush=True)
        outputs = generate_fn([build_messages(histories[i], records[i].lost, records[i].rejected_now)
                               for i in active])
        for i, text in zip(active, outputs):
            apply_reply(records[i], histories[i], text, keep_raw, max_retries)
    if verbose:
        print(f"  done: {sum(r.won for r in records)}/{len(records)} won", flush=True)
    return records


def summarize(records: list[GameRecord]) -> dict:
    n = len(records)
    wins = [r for r in records if r.won]
    all_feedback = [f for r in records for f in r.feedback]
    n_replies = max(1, sum(r.replies for r in records))
    valid_flags = [c for r in records for c in r.consistent]
    dist = {str(k): sum(1 for r in wins if r.turns_used == k) for k in range(1, MAX_TURNS + 1)}
    dist["lost"] = n - len(wins)
    return {
        "games": n,
        "win_rate": round(len(wins) / n, 4),
        "avg_guesses_wins": round(statistics.mean(r.turns_used for r in wins), 3) if wins else None,
        "avg_guesses_all": round(statistics.mean(r.turns_used if r.won else 7 for r in records), 3),
        "invalid_rate": round(sum(len(r.invalid_reasons) for r in records) / n_replies, 4),
        "no_guess_tag_rate": round(sum(x == "no_guess_tag" for r in records for x in r.invalid_reasons)
                                   / n_replies, 4),
        "not_a_word_rate": round(sum(x == "not_a_word" for r in records for x in r.invalid_reasons)
                                 / n_replies, 4),
        "turns_lost_rate": round(all_feedback.count("INVALID") / max(1, len(all_feedback)), 4),
        "consistent_rate": round(sum(valid_flags) / max(1, len(valid_flags)), 4),
        "distribution": dist,
    }


def solver_generate_fn(solver) -> GenerateFn:
    """Wrap a classical solver so it plays through exactly the same text interface."""
    from .game import filter_candidates, load_words, str_to_fb
    answers = load_words()[0]

    def _history_from_messages(msgs: list[dict]) -> History:
        hist: History = []
        for line in msgs[-1]["content"].splitlines():
            if line[:1].isdigit() and ": " in line:
                word = line.split(". ", 1)[1].split(":", 1)[0].lower()
                labels = [p.split()[-1] for p in line.split(": ", 1)[1].split(", ")]
                fb = "".join({"correct": "G", "present": "Y", "absent": "."}[x] for x in labels)
                hist.append((word, str_to_fb(fb)))
        return hist

    def fn(batch: list[list[dict]]) -> list[str]:
        outs = []
        for msgs in batch:
            hist = _history_from_messages(msgs)
            cands = filter_candidates(answers, hist)
            g = solver.next_guess(hist, cands)
            outs.append(format_answer(teacher_notes(hist, cands, g), g))
        return outs

    return fn


def save_results(path: str, name: str, records: list[GameRecord], extra: dict | None = None) -> dict:
    summary = {"name": name, **summarize(records), **(extra or {})}
    with open(path, "w") as f:
        json.dump({"summary": summary, "games": [asdict(r) for r in records]}, f, indent=1)
    return summary
