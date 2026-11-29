"""Play the benchmark by hand (or as an external model), one turn at a time, under the exact
same prompt and rules as the LLM evaluation. Secrets are never printed until `summary`.

  python scripts/play_interactive.py start --n 10 --state results/frontier_check.json
  python scripts/play_interactive.py show --state ...          # prompts for every active game
  python scripts/play_interactive.py answer --state ... --replies replies.json   # {"0": "<notes>..</notes><guess>..</guess>", ...}
  python scripts/play_interactive.py summary --state ...
"""
import argparse
import json
import os
import sys
from dataclasses import asdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wordle_rl.evaluate import GameRecord, apply_reply, benchmark_secrets, summarize  # noqa: E402
from wordle_rl.game import MAX_TURNS, fb_to_str, str_to_fb  # noqa: E402
from wordle_rl.prompts import render_history  # noqa: E402


def load(path):
    d = json.load(open(path))
    games = []
    for g in d["games"]:
        rec = GameRecord(**g["record"])
        hist = [(w, str_to_fb(f)) for w, f in g["history"]]
        games.append((rec, hist, None))
    return games


def save(path, games):
    json.dump({"games": [{"record": asdict(r), "history": [[w, fb_to_str(f)] for w, f in h]}
                         for r, h, inv in games]}, open(path, "w"), indent=1)


def active(games):
    return [i for i, (r, _, _) in enumerate(games) if not r.won and r.turns_used < MAX_TURNS]


ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["start", "show", "answer", "summary"])
ap.add_argument("--state", required=True)
ap.add_argument("--n", type=int, default=10)
ap.add_argument("--skip", type=int, default=0, help="skip the first k benchmark words (e.g. ones already seen)")
ap.add_argument("--replies")
a = ap.parse_args()

if a.cmd == "start":
    save(a.state, [(GameRecord(secret=s), [], []) for s in benchmark_secrets(a.skip + a.n)[a.skip:]])
    print(f"started {a.n} games")
elif a.cmd == "show":
    games = load(a.state)
    for i in active(games):
        r, h, inv = games[i]
        print(f"===== GAME {i} =====\n{render_history(h, r.lost, r.rejected_now)}\n")
    print(f"[{len(active(games))} active, {sum(r.won for r, _, _ in games)} won]")
elif a.cmd == "answer":
    games = load(a.state)
    replies = json.load(open(a.replies))
    act = active(games)
    missing = [i for i in act if str(i) not in replies]
    assert not missing, f"no reply for active games {missing}"
    for i in act:
        r, h, inv = games[i]
        apply_reply(r, h, replies[str(i)])
        if r.rejected_now:
            print(f"game {i}: rejected ({r.rejected_now[-1]}), retry")
        else:
            print(f"game {i}: {r.guesses[-1].upper()} -> {r.feedback[-1]}{'  WON' if r.won else ''}")
    save(a.state, games)
elif a.cmd == "summary":
    games = load(a.state)
    recs = [r for r, _, _ in games]
    print(json.dumps(summarize(recs), indent=1))
    for r in recs:
        print(f"{r.secret.upper()}: {' '.join(g.upper() for g in r.guesses)}  won={r.won}")
