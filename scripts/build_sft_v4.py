"""SFT v4 = SFT v3 recipe at ~5x the unique data, TRAIN secrets only.
Game positions: 5 passes over the train secrets, each with different players (entropy solver,
noisy solvers at 3 noise levels, random-consistent), deduplicated. Drill: every train word is the
answer 10 times. Written gzipped (data/sft_v4.jsonl.gz). Uses all CPU cores."""
import gzip
import json
import random
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from wordle_rl.data_gen import build_drill, build_sft
from wordle_rl.solvers import EntropySolver, NoisySolver, RandomConsistentSolver

root = Path(__file__).resolve().parents[1]
train = (root / "wordle_rl" / "data" / "train_secrets.txt").read_text().split()
test = set((root / "wordle_rl" / "data" / "test_secrets.txt").read_text().split())
assert not test & set(train)
N = 8  # chunks per job for parallelism


def game_job(args):
    k, chunk = args
    players = [[EntropySolver(), NoisySolver(0.5, k), RandomConsistentSolver(k)],
               [NoisySolver(0.3, 10 + k), RandomConsistentSolver(20 + k), NoisySolver(0.7, 30 + k)],
               [NoisySolver(0.5, 40 + k), NoisySolver(0.3, 50 + k), RandomConsistentSolver(60 + k)],
               [RandomConsistentSolver(70 + k), NoisySolver(0.7, 80 + k), EntropySolver()],
               [NoisySolver(0.7, 90 + k), NoisySolver(0.5, 100 + k), NoisySolver(0.3, 110 + k)]][k % 5]
    words = chunk[1]
    return build_sft(words, seed=1000 * k + chunk[0], realistic_fakes=True, players=players, max_openers=3)


def drill_job(args):
    i, words = args
    return build_drill(words, seed=500 + i, per_word=10, max_tries=400)


if __name__ == "__main__":
    chunks = [(i, train[i::N]) for i in range(N)]
    with Pool() as pool:
        game_parts = pool.map(game_job, [(k, c) for k in range(5) for c in chunks])
        drill_parts = pool.map(drill_job, chunks)
    seen, game = set(), []
    for part in game_parts:
        for r in part:
            key = json.dumps(r["messages"])
            if key not in seen:
                seen.add(key)
                game.append(r)
    drill = [r for part in drill_parts for r in part]
    rows = game + drill
    assert not {r["secret"] for r in rows} & test, "test secret leaked into training data"
    random.Random(4).shuffle(rows)
    with gzip.open(root / "data" / "sft_v4.jsonl.gz", "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("game examples (deduplicated):", len(game), "retry:", sum(r["retry"] > 0 for r in game),
          "by turn:", sorted(Counter(r["turn"] for r in game).items()))
    print("drill examples:", len(drill), "words:", len({r["secret"] for r in drill}),
          "per-word min/max:", min(Counter(r["secret"] for r in drill).values()),
          max(Counter(r["secret"] for r in drill).values()))
    print("total:", len(rows))
