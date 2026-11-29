"""Write data/sft_v3.jsonl (game examples with realistic fake rejections + vocabulary drill) and
data/sft_v3_nodrill.jsonl (same game examples, no drill) from TRAIN secrets only."""
import random
from collections import Counter
from pathlib import Path

from wordle_rl.data_gen import build_drill, build_sft, write_jsonl

root = Path(__file__).resolve().parents[1]
train = (root / "wordle_rl" / "data" / "train_secrets.txt").read_text().split()
test = set((root / "wordle_rl" / "data" / "test_secrets.txt").read_text().split())
assert not test & set(train)

game = build_sft(train, realistic_fakes=True)
drill = build_drill(train)
assert not {r["secret"] for r in game + drill} & test, "test secret leaked into training data"
both = game + drill
random.Random(5).shuffle(both)
write_jsonl(str(root / "data" / "sft_v3.jsonl"), both)
write_jsonl(str(root / "data" / "sft_v3_nodrill.jsonl"), game)
print("game examples:", len(game), "retry examples:", sum(r["retry"] > 0 for r in game))
print("drill examples:", len(drill), "distinct target words:", len({r["secret"] for r in drill}),
      "turns:", sorted(Counter(r["turn"] for r in drill).items()),
      "candidates left:", sorted(Counter(min(r["n_candidates"], 10) for r in drill).items()))
ex = [r for r in drill if r["retry"]][0]
print("\nSample drill example (with a realistic rejected word):\n", ex["messages"][1]["content"][-500:],
      "\n---\n", ex["messages"][2]["content"])
