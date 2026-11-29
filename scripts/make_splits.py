"""Freeze the train/test split of answer words. Run once; the output is committed.

Test = 500 answer words never used as a secret during training.
"""
import random
from pathlib import Path

from wordle_rl.game import load_words

answers = load_words()[0]
rng = random.Random(2026)
shuffled = answers[:]
rng.shuffle(shuffled)
test, train = sorted(shuffled[:500]), sorted(shuffled[500:])
out = Path(__file__).resolve().parents[1] / "wordle_rl" / "data"
(out / "test_secrets.txt").write_text("\n".join(test) + "\n")
(out / "train_secrets.txt").write_text("\n".join(train) + "\n")
print(f"train={len(train)} test={len(test)}")
