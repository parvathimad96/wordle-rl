"""Write data/sft.jsonl and data/grpo_states.jsonl from the train secrets. Takes ~1 minute on CPU."""
from collections import Counter
from pathlib import Path

from wordle_rl.data_gen import build_grpo, build_sft, write_jsonl

root = Path(__file__).resolve().parents[1]
train = (root / "wordle_rl" / "data" / "train_secrets.txt").read_text().split()
test = set((root / "wordle_rl" / "data" / "test_secrets.txt").read_text().split())
assert not test & set(train)

sft = build_sft(train)
grpo = build_grpo(train)
assert not {r["secret"] for r in sft + grpo} & test, "test secret leaked into training data"
write_jsonl(str(root / "data" / "sft.jsonl"), sft)
write_jsonl(str(root / "data" / "grpo_states.jsonl"), grpo)
print("SFT examples:", len(sft), "by turn:", sorted(Counter(r["turn"] for r in sft).items()))
print("GRPO states:", len(grpo), "by turn:", sorted(Counter(r["turn"] for r in grpo).items()))
print("\nSample SFT target:\n", sft[3]["messages"][1]["content"], "\n---\n", sft[3]["messages"][2]["content"])
