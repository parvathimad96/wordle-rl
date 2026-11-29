"""Reference rows for the benchmark table: classical solvers on the 500 test secrets.

Both play through the same text interface the LLM uses, so this also checks the harness.
Usage: python scripts/run_reference_solvers.py
"""
import json
from pathlib import Path

from wordle_rl.evaluate import play_games, save_results, solver_generate_fn
from wordle_rl.solvers import EntropySolver, RandomConsistentSolver

root = Path(__file__).resolve().parents[1]
secrets = (root / "wordle_rl" / "data" / "test_secrets.txt").read_text().split()
rows = []
for solver in [EntropySolver(), RandomConsistentSolver(seed=0), RandomConsistentSolver(seed=1)]:
    recs = play_games(solver_generate_fn(solver), secrets, keep_raw=False, verbose=False)
    s = save_results(str(root / "results" / f"ref_{solver.name.split()[0]}_{len(rows)}.json"), solver.name, recs)
    rows.append(s)
    print(json.dumps(s))
(root / "results" / "reference_summary.json").write_text(json.dumps(rows, indent=1))
