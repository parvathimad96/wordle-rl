"""Run the project's GPU jobs on Modal (serverless GPUs, per-second billing, $30/month free credits).

One-time setup on your machine:
    pip install modal
    modal setup                      # opens the browser once to connect your account

SFT v2 (same as Kaggle notebook 04): two jobs in parallel, each on its own GPU.
    modal run --detach modal_app.py::sft_v2

--detach keeps the jobs running in Modal's cloud if this terminal or laptop closes.
Logs: modal.com -> Apps -> wordle-rl. Results are saved to the Modal volume "wordle-rl-results":
    modal volume ls wordle-rl-results
    modal volume get wordle-rl-results sft_v2 ./modal_results/sft_v2
"""
import modal

REPO = "https://github.com/parvathimad96/wordle-rl.git"
MODEL = "unsloth/Qwen3-4B-Instruct-2507"
GPU = "L40S"  # 48 GB, ~$1.95/h; several times faster than a Kaggle T4

# Same package recipe as the Kaggle SFT notebooks (unsloth + transformers 5.5).
sft_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "build-essential")  # triton compiles small C helpers at runtime
    .pip_install("unsloth", "matplotlib")
    .run_commands(
        'pip install --no-deps transformers==5.5.0 "tokenizers>=0.22.0,<=0.23.0"',
        'pip install "huggingface_hub>=1.5.0,<2.0"',
        "pip install --no-deps --upgrade timm",
    )
    .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false"})
)

app = modal.App("wordle-rl")
results = modal.Volume.from_name("wordle-rl-results", create_if_missing=True)
hf_cache = modal.Volume.from_name("wordle-rl-hf-cache", create_if_missing=True)


def _clone(commit: str = "main") -> str:
    import subprocess
    subprocess.run(["git", "clone", "-q", REPO, "/root/wordle-rl"], check=True)
    if commit != "main":
        subprocess.run(["git", "-C", "/root/wordle-rl", "checkout", "-q", commit], check=True)
    sha = subprocess.run(["git", "-C", "/root/wordle-rl", "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    print(f"### code: {REPO} @ {sha}", flush=True)
    return "/root/wordle-rl"


def _print_summary(out_dir: str) -> None:
    import glob
    import json
    for path in sorted(glob.glob(f"{out_dir}/sft_*.json")):
        d = json.load(open(path))
        if "summary" not in d:
            continue
        s = d["summary"]
        print(f"### TABLE | {s['name']} | win {s['win_rate']:.0%} | avg guesses (wins) {s['avg_guesses_wins']} | "
              f"rejected {s['invalid_rate']:.0%} | not-a-word {s['not_a_word_rate']:.0%} | "
              f"turns lost {s['turns_lost_rate']:.0%} | fits feedback {s['consistent_rate']:.0%}", flush=True)
        for g in d["games"][:4]:
            print(f"\nSecret: {g['secret'].upper()}  won={g['won']}  replies={g.get('replies')}")
            for guess, fb in zip(g["guesses"], g["feedback"]):
                print(f"  {guess.upper():<22} {fb}")
            print("  last reply:", (g["raw_outputs"] or [""])[-1][:500], flush=True)


@app.function(image=sft_image, gpu=GPU, timeout=4 * 3600,
              volumes={"/results": results, "/cache": hf_cache})
def run_sft(run_name: str, epochs: float, label: str, n_train: int = -1, eval_games: int = 100,
            max_steps: int = -1, commit: str = "main") -> str:
    import subprocess
    import sys
    repo = _clone(commit)
    out = f"/results/{run_name}/results"
    cmd = [sys.executable, f"{repo}/scripts/run_sft.py", "--model", MODEL, "--n-train", str(n_train),
           "--epochs", str(epochs), "--eval-games", str(eval_games), "--label", label, "--out", out, "--max-steps", str(max_steps)]
    print("### running:", " ".join(cmd), flush=True)
    rc = subprocess.run(cmd).returncode
    results.commit()
    try:  # both parallel jobs write the same model files to the cache; never let that fail the run
        hf_cache.commit()
    except Exception as e:
        print("hf cache commit skipped:", repr(e)[:200], flush=True)
    _print_summary(out)
    print(f"### {run_name} finished with exit code {rc}", flush=True)
    if rc != 0:
        raise RuntimeError(f"{run_name} failed with exit code {rc}")
    return out


@app.local_entrypoint()
def sft_v2():
    """SFT v2 (notebook 04 on Modal): 2-epoch main run + 1-epoch ablation, in parallel."""
    main = run_sft.spawn("sft_v2", 2.0, "after SFT v2 (2 epochs)")
    ablation = run_sft.spawn("ablation_1ep", 1.0, "after SFT v2 (1 epoch)")
    print("started both jobs; follow logs at modal.com -> Apps -> wordle-rl")
    for name, call in [("sft_v2", main), ("ablation_1ep", ablation)]:
        try:
            print(name, "->", call.get())
        except Exception as e:  # one failing must not hide the other's result
            print(name, "FAILED:", repr(e)[:300])


@app.local_entrypoint()
def smoke():
    """Quick check that the image builds and training starts: 5 steps, 4 benchmark games (~$0.20)."""
    print(run_sft.remote("smoke", 1.0, "smoke test", n_train=200, eval_games=4, max_steps=5))
