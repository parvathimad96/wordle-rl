"""Run the project's GPU jobs on Modal (serverless GPUs, per-second billing, $30/month free credits).

One-time setup on your machine:
    pip install modal
    modal setup                      # opens the browser once to connect your account

SFT v2 (same as Kaggle notebook 04): two jobs in parallel, each on its own GPU.
    modal run --detach modal_app.py::sft_v2

--detach keeps the jobs running in Modal's cloud if this terminal or laptop closes.
GRPO (from the SFT v2 adapter) + SFT v2 on the 500-game benchmark, in parallel:
    modal run modal_app.py::grpo_smoke          # ~10 min check
    modal run --detach modal_app.py::grpo

SFT v3 (vocabulary drill) vs SFT v3 without it, each scored on 500 games:
    modal run --detach modal_app.py::sft_v3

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
    for path in sorted(glob.glob(f"{out_dir}/*.json")):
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
            max_steps: int = -1, commit: str = "main", data: str = "data/sft.jsonl", seed: int = 3407) -> str:
    import subprocess
    import sys
    repo = _clone(commit)
    out = f"/results/{run_name}/results"
    cmd = [sys.executable, f"{repo}/scripts/run_sft.py", "--model", MODEL, "--n-train", str(n_train),
           "--epochs", str(epochs), "--eval-games", str(eval_games), "--label", label, "--out", out, "--max-steps", str(max_steps), "--data", data, "--seed", str(seed)]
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


# ---------------------------------------------------------------------------------------------
# GRPO: Unsloth's tested GRPO stack (vLLM for fast sampling, transformers 4.57.6, TRL 0.22.2),
# following the non-T4 branch of their Kaggle recipe.
# ---------------------------------------------------------------------------------------------
def _install_torchao():
    """torchao version depends on the torch that vLLM pulled in (same rule as Unsloth's recipe)."""
    import subprocess

    import torch
    major, minor = (int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
    spec = "torchao>=0.16.0" if (major, minor) >= (2, 10) else "torchao>=0.16.0,<0.18.0"
    subprocess.check_call(["uv", "pip", "install", "--system", "--no-deps", "--upgrade", spec])


grpo_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "build-essential")
    .pip_install("uv")
    .run_commands(
        "uv pip install --system --upgrade vllm==0.15.1 numpy pillow torchvision bitsandbytes xformers unsloth",
        'uv pip install --system triton "huggingface_hub>=0.34.0" "datasets==4.3.0"',
    )
    .run_function(_install_torchao)
    .run_commands(
        "uv pip install --system transformers==4.57.6",
        "uv pip install --system --no-deps trl==0.22.2",
        "uv pip install --system matplotlib",
    )
    .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false", "UNSLOTH_VLLM_STANDBY": "1"})
)
SFT_ADAPTER = "/results/sft_v2/sft_lora"


def _run_with_periodic_commit(cmd: list[str], every_s: int = 600) -> int:
    """Run cmd; commit the results volume every few minutes so checkpoints survive a crash."""
    import subprocess
    import threading
    stop = threading.Event()

    def loop():
        while not stop.wait(every_s):
            try:
                results.commit()
            except Exception as e:
                print("periodic commit skipped:", repr(e)[:120], flush=True)

    threading.Thread(target=loop, daemon=True).start()
    print("### running:", " ".join(cmd), flush=True)
    rc = subprocess.run(cmd).returncode
    stop.set()
    results.commit()
    try:
        hf_cache.commit()
    except Exception as e:
        print("hf cache commit skipped:", repr(e)[:200], flush=True)
    return rc


@app.function(image=grpo_image, gpu=GPU, timeout=8 * 3600,
              volumes={"/results": results, "/cache": hf_cache})
def run_grpo(run_name: str = "grpo", steps: int = 400, num_generations: int = 8, lr: float = 5e-6,
             check_games: int = 30, eval_games: int = 500, save_every: int = 50, commit: str = "main") -> str:
    import sys
    repo = _clone(commit)
    out = f"/results/{run_name}/results"
    cmd = [sys.executable, f"{repo}/scripts/run_grpo.py", "--sft-adapter", SFT_ADAPTER,
           "--steps", str(steps), "--num-generations", str(num_generations), "--lr", str(lr),
           "--check-games", str(check_games), "--eval-games", str(eval_games),
           "--save-every", str(save_every), "--out", out]
    rc = _run_with_periodic_commit(cmd)
    _print_summary(out)
    print(f"### {run_name} finished with exit code {rc}", flush=True)
    if rc != 0:
        raise RuntimeError(f"{run_name} failed with exit code {rc}")
    return out


@app.function(image=grpo_image, gpu=GPU, timeout=4 * 3600,
              volumes={"/results": results, "/cache": hf_cache})
def eval_adapter(adapter: str = SFT_ADAPTER, name: str = "after SFT v2", file_tag: str = "sft500",
                 games: int = 500, run_name: str = "sft_v2_500", commit: str = "main") -> str:
    import sys
    repo = _clone(commit)
    out = f"/results/{run_name}/results"
    cmd = [sys.executable, f"{repo}/scripts/run_eval_adapter.py", "--adapter", adapter, "--name", name,
           "--file-tag", file_tag, "--games", str(games), "--out", out]
    rc = _run_with_periodic_commit(cmd)
    _print_summary(out)
    print(f"### {run_name} finished with exit code {rc}", flush=True)
    if rc != 0:
        raise RuntimeError(f"{run_name} failed with exit code {rc}")
    return out


@app.local_entrypoint()
def grpo_smoke():
    """Check the GRPO stack end to end: load SFT v2 adapter, 4-game start check, 4 GRPO steps, 4-game benchmark."""
    print(run_grpo.remote(run_name="grpo_smoke", steps=4, num_generations=8, check_games=4,
                          eval_games=4, save_every=2))


@app.local_entrypoint()
def grpo():
    """GRPO from SFT v2 (GPU 1) + SFT v2 on the same 500 benchmark games (GPU 2), in parallel."""
    g = run_grpo.spawn()
    e = eval_adapter.spawn()
    print("started GRPO and the SFT v2 500-game benchmark; logs at modal.com -> Apps -> wordle-rl")
    for name, call in [("sft_v2_500", e), ("grpo", g)]:
        try:
            print(name, "->", call.get())
        except Exception as ex:
            print(name, "FAILED:", repr(ex)[:300])


# ---------------------------------------------------------------------------------------------
# Report: read every result saved on the volume and print a compact comparison (CPU only, ~free).
# ---------------------------------------------------------------------------------------------
@app.function(image=modal.Image.debian_slim(python_version="3.11"), volumes={"/results": results}, timeout=600)
def report_remote() -> str:
    import glob
    import json
    lines = ["### REPORT: results on the volume"]
    runs = {}
    for path in sorted(glob.glob("/results/*/results/*.json")):
        try:
            d = json.load(open(path))
        except Exception:
            continue
        if isinstance(d, dict) and "summary" in d:
            s = d["summary"]
            runs[path] = d
            lines.append(f"### TABLE | {path.split('/')[2]} | {s['name']} | games {s['games']} | win {s['win_rate']:.1%} | "
                         f"avg guesses (wins) {s['avg_guesses_wins']} | rejected {s['invalid_rate']:.0%} | "
                         f"not-a-word {s.get('not_a_word_rate', 0):.0%} | turns lost {s['turns_lost_rate']:.0%} | "
                         f"fits feedback {s['consistent_rate']:.0%}")
    log_path = "/results/grpo/results/grpo_log.json"
    try:
        logs = json.load(open(log_path))
        keys = ["reward"] + sorted(k for k in logs[0] if k.startswith("rewards/") and k.endswith("/mean"))
        keys += [k for k in ("completions/mean_length", "reward_std", "kl") if k in logs[0]]
        lines.append("### GRPO trend (averages per 50 steps): " + ", ".join(
            k.replace("rewards/", "").replace("/mean", "").replace("_reward", "") for k in keys))
        for i in range(0, len(logs), 50):
            chunk = logs[i:i + 50]
            vals = [sum(h.get(k, 0) for h in chunk) / len(chunk) for k in keys]
            lines.append(f"### steps {chunk[0].get('step')}-{chunk[-1].get('step')}: " + "  ".join(f"{v:.2f}" for v in vals))
    except Exception as e:
        lines.append(f"### GRPO log not read: {e!r}")
    # head-to-head on the same 500 secrets: every 500-game run vs SFT v2
    by_name = {d["summary"]["name"]: d for d in runs.values() if d["summary"]["games"] == 500}
    base_name = next((n for n in by_name if n.endswith("after SFT v2")), None)
    if base_name:
        gb = {g["secret"]: g for g in by_name[base_name]["games"]}
        for n, d in sorted(by_name.items()):
            if n == base_name:
                continue
            ga = {g["secret"]: g for g in d["games"]}
            common = [s for s in ga if s in gb]
            only_a = sum(ga[s]["won"] and not gb[s]["won"] for s in common)
            only_b = sum(gb[s]["won"] and not ga[s]["won"] for s in common)
            lines.append(f"### HEAD-TO-HEAD vs SFT v2 on {len(common)} games | {n}: only this won {only_a}, "
                         f"only SFT v2 won {only_b}")
            for s in common[:3]:
                g = ga[s]
                lines.append(f"  {s.upper()} | won={g['won']} | " + " ".join(
                    f"{x.upper()}:{f}" for x, f in zip(g["guesses"], g["feedback"])))
    out = "\n".join(lines)
    print(out, flush=True)
    return out


@app.local_entrypoint()
def report():
    """Print a comparison of every result saved on the volume (runs on CPU, costs ~nothing)."""
    print(report_remote.remote())


# ---------------------------------------------------------------------------------------------
# SFT v3: vocabulary drill + realistic rejected words. Two trainings in parallel (with / without the
# drill), then both scored on the 500-game benchmark with vLLM (same scorer as "SFT v2" on 500).
# The orchestrator runs in Modal too, so closing the laptop doesn't stop the chain.
# ---------------------------------------------------------------------------------------------
@app.function(image=modal.Image.debian_slim(python_version="3.11"), timeout=6 * 3600)
def pipeline_sft_v3(epochs: float = 2.0, games: int = 500) -> str:
    jobs = {
        "sft_v3": ("data/sft_v3.jsonl", "after SFT v3 (vocab drill)"),
        "sft_v3_nodrill": ("data/sft_v3_nodrill.jsonl", "after SFT v3 (no drill)"),
    }
    train = {name: run_sft.spawn(name, epochs, label, eval_games=0, data=data)
             for name, (data, label) in jobs.items()}
    evals = {}
    for name, call in train.items():
        try:
            call.get()
            print(f"### {name}: training finished, starting the {games}-game benchmark", flush=True)
            evals[name] = eval_adapter.spawn(adapter=f"/results/{name}/sft_lora", name=jobs[name][1],
                                             file_tag="sft500", games=games, run_name=f"{name}_500")
        except Exception as e:
            print(f"### {name}: training FAILED {e!r}"[:300], flush=True)
    for name, call in evals.items():
        try:
            call.get()
        except Exception as e:
            print(f"### {name}: benchmark FAILED {e!r}"[:300], flush=True)
    return report_remote.remote()


@app.local_entrypoint()
def sft_v3():
    """SFT v3 with and without the vocabulary drill, then both on the 500-game benchmark."""
    print(pipeline_sft_v3.remote())


# ---------------------------------------------------------------------------------------------
# Final run: SFT v4 (SFT v3 recipe at ~5x the unique data, 1 pass) + a repeat of SFT v3 + drill with a
# different seed (how much do identical trainings vary?). Both then play the same 500 games.
# ---------------------------------------------------------------------------------------------
@app.function(image=modal.Image.debian_slim(python_version="3.11"), timeout=8 * 3600)
def pipeline_final(games: int = 500) -> str:
    jobs = {
        "sft_v4_scaled": dict(epochs=1.0, label="after SFT v4 (5x data)", data="data/sft_v4.jsonl.gz", seed=3407),
        "sft_v3_seed2": dict(epochs=2.0, label="after SFT v3 + drill (seed 2)", data="data/sft_v3.jsonl", seed=2),
    }
    train = {name: run_sft.spawn(name, j["epochs"], j["label"], eval_games=0, data=j["data"], seed=j["seed"])
             for name, j in jobs.items()}
    evals = {}
    for name, call in train.items():
        try:
            call.get()
            print(f"### {name}: training finished, starting the {games}-game benchmark", flush=True)
            evals[name] = eval_adapter.spawn(adapter=f"/results/{name}/sft_lora", name=jobs[name]["label"],
                                             file_tag="sft500", games=games, run_name=f"{name}_500")
        except Exception as e:
            print(f"### {name}: training FAILED {e!r}"[:300], flush=True)
    for name, call in evals.items():
        try:
            call.get()
        except Exception as e:
            print(f"### {name}: benchmark FAILED {e!r}"[:300], flush=True)
    return report_remote.remote()


@app.local_entrypoint()
def final():
    """SFT v4 (5x data) + SFT v3 seed repeat, then both on the 500-game benchmark."""
    print(pipeline_final.remote())
