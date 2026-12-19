"""Reproduce every number and plot in the README:  python -m experiments.run_all"""
from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from envloop import ProceduralGenerator, curriculum, generate_valid, q_learning, validate

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)


def exp_validator(n: int = 400, defect_rate: float = 0.4, seed: int = 7) -> dict:
    """How well do the checks catch defects injected into generated environments?"""
    gen = ProceduralGenerator(seed=seed, defect_rate=defect_rate)
    caught, total, natural = Counter(), Counter(), Counter()
    clean_ok = 0
    for i in range(n):
        spec = gen.generate(1 + i % 5)
        rep = validate(spec)
        inj = spec.meta["injected"]
        if inj:
            total[inj] += 1
            caught[inj] += int(not rep.ok)
        elif rep.ok:
            clean_ok += 1
        else:
            natural[rep.issues[0].split(":")[0]] += 1
    n_clean = n - sum(total.values())
    return {
        "specs": n,
        "injected_by_type": {k: {"injected": total[k], "caught": caught[k]} for k in sorted(total)},
        "injected_caught_rate": round(sum(caught.values()) / max(sum(total.values()), 1), 3),
        "clean_specs": n_clean,
        "clean_accepted": clean_ok,
        "clean_rejected_real_issue": dict(natural),
    }


def exp_training_cost(n: int = 120, defect_rate: float = 0.4, episodes: int = 400, seed: int = 11) -> dict:
    """Train on raw generator output vs. validated output and compare what the agent learns."""
    raw = ProceduralGenerator(seed=seed, defect_rate=defect_rate)
    checked = ProceduralGenerator(seed=seed + 1, defect_rate=defect_rate)
    out = {}
    for name in ("raw", "validated"):
        goal, wasted, by_type, calls, trained = 0, 0, defaultdict(lambda: [0, 0]), 0, 0
        for i in range(n):
            if name == "raw":
                spec, calls = raw.generate(1 + i % 5), calls + 1
            else:
                res = generate_valid(checked, 1 + i % 5)
                calls += len(res.attempts)
                if res.accepted is None:
                    continue
                spec = res.accepted
            trained += 1
            _, tr = q_learning(spec, episodes=episodes, seed=seed + i)
            ok = tr.goal_rate == 1.0
            goal += ok
            key = spec.meta["injected"] or "no_injected_defect"
            by_type[key][0] += 1
            by_type[key][1] += ok
            wasted += 0 if validate(spec).ok else episodes
        out[name] = {
            "envs_requested": n,
            "envs_trained": trained,
            "policies_reaching_goal": round(goal / trained, 3),
            "training_episodes_on_broken_envs": wasted,
            "share_of_training_wasted": round(wasted / (trained * episodes), 3),
            "generator_calls": calls,
            "goal_rate_by_env_type": {k: round(v[1] / v[0], 3) for k, v in sorted(by_type.items())},
        }
    return out


def exp_curriculum(rounds: int = 20, seed: int = 3) -> list[dict]:
    gen = ProceduralGenerator(seed=seed, defect_rate=0.3)
    return curriculum(gen, rounds=rounds, envs_per_round=6, episodes=150, seed=seed)


def plot(training: dict, curr: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax = axes[0]
    names = ["raw", "validated"]
    vals = [training[k]["policies_reaching_goal"] * 100 for k in names]
    waste = [training[k]["share_of_training_wasted"] * 100 for k in names]
    x = [0, 1]
    b1 = ax.bar([i - 0.2 for i in x], vals, 0.4, label="trained policies that reach the goal", color="#2f6db5")
    b2 = ax.bar([i + 0.2 for i in x], waste, 0.4, label="training spent on broken environments", color="#d1793b")
    for bars in (b1, b2):
        for bar in bars:
            ax.annotate(f"{bar.get_height():.0f}%", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom", fontsize=9, xytext=(0, 2), textcoords="offset points")
    ax.set_xticks(x, ["raw generator output", "validated + repaired"])
    ax.set_ylim(0, 110)
    ax.set_ylabel("%")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1)
    ax.set_title("Validating environments before training", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    r = [h["round"] for h in curr]
    l1 = ax.step(r, [h["difficulty"] for h in curr], where="post", color="#2f6db5", label="difficulty level")
    ax2 = ax.twinx()
    l2 = ax2.plot(r, [h["solve_rate"] for h in curr], "o-", color="#d1793b", ms=3, label="share of environments solved")
    ax2.set_ylim(0, 1.05)
    ax.set_xticks(r[::2])
    ax.set_xlabel("round")
    ax.set_ylabel("difficulty")
    ax2.set_ylabel("solved")
    ax.set_title("Automatic curriculum (promote at 75% solved)", fontsize=10)
    ax.legend(l1 + l2, [l.get_label() for l in l1 + l2], frameon=False, fontsize=8,
              loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    ax.spines[["top"]].set_visible(False)
    ax2.spines[["top"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "results.png", dpi=150, bbox_inches="tight")


def main() -> None:
    t = time.time()
    validator = exp_validator()
    training = exp_training_cost()
    curr = exp_curriculum()
    summary = {"validator": validator, "training": training, "curriculum": curr,
               "runtime_seconds": round(time.time() - t, 1)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    plot(training, curr)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
