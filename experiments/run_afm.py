"""Run envloop with Apple's on-device foundation model as the generator.

    python -m experiments.run_afm            # 6 environments per difficulty, levels 1-5
    python -m experiments.run_afm --per-level 10
    python -m experiments.run_afm --constrained   # grid bounds enforced by the decoding grammar

Writes results/afm_summary.json and results/afm_examples.txt
(results/afm_constrained_summary.json and results/afm_constrained_examples.txt with --constrained).
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from envloop import q_learning, validate
from envloop.afm import AFMGenerator

OUT = Path(__file__).resolve().parent.parent / "results"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-level", type=int, default=6)
    ap.add_argument("--levels", type=int, default=5)
    ap.add_argument("--max-attempts", type=int, default=4)
    ap.add_argument("--constrained", action="store_true",
                    help="enforce grid bounds in the decoding grammar instead of only in the prompt")
    args = ap.parse_args()

    gen = AFMGenerator(constrained=args.constrained)
    tag = "afm_constrained" if args.constrained else "afm"
    t0 = time.time()
    first_issue, all_issues, gen_errors = Counter(), Counter(), Counter()
    error_samples: list[str] = []
    per_level, examples = [], []
    accepted_total = goal_total = attempts_total = 0

    for level in range(1, args.levels + 1):
        lvl = {"difficulty": level, "requested": args.per_level, "first_try_ok": 0, "accepted": 0,
               "attempts": 0, "policies_reaching_goal": 0}
        for k in range(args.per_level):
            feedback, accepted = None, None
            for attempt in range(args.max_attempts):
                lvl["attempts"] += 1
                try:
                    spec = gen.generate(level, feedback)
                except Exception as e:  # model refusal, schema or generation error
                    gen_errors[type(e).__name__] += 1
                    if len(error_samples) < 3:
                        error_samples.append(f"{type(e).__name__}: {e}")
                    feedback = None
                    continue
                rep = validate(spec)
                codes = [i.split(":")[0] for i in rep.issues]
                all_issues.update(codes)
                if attempt == 0:
                    first_issue[codes[0] if codes else "ok"] += 1
                    lvl["first_try_ok"] += int(rep.ok)
                    if len(examples) < 6:
                        examples.append(f"difficulty {level}, first try: {rep.feedback()}\n{spec.render()}\n")
                if rep.ok:
                    accepted = spec
                    break
                feedback = rep.feedback()
            print(f"level {level} env {k + 1}/{args.per_level}: "
                  f"{'accepted' if accepted else 'rejected'} after {attempt + 1} attempt(s)", flush=True)
            if accepted is not None:
                lvl["accepted"] += 1
                _, tr = q_learning(accepted, episodes=400, seed=k)
                lvl["policies_reaching_goal"] += int(tr.goal_rate == 1.0)
        accepted_total += lvl["accepted"]
        goal_total += lvl["policies_reaching_goal"]
        attempts_total += lvl["attempts"]
        per_level.append(lvl)

    requested = args.per_level * args.levels
    summary = {
        "generator": "Apple on-device foundation model (Foundation Models SDK for Python)",
        "mode": "constrained: bounds in the decoding grammar" if args.constrained else "loose: bounds in the prompt only",
        "environments_requested": requested,
        "first_try_valid_rate": round(sum(l["first_try_ok"] for l in per_level) / requested, 3),
        "first_try_issue_breakdown": dict(first_issue.most_common()),
        "all_issues_seen": dict(all_issues.most_common()),
        "generation_errors": dict(gen_errors),
        "generation_error_samples": error_samples,
        "accepted_after_repair": accepted_total,
        "accepted_rate_after_repair": round(accepted_total / requested, 3),
        "model_calls": attempts_total,
        "calls_per_accepted_env": round(attempts_total / max(accepted_total, 1), 2),
        "trained_policies_reaching_goal": round(goal_total / max(accepted_total, 1), 3),
        "per_level": per_level,
        "runtime_minutes": round((time.time() - t0) / 60, 1),
    }
    OUT.mkdir(exist_ok=True)
    (OUT / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2))
    (OUT / f"{tag}_examples.txt").write_text("\n".join(examples))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
