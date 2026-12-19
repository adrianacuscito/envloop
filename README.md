# envloop

**Agent-generated RL environments, verified before they reach training.**

When an agent writes the environments another agent learns in, the output has to be checked before it is trusted. A generated environment can be unsolvable, trivial, or quietly reward something other than the task. Training on it wastes compute and teaches the wrong behaviour. `envloop` is a small, end-to-end version of that loop:

```
generator (LLM or procedural) ──► validator ──► repair feedback ──┐
        ▲                              │ ok                         │
        └──────────────────────────────┼────────────────────────────┘
                                       ▼
                         Q-learning agent ──► solve rate ──► curriculum raises difficulty
```

1. **Generate.** A generator writes a gridworld as JSON: walls, lava, bonuses, rewards, episode limit. `LLMGenerator` calls any OpenAI-compatible endpoint (including Azure OpenAI) with the prompt in `prompts/env_generator.md`. `ProceduralGenerator` is an offline stand-in that injects the mistakes LLM-written environments typically contain, and records each one so the checks can be scored.
2. **Validate.** Cheap, deterministic checks run first: schema, solvability (BFS), trivial or over-long paths, and positive step rewards. Then exact value iteration on the environment's MDP checks that **the optimal policy actually reaches the goal**. If it doesn't, the reward function pays for something else, for example farming a respawning bonus.
3. **Repair.** Failed checks go back to the generator as issue codes ("unsolvable: no path from start to goal"), and it retries, up to 4 attempts.
4. **Train and adjust.** A tabular Q-learning agent trains on each accepted environment. When it solves at least 75% at the current level, the curriculum raises the difficulty: bigger grids, more walls, more lava.

## Results

All numbers come from `python -m experiments.run_all` (about 35 s on a laptop, NumPy only).

![results](results/results.png)

**The checks catch every injected defect, and generation breaks more often than expected.** Of 400 generated environments, 167 had an injected defect (unsolvable, trivial, goal on a wall, positive step reward, or a respawning-bonus reward hack), and all 167 were rejected. The checks are exact for environments this small, so the more interesting number is that **50 of the 233 environments with no injected defect were still unsolvable**, because randomly placed walls and lava cut off the goal. Without validation, more than one in five "clean" environments would be broken.

**Validating before training removes the wasted compute.** Training on 120 raw generated environments:

| | Raw generator output | Validated + repaired |
|---|---|---|
| Trained policies that reach the goal | 63% | 99% |
| Training spent on broken environments | 48% | 0% |
| Generator calls | 120 | 223 |

On reward-hack environments, the agent learns to farm the bonus and never reaches the goal (0% of them), which is exactly what the value-iteration check predicts before any training happens. The cost is about 2.1 generator calls per accepted environment (223 calls for 108 environments; 12 of 120 requests failed all 4 attempts).

**The curriculum finds the learner's limit.** Difficulty climbs from level 1 to level 10 (a 15×15 grid with 20 lava cells) by round 13. It then plateaus, with 0–67% of environments solved, because the agent's training budget is fixed at 150 episodes. At the same time, the repair loop needs more generator calls per accepted environment at higher difficulty. Harder levels need a better generator as much as a better learner.

## What doesn't scale yet

- Exact value iteration only works for tiny state spaces. For real environments, the same "does the optimal behaviour match the task?" question needs sampled checks: rollouts of reference policies, adversarial agents searching for unexpected high-reward behaviour, or a second model auditing the reward code.
- The procedural generator simulates LLM failure modes. `LLMGenerator` is implemented, but the results above don't include a benchmark with a real model.
- Next steps: run the loop with a real LLM generator and compare its defect profile to the simulated one; replace exact checks with sampled ones; let the curriculum also steer *which* features the generator adds, not just grid size.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q                # 8 tests
python -m experiments.run_all      # writes results/summary.json and results/results.png
```

To try a real model:

```bash
export ENVLOOP_API_URL="https://<your-endpoint>/chat/completions"
export ENVLOOP_API_KEY="..."
export ENVLOOP_MODEL="gpt-5-mini"
python -c "from envloop import LLMGenerator, generate_valid; r = generate_valid(LLMGenerator(), 3); print(r.accepted.render() if r.accepted else [a.report.issues for a in r.attempts])"
```

## Layout

```
envloop/spec.py        environment spec (JSON in, JSON out)
envloop/env.py         gridworld dynamics
envloop/validate.py    the checks
envloop/generators.py  procedural and LLM generators
envloop/train.py       tabular Q-learning
envloop/loop.py        generate → validate → repair, and the curriculum
experiments/run_all.py every result in this README
prompts/               the LLM generator prompt
```

Built with Claude as a coding partner. MIT licence.
