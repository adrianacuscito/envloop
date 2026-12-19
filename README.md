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

## Real generator: Apple's on-device foundation model

`envloop/afm.py` asks Apple's on-device foundation model for environments through the [Foundation Models SDK for Python](https://apple.github.io/python-apple-fm-sdk), using guided generation (`@generable` classes), so every response parses into an environment. `python -m experiments.run_afm` generated 30 environments, 6 at each of 5 difficulty levels, with up to 4 attempts each and the same checks and repair feedback as above. Run on a MacBook Pro with macOS 27 in about 17 minutes; raw output in `results/afm_summary.json`.

| Level | Requested grid | Valid on first try | Accepted after repair | Model calls |
|---|---|---|---|---|
| 1 | 6 × 6 | 5 / 6 | 6 / 6 | 7 |
| 2 | 7 × 7 | 3 / 6 | 5 / 6 | 14 |
| 3 | 8 × 8 | 3 / 6 | 6 / 6 | 13 |
| 4 | 9 × 9 | 1 / 6 | 3 / 6 | 18 |
| 5 | 10 × 10 | 1 / 6 | 1 / 6 | 21 |
| **All** | | **13 / 30 (43%)** | **21 / 30 (70%)** | **73** |

**Guided generation guarantees the format, not the meaning.** Every response parsed into a valid structure, yet 57% of first attempts failed a check.

**Every mistake was spatial.** The 17 first-try failures were 14 schema errors (cells outside the grid, or the start or goal placed on an obstacle) and 3 unsolvable maps. There were no positive step rewards, respawning bonuses or trivial layouts. The model followed the reward rules in the prompt but struggled with geometry, the opposite of the simulated generator's mix, where reward hacks were a fifth of the injected defects. Checks have to be built from the real generator's errors, not assumed ones.

**Quality collapses with difficulty.** First-try validity falls from 83% at level 1 to 17% at level 5. Repair rescues most environments up to level 3 and very few after, while the calls needed per environment keep rising.

**What passes is good training data.** 20 of the 21 accepted environments (95%) trained a policy that reaches the goal.

### Telling the model vs holding it to it

In the run above, the grid bounds were only in the prompt ("rows and columns 0 to 9"). `python -m experiments.run_afm --constrained` moves them into the decoding grammar: the schema is rebuilt for each grid size, so the model can't emit an index outside the grid, and the code fixes the size instead of the model choosing it. Same prompt, checks, repair loop and 30 environments; raw output in `results/afm_constrained_summary.json`.

| | Bounds in the prompt | Bounds in the grammar |
|---|---|---|
| Valid on first try | 13 / 30 (43%) | 17 / 30 (57%) |
| Accepted after repair | 21 / 30 (70%) | 25 / 30 (83%) |
| Model calls per accepted environment | 3.48 | 2.52 |
| First try valid, levels 2–3 | 6 / 12 | 12 / 12 |
| First try valid, levels 4–5 | 2 / 12 | 0 / 12 |

**The grammar removed one kind of error entirely: no cell landed outside the grid.** Every remaining schema failure is *relational*: a start or goal on a wall, on lava or on each other. A per-field grammar can't express "this cell must differ from those cells", so those still need checks.

**Relational errors grow with the grid.** At levels 4 and 5 (9 × 9 and 10 × 10 grids, with 24–33 walls and lava cells requested) nothing passed on the first try, and repair from text feedback was slow: 44 calls for 7 accepted environments. The model rarely fixes an overlap when told about it.

**Trainability is a separate question.** 22 of the 25 accepted environments trained a policy to the goal; the misses were at level 5, where 400 Q-learning episodes are tight for a 10 × 10 grid. Every accepted environment is solvable by construction, so this is the training budget, not the generator.

With 30 environments per mode these are directional results, not precise rates; the level 4–5 first-try difference in particular is within noise.

**Two practical notes.** On this setup, any float guide with a negative bound (for example `range=(-0.1, 0.1)`) made every guided generation fail with a token-generation error; `experiments/debug_schema.py` reproduces it, so the step and lava rewards carry no range. In a smaller pilot run, one call also exceeded the on-device model's context window. And in the schema test, asked to fill in a list of walls for a 6 × 6 grid with no other guidance, the model listed all 36 cells.

## What doesn't scale yet

- Exact value iteration only works for tiny state spaces. For real environments, the same "does the optimal behaviour match the task?" question needs sampled checks: rollouts of reference policies, adversarial agents searching for unexpected high-reward behaviour, or a second model auditing the reward code.
- The main experiments use a simulated generator, and the run with Apple's model is small (30 environments). It's enough to show that the real error profile differs from the simulated one, not to estimate rates precisely.
- Next steps: a larger run with Apple's model; fix relational errors (obstacles on the start or goal) in code rather than by re-asking the model, and compare; replace exact checks with sampled ones; let the curriculum also steer *which* features the generator adds, not just grid size.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q                # 11 tests
python -m experiments.run_all      # writes results/summary.json and results/results.png
```

To run it with Apple's on-device foundation model (macOS 26+, Xcode 26+, Python 3.10+, Apple Intelligence turned on):

```bash
pip install apple-fm-sdk
python -m experiments.run_afm                # 6 environments per level; --per-level 2 for a quick test
python -m experiments.run_afm --constrained  # grid bounds enforced by the decoding grammar
```

To try any OpenAI-compatible model:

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
envloop/afm.py         generator using Apple's on-device foundation model
envloop/train.py       tabular Q-learning
envloop/loop.py        generate → validate → repair, and the curriculum
experiments/run_all.py every simulated-generator result in this README
experiments/run_afm.py the Apple on-device model run
experiments/debug_*.py diagnostics for the Foundation Models SDK
prompts/               the LLM generator prompt
```

Built with Claude as a coding partner. MIT licence.
