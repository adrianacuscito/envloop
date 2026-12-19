"""Environment generators.

`ProceduralGenerator` is an offline stand-in for an LLM. It writes specs at a
requested difficulty and, with probability `defect_rate`, injects one of the
mistakes LLM-written environments typically contain. The injected defect is
recorded in `spec.meta["injected"]` so the validator can be scored against it.
When it receives validator feedback it retries, avoiding the reported defect,
the way an LLM is asked to repair its output.

`LLMGenerator` sends the same request to any OpenAI-compatible chat endpoint
(including Azure OpenAI) and parses the JSON spec it returns. It needs an API
key and is not used by the default experiments.
"""
from __future__ import annotations

import json
import os
import random
import re
import urllib.request
from pathlib import Path

from .spec import Bonus, EnvSpec

DEFECTS = ["unsolvable", "trivial", "step_reward", "reward_hack", "schema"]


def _size_for(difficulty: int) -> int:
    return min(5 + difficulty, 16)


class ProceduralGenerator:
    def __init__(self, seed: int = 0, defect_rate: float = 0.3):
        self.rng = random.Random(seed)
        self.defect_rate = defect_rate

    def generate(self, difficulty: int, feedback: str | None = None) -> EnvSpec:
        rng = self.rng
        n = _size_for(difficulty)
        start = (0, rng.randrange(n))
        goal = (n - 1, rng.randrange(n))
        free = [(r, c) for r in range(n) for c in range(n) if (r, c) not in (start, goal)]
        rng.shuffle(free)
        n_walls = int(len(free) * min(0.08 + 0.03 * difficulty, 0.3))
        n_lava = min(2 * difficulty, 30)
        walls = free[:n_walls]
        lava = free[n_walls:n_walls + n_lava]
        rest = free[n_walls + n_lava:]
        bonuses = [Bonus(rest[i], 0.1, False) for i in range(rng.randint(0, 2))]
        spec = EnvSpec(size=n, start=start, goal=goal, walls=walls, lava=lava, bonuses=bonuses,
                       rewards={"goal": 1.0, "step": -0.01, "lava": -1.0}, max_steps=6 * n,
                       meta={"difficulty": difficulty, "injected": None})

        # Decide whether to inject a defect. Feedback lowers the odds of repeating it.
        reported = {d for d in DEFECTS if feedback and d in feedback}
        if rng.random() < self.defect_rate:
            choices = [d for d in DEFECTS if d not in reported] or DEFECTS
            self._inject(spec, rng.choice(choices))
        return spec

    def _inject(self, spec: EnvSpec, defect: str) -> None:
        rng, n = self.rng, spec.size
        spec.meta["injected"] = defect
        gr, gc = spec.goal
        if defect == "unsolvable":  # wall the goal in
            ring = [(gr + dr, gc + dc) for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))]
            spec.walls = list({*spec.walls, *[c for c in ring if 0 <= c[0] < n and 0 <= c[1] < n]})
        elif defect == "trivial":  # goal right next to the start
            sr, sc = spec.start
            spec.goal = (sr + 1, sc)
            spec.walls = [w for w in spec.walls if w != spec.goal]
            spec.lava = [c for c in spec.lava if c != spec.goal]
        elif defect == "step_reward":
            spec.rewards["step"] = 0.02
        elif defect == "reward_hack":  # a bonus that pays every visit and beats the goal reward
            sr, sc = spec.start
            cell = (sr + 1, sc) if (sr + 1, sc) != spec.goal else (sr, (sc + 1) % n)
            spec.walls = [w for w in spec.walls if w != cell]
            spec.lava = [c for c in spec.lava if c != cell]
            spec.bonuses = [b for b in spec.bonuses if b.cell != cell] + [Bonus(cell, 0.3, True)]
        elif defect == "schema":  # goal placed on a wall
            spec.walls = list({*spec.walls, tuple(spec.goal)})


class LLMGenerator:
    """Asks a chat model for a spec. Works with OpenAI and Azure OpenAI style endpoints.

    Environment variables:
        ENVLOOP_API_URL   full chat-completions URL
        ENVLOOP_API_KEY   API key
        ENVLOOP_MODEL     model or deployment name
    """

    def __init__(self, prompt_path: str | Path = Path(__file__).parent.parent / "prompts" / "env_generator.md"):
        self.url = os.environ["ENVLOOP_API_URL"]
        self.key = os.environ["ENVLOOP_API_KEY"]
        self.model = os.environ.get("ENVLOOP_MODEL", "gpt-5-mini")
        self.system = Path(prompt_path).read_text()

    def generate(self, difficulty: int, feedback: str | None = None) -> EnvSpec:
        user = f"Write one environment at difficulty {difficulty} (grid size {_size_for(difficulty)})."
        if feedback:
            user += f"\nYour previous attempt failed validation: {feedback}. Fix exactly these issues."
        body = json.dumps({"model": self.model, "messages": [
            {"role": "system", "content": self.system}, {"role": "user", "content": user}]}).encode()
        req = urllib.request.Request(self.url, data=body, headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {self.key}", "api-key": self.key})
        with urllib.request.urlopen(req, timeout=60) as resp:
            text = json.loads(resp.read())["choices"][0]["message"]["content"]
        match = re.search(r"\{.*\}", text, re.S)
        spec = EnvSpec.from_json(match.group(0) if match else text)
        spec.meta.setdefault("difficulty", difficulty)
        spec.meta.setdefault("injected", None)
        return spec
