"""The agent-driven loop: generate -> validate -> repair -> train -> adjust difficulty."""
from __future__ import annotations

from dataclasses import dataclass, field

from .spec import EnvSpec
from .train import q_learning
from .validate import Report, validate


@dataclass
class Attempt:
    spec: EnvSpec
    report: Report


@dataclass
class LoopResult:
    accepted: EnvSpec | None
    attempts: list[Attempt] = field(default_factory=list)


def generate_valid(generator, difficulty: int, max_attempts: int = 4) -> LoopResult:
    """Ask the generator for an environment, feeding validator issues back until it passes."""
    result, feedback = LoopResult(None), None
    for _ in range(max_attempts):
        spec = generator.generate(difficulty, feedback)
        report = validate(spec)
        result.attempts.append(Attempt(spec, report))
        if report.ok:
            result.accepted = spec
            return result
        feedback = report.feedback()
    return result


def curriculum(generator, rounds: int = 12, envs_per_round: int = 4, promote_at: float = 0.75,
               episodes: int = 400, seed: int = 0) -> list[dict]:
    """Raise difficulty when the learner solves most environments at the current level."""
    difficulty, history = 1, []
    for rnd in range(rounds):
        solved, n_ok, n_attempts = 0, 0, 0
        for k in range(envs_per_round):
            res = generate_valid(generator, difficulty)
            n_attempts += len(res.attempts)
            if res.accepted is None:
                continue
            n_ok += 1
            _, tr = q_learning(res.accepted, episodes=episodes, seed=seed + 100 * rnd + k)
            solved += int(tr.goal_rate == 1.0)
        rate = solved / max(n_ok, 1)
        history.append({"round": rnd, "difficulty": difficulty, "solve_rate": rate,
                        "accepted": n_ok, "generator_calls": n_attempts})
        if rate >= promote_at:
            difficulty += 1
    return history
