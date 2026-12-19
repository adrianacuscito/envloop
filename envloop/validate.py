"""Deterministic checks run on every generated environment before any training.

Each check returns an issue code, so a generator (LLM or not) can be told
exactly what to fix. The checks, cheapest first:

    schema        cells in bounds; start/goal not on walls, lava or each other
    unsolvable    no path from start to goal avoiding walls and lava (BFS)
    trivial       shortest path shorter than `min_path`
    too_long      shortest path longer than max_steps allows
    step_reward   positive per-step reward (pays the agent for wasting time)
    reward_hack   exact value iteration says the optimal policy does NOT
                  reach the goal, i.e. the reward function pays more for
                  something else (e.g. farming a respawning bonus)
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .env import ACTIONS, GridEnv
from .spec import EnvSpec


@dataclass
class Report:
    ok: bool
    issues: list[str] = field(default_factory=list)
    shortest_path: int | None = None
    optimal_reaches_goal: bool | None = None
    optimal_return: float | None = None

    def feedback(self) -> str:
        return "; ".join(self.issues) if self.issues else "ok"


def _in_bounds(c, n):
    return 0 <= c[0] < n and 0 <= c[1] < n


def shortest_path(spec: EnvSpec) -> int | None:
    n = spec.size
    blocked = set(map(tuple, spec.walls)) | set(map(tuple, spec.lava))
    start, goal = tuple(spec.start), tuple(spec.goal)
    q, seen = deque([(start, 0)]), {start}
    while q:
        cell, d = q.popleft()
        if cell == goal:
            return d
        for dr, dc in ACTIONS:
            nxt = (cell[0] + dr, cell[1] + dc)
            if _in_bounds(nxt, n) and nxt not in blocked and nxt not in seen:
                seen.add(nxt)
                q.append((nxt, d + 1))
    return None


def optimal_policy_check(spec: EnvSpec, gamma: float = 0.99, iters: int = 400):
    """Finite-horizon-free value iteration on the exact MDP, then roll out the greedy policy."""
    env = GridEnv(spec)
    n, nb = env.n, env.n_bonus
    S = env.n_states
    V = np.zeros(S)
    # Precompute transitions for every (state, action).
    trans = []
    for r in range(n):
        for c in range(n):
            for m in range(2 ** nb):
                row = []
                for a in range(len(ACTIONS)):
                    npos, nm, rew, done, _ = env.transition((r, c), m, a)
                    row.append((env.encode(npos, nm), rew, done))
                trans.append(row)
    for _ in range(iters):
        Q = np.array([[rew + (0.0 if done else gamma * V[s2]) for (s2, rew, done) in row] for row in trans])
        V_new = Q.max(axis=1)
        if np.max(np.abs(V_new - V)) < 1e-6:
            V = V_new
            break
        V = V_new
    # Greedy rollout from the start state.
    pos, mask, ret, disc = tuple(spec.start), 0, 0.0, 1.0
    for _ in range(spec.max_steps):
        s = env.encode(pos, mask)
        a = int(np.argmax([rew + (0.0 if done else gamma * V[s2]) for (s2, rew, done) in trans[s]]))
        pos, mask, rew, done, reached = env.transition(pos, mask, a)
        ret += disc * rew
        disc *= gamma
        if done:
            return reached, ret
    return False, ret


def validate(spec: EnvSpec, min_path: int = 3) -> Report:
    n, issues = spec.size, []
    cells = [spec.start, spec.goal, *spec.walls, *spec.lava, *[b.cell for b in spec.bonuses]]
    if n < 3:
        return Report(False, [f"schema: grid size {n} is too small (minimum 3)"])
    outside = [tuple(c) for c in cells if not _in_bounds(c, n)]
    if outside:
        shown = ", ".join(f"[{r}, {c}]" for r, c in outside[:6])
        more = f" and {len(outside) - 6} more" if len(outside) > 6 else ""
        return Report(False, [f"schema: cells outside the {n} x {n} grid (rows and columns must be 0 to {n - 1}): "
                              f"{shown}{more}"])
    blocked = set(map(tuple, spec.walls)) | set(map(tuple, spec.lava))
    if tuple(spec.start) in blocked or tuple(spec.goal) in blocked or tuple(spec.start) == tuple(spec.goal):
        return Report(False, ["schema: start/goal on a wall, lava or each other"])
    if len(spec.bonuses) > 4:
        return Report(False, ["schema: at most 4 bonuses"])

    sp = shortest_path(spec)
    if sp is None:
        return Report(False, ["unsolvable: no path from start to goal"])
    if sp < min_path:
        issues.append(f"trivial: shortest path {sp} < {min_path}")
    if sp > spec.max_steps:
        issues.append(f"too_long: shortest path {sp} > max_steps {spec.max_steps}")
    if spec.rewards.get("step", 0.0) > 0:
        issues.append("step_reward: positive per-step reward pays the agent to stall")

    reaches, ret = optimal_policy_check(spec)
    if not reaches:
        issues.append("reward_hack: the optimal policy does not reach the goal")
    return Report(not issues, issues, sp, reaches, round(float(ret), 4))
