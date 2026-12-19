"""Tabular Q-learning, enough to show what an environment actually teaches."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .env import GridEnv
from .spec import EnvSpec


@dataclass
class TrainResult:
    goal_rate: float       # share of greedy evaluation episodes that reach the goal
    mean_return: float    # mean undiscounted return of the greedy policy
    episodes: int


def q_learning(spec: EnvSpec, episodes: int = 400, alpha: float = 0.5, gamma: float = 0.99,
               eps_start: float = 1.0, eps_end: float = 0.05, seed: int = 0) -> tuple[np.ndarray, TrainResult]:
    rng = np.random.default_rng(seed)
    env = GridEnv(spec)
    Q = np.zeros((env.n_states, 4))
    for ep in range(episodes):
        eps = eps_end + (eps_start - eps_end) * max(0.0, 1 - ep / (0.7 * episodes))
        s, done = env.reset(), False
        while not done:
            a = int(rng.integers(4)) if rng.random() < eps else int(np.argmax(Q[s] + 1e-9 * rng.random(4)))
            s2, r, done, _ = env.step(a)
            target = r if done else r + gamma * Q[s2].max()
            Q[s, a] += alpha * (target - Q[s, a])
            s = s2
    return Q, evaluate(spec, Q, episodes)


def evaluate(spec: EnvSpec, Q: np.ndarray, episodes_trained: int, runs: int = 1) -> TrainResult:
    env = GridEnv(spec)
    reached_count, returns = 0, []
    for _ in range(runs):  # the env and greedy policy are deterministic, so one run is enough
        s, done, ret, reached = env.reset(), False, 0.0, False
        while not done:
            s, r, done, reached = env.step(int(np.argmax(Q[s])))
            ret += r
        reached_count += int(reached)
        returns.append(ret)
    return TrainResult(reached_count / runs, float(np.mean(returns)), episodes_trained)
