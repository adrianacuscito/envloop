"""A minimal gridworld built from an EnvSpec.

State = (row, col, collected-bonus bitmask). Non-respawning bonuses pay once;
respawning bonuses pay every time the agent steps on them, which is the
classic reward-hacking loophole the validator is meant to catch.
"""
from __future__ import annotations

from .spec import EnvSpec

ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right


class GridEnv:
    def __init__(self, spec: EnvSpec):
        self.spec = spec
        self.n = spec.size
        self.walls = set(map(tuple, spec.walls))
        self.lava = set(map(tuple, spec.lava))
        self.bonus_index = {tuple(b.cell): i for i, b in enumerate(spec.bonuses)}
        self.n_bonus = len(spec.bonuses)
        self.reset()

    # --- state encoding -------------------------------------------------
    @property
    def n_states(self) -> int:
        return self.n * self.n * (2 ** self.n_bonus)

    def encode(self, pos: tuple[int, int], mask: int) -> int:
        return (pos[0] * self.n + pos[1]) * (2 ** self.n_bonus) + mask

    # --- dynamics ------------------------------------------------------------
    def reset(self) -> int:
        self.pos = tuple(self.spec.start)
        self.mask = 0
        self.t = 0
        return self.encode(self.pos, self.mask)

    def transition(self, pos, mask, action):
        """Pure transition function: (pos, mask, a) -> (pos', mask', reward, done, reached_goal)."""
        r_cfg = self.spec.rewards
        dr, dc = ACTIONS[action]
        nr, nc = pos[0] + dr, pos[1] + dc
        if not (0 <= nr < self.n and 0 <= nc < self.n) or (nr, nc) in self.walls:
            nr, nc = pos  # bump: stay in place
        npos = (nr, nc)
        reward = r_cfg["step"]
        if npos in self.lava:
            return npos, mask, reward + r_cfg["lava"], True, False
        if npos == tuple(self.spec.goal):
            return npos, mask, reward + r_cfg["goal"], True, True
        if npos in self.bonus_index:
            i = self.bonus_index[npos]
            b = self.spec.bonuses[i]
            if b.respawn:
                reward += b.value
            elif not (mask >> i) & 1:
                reward += b.value
                mask |= 1 << i
        return npos, mask, reward, False, False

    def step(self, action: int):
        self.pos, self.mask, reward, done, reached = self.transition(self.pos, self.mask, action)
        self.t += 1
        if self.t >= self.spec.max_steps:
            done = True
        return self.encode(self.pos, self.mask), reward, done, reached
