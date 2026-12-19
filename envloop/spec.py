"""Environment specification: the JSON an agent (LLM or procedural) writes.

A spec describes a small gridworld:
    size        grid side length N (N x N)
    start       [row, col]
    goal        [row, col]
    walls       list of [row, col] cells the agent cannot enter
    lava        list of [row, col] cells that end the episode with a penalty
    bonuses     list of {"cell": [row, col], "value": float, "respawn": bool}
    rewards     {"goal": float, "step": float, "lava": float}
    max_steps   episode length limit
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Any

Cell = tuple[int, int]


@dataclass
class Bonus:
    cell: Cell
    value: float
    respawn: bool = False


@dataclass
class EnvSpec:
    size: int
    start: Cell
    goal: Cell
    walls: list[Cell] = field(default_factory=list)
    lava: list[Cell] = field(default_factory=list)
    bonuses: list[Bonus] = field(default_factory=list)
    rewards: dict[str, float] = field(default_factory=lambda: {"goal": 1.0, "step": -0.01, "lava": -1.0})
    max_steps: int = 100
    meta: dict[str, Any] = field(default_factory=dict)  # generator notes, never read by the env

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "EnvSpec":
        return EnvSpec(
            size=int(d["size"]),
            start=tuple(d["start"]),
            goal=tuple(d["goal"]),
            walls=[tuple(c) for c in d.get("walls", [])],
            lava=[tuple(c) for c in d.get("lava", [])],
            bonuses=[Bonus(tuple(b["cell"]), float(b["value"]), bool(b.get("respawn", False)))
                     for b in d.get("bonuses", [])],
            rewards={"goal": 1.0, "step": -0.01, "lava": -1.0, **d.get("rewards", {})},
            max_steps=int(d.get("max_steps", 100)),
            meta=dict(d.get("meta", {})),
        )

    @staticmethod
    def from_json(text: str) -> "EnvSpec":
        return EnvSpec.from_dict(json.loads(text))

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["bonuses"] = [{"cell": list(b.cell), "value": b.value, "respawn": b.respawn} for b in self.bonuses]
        for k in ("start", "goal"):
            d[k] = list(d[k])
        for k in ("walls", "lava"):
            d[k] = [list(c) for c in d[k]]
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    def render(self) -> str:
        grid = [["." for _ in range(self.size)] for _ in range(self.size)]
        for r, c in self.walls:
            if 0 <= r < self.size and 0 <= c < self.size:
                grid[r][c] = "#"
        for r, c in self.lava:
            if 0 <= r < self.size and 0 <= c < self.size:
                grid[r][c] = "~"
        for b in self.bonuses:
            r, c = b.cell
            if 0 <= r < self.size and 0 <= c < self.size:
                grid[r][c] = "+"
        for (r, c), ch in ((self.start, "S"), (self.goal, "G")):
            if 0 <= r < self.size and 0 <= c < self.size:
                grid[r][c] = ch
        return "\n".join("".join(row) for row in grid)
