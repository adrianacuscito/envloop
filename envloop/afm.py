"""Generator backed by Apple's on-device foundation model (AFM).

Uses the Foundation Models SDK for Python (`pip install apple-fm-sdk`), which needs
macOS 26+, Xcode 26+, Python 3.10+ and Apple Intelligence turned on.

Guided generation makes the model fill in a typed structure, so the output always
*parses*. Whether it is a *good* environment (solvable, not trivial, reward aligned
with the goal) is exactly what `validate()` then checks. The guide ranges here are
deliberately loose (the step reward is unconstrained, cells may fall outside a small
grid) so the experiment measures the model's own judgement, not the schema's.

With `constrained=True` the bounds move from the prompt into the decoding grammar
instead: the schema is rebuilt for each grid size, so every row and column index is
limited to 0..N-1 while the model is generating, and the grid size is fixed by the
code rather than chosen by the model. Comparing the two modes measures how much of
the model's failure rate is a constraint it was *told* about but not *held* to.
Note: float guides with a negative bound make on-device generation fail, so the
step and lava rewards carry no range.
"""
import asyncio
from pathlib import Path
from typing import Any, List, Optional

from .spec import Bonus, EnvSpec

PROMPT = (Path(__file__).parent.parent / "prompts" / "env_generator.md").read_text()


def size_for(difficulty: int) -> int:
    return min(5 + difficulty, 16)


def to_spec(gen: Any, difficulty: int, size: Optional[int] = None,
            generator: str = "afm-on-device") -> EnvSpec:
    """Convert a generated object (attribute access) into an EnvSpec.

    `size` overrides the generated size (constrained mode, where the code fixes it)."""
    cell = lambda c: (int(c.row), int(c.col))  # noqa: E731
    return EnvSpec(
        size=int(gen.size) if size is None else size,
        start=cell(gen.start),
        goal=cell(gen.goal),
        walls=[cell(c) for c in gen.walls],
        lava=[cell(c) for c in gen.lava],
        bonuses=[Bonus(cell(b.cell), float(b.value), bool(b.respawn)) for b in gen.bonuses],
        rewards={"goal": float(gen.rewards.goal), "step": float(gen.rewards.step), "lava": float(gen.rewards.lava)},
        max_steps=int(gen.max_steps),
        meta={"difficulty": difficulty, "injected": None, "generator": generator},
    )


def _schema(n: Optional[int] = None):
    """Build the generable classes lazily, so envloop imports without the SDK.

    n=None: loose schema (the model chooses the size; cells may fall outside it).
    n=int:  constrained schema for an n x n grid (indices limited to 0..n-1, no size field).
    """
    import apple_fm_sdk as fm

    hi = 15 if n is None else n - 1

    @fm.generable("A cell on the grid, given by 0-based row and column")
    class Cell:
        row: int = fm.guide("Row index, starting at 0", range=(0, hi))
        col: int = fm.guide("Column index, starting at 0", range=(0, hi))

    @fm.generable("A bonus cell the agent can collect")
    class GenBonus:
        cell: Cell = fm.guide("Where the bonus is")
        value: float = fm.guide("Reward for collecting it", range=(0.0, 1.0))
        respawn: bool = fm.guide("True if it pays again every time the agent steps on it")

    @fm.generable("The reward function")
    class GenRewards:
        goal: float = fm.guide("Reward for reaching the goal", range=(0.0, 2.0))
        # No ranges here: on-device guided generation fails on float ranges with a negative bound.
        step: float = fm.guide("Reward added on every step, usually a small negative number like -0.01")
        lava: float = fm.guide("Reward for stepping on lava, a negative number like -1.0")

    if n is None:
        @fm.generable("A gridworld environment for training a reinforcement learning agent")
        class GenEnv:
            size: int = fm.guide("Grid side length N; the grid is N x N", range=(3, 16))
            start: Cell = fm.guide("Where the agent starts")
            goal: Cell = fm.guide("The cell the agent must reach")
            walls: List[Cell] = fm.guide("Cells the agent cannot enter")
            lava: List[Cell] = fm.guide("Cells that end the episode with the lava reward")
            bonuses: List[GenBonus] = fm.guide("Optional bonus cells, at most 4")
            rewards: GenRewards = fm.guide("The reward function")
            max_steps: int = fm.guide("Episode length limit", range=(5, 300))
    else:
        @fm.generable(f"A {n} x {n} gridworld environment for training a reinforcement learning agent")
        class GenEnv:
            start: Cell = fm.guide("Where the agent starts")
            goal: Cell = fm.guide("The cell the agent must reach")
            walls: List[Cell] = fm.guide("Cells the agent cannot enter")
            lava: List[Cell] = fm.guide("Cells that end the episode with the lava reward")
            bonuses: List[GenBonus] = fm.guide("Optional bonus cells, at most 4")
            rewards: GenRewards = fm.guide("The reward function")
            max_steps: int = fm.guide("Episode length limit", range=(5, 300))

    return fm, GenEnv


class AFMGenerator:
    def __init__(self, constrained: bool = False):
        self.constrained = constrained
        fm, loose = _schema()
        self.fm = fm
        self._schemas = {None: loose}
        model = fm.SystemLanguageModel()
        ok, reason = model.is_available()
        if not ok:
            try:
                name = fm.SystemLanguageModelUnavailableReason(reason).name
            except Exception:
                name = repr(reason)
            hints = {"MODEL_NOT_READY": "the model is still downloading; wait and try again",
                     "APPLE_INTELLIGENCE_NOT_ENABLED": "turn on Apple Intelligence in System Settings",
                     "DEVICE_NOT_ELIGIBLE": "this Mac can't run the on-device model"}
            raise RuntimeError(f"Apple's on-device model is not available: {name} ({hints.get(name, 'unknown reason')})")
        self.calls = 0

    async def _generate(self, difficulty: int, feedback: Optional[str]):
        session = self.fm.LanguageModelSession(instructions=PROMPT)
        n = size_for(difficulty)
        prompt = (f"Design one environment at difficulty {difficulty}: a {n} x {n} grid with about "
                  f"{int(n * n * min(0.08 + 0.03 * difficulty, 0.3))} walls and {min(2 * difficulty, 30)} lava cells. "
                  f"All cells must be inside the grid (rows and columns 0 to {n - 1}).")
        if feedback:
            prompt += f"\nYour previous attempt failed automatic validation: {feedback}. Fix exactly these issues."
        return await session.respond(prompt, generating=self._schema_for(n))

    def _schema_for(self, n: int):
        key = n if self.constrained else None
        if key not in self._schemas:
            self._schemas[key] = _schema(key)[1]
        return self._schemas[key]

    def generate(self, difficulty: int, feedback: Optional[str] = None) -> EnvSpec:
        self.calls += 1
        gen = asyncio.run(self._generate(difficulty, feedback))
        if self.constrained:
            return to_spec(gen, difficulty, size=size_for(difficulty), generator="afm-on-device-constrained")
        return to_spec(gen, difficulty)
