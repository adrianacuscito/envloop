"""Test each part of the environment schema on its own:  python -m experiments.debug_schema"""
import asyncio
from typing import List

import apple_fm_sdk as fm


@fm.generable("A grid cell")
class CellRanged:
    row: int = fm.guide("Row index", range=(0, 15))
    col: int = fm.guide("Column index", range=(0, 15))


@fm.generable("A grid cell")
class CellPlain:
    row: int = fm.guide("Row index, starting at 0")
    col: int = fm.guide("Column index, starting at 0")


@fm.generable("Positive rewards only")
class FloatsPositiveRange:
    goal: float = fm.guide("Reward for the goal", range=(0.0, 2.0))


@fm.generable("Rewards that can be negative")
class FloatsNegativeRange:
    step: float = fm.guide("Reward per step", range=(-0.1, 0.1))


@fm.generable("Rewards with no range")
class FloatsPlain:
    goal: float = fm.guide("Reward for the goal")
    step: float = fm.guide("Reward per step, usually a small negative number")


@fm.generable("A yes/no flag")
class Flag:
    respawn: bool = fm.guide("True if it pays every visit")


@fm.generable("A nested object")
class Nested:
    start: CellPlain = fm.guide("Where the agent starts")


@fm.generable("A list of nested objects")
class ListOfNested:
    walls: List[CellPlain] = fm.guide("Cells the agent cannot enter")


@fm.generable("A list of ranged nested objects")
class ListOfRanged:
    walls: List[CellRanged] = fm.guide("Cells the agent cannot enter")


@fm.generable("A list of integers")
class ListOfInts:
    rows: List[int] = fm.guide("Row numbers of walls")


TESTS = [CellPlain, CellRanged, FloatsPositiveRange, FloatsNegativeRange, FloatsPlain, Flag,
         Nested, ListOfNested, ListOfRanged, ListOfInts]


async def main():
    for cls in TESTS:
        s = fm.LanguageModelSession(instructions="You fill in small data structures for a 6 x 6 gridworld game.")
        try:
            r = await s.respond("Fill this in with sensible values.", generating=cls)
            print(f"OK    {cls.__name__:22} {r}")
        except Exception as e:
            print(f"FAIL  {cls.__name__:22} {type(e).__name__}: {str(e)[:90]}")


asyncio.run(main())
