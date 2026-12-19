"""Checks the AFM-to-EnvSpec conversion without needing the SDK or a Mac."""
from types import SimpleNamespace as NS

from envloop.afm import to_spec
from envloop import validate


def cell(r, c):
    return NS(row=r, col=c)


def test_generated_object_converts_and_validates():
    gen = NS(size=5, start=cell(0, 0), goal=cell(4, 4), walls=[cell(2, 2)], lava=[cell(1, 3)],
             bonuses=[NS(cell=cell(3, 0), value=0.1, respawn=False)],
             rewards=NS(goal=1.0, step=-0.01, lava=-1.0), max_steps=40)
    spec = to_spec(gen, difficulty=1)
    assert spec.start == (0, 0) and spec.goal == (4, 4)
    assert spec.meta["generator"] == "afm-on-device"
    assert validate(spec).ok


def test_out_of_bounds_cells_are_caught():
    gen = NS(size=5, start=cell(0, 0), goal=cell(9, 9), walls=[], lava=[], bonuses=[],
             rewards=NS(goal=1.0, step=-0.01, lava=-1.0), max_steps=40)
    assert validate(to_spec(gen, 1)).issues[0].startswith("schema")


def test_constrained_mode_uses_the_fixed_size():
    gen = NS(start=cell(0, 0), goal=cell(5, 5), walls=[cell(2, 2)], lava=[], bonuses=[],
             rewards=NS(goal=1.0, step=-0.01, lava=-1.0), max_steps=60)
    spec = to_spec(gen, difficulty=1, size=6, generator="afm-on-device-constrained")
    assert spec.size == 6 and spec.meta["generator"] == "afm-on-device-constrained"
    assert validate(spec).ok
