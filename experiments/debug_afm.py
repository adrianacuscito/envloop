"""Find out why AFM generation fails, step by step:  python -m experiments.debug_afm"""
import asyncio
import traceback

import apple_fm_sdk as fm

from envloop.afm import PROMPT, _schema


def show(label, e):
    print(f"\n--- {label} FAILED: {type(e).__name__}")
    print("message:", e)
    print("args:", getattr(e, "args", None))
    for k, v in getattr(e, "__dict__", {}).items():
        print(f"{k}: {v!r}")
    traceback.print_exc(limit=2)


async def main():
    model = fm.SystemLanguageModel()
    print("available:", model.is_available())

    # 1. Plain text, no schema
    try:
        s = fm.LanguageModelSession()
        r = await s.respond("Reply with the word ready.")
        print("1. plain text OK:", str(r)[:80])
    except Exception as e:
        show("1. plain text", e)

    _, GenEnv = _schema()

    # 2. Full schema, short instructions
    try:
        s = fm.LanguageModelSession(instructions="You design small gridworld environments.")
        r = await s.respond("Design one 6 x 6 gridworld with 3 walls and 2 lava cells.", generating=GenEnv)
        print("2. schema, short instructions OK:", r)
    except Exception as e:
        show("2. schema, short instructions", e)

    # 3. Full schema with the real prompt file (what run_afm does)
    try:
        s = fm.LanguageModelSession(instructions=PROMPT)
        r = await s.respond("Design one environment at difficulty 1: a 6 x 6 grid with about 3 walls and 2 lava cells.",
                            generating=GenEnv)
        print("3. schema, full prompt OK:", r)
    except Exception as e:
        show("3. schema, full prompt", e)


asyncio.run(main())
