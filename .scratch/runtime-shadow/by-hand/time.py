"""By hand: the time of one draw, by way of drawing a shadow (issue #46).

Run from the repository: uv run python .scratch/runtime-shadow/by-hand/time.py [rounds] [way ...]

The tests' document workspace at 960 by 540 as each visual preset draws it,
through `runtime_renderer.draw` at half a pixel, one pixel and two pixels
per unit. Every way draws once in each round, in an order shuffled anew for
each round, so that whatever else the machine is doing, and whatever one
way leaves behind for the next, falls on all of them alike. The median of
the rounds, in milliseconds.

"the renderer as it is" is `runtime_renderer._draw_shadow` untouched; the
others are in `ways.py`.
"""

from __future__ import annotations

import os
import random
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests"))
import test_scene_session as workspace  # noqa: E402
import ways  # noqa: E402

from core_ultra import runtime_renderer  # noqa: E402
from core_ultra.kernel import Kernel  # noqa: E402

PRESETS = ("calm-blue", "warm-paper", "night-teal", "dense-ink")
SCALES = (0.5, 1, 2)


def main() -> None:
    arguments = sys.argv[1:]
    rounds = int(arguments.pop(0)) if arguments and arguments[0].isdigit() else 60
    chosen = {"the renderer as it is": None, **ways.WAYS}
    if arguments:
        chosen = {name: way for name, way in chosen.items() if name in arguments}

    kernel = Kernel(Path(tempfile.mkdtemp()) / "application.sqlite")
    workspace.fill_workspace(kernel)
    session = workspace.SceneSession()
    scenes = {preset: session.frame(kernel.state(), workspace.Conditioning(960, 540, preset), workspace.A_REFERENCE).scene for preset in PRESETS}

    print(f"One draw of the tests' workspace at 960 by 540, median of {rounds} rounds, milliseconds. Load average at the start: {os.getloadavg()[0]:.1f}")
    print(f"{'way':<38} | " + " | ".join(f"{preset} at {scale:g}" for preset in PRESETS for scale in SCALES))
    times: dict[tuple[str, str, float], list[float]] = {}
    for preset in PRESETS:
        for scale in SCALES:
            for name, way in chosen.items():  # once unmeasured: outlines and glyphs are kept after a first draw
                with ways.drawing_with(way or runtime_renderer._draw_shadow):
                    runtime_renderer.draw(scenes[preset], scale)
            order, shuffle = list(chosen.items()), random.Random(46).shuffle
            for _ in range(rounds):
                # A new order each round: what a way leaves behind for the next (the counted
                # way's large arrays cost the draw after it half a millisecond) falls on each in turn.
                shuffle(order)
                for name, way in order:
                    with ways.drawing_with(way or runtime_renderer._draw_shadow):
                        started = time.perf_counter()
                        runtime_renderer.draw(scenes[preset], scale)
                        times.setdefault((name, preset, scale), []).append((time.perf_counter() - started) * 1000)
    for name in chosen:
        print(f"{name:<38} | " + " | ".join(f"{np.median(times[(name, preset, scale)]):6.2f}" for preset in PRESETS for scale in SCALES))
    print(f"Load average at the end: {os.getloadavg()[0]:.1f}")


if __name__ == "__main__":
    main()
