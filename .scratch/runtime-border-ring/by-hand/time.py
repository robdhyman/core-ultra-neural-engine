"""The time of one draw, before the fix and after. Run by hand:
`uv run python .scratch/runtime-border-ring/by-hand/time.py`.

The tests' document workspace at 960 by 540, one pixel per viewport unit, in
each visual preset: the median of 200 draws, the two renderers taking turns.
"""

import statistics
import time

from common import AFTER, BEFORE, kernel, session, workspace

for preset in ("calm-blue", "warm-paper", "night-teal", "dense-ink"):
    scene = session.frame(kernel.state(), workspace.Conditioning(960, 540, preset), workspace.A_REFERENCE).scene
    taken = {"before": [], "after": []}
    for _ in range(200):
        for name, renderer in (("before", BEFORE), ("after", AFTER)):
            start = time.perf_counter()
            renderer.draw(scene, 1)
            taken[name].append(time.perf_counter() - start)
    print(f"{preset:<11} before {statistics.median(taken['before']) * 1000:.2f} ms | after {statistics.median(taken['after']) * 1000:.2f} ms")
