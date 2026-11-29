"""The time of one draw, before the fixes of issues #40 and #41 and after, and with each alone. Run by hand:
`uv run python .scratch/runtime-border-ring/by-hand/time.py`.

The tests' document workspace at 960 by 540, one pixel per viewport unit, in
each visual preset: the median of 200 draws, the renderers taking turns.
"""

import statistics
import time

from common import AFTER, BEFORE, BORDERS_ONLY, TEXT_ONLY, kernel, session, workspace

for preset in ("calm-blue", "warm-paper", "night-teal", "dense-ink"):
    scene = session.frame(kernel.state(), workspace.Conditioning(960, 540, preset), workspace.A_REFERENCE).scene
    renderers = {"before": BEFORE, "borders alone": BORDERS_ONLY, "text alone": TEXT_ONLY, "both": AFTER}
    taken = {name: [] for name in renderers}
    for _ in range(200):
        for name, renderer in renderers.items():
            start = time.perf_counter()
            renderer.draw(scene, 1)
            taken[name].append(time.perf_counter() - start)
    print(f"{preset:<11} " + " | ".join(f"{name} {statistics.median(values) * 1000:.2f} ms" for name, values in taken.items()))
