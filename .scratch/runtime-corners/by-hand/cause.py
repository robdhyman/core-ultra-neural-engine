"""Issue #37, by hand: what Qt does with a rounded rectangle's corner curve.

Run from the repository root: `uv run python .scratch/runtime-corners/by-hand/cause.py`.
For each radius and scale it fills one opaque rounded rectangle and prints the
largest difference, in levels of 255: Qt's own curve against exact cover; the
true arcs cut into 256 chords a corner; Qt's curve cut into 256 chords before
Qt sees it; and Qt's own curve against the same curve cut into n chords at
equal steps, where 0 means the two images are the same pixels.
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from shapes import arc_polygon, bezier_polygon, exact, render, rounded  # noqa: E402

box=(6.31,5.72,30.44,22.27)
print(f"{'radius':>6}{'scale':>6} | {'Qt curve vs exact':>18} | {'fine arc polygon':>17} | {'fine bezier poly':>17} | chords n: Qt curve vs Qt n-chord polygon (largest)")
for r in (0.63,1.4,2.4,3.3,4.0,5.3,6.1,9.2,10.9):
    for s in (1,2,3):
        ex=exact(*box,r,s); a=render(rounded(*box,r),s)
        b=render(arc_polygon(*box,r,256),s); c=render(bezier_polygon(rounded(*box,r),256),s)
        match=" ".join(f"{n}:{np.abs(a-render(bezier_polygon(rounded(*box,r),n),s)).max():.0f}" for n in (1,2,4,8,16,32))
        print(f"{r:>6}{s:>6} | {np.abs(a-ex).max():>18.1f} | {np.abs(b-ex).max():>17.1f} | {np.abs(c-ex).max():>17.1f} | {match}")
