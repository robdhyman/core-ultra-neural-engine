"""Issue #37, by hand: how many chords a corner needs.

Run from the repository root: `uv run python .scratch/runtime-corners/by-hand/chords.py`.
Largest and mean difference from exact cover (4096 points a pixel) of a
rounded rectangle whose corners are n chords each, filled by Qt. Takes about a minute.
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from shapes import arc_polygon, exact, render, rounded  # noqa: E402

box=(6.31,5.72,30.44,22.27)
ns=(4,8,16,32,64,128,256)
print("largest difference from exact cover (4096 points), levels of 255; then mean over edge pixels")
print(f"{'radius':>6}{'scale':>6} | "+" ".join(f"{'n='+str(n):>10}" for n in ns)+" |   square")
worst={n:0 for n in ns}
for r in (0.63,1.4,2.4,3.3,4.0,5.3,6.1,8,9.2,10.9):
    for s in (1,1.5,2,3):
        ex=exact(*box,r,s,4096); row=[]
        for n in ns:
            d=np.abs(render(arc_polygon(*box,r,n),s)-ex); row.append(f"{d.max():5.1f}/{d[(ex>0)&(ex<255)].mean():4.2f}"); worst[n]=max(worst[n],d.max())
        sq=np.abs(render(rounded(*box,0),s)-exact(*box,0,s,4096)).max()
        print(f"{r:>6}{s:>6} | "+" ".join(row)+f" | {sq:5.1f}")
print("worst", worst)
