"""How fine the chords of a glyph's curves need to be. Run by hand:
`uv run python .scratch/runtime-border-ring/by-hand/flatness.py`.

The tests' workspace with its second document open, every text black on
white as in `glyphs.py`, at four scales. For each flatness, in reference
units: the largest difference from exact glyph cover over the twelve texts
(1024 points a pixel), the points in the outline of the body's first line,
the time to shape the twelve texts' lines for the first time, and the median
time of a draw of the whole workspace as the preset draws it. The first row is
the renderer and the typography as they were before the fix.
"""

import statistics
import time

import numpy as np
from common import AFTER, BEFORE, kernel, session, workspace

from core_ultra import typography

WHITE, BLACK = [1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0]
kernel.open_document(2)
plain = session.frame(kernel.state(), workspace.CONDITIONING, workspace.A_REFERENCE)
texts = [(line, element.style.type_weight) for element in plain.scene.elements if element.bound is not None and element.bound.text for line in element.bound.text.split("\n")]

def a_draw(renderer):
    taken = []
    for _ in range(100):
        start = time.perf_counter()
        renderer.draw(plain.scene, 1)
        taken.append(time.perf_counter() - start)
    return statistics.median(taken) * 1000


before = BEFORE.typography.shape(workspace.BODY.split("\n")[0], 400.0).outline.elementCount()
print("flatness | largest difference at scales 0.5, 1, 2, 3.5 | points in one line | shaping, ms | a draw, ms")
print(f"before   | see glyphs.py                                 | {before:>6} |        | {a_draw(BEFORE):.2f}")
for flatness in (1 / 4, 1 / 16, 1 / 64, 1 / 256, 1 / 1024):
    typography.CURVE_FLATNESS = flatness
    typography.shape.cache_clear()
    start = time.perf_counter()
    for line, weight in texts:
        typography.shape(line, weight)
    shaping = time.perf_counter() - start
    points = typography.shape(workspace.BODY.split("\n")[0], 400.0).outline.elementCount()
    largest = []
    for scale in (0.5, 1, 2, 3.5):
        frame = session.frame(kernel.state(), workspace.CONDITIONING, workspace.A_REFERENCE, scale=scale)
        worst = 0.0
        for bound in (bound for bound in frame.bound_elements if bound.text):
            drawn = workspace.restyled(
                kernel, session, frame, f"b.{bound.identity}", scale=scale, fill=WHITE, text_colour=BLACK, border_width=0.0, elevation=0.0, opacity=1.0
            )
            exact = 255 * (1 - workspace.glyph_cover(drawn, bound.identity, bound.text))
            worst = max(worst, float(np.abs(workspace.area(drawn.image, drawn, bound.identity) - exact).max()))
        largest.append(worst)
    print(f"1/{round(1 / flatness):<5} | {', '.join(f'{value:4.1f}' for value in largest)} | {points:>6} | {shaping * 1000:6.1f} | {a_draw(AFTER):.2f}")
