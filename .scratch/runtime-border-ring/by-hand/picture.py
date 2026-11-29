"""The picture in the hand-off note. Run by hand:
`uv run python .scratch/runtime-border-ring/by-hand/picture.py`.
Writes .scratch/runtime-border-ring/thin-border.png. It is an illustration,
not evidence: the evidence is `cover.py` and the test in the scene session.

The top right corner of the tests' document list, its fill white and its
border black, each pixel enlarged 24 times. Top row: a border one unit wide on
a corner of radius 12 at one pixel per unit, as it should be, before the fix,
after it. Bottom row: the same with a border half a unit wide.
"""

from pathlib import Path

import numpy as np
from common import AFTER, BEFORE, counted, kernel, session, workspace

WHITE, BLACK = [1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0]
SIZE, TIMES, GAP, RADIUS = 14, 24, 12, 12.0

frame = session.frame(kernel.state(), workspace.CONDITIONING, workspace.A_REFERENCE)
page = np.array(workspace.backdrop(frame, "s.root")) * 255


def corner(border):
    candidate = workspace.stored(frame)
    element = workspace.structural(candidate, "s.list")
    element["style"].update(fill=WHITE, border_colour=BLACK, border_width=border, corner_radius=RADIUS, elevation=0.0)
    scene = session.frame_from_scene(kernel.state(), workspace.CONDITIONING, candidate).scene
    box = tuple(element["box"][key] for key in ("x", "y", "width", "height"))
    top, left = int(box[1]) - 1, int(box[0] + box[2]) + 1 - SIZE
    window = (slice(top, top + SIZE), slice(left, left + SIZE), slice(0, 3))
    outline = counted(box, RADIUS, 1, top, left, SIZE)
    inner = counted((box[0] + border, box[1] + border, box[2] - 2 * border, box[3] - 2 * border), RADIUS - border, 1, top, left, SIZE)
    exact = (page * (1 - outline) + 255 * outline) * (1 - (outline - inner))
    before, after = BEFORE.draw(scene, 1)[window].astype(float), AFTER.draw(scene, 1)[window].astype(float)
    print(f"border {border}: largest difference from exact cover, before {np.abs(before - exact).max():.1f}, after {np.abs(after - exact).max():.1f}")
    return [exact, before, after]


rows = [corner(1.0), corner(0.5)]
sheet = np.full((2 * SIZE * TIMES + 3 * GAP, 3 * SIZE * TIMES + 4 * GAP, 3), 235.0)
for r, row in enumerate(rows):
    for c, panel in enumerate(row):
        top, left = GAP + r * (SIZE * TIMES + GAP), GAP + c * (SIZE * TIMES + GAP)
        sheet[top : top + SIZE * TIMES, left : left + SIZE * TIMES] = np.repeat(np.repeat(panel, TIMES, axis=0), TIMES, axis=1)
out = Path(__file__).parent.parent / "thin-border.png"
AFTER.write_png(np.concatenate([sheet, np.full(sheet.shape[:2] + (1,), 255.0)], axis=2).astype(np.uint8), out)
print(out)
