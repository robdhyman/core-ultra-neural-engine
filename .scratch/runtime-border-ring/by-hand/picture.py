"""The pictures in the hand-off note. Run by hand:
`uv run python .scratch/runtime-border-ring/by-hand/picture.py`.
Writes .scratch/runtime-border-ring/thin-border.png and text.png. They are
illustrations, not evidence: the evidence is `cover.py`, `glyphs.py` and the
tests in the scene session.

The top right corner of the tests' document list, its fill white and its
border black, each pixel enlarged 24 times. Top row: a border one unit wide on
a corner of radius 12 at one pixel per unit, as it should be, before the fix,
after it. Bottom row: the same with a border half a unit wide.

text.png: the start of the third document's title, "Żółć", black on white at
its own type size of 15 and one pixel per unit, each pixel enlarged 16 times:
as it should be by the tests' `glyph_cover`, before the fix, after it.
"""

from pathlib import Path

import numpy as np
from common import AFTER, BEFORE, BORDERS_ONLY, counted, kernel, session, workspace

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


kernel.open_document(2)  # clears the notification
frame = session.frame(kernel.state(), workspace.CONDITIONING, workspace.A_REFERENCE)
identity, wide, times = "document:3", 34, 16
drawn = workspace.restyled(kernel, session, frame, f"b.{identity}", fill=WHITE, text_colour=BLACK, border_width=0.0, elevation=0.0, opacity=1.0)
exact = 255 * (1 - workspace.glyph_cover(drawn, identity, drawn.scene.element_for(identity).bound.text, points=4096)) * np.ones(3)
inked = np.nonzero((exact[..., 0] < 250).any(axis=1))[0]
rows, first = slice(inked.min() - 2, inked.max() + 3), np.nonzero((exact[..., 0] < 250).any(axis=0))[0].min() - 2
panels = [exact[rows, first : first + wide]]
# The renderer of the working tree shaping its text as before, so that only the text differs.
for name, renderer in (("before", BORDERS_ONLY), ("after", AFTER)):
    panels.append(workspace.area(renderer.draw(drawn.scene, 1), drawn, identity)[rows, first : first + wide].astype(float))
    print(f"text {name}: largest difference from exact cover in the picture {np.abs(panels[-1] - panels[0]).max():.1f}")
high = panels[0].shape[0]
sheet = np.full((3 * high * times + 4 * GAP, wide * times + 2 * GAP, 3), 235.0)
for r, panel in enumerate(panels):
    top = GAP + r * (high * times + GAP)
    sheet[top : top + high * times, GAP : GAP + wide * times] = np.repeat(np.repeat(panel, times, axis=0), times, axis=1)
out = Path(__file__).parent.parent / "text.png"
AFTER.write_png(np.concatenate([sheet, np.full(sheet.shape[:2] + (1,), 255.0)], axis=2).astype(np.uint8), out)
print(out)
