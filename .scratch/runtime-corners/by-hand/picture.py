"""Issue #37, by hand: the picture in the hand-off note.

Run from the repository root, with the runtime renderer as it was before the fix:
`git show 4fdcc5b:src/core_ultra/runtime_renderer.py > /tmp/old.py` then
`uv run python .scratch/runtime-corners/by-hand/picture.py /tmp/old.py`.
Writes .scratch/runtime-corners/corners.png. It is an illustration, not evidence.
"""
import importlib.util
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from shapes import exact  # noqa: E402

from core_ultra import runtime_renderer as after  # noqa: E402
from core_ultra import scene as scene_schema  # noqa: E402

spec = importlib.util.spec_from_file_location("before", sys.argv[1])
before = importlib.util.module_from_spec(spec)
spec.loader.exec_module(before)

VIEWPORT, BOX = (48, 36), (2.37, 2.21, 40.0, 30.0)
INK, VIOLET, PAPER = [0.1, 0.12, 0.2, 1], [0.45, 0.2, 0.8, 1], [1, 1, 1, 1]


def scene(radius, fill, border=0.0, border_colour=(0, 0, 0, 0)):
    style = {"text_colour": [0, 0, 0, 1], "elevation": 0, "opacity": 1, "type_size": 15, "type_weight": 400}
    elements = [
        {"id": "page", "type": "surface", "parent": None, "box": {"x": 0, "y": 0, "width": VIEWPORT[0], "height": VIEWPORT[1]},
         "style": {**style, "fill": PAPER, "border_colour": [0, 0, 0, 0], "border_width": 0, "corner_radius": 0}},
        {"id": "panel", "type": "panel", "parent": "page", "box": dict(zip(("x", "y", "width", "height"), BOX)),
         "style": {**style, "fill": fill, "border_colour": list(border_colour), "border_width": border, "corner_radius": radius}},
    ]
    candidate = {"kind": "scene", "schema_version": scene_schema.SCHEMA_VERSION, "viewport": {"width": VIEWPORT[0], "height": VIEWPORT[1]}, "elements": elements}
    return scene_schema.validate(candidate, [], VIEWPORT)


def enlarged(pixels, times):
    return np.repeat(np.repeat(pixels, times, axis=0), times, axis=1)


def corner(module, radius, scale, size, fill, first=0, **border):
    return module.draw(scene(radius, fill, **border), scale)[first : first + size, first : first + size, :3].astype(float)


size, times = 12, 24
cover = exact(*BOX, 6.0, 1)[:size, :size, None] / 255
truth = 255 * (1 - cover) + np.array(INK[:3]) * 255 * cover
was, now = corner(before, 6.0, 1, size, INK), corner(after, 6.0, 1, size, INK)


def apart(image):
    return 255 - np.clip(np.abs(image - truth).max(axis=2, keepdims=True) * 8, 0, 255) * np.ones(3)


blank = np.full((size, size, 3), 255.0)
ring = dict(border=1.5, border_colour=VIOLET)
rows = [
    [truth, was, now],
    [blank, apart(was), apart(now)],
    [corner(before, 0.0, 4, size, PAPER, first=6, **ring), corner(after, 0.0, 4, size, PAPER, first=6, **ring), blank],
]
gap = 12
sheet = np.full((3 * size * times + 4 * gap, 3 * size * times + 4 * gap, 3), 235.0)
for r, row in enumerate(rows):
    for c, panel in enumerate(row):
        top, left = gap + r * (size * times + gap), gap + c * (size * times + gap)
        sheet[top : top + size * times, left : left + size * times] = enlarged(panel, times)
out = pathlib.Path(__file__).parent.parent / "corners.png"
image = np.concatenate([sheet, np.full(sheet.shape[:2] + (1,), 255.0)], axis=2).astype(np.uint8)
after.write_png(image, out)
print(out, "largest difference from exact cover: before", round(float(np.abs(was - truth).max()), 1), "after", round(float(np.abs(now - truth).max()), 1))
