"""A border against exact cover, before the fix and after, and against what
Qt's odd-even rule gives when it is applied to a pixel's summed cover.
Run by hand: `uv run python .scratch/runtime-border-ring/by-hand/cover.py`.

The tests' document list, its fill white and its border black so that a level
of cover is a level of 255, drawn through the scene session at its top right
corner. Exact cover of the border is the outline's cover less the inner
outline's, each counted from 4096 points a pixel by `common.counted`, which
shares nothing with the renderer.

The model of the cause: with both outlines wound the same way, a pixel's cover
comes out as the two outlines' covers added, and folded back from 1 where the
sum passes it (a sum s above 1 becomes 2 - s). "before, model" is how far the
renderer before the fix is from that.

Printed, in levels of 255, per case: before against exact; before against the
model; after against exact; how many pixels of the window differ between
before and after, and by how much at most.
"""

import math

import numpy as np
from common import AFTER, BEFORE, counted, kernel, session, workspace

WHITE, BLACK = [1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0]


frame = session.frame(kernel.state(), workspace.CONDITIONING, workspace.A_REFERENCE)
page = np.array(workspace.backdrop(frame, "s.root")) * 255
worst = {}

print("border radius scale box        | before | before, model | after | pixels that differ, largest")
for border in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
    for radius in (0.0, 4.0, 8.0, 12.0):
        for scale in (0.5, 1, 2):
            for name, offset in (("on whole", (0.0, 0.0)), ("off whole", (0.3, 0.6))):
                candidate = workspace.stored(frame)
                element = workspace.structural(candidate, "s.list")
                element["box"]["x"] += offset[0]
                element["box"]["y"] += offset[1]
                element["style"].update(fill=WHITE, border_colour=BLACK, border_width=border, corner_radius=radius, elevation=0.0)
                scene = session.frame_from_scene(kernel.state(), workspace.CONDITIONING, candidate).scene
                box = tuple(element["box"][key] for key in ("x", "y", "width", "height"))

                size = math.ceil((max(radius, border) + 4) * scale)
                top = int((box[1] - 1) * scale)
                left = math.ceil((box[0] + box[2] + 1) * scale) - size
                window = (slice(top, top + size), slice(left, left + size), slice(0, 3))
                before = BEFORE.draw(scene, scale)[window].astype(float)
                after = AFTER.draw(scene, scale)[window].astype(float)

                outline = counted(box, radius, scale, top, left, size)
                inner = counted((box[0] + border, box[1] + border, box[2] - 2 * border, box[3] - 2 * border), max(radius - border, 0.0), scale, top, left, size)
                filled = page * (1 - outline) + 255 * outline
                exact = filled * (1 - (outline - inner))
                summed = outline + inner
                model = filled * (1 - np.where(summed > 1, 2 - summed, summed))

                apart = np.abs(before - after).max(axis=2)
                numbers = (np.abs(before - exact).max(), np.abs(before - model).max(), np.abs(after - exact).max(), int((apart > 0).sum()), apart.max())
                print(f"{border:>6} {radius:>6} {scale:>5} {name:<10} | {numbers[0]:6.1f} | {numbers[1]:6.1f} | {numbers[2]:5.1f} | {numbers[3]:4d} of {apart.size}, {numbers[4]:5.1f}")
                kind = "under 1.5 pixels wide" if border * scale < 1.5 else "1.5 pixels wide or more"
                held = worst.setdefault(kind, [0.0, 0.0, 0.0, 0, 0.0])
                worst[kind] = [max(held[0], numbers[0]), max(held[1], numbers[1]), max(held[2], numbers[2]), max(held[3], numbers[3]), max(held[4], numbers[4])]

print()
for kind, held in worst.items():
    print(f"{kind}: before {held[0]:.1f} | before, model {held[1]:.1f} | after {held[2]:.1f} | at most {held[3]} pixels of a corner differ, by at most {held[4]:.1f}")
