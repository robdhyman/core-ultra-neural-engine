"""How much of a real scene the fix changes. Run by hand:
`uv run python .scratch/runtime-border-ring/by-hand/scenes.py`.

The tests' document workspace at 960 by 540 in each visual preset, drawn by
the runtime renderer before the fix and after. Then the same scene with every
border taken off, which must not change at all.
"""

import numpy as np
from common import AFTER, BEFORE, kernel, session, workspace


def changed(scene, scale):
    apart = np.abs(BEFORE.draw(scene, scale).astype(int) - AFTER.draw(scene, scale).astype(int)).max(axis=2)
    return f"{int((apart > 0).sum()):>5} of {apart.size:>7} pixels, largest {int(apart.max()):>3}"


for preset in ("calm-blue", "warm-paper", "night-teal", "dense-ink"):
    conditioning = workspace.Conditioning(960, 540, preset)
    frame = session.frame(kernel.state(), conditioning, workspace.A_REFERENCE)
    widths = sorted({element.style.border_width for element in frame.scene.elements if element.style.border_width > 0 and element.style.border_colour[3] > 0})
    radii = sorted({element.style.corner_radius for element in frame.scene.elements if element.style.border_width > 0 and element.style.border_colour[3] > 0})
    print(f"{preset}: border widths {widths}, their corner radii {radii}")
    for scale in (0.5, 1, 2):
        print(f"  scale {scale:<3} | {changed(frame.scene, scale)}")
    bare = workspace.stored(frame)
    for element in bare["elements"]:
        element["style"]["border_width"] = 0.0
    bare = session.frame_from_scene(kernel.state(), conditioning, bare).scene
    for scale in (0.5, 1, 2):
        print(f"  scale {scale:<3}, every border off | {changed(bare, scale)}")
