"""How much of a real scene the fixes change. Run by hand:
`uv run python .scratch/runtime-border-ring/by-hand/scenes.py`.

The tests' document workspace at 960 by 540 in each visual preset, drawn by
the runtime renderer before the fixes and after: both fixes, the border fix of
issue #40 alone, and the text fix of issue #41 alone. Then the same scene with
every border taken off, where the border fix must change nothing at all.
"""

import numpy as np
from common import AFTER, BEFORE, BORDERS_ONLY, TEXT_ONLY, kernel, session, workspace


def changed(scene, scale, renderer):
    apart = np.abs(BEFORE.draw(scene, scale).astype(int) - renderer.draw(scene, scale).astype(int)).max(axis=2)
    return f"{int((apart > 0).sum()):>6} pixels, largest {int(apart.max()):>3}"


for preset in ("calm-blue", "warm-paper", "night-teal", "dense-ink"):
    conditioning = workspace.Conditioning(960, 540, preset)
    frame = session.frame(kernel.state(), conditioning, workspace.A_REFERENCE)
    bordered = [element.style for element in frame.scene.elements if element.style.border_width > 0 and element.style.border_colour[3] > 0]
    print(f"{preset}: border widths {sorted({style.border_width for style in bordered})}, their corner radii {sorted({style.corner_radius for style in bordered})}")
    for scale in (0.5, 1, 2):
        size = frame.scene.viewport_width * scale * frame.scene.viewport_height * scale
        print(
            f"  scale {scale:<3} of {int(size):>7} pixels | both {changed(frame.scene, scale, AFTER)} | "
            f"borders alone {changed(frame.scene, scale, BORDERS_ONLY)} | text alone {changed(frame.scene, scale, TEXT_ONLY)}"
        )
    bare = workspace.stored(frame)
    for element in bare["elements"]:
        element["style"]["border_width"] = 0.0
    bare = session.frame_from_scene(kernel.state(), conditioning, bare).scene
    for scale in (0.5, 1, 2):
        print(f"  scale {scale:<3}, every border off | borders alone {changed(bare, scale, BORDERS_ONLY)}")
