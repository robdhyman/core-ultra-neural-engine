"""By hand: what the shadow fix changes in true scenes (issue #46).

Run from the repository: uv run python .scratch/runtime-shadow/by-hand/scenes.py

Part one. The tests' document workspace at 960 by 540 as each visual preset
draws it, through the scene session: the renderer before the fix
(`ways.as_it_was`) against the renderer as it is. Pixels that differ and by
how much. Issue #46's second table set the renderer against the same 32
outlines through a 16-bit layer; this sets it against the fix.

Part two. The same with every elevation set to zero: nothing but a shadow
may change.

Part three. A shadow whose blur is under a pixel and a half, on nothing at
an opacity of 1, which issue #46 measured and set apart as not its fault:
largest difference from the stated shadow, alpha in levels of 255.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests"))
import exactness  # noqa: E402
import test_scene_session as workspace  # noqa: E402
import ways  # noqa: E402

from core_ultra import runtime_renderer  # noqa: E402
from core_ultra.kernel import Kernel  # noqa: E402

PRESETS = ("calm-blue", "warm-paper", "night-teal", "dense-ink")


def both(scene, scale: float) -> tuple[np.ndarray, np.ndarray]:
    with ways.drawing_with(ways.as_it_was):
        before = runtime_renderer.draw(scene, scale).astype(np.float64)
    return before, runtime_renderer.draw(scene, scale).astype(np.float64)


def main() -> None:
    kernel = Kernel(Path(tempfile.mkdtemp()) / "application.sqlite")
    workspace.fill_workspace(kernel)
    session = workspace.SceneSession()
    print("Part one: the tests' workspace at 960 by 540, before the fix against now.")
    print("visual preset | its elevations | scale | pixels | pixels that differ | by 2 levels or more | by 4 or more | largest change | mean change over the pixels that differ, signed (now less before)")
    flat = {}
    for preset in PRESETS:
        frame = session.frame(kernel.state(), workspace.Conditioning(960, 540, preset), workspace.A_REFERENCE)
        lifted = sorted({element.style.elevation for element in frame.scene.elements if element.style.elevation > 0})
        candidate = workspace.stored(frame)
        for element in candidate["elements"]:
            element["style"]["elevation"] = 0.0
        flat[preset] = session.frame_from_scene(kernel.state(), workspace.Conditioning(960, 540, preset), candidate).scene
        for scale in (0.5, 1, 2):
            before, now = both(frame.scene, scale)
            apart = np.abs(now - before).max(axis=2)
            signed = (now - before)[..., :3][apart > 0]
            mean = signed.mean() if signed.size else 0.0
            print(f"{preset:<13} | {str(lifted):<14} | {scale:<5g} | {apart.size:>9,} | {int((apart > 0).sum()):>9,} | {int((apart >= 2).sum()):>9,} | {int((apart >= 4).sum()):>9,} | {apart.max():4.0f} | {mean:+.2f}")

    print()
    print("Part two: the same with every elevation at zero. Pixels that differ, at scales 0.5, 1 and 2.")
    for preset in PRESETS:
        counts = []
        for scale in (0.5, 1, 2):
            before, now = both(flat[preset], scale)
            counts.append(int((before != now).any(axis=2).sum()))
        print(f"{preset:<13} | {counts}")

    print()
    print("Part three: a small blur, on nothing at an opacity of 1. Alpha, levels of 255: largest difference from the stated shadow, before the fix and now.")
    print("elevation | scale | blur in pixels | before | now")
    for elevation, scale in ((0.25, 1), (0.5, 0.5), (0.5, 1), (1, 0.5), (1, 1), (1.5, 1), (2, 0.5), (2, 0.25), (4, 0.25)):
        wanted = exactness.stated_alpha(elevation, scale) * 255
        scene = exactness.scene_of(None, elevation)
        before, now = both(scene, scale)
        print(f"{elevation:<9g} | {scale:<5g} | {elevation * scale:<14g} | {np.abs(before[..., 3] - wanted).max():5.1f} | {np.abs(now[..., 3] - wanted).max():5.1f}")


if __name__ == "__main__":
    main()
