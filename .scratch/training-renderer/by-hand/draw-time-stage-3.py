"""What a draw with gradients costs at stage 3, by primitive. Run by hand:
`uv run python .scratch/training-renderer/by-hand/draw-time-stage-3.py`.

The tests' document workspace, drawn and differentiated three times after
one warm-up; the median of the three, in 32-bit floats on the CPU and on the
Apple GPU path. `draw-time.py` beside this is stage 2's, from before there
were shadows: the elements it reads from a scene now carry their shadows.
"""

import dataclasses
import statistics
import sys
import tempfile
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests"))
import test_scene_session as workspace  # noqa: E402

from core_ultra import training_renderer  # noqa: E402
from core_ultra.kernel import Kernel  # noqa: E402

kernel = Kernel(Path(tempfile.mkdtemp()) / "application.sqlite")
workspace.fill_workspace(kernel)
scene = workspace.SceneSession().frame(kernel.state(), workspace.CONDITIONING, workspace.A_REFERENCE).scene
viewport = (scene.viewport_width, scene.viewport_height)
texts = sum(1 for element in scene.elements if element.bound is not None and element.bound.text)
lifted = sum(1 for element in scene.elements if element.style.elevation > 0)
print(f"{len(scene.elements)} elements, {texts} with text, {lifted} with an elevation, viewport {viewport}")
NUMBERS = ("box", "fill", "corner_radius", "opacity", "border_colour", "border_width", "text_colour", "type_size", "shadow_colour", "shadow_offset", "shadow_blur")


def cost(given, scale: float, device: str, what: str) -> float:
    leaves = {name: getattr(given, name).detach().clone().requires_grad_(True) for name in NUMBERS}
    drawn = dataclasses.replace(given, **leaves)
    if what in ("boxes", "boxes and borders", "boxes, borders and text"):
        drawn = dataclasses.replace(drawn, shadow_colour=None, shadow_offset=None, shadow_blur=None)
    if what in ("boxes", "boxes and borders"):
        drawn = dataclasses.replace(drawn, text_colour=None, type_size=None, text=None)
    if what == "boxes":
        drawn = dataclasses.replace(drawn, border_colour=None, border_width=None)

    def once() -> float:
        started = time.perf_counter()
        training_renderer.draw(drawn, viewport, scale).abs().mean().backward()
        if device == "mps":
            torch.mps.synchronize()
        return (time.perf_counter() - started) * 1000

    once()
    return statistics.median(once() for _ in range(3))


for device in ("cpu", "mps"):
    given = training_renderer.elements_of(scene, torch.float32, device)
    for scale in (0.25, 0.5, 1.0):
        cells = " | ".join(f"{what} {cost(given, scale, device, what):6.0f} ms" for what in ("boxes", "boxes and borders", "boxes, borders and text", "everything, shadows included"))
        print(f"{device} scale {scale}: {cells}  (forward and backward)")
