"""How much of a real scene the border defect touches. Run by hand:
`uv run python .scratch/runtime-border-ring/by-hand/workspace.py`.

The tests' document workspace in each visual preset, drawn by the runtime
renderer as it is and with each border's inner outline wound the other way.
"""

import dataclasses
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests"))
import test_scene_session as workspace  # noqa: E402

from core_ultra import runtime_renderer  # noqa: E402
from core_ultra.kernel import Kernel  # noqa: E402

kernel = Kernel(Path(tempfile.mkdtemp()) / "application.sqlite")
workspace.fill_workspace(kernel)
as_it_is = runtime_renderer._draw_element


def reversed_inner(painter, element):
    style = element.style
    if not (style.border_width > 0 and style.border_colour[3] > 0):
        return as_it_is(painter, element)
    as_it_is(painter, dataclasses.replace(element, style=dataclasses.replace(style, border_width=0.0), bound=None))
    border = style.border_width
    ring = runtime_renderer.outline_of(element)
    inner = runtime_renderer._outline(
        element.x + border, element.y + border, element.width - 2 * border, element.height - 2 * border, max(style.corner_radius - border, 0.0)
    )
    ring.addPath(inner.toReversed())
    painter.setOpacity(style.opacity)
    painter.fillPath(ring, runtime_renderer._colour(style.border_colour))
    if element.bound is not None and element.bound.text:
        as_it_is(painter, dataclasses.replace(element, style=dataclasses.replace(style, border_width=0.0, fill=(0.0, 0.0, 0.0, 0.0), elevation=0.0)))


for preset in ("calm-blue", "warm-paper", "night-teal", "dense-ink"):
    for scale in (1, 0.5):
        scene = workspace.SceneSession().frame(kernel.state(), workspace.Conditioning(960, 540, preset), workspace.A_REFERENCE).scene
        rounded = sum(1 for element in scene.elements if element.style.border_width > 0 and element.style.border_colour[3] > 0 and element.style.corner_radius > 0)
        now = runtime_renderer.draw(scene, scale).astype(int)
        runtime_renderer._draw_element = reversed_inner
        other = runtime_renderer.draw(scene, scale).astype(int)
        runtime_renderer._draw_element = as_it_is
        apart = np.abs(now - other).max(axis=2)
        print(f"{preset:<11} scale {scale:<4} rounded bordered elements {rounded} | pixels that change {int((apart > 0).sum())} of {apart.size} | largest change {int(apart.max())}")
