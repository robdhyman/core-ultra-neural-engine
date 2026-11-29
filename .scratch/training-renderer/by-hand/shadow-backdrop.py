"""By hand: the runtime renderer's shadow over an opaque backdrop, at an opacity of 1.

Run from the repository: uv run python .scratch/training-renderer/by-hand/shadow-backdrop.py

Part one. A page of one opaque colour and, over it, one element with no fill,
so that only its shadow is drawn, through `runtime_renderer.draw`. Against
the shadow the runtime renderer documents, composited over the page in
floating point: each pixel's mean from 24 by 24 points. Then the same scene
with the shadow's 32 outlines painted first into a layer of 16 bits a
channel and the layer composited once (`_draw_shadow` is replaced for the
length of this script and nothing in the repository is changed).

Part two. The tests' document workspace as each visual preset draws it,
through the scene session: the runtime renderer as it is against the same
with the 16-bit layer. Pixels that differ and by how much.

Part three. What that layer costs: the time of a draw, both ways. The layer
here is as large as the whole image, which is the simplest thing that shows
the cause and not a proposal for how to fix it.
"""

import math
import sys
import tempfile
from pathlib import Path

import numpy as np
from PySide6.QtCore import QRectF
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath

from core_ultra import runtime_renderer
from core_ultra import scene as scene_schema

ALPHA, LAYERS = runtime_renderer.SHADOW_ALPHA, runtime_renderer.SHADOW_LAYERS
VIEWPORT, BOX, RADIUS = (64, 48), [12.37, 9.21, 36.44, 22.83], 3.0
_as_it_is = runtime_renderer._draw_shadow


def _through_a_deep_layer(painter: QPainter, element) -> None:
    """The runtime renderer's own 32 outlines, painted into a layer of 16 bits
    a channel the size of the painter's image, and the layer composited once."""
    device = painter.device()
    layer = QImage(device.width(), device.height(), QImage.Format.Format_RGBA64_Premultiplied)
    layer.fill(QColor(0, 0, 0, 0))
    inner = QPainter(layer)
    inner.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    inner.setWorldTransform(painter.worldTransform())
    _as_it_is(inner, element)
    inner.end()
    painter.save()
    painter.resetTransform()
    painter.drawImage(0, 0, layer)
    painter.restore()


def scene_of(page: list[float], elevation: float, opacity: float = 1.0):
    def style(fill, lifted, fades):
        return {"fill": fill, "text_colour": [0, 0, 0, 1], "border_colour": [0, 0, 0, 0], "border_width": 0, "corner_radius": RADIUS if lifted else 0,
                "elevation": lifted, "opacity": fades, "type_size": 15, "type_weight": 400}

    elements = [
        {"id": "page", "type": "surface", "parent": None, "box": {"x": 0, "y": 0, "width": VIEWPORT[0], "height": VIEWPORT[1]}, "style": style(page, 0, 1)},
        {"id": "lifted", "type": "panel", "parent": "page", "box": dict(zip(("x", "y", "width", "height"), BOX)), "style": style([0, 0, 0, 0], elevation, opacity)},
    ]
    return scene_schema.validate({"kind": "scene", "schema_version": 1, "viewport": {"width": VIEWPORT[0], "height": VIEWPORT[1]}, "elements": elements}, [], VIEWPORT)


def documented(page: list[float], elevation: float, scale: float, side: int = 24) -> np.ndarray:
    """The page with the documented shadow over it: red, green and blue in levels of 255."""
    width, height = math.ceil(VIEWPORT[0] * scale - 1e-9), math.ceil(VIEWPORT[1] * scale - 1e-9)
    xs = (np.arange(width * side) + 0.5) / side / scale
    ys = (np.arange(height * side) + 0.5) / side / scale
    left, top, wide, high = BOX
    top = top + elevation / 2
    qx = np.abs(xs - (left + wide / 2))[None, :] - (wide / 2 - RADIUS)
    qy = np.abs(ys - (top + high / 2))[:, None] - (high / 2 - RADIUS)
    distance = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - RADIUS
    along = np.clip((elevation - distance) / (2 * elevation), 0, 1)
    alpha = (ALPHA * along * along * (3 - 2 * along)).reshape(height, side, width, side).mean(axis=(1, 3))
    return np.asarray(page[:3]) * 255 * (1 - alpha[..., None])


def both(scene, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """The scene as the runtime renderer draws it, and with the shadow through a deep layer."""
    ours = runtime_renderer.draw(scene, scale).astype(np.float64)
    runtime_renderer._draw_shadow = _through_a_deep_layer
    try:
        deep = runtime_renderer.draw(scene, scale).astype(np.float64)
    finally:
        runtime_renderer._draw_shadow = _as_it_is
    return ours, deep


def part_one() -> None:
    print("Part one: one shadow over an opaque page, opacity 1. Red, green and blue in levels of 255.")
    print("Each cell: largest difference from the documented shadow, mean over the pixels the shadow touches, signed mean there.")
    print("page                 elevation scale | runtime renderer    | through a 16-bit layer")
    pages = {"white": [1, 1, 1, 1], "light grey": [0.95, 0.95, 0.93, 1], "mid grey": [0.5, 0.5, 0.5, 1], "dark blue-grey": [0.12, 0.16, 0.2, 1], "warm paper": [0.98, 0.95, 0.88, 1]}
    worst: dict[str, list[float]] = {"runtime": [], "deep": []}
    for name, page in pages.items():
        for elevation, scale in ((2, 0.5), (2, 1), (3, 1), (4, 1), (8, 1), (8, 2), (12, 1), (12, 2)):
            wanted = documented(page, elevation, scale)
            blank = np.asarray(page[:3]) * 255
            touched = np.abs(wanted - blank).max(axis=2) > 0.5
            ours, deep = both(scene_of(page, elevation), scale)
            cells = []
            for label, image in (("runtime", ours), ("deep", deep)):
                apart = image[..., :3] - wanted
                cells.append(f"{np.abs(apart).max():5.1f} {np.abs(apart)[touched].mean():5.2f} {apart[touched].mean():+6.2f}")
                worst[label].append(np.abs(apart).max())
            print(f"{name:<20} {elevation:<9g} {scale:<5g} | " + " | ".join(cells))
    print(f"Largest over the {len(worst['runtime'])} cases: runtime renderer {max(worst['runtime']):.1f}, through a 16-bit layer {max(worst['deep']):.1f}")


def part_two() -> None:
    # The tests' own workspace, as the by-hand scripts of issues #40 and #41 build it.
    repository = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repository / "tests"))
    import test_scene_session as workspace

    from core_ultra.kernel import Kernel

    kernel = Kernel(Path(tempfile.mkdtemp()) / "application.sqlite")
    workspace.fill_workspace(kernel)
    session = workspace.SceneSession()
    print()
    print("Part two: the tests' document workspace at 960 by 540, the runtime renderer as it is against the same with each shadow through a 16-bit layer.")
    print("visual preset | its elevations | scale | pixels | pixels that differ | by 2 levels or more | by 4 or more | largest change")
    for preset in ("calm-blue", "warm-paper", "night-teal", "dense-ink"):
        frame = session.frame(kernel.state(), workspace.Conditioning(960, 540, preset), workspace.A_REFERENCE)
        lifted = sorted({element.style.elevation for element in frame.scene.elements if element.style.elevation > 0})
        for scale in (0.5, 1, 2):
            ours, deep = both(frame.scene, scale)
            apart = np.abs(ours - deep).max(axis=2)
            print(f"{preset:<13} | {str(lifted):<14} | {scale:<5g} | {apart.size:>9,} | {int((apart > 0).sum()):>9,} | {int((apart >= 2).sum()):>9,} | {int((apart >= 4).sum()):>9,} | {apart.max():4.0f}")

    print()
    print("Part three: the time of one draw of that workspace at one pixel per unit, median of 60, the two taking turns. Milliseconds.")
    print("visual preset | as it is | each shadow through a 16-bit layer")
    import time

    for preset in ("calm-blue", "warm-paper", "night-teal", "dense-ink"):
        scene = session.frame(kernel.state(), workspace.Conditioning(960, 540, preset), workspace.A_REFERENCE).scene
        times: dict[bool, list[float]] = {False: [], True: []}
        for _ in range(60):
            for deep in (False, True):
                runtime_renderer._draw_shadow = _through_a_deep_layer if deep else _as_it_is
                try:
                    started = time.perf_counter()
                    runtime_renderer.draw(scene, 1.0)
                    times[deep].append((time.perf_counter() - started) * 1000)
                finally:
                    runtime_renderer._draw_shadow = _as_it_is
        print(f"{preset:<13} | {np.median(times[False]):6.2f} | {np.median(times[True]):6.2f}")


if __name__ == "__main__":
    part_one()
    part_two()
