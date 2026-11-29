"""By hand: how near each way of drawing a shadow is to the stated shadow (issue #46).

Run from the repository: uv run python .scratch/runtime-shadow/by-hand/exactness.py [way ...]

The cases are those of issue #46's first and third tables, and the judge is
that issue's: the stated shadow, each pixel's mean taken from 24 by 24
points, composited in floating point.

Part one. A page of one opaque colour and, over it, one element with no
fill, so that only its shadow is drawn, at an opacity of 1. Red, green and
blue in levels of 255.

Part two. The same element on nothing, its opacity from 1 down to 0.05.
Alpha in levels of 255.

Part three. On nothing at an opacity of 1: how many pixels each way draws
differently from the renderer before the fix, and by how much.

Part four. An element thinner than twice its elevation, which has no place
an elevation inside its outline, over white at an opacity of 1.

With no argument every way in `ways.py` is measured, and "the renderer as
it is" as well, which is `runtime_renderer._draw_shadow` untouched.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ways  # noqa: E402

from core_ultra import runtime_renderer  # noqa: E402
from core_ultra import scene as scene_schema  # noqa: E402

ALPHA = runtime_renderer.SHADOW_ALPHA
VIEWPORT, BOX, RADIUS = (64, 48), [12.37, 9.21, 36.44, 22.83], 3.0
CASES = ((2, 0.5), (2, 1), (3, 1), (4, 1), (8, 1), (8, 2), (12, 1), (12, 2))
PAGES = {
    "white": [1, 1, 1, 1],
    "light grey": [0.95, 0.95, 0.93, 1],
    "warm paper": [0.98, 0.95, 0.88, 1],
    "mid grey": [0.5, 0.5, 0.5, 1],
    "dark blue-grey": [0.12, 0.16, 0.2, 1],
}
OPACITIES = (1.0, 0.95, 0.9, 0.8, 0.75, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05)


def scene_of(page: list[float] | None, elevation: float, opacity: float = 1.0, box=None, radius=None):
    box, radius = box or BOX, RADIUS if radius is None else radius

    def style(fill, lifted, fades):
        return {"fill": fill, "text_colour": [0, 0, 0, 1], "border_colour": [0, 0, 0, 0], "border_width": 0, "corner_radius": radius if lifted else 0,
                "elevation": lifted, "opacity": fades, "type_size": 15, "type_weight": 400}

    elements = []
    if page is not None:
        elements.append({"id": "page", "type": "surface", "parent": None, "box": {"x": 0, "y": 0, "width": VIEWPORT[0], "height": VIEWPORT[1]}, "style": style(page, 0, 1)})
    elements.append({"id": "lifted", "type": "panel", "parent": "page" if page is not None else None, "box": dict(zip(("x", "y", "width", "height"), box)), "style": style([0, 0, 0, 0], elevation, opacity)})
    return scene_schema.validate({"kind": "scene", "schema_version": 1, "viewport": {"width": VIEWPORT[0], "height": VIEWPORT[1]}, "elements": elements}, [], VIEWPORT)


def stated_alpha(elevation: float, scale: float, side: int = 24, box=None, radius=None) -> np.ndarray:
    """The stated shadow's alpha, 0 to SHADOW_ALPHA, each pixel's mean."""
    box, radius = box or BOX, RADIUS if radius is None else radius
    width, height = math.ceil(VIEWPORT[0] * scale - 1e-9), math.ceil(VIEWPORT[1] * scale - 1e-9)
    xs = (np.arange(width * side) + 0.5) / side / scale
    ys = (np.arange(height * side) + 0.5) / side / scale
    left, top, wide, high = box
    top = top + elevation / 2
    qx = np.abs(xs - (left + wide / 2))[None, :] - (wide / 2 - radius)
    qy = np.abs(ys - (top + high / 2))[:, None] - (high / 2 - radius)
    distance = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - radius
    along = np.clip((elevation - distance) / (2 * elevation), 0, 1)
    return (ALPHA * along * along * (3 - 2 * along)).reshape(height, side, width, side).mean(axis=(1, 3))


def drawn(way, scene, scale: float) -> np.ndarray:
    if way is None:
        return runtime_renderer.draw(scene, scale).astype(np.float64)
    with ways.drawing_with(way):
        return runtime_renderer.draw(scene, scale).astype(np.float64)


def main() -> None:
    chosen = dict(ways.WAYS)
    chosen["the renderer as it is"] = None
    if len(sys.argv) > 1:
        chosen = {name: way for name, way in chosen.items() if name in sys.argv[1:]}
    alphas = {case: stated_alpha(*case) for case in CASES}

    print("Part one: one shadow over an opaque page, opacity 1. Red, green and blue in levels of 255, over the eight cases.")
    print("Each cell: largest difference from the stated shadow; mean difference over the pixels the shadow touches, least and most of the eight; signed mean, least and most.")
    for name, way in chosen.items():
        print(f"  {name}")
        for page_name, page in PAGES.items():
            largest, means, signed = [], [], []
            for elevation, scale in CASES:
                blank = np.asarray(page[:3]) * 255
                wanted = blank * (1 - alphas[(elevation, scale)][..., None])
                touched = np.abs(wanted - blank).max(axis=2) > 0.5
                apart = drawn(way, scene_of(page, elevation), scale)[..., :3] - wanted
                largest.append(np.abs(apart).max())
                means.append(np.abs(apart)[touched].mean())
                signed.append(apart[touched].mean())
            print(f"    {page_name:<15} largest {max(largest):5.2f} | mean {min(means):4.2f} to {max(means):4.2f} | signed {min(signed):+5.2f} to {max(signed):+5.2f} | by case: " + " ".join(f"{value:4.1f}" for value in largest))

    print()
    print("Part two: the same element on nothing, under an opacity. Alpha in levels of 255: largest difference from the stated shadow over the eight cases.")
    print(f"  {'opacity':<38}" + " ".join(f"{opacity:>5g}" for opacity in OPACITIES))
    print(f"  {'full alpha, as stated':<38}" + " ".join(f"{ALPHA * opacity * 255:5.1f}" for opacity in OPACITIES))
    for name, way in chosen.items():
        row = []
        for opacity in OPACITIES:
            worst = 0.0
            for elevation, scale in CASES:
                wanted = alphas[(elevation, scale)] * opacity * 255
                worst = max(worst, np.abs(drawn(way, scene_of(None, elevation, opacity), scale)[..., 3] - wanted).max())
            row.append(worst)
        print(f"  {name:<38}" + " ".join(f"{value:5.1f}" for value in row))

    print()
    print("Part three: on nothing at an opacity of 1, against the renderer before the fix. Alpha: pixels that differ of those either touches, and the largest change, over the eight cases.")
    for name, way in chosen.items():
        differ = touched = 0
        largest = 0.0
        for elevation, scale in CASES:
            scene = scene_of(None, elevation)
            before, now = drawn(ways.as_it_was, scene, scale)[..., 3], drawn(way, scene, scale)[..., 3]
            differ += int((before != now).sum())
            touched += int(((before > 0) | (now > 0)).sum())
            largest = max(largest, np.abs(before - now).max())
        print(f"  {name:<38} {differ:>7,} of {touched:>7,}, largest {largest:.0f}")

    print()
    print("Part four: an element thinner than twice its elevation, over white, opacity 1. Largest difference from the stated shadow, and the stated shadow's own largest darkening.")
    thin = (([12.37, 14.21, 36.44, 10.0], 3.0), ([12.37, 16.21, 36.44, 3.0], 1.5), ([12.37, 16.21, 36.44, 3.0], 0.0), ([20.37, 9.21, 5.0, 22.83], 2.5))
    for name, way in chosen.items():
        cells = []
        for box, radius in thin:
            for elevation, scale in ((8, 1), (12, 1), (12, 2)):
                wanted = 255 * (1 - stated_alpha(elevation, scale, box=box, radius=radius))
                image = drawn(way, scene_of(PAGES["white"], elevation, box=box, radius=radius), scale)[..., 0]
                cells.append(f"{np.abs(image - wanted).max():4.1f} of {255 - wanted.min():4.1f}")
        print(f"  {name:<38} " + " | ".join(cells))


if __name__ == "__main__":
    main()
