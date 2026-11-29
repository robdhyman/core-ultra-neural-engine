"""By hand: the runtime renderer's shadow under an element whose opacity is below 1.

Run from the repository: uv run python .scratch/training-renderer/by-hand/shadow-opacity.py

One element with no fill, so that only its shadow is drawn, through
`runtime_renderer.draw`, against the shadow the runtime renderer documents:
alpha SHADOW_ALPHA times the opacity where the distance d from the moved
outline is at or below -e, zero where d >= e, a smoothstep between, each
pixel's mean counted here from 24 by 24 points.

Then the cause, by elimination. The runtime renderer's own 32 outlines are
drawn here again, by this script, three ways:

- as it draws them, into an image of 8 bits a channel;
- the same, into an image of 16 bits a channel;
- into 8 bits, with the painter's opacity left at 1 and the opacity put
  into what each outline is asked to bring the shadow to.

Nothing in the repository is changed by this.
"""

import math

import numpy as np
from PySide6.QtCore import QRectF
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath

from core_ultra import runtime_renderer, typography
from core_ultra import scene as scene_schema

ALPHA, LAYERS = runtime_renderer.SHADOW_ALPHA, runtime_renderer.SHADOW_LAYERS
VIEWPORT, BOX, RADIUS = (64, 48), [12.37, 9.21, 36.44, 22.83], 3.0


def documented(elevation: float, opacity: float, scale: float, side: int = 24) -> np.ndarray:
    width, height = math.ceil(VIEWPORT[0] * scale - 1e-9), math.ceil(VIEWPORT[1] * scale - 1e-9)
    xs = (np.arange(width * side) + 0.5) / side / scale
    ys = (np.arange(height * side) + 0.5) / side / scale
    left, top, wide, high = BOX
    top = top + elevation / 2
    qx = np.abs(xs - (left + wide / 2))[None, :] - (wide / 2 - RADIUS)
    qy = np.abs(ys - (top + high / 2))[:, None] - (high / 2 - RADIUS)
    distance = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - RADIUS
    along = np.clip((elevation - distance) / (2 * elevation), 0, 1)
    return (ALPHA * opacity * along * along * (3 - 2 * along)).reshape(height, side, width, side).mean(axis=(1, 3)) * 255


def runtime(elevation: float, opacity: float, scale: float) -> np.ndarray:
    style = {"fill": [0, 0, 0, 0], "text_colour": [0, 0, 0, 1], "border_colour": [0, 0, 0, 0], "border_width": 0, "corner_radius": RADIUS}
    style.update({"elevation": elevation, "opacity": opacity, "type_size": 15, "type_weight": 400})
    element = {"id": "e0", "type": "surface", "parent": None, "box": dict(zip(("x", "y", "width", "height"), BOX)), "style": style}
    candidate = {"kind": "scene", "schema_version": 1, "viewport": {"width": VIEWPORT[0], "height": VIEWPORT[1]}, "elements": [element]}
    return runtime_renderer.draw(scene_schema.validate(candidate, [], VIEWPORT), scale)[..., 3].astype(np.float64)


def again(elevation: float, opacity: float, scale: float, deep: bool, opacity_in_the_alpha: bool) -> np.ndarray:
    """The runtime renderer's 32 outlines, drawn here. Alpha in levels of 255."""
    typography.ensure_gui()
    width, height = math.ceil(VIEWPORT[0] * scale - 1e-9), math.ceil(VIEWPORT[1] * scale - 1e-9)
    image = QImage(width, height, QImage.Format.Format_RGBA64_Premultiplied if deep else QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(QColor(0, 0, 0, 0))
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.scale(scale, scale)
    painter.setOpacity(1.0 if opacity_in_the_alpha else opacity)
    x, y, wide, high = BOX
    painted = 0.0
    for layer in range(LAYERS):
        distance = elevation - (layer + 0.5) * 2 * elevation / LAYERS
        along = (elevation - distance) / (2 * elevation)
        wanted = ALPHA * along * along * (3 - 2 * along) * (opacity if opacity_in_the_alpha else 1.0)
        alpha = 1 - (1 - wanted) / (1 - painted)
        painted = wanted
        outline = QPainterPath()
        radius = max(RADIUS + distance, 0.0)
        outline.addRoundedRect(QRectF(x - distance, y + elevation / 2 - distance, wide + 2 * distance, high + 2 * distance), radius, radius)
        painter.fillPath(outline, QColor.fromRgbF(0.0, 0.0, 0.0, alpha))
    painter.end()
    if deep:
        image = image.convertToFormat(QImage.Format.Format_RGBA64)
        pixels = np.frombuffer(image.constBits(), dtype=np.uint16).reshape(height, image.bytesPerLine() // 8, 4)
        return pixels[:, :width, 3].astype(np.float64) / 257
    image = image.convertToFormat(QImage.Format.Format_RGBA8888)
    return np.frombuffer(image.constBits(), dtype=np.uint8).reshape(height, image.bytesPerLine() // 4, 4)[:, :width, 3].astype(np.float64)


def apart(image: np.ndarray, wanted: np.ndarray) -> str:
    """Largest difference, the mean over the pixels the shadow touches, and the signed mean there."""
    touched = wanted > 0.5
    return f"{np.abs(image - wanted).max():5.1f} {np.abs(image - wanted)[touched].mean():5.2f} {(image - wanted)[touched].mean():+6.2f}"


def main() -> None:
    print("Alpha in levels of 255. Each cell: largest difference from the documented shadow, mean over the pixels the shadow touches, signed mean there.")
    print("opacity elevation scale | full alpha wanted | runtime renderer    | again, 8 bits       | again, 16 bits      | 8 bits, opacity in the alpha | the last is the runtime renderer's own drawing: largest difference")
    worst = {}
    for opacity in (1.0, 0.95, 0.9, 0.8, 0.75, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05):
        for elevation, scale in ((2, 0.5), (2, 1), (3, 1), (4, 1), (8, 1), (8, 2), (12, 1), (12, 2)):
            wanted = documented(elevation, opacity, scale)
            ours = runtime(elevation, opacity, scale)
            copies = [again(elevation, opacity, scale, deep, folded) for deep, folded in ((False, False), (True, False), (False, True))]
            print(
                f"{opacity:<7g} {elevation:<9g} {scale:<5g} | {ALPHA * opacity * 255:17.2f} | {apart(ours, wanted)} | "
                + " | ".join(apart(copy, wanted) for copy in copies)
                + f" | {np.abs(copies[0] - ours).max():.1f}"
            )
            for name, image in zip(("runtime", "8 bits", "16 bits", "opacity in the alpha"), (ours, *copies)):
                worst.setdefault(opacity, {}).setdefault(name, []).append(np.abs(image - wanted).max())
    print()
    print("Largest difference over the eight cases, by opacity")
    print("opacity | runtime renderer | again, 8 bits | again, 16 bits | 8 bits, opacity in the alpha")
    for opacity, found in worst.items():
        print(f"{opacity:<7g} | " + " | ".join(f"{max(found[name]):5.1f}" for name in ("runtime", "8 bits", "16 bits", "opacity in the alpha")))


if __name__ == "__main__":
    main()
