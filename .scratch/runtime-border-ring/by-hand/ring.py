"""The runtime renderer's border against exact cover, as it is and with the
inner outline wound the other way. Run by hand: `uv run python .scratch/runtime-border-ring/by-hand/ring.py`.

One opaque black border on nothing. Exact cover is the outline's cover less the
inner outline's, each counted from 1024 points a pixel, no two in one column or
row. Printed: the largest difference in levels of 255 and the share of pixels
over 16 levels, then the largest difference with the inner outline reversed.
"""

import math

import numpy as np
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath

from core_ultra import runtime_renderer, typography

typography.ensure_gui()


def exact(box, radius, scale, width, height, points=1024):
    stride = next(step for step in range(round(points * 0.618), points + 1) if math.gcd(step, points) == 1)
    index = np.arange(points)
    across = np.arange(width)[None, :, None] + (index + 0.5) / points
    down = np.arange(height)[:, None, None] + ((index * stride) % points + 0.5) / points
    left, top, wide, high = (value * scale for value in box)
    if wide <= 0 or high <= 0:
        return np.zeros((height, width))
    radius *= scale
    dx = np.abs(across - (left + wide / 2)) - (wide / 2 - radius)
    dy = np.abs(down - (top + high / 2)) - (high / 2 - radius)
    return ((dx <= radius) & (dy <= radius) & ~((dx > 0) & (dy > 0) & (dx * dx + dy * dy > radius * radius))).mean(axis=2)


def drawn(box, radius, border, scale, width, height, reverse):
    image = QImage(width, height, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(QColor(0, 0, 0, 0))
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.scale(scale, scale)
    ring = QPainterPath(runtime_renderer._outline(*box, radius))
    inner = runtime_renderer._outline(box[0] + border, box[1] + border, box[2] - 2 * border, box[3] - 2 * border, max(radius - border, 0.0))
    ring.addPath(inner.toReversed() if reverse else inner)
    painter.fillPath(ring, QColor(0, 0, 0, 255))
    painter.end()
    image = image.convertToFormat(QImage.Format.Format_RGBA8888)
    return np.frombuffer(image.constBits(), dtype=np.uint8).reshape(height, image.bytesPerLine() // 4, 4)[:, :width, 3].astype(float)


print("box x, border, radius, scale | as it is: largest, share over 16 | inner reversed: largest")
for box in ([4, 4, 40, 24], [4.3, 4.6, 40.2, 24.4]):
    for border in (0.5, 1, 1.5, 2, 3):
        for radius in (0, 4, 6, 8, 12):
            for scale in (1, 2):
                width, height = int(48 * scale), int(32 * scale)
                inner_box = [box[0] + border, box[1] + border, box[2] - 2 * border, box[3] - 2 * border]
                cover = (exact(box, radius, scale, width, height) - exact(inner_box, max(radius - border, 0), scale, width, height)) * 255
                now = np.abs(drawn(box, radius, border, scale, width, height, False) - cover)
                reversed_ = np.abs(drawn(box, radius, border, scale, width, height, True) - cover)
                print(f"{box[0]:>4} {border:>4} {radius:>3} {scale} | {now.max():6.1f} {(now > 16).mean():7.3%} | {reversed_.max():5.1f}")
