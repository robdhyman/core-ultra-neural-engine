"""By hand: ways of drawing the runtime renderer's shadow, kept for comparing (issue #46).

Imported by the scripts beside it. Each way is a function that takes the
place of `runtime_renderer._draw_shadow` for the length of a script; nothing
in the repository is changed by importing this.

- `as_it_was`: the renderer before issue #46, kept here word for word so
  that the scripts measure the same "before" whatever the renderer is now.
  32 nested outlines painted one over the other straight into the image.
- `nested(deep)`: the same 32 outlines painted into a layer the size of the
  shadow's own reach, 16 bits a channel when `deep` and 8 otherwise, and the
  layer composited once under the element's opacity.
- `rings(layers, value, deep)`: a layer of the shadow's reach, into which
  what lies between each outline and the next is painted once, added and not
  painted over. `value` says what alpha a ring is given: "outer", the stated
  alpha at its outer outline, which is what the nested outlines come to; or
  "mean", the mean of the stated alpha across the ring, the outlines then
  being at whole steps from d = e to d = -e.
- The same rings with every outline's corners as chords, as the renderer
  gives a fill's since issue #37, where the others leave a corner to Qt's
  own curve.
- `paint_nested_added(layers)`: those outlines at whole steps, each painted
  whole and added, with the alpha by which its ring's exceeds the last.
- `whole_layer`: the script of issue #14, a 16-bit layer the size of the image.
- `counted(side)`: no outlines. The stated alpha taken at `side` by `side`
  points a pixel with numpy and composited once.
"""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPoint, QRectF
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QTransform

from core_ultra import runtime_renderer

ALPHA = runtime_renderer.SHADOW_ALPHA
DEEP = QImage.Format.Format_RGBA64_Premultiplied
SHALLOW = QImage.Format.Format_ARGB32_Premultiplied


def as_it_was(painter: QPainter, element) -> None:
    elevation = element.style.elevation
    painted = 0.0
    for layer in range(32):
        distance = elevation - (layer + 0.5) * 2 * elevation / 32
        along = (elevation - distance) / (2 * elevation)
        wanted = ALPHA * along * along * (3 - 2 * along)
        alpha = 1 - (1 - wanted) / (1 - painted)
        painted = wanted
        width, height = element.width + 2 * distance, element.height + 2 * distance
        if width <= 0 or height <= 0:
            continue
        radius = max(element.style.corner_radius + distance, 0.0)
        outline = QPainterPath()
        outline.addRoundedRect(QRectF(element.x - distance, element.y + elevation / 2 - distance, width, height), radius, radius)
        painter.fillPath(outline, QColor.fromRgbF(0.0, 0.0, 0.0, alpha))


def reach_of(painter: QPainter, element) -> tuple[int, int, int, int] | None:
    """The pixels of the painter's image a shadow can touch: left, top, width, height."""
    elevation = element.style.elevation
    stated = QRectF(element.x - elevation, element.y - elevation / 2, element.width + 2 * elevation, element.height + 2 * elevation)
    on_the_image = painter.worldTransform().mapRect(stated)
    device = painter.device()
    left, top = max(math.floor(on_the_image.left()), 0), max(math.floor(on_the_image.top()), 0)
    right, bottom = min(math.ceil(on_the_image.right()), device.width()), min(math.ceil(on_the_image.bottom()), device.height())
    if right <= left or bottom <= top:
        return None
    return left, top, right - left, bottom - top


def through_a_layer(paint, image_format):
    def draw_shadow(painter: QPainter, element) -> None:
        reach = reach_of(painter, element)
        if reach is None:
            return
        left, top, width, height = reach
        layer = QImage(width, height, image_format)
        layer.fill(0)
        inner = QPainter(layer)
        inner.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        inner.setWorldTransform(painter.worldTransform() * QTransform.fromTranslate(-left, -top))
        paint(inner, element)
        inner.end()
        painter.save()
        painter.resetTransform()
        painter.drawImage(QPoint(left, top), layer)
        painter.restore()

    return draw_shadow


def nested(deep: bool):
    return through_a_layer(as_it_was, DEEP if deep else SHALLOW)


def _outline(element, distance: float) -> QPainterPath:
    elevation = element.style.elevation
    path = QPainterPath()
    width, height = element.width + 2 * distance, element.height + 2 * distance
    if width <= 0 or height <= 0:
        return path
    radius = max(element.style.corner_radius + distance, 0.0)
    path.addRoundedRect(QRectF(element.x - distance, element.y + elevation / 2 - distance, width, height), radius, radius)
    return path


def _stated(along: float) -> float:
    return ALPHA * along * along * (3 - 2 * along)


def _summed(along: float) -> float:
    """The stated alpha summed from 0 to `along`."""
    return ALPHA * (along**3 - along**4 / 2)


def _outline_as_chords(element, distance: float) -> QPainterPath:
    """The same outline with its corners as the chords the renderer gives a fill's (issue #37)."""
    elevation = element.style.elevation
    width, height = element.width + 2 * distance, element.height + 2 * distance
    if width <= 0 or height <= 0:
        return QPainterPath()
    radius = max(element.style.corner_radius + distance, 0.0)
    return QPainterPath(runtime_renderer._outline(element.x - distance, element.y + elevation / 2 - distance, width, height, radius))


def paint_rings(layers: int, value: str, _outline=_outline):
    def paint(inner: QPainter, element) -> None:
        inner.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        elevation = element.style.elevation
        if value == "outer":
            alongs = [(layer + 0.5) / layers for layer in range(layers)]
            alphas = [_stated(along) for along in alongs]
        else:
            alongs = [layer / layers for layer in range(layers + 1)]
            alphas = [(_summed(alongs[layer + 1]) - _summed(alongs[layer])) * layers for layer in range(layers)] + [ALPHA]
        outer = _outline(element, elevation - alongs[0] * 2 * elevation)
        for index, alpha in enumerate(alphas):
            if outer.isEmpty():
                break
            if index + 1 < len(alongs):
                within = _outline(element, elevation - alongs[index + 1] * 2 * elevation)
            else:
                within = QPainterPath()
            ring = QPainterPath(outer)
            if not within.isEmpty():
                ring.addPath(within.toReversed())
            inner.fillPath(ring, QColor.fromRgbF(0.0, 0.0, 0.0, alpha))
            outer = within

    return paint


def paint_nested_added(layers: int):
    """The outlines at whole steps, each whole and added: what the rings of
    `paint_rings(layers, "mean")` sum to, with every outline's inside painted."""

    def paint(inner: QPainter, element) -> None:
        inner.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        elevation = element.style.elevation
        alphas = [(_summed((layer + 1) / layers) - _summed(layer / layers)) * layers for layer in range(layers)] + [ALPHA]
        painted = 0.0
        for index, alpha in enumerate(alphas):
            outline = _outline(element, elevation - index / layers * 2 * elevation)
            if outline.isEmpty():
                break
            inner.fillPath(outline, QColor.fromRgbF(0.0, 0.0, 0.0, alpha - painted))
            painted = alpha

    return paint


def rings(layers: int = 32, value: str = "mean", deep: bool = True):
    return through_a_layer(paint_rings(layers, value), DEEP if deep else SHALLOW)


def whole_layer(painter: QPainter, element) -> None:
    device = painter.device()
    layer = QImage(device.width(), device.height(), DEEP)
    layer.fill(QColor(0, 0, 0, 0))
    inner = QPainter(layer)
    inner.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    inner.setWorldTransform(painter.worldTransform())
    as_it_was(inner, element)
    inner.end()
    painter.save()
    painter.resetTransform()
    painter.drawImage(0, 0, layer)
    painter.restore()


def counted(side: int = 4):
    def draw_shadow(painter: QPainter, element) -> None:
        reach = reach_of(painter, element)
        if reach is None:
            return
        left, top, width, height = reach
        to_units, invertible = painter.worldTransform().inverted()
        scale = to_units.m11()
        elevation, radius = element.style.elevation, element.style.corner_radius
        xs = (left + (np.arange(width * side) + 0.5) / side) * scale
        ys = (top + (np.arange(height * side) + 0.5) / side) * scale
        qx = np.abs(xs - (element.x + element.width / 2))[None, :] - (element.width / 2 - radius)
        qy = np.abs(ys - (element.y + elevation / 2 + element.height / 2))[:, None] - (element.height / 2 - radius)
        distance = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - radius
        along = np.clip((elevation - distance) / (2 * elevation), 0, 1)
        alpha = (ALPHA * along * along * (3 - 2 * along)).reshape(height, side, width, side).mean(axis=(1, 3))
        pixels = np.zeros((height, width, 4), dtype=np.uint16)
        pixels[..., 3] = np.rint(alpha * 65535)
        layer = QImage(pixels.data, width, height, 8 * width, DEEP)
        painter.save()
        painter.resetTransform()
        painter.drawImage(QPoint(left, top), layer)
        painter.restore()

    return draw_shadow


WAYS = {
    "as it was": as_it_was,
    "whole image, 16 bits (#14's script)": whole_layer,
    "reach, 16 bits, nested": nested(True),
    "reach, 8 bits, nested": nested(False),
    "reach, 16 bits, rings, outer value": rings(32, "outer", True),
    "reach, 16 bits, rings, mean value": rings(32, "mean", True),
    "reach, 8 bits, rings, mean value": rings(32, "mean", False),
    "reach, 16 bits, nested, added": through_a_layer(paint_nested_added(32), DEEP),
    "reach, 16 bits, 64 rings, mean value": rings(64, "mean", True),
    "reach, 16 bits, 16 rings, mean value": rings(16, "mean", True),
    "reach, 16 bits, rings, mean value, chords": through_a_layer(paint_rings(32, "mean", _outline_as_chords), DEEP),
    "counted from 4 by 4 points": counted(4),
}


class drawing_with:
    """`runtime_renderer.draw` with its shadow drawn this way, for the length of a `with`."""

    def __init__(self, way) -> None:
        self.way = way

    def __enter__(self) -> None:
        self.kept = runtime_renderer._draw_shadow
        runtime_renderer._draw_shadow = self.way

    def __exit__(self, *exc) -> None:
        runtime_renderer._draw_shadow = self.kept
