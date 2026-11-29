"""The runtime renderer: deterministic vector drawing of a validated scene, and hit testing.

Drawing is Qt's painter on an off-screen image. No browser engine is in its
path: the project depends on PySide6-Essentials, which does not contain
QtWebEngine.

Both `draw` and `hit_test` take a `Scene`, which only scene validation can
produce, and both get an element's outline from `outline_of`. The shape a
pointer hits is therefore the shape that was filled.

What is drawn, per element, in the scene's drawing order:

- for `elevation` above zero, a shadow (below);
- the box as a rounded rectangle, filled with `fill`;
- a border in `border_colour`: what lies between the outline and the outline
  of the box `border_width` in from every side, whose corner radius is smaller
  by `border_width` and never less than zero. The border's cover of a pixel
  is the outline's less the inner outline's, however thin the border;
- for a bound element with text, the text as filled glyph outlines in
  `text_colour`, at `type_size` and `type_weight`, placed by `text_lines`.

`opacity` multiplies the element's own shadow, fill, border and text.

Corners. A corner is an arc of a circle, and it is given to Qt as straight
chords, none further than `ARC_FLATNESS` of a viewport unit from its arc. Qt
draws a curve it is given as 2 to 16 straight pieces whatever its size, which
is up to 36 levels of 255 from the share of a pixel the arc covers; a polygon
it draws to within about 3. Measured in issue #37. A box without a corner
radius is the plain rectangle. A shadow's outlines are left to Qt's curves:
the shadow is within about 3 levels of the one described below either way.

Text. Where text sits in its box is a rule of this renderer, not a scene
value. A text-area's text is one line per line feed, the first line half a
line height in from the top and left edges, lines `LINE_PITCH` line heights
apart. Any other text is one line on the box's vertical centre: a button's is
centred horizontally, the rest starts as far from the left edge as the line is
from the top edge. Text is never elided, wrapped or clipped.

Shadow. An element of elevation e casts the shape of its own outline moved
down by e / 2, in black. With d the distance from that moved outline (negative
inside), the shadow's alpha is `SHADOW_ALPHA` where d <= -e, zero where
d >= e, and falls between the two as a smoothstep of d. It is drawn as
`SHADOW_LAYERS` nested outlines, so it is vectors like everything else and is
the same shadow at every scale. A shadow is not part of the shape that is hit.
"""

from __future__ import annotations

import functools
import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import QBuffer, QIODevice, QPointF, QRectF
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPolygonF

from core_ultra import typography
from core_ultra.documents_adapter import BoundElement
from core_ultra.scene import Element, Scene

LINE_PITCH = 1.25
SHADOW_ALPHA = 0.24
SHADOW_LAYERS = 32
ARC_FLATNESS = 1 / 1024


def outline_of(element: Element) -> QPainterPath:
    """The element's drawn shape, in viewport units."""
    return QPainterPath(_outline(element.x, element.y, element.width, element.height, element.style.corner_radius))


def text_lines(element: Element) -> tuple[tuple[str, float, float], ...]:
    """Each line of the element's text with the top left corner of that line, in viewport units."""
    style, bound = element.style, element.bound
    scale = typography.reference_scale(style.type_size)
    line_height = typography.line_height(style.type_size, style.type_weight)
    if bound.role == "text-area":
        inset = line_height / 2
        return tuple(
            (text, element.x + inset, element.y + inset + index * LINE_PITCH * line_height)
            for index, text in enumerate(bound.text.split("\n"))
        )
    inset = (element.height - line_height) / 2
    if bound.role == "button":
        x = element.x + (element.width - typography.shape(bound.text, style.type_weight).advance * scale) / 2
    else:
        x = element.x + max(inset, 0.0)
    return ((bound.text, x, element.y + inset),)


def draw(scene: Scene, scale: float = 1.0) -> np.ndarray:
    """Draw the scene. Returns RGBA pixels, shape (height, width, 4), 8 bits a channel.

    `scale` is pixels per viewport unit. The scene is drawn as vectors at that
    scale, never drawn small and enlarged.
    """
    _require_scene(scene)
    if not (isinstance(scale, (int, float)) and math.isfinite(scale) and scale > 0):
        raise ValueError(f"scale is {scale!r}; it is a finite number above zero")
    typography.ensure_gui()

    width = math.ceil(scene.viewport_width * scale - 1e-9)
    height = math.ceil(scene.viewport_height * scale - 1e-9)
    image = QImage(width, height, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(QColor(0, 0, 0, 0))

    painter = QPainter(image)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.scale(scale, scale)
        for element in scene.elements:
            _draw_element(painter, element)
    finally:
        painter.end()

    image = image.convertToFormat(QImage.Format.Format_RGBA8888)
    pixels = np.frombuffer(image.constBits(), dtype=np.uint8)
    return pixels.reshape(height, image.bytesPerLine() // 4, 4)[:, :width].copy()


def hit_test(scene: Scene, x: float, y: float) -> BoundElement | None:
    """The bound element drawn topmost at this point, in viewport units, or None.

    A structural element with a visible fill covers whatever was drawn before
    it, as it does in the image.
    """
    _require_scene(scene)
    point = QPointF(x, y)
    for element in reversed(scene.elements):
        if not (element.x <= x <= element.x + element.width and element.y <= y <= element.y + element.height):
            continue
        if not outline_of(element).contains(point):
            continue
        if element.bound is not None:
            return element.bound
        if element.style.fill[3] * element.style.opacity > 0:
            return None
    return None


def write_png(image: np.ndarray, path: str | Path) -> None:
    """Save pixels returned by `draw` as a PNG file."""
    height, width, _ = image.shape
    data = np.ascontiguousarray(image)
    if not QImage(data.data, width, height, 4 * width, QImage.Format.Format_RGBA8888).save(str(path), "PNG"):
        raise OSError(f"could not write {path}")


def png_bytes(image: np.ndarray) -> bytes:
    """Pixels returned by `draw` as the bytes of a PNG file."""
    height, width, _ = image.shape
    data = np.ascontiguousarray(image)
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    if not QImage(data.data, width, height, 4 * width, QImage.Format.Format_RGBA8888).save(buffer, "PNG"):
        raise OSError("could not encode a PNG")
    return bytes(buffer.data())


def _require_scene(scene: object) -> None:
    if not isinstance(scene, Scene):
        raise TypeError("the runtime renderer reads a validated Scene; pass the candidate through scene.validate")


def _colour(rgba: tuple[float, float, float, float]) -> QColor:
    return QColor.fromRgbF(*rgba)


@functools.lru_cache(maxsize=4096)
def _outline(x: float, y: float, width: float, height: float, radius: float) -> QPainterPath:
    """The rounded rectangle as a closed outline of straight lines: the
    corners' arcs as chords, as the top of this file says. Empty for a box
    without an area. The path is kept and shared, so it is copied before
    anything is added to it.

    A radius is at most half the shorter side, as in a valid scene.
    """
    path = QPainterPath()
    if width <= 0 or height <= 0:
        return path
    radius = min(radius, width / 2, height / 2)
    if radius <= 0:
        path.addRect(QRectF(x, y, width, height))
        return path
    lower_right, lower_left, upper_left, upper_right = _quarter(radius)
    right, bottom = x + width - radius, y + height - radius
    left, top = x + radius, y + radius
    # Clockwise on the screen from the right side's lower end. Where an arc
    # meets a side the point is written from the box itself, so the sides are
    # exactly upright and level.
    outline = QPolygonF()
    for start, arc, centre, end in (
        ((x + width, bottom), lower_right, (right, bottom), (right, y + height)),
        ((left, y + height), lower_left, (left, bottom), (x, bottom)),
        ((x, top), upper_left, (left, top), (left, y)),
        ((right, y), upper_right, (right, top), (x + width, top)),
    ):
        outline.append(QPointF(*start))
        outline.append(arc.translated(*centre))
        outline.append(QPointF(*end))
    path.addPolygon(outline)
    path.closeSubpath()
    return path


@functools.lru_cache(maxsize=4096)
def _quarter(radius: float) -> tuple[QPolygonF, QPolygonF, QPolygonF, QPolygonF]:
    """The points between the two ends of a quarter circle about (0, 0), for
    each corner in turn: lower right, lower left, upper left, upper right,
    each in the order the outline passes them. The four are one mirrored.

    The chords are steps of one angle. A chord across an angle a is
    r * (1 - cos(a / 2)) from its arc at its middle.
    """
    widest = 2 * math.acos(max(1 - ARC_FLATNESS / radius, 0.0))
    chords = max(math.ceil(math.pi / 2 / widest), 1)
    points = [(radius * math.cos(step * math.pi / 2 / chords), radius * math.sin(step * math.pi / 2 / chords)) for step in range(1, chords)]
    lower_right = QPolygonF([QPointF(across, down) for across, down in points])
    lower_left = QPolygonF([QPointF(-across, down) for across, down in reversed(points)])
    upper_left = QPolygonF([QPointF(-across, -down) for across, down in points])
    upper_right = QPolygonF([QPointF(across, -down) for across, down in reversed(points)])
    return lower_right, lower_left, upper_left, upper_right


def _draw_element(painter: QPainter, element: Element) -> None:
    style = element.style
    painter.setOpacity(style.opacity)

    if style.elevation > 0:
        _draw_shadow(painter, element)

    if style.fill[3] > 0:
        painter.fillPath(outline_of(element), _colour(style.fill))

    if style.border_width > 0 and style.border_colour[3] > 0:
        # Filled, not stroked: the outline with the outline one border in cut
        # out of it, a path being filled where a point is inside an odd number
        # of its outlines. The border lies wholly inside the shape that is
        # hit, and its outer edge is the fill's own at every corner radius.
        #
        # The inner outline is wound the other way from the outer. Measured
        # in issue #40: Qt applies the odd-number rule to a pixel's summed
        # cover, not to its parts. Wound the same way, a pixel both outlines
        # cross got their covers added and folded back at 1, where the border
        # covers one less the other. Wound opposite ways the sum is that
        # difference, however thin the border.
        border = style.border_width
        ring = outline_of(element)
        ring.addPath(
            _outline(
                element.x + border,
                element.y + border,
                element.width - 2 * border,
                element.height - 2 * border,
                max(style.corner_radius - border, 0.0),
            ).toReversed()
        )
        painter.fillPath(ring, _colour(style.border_colour))

    if element.bound is not None and element.bound.text:
        scale = typography.reference_scale(style.type_size)
        for text, x, y in text_lines(element):
            if not text:
                continue
            painter.save()
            painter.translate(x, y)
            painter.scale(scale, scale)
            painter.fillPath(typography.shape(text, style.type_weight).outline, _colour(style.text_colour))
            painter.restore()


def _draw_shadow(painter: QPainter, element: Element) -> None:
    """The shadow described at the top of this file, outermost outline first.

    Each outline is given the alpha that brings what has been painted so far
    to the shadow's alpha at that outline's distance.
    """
    elevation = element.style.elevation
    painted = 0.0
    for layer in range(SHADOW_LAYERS):
        distance = elevation - (layer + 0.5) * 2 * elevation / SHADOW_LAYERS
        along = (elevation - distance) / (2 * elevation)
        wanted = SHADOW_ALPHA * along * along * (3 - 2 * along)
        alpha = 1 - (1 - wanted) / (1 - painted)
        painted = wanted
        width, height = element.width + 2 * distance, element.height + 2 * distance
        if width <= 0 or height <= 0:
            continue
        radius = max(element.style.corner_radius + distance, 0.0)
        # Qt's own curve, not chords: each outline is so faint that the shadow
        # is as near the one described either way, and chords more than double
        # the time of a draw.
        outline = QPainterPath()
        outline.addRoundedRect(
            QRectF(element.x - distance, element.y + elevation / 2 - distance, width, height), radius, radius
        )
        painter.fillPath(outline, QColor.fromRgbF(0.0, 0.0, 0.0, alpha))
