"""The training renderer: a scene's numbers as tensors, drawn so that gradients reach them.

Drawing is PyTorch and nothing else, and it was built in stages. This is stage
3, the last: the rounded rectangle with fill and opacity, the border, text,
and the shadow. `SUPPORT` says, for every primitive of the scene schema,
whether it is drawn and which attributes receive gradients; `core-ultra
renderer check` verifies each of those cells and writes the support matrix. A
stage is used in training only after its checks pass, and a check is of this
file as it was when the check ran: its record holds `source_sha256`, the
hash of this file as it was read when the module was loaded, and a record of
another hash does not vouch for this renderer (`render_loss.vouch`). After
any change to this file the check is run again. The hash is of this file
alone: not of `typography`, which shapes a text's glyphs for both renderers,
nor of PyTorch or Qt, which a record's doctor record names.

What is drawn, per element, in the order the elements are given:

- a shadow (below), under everything else of the element;
- the box as a rounded rectangle, filled with `fill`;
- a border in `border_colour`: what lies between the box's outline and the
  outline of the box `border_width` in from every side, whose corner radius
  is smaller by `border_width` and never less than zero. It is the ring the
  runtime renderer fills, not a stroke;
- the element's text, in `text_colour` at `type_size`, from a mask (below).

`opacity` multiplies the alpha of the element's own shadow, fill, border and
text.

Every primitive of the scene schema is drawn: `NOT_DRAWN` is empty. `NOT_SEEN`
lists where an image from this renderer is still not the runtime renderer's,
and what of a scene a loss over its pixels cannot teach; `renderer check`
measures how closely the two renderers agree.

Shadow. A shadow has three values of its own: a colour, an offset and a blur.
It is cast by the element's own outline, moved by the offset. With d the
distance from that moved outline (negative inside it), the shadow's alpha is
the colour's alpha where d <= -blur, zero where d >= blur, and falls between
the two as a smoothstep of d. That is the shadow the runtime renderer states
and draws as 32 nested outlines; here it is the smooth fall those outlines
step along. A scene has one value for it, the elevation, and `shadow_of` is
the runtime renderer's rule, written again here: an element of elevation e
above zero casts a black shadow moved down by e / 2, with a blur of e, and an
element of no elevation casts none. The shadow's alpha is `SHADOW_ALPHA` from
an elevation of `SHADOW_FULL_FROM`, one viewport unit, up, and fades in below
it: `SHADOW_ALPHA` times e over `SHADOW_FULL_FROM`. So a picture does not
jump at an elevation of zero, and an elevation a hair above zero, as a scene
model writes for a true zero, draws next to nothing (issue #51). Gradients
reach an elevation through the offset and the blur it sets, and below
`SHADOW_FULL_FROM` through the alpha too.

A pixel's shadow is the mean of that fall over the pixel, taken along the
direction to the outline's nearest point as if the outline were straight
there. Where the outline is straight and upright that is the true mean,
whatever the blur, a blur of zero included. At a corner it is close when the
blur is two pixels or more, and `renderer check` measures what it costs
below that.

Text. The strings are supplied, never predicted, and nothing about which
glyphs are drawn or where they sit in their line carries a gradient. A text
is made once into a mask, by `text_of`, and the mask is kept:

- the string is shaped by `typography.shape`, as the runtime renderer shapes
  it: one font, Inter, at the nearest of its nine weights, at one reference
  size, with no hinting, so that a line at any type size is that line scaled;
- a text area's text is one line for each line feed, `LINE_PITCH` line
  heights apart; any other text is one line. Nothing is wrapped, elided or
  clipped;
- the glyphs' outlines, their curves cut into chords no further than
  `MASK_FLATNESS` of a reference unit from the curve and their overlaps
  taken out, are filled by Qt's painter into an image of `mask_size` texels
  to the em. A texel holds, in 8 bits, the share of it the glyphs cover.

`draw` reads the mask as a surface that runs straight between the centres of
neighbouring texels, and a pixel's cover is the mean of that surface over the
pixel: exact for the surface, at any type size and any scale, and smooth in
where the text is and how large. Where a text sits in its element's box is
the runtime renderer's rule, written again here: a text area's text starts
half a line height in from the top and left edges; a button's line is centred
in the box; any other line is centred vertically and starts as far from the
left edge as it is from the top. Gradients therefore reach the element's `x`
and `y`, the `height` of an element whose line is centred on it, the `width`
of a button, the `type_size`, the `text_colour` and the `opacity`. The type
weight chooses a mask and receives none: it is font choice.

Drawing order. Elements are composited one over the other in the order they
are given, which `elements_of` takes from the scene's tree: a parent before
its children, siblings as the scene lists them. Nothing here sorts by a
predicted value, and drawing order receives no gradient.

Coverage. A pixel is a unit square. How much of it an element covers is the
lesser of two areas, neither ever less than the true one:

- the area of the pixel inside the element's box, corners ignored, which is
  exact for any box without a corner radius, however thin;
- at a corner, the area of the pixel on the near side of the straight line
  that touches the corner's arc at the point nearest the pixel's centre.

So an arc is drawn as its tangent. `renderer check` measures what that costs
against exact cover. A border's cover is the cover of the outline less the
cover of the outline one border width in, which is never below zero: where
both have an arc the two arcs share a centre, so their tangents at a pixel
are parallel and the inner one lies inside the outer.

Compositing is source over, on transparent black, with no colour management:
channel values are blended as given, as the runtime renderer blends them.

Gradients. Coverage is piecewise smooth. A pixel wholly inside or wholly
outside an element gives no gradient to that element's position, size or
corner radius; only the pixels its outline crosses do. Where an edge lies
exactly on a pixel boundary the gradient is taken from the pixel the edge is
leaving, once, so that an edge on a whole number is not counted twice.

Values. `draw` validates nothing that carries a gradient, because a training
step cannot stop to refuse a prediction. A corner radius is used within 0 to
half the box's shorter side, as scene validation bounds it, and past that
bound it receives no gradient. A box with a width or height at or below zero
draws nothing. A border width is used from zero up: below zero it draws
nothing and receives no gradient, and from half the box's shorter side up the
border fills the whole outline. A type size at or below zero draws no text.
Colour channels and opacity are used as given; the caller keeps them in 0 to
1. `LIMITS` lists what a caller must know.
"""

from __future__ import annotations

import functools
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from core_ultra.scene import Scene

STAGE = 3
# This file as it was read when the module was loaded, by its SHA-256.
_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
# The alpha of the shadow an elevation casts, and the elevation in viewport
# units from which the shadow has all of it: the runtime renderer's, written again.
SHADOW_ALPHA = 0.24
SHADOW_FULL_FROM = 1.0
# Texels to the em in a text's mask, unless a caller asks for another.
MASK_SIZE = 128
# How far, in reference units (hundredths of an em), a chord may be from the
# glyph's curve it stands for.
MASK_FLATNESS = 1 / 64
# Line heights from one line of a text area to the next: the runtime renderer's.
LINE_PITCH = 1.25
# The size `typography` shapes at: a reference unit is a hundredth of an em.
_REFERENCE_SIZE = 100.0
# The three rules that place a text in its element's box, by role.
_TEXT_AREA, _BUTTON, _OTHER = 0, 1, 2

# The starting support matrix (spec, "Training renderer"). `gradients` lists
# the attributes gradients reach; `not_differentiable` those they never will.
# Whether a cell is verified is not stated here: `renderer check` measures it.
SUPPORT: tuple[dict[str, object], ...] = (
    {
        "primitive": "rounded rectangle with fill and opacity",
        "stage": 1,
        "drawn": True,
        "gradients": ("x", "y", "width", "height", "corner_radius", "fill", "opacity"),
        "not_differentiable": ("drawing order",),
    },
    {
        "primitive": "border",
        "stage": 2,
        "drawn": True,
        # Its own two values, and the element's values that shape and fade it.
        "gradients": ("border_width", "border_colour", "x", "y", "width", "height", "corner_radius", "opacity"),
        "not_differentiable": ("drawing order",),
    },
    {
        "primitive": "text",
        "stage": 2,
        "drawn": True,
        # Position is the element's x and y; its width and height move a text
        # that is centred on them. Type size is here because its check passes.
        "gradients": ("x", "y", "width", "height", "text_colour", "opacity", "type_size"),
        "not_differentiable": ("font choice", "shaping", "line wrapping", "drawing order"),
    },
    {
        "primitive": "shadow",
        "stage": 3,
        "drawn": True,
        # Its own three values; the scene's one value, which sets the offset
        # and the blur, and below one unit the alpha, by `shadow_of`; and the
        # element's values that shape and fade it. The blur is here because
        # its check passes.
        "gradients": ("shadow_offset", "shadow_colour", "shadow_blur", "elevation", "x", "y", "width", "height", "corner_radius", "opacity"),
        "not_differentiable": ("drawing order",),
    },
)
NOT_DRAWN = tuple(str(row["primitive"]) for row in SUPPORT if not row["drawn"])

# What a loss over this renderer's pixels cannot see: where its image is not
# the runtime renderer's, which of a scene's values it gives no gradient to,
# and what neither renderer draws. `renderer check` writes this list into its
# record beside the agreement it measured, for the report.
NOT_SEEN = (
    "Drawn, but not as the runtime renderer draws it: a shadow is the smooth fall of alpha the runtime renderer "
    "states, where the runtime renderer draws 32 nested outlines, each a step in alpha.",
    "Drawn, but not as the runtime renderer draws it: over something painted, and under an element whose "
    "opacity is below 1, a shadow is the stated shadow, composited once. The runtime renderer paints each of its "
    "32 faint outlines into 8 bits a channel, which rounds each: over a painted backdrop, a dark one most, and "
    "under an opacity, its shadow is lighter or darker than the stated one over its whole area, and at an "
    "opacity of about 0.1 it is missing (issue #46).",
    "Drawn, but not as the runtime renderer draws it: a shadow's fall across a pixel is taken along one "
    "direction, which is off on the pixels of a corner, most at a square corner of a shadow whose blur is under "
    "about two pixels.",
    "Drawn, but not as the runtime renderer draws it: a corner's arc is its tangent, so a corner of radius under "
    "about two pixels is too full on its own few pixels, a border's corners and a shadow's included.",
    "Drawn, but not as the runtime renderer draws it: a text's edges are softer, by about a texel of its mask.",
    "Drawn, but not as the runtime renderer draws it: nothing is rounded to 8 bits a channel.",
    "No gradient: drawing order, and so which element is whose parent. The elements are composited in the order "
    "given.",
    "No gradient: an element's type, identity, role, binding and state. Neither renderer draws them, so two scenes "
    "that differ only in these are one picture.",
    "No gradient: the text itself, the font, the type weight, shaping and line wrapping. The strings are "
    "supplied, and a weight picks one of nine masks.",
    "No gradient: an elevation of zero. No shadow is drawn and nothing in the picture says one should be, so an "
    "elevation is learned from the picture only once it is above zero.",
    "No gradient: whatever lies under an opaque element or outside the viewport, and every value but the "
    "opacity of an element whose opacity is zero.",
    "No gradient: the position, size and corner radius of an element none of whose edges, ink or shadow falls on "
    "a pixel that differs from the target. The picture refines a place; it does not find one.",
    "Drawn by neither renderer: clipping, wrapping or elision of text, images, icons, gradients of colour, and "
    "any effect the scene schema has no value for.",
)

# What a caller must know before taking a loss through `draw`. Each is the
# renderer's true behaviour, covered by a test, and not a fault to repair.
LIMITS = (
    "An arc is drawn as its tangent, which never covers less than the arc: a corner of radius under about two "
    "pixels is drawn too full on its own few pixels, and a rounded element's whole cover changes a little with "
    "where its corners fall among the pixels.",
    "Position, size and corner radius receive a gradient only from the pixels the outline crosses. An element "
    "that shares no differing pixel with its target has no gradient in position.",
    "A corner radius past half the box's shorter side is drawn as that half and receives no gradient; a "
    "prediction is kept inside the bound to be learned.",
    "A box with a width or height at or below zero draws nothing and receives no gradient.",
    "A border width below zero draws nothing and receives no gradient; at zero it draws nothing and receives one. "
    "A border width of half the box's shorter side or more fills the whole outline and receives no gradient from "
    "there on; a prediction is kept inside the two bounds to be learned.",
    "A border's corner changes formula where the border width equals the corner radius: the inner outline's "
    "corner is square from there on, and the gradient in either number is one-sided at that point.",
    "Text is the supplied strings in one font, Inter, at the nearest of nine weights. Which glyphs are drawn, "
    "where they sit in their line, and the type weight receive no gradient: font choice and shaping are not "
    "differentiable, and a weight picks one of nine masks.",
    "Nothing is wrapped, elided or clipped: a text area's text is one line for each line feed and any other text "
    "is one line, whatever the box's size. Line wrapping is not differentiable because there is none.",
    "A text's mask holds a fixed number of texels to the em (`MASK_SIZE` unless asked otherwise), 8 bits each, and "
    "is read as a surface that runs straight between texels, which softens an edge by about a texel: text is a "
    "little softer than exact cover at every size, and more the fewer texels there are to a pixel.",
    "A text's position receives a gradient only from pixels where its ink and its target's differ. Along its "
    "line that points at the target only within about a stroke's width of it, and further off it is the "
    "gradient of whichever strokes happen to overlap; across its line it points at the target for as long as "
    "the two lines overlap.",
    "Where a text sits in its box is the runtime renderer's rule: gradients reach the box's x and y, its height "
    "where the line is centred on it, and its width for a button only. A line that starts at the left edge of a "
    "box shorter than a line is high stays at that edge, and its x changes formula there.",
    "A type size at or below zero draws no text and receives no gradient.",
    "A character the font has no glyph for cannot be made into a mask: `text_of` raises `typography.TextNotDrawable`.",
    "A text costs, for each draw, its mask's texels times the image's height and its mask's columns times the "
    "image's pixels, and a batch holds every mask of every scene in it. Like every element it is drawn over the "
    "whole image.",
    "Every element pays for a border and every element with text for its text, whatever their values: a border "
    "of no width costs what a border costs.",
    "A shadow is drawn for every element that is given one, under its own fill: with a fill that is not opaque, "
    "or an opacity below 1, the shadow shows through the element, as it does in the runtime renderer.",
    "An elevation at or below zero casts no shadow and receives no gradient: `shadow_of` gives it a colour of no "
    "alpha, as the runtime renderer draws none. Above zero a shadow fades in: its alpha is `SHADOW_ALPHA` times "
    "the elevation over `SHADOW_FULL_FROM`, and `SHADOW_ALPHA` from there up, as in the runtime renderer, so an "
    "elevation a hair above zero draws next to nothing and the picture pushes it down. The alpha's gradient in "
    "the elevation is one-sided at one unit, where the fade ends: there it is the full shadow's, none.",
    "A shadow's blur is used from zero up: below zero it is drawn as zero and receives no gradient. A blur of "
    "zero is the outline itself with a hard edge. Through a straight upright edge, a blur smaller than the "
    "edge's distance to the sides of the pixel it crosses changes no pixel and has no gradient.",
    "A shadow's fall across a pixel is taken along the direction to the outline's nearest point, as if the "
    "outline were straight there. At a corner that is not the true mean over the pixel: most at a square corner "
    "of a shadow whose blur is under about two pixels, where the pixels of the corner are too dark.",
    "Inside an outline the direction to its nearest point turns on the lines that run in from its corners, at "
    "45 degrees: a pixel whose centre is on one, and within the blur of the edge, has a one-sided gradient.",
    "A shadow's offset and blur receive a gradient only from pixels where the shadow's fall and the target "
    "differ: like a box, a shadow that does not touch its target is not pulled toward it.",
    "A shadow of a box with a width or height at or below zero is not drawn.",
    "Every element pays for a shadow when shadows are given, whatever its elevation, as it pays for a border.",
    "Colour channels and opacity are used as given, in or out of 0 to 1.",
    "Drawing order is the order the elements are given in and receives no gradient.",
)


@dataclass(frozen=True)
class Text:
    """One element's supplied text, as `text_of` makes it.

    With any leading batch dimensions, which `draw` meets with the batch
    dimensions of the element's numbers:

    - `mask`: (..., rows, columns), the share of each texel the glyphs cover,
      0 to 1, the texels on its four edges empty;
    - `origin`: (..., 2), the x and y of the mask's top left corner from the
      top left corner of the text's first line, in reference units;
    - `advance`: (...), the width of the line in reference units, which
      centres a button's text;
    - `line_height`: (...), ascent plus descent in reference units;
    - `placement`: (..., 3), a one in the place of the rule that places the
      text: a text area's, a button's, any other's;
    - `texel`: the side of a texel in reference units.

    A reference unit is a hundredth of an em. None of these receives a
    gradient: they are the supplied string and the font.
    """

    mask: Tensor
    origin: Tensor
    advance: Tensor
    line_height: Tensor
    placement: Tensor
    texel: float


@dataclass(frozen=True)
class Elements:
    """The numbers of a scene's elements that this stage draws, in drawing order.

    N elements, with any leading batch dimensions:

    - `box`: (..., N, 4), x, y, width and height in viewport units;
    - `fill`: (..., N, 4), red, green, blue and alpha in 0 to 1, alpha not
      premultiplied;
    - `corner_radius`: (..., N), in viewport units;
    - `opacity`: (..., N), in 0 to 1;
    - `border_colour`: (..., N, 4), as `fill`;
    - `border_width`: (..., N), in viewport units;
    - `text_colour`: (..., N, 4), as `fill`;
    - `type_size`: (..., N), in viewport units to the em;
    - `text`: N entries, each element's `Text` or None for an element
      without text;
    - `shadow_colour`: (..., N, 4), as `fill`;
    - `shadow_offset`: (..., N, 2), how far right and down the shadow is
      moved, in viewport units;
    - `shadow_blur`: (..., N), in viewport units.

    The border's two are given together or not at all; without them no
    element has a border. The text's three likewise; without them no element
    has text. The shadow's three likewise; without them no element has a
    shadow. `shadow_of` gives the three an elevation casts.
    """

    box: Tensor
    fill: Tensor
    corner_radius: Tensor
    opacity: Tensor
    border_colour: Tensor | None = None
    border_width: Tensor | None = None
    text_colour: Tensor | None = None
    type_size: Tensor | None = None
    text: tuple[Text | None, ...] | None = None
    shadow_colour: Tensor | None = None
    shadow_offset: Tensor | None = None
    shadow_blur: Tensor | None = None


def source_sha256() -> str:
    """The SHA-256 of this file as it was read when the module was loaded:
    which training renderer a `renderer check` record is of. Taken once, so
    an edit made while a check or a run is going is not taken for the code
    that drew."""
    return _SOURCE_SHA256


def shadow_of(elevation: Tensor) -> dict[str, Tensor]:
    """The shadow an elevation casts, as the three fields of `Elements`.

    `elevation` is (..., N), in viewport units. Above zero: black, moved
    down by half the elevation, with a blur of the elevation, at alpha
    `SHADOW_ALPHA` from `SHADOW_FULL_FROM` up and `SHADOW_ALPHA` times the
    elevation over `SHADOW_FULL_FROM` below it, which is the runtime
    renderer's rule. At or below zero: a colour of no alpha, no offset and no
    blur, so nothing is drawn and the elevation receives no gradient. Above
    zero, gradients reach the elevation through the offset and the blur,
    and below `SHADOW_FULL_FROM` through the alpha.
    """
    lifted = elevation > 0
    height = torch.where(lifted, elevation, torch.zeros_like(elevation))
    nothing = torch.zeros_like(elevation)
    # The share of its full alpha the shadow has. From `SHADOW_FULL_FROM` up
    # it is exactly 1, so the shadow there is the one cast before there was a
    # fade, to the last bit.
    share = torch.where(elevation >= SHADOW_FULL_FROM, torch.ones_like(elevation), height / SHADOW_FULL_FROM)
    return {
        "shadow_colour": torch.stack([nothing, nothing, nothing, share * SHADOW_ALPHA], dim=-1),
        "shadow_offset": torch.stack([nothing, height / 2], dim=-1),
        "shadow_blur": height,
    }


def elements_of(scene: Scene, dtype: torch.dtype = torch.float32, device: torch.device | str = "cpu", mask_size: int = MASK_SIZE) -> Elements:
    """A validated scene's elements as tensors, in the scene's drawing order,
    each bound element's text as a mask of `mask_size` texels to the em and
    each element's elevation as the shadow it casts."""
    if not isinstance(scene, Scene):
        raise TypeError("elements_of reads a validated Scene; pass the candidate through scene.validate")

    def tensor(rows: list) -> Tensor:
        return torch.tensor(rows, dtype=dtype, device=device)

    elements = scene.elements
    return Elements(
        box=tensor([[element.x, element.y, element.width, element.height] for element in elements]),
        fill=tensor([list(element.style.fill) for element in elements]),
        corner_radius=tensor([element.style.corner_radius for element in elements]),
        opacity=tensor([element.style.opacity for element in elements]),
        border_colour=tensor([list(element.style.border_colour) for element in elements]),
        border_width=tensor([element.style.border_width for element in elements]),
        text_colour=tensor([list(element.style.text_colour) for element in elements]),
        type_size=tensor([element.style.type_size for element in elements]),
        text=tuple(
            None if element.bound is None else text_of(element.bound.text, element.bound.role, element.style.type_weight, dtype, device, mask_size)
            for element in elements
        ),
        **shadow_of(tensor([element.style.elevation for element in elements])),
    )


def text_of(
    text: str, role: str, type_weight: float, dtype: torch.dtype = torch.float32, device: torch.device | str = "cpu", mask_size: int = MASK_SIZE
) -> Text | None:
    """A supplied string as the mask `draw` draws, or None when it has no ink.

    `role` is the bound element's, which says how the text is laid out and
    placed in its box: a `text-area`'s is one line for each line feed, a
    `button`'s is one centred line, any other's one line from the left.
    `type_weight` picks the font's weight. The mask is made once for each
    text, weight and `mask_size` and kept.
    """
    if not (isinstance(mask_size, int) and not isinstance(mask_size, bool) and 8 <= mask_size <= 512):
        raise ValueError(f"mask_size is {mask_size!r}; it is a whole number of texels to the em from 8 to 512")
    lines = tuple(text.split("\n")) if role == "text-area" else (text,)
    made = _mask(lines, float(type_weight), mask_size)
    if made is None:
        return None
    mask, origin, advance, line_height = made
    rule = {"text-area": _TEXT_AREA, "button": _BUTTON}.get(role, _OTHER)

    def tensor(values: object) -> Tensor:
        return torch.tensor(values, dtype=dtype, device=device)

    return Text(
        mask=torch.from_numpy(mask).to(dtype).to(device) / 255,
        origin=tensor(origin),
        advance=tensor(advance),
        line_height=tensor(line_height),
        placement=tensor([float(rule == place) for place in (_TEXT_AREA, _BUTTON, _OTHER)]),
        texel=_REFERENCE_SIZE / mask_size,
    )


@functools.lru_cache(maxsize=1024)
def _mask(lines: tuple[str, ...], weight: float, mask_size: int) -> tuple[np.ndarray, tuple[float, float], float, float] | None:
    """The lines' glyphs as cover in 8 bits, shape (rows, columns), with where
    its top left corner is from the first line's, the first line's advance
    and the line height, all in reference units. None when nothing has ink.

    This is the only place the training renderer uses Qt, and it runs once
    for each text: the outlines are `typography`'s, the same the runtime
    renderer fills, given to Qt's painter as polygons that do not overlap,
    because it fills those to within about 4 levels of 255 and a curve, or
    two contours that cross one pixel, to no such bound (issues #37, #40
    and #41).
    """
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPolygonF

    from core_ultra import typography

    typography.ensure_gui()
    line_height = typography.line_height(_REFERENCE_SIZE, weight)
    outline = QPainterPath()
    # Filled by winding, as the runtime renderer fills them: the contours of a
    # variable font's glyphs overlap.
    outline.setFillRule(Qt.FillRule.WindingFill)
    for index, line in enumerate(lines):
        for contour in _chords(typography.shape(line, weight).outline):
            contour = contour + (0.0, index * LINE_PITCH * line_height)
            outline.addPolygon(QPolygonF([QPointF(x, y) for x, y in contour.tolist()]))
            outline.closeSubpath()
    # The overlaps are taken out before Qt fills: it fills a pixel that two
    # contours cross too full (issues #40 and #41).
    outline = outline.simplified()
    bounds = outline.boundingRect()
    if outline.isEmpty() or bounds.width() <= 0 or bounds.height() <= 0:
        return None

    texel = _REFERENCE_SIZE / mask_size
    # Whole texels around the ink, and one empty texel more on every side.
    left, top = math.floor(bounds.left() / texel) - 1, math.floor(bounds.top() / texel) - 1
    columns, rows = math.ceil(bounds.right() / texel) + 1 - left, math.ceil(bounds.bottom() / texel) + 1 - top
    image = QImage(columns, rows, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(QColor(0, 0, 0, 0))
    painter = QPainter(image)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.translate(-left, -top)
        painter.scale(1 / texel, 1 / texel)
        painter.fillPath(outline, QColor(255, 255, 255, 255))
    finally:
        painter.end()
    image = image.convertToFormat(QImage.Format.Format_RGBA8888)
    pixels = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(rows, image.bytesPerLine() // 4, 4)
    return pixels[:, :columns, 3].copy(), (left * texel, top * texel), typography.shape(lines[0], weight).advance, line_height


def _chords(outline: object) -> list[np.ndarray]:
    """A path of lines and cubic curves as closed polygons, shape (points, 2)
    each: every curve cut at equal steps into chords none of which is further
    than `MASK_FLATNESS` from it."""
    from PySide6.QtGui import QPainterPath

    move, line, curve = QPainterPath.ElementType.MoveToElement, QPainterPath.ElementType.LineToElement, QPainterPath.ElementType.CurveToElement
    contours: list[list[tuple[float, float]]] = []
    index, count = 0, outline.elementCount()
    while index < count:
        element = outline.elementAt(index)
        point = (element.x, element.y)
        if element.type == move:
            contours.append([point])
        elif element.type == line:
            contours[-1].append(point)
        elif element.type == curve:
            start = np.array(contours[-1][-1])
            first, second, end = np.array(point), *(np.array((outline.elementAt(index + more).x, outline.elementAt(index + more).y)) for more in (1, 2))
            # A cubic cut into n equal steps is within 3/4 of its largest
            # second difference, over n squared, of its chords.
            bend = max(np.abs(start - 2 * first + second).max(), np.abs(first - 2 * second + end).max())
            steps = max(math.ceil(math.sqrt(0.75 * bend / MASK_FLATNESS)), 1)
            along = (np.arange(1, steps + 1) / steps)[:, None]
            points = (1 - along) ** 3 * start + 3 * (1 - along) ** 2 * along * first + 3 * (1 - along) * along**2 * second + along**3 * end
            contours[-1].extend(map(tuple, points.tolist()))
            index += 2
        index += 1
    return [np.array(contour) for contour in contours if len(contour) >= 3]


def draw(elements: Elements, viewport: tuple[float, float], scale: float = 1.0) -> Tensor:
    """Draw the elements. Returns RGBA pixels, shape (..., height, width, 4).

    The colour channels are premultiplied by alpha, which is what a loss over
    pixels should compare; `to_rgba8` gives the runtime renderer's form.
    `viewport` is the scene's width and height in viewport units and `scale`
    is pixels per viewport unit: the image has the size the runtime renderer
    gives the same scene. The result has the dtype and device of
    `elements.box`.
    """
    box, fill, radius, opacity = elements.box, elements.fill, elements.corner_radius, elements.opacity
    if box.shape[-1] != 4 or fill.shape != box.shape or radius.shape != box.shape[:-1] or opacity.shape != box.shape[:-1]:
        raise ValueError(
            "box and fill are (..., N, 4) and corner_radius and opacity are (..., N); "
            f"got {tuple(box.shape)}, {tuple(fill.shape)}, {tuple(radius.shape)}, {tuple(opacity.shape)}"
        )
    border_colour, border_width = elements.border_colour, elements.border_width
    if (border_colour is None) != (border_width is None):
        raise ValueError("border_colour and border_width are given together or not at all")
    if border_colour is not None and (border_colour.shape != box.shape or border_width.shape != box.shape[:-1]):
        raise ValueError(
            f"border_colour is (..., N, 4) and border_width is (..., N), as box and opacity are; "
            f"got {tuple(border_colour.shape)} and {tuple(border_width.shape)} for a box of {tuple(box.shape)}"
        )
    text_colour, type_size, text = elements.text_colour, elements.type_size, elements.text
    if len({text_colour is None, type_size is None, text is None}) != 1:
        raise ValueError("text_colour, type_size and text are given together or not at all")
    if text is not None:
        if text_colour.shape != box.shape or type_size.shape != box.shape[:-1]:
            raise ValueError(
                f"text_colour is (..., N, 4) and type_size is (..., N), as box and opacity are; "
                f"got {tuple(text_colour.shape)} and {tuple(type_size.shape)} for a box of {tuple(box.shape)}"
            )
        if len(text) != box.shape[-2]:
            raise ValueError(f"text has {len(text)} entries for {box.shape[-2]} elements; it has one for each, None where an element has no text")
    shadow_colour, shadow_offset, shadow_blur = elements.shadow_colour, elements.shadow_offset, elements.shadow_blur
    if len({shadow_colour is None, shadow_offset is None, shadow_blur is None}) != 1:
        raise ValueError("shadow_colour, shadow_offset and shadow_blur are given together or not at all")
    if shadow_colour is not None and (shadow_colour.shape != box.shape or shadow_offset.shape != (*box.shape[:-1], 2) or shadow_blur.shape != box.shape[:-1]):
        raise ValueError(
            f"shadow_colour is (..., N, 4), shadow_offset is (..., N, 2) and shadow_blur is (..., N); "
            f"got {tuple(shadow_colour.shape)}, {tuple(shadow_offset.shape)} and {tuple(shadow_blur.shape)} for a box of {tuple(box.shape)}"
        )
    if not (isinstance(scale, (int, float)) and math.isfinite(scale) and scale > 0):
        raise ValueError(f"scale is {scale!r}; it is a finite number above zero")
    viewport_width, viewport_height = viewport
    if not all(isinstance(side, (int, float)) and math.isfinite(side) and side > 0 for side in (viewport_width, viewport_height)):
        raise ValueError(f"viewport is {viewport!r}; its width and height are finite numbers above zero")

    width = math.ceil(viewport_width * scale - 1e-9)
    height = math.ceil(viewport_height * scale - 1e-9)
    # Pixel centres, in pixels: (height, 1) and (1, width).
    centre_y = (torch.arange(height, dtype=box.dtype, device=box.device) + 0.5)[:, None]
    centre_x = (torch.arange(width, dtype=box.dtype, device=box.device) + 0.5)[None, :]

    image = torch.zeros(*box.shape[:-2], height, width, 4, dtype=box.dtype, device=box.device)
    for index in range(box.shape[-2]):
        # One element's numbers, each shaped (..., 1, 1) to meet the pixel grid.
        left, top, wide, high = (box[..., index, part, None, None] * scale for part in range(4))
        round_by = radius[..., index, None, None] * scale
        fades = opacity[..., index, None, None]
        if shadow_colour is not None:
            # Under the element's own fill: the outline moved by the offset.
            across, down = (shadow_offset[..., index, part, None, None] * scale for part in range(2))
            blur = _from_zero(shadow_blur[..., index, None, None]) * scale
            shaded = _shadow(centre_x, centre_y, left + across, top + down, wide, high, round_by, blur)
            image = _over(image, shadow_colour[..., index, None, None, :], shaded * fades)
        covered = _coverage(centre_x, centre_y, left, top, wide, high, round_by)
        image = _over(image, fill[..., index, None, None, :], covered * fades)
        if border_colour is not None:
            # The ring: the outline less the outline one border width in.
            border = _from_zero(border_width[..., index, None, None]) * scale
            within = (_bounded(round_by, wide, high) - border).clamp(min=0)
            ring = covered - _coverage(centre_x, centre_y, left + border, top + border, wide - 2 * border, high - 2 * border, within)
            image = _over(image, border_colour[..., index, None, None, :], ring * fades)
        if text is not None and text[index] is not None:
            # In viewport units: the mask is placed in the element's box, not among the pixels.
            inked = _text_cover(text[index], box[..., index, :], type_size[..., index], height, width, scale)
            image = _over(image, text_colour[..., index, None, None, :], inked * fades)
    return image


def _text_cover(text: Text, box: Tensor, type_size: Tensor, height: int, width: int, scale: float) -> Tensor:
    """How much of each pixel the text's ink covers, shape (..., height, width).

    `box` is (..., 4) and `type_size` (...), in viewport units. The mask is a
    surface that runs straight between the centres of neighbouring texels;
    a pixel's cover is that surface's mean over the pixel, which is a sum
    over the mask's rows and columns of a weight for each: how much of the
    pixel's height lies under each row's part of the surface, and of its
    width under each column's.
    """
    x, y, wide, high = (box[..., part] for part in range(4))
    drawn = type_size > 0
    # Viewport units to a reference unit. One, and no text, where there is no size.
    size = torch.where(drawn, type_size, torch.ones_like(type_size)) / _REFERENCE_SIZE
    line_height = text.line_height * size
    inset = (high - line_height) / 2
    area, button, other = (text.placement[..., rule] for rule in (_TEXT_AREA, _BUTTON, _OTHER))
    left = x + area * line_height / 2 + button * (wide - text.advance * size) / 2 + other * _from_zero(inset)
    top = y + area * line_height / 2 + (button + other) * inset

    def weights(pixels: int, corner: Tensor, origin: Tensor, texels: int) -> Tensor:
        """(..., pixels, texels): the mean, over each pixel along one axis, of
        each texel's part of the surface."""
        edges = torch.arange(pixels + 1, dtype=box.dtype, device=box.device) / scale
        # Each pixel edge, in texels from the centre of the first.
        at = ((edges - corner[..., None]) / size[..., None] - origin[..., None]) / text.texel - 0.5
        upto = _tent_upto(at[..., None] - torch.arange(texels, dtype=box.dtype, device=box.device))
        return (upto[..., 1:, :] - upto[..., :-1, :]) * (scale * size * text.texel)[..., None, None]

    rows, columns = text.mask.shape[-2:]
    down = weights(height, top, text.origin[..., 1], rows)
    across = weights(width, left, text.origin[..., 0], columns)
    return (down @ text.mask @ across.transpose(-1, -2)) * drawn[..., None, None]


def _tent_upto(value: Tensor) -> Tensor:
    """The area, up to `value`, under a tent one high at zero that reaches
    zero at -1 and 1: what one texel adds to the surface, summed from the
    left. Smooth, so a text's position has a gradient that does not jump."""
    value = value.clamp(-1, 1)
    return torch.where(value < 0, (value + 1) ** 2 / 2, 1 - (1 - value) ** 2 / 2)


def _over(image: Tensor, colour: Tensor, cover: Tensor) -> Tensor:
    """`colour`, with its alpha multiplied by `cover`, over the image."""
    alpha = (cover * colour[..., 3])[..., None]
    return torch.cat([colour[..., :3] * alpha, alpha], dim=-1) + image * (1 - alpha)


def to_rgba8(image: Tensor) -> np.ndarray:
    """An image from `draw` in the runtime renderer's form: 8 bits a channel,
    colour not premultiplied. It carries no gradient."""
    # To the CPU first: the Apple GPU holds no 64-bit floats.
    image = image.detach().cpu().double()
    alpha = image[..., 3:4]
    colour = torch.where(alpha > 0, image[..., :3] / torch.where(alpha > 0, alpha, torch.ones_like(alpha)), torch.zeros_like(alpha))
    straight = torch.cat([colour, alpha], dim=-1).clamp(0, 1)
    return (straight * 255).round().to(torch.uint8).numpy()


def _coverage(centre_x: Tensor, centre_y: Tensor, left: Tensor, top: Tensor, wide: Tensor, high: Tensor, radius: Tensor) -> Tensor:
    """How much of each pixel the rounded rectangle covers, 0 to 1. Everything is in pixels."""
    # The box, corners ignored: along each axis, the pixel's part right of the
    # near edge plus its part left of the far edge, less the whole pixel.
    across = (_ramp(centre_x + 0.5 - left) + _ramp(left + wide - centre_x + 0.5) - 1).clamp(min=0)
    down = (_ramp(centre_y + 0.5 - top) + _ramp(top + high - centre_y + 0.5) - 1).clamp(min=0)
    box = across * down

    # A corner: where the pixel's centre is past the centre of the corner's
    # circle on both axes, by (past_x, past_y).
    half_wide, half_high = wide / 2, high / 2
    radius = _bounded(radius, wide, high)
    past_x = ((centre_x - (left + half_wide)).abs() - half_wide + radius).clamp(min=0)
    past_y = ((centre_y - (top + half_high)).abs() - half_high + radius).clamp(min=0)
    corner = (past_x > 0) & (past_y > 0)
    from_centre = _length(past_x, past_y)
    along = torch.where(corner, from_centre, torch.ones_like(from_centre))
    arc = _half_plane(radius - from_centre, past_x / along, past_y / along)

    # Both are never less than the true cover, so the lesser is the closer.
    return torch.where(corner & (arc < box), arc, box)


def _shadow(centre_x: Tensor, centre_y: Tensor, left: Tensor, top: Tensor, wide: Tensor, high: Tensor, radius: Tensor, blur: Tensor) -> Tensor:
    """How much of a shadow's full alpha each pixel has, 0 to 1. Everything is
    in pixels, and the box is the shadow's own: the element's, moved.

    The fall is a function of the distance from the rounded rectangle's
    outline, and a pixel's share is its mean over one pixel's width of that
    distance about the pixel's centre.
    """
    radius = _bounded(radius, wide, high)
    # How far the pixel's centre is past the centre of the nearest corner's
    # circle, on each axis; negative where it is not past it.
    past_x = (centre_x - (left + wide / 2)).abs() - (wide / 2 - radius)
    past_y = (centre_y - (top + high / 2)).abs() - (high / 2 - radius)
    # Inside the box that joins the corners' centres the nearest edge is a
    # side; outside it, the nearest point is on a side or on a corner's arc.
    # Told apart by a test and not by clamping the sum of the two, whose
    # gradient is zero for a pixel whose centre is exactly on a side.
    within = (past_x <= 0) & (past_y <= 0)
    distance = torch.where(within, torch.maximum(past_x, past_y), _length(past_x.clamp(min=0), past_y.clamp(min=0))) - radius
    # Deeper inside than the fall reaches, the share is 1 at any depth. Taken
    # at the least such depth, it is the difference of two small numbers and
    # not of two large ones, which 32-bit floats would round.
    distance = torch.maximum(distance, -(blur + 0.5))
    share = _fall_beyond(distance - 0.5, blur) - _fall_beyond(distance + 0.5, blur)
    return torch.where((wide > 0) & (high > 0), share, torch.zeros_like(share))


def _fall_beyond(distance: Tensor, blur: Tensor) -> Tensor:
    """The area under a shadow's fall from `distance` outward.

    The fall is 1 at `-blur` and inside it, 0 at `blur` and outside it, and
    a smoothstep between: with u = (blur - distance) / (2 blur), it is
    u * u * (3 - 2 u), whose area from `distance` outward is
    2 blur * (u ** 3 - u ** 4 / 2). With no blur it is a hard edge at zero.
    """
    across = torch.where(blur > 0, blur, torch.ones_like(blur))
    along = ((blur - distance) / (2 * across)).clamp(0, 1)
    between = 2 * blur * (along**3 - along**4 / 2)
    return torch.where(distance >= blur, torch.zeros_like(between), torch.where(distance <= -blur, -distance, between))


def _bounded(radius: Tensor, wide: Tensor, high: Tensor) -> Tensor:
    """A corner radius kept in 0 to half the box's shorter side."""
    return torch.minimum(radius.clamp(min=0), (torch.minimum(wide, high) / 2).clamp(min=0))


def _half_plane(inside: Tensor, normal_x: Tensor, normal_y: Tensor) -> Tensor:
    """The area of a unit pixel on the near side of a straight line.

    `inside` is how far the pixel's centre is on the near side of the line and
    (normal_x, normal_y) is the line's unit normal, neither part negative.
    Exact: a ramp across the middle, a parabola at each end where the line
    cuts only a corner of the pixel.
    """
    greater, lesser = torch.maximum(normal_x, normal_y), torch.minimum(normal_x, normal_y)
    # From the pixel's far corner, the line is `reach` in; the whole pixel is
    # `greater + lesser` across along the normal.
    reach = (inside + (greater + lesser) / 2).clamp(min=0)
    left_over = (greater + lesser - reach).clamp(min=0)
    twice_area = (2 * greater * lesser).clamp(min=1e-12)
    middle = (reach - lesser / 2) / greater.clamp(min=0.5)
    return torch.where(
        reach <= lesser,
        reach * reach / twice_area,
        torch.where(reach >= greater, 1 - left_over * left_over / twice_area, middle),
    ).clamp(0, 1)


def _from_zero(value: Tensor) -> Tensor:
    """`value` kept at zero or above. The gradient passes at zero itself, so a
    border of no width can be learned wider, and not below it. A shadow's
    blur is kept the same way."""
    return torch.where(value >= 0, value, torch.zeros_like(value))


def _ramp(value: Tensor) -> Tensor:
    """`value` kept in 0 to 1. The gradient passes where 0 < value <= 1: of two
    pixels that meet at an edge, only the one the edge is leaving gives one."""
    return torch.where((value > 0) & (value <= 1), value, value.detach().clamp(0, 1))


def _length(x: Tensor, y: Tensor) -> Tensor:
    """The length of (x, y), with a gradient of zero, never NaN, at the origin."""
    squared = x * x + y * y
    positive = squared > 0
    return torch.where(positive, torch.sqrt(torch.where(positive, squared, torch.ones_like(squared))), torch.zeros_like(squared))
