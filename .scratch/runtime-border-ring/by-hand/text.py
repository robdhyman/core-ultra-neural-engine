"""The runtime renderer's text against exact glyph cover, as it is and with
the glyphs' outlines changed before Qt fills them. Run by hand:
`uv run python .scratch/runtime-border-ring/by-hand/text.py`.

One scene of five texts on white: a button, a list row, a heading, a text area
of four lines and a label, in sizes 11 to 22 and weights 400 to 700. Exact
cover is counted here from 1024 points a pixel, no two in one column or row,
by the non-zero winding rule, from the outlines `typography.shape` gives with
each curve cut into 32 chords; the texts are placed by
`runtime_renderer.text_lines`. Differences are in levels of 255.
"""

import math

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QPainterPath, QPolygonF

from core_ultra import runtime_renderer, typography
from core_ultra import scene as scene_schema
from core_ultra.documents_adapter import BoundElement

VIEWPORT = (260, 150)
TEXTS = [
    ([8, 6, 120, 30], "button", "Quarterly plan", 14, 500, [0, 0, 0, 1]),
    ([140, 6, 110, 30], "row", "Café résumé — août", 15, 400, [0.1, 0.1, 0.4, 1]),
    ([8, 44, 240, 26], "heading", "Żółć gęślą jaźń", 22, 700, [0, 0, 0, 1]),
    ([8, 76, 240, 68], "text-area", "Première ligne: déjà vu, garçon.\nZweite Zeile: Größe, Übermut.\n\nCuarta línea: ¿mañana?", 13, 400, [0.2, 0.2, 0.2, 1]),
    ([170, 44, 80, 20], "label", "Sort: title A to Z", 11, 600, [0.3, 0.3, 0.3, 1]),
]


def scene():
    style = {"fill": [0, 0, 0, 0], "border_colour": [0, 0, 0, 0], "border_width": 0, "corner_radius": 0, "elevation": 0, "opacity": 1}
    box = lambda values: dict(zip(("x", "y", "width", "height"), values))  # noqa: E731
    bound, elements = [], [{"id": "root", "type": "surface", "parent": None, "box": box([0, 0, *VIEWPORT]), "style": {**style, "fill": [1, 1, 1, 1], "text_colour": [0, 0, 0, 1], "type_size": 15, "type_weight": 400}}]
    for index, (where, role, text, size, weight, colour) in enumerate(TEXTS):
        bound.append(BoundElement(f"text:{index}", role, text, None, "default", ()))
        elements.append({"id": f"b{index}", "type": "bound", "parent": "root", "box": box(where), "style": {**style, "text_colour": colour, "type_size": size, "type_weight": weight}, "bound": bound[-1].to_json()})
    return scene_schema.validate({"kind": "scene", "schema_version": 1, "viewport": {"width": VIEWPORT[0], "height": VIEWPORT[1]}, "elements": elements}, bound, VIEWPORT)

def glyph_edges(element):
    """The element's glyph outlines as straight edges, (edges, 4): x0, y0, x1, y1 in viewport units."""
    from PySide6.QtGui import QPainterPath
    from core_ultra import runtime_renderer, typography
    curve_to, move_to = QPainterPath.ElementType.CurveToElement, QPainterPath.ElementType.MoveToElement
    along = (np.arange(1, 33) / 32)[:, None]
    size = typography.reference_scale(element.style.type_size)
    edges = []
    for text, x, y in runtime_renderer.text_lines(element):
        if not text: continue
        outline = typography.shape(text, element.style.type_weight).outline
        points = [(outline.elementAt(i).x, outline.elementAt(i).y, outline.elementAt(i).type) for i in range(outline.elementCount())]
        contour, i = [], 0
        def close():
            if len(contour) >= 2:
                ring = np.array(contour + contour[:1]) * size + (x, y)
                edges.append(np.concatenate([ring[:-1], ring[1:]], axis=1))
        while i < len(points):
            px, py, kind = points[i]
            if kind == move_to:
                close(); contour = [(px, py)]
            elif kind == curve_to:
                start, first, second, end = np.array(contour[-1]), np.array((px, py)), np.array(points[i+1][:2]), np.array(points[i+2][:2])
                contour += map(tuple, ((1-along)**3*start + 3*(1-along)**2*along*first + 3*(1-along)*along**2*second + along**3*end).tolist())
                i += 2
            else:
                contour.append((px, py))
            i += 1
        close()
    return np.concatenate(edges) if edges else np.zeros((0, 4))

def winding_cover(edges, scale, width, height, samples):
    """Share of each pixel inside the edges' contours by the non-zero winding rule, counted from sample points."""
    cover = np.zeros((height, width))
    if not len(edges): return cover
    x0, y0, x1, y1 = (edges * scale).T
    stride = next(step for step in range(round(samples * 0.618), samples + 1) if math.gcd(step, samples) == 1)
    index = np.arange(samples)
    across, down = (index + 0.5) / samples, ((index * stride) % samples + 0.5) / samples
    low, high = np.minimum(y0, y1), np.maximum(y0, y1)
    for row in range(max(int(math.floor(low.min())), 0), min(int(math.ceil(high.max())), height)):
        near = (low < row + 1) & (high > row)
        if not near.any(): continue
        ax, ay, bx, by = x0[near], y0[near], x1[near], y1[near]
        y = row + down[:, None]
        crosses = (ay <= y) != (by <= y)
        with np.errstate(divide="ignore", invalid="ignore"):
            at = ax + (y - ay) * (bx - ax) / (by - ay)
        # A crossing at x turns the winding of every sample point right of it: of columns from this one on.
        first = np.clip(np.ceil(np.where(crosses, at, 0.0) - across[:, None]), 0, width).astype(np.int64)
        turn = np.where(crosses, np.sign(by - ay), 0.0)
        counts = np.bincount((index[:, None] * (width + 1) + first).ravel(), weights=np.broadcast_to(turn, first.shape).ravel(), minlength=samples * (width + 1))
        winding = np.cumsum(counts.reshape(samples, width + 1), axis=1)[:, :width]
        cover[row] = (np.abs(winding) > 0.5).mean(axis=0)
    return cover


def chords(path, steps=32):
    """The path with every curve cut into `steps` chords, filled by winding."""
    curve_to, move_to = QPainterPath.ElementType.CurveToElement, QPainterPath.ElementType.MoveToElement
    along = (np.arange(1, steps + 1) / steps)[:, None]
    cut = QPainterPath()
    cut.setFillRule(Qt.FillRule.WindingFill)
    points = [(path.elementAt(i).x, path.elementAt(i).y, path.elementAt(i).type) for i in range(path.elementCount())]
    contour, i = [], 0

    def close():
        if len(contour) >= 3:
            cut.addPolygon(QPolygonF([QPointF(x, y) for x, y in contour]))
            cut.closeSubpath()

    while i < len(points):
        px, py, kind = points[i]
        if kind == move_to:
            close()
            contour = [(px, py)]
        elif kind == curve_to:
            start, first, second, end = np.array(contour[-1]), np.array((px, py)), np.array(points[i + 1][:2]), np.array(points[i + 2][:2])
            contour += map(tuple, ((1 - along) ** 3 * start + 3 * (1 - along) ** 2 * along * first + 3 * (1 - along) * along**2 * second + along**3 * end).tolist())
            i += 2
        else:
            contour.append((px, py))
        i += 1
    close()
    return cut


as_it_is = typography.shape
WAYS = {
    "as it is: curves, contours that overlap": lambda line: line.outline,
    "curves cut into chords": lambda line: chords(line.outline),
    "overlaps removed (QPainterPath.simplified)": lambda line: line.outline.simplified(),
    "chords, then overlaps removed": lambda line: chords(line.outline).simplified(),
}
drawn = scene()
print("scale | outlines given to Qt | mean, largest, share of pixels over 16 levels")
for scale in (0.5, 1, 2):
    width, height = math.ceil(VIEWPORT[0] * scale), math.ceil(VIEWPORT[1] * scale)
    exact = np.ones((height, width, 4)) * 255
    for element in drawn.elements[1:]:
        cover = winding_cover(glyph_edges(element), scale, width, height, 1024)[..., None] * element.style.text_colour[3]
        exact = np.concatenate([np.array(element.style.text_colour[:3]) * 255 * cover, 255 * cover], axis=-1) + exact * (1 - cover)
    for name, way in WAYS.items():

        def shaped(text, weight, way=way):
            line = as_it_is(text, weight)
            return typography.ShapedLine(way(line), line.advance, line.ascent, line.descent)

        runtime_renderer.typography.shape = shaped
        image = runtime_renderer.draw(drawn, scale).astype(float)
        runtime_renderer.typography.shape = as_it_is
        apart = np.abs(np.concatenate([image[..., :3] * image[..., 3:] / 255, image[..., 3:]], axis=-1) - exact)
        print(f"{scale:>4} | {name:<44} | {apart.mean():.3f}, {apart.max():5.1f}, {(apart.max(axis=2) > 16).mean():.3%}")
