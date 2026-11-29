"""Every line of text the committed datasets draw, shaped before the fix of
issue #41 and after. Run by hand, with `pilot-v1`, `pilot-v2` and
`families-v2` generated under artifacts/datasets:
`uv run python .scratch/runtime-border-ring/by-hand/lines.py`.

For each distinct line and type weight in those datasets' records:

- its advance, ascent and descent before and after, which must be equal;
- the line filled by Qt alone at a type size of 30 and one pixel per unit, from
  the outline before and from the outline after, each against exact cover:
  the font's own contours (the outline before, its curves cut by the tests'
  `contours_of`), counted by the tests' `winding_cover` from 1024 points.

This is a check that removing the overlaps loses or adds no ink on any line
the datasets hold, not only on the tests' twelve texts.
"""

import json
import math
from pathlib import Path

import numpy as np
from common import BEFORE, REPOSITORY, workspace
from PySide6.QtGui import QColor, QImage, QPainter

from core_ultra import typography

SIZE, MARGIN = 30.0, 2
lines = set()
for dataset in ("pilot-v1", "pilot-v2", "families-v2"):
    for record in sorted((REPOSITORY / "artifacts" / "datasets" / dataset / "records").glob("*.json")):
        for element in json.loads(Path(record).read_text())["target"]["scene"]["elements"]:
            if element.get("bound") and element["bound"]["text"]:
                lines.update((line, float(element["style"]["type_weight"])) for line in element["bound"]["text"].split("\n") if line)
print(f"{len(lines)} distinct lines and weights, {len({line for line, _ in lines})} distinct lines")


def filled(outline, width, height):
    image = QImage(width, height, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(QColor(0, 0, 0, 0))
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.translate(MARGIN, MARGIN)
    painter.scale(SIZE / 100, SIZE / 100)
    painter.fillPath(outline, QColor(0, 0, 0, 255))
    painter.end()
    image = image.convertToFormat(QImage.Format.Format_RGBA8888)
    return np.frombuffer(image.constBits(), dtype=np.uint8).reshape(height, image.bytesPerLine() // 4, 4)[:, :width, 3].astype(float)


unequal, apart = [], {"before": [], "after": []}
for line, weight in sorted(lines):
    before, after = BEFORE.typography.shape(line, weight), typography.shape(line, weight)
    if (before.advance, before.ascent, before.descent) != (after.advance, after.ascent, after.descent):
        unequal.append((line, weight))
    width = math.ceil(before.advance * SIZE / 100) + 2 * MARGIN
    height = math.ceil((before.ascent + before.descent) * SIZE / 100) + 2 * MARGIN
    edges = []
    for contour in workspace.contours_of(before.outline):
        ring = contour * SIZE / 100 + MARGIN
        edges.append(np.concatenate([ring, np.roll(ring, -1, axis=0)], axis=1))
    exact = 255 * workspace.winding_cover(np.concatenate(edges), 0, height, 0, width)
    for name, outline in (("before", before.outline), ("after", after.outline)):
        apart[name].append((float(np.abs(filled(outline, width, height) - exact).max()), line, weight))

print(f"lines whose advance, ascent or descent differ: {len(unequal)}")
for name, found in apart.items():
    largest = sorted(found, reverse=True)
    values = np.array([value for value, _, _ in found])
    print(f"{name}: largest difference from exact cover over the lines: median {np.median(values):.1f}, largest {values.max():.1f} ({largest[0][1]!r} at weight {largest[0][2]:.0f}); lines over 6 levels: {int((values > 6).sum())}")
