"""By hand, not a command: the first scenes the scene model wrote, drawn beside the true ones.

    uv run python .scratch/neural-scene/by-hand/sheet.py <checkpoint folder> <out.png>

Runs every application state of the tiny dataset through the scene session in
D, Neural Scene with the given checkpoint, counts invalid scenes and projected
values, and draws six of the states on one sheet: on the left the true scene
(A, Reference), on the right the scene the model wrote, both by the runtime
renderer. The states are reached by running the tiny dataset's scripted
sessions again, so they are the states the checkpoint was fitted on.
"""

from __future__ import annotations

import json
import math
import random
import statistics
import sys
from pathlib import Path

import numpy as np
from PySide6.QtCore import QRectF
from PySide6.QtGui import QColor, QImage, QPainter

from core_ultra import generator, runtime_renderer, scripted_session, typography
from core_ultra.scene_session import Conditioning, RenderingMode, SceneInvalid, SceneSession

TINY = "configs/data/tiny-v1.json"
# Six states: the empty application, a saved document with its notification,
# three documents with one open, a hovered toolbar button over a full
# workspace, and the two states issue #15's record names as the checkpoint's
# largest errors (the long revision label; the hovered filter field).
SHOWN = (
    ("first-documents-0.000", "the empty application"),
    ("first-documents-0.015", "a document saved: notification over the editor"),
    ("find-and-sort-0.024", "three documents, one open"),
    ("rename-and-reorder-0.013", "Sort hovered, a renamed document open"),
    ("revise-and-undo-0.014", "unsaved changes: the long revision label, #15's largest box error"),
    ("find-and-sort-0.013", "the filter field hovered, #15's largest colour error"),
)
CELL = 720.0
GUTTER = 24.0
CAPTION = 46.0
PAPER, INK, GREY = (0.97, 0.97, 0.96, 1.0), (0.10, 0.11, 0.13, 1.0), (0.36, 0.38, 0.42, 1.0)


def text(painter: QPainter, words: str, x: float, y: float, size: float, weight: float, colour: tuple[float, ...]) -> None:
    factor = typography.reference_scale(size)
    painter.save()
    painter.translate(x, y)
    painter.scale(factor, factor)
    painter.fillPath(typography.shape(words, weight).outline, QColor.fromRgbF(*colour))
    painter.restore()


def main(checkpoint: str, out: str) -> None:
    config = generator.load_config(TINY)
    session = SceneSession(config.layout, checkpoint=checkpoint)
    reference = SceneSession(config.layout)
    states: dict[str, tuple] = {}
    scene_of: dict[str, int] = {}
    invalid: list[str] = []
    for planned in generator.sessions(config):
        family = config.layout.family(planned.layout_family)
        conditioning = Conditioning(*planned.viewport, visual_preset=planned.visual_preset, design_condition=family.design_condition.to_json())
        for moment in scripted_session.run(planned.script, config.content, random.Random(planned.seed)):
            record = f"{planned.id}.{moment.index:03d}"
            states[record] = (moment.state, conditioning, planned)
            scene_of[record] = session.report.scenes + 1
            try:
                session.frame(moment.state, conditioning, RenderingMode.D_NEURAL_SCENE)
            except SceneInvalid:
                invalid.append(record)
    report = session.report
    moves = [abs(p.given - p.used) for entry in report.projected_scenes for p in entry.projections]
    projected_in = {entry.scene: entry.projections for entry in report.projected_scenes}
    def kind(field: str) -> str:
        if field.startswith("box."):
            return "box"
        if "[" in field or field == "style.opacity":
            return "colour channel or opacity"
        return field.removeprefix("style.")

    by_kind: dict[str, dict] = {}
    largest_at = None
    for entry in report.projected_scenes:
        for projection in entry.projections:
            move = abs(projection.given - projection.used)
            row = by_kind.setdefault(kind(projection.field), {"values": 0, "by_more_than_one_hundredth": 0, "largest": 0.0})
            row["values"] += 1
            row["by_more_than_one_hundredth"] += move > 0.01
            row["largest"] = max(row["largest"], move)
            if largest_at is None or move > largest_at["moved_by"]:
                record = next(name for name, number in scene_of.items() if number == entry.scene)
                largest_at = {"record": record, "element": projection.element, "field": projection.field, "given": projection.given, "used": projection.used, "moved_by": move}
    in_a_scene = [len(entry.projections) for entry in report.projected_scenes]
    counts = {
        "checkpoint": json.loads((Path(checkpoint) / "manifest.json").read_text())["run"],
        "states": report.scenes,
        "valid": report.valid,
        "valid_as_written": report.valid_as_written,
        "invalid": report.invalid,
        "invalid_records": invalid,
        "scenes_with_projected_values": len(report.projected_scenes),
        "values_projected": report.projections,
        "values_projected_by_field": dict(sorted(report.projections_by_field.items())),
        "largest_projection": max(moves, default=0.0),
        "projections_larger_than_one_hundredth": sum(move > 0.01 for move in moves),
        "projections_larger_than_one": sum(move > 1.0 for move in moves),
        "median_projection": statistics.median(moves) if moves else 0.0,
        "values_projected_in_a_scene": {"least": min(in_a_scene, default=0), "most": max(in_a_scene, default=0)},
        "values_projected_by_kind": dict(sorted(by_kind.items())),
        "largest_projection_at": largest_at,
        "units": "a box value, a border width, a corner radius and an elevation in viewport units; a colour channel and an opacity from 0 to 1",
    }
    print(json.dumps(counts, indent=2))

    typography.ensure_gui()
    header = [
        (f"D, Neural Scene: the first scenes the scene model wrote, beside the true ones", 22.0, 600.0, INK),
        ("Left: the true scene (A, Reference). Right: the scene the model wrote from application state and conditioning. Both drawn by the runtime renderer.", 13.0, 400.0, INK),
        (
            f"All {counts['states']} states of the tiny dataset went through the scene session: {counts['invalid']} invalid scenes, {counts['valid']} valid. "
            f"{counts['values_projected']} values were projected into their bounds, in {counts['scenes_with_projected_values']} of the scenes;",
            13.0,
            400.0,
            INK,
        ),
        (
            f"the largest was moved by {counts['largest_projection']:.3f}, {counts['projections_larger_than_one_hundredth']} by more than 0.01 "
            "(a colour channel or opacity runs 0 to 1; a box is in viewport units). Nothing else was changed in any scene.",
            13.0,
            400.0,
            INK,
        ),
        ("These are states the checkpoint was fitted on. The sheet shows the path working. It does not show how the model does on states it has not seen.", 13.0, 600.0, INK),
        ("Checkpoint: issue #15's tiny-set fit, " + counts["checkpoint"] + ", fitted to these 82 states and nothing else. Rows 5 and 6 were picked because they hold its largest known errors.", 12.0, 400.0, GREY),
    ]
    head = GUTTER + sum(size * 1.7 for _, size, _, _ in header) + 8
    cell_height = CELL * 9 / 16
    width = GUTTER + 2 * (CELL + GUTTER)
    height = head + len(SHOWN) * (CAPTION + cell_height + GUTTER)
    canvas = QImage(math.ceil(width), math.ceil(height), QImage.Format.Format_ARGB32_Premultiplied)
    canvas.fill(QColor.fromRgbF(*PAPER))
    painter = QPainter(canvas)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        y = GUTTER
        for words, size, weight, colour in header:
            text(painter, words, GUTTER, y, size, weight, colour)
            y += size * 1.7
        y = head
        for record, what in SHOWN:
            state, conditioning, planned = states[record]
            scale = CELL / conditioning.viewport_width
            true = reference.frame(state, conditioning, RenderingMode.A_REFERENCE, scale=scale)
            written = session.frame(state, conditioning, RenderingMode.D_NEURAL_SCENE, scale=scale)
            moved = projected_in.get(scene_of[record], ())
            largest = max((abs(p.given - p.used) for p in moved), default=0.0)
            text(painter, f"{record}: {what}", GUTTER, y, 14.0, 600.0, INK)
            text(
                painter,
                f"{planned.visual_preset}, {conditioning.viewport_width:g} by {conditioning.viewport_height:g}. True scene (A, Reference).",
                GUTTER,
                y + 22,
                12.0,
                400.0,
                GREY,
            )
            text(painter, f"D, Neural Scene. Valid; {len(moved)} values projected, the largest by {largest:.3f}.", GUTTER + CELL + GUTTER, y + 22, 12.0, 400.0, GREY)
            for column, image in enumerate((true.image, written.image)):
                pixels = np.ascontiguousarray(image)
                picture = QImage(pixels.data, image.shape[1], image.shape[0], 4 * image.shape[1], QImage.Format.Format_RGBA8888)
                painter.drawImage(QRectF(GUTTER + column * (CELL + GUTTER), y + CAPTION, image.shape[1], image.shape[0]), picture)
            y += CAPTION + cell_height + GUTTER
    finally:
        painter.end()
    canvas = canvas.convertToFormat(QImage.Format.Format_RGBA8888)
    data = np.frombuffer(canvas.constBits(), dtype=np.uint8).reshape(canvas.height(), canvas.bytesPerLine() // 4, 4)[:, : canvas.width()].copy()
    runtime_renderer.write_png(data, out)
    Path(out).with_suffix(".json").write_text(json.dumps(counts, indent=2) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
