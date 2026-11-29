"""A sheet of the longest list in each layout family, from the written full dataset (issue #11, by hand).

    uv run python .scratch/full-dataset/by-hand/sheet.py artifacts/datasets/full-v1 .scratch/full-dataset/long-lists.png

For each of the eight layout families: the last frame of one `twelve-documents`
session, with its visual preset, viewport size and split under it. The sessions
are chosen so that the four visual presets and several viewport sizes are shown.
"""
import json, sys
from pathlib import Path
from PySide6.QtCore import Qt, QRectF
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QPainter

folder, out = Path(sys.argv[1]), Path(sys.argv[2])
app = QGuiApplication.instance() or QGuiApplication(["sheet", "-platform", "offscreen"])
manifest = json.loads((folder / "manifest.json").read_text())
sessions = [s for s in manifest["sessions"] if s["scenario"] == "twelve-documents"]
families = list(dict.fromkeys(s["layout_family"] for s in manifest["sessions"]))
presets = list(dict.fromkeys(s["visual_preset"] for s in manifest["sessions"]))
chosen, sizes = [], set()
for index, family in enumerate(sorted(families)):
    want = presets[index % len(presets)]
    options = [s for s in sessions if s["layout_family"] == family]
    options.sort(key=lambda s: (s["visual_preset"] != want, (s["viewport"]["width"], s["viewport"]["height"]) in sizes, s["id"]))
    chosen.append(options[0]); sizes.add((options[0]["viewport"]["width"], options[0]["viewport"]["height"]))
cell_w, cell_h, label_h, gap, columns = 720, 450, 44, 16, 2
rows = (len(chosen) + columns - 1) // columns
sheet = QImage(columns * cell_w + (columns + 1) * gap, rows * (cell_h + label_h) + (rows + 1) * gap, QImage.Format.Format_RGB32)
sheet.fill(QColor("#f2f2f2"))
painter = QPainter(sheet); painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
font = QFont("Helvetica"); font.setPixelSize(16); painter.setFont(font)
for index, session in enumerate(chosen):
    entries = [e for e in manifest["records"] if e["session"] == session["id"]]
    last = entries[-1]
    image = QImage(str(folder / last["image"]["file"]))
    x = gap + (index % columns) * (cell_w + gap); y = gap + (index // columns) * (cell_h + label_h + gap)
    scaled = image.scaled(cell_w, cell_h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
    painter.drawImage(x + (cell_w - scaled.width()) // 2, y + (cell_h - scaled.height()) // 2, scaled)
    painter.setPen(QColor("#222222"))
    text = f"{session['layout_family']}  ·  {session['visual_preset']}  ·  {session['viewport']['width']:g} by {session['viewport']['height']:g}  ·  split: {last['split']}"
    painter.drawText(QRectF(x, y + cell_h + 4, cell_w, label_h - 4), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)
    print(last["id"], text)
painter.end()
out.parent.mkdir(parents=True, exist_ok=True)
sheet.save(str(out))
print("written", out, sheet.width(), "by", sheet.height())
