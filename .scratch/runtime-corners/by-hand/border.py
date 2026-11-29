"""Issue #37, by hand: a border's corner as the runtime renderer drew it before the fix.

Run from the repository root: `uv run python .scratch/runtime-corners/by-hand/border.py`.
"""
import math, numpy as np
from PySide6.QtCore import QRectF
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen
from core_ultra import typography
typography.ensure_gui()
def img(r, bw, scale=4):
    im = QImage(40*scale, 40*scale, QImage.Format.Format_ARGB32_Premultiplied); im.fill(QColor(0,0,0,0))
    p = QPainter(im); p.setRenderHint(QPainter.RenderHint.Antialiasing, True); p.scale(scale, scale)
    o=QPainterPath(); o.addRoundedRect(QRectF(4,4,30,30), r, r); p.fillPath(o, QColor(0,255,0))
    half=bw/2; c=QPainterPath(); rc=max(r-half,0); c.addRoundedRect(QRectF(4+half,4+half,30-bw,30-bw), rc, rc)
    p.strokePath(c, QPen(QColor(255,0,0), bw)); p.end()
    im = im.convertToFormat(QImage.Format.Format_RGBA8888)
    return np.frombuffer(im.constBits(), dtype=np.uint8).reshape(40*scale, -1, 4)
for r,bw in ((0,4),(1,4),(0,1)):
    a=img(r,bw); corner=a[16:16+int(bw*4)+2, 16:16+int(bw*4)+2]
    print(f"radius {r} border {bw}: top-left corner at 4 px per unit (G fill, R border, . empty)")
    for row in corner: print("  "+"".join("R" if p[0]>200 else "G" if p[1]>200 else "." if p[3]<50 else "~" for p in row))
