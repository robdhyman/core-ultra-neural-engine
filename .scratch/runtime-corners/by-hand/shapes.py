"""Issue #37, by hand: one opaque rounded rectangle filled by Qt in several ways, and its exact cover.

Shared by cause.py and chords.py in this folder.
"""
import math
import numpy as np
from PySide6.QtCore import QRectF, QPointF
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPolygonF
from core_ultra import typography
typography.ensure_gui()

W, H = 48, 36

def render(path, scale):
    w, h = math.ceil(W*scale), math.ceil(H*scale)
    im = QImage(w, h, QImage.Format.Format_ARGB32_Premultiplied); im.fill(QColor(0,0,0,0))
    p = QPainter(im); p.setRenderHint(QPainter.RenderHint.Antialiasing, True); p.scale(scale, scale)
    p.fillPath(path, QColor(255,255,255,255)); p.end()
    im = im.convertToFormat(QImage.Format.Format_RGBA8888)
    return np.frombuffer(im.constBits(), dtype=np.uint8).reshape(h, im.bytesPerLine()//4, 4)[:, :w, 3].astype(float)

def exact(x, y, w, h, r, scale, samples=1024):
    wd, ht = math.ceil(W*scale), math.ceil(H*scale)
    stride = next(s for s in range(round(samples*0.618), samples+1) if math.gcd(s, samples) == 1)
    i = np.arange(samples)
    ax = np.arange(wd)[None,:,None] + (i+0.5)/samples
    dn = np.arange(ht)[:,None,None] + ((i*stride)%samples+0.5)/samples
    l,t,wi,hi,rr = (v*scale for v in (x,y,w,h,r))
    dx = np.abs(ax-(l+wi/2))-(wi/2-rr); dy = np.abs(dn-(t+hi/2))-(hi/2-rr)
    inside = (dx<=rr)&(dy<=rr)&~((dx>0)&(dy>0)&(dx*dx+dy*dy>rr*rr))
    return inside.mean(axis=2)*255

def rounded(x,y,w,h,r):
    p = QPainterPath(); p.addRoundedRect(QRectF(x,y,w,h), r, r); return p

def arc_polygon(x,y,w,h,r,per_quarter):
    pts=[]
    for cx,cy,a0 in ((x+w-r,y+r,-90),(x+w-r,y+h-r,0),(x+r,y+h-r,90),(x+r,y+r,180)):
        for k in range(per_quarter+1):
            a=math.radians(a0+90*k/per_quarter); pts.append(QPointF(cx+r*math.cos(a), cy+r*math.sin(a)))
    p=QPainterPath(); p.addPolygon(QPolygonF(pts)); p.closeSubpath(); return p

def bezier_polygon(path, n):
    """The path with every cubic replaced by n chords at equal steps of t."""
    out=QPainterPath(); i=0; cur=None
    while i<path.elementCount():
        e=path.elementAt(i)
        if e.type==QPainterPath.ElementType.MoveToElement: out.moveTo(e.x,e.y); cur=(e.x,e.y); i+=1
        elif e.type==QPainterPath.ElementType.LineToElement: out.lineTo(e.x,e.y); cur=(e.x,e.y); i+=1
        else:
            c1=(e.x,e.y); e2=path.elementAt(i+1); e3=path.elementAt(i+2); c2=(e2.x,e2.y); end=(e3.x,e3.y)
            for k in range(1,n+1):
                t=k/n; u=1-t
                out.lineTo(u**3*cur[0]+3*u*u*t*c1[0]+3*u*t*t*c2[0]+t**3*end[0], u**3*cur[1]+3*u*u*t*c1[1]+3*u*t*t*c2[1]+t**3*end[1])
            cur=end; i+=3
    out.closeSubpath(); return out

