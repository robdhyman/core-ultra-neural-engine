"""Issue #37, by hand: a shadow with Qt's curves and with chords, against the documented shadow.

Run from the repository root, with the runtime renderer as it was before the fix:
`git show 4fdcc5b:src/core_ultra/runtime_renderer.py > /tmp/old.py` then
`uv run python .scratch/runtime-corners/by-hand/shadow.py /tmp/old.py`.
It calls `_draw_shadow` of both and sets `ARC_FLATNESS` on the new one; the new
one draws shadows with Qt's curves, so its three columns are the same.
"""
import sys, math, time, importlib.util, numpy as np
from PySide6.QtGui import QColor, QImage, QPainter
from core_ultra import runtime_renderer as new, typography
typography.ensure_gui()
spec=importlib.util.spec_from_file_location("old", sys.argv[1]); old=importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
class St: pass
class El: pass
def element(r,e):
    el=El(); el.x,el.y,el.width,el.height=20.3,18.6,60.4,40.7; el.style=St(); el.style.corner_radius=r; el.style.elevation=e; return el
def shadow(m, el, scale):
    w,h=math.ceil(100*scale),math.ceil(90*scale)
    im=QImage(w,h,QImage.Format.Format_ARGB32_Premultiplied); im.fill(QColor(0,0,0,0))
    p=QPainter(im); p.setRenderHint(QPainter.RenderHint.Antialiasing,True); p.scale(scale,scale); m._draw_shadow(p,el); p.end()
    im=im.convertToFormat(QImage.Format.Format_RGBA8888)
    return np.frombuffer(im.constBits(),dtype=np.uint8).reshape(h,im.bytesPerLine()//4,4)[:,:w,3].astype(float)
def ideal(el, scale):
    """The documented shadow at each pixel's centre, supersampled 4 by 4."""
    w,h=math.ceil(100*scale),math.ceil(90*scale); n=4; e=el.style.elevation; r=el.style.corner_radius
    xs=(np.arange(w*n)+0.5)/(n*scale); ys=(np.arange(h*n)+0.5)/(n*scale)
    qx=np.abs(xs[None,:]-(el.x+el.width/2))-(el.width/2-r); qy=np.abs(ys[:,None]-(el.y+e/2+el.height/2))-(el.height/2-r)
    d=np.hypot(np.maximum(qx,0),np.maximum(qy,0))+np.minimum(np.maximum(qx,qy),0)-r
    along=np.clip((e-d)/(2*e),0,1); a=0.24*along*along*(3-2*along)
    return a.reshape(h,n,w,n).mean(axis=(1,3))*255
print("shadow alpha against the documented shadow, levels of 255: largest (mean)")
for r,e in ((12,2),(12,4),(10,8),(14,12),(4,3),(2,8)):
    for scale in (1,2):
        el=element(r,e); ex=ideal(el,scale); row=[]
        row.append(np.abs(shadow(old,el,scale)-ex))
        for fl in (1/1024,1/64,1/16):
            new.ARC_FLATNESS=fl; new._quarter.cache_clear(); row.append(np.abs(shadow(new,el,scale)-ex))
        print(f"radius {r:>2} elevation {e:>2} scale {scale}: Qt curves {row[0].max():.2f} ({row[0].mean():.3f})  1/1024 {row[1].max():.2f} ({row[1].mean():.3f})  1/64 {row[2].max():.2f} ({row[2].mean():.3f})  1/16 {row[3].max():.2f} ({row[3].mean():.3f})")
