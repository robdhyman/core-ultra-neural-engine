"""What a draw with gradients costs, by primitive. Run by hand:
`uv run python .scratch/training-renderer/by-hand/draw-time.py`.

The tests' document workspace, drawn and differentiated twice after one warm-up;
the mean of the two, in 32-bit floats on the CPU and on the Apple GPU path.
"""

import sys, tempfile, time, dataclasses, torch, numpy as np
from pathlib import Path
sys.path.insert(0, "tests")
import test_scene_session as T
from core_ultra import training_renderer as t, runtime_renderer as r
from core_ultra.kernel import Kernel
k = Kernel(Path(tempfile.mkdtemp())/"a.sqlite"); T.fill_workspace(k)
sc = T.SceneSession().frame(k.state(), T.CONDITIONING, T.A_REFERENCE).scene
vp = (sc.viewport_width, sc.viewport_height)
texts = sum(1 for e in sc.elements if e.bound is not None and e.bound.text)
print(len(sc.elements), "elements,", texts, "with text, viewport", vp)
def run(els, scale, device, what):
    leaves = {n: getattr(els, n).detach().clone().requires_grad_(True) for n in ("box","fill","corner_radius","opacity","border_colour","border_width","text_colour","type_size")}
    e = dataclasses.replace(els, **leaves)
    if what == "no text": e = dataclasses.replace(e, text=tuple(None for _ in els.text))
    if what == "boxes only": e = t.Elements(e.box, e.fill, e.corner_radius, e.opacity)
    def once():
        img = t.draw(e, vp, scale); loss = img.abs().mean(); loss.backward()
        if device == "mps": torch.mps.synchronize()
    once(); t0 = time.perf_counter(); once(); once(); return (time.perf_counter()-t0)/2*1000
for device in ("cpu", "mps"):
    for mask in (64, 128):
        els = t.elements_of(sc, torch.float32, device, mask_size=mask)
        texels = sum(x.mask.numel() for x in els.text if x is not None)
        for scale in (0.5, 1.0):
            print(f"{device} mask {mask:>3} ({texels/1e6:.2f}M texels) scale {scale}: boxes only {run(els,scale,device,'boxes only'):6.0f} ms | boxes and borders {run(els,scale,device,'no text'):6.0f} ms | with text {run(els,scale,device,'all'):6.0f} ms  (forward and backward)")
