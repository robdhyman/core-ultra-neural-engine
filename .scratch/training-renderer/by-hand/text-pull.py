"""How far from its target a text can be and still have a gradient in position that
points at the target. Run by hand: `uv run python .scratch/training-renderer/by-hand/text-pull.py`.

One line, "Quarterly plan", moved off its target along its line and across it in
steps of 0.05 units, both ways, until the render loss's gradient in that direction
no longer points back. The search stops at 9.95 units.
"""

import torch, numpy as np
from core_ultra import training_renderer as t
F=torch.float64
def els(x, y, size, weight, text, role="label"):
    return t.Elements(box=torch.tensor([[x,y,90.0,24.0]],dtype=F,requires_grad=True), fill=torch.zeros(1,4,dtype=F), corner_radius=torch.zeros(1,dtype=F), opacity=torch.ones(1,dtype=F),
        border_colour=torch.zeros(1,4,dtype=F), border_width=torch.zeros(1,dtype=F), text_colour=torch.tensor([[0,0,0,1.0]],dtype=F), type_size=torch.tensor([float(size)],dtype=F), text=(t.text_of(text,role,weight,F),))
vp=(110,40)
for size, weight in ((13,400),(15,400),(15,700),(20,700)):
    for scale in (0.5,1,2):
        with torch.no_grad(): target=t.draw(els(10.3,8.2,size,weight,"Quarterly plan"),vp,scale)
        out=[]
        for axis in (0,1):
            reach=0.0
            for step in range(1,200):
                d=step*0.05
                ok=True
                for sign in (1,-1):
                    e=els(10.3+(sign*d if axis==0 else 0),8.2+(sign*d if axis==1 else 0),size,weight,"Quarterly plan")
                    loss=(t.draw(e,vp,scale)-target).abs().mean(); (g,)=torch.autograd.grad(loss,e.box)
                    if g[0,axis].item()*sign<=0: ok=False
                if not ok: break
                reach=d
            out.append(reach)
        print(f"size {size} weight {weight} scale {scale}: gradient points at the target up to {out[0]:.2f} units across, {out[1]:.2f} units down")
