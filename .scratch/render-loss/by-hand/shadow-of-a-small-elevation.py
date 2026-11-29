"""By hand: why a checkpoint's render loss doubled once shadows were drawn.

For each checkpoint given, over every record of the tiny dataset at scale 1:

- how many elements have a true elevation of zero and a predicted elevation
  above zero, however little, and how large those predictions are;
- the render loss as it is, and again with the predicted elevation of every
  such element put to zero, which draws no shadow for it.

It trains nothing and writes nothing. Run from the repository root:

    uv run python .scratch/render-loss/by-hand/shadow-of-a-small-elevation.py artifacts/datasets/tiny-v1-generator-4 <checkpoint folder> ...
"""

import statistics
import sys

import torch

from core_ultra import render_loss, scene_model, structure_loss, training

SCALE = 1.0
PLACE = 12 + list(scene_model.STYLE_SCALE).index("elevation")
UNIT = scene_model.STYLE_SCALE["elevation"]

config = training.load_config("configs/train/tiny-fit-v1.json")
dataset = training.load_dataset(sys.argv[1], config)
device = torch.device("mps")
weights = dict(config.raw["loss"]["structure"])
inputs = scene_model.stack([item.inputs for item in dataset.examples], device)
target = scene_model.stack([item.target for item in dataset.examples])
frames = [render_loss.frame(scene, given, 32, SCALE) for given, scene in dataset.sources]
renderer = render_loss.RenderLoss(frames, scene_model.stack([item.target for item in dataset.examples], device), SCALE, device)

for folder in sys.argv[2:]:
    model, manifest = training.load_checkpoint(folder)
    model.to(device).eval()
    with torch.no_grad():
        output = {name: values.cpu() for name, values in model(inputs).items()}
    slot_of = structure_loss.structure_loss(output, target, weights).slot_of
    as_it_is = renderer.measure(output, slot_of)

    flat = {name: values.clone() for name, values in output.items()}
    bound = target["bound_mask"] & (target["bound_style"][..., PLACE] == 0)
    spurious_bound = bound & (output["bound_style"][..., PLACE] > 0)
    flat["bound_style"][..., PLACE][bound] = 0.0
    index = slot_of.unsqueeze(-1).expand(-1, -1, output["slot_style"].shape[-1])
    written = output["slot_style"].gather(1, index)  # structural element e's style, from its slot
    structural = target["structural_mask"] & (target["structural_style"][..., PLACE] == 0)
    spurious_structural = structural & (written[..., PLACE] > 0)
    for record, element in structural.nonzero().tolist():
        flat["slot_style"][record, slot_of[record, element], PLACE] = 0.0
    flattened = renderer.measure(flat, slot_of)

    predicted = torch.cat([output["bound_style"][..., PLACE][spurious_bound], written[..., PLACE][spurious_structural]]) * UNIT
    see_through = int((target["bound_style"][..., 3][spurious_bound] == 0).sum()) + int((target["structural_style"][..., 3][spurious_structural] == 0).sum())
    print(f"the checkpoint of run {manifest['run']}")
    print(f"  elements with a true elevation of zero: {int(bound.sum()) + int(structural.sum())}; written above zero: {int(spurious_bound.sum())} bound, {int(spurious_structural.sum())} structural")
    print(f"  of those, with a true fill of no alpha: {see_through}")
    if len(predicted):
        print(f"  the elevations written for them, in viewport units: median {float(predicted.median()):.4f}, largest {float(predicted.max()):.4f}")
    print(f"  render loss as it is: {statistics.fmean(as_it_is):.6f}; with those elevations put to zero: {statistics.fmean(flattened):.6f}")
