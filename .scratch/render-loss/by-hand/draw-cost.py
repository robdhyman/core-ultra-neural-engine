"""By hand, before anything was trained: what one record's render loss costs.

Draws records of the tiny dataset with the training renderer through
`render_loss.RenderLoss`, with gradients, on the Apple GPU path and on the
CPU, and prints the time and the Apple GPU's memory for each. It trains
nothing: the outputs drawn are those of new weights, or of a checkpoint given
as the second argument. Run from the repository root:

    uv run python .scratch/render-loss/by-hand/draw-cost.py artifacts/datasets/tiny-v1-generator-4 [checkpoint folder]
"""

import statistics
import sys
import time

import torch

from core_ultra import render_loss, scene_model, structure_loss, training

folder = sys.argv[1]
config = training.load_config("configs/train/tiny-fit-v1.json")
dataset = training.load_dataset(folder, config)
torch.manual_seed(15)
if len(sys.argv) > 2:
    model, _ = training.load_checkpoint(sys.argv[2])
else:
    model = training._build(dataset.vocabulary, {**config.scene_model["model"], "dropout": 0.0, "positions": dict(config.scene_model["positions"])})
inputs = scene_model.stack([item.inputs for item in dataset.examples])
target = scene_model.stack([item.target for item in dataset.examples])
with torch.no_grad():
    output = model(inputs)
slot_of = structure_loss.structure_loss(output, target).slot_of
records = [0, 20, 40, 60, 81]

for device in ("mps", "cpu"):
    for scale in (1.0,):
        frames = [render_loss.frame(scene, given, 32, scale) for given, scene in dataset.sources]
        renderer = render_loss.RenderLoss(frames, target, scale, device)
        leaves = {name: output[name].to(device).requires_grad_(True) for name in render_loss.READS}
        seconds, drawn, values = [], [], []
        for turn in range(3):
            for record in records:
                renderer.picture(record)
                if device == "mps":
                    torch.mps.synchronize()
                began = time.perf_counter()
                value, count = renderer.of(leaves, slot_of, record, record)
                value.backward()
                if device == "mps":
                    torch.mps.synchronize()
                if turn:
                    seconds.append(time.perf_counter() - began)
                    drawn.append(count)
                    values.append(float(value))
        memory = f", Apple GPU driver memory {torch.mps.driver_allocated_memory() / 2**30:.2f} GiB" if device == "mps" else ""
        print(
            f"{device} scale {scale:g}: {statistics.median(seconds) * 1000:.0f} ms a record (median of {len(seconds)}), "
            f"{min(drawn)} to {max(drawn)} elements drawn, render loss {min(values):.4f} to {max(values):.4f}{memory}"
        )
