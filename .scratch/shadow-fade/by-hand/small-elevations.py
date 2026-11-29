"""By hand: what both renderers draw for an elevation between zero and one unit (issue #51).

Takes the first record of the tiny dataset. Every element of its true scene
whose elevation is zero is given the same small elevation, in turn 0.005 (the
median of what issue #15's checkpoint writes for such elements), 0.05 (the
largest it writes), 0.25, 0.5, 0.99, 1 and 2. The scene is drawn both ways at
scale 1, by the runtime renderer and by the training renderer, and for each
the script says how far the lifted picture is from the true one.

Issue #51 states what this measured before the fade, with the runtime
renderer at 0.005: 8,586 of 518,400 pixels differ, by up to 63 levels of 255,
34 on average (`.scratch/render-loss/by-hand/runtime-shadow-of-a-small-elevation.py`).

Writes nothing. Run from the repository root:

    uv run python .scratch/shadow-fade/by-hand/small-elevations.py <a folder holding the tiny dataset>
"""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

from core_ultra import runtime_renderer, scene_export, training_renderer

folder = Path(sys.argv[1])
path = sorted((folder / "records").glob("*.json"))[0]
record = json.loads(path.read_text())
scene = scene_export.from_record(record, path)
viewport = (scene.viewport_width, scene.viewport_height)
flat = sum(1 for element in scene.elements if element.style.elevation == 0)
see_through = sum(1 for element in scene.elements if element.style.elevation == 0 and element.style.fill[3] == 0)
print(f"{path.name}: {len(scene.elements)} elements, {flat} with an elevation of zero, {see_through} of them with a fill of no alpha")
print(f"shadow alpha {runtime_renderer.SHADOW_ALPHA}, full from an elevation of {runtime_renderer.SHADOW_FULL_FROM:g}")

true_runtime = runtime_renderer.draw(scene, 1.0).astype(np.int32)
true_training = training_renderer.draw(training_renderer.elements_of(scene, torch.float64), viewport, 1.0)
print()
print("elevation | runtime renderer: pixels that differ, largest, mean over those | training renderer: pixels over half a level, largest in levels")
for elevation in (0.005, 0.05, 0.25, 0.5, 0.99, 1.0, 2.0):
    raised = copy.deepcopy(record)
    for element in raised["target"]["scene"]["elements"]:
        if element["style"]["elevation"] == 0:
            element["style"]["elevation"] = elevation
    lifted = scene_export.from_record(raised, path)
    apart = np.abs(runtime_renderer.draw(lifted, 1.0).astype(np.int32) - true_runtime).max(axis=-1)
    differ = int((apart > 0).sum())
    mean = float(apart[apart > 0].mean()) if differ else 0.0
    ours = (training_renderer.draw(training_renderer.elements_of(lifted, torch.float64), viewport, 1.0) - true_training).abs().amax(dim=-1) * 255
    print(f"{elevation:>9g} | {differ:>7,} of {apart.size:,}, {int(apart.max()):>3}, {mean:5.1f} | {int((ours > 0.5).sum()):>7,}, {float(ours.max()):6.2f}")
