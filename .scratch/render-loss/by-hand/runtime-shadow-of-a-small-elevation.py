"""By hand: what the runtime renderer draws for an elevation a hair above zero.

Takes the first record of the tiny dataset, and every element of its true
scene whose elevation is zero is given an elevation of 0.005 viewport units,
the median of what issue #15's checkpoint writes for such elements. Draws
the scene both ways with the runtime renderer at scale 1 and says how far
apart the two images are, in levels of 255. Writes nothing.

    uv run python .scratch/render-loss/by-hand/runtime-shadow-of-a-small-elevation.py artifacts/datasets/tiny-v1-generator-4
"""

import copy
import json
import sys
from pathlib import Path

import numpy as np

from core_ultra import runtime_renderer, scene_export

folder = Path(sys.argv[1])
path = sorted((folder / "records").glob("*.json"))[0]
record = json.loads(path.read_text())
scene = scene_export.from_record(record, path)
raised = copy.deepcopy(record)
for element in raised["target"]["scene"]["elements"]:
    if element["style"]["elevation"] == 0:
        element["style"]["elevation"] = 0.005
lifted = scene_export.from_record(raised, path)
before = runtime_renderer.draw(scene, 1.0).astype(np.int32)
after = runtime_renderer.draw(lifted, 1.0).astype(np.int32)
apart = np.abs(after - before).max(axis=-1)
changed = sum(1 for element in scene.elements if element.style.elevation == 0)
see_through = sum(1 for element in scene.elements if element.style.elevation == 0 and element.style.fill[3] == 0)
print(f"{path.name}: {len(scene.elements)} elements, {changed} with an elevation of zero, {see_through} of them with a fill of no alpha")
print(f"pixels that differ: {int((apart > 0).sum())} of {apart.size}; largest difference {int(apart.max())} levels; mean over the pixels that differ {float(apart[apart > 0].mean()) if (apart > 0).any() else 0:.1f}")
