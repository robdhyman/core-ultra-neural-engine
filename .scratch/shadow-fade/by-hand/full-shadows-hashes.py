"""By hand: the runtime renderer's images at elevations of one unit and more, as hashes (issue #51).

For the first record of the tiny dataset in each visual preset, the true
scene is drawn as it is, and again with every elevation of zero written as 1,
1.25, 1.5, 1.999, 2 and 3, at one and two pixels per unit. One line a case:
the SHA-256 of the image's bytes. Run on `main` and on the branch and compare
the two outputs: from one unit up the fade changes nothing, so every line
should be the same. It uses nothing `main` lacks. Writes nothing.

    uv run python .scratch/shadow-fade/by-hand/full-shadows-hashes.py <a folder holding the tiny dataset>
"""

import copy
import hashlib
import json
import sys
from pathlib import Path

from core_ultra import runtime_renderer, scene_export

folder = Path(sys.argv[1])
first: dict[str, Path] = {}
for path in sorted((folder / "records").glob("*.json")):
    first.setdefault(json.loads(path.read_text())["diagnostics"]["visual_preset"], path)
for preset, path in sorted(first.items()):
    record = json.loads(path.read_text())
    for elevation in (None, 1.0, 1.25, 1.5, 1.999, 2.0, 3.0):
        lifted = copy.deepcopy(record)
        if elevation is not None:
            for element in lifted["target"]["scene"]["elements"]:
                if element["style"]["elevation"] == 0:
                    element["style"]["elevation"] = elevation
        scene = scene_export.from_record(lifted, path)
        for scale in (1.0, 2.0):
            image = runtime_renderer.draw(scene, scale)
            print(f"{preset:<11} {path.stem:<24} zero elevations as {'they are' if elevation is None else format(elevation, 'g'):<8} scale {scale:g}  {hashlib.sha256(image.tobytes()).hexdigest()}")
