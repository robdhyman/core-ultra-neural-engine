"""The two pictures in the stage 3 hand-off note. Run by hand:
`uv run python .scratch/training-renderer/by-hand/picture-stage-3.py`.

`stage-3.png`: the check's scene `lifted-workspace-on-whole-numbers` at two
pixels per unit, enlarged twice: the runtime renderer, the training
renderer, and where they differ, darker for more (a difference of 32 levels
of 255 or more is black).

`shadow-46.png`: issue #46. The lower right of the tests' document workspace
in `night-teal`, where its notification casts a shadow, at two pixels per
unit: the runtime renderer as it is, the same with each shadow painted
through a layer of 16 bits a channel, and where they differ, darker for more
(a difference of 8 levels or more is black). Neither picture is evidence;
the evidence is the check's record and the by-hand tables.
"""

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from core_ultra import renderer_check, runtime_renderer, training_renderer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def strip(*images: np.ndarray) -> np.ndarray:
    gap = np.full((images[0].shape[0], 8, 4), 255.0)
    parts = []
    for image in images:
        parts += [image, gap]
    return np.concatenate(parts[:-1], axis=1)


def difference(one: np.ndarray, other: np.ndarray, black_at: float) -> tuple[np.ndarray, np.ndarray]:
    apart = np.abs(one - other).max(axis=2)
    shade = 255 - np.clip(apart * 255 / black_at, 0, 255)
    return np.stack([shade, shade, shade, np.full_like(shade, 255)], axis=-1), apart


config = json.loads((ROOT / "configs" / "renderer" / "check-v4.json").read_text())
(entry,) = [scene for scene in config["scenes"] if scene["name"] == "lifted-workspace-on-whole-numbers"]
scene = renderer_check._scene_of(entry)
theirs = runtime_renderer.draw(scene, 2.0).astype(np.float64)
with torch.no_grad():
    ours = training_renderer.to_rgba8(training_renderer.draw(training_renderer.elements_of(scene, torch.float64), tuple(entry["viewport"]), 2.0)).astype(np.float64)
shaded, apart = difference(ours, theirs, 32)
large = strip(theirs, ours, shaded).repeat(2, axis=0).repeat(2, axis=1).astype(np.uint8)
runtime_renderer.write_png(large, HERE.parent / "stage-3.png")
print("stage-3.png", large.shape, "largest difference", apart.max(), "pixels over 16 levels", int((apart > 16).sum()), "of", apart.size)

spec = importlib.util.spec_from_file_location("shadow_backdrop", HERE / "shadow-backdrop.py")
backdrop = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backdrop)
sys.path.insert(0, str(ROOT / "tests"))
import test_scene_session as workspace  # noqa: E402

from core_ultra.kernel import Kernel  # noqa: E402

kernel = Kernel(Path(tempfile.mkdtemp()) / "application.sqlite")
workspace.fill_workspace(kernel)
frame = workspace.SceneSession().frame(kernel.state(), workspace.Conditioning(960, 540, "night-teal"), workspace.A_REFERENCE)
as_it_is, deep = backdrop.both(frame.scene, 2.0)
lifted = [element for element in frame.scene.elements if element.style.elevation > 0]
print("night-teal's elevated elements:", [(element.id, element.style.elevation, (element.x, element.y, element.width, element.height)) for element in lifted])
# Around the most elevated element and its shadow.
top = max(lifted, key=lambda element: element.style.elevation)
reach = top.style.elevation
left, upper = max(int((top.x - reach - 8) * 2), 0), max(int((top.y - reach - 8) * 2), 0)
right, lower = min(int((top.x + top.width + reach + 8) * 2), as_it_is.shape[1]), min(int((top.y + top.height + 2 * reach + 8) * 2), as_it_is.shape[0])
crop = (slice(upper, lower), slice(left, right))
shaded, apart = difference(as_it_is[crop], deep[crop], 8)
picture = strip(as_it_is[crop], deep[crop], shaded).astype(np.uint8)
runtime_renderer.write_png(picture, HERE.parent / "shadow-46.png")
print("shadow-46.png", picture.shape, "largest difference", apart.max(), "pixels that differ", int((apart > 0).sum()), "of", apart.size)
