"""By hand: the two renderers on true scenes, every primitive at once.

Run from the repository: uv run python .scratch/training-renderer/by-hand/true-scenes.py

The tests' document workspace at 960 by 540 as each visual preset draws it,
through the scene session, drawn by the training renderer in 64-bit floats
and by the runtime renderer. Levels of 255 over premultiplied RGBA: the
mean, the share of pixels over 16 levels, the largest difference.

Then the same against the runtime renderer with each shadow painted through
a layer of 16 bits a channel (`shadow-backdrop.py`): what is left when the
runtime renderer's shadow is the one it states (issue #46).

The check's own scenes are small and are each also counted exactly. These are
not: nothing here says which renderer is nearer the truth, only how far apart
the two are on a scene of the kind the dataset holds.
"""

import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tests"))
import test_scene_session as workspace  # noqa: E402

from core_ultra import runtime_renderer, training_renderer  # noqa: E402
from core_ultra.kernel import Kernel  # noqa: E402

spec = importlib.util.spec_from_file_location("shadow_backdrop", HERE / "shadow-backdrop.py")
backdrop = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backdrop)

kernel = Kernel(Path(tempfile.mkdtemp()) / "application.sqlite")
workspace.fill_workspace(kernel)
session = workspace.SceneSession()


def premultiplied(rgba8: np.ndarray) -> np.ndarray:
    rgba = rgba8.astype(np.float64)
    return np.concatenate([rgba[..., :3] * rgba[..., 3:] / 255, rgba[..., 3:]], axis=-1)


def apart(one: np.ndarray, other: np.ndarray) -> str:
    difference = np.abs(one - other)
    return f"{difference.mean():5.3f}  {(difference.max(axis=2) > 16).mean():6.2%}  {difference.max():5.1f}"


print("visual preset | elements, with text, lifted | scale | training against runtime: mean, over 16, largest | against the runtime renderer with shadows through a 16-bit layer")
for preset in ("calm-blue", "warm-paper", "night-teal", "dense-ink"):
    scene = session.frame(kernel.state(), workspace.Conditioning(960, 540, preset), workspace.A_REFERENCE).scene
    counts = (len(scene.elements), sum(1 for e in scene.elements if e.bound is not None and e.bound.text), sum(1 for e in scene.elements if e.style.elevation > 0))
    given = training_renderer.elements_of(scene, torch.float64)
    for scale in (0.5, 1, 2):
        with torch.no_grad():
            ours = training_renderer.draw(given, (scene.viewport_width, scene.viewport_height), scale).numpy() * 255
        as_it_is, deep = backdrop.both(scene, scale)
        print(f"{preset:<13} | {counts[0]:>2}, {counts[1]:>2}, {counts[2]:>2} | {scale:<5g} | {apart(ours, premultiplied(as_it_is))} | {apart(ours, premultiplied(deep))}")
