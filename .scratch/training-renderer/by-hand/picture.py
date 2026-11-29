"""The picture in the stage 2 hand-off note. Run by hand:
`uv run python .scratch/training-renderer/by-hand/picture.py`.

The check's scene `workspace-on-whole-numbers` at two pixels per unit, enlarged
twice: the runtime renderer, the training renderer, and where they differ,
darker for more (a difference of 64 levels of 255 or more is black).
"""

import json
from pathlib import Path

import numpy as np
import torch

from core_ultra import renderer_check, runtime_renderer, training_renderer

ROOT = Path(__file__).resolve().parents[3]
config = json.loads((ROOT / "configs" / "renderer" / "check-v3.json").read_text())
(entry,) = [scene for scene in config["scenes"] if scene["name"] == "workspace-on-whole-numbers"]
scene = renderer_check._scene_of(entry)
scale = 2.0

theirs = runtime_renderer.draw(scene, scale).astype(np.float64)
with torch.no_grad():
    ours = training_renderer.to_rgba8(training_renderer.draw(training_renderer.elements_of(scene, torch.float64), tuple(entry["viewport"]), scale)).astype(np.float64)
apart = np.abs(ours - theirs).max(axis=2)
shade = 255 - np.clip(apart * 4, 0, 255)
difference = np.stack([shade, shade, shade, np.full_like(shade, 255)], axis=-1)

gap = np.full((ours.shape[0], 8, 4), 255.0)
strip = np.concatenate([theirs, gap, ours, gap, difference], axis=1)
large = strip.repeat(2, axis=0).repeat(2, axis=1).astype(np.uint8)
runtime_renderer.write_png(large, ROOT / ".scratch" / "training-renderer" / "stage-2.png")
print(large.shape, "largest difference", apart.max(), "pixels over 16 levels", int((apart > 16).sum()), "of", apart.size)
