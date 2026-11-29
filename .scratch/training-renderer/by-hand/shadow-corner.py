"""By hand: what the training renderer's shadow costs at a corner, by blur.

Run from the repository: uv run python .scratch/training-renderer/by-hand/shadow-corner.py

A pixel's share of a shadow is taken along the direction to the outline's
nearest point, as if the outline were straight there. That is the true mean
along a straight upright side and not at a corner. One element with no fill,
its shadow cast by its elevation through `training_renderer.shadow_of`, drawn
by `training_renderer.draw`, against the stated shadow with each pixel's mean
counted here from 32 by 32 points. Largest difference in levels of 255 of
the shadow's alpha, whose full value is 61.2, over two boxes: one on whole
numbers and one off them.
"""

import numpy as np
import torch

from core_ultra import training_renderer

VIEWPORT = (64, 56)
BOXES = ([12.0, 9.0, 36.0, 22.0], [12.37, 9.21, 36.44, 22.83])


def stated(box, radius, elevation, scale, side=32):
    width, height = int(VIEWPORT[0] * scale), int(VIEWPORT[1] * scale)
    xs = (np.arange(width * side) + 0.5) / side / scale
    ys = (np.arange(height * side) + 0.5) / side / scale
    left, top, wide, high = box
    top = top + elevation / 2
    qx = np.abs(xs - (left + wide / 2))[None, :] - (wide / 2 - radius)
    qy = np.abs(ys - (top + high / 2))[:, None] - (high / 2 - radius)
    distance = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - radius
    along = np.clip((elevation - distance) / (2 * elevation), 0, 1)
    return (training_renderer.SHADOW_ALPHA * along * along * (3 - 2 * along)).reshape(height, side, width, side).mean(axis=(1, 3)) * 255


def drawn(box, radius, elevation, scale):
    tensor = lambda values: torch.tensor(values, dtype=torch.float64)  # noqa: E731
    given = training_renderer.Elements(tensor([box]), torch.zeros(1, 4, dtype=torch.float64), tensor([radius]), tensor([1.0]), **training_renderer.shadow_of(tensor([elevation])))
    return training_renderer.draw(given, VIEWPORT, scale)[..., 3].numpy() * 255


print("blur in pixels | corner radius in pixels: 0 | 1 | 2 | 4 | 8")
for blur in (0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12):
    cells = []
    for radius in (0, 1, 2, 4, 8):
        worst = 0.0
        # The same blur and radius in pixels, at one pixel per unit and at two.
        for scale in (1, 2):
            for box in BOXES:
                worst = max(worst, np.abs(drawn(box, radius / scale, blur / scale, scale) - stated(box, radius / scale, blur / scale, scale)).max())
        cells.append(f"{worst:5.1f}")
    print(f"{blur:<14g} | " + " | ".join(cells))
