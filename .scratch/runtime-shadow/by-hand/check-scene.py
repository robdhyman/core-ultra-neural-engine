"""By hand: where the runtime renderer is furthest from exact cover in one scene of `renderer check` (issue #46).

Run from the repository: uv run python .scratch/runtime-shadow/by-hand/check-scene.py [scene] [scale] [points a pixel]

The scene, the exact cover and the comparison are the check's own
(`renderer_check._scene_of`, `exact_cover`); this only says which pixels
are furthest and which elements' boxes and shadows they lie in, with the
renderer before the fix and with the renderer as it is.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ways  # noqa: E402

from core_ultra import renderer_check, runtime_renderer  # noqa: E402


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "lifted-workspace-on-whole-numbers"
    scale = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    samples = int(sys.argv[3]) if len(sys.argv) > 3 else 4096
    config = renderer_check.load_config("configs/renderer/check-v4.json")
    (entry,) = [scene for scene in config["scenes"] if scene["name"] == name]
    scene = renderer_check._scene_of(entry)
    exact = renderer_check.exact_cover(entry, scale, samples) * 255
    for label, way in (("before the fix", ways.as_it_was), ("now", runtime_renderer._draw_shadow)):
        with ways.drawing_with(way):
            straight = runtime_renderer.draw(scene, scale).astype(np.float64)
        runtime = np.concatenate([straight[..., :3] * straight[..., 3:] / 255, straight[..., 3:]], axis=-1)
        apart = np.abs(runtime - exact).max(axis=2)
        print(f"{name} at {scale:g}, {label}: largest {apart.max():.1f}, mean {np.abs(runtime - exact).mean():.3f}; pixels over 3 levels {int((apart > 3).sum())}, over 4 {int((apart > 4).sum())}")
        for row, column in sorted(zip(*np.nonzero(apart > 3.3)), key=lambda at: -apart[at])[:6]:
            x, y = (column + 0.5) / scale, (row + 0.5) / scale
            inside = [e.id for e in scene.elements if e.x <= x <= e.x + e.width and e.y <= y <= e.y + e.height]
            shadowed = [e.id for e in scene.elements if e.style.elevation > 0 and e.x - e.style.elevation <= x <= e.x + e.width + e.style.elevation and e.y - e.style.elevation / 2 <= y <= e.y + e.height + 1.5 * e.style.elevation]
            print(f"    pixel ({column}, {row}): {apart[row, column]:.1f} off; drawn {runtime[row, column].round(1)}, exact {exact[row, column].round(1)}; in the box of {inside}; in the shadow's reach of {shadowed}")


if __name__ == "__main__":
    main()
