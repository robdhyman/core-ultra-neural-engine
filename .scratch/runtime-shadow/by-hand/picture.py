"""By hand: a picture of the shadow before the fix and now (issue #46).

Run from the repository: uv run python .scratch/runtime-shadow/by-hand/picture.py

Writes .scratch/runtime-shadow/shadow.png. An illustration, not evidence:
the evidence is `exactness.py`, `test-cases.py` and the test.

Three rows: one shadow of elevation 8 over a dark page, over a light page,
and under an opacity of 0.1 over the light page, each at one pixel per
unit and enlarged six times. In each row: the stated shadow, the renderer
before the fix, the renderer now, and then how far the last two are from
the stated shadow, with 10 levels of 255 shown as full white.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exactness  # noqa: E402
import ways  # noqa: E402

from core_ultra import runtime_renderer  # noqa: E402

ENLARGED, GAP, ELEVATION = 6, 8, 8


def main() -> None:
    rows = []
    for page, opacity in (([0.12, 0.16, 0.2, 1], 1.0), ([0.98, 0.95, 0.88, 1], 1.0), ([0.98, 0.95, 0.88, 1], 0.1)):
        paper = np.asarray(page[:3]) * 255
        stated = paper * (1 - opacity * exactness.stated_alpha(ELEVATION, 1)[..., None])
        scene = exactness.scene_of(page, ELEVATION, opacity)
        with ways.drawing_with(ways.as_it_was):
            before = runtime_renderer.draw(scene, 1)[..., :3].astype(np.float64)
        now = runtime_renderer.draw(scene, 1)[..., :3].astype(np.float64)
        apart = [np.repeat(np.clip(np.abs(image - stated).max(axis=2) / 10, 0, 1)[..., None] * 255, 3, axis=2) for image in (before, now)]
        print(f"page {page[:3]}, opacity {opacity}: before {np.abs(before - stated).max():.1f} levels from the stated shadow at most, now {np.abs(now - stated).max():.1f}")
        tiles = [np.kron(tile, np.ones((ENLARGED, ENLARGED, 1))) for tile in (stated, before, now, *apart)]
        gap = np.full((tiles[0].shape[0], GAP, 3), 128.0)
        rows.append(np.concatenate([part for tile in tiles for part in (tile, gap)][:-1], axis=1))
    gap = np.full((GAP, rows[0].shape[1], 3), 128.0)
    picture = np.concatenate([part for row in rows for part in (row, gap)][:-1], axis=0)
    rgba = np.concatenate([np.rint(picture), np.full((*picture.shape[:2], 1), 255.0)], axis=2).astype(np.uint8)
    out = Path(__file__).resolve().parents[1] / "shadow.png"
    runtime_renderer.write_png(rgba, out)
    print(f"wrote {out}, {rgba.shape[1]} by {rgba.shape[0]}")


if __name__ == "__main__":
    main()
