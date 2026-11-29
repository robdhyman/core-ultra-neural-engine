"""By hand: the cases of the new shadow test, before the fix and now (issue #46).

Run from the repository: uv run python .scratch/runtime-shadow/by-hand/test-cases.py

`test_a_shadow_is_the_documented_one_over_any_page_and_under_any_opacity`
judges every pixel a shadow can reach against the documented shadow and
allows 3 levels of 255. This prints, for each of its cases, the largest
difference it would find: with the renderer before the fix (`ways.as_it_was`)
and with the renderer as it is. The scene, the judge and the cases are the
test file's own.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests"))
import test_scene_session as tests  # noqa: E402
import ways  # noqa: E402

from core_ultra import runtime_renderer  # noqa: E402
from core_ultra.kernel import Kernel  # noqa: E402

CASES = (("dark-page", tests.DARK_PAGE, 1.0), ("light-page", tests.LIGHT_PAGE, 1.0), ("opacity-0.9", tests.LIGHT_PAGE, 0.9), ("opacity-0.5", tests.LIGHT_PAGE, 0.5), ("opacity-0.1", tests.LIGHT_PAGE, 0.1))


def main() -> None:
    kernel = Kernel(Path(tempfile.mkdtemp()) / "application.sqlite")
    tests.fill_workspace(kernel)
    session = tests.SceneSession()
    frame = session.frame(kernel.state(), tests.CONDITIONING, tests.A_REFERENCE)
    print("Largest difference from the documented shadow, levels of 255; the test allows 3. Each cell: before the fix, now.")
    print(f"{'case':<12} {'elevation':<9} | " + " | ".join(f"scale {scale:<5g}" for scale in (0.5, *tests.SCALES)) + " | the shadow darkens the page by, at most")
    failed = {"before": 0, "now": 0}
    worst = {"before": [], "now": []}
    for name, page, opacity in CASES:
        for elevation in (2.0, 4.0, 12.0):
            cells = []
            for scale in (0.5, *tests.SCALES):
                window, alpha = tests.stated_shadow(tests.LIFTED, 6.0, elevation, scale)
                paper = np.array(page[:3]) * 255
                expected = paper * (1 - opacity * alpha[..., None])
                found = {}
                for label, way in (("before", ways.as_it_was), ("now", runtime_renderer._draw_shadow)):
                    with ways.drawing_with(way):
                        drawn = tests.lifted_alone(kernel, session, frame, page, elevation, opacity, scale)
                    found[label] = np.abs(drawn.image[window][..., :3] - expected).max()
                    failed[label] += found[label] > 3
                    worst[label].append(found[label])
                cells.append(f"{found['before']:4.1f}, {found['now']:4.1f}")
            print(f"{name:<12} {elevation:<9g} | " + " | ".join(cells) + f" | {(paper - expected).max():.1f}")
    for label in ("before", "now"):
        print(f"{label}: {failed[label]} of {len(worst[label])} cases over 3 levels; largest {max(worst[label]):.1f}, least {min(worst[label]):.1f}")


if __name__ == "__main__":
    main()
