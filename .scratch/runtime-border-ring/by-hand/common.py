"""Shared by the by-hand measurements of issues #40 and #41: the tests'
document workspace, and the runtime renderer as it was before the fixes.

`BEFORE` is `runtime_renderer.py` at commit 2a151b3 (the merge of #37), read
from git and loaded beside the one in the working tree, so both draw the same
validated scene in one run. It shapes its text with `typography.py` of the
same commit, loaded the same way. `BORDERS_ONLY` and `TEXT_ONLY` are the two
fixes apart.
"""

import math
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY / "tests"))
import test_scene_session as workspace  # noqa: E402

from core_ultra import runtime_renderer as AFTER  # noqa: E402, F401
from core_ultra.kernel import Kernel  # noqa: E402

BEFORE_COMMIT = "2a151b3"


def _at(commit: str, name: str) -> str:
    return subprocess.run(["git", "show", f"{commit}:src/core_ultra/{name}.py"], cwd=REPOSITORY, capture_output=True, text=True, check=True).stdout


def _module(name: str, source: str, **given) -> types.ModuleType:
    module = types.ModuleType(name)
    # The font file is found beside the module, so the module is told where it was.
    module.__file__ = str(REPOSITORY / "src" / "core_ultra" / "typography.py")
    sys.modules[name] = module  # a dataclass looks its module up by name
    exec(compile(source, name, "exec"), module.__dict__)
    module.__dict__.update(given)
    return module


_typography_before = _module("typography_before", _at(BEFORE_COMMIT, "typography"))
BEFORE = _module("runtime_renderer_before", _at(BEFORE_COMMIT, "runtime_renderer"), typography=_typography_before)
# One fix without the other: the renderer of the working tree shaping its text
# as before (issue #40 alone), and the renderer as it was shaping its text as
# the working tree does (issue #41 alone).
BORDERS_ONLY = _module("runtime_renderer_borders_only", (REPOSITORY / "src" / "core_ultra" / "runtime_renderer.py").read_text(), typography=_typography_before)
TEXT_ONLY = _module("runtime_renderer_text_only", _at(BEFORE_COMMIT, "runtime_renderer"))

kernel = Kernel(Path(tempfile.mkdtemp()) / "application.sqlite")
workspace.fill_workspace(kernel)
session = workspace.SceneSession()

POINTS = 4096


def counted(box, radius, scale, top, left, size):
    """The share of each pixel inside a rounded rectangle, for the `size` by
    `size` pixels whose first is at row `top`, column `left`, counted from
    `POINTS` points a pixel, no two in one column or one row of the pixel."""
    x, y, width, height = (value * scale for value in box)
    radius *= scale
    stride = next(step for step in range(round(POINTS * 0.618), POINTS + 1) if math.gcd(step, POINTS) == 1)
    index = np.arange(POINTS)
    across = left + np.arange(size)[None, :, None] + (index + 0.5) / POINTS
    down = top + np.arange(size)[:, None, None] + ((index * stride) % POINTS + 0.5) / POINTS
    dx = np.abs(across - (x + width / 2)) - (width / 2 - radius)
    dy = np.abs(down - (y + height / 2)) - (height / 2 - radius)
    inside = (dx <= radius) & (dy <= radius) & ~((dx > 0) & (dy > 0) & (dx * dx + dy * dy > radius * radius))
    return inside.mean(axis=2)[..., None]
