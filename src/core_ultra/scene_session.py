"""The scene session: application state in; validated scene, image and hit test out.

This is the single interface over the kernel's state, the documents app
adapter, the scene writer of a rendering mode, scene validation and the runtime
renderer, and the primary test seam. It runs without a window.

    session = SceneSession()
    frame = session.frame(kernel.state(), Conditioning(800, 480), RenderingMode.A_REFERENCE)
    frame.scene        # the validated scene
    frame.image        # RGBA pixels drawn by the runtime renderer
    frame.hit_test(x, y)   # the bound element at a point, or None

With a checkpoint the session also draws D, Neural Scene, in which the scene
model writes the scene (`core_ultra.neural_scene` says how its output is read):

    session = SceneSession(checkpoint="artifacts/checkpoints/<run>")
    frame = session.frame(kernel.state(), Conditioning(960, 540), RenderingMode.D_NEURAL_SCENE)

The bound elements are the application's in both modes; in D, Neural Scene the
scene model is told the conditioning as factor values and token values and is
never given the text. That path loads neither the reference layout engine nor
the design source's module. A session without a checkpoint refuses the mode
with `ModeUnavailable`; a condition or an element the scene model was not
built with is refused with `scene_model.NotEncodable` before any scene is
written, and is counted apart from scenes, in `report.not_asked`.

A scene that fails validation is never drawn: `SceneInvalid` is raised with
every problem listed, and nothing is repaired. That holds for a scene the
scene model wrote as for any other: an invalid predicted scene is a recorded
failure.

Projection is separate. It first moves each out-of-bounds value onto its
bound, then validates what results; every value moved is on the frame, in the
session's report and in the log. D, Neural Scene is always projected, because
the scene model's numbers are not clamped and a fitted one writes an opacity
of 1.0002 where it means 1. `frame_from_scene(..., project=True)` asks for it
by name for a scene written elsewhere. A, Reference is never projected.

Projection has no limit on distance: a value is moved onto its bound however
far away it was written. So the report says how far: `valid_as_written`
counts the scenes that needed no projection, and `projection_distances` gives,
for each kind of value, the largest move and how many values were moved by
more than 0.01 of that kind's unit. Whether a limit should make a scene
invalid is to be decided once `evaluate` has numbers from held-out data.

The session keeps count. `session.report` says how many candidate scenes it
has seen, which were invalid and why, which values were projected and how
far, and how many scenes were valid as written, with nothing projected. Invalid
scenes and projected values are counted apart: a projected scene that then
validates is not an invalid one. Both are also sent to the
`core_ultra.scene_session` logger, an invalid scene as a warning and a
projected value as information.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any

import numpy as np

from core_ultra import documents_adapter, runtime_renderer, scene as scene_schema
from core_ultra.documents_adapter import BoundElement
from core_ultra.kernel import ApplicationState
from core_ultra.scene import Problem, Projection, Scene, SceneInvalid
from core_ultra.typography import TextNotDrawable

__all__ = [
    "Conditioning",
    "Frame",
    "InvalidScene",
    "ModeUnavailable",
    "NotAsked",
    "Problem",
    "ProjectedScene",
    "Projection",
    "ProjectionDistance",
    "RenderingMode",
    "Scene",
    "SceneInvalid",
    "SceneSession",
    "SessionReport",
    "TextNotDrawable",
    "projection_distances",
]

_log = logging.getLogger(__name__)
SUPPLIED = "supplied scene"
# The kinds of value projection moves, each with the unit a distance is in.
PROJECTION_KINDS = (
    ("box", "viewport units"),
    ("border width, corner radius or elevation", "viewport units"),
    ("colour channel or opacity", "0 to 1"),
    ("type weight", "units of type weight"),
)
# A projection further than this, in its kind's unit, is counted as well as listed.
NOTABLE_PROJECTION = 0.01


class RenderingMode(Enum):
    A_REFERENCE = "A, Reference"
    D_NEURAL_SCENE = "D, Neural Scene"


class ModeUnavailable(Exception):
    """The rendering mode exists but cannot produce a scene yet."""


@dataclass(frozen=True)
class Conditioning:
    """What the scene writer is told besides application state.

    The viewport size; the visual preset by its name in the generator
    configuration (`core_ultra.design`), without a name the configuration's
    default preset; and the design condition as a value for each design factor
    (`core_ultra.layout_family`), without one the default layout family's. The
    condition must be one the scene session's layout declares.
    """

    viewport_width: float
    viewport_height: float
    visual_preset: str | None = None
    design_condition: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        for name in ("viewport_width", "viewport_height"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} is {value!r}; it is a finite number above zero")
        if self.visual_preset is not None and not isinstance(self.visual_preset, str):
            raise ValueError(f"visual_preset is {self.visual_preset!r}; it is a preset's name")
        if self.design_condition is not None:
            if not isinstance(self.design_condition, Mapping):
                raise ValueError(f"design_condition is {self.design_condition!r}; it is a value for each design factor")
            object.__setattr__(self, "design_condition", MappingProxyType(dict(self.design_condition)))

    @property
    def viewport(self) -> tuple[float, float]:
        return (self.viewport_width, self.viewport_height)


@dataclass(frozen=True)
class Frame:
    """One drawn interface frame.

    `bound_elements` is what the application supplied; `scene` is the validated
    scene that carries them; `image` and `hit_test` were both read from `scene`.
    `hit_test` takes a point in viewport units, whatever scale the image was
    drawn at. `projections` lists every value that was moved into its bounds
    before validation; it is empty unless projection was asked for.
    """

    bound_elements: tuple[BoundElement, ...]
    scene: Scene
    image: np.ndarray
    scale: float
    hit_test: Callable[[float, float], BoundElement | None]
    projections: tuple[Projection, ...] = ()


@dataclass(frozen=True)
class InvalidScene:
    """A candidate scene that was refused. `scene` is its number among the
    candidates this session has seen, starting at 1; `source` is the rendering
    mode that wrote it, or "supplied scene"."""

    scene: int
    source: str
    problems: tuple[Problem, ...]


@dataclass(frozen=True)
class ProjectedScene:
    """A candidate scene in which values were moved into their bounds."""

    scene: int
    source: str
    projections: tuple[Projection, ...]


@dataclass(frozen=True)
class ProjectionDistance:
    """How far projection moved the values of one kind, over the scenes of a
    report. Kinds are kept apart because a distance means something else in
    each: `unit` says what it is measured in. `largest` is the largest move
    and `by_more_than_one_hundredth` the number of values moved further than
    `NOTABLE_PROJECTION` of that unit."""

    kind: str
    unit: str
    values: int
    largest: float
    by_more_than_one_hundredth: int

    def to_json(self) -> dict[str, Any]:
        return {"kind": self.kind, "unit": self.unit, "values": self.values, "largest": self.largest, "by_more_than_one_hundredth": self.by_more_than_one_hundredth}

    def __str__(self) -> str:
        return f"{self.kind}, in {self.unit}: {self.values} moved, the largest by {self.largest:g}, {self.by_more_than_one_hundredth} by more than {NOTABLE_PROJECTION:g}"


def projection_distances(projections: Iterable[Projection]) -> tuple[ProjectionDistance, ...]:
    """These projections' distances, for each kind of value that was moved,
    in the order of `PROJECTION_KINDS`. Projection has no limit on distance,
    so this is where a value moved a long way shows."""
    moves: dict[str, list[float]] = {}
    for projection in projections:
        moves.setdefault(_projection_kind(projection.field), []).append(abs(projection.given - projection.used))
    return tuple(
        ProjectionDistance(kind, unit, len(moves[kind]), max(moves[kind]), sum(move > NOTABLE_PROJECTION for move in moves[kind]))
        for kind, unit in PROJECTION_KINDS
        if kind in moves
    )


def _projection_kind(field: str) -> str:
    """The kind of the value a projection names, as `core_ultra.scene.project`
    names it: `box.x`, `style.opacity`, `style.fill[1]`."""
    if field.startswith("box."):
        return "box"
    if field in ("style.border_width", "style.corner_radius", "style.elevation"):
        return "border width, corner radius or elevation"
    if field == "style.type_weight":
        return "type weight"
    return "colour channel or opacity"


@dataclass(frozen=True)
class NotAsked:
    """A state for which the scene model could not be asked for a scene: a
    value outside the vocabulary it was built with, or more bound elements
    than it has positions. No scene was written, so it is not among the
    scenes; `source` is the rendering mode that was asked for."""

    source: str
    problems: tuple[str, ...]


@dataclass(frozen=True)
class SessionReport:
    """What a scene session has seen so far."""

    scenes: int
    invalid_scenes: tuple[InvalidScene, ...]
    projected_scenes: tuple[ProjectedScene, ...]
    not_asked: tuple[NotAsked, ...] = ()

    @property
    def valid(self) -> int:
        return self.scenes - self.invalid

    @property
    def valid_as_written(self) -> int:
        """The scenes that were valid with no value projected."""
        touched = {entry.scene for entry in self.invalid_scenes} | {entry.scene for entry in self.projected_scenes}
        return self.scenes - len(touched)

    @property
    def invalid(self) -> int:
        return len(self.invalid_scenes)

    @property
    def invalid_by_code(self) -> Mapping[str, int]:
        """For each problem code, the number of scenes that had it."""
        return dict(Counter(code for entry in self.invalid_scenes for code in sorted({p.code for p in entry.problems})))

    @property
    def projections(self) -> int:
        """The number of values projected, over all scenes."""
        return sum(len(entry.projections) for entry in self.projected_scenes)

    @property
    def projections_by_field(self) -> Mapping[str, int]:
        return dict(Counter(p.field for entry in self.projected_scenes for p in entry.projections))

    @property
    def projection_distances(self) -> tuple[ProjectionDistance, ...]:
        """How far values were projected, for each kind that was."""
        return projection_distances(p for entry in self.projected_scenes for p in entry.projections)

    def summary(self) -> str:
        lines = [
            f"scenes: {self.scenes}",
            f"valid: {self.valid}",
            f"valid as written: {self.valid_as_written}",
            f"invalid: {self.invalid}",
            *[f"  {code}: {count}" for code, count in sorted(self.invalid_by_code.items())],
            f"scenes with projected values: {len(self.projected_scenes)}",
            f"values projected: {self.projections}",
            *[f"  {name}: {count}" for name, count in sorted(self.projections_by_field.items())],
        ]
        if self.projection_distances:
            lines.append("distance projected, for each kind of value:")
            lines.extend(f"  {entry}" for entry in self.projection_distances)
        if self.not_asked:
            lines.append(f"states the scene model could not be asked for: {len(self.not_asked)}")
        return "\n".join(lines)


class SceneSession:
    def __init__(self, layout: Any = None, checkpoint: Any = None, *, scene_writer: Any = None) -> None:
        """`layout` is the layout (`core_ultra.layout_family.load`) whose
        design conditions the session draws; without one, the default layout
        configuration's.

        `checkpoint` is the folder of the checkpoint whose scene model writes
        the scene in D, Neural Scene (`core_ultra.training.load_checkpoint`
        reads it, and refuses weights that are not the ones its manifest
        names). A session without one draws A, Reference only.

        `scene_writer` is a scene writer made elsewhere
        (`core_ultra.neural_scene.NeuralSceneWriter`), in the place of a
        checkpoint's: `evaluate` gives one whose scene model has random
        weights. A session takes a checkpoint or a scene writer, never both."""
        if checkpoint is not None and scene_writer is not None:
            raise ValueError("a scene session takes a checkpoint or a scene writer, not both")
        self._layout = layout
        self._writer: Any = scene_writer
        if checkpoint is not None:
            # Imported here so that a session without a scene model loads no PyTorch.
            from core_ultra import neural_scene

            self._writer = neural_scene.load(checkpoint)
        self._scenes = 0
        self._invalid: list[InvalidScene] = []
        self._projected: list[ProjectedScene] = []
        self._not_asked: list[NotAsked] = []

    @property
    def scene_writer(self) -> Any:
        """The scene writer of D, Neural Scene (`core_ultra.neural_scene`)
        read from this session's checkpoint, or None without one."""
        return self._writer

    @property
    def report(self) -> SessionReport:
        """The counts and the log so far. A report does not change after it is taken."""
        return SessionReport(self._scenes, tuple(self._invalid), tuple(self._projected), tuple(self._not_asked))

    def frame(
        self,
        state: ApplicationState,
        conditioning: Conditioning,
        mode: RenderingMode | str,
        *,
        scale: float = 1.0,
    ) -> Frame:
        """The frame for this state in a rendering mode."""
        mode = RenderingMode(mode)
        bound_elements = documents_adapter.describe(state)
        if mode is RenderingMode.A_REFERENCE:
            # Imported here so that no other rendering mode loads the teacher.
            from core_ultra import design, layout_family, reference_layout

            preset = design.load().preset(conditioning.visual_preset)
            layout = self._layout or layout_family.load()
            condition = layout.condition(conditioning.design_condition)
            candidate = reference_layout.write_scene(bound_elements, conditioning.viewport, preset, condition, layout.least_text_inset)
            return self._frame(bound_elements, conditioning, candidate, scale, mode.value, project=False)

        assert mode is RenderingMode.D_NEURAL_SCENE
        if self._writer is None:
            raise ModeUnavailable(f"{mode.value} needs a scene model; this scene session was given no checkpoint")
        # The conditioning names a visual preset and a design condition; the
        # scene model is told their token values and factor values. Neither
        # the reference layout engine nor the design source's module, which
        # holds how each element is styled, is loaded.
        from core_ultra import layout_family, neural_scene
        from core_ultra.scene_model import NotEncodable

        tokens = neural_scene.preset_tokens(conditioning.visual_preset)
        layout = self._layout or layout_family.load()
        condition = layout.condition(conditioning.design_condition)
        try:
            candidate = self._writer.write_scene(bound_elements, conditioning.viewport, condition.to_json(), tokens)
        except NotEncodable as refused:
            # No scene was written, so none is counted; the state is still one
            # this rendering mode could not draw, and the report says so.
            self._not_asked.append(NotAsked(mode.value, refused.problems))
            _log.warning("%s could not be asked for a scene: %s", mode.value, refused)
            raise
        return self._frame(bound_elements, conditioning, candidate, scale, mode.value, project=True)

    def frame_from_scene(
        self,
        state: ApplicationState,
        conditioning: Conditioning,
        candidate: Any,
        *,
        scale: float = 1.0,
        project: bool = False,
    ) -> Frame:
        """The frame for this state drawn from a scene written elsewhere.

        `candidate` is scene JSON data: a stored scene, a hand-written one, or
        a scene model's output. It is validated against this state exactly as a
        rendering mode's own scene is, and is never modified.

        With `project=True`, values outside their bounds are first moved onto
        them (`core_ultra.scene.project` says which), and each one is recorded
        on the frame and in the session's report.
        """
        bound_elements = documents_adapter.describe(state)
        return self._frame(bound_elements, conditioning, candidate, scale, SUPPLIED, project=project)

    def _frame(
        self,
        bound_elements: tuple[BoundElement, ...],
        conditioning: Conditioning,
        candidate: Any,
        scale: float,
        source: str,
        *,
        project: bool,
    ) -> Frame:
        self._scenes += 1
        number = self._scenes
        projections: tuple[Projection, ...] = ()
        if project:
            candidate, projections = scene_schema.project(candidate, conditioning.viewport)
            if projections:
                self._projected.append(ProjectedScene(number, source, projections))
                for projection in projections:
                    _log.info("scene %d (%s): %s", number, source, projection)
        try:
            scene = scene_schema.validate(candidate, bound_elements, conditioning.viewport)
        except SceneInvalid as refused:
            self._invalid.append(InvalidScene(number, source, refused.problems))
            _log.warning("scene %d (%s) is invalid and was not drawn: %s", number, source, refused)
            raise
        image = runtime_renderer.draw(scene, scale)
        image.setflags(write=False)
        return Frame(
            bound_elements=bound_elements,
            scene=scene,
            image=image,
            scale=scale,
            hit_test=lambda x, y: runtime_renderer.hit_test(scene, x, y),
            projections=projections,
        )
