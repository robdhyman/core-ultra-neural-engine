"""`renderer check`: is the training renderer's stage right, and what does it support?

A stage of the training renderer is used in training only after this passes.
The check draws the known scenes of a check configuration
(`configs/renderer/check-v5.json`) through `training_renderer.draw` and
nothing else of that module, and writes one record. The record says which
training renderer it checked: the stage, and the hash of the module's source
file (`training_renderer.source_sha256`). `render_loss.vouch` lets a render
loss be trained through the renderer only on a record of the file as it is.

Every scene, move and zero-gradient case names the primitive it is about. A
scene about one primitive draws that primitive alone: a border's scene has
no fill, a text's neither fill nor border, and a shadow's none of the three,
so that what is measured there, and what verifies that primitive's cells of
the support matrix, is that primitive's own drawing. A scene marked
`together` draws every primitive at once; it must pass, and verifies no cell.
The record holds:

- **Finite differences.** On the CPU in 64-bit floats, the gradient autograd
  gives for every number of every element is compared with a central finite
  difference, for two scalars of the image: the summed squared difference
  from a target image (the same scene with every number moved a little), and
  a sum of the image weighted by fixed pseudo-random weights. Neither has a
  kink of its own, so a disagreement is the renderer's. The render loss,
  which has one wherever a pixel equals its target, is checked by the moves.
  A shadow's three numbers are compared like any other, and so is the
  elevation that sets them, through `training_renderer.shadow_of`.
- **Apple GPU path.** In a process of its own, in 32-bit floats: the forward
  pass alone, compared with the CPU's image; then the backward pass, compared
  with the CPU's gradients. Operations PyTorch has not built for the Apple
  GPU, and any that fall back to the CPU, are profiled and listed.
- **Moves.** An element moved toward its target in steps: the render loss
  falls at every step, is zero on the target, and its gradient points along
  the move.
- **Zero gradients.** Cases whose gradient is rightly zero, each told apart
  from a disconnected computation: `gradient_state` says `zero` only when
  the number is part of the computation.
- **Agreement.** Each valid scene is drawn by the runtime renderer too, and
  both are compared with exact cover: the same compositing with each pixel's
  cover counted from sample points, by code that shares nothing with either
  renderer. Text is counted from the glyphs' outlines, which both renderers
  are given, placed by the runtime renderer's stated rule. A shadow is the
  one the runtime renderer states, its fall of alpha taken at every sample
  point. Differences are in levels of 255 over premultiplied RGBA, reported
  for each scene and summed up for each primitive.
- **Support matrix.** Each primitive: whether it is drawn, which attributes
  receive gradients, and whether each cell was verified by this run, in the
  scenes of that primitive. A drawn primitive with a cell not verified fails
  the check.
- **What the render loss cannot see.** The training renderer's own list,
  `NOT_SEEN`, for the report.

Nothing here is a tolerance on appearance. A difference between the two
renderers is measured and reported, never hidden by changing a target.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core_ultra import apple_gpu_path, doctor

KIND = "renderer-check"
SCHEMA_VERSION = 4  # 4 adds `training_renderer_sha256` and, under `shadow`, the elevation a shadow is full from (issue #51)
DEFAULT_CONFIG = Path("configs") / "renderer" / "check-v5.json"
DEFAULT_RECORDS_ROOT = Path("records")
CHECKS_DIR = Path("renderer")
RECTANGLE = "rounded rectangle with fill and opacity"
SHADOW = "shadow"
TOGETHER = "together"
# Every number of an element a gradient is taken in, and the tensor of an
# `Elements` that holds it.
ATTRIBUTES = (
    "x", "y", "width", "height", "corner_radius", "fill", "opacity", "border_colour", "border_width", "text_colour", "type_size",
    "shadow_colour", "shadow_offset", "shadow_blur",
)  # fmt: skip
_TENSORS = ("box", "fill", "corner_radius", "opacity", "border_colour", "border_width", "text_colour", "type_size", "shadow_colour", "shadow_offset", "shadow_blur")
_BOX = ("x", "y", "width", "height")
# A shadow's own three numbers. A scene gives an elevation, which sets them by
# `training_renderer.shadow_of`; a move, a zero-gradient case or a scene that
# leaves the viewport may give any of the three itself.
_SHADOW = ("shadow_colour", "shadow_offset", "shadow_blur")
# The scene's one value for a shadow. It is no tensor of an `Elements`: its
# gradient is taken through `training_renderer.shadow_of`.
ELEVATION = "elevation"
_CHORDS_TO_A_UNIT = 64
SCALARS = {
    "squared_difference_from_target": "the sum of (image - target image) squared over every channel of every pixel",
    "weighted_sum": "the sum of the image times fixed pseudo-random weights in -1 to 1",
}
THRESHOLD = 16
DEFINITIONS = {
    "finite_difference": "(f(v + step) - f(v - step)) / (2 step), one number at a time, on the CPU in 64-bit floats",
    "passes": "|autograd - other| <= absolute_tolerance + relative_tolerance * |other|, for every number of the attribute",
    "render_loss": "the mean of |image - target image| over every channel of every pixel, both drawn by the training renderer",
    "gradient_state": (
        "disconnected: the number is not part of the computation. zero: it is, and every part of its gradient is "
        "within zero_tolerance of zero. non-zero: otherwise."
    ),
    "levels": "differences between images are in levels of 255 over RGBA with colour premultiplied by alpha",
    "mean_absolute_difference": "mean of |a - b| over every channel of every pixel",
    "share_of_pixels_over_16": f"share of pixels in which some channel differs by more than {THRESHOLD} levels",
    "largest_difference": "largest |a - b| of any channel of any pixel",
    "exact_cover": (
        "each pixel's cover by each element's outline counted from exact_cover_samples sample points, no two in one "
        "column or row of the pixel; a border's cover is the points inside the outline and not inside the outline "
        "one border width in; a text's is the points inside its glyphs' outlines by the non-zero winding rule, the "
        "outlines being those typography.shape gives, each curve cut here into chords no further than "
        f"1/{_CHORDS_TO_A_UNIT} of a reference unit from it, and the lines placed by runtime_renderer.text_lines; a "
        "shadow's is not a count but a mean over the same sample points of the fall of alpha the runtime renderer "
        "states: with d the distance from the element's outline moved down by half its elevation e, the shadow's "
        "full alpha where d <= -e, zero where d >= e, a smoothstep between, its full alpha being "
        "runtime_renderer.SHADOW_ALPHA from an elevation of runtime_renderer.SHADOW_FULL_FROM up and that times "
        "e over runtime_renderer.SHADOW_FULL_FROM below it; then composited as both renderers composite; computed "
        "here with numpy"
    ),
    "primitive": (
        "what a scene, a move or a zero-gradient case is about. A scene about one primitive draws that primitive "
        f"alone. A scene marked {TOGETHER!r} draws every primitive; it must pass and verifies no cell"
    ),
    "verified": (
        "in the scenes of its primitive: drawn is verified when the Apple GPU path's image agrees with the CPU's and "
        "agreement with the runtime renderer was measured; an attribute is verified when its finite differences "
        "pass on the CPU, its gradient there is not zero everywhere, and its gradient on the Apple GPU path agrees "
        "with the CPU's"
    ),
    "elevation": (
        "the scene's one value for a shadow. Its gradient is taken through training_renderer.shadow_of, which gives "
        "the shadow's colour, offset and blur. A finite difference is taken only in an elevation above zero: at "
        "zero no shadow is drawn and the rule changes formula, so there the gradient must be exactly zero and "
        "nothing is differenced. Below one unit a shadow fades in, and the elevation's gradient is its alpha's too"
    ),
    "shadow_over_paint_or_under_opacity": (
        "a row of the agreement in whose scene some element with an elevation above zero has an opacity below 1, "
        "or casts its shadow over something painted before it. The runtime renderer's shadow is the one it states "
        "there as on nothing, to within about 3 levels of 255; these rows are summed up apart because they are "
        "where it would show if that stopped being so. A shadow's reach is taken as its element's box moved down by half the elevation "
        "and grown by the elevation on every side; what is painted before it is every earlier shadow's reach and "
        "the box of every earlier element with a fill, a border or a text, and an opacity above zero"
    ),
}

Progress = Callable[[str], None]
_STYLE_DEFAULTS = {
    "text_colour": [0, 0, 0, 1],
    "border_colour": [0, 0, 0, 0],
    "border_width": 0,
    "elevation": 0,
    "type_size": 15,
    "type_weight": 400,
}
_ELEMENT_KEYS = {"box", "fill", "corner_radius", "opacity"}
# What an element of a configuration has when it does not say: no border, no
# text and no elevation. With a `text` it is a bound element of that `role`.
_DEFAULTS = {"border_colour": [0, 0, 0, 0], "border_width": 0, "text_colour": [0, 0, 0, 1], "type_size": 15, "type_weight": 400, "text": "", "role": "label", "elevation": 0}
_CASE_TIMEOUT_SECONDS = 600


class ConfigError(ValueError):
    """The check configuration cannot be used."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = tuple(problems)
        super().__init__("; ".join(self.problems))


# --- configuration -----------------------------------------------------------


def load_config(path: str | Path) -> dict[str, Any]:
    """Read a check configuration. Raises `ConfigError` listing every problem."""
    from core_ultra import training_renderer

    try:
        config = json.loads(Path(path).read_text())
    except OSError as error:
        raise ConfigError([f"{path} cannot be read: {error.strerror or error}"]) from None
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ConfigError([f"{path} is not JSON: {error}"]) from None
    if not isinstance(config, dict):
        raise ConfigError([f"{path} is not a JSON object"])

    problems: list[str] = []
    for key in ("name", "version", "stage", "seed", "scales", "finite_differences", "apple_gpu_path", "zero_tolerance", "exact_cover_samples", "scenes"):
        if key not in config:
            problems.append(f"{key} is missing")
    if problems:
        raise ConfigError(problems)
    if config["stage"] != training_renderer.STAGE:
        problems.append(f"stage is {config['stage']!r}; the training renderer is at stage {training_renderer.STAGE}")
    if not (isinstance(config["scales"], list) and config["scales"] and all(_positive(scale) for scale in config["scales"])):
        problems.append("scales is not a list of numbers above zero")
    for group, keys in (
        ("finite_differences", ("step", "absolute_tolerance", "relative_tolerance")),
        ("apple_gpu_path", ("image_tolerance", "gradient_absolute_tolerance", "gradient_relative_tolerance")),
    ):
        if not (isinstance(config[group], dict) and all(_positive(config[group].get(key)) for key in keys)):
            problems.append(f"{group} does not give {', '.join(keys)} as numbers above zero")
    if not _positive(config["zero_tolerance"]):
        problems.append("zero_tolerance is not a number above zero")
    if not (isinstance(config["exact_cover_samples"], int) and 64 <= config["exact_cover_samples"] <= 4096):
        problems.append("exact_cover_samples is not a whole number from 64 to 4096")

    names: set[str] = set()
    scenes = config["scenes"] if isinstance(config["scenes"], list) else []
    if not scenes:
        problems.append("scenes is not a list of at least one scene")
    for index, entry in enumerate(scenes):
        label = f"scene {entry.get('name', index)!r}" if isinstance(entry, dict) else f"scene {index}"
        if not (isinstance(entry, dict) and isinstance(entry.get("name"), str) and _viewport(entry.get("viewport"))):
            problems.append(f"{label} does not give a name and a viewport of two numbers above zero")
            continue
        if entry["name"] in names:
            problems.append(f"{label} is named twice")
        names.add(entry["name"])
        found = _primitive_problems(entry, scene=True) + _element_problems(entry.get("elements"))
        if not found and not entry.get("leaves_viewport") and any(name in item for item in entry["elements"] for name in _SHADOW):
            found.append("an element gives a shadow's own numbers; a valid scene gives an elevation, and only a scene that leaves_viewport is drawn from more")
        problems += [f"{label}: {problem}" for problem in found]
        if not found:
            problems += [f"{label}: {problem}" for problem in _alone_problems(entry)]
        if not problems and not entry.get("leaves_viewport"):
            from core_ultra.scene import SceneInvalid

            try:
                _scene_of(entry)
            except SceneInvalid as refused:
                problems += [f"{label}: {problem}" for problem in refused.problems]
    if scenes and not problems and all(entry.get("on_kinks") for entry in scenes):
        problems.append("every scene is on_kinks, so no finite difference would be taken")

    for index, entry in enumerate(config.get("moves", [])):
        label = f"move {entry.get('name', index)!r}" if isinstance(entry, dict) else f"move {index}"
        if not (isinstance(entry, dict) and isinstance(entry.get("name"), str) and _viewport(entry.get("viewport"))):
            problems.append(f"{label} does not give a name and a viewport")
            continue
        if not (isinstance(entry.get("steps"), int) and entry["steps"] >= 2):
            problems.append(f"{label}: steps is not a whole number of at least 2")
        ends = [entry.get("from"), entry.get("to")] + ([entry["backdrop"]] if "backdrop" in entry else [])
        found = _primitive_problems(entry) + _element_problems(ends)
        if not found and any(_with_defaults(entry["from"])[name] != _with_defaults(entry["to"])[name] for name in ("text", "role", "type_weight")):
            found.append("from and to do not have the same text, role and type_weight; they are supplied and do not move")
        problems += [f"{label}: {problem}" for problem in found]
    for index, entry in enumerate(config.get("zero_gradients", [])):
        label = f"zero gradient {entry.get('name', index)!r}" if isinstance(entry, dict) else f"zero gradient {index}"
        if not (isinstance(entry, dict) and isinstance(entry.get("name"), str) and _viewport(entry.get("viewport"))):
            problems.append(f"{label} does not give a name and a viewport")
            continue
        found = _primitive_problems(entry) + _element_problems(entry.get("elements")) + _element_problems(entry.get("target"))
        problems += [f"{label}: {problem}" for problem in found]
        if found:
            continue
        if len(entry["elements"]) != len(entry["target"]):
            problems.append(f"{label}: elements and target are not the same number of elements")
        if any(_with_defaults(ours)[name] != _with_defaults(theirs)[name] for ours, theirs in zip(entry["elements"], entry["target"]) for name in ("text", "role", "type_weight")):
            problems.append(f"{label}: elements and target do not have the same texts, roles and type weights")
        if not (isinstance(entry.get("element"), int) and 0 <= entry["element"] < len(entry["elements"])):
            problems.append(f"{label}: element is not the index of one of its elements")
        stated = list(entry.get("zero", [])) + list(entry.get("non_zero", []))
        wanted = attributes_of(_primitive(entry))
        if sorted(stated) != sorted(wanted):
            problems.append(f"{label}: zero and non_zero together do not name each of {', '.join(wanted)} once")
    if problems:
        raise ConfigError(problems)
    return config


def _positive(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def _viewport(value: Any) -> bool:
    return isinstance(value, list) and len(value) == 2 and all(_positive(side) for side in value)


def drawn_primitives() -> tuple[str, ...]:
    """The primitives the training renderer draws at this stage."""
    from core_ultra import training_renderer

    return tuple(str(row["primitive"]) for row in training_renderer.SUPPORT if row["drawn"])


def attributes_of(primitive: str) -> tuple[str, ...]:
    """The attributes gradients reach through a primitive, in the order of
    `ATTRIBUTES`; every one of them for the scenes that draw everything."""
    from core_ultra import training_renderer

    if primitive == TOGETHER:
        return ATTRIBUTES
    (row,) = (row for row in training_renderer.SUPPORT if row["primitive"] == primitive)
    return tuple(attribute for attribute in ATTRIBUTES if attribute in row["gradients"])


def _primitive(entry: dict[str, Any]) -> str:
    return entry.get("primitive", RECTANGLE)


def _scene_attributes(entry: dict[str, Any]) -> tuple[str, ...]:
    """The attributes a scene's gradients are compared in: its primitive's,
    and for a scene that draws several at once those of the primitives its
    elements have, so that a number nothing is drawn from is not compared."""
    if _primitive(entry) != TOGETHER:
        return attributes_of(_primitive(entry))
    items = [_with_defaults(item) for item in entry["elements"]]
    drawn = [RECTANGLE] + ["border"] * any(item["border_width"] != 0 for item in items) + ["text"] * any(item["text"] for item in items) + [SHADOW] * any(map(_has_shadow, items))
    return tuple(attribute for attribute in ATTRIBUTES if any(attribute in attributes_of(primitive) for primitive in drawn))


def _has_shadow(item: dict[str, Any]) -> bool:
    """Whether an element of a configuration casts a shadow or gives one's numbers."""
    return _with_defaults(item)["elevation"] != 0 or any(name in item for name in _SHADOW)


def _shadow_of(item: dict[str, Any]) -> dict[str, Any]:
    """An element's shadow as lists: what its elevation casts by the training
    renderer's own rule, with any of the three numbers the element gives itself."""
    import torch

    from core_ultra import training_renderer

    cast = training_renderer.shadow_of(torch.tensor(_with_defaults(item)["elevation"], dtype=torch.float64))
    return {name: item[name] if name in item else cast[name].tolist() for name in _SHADOW}


def _primitive_problems(entry: dict[str, Any], scene: bool = False) -> list[str]:
    allowed = drawn_primitives() + ((TOGETHER,) if scene else ())
    if _primitive(entry) not in allowed:
        return [f"primitive is {_primitive(entry)!r}; it is one of {', '.join(repr(name) for name in allowed)}"]
    return []


def _alone_problems(entry: dict[str, Any]) -> list[str]:
    """Why a scene about one primitive does not draw that primitive alone."""
    primitive = _primitive(entry)
    if primitive == TOGETHER:
        return []
    problems = []
    for index, item in enumerate(entry["elements"]):
        label = f"element {item.get('id', index)!r}"
        item = _with_defaults(item)
        if primitive != "border" and item["border_width"] != 0:
            problems.append(f"{label} has a border in a scene about the {primitive}")
        if primitive != "text" and item["text"]:
            problems.append(f"{label} has text in a scene about the {primitive}")
        if primitive != SHADOW and _has_shadow(item):
            problems.append(f"{label} has a shadow in a scene about the {primitive}")
        if primitive != RECTANGLE and item["fill"][3] != 0:
            problems.append(f"{label} has a fill in a scene about the {primitive} alone; its fill's alpha is 0 there")
    return problems


def _with_defaults(item: dict[str, Any]) -> dict[str, Any]:
    return {**_DEFAULTS, **item}


def _element_problems(items: Any) -> list[str]:
    if not (isinstance(items, list) and items):
        return ["its elements are not a list of at least one element"]
    problems = []
    for index, item in enumerate(items):
        label = f"element {item.get('id', index)!r}" if isinstance(item, dict) else f"element {index}"
        numbers = lambda value, count: isinstance(value, list) and len(value) == count and all(_finite(part) for part in value)  # noqa: E731
        if not (
            isinstance(item, dict)
            and _ELEMENT_KEYS <= set(item)
            and numbers(item["box"], 4)
            and numbers(item["fill"], 4)
            and _finite(item["corner_radius"])
            and _finite(item["opacity"])
        ):
            problems.append(f"{label} does not give box and fill as four numbers each, corner_radius and opacity")
            continue
        item = _with_defaults(item)
        if not (numbers(item["border_colour"], 4) and _finite(item["border_width"])):
            problems.append(f"{label} does not give border_colour as four numbers and border_width as one")
        if not (numbers(item["text_colour"], 4) and _positive(item["type_size"]) and _finite(item["type_weight"]) and 100 <= item["type_weight"] <= 900):
            problems.append(f"{label} does not give text_colour as four numbers, type_size as a number above zero and type_weight as one from 100 to 900")
        if not (isinstance(item["text"], str) and isinstance(item["role"], str)):
            problems.append(f"{label} does not give text and role as strings")
        if not (_finite(item["elevation"]) and item["elevation"] >= 0):
            problems.append(f"{label} does not give elevation as a number of zero or more")
        if not (numbers(item.get("shadow_colour", [0, 0, 0, 0]), 4) and numbers(item.get("shadow_offset", [0, 0]), 2) and _finite(item.get("shadow_blur", 0))):
            problems.append(f"{label} does not give shadow_colour as four numbers, shadow_offset as two and shadow_blur as one")
    return problems


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _scene_of(entry: dict[str, Any]) -> Any:
    """A configuration's scene as a validated `Scene`: an element with text
    is a bound element that the check itself supplies, the rest are structural."""
    from core_ultra import scene as scene_schema
    from core_ultra.documents_adapter import BoundElement

    width, height = entry["viewport"]
    supplied, elements = [], []
    for index, item in enumerate(map(_with_defaults, entry["elements"])):
        name = item.get("id", f"e{index}")
        element = {
            "id": name,
            "type": item.get("type", "surface" if item.get("parent") is None else "panel"),
            "parent": item.get("parent"),
            "box": dict(zip(scene_schema.BOX_FIELDS, item["box"])),
            "style": {**_STYLE_DEFAULTS, **{style: item[style] for style in scene_schema.STYLE_FIELDS if style in item}},
        }
        if item["text"]:
            supplied.append(BoundElement(f"check:{name}", item["role"], item["text"], None, "default", ()))
            element.update({"type": scene_schema.BOUND_TYPE, "bound": supplied[-1].to_json()})
        elements.append(element)
    candidate = {"kind": "scene", "schema_version": scene_schema.SCHEMA_VERSION, "viewport": {"width": width, "height": height}, "elements": elements}
    return scene_schema.validate(candidate, supplied, (width, height))


# --- drawing the configuration's scenes ---------------------------------------


def _listed(items: Sequence[dict[str, Any]], dtype: Any, device: Any = "cpu") -> Any:
    """Elements in the order they are listed."""
    import torch

    from core_ultra.training_renderer import Elements

    def tensor(rows: list) -> Any:
        return torch.tensor(rows, dtype=dtype, device=device)

    items = [{**_with_defaults(item), **_shadow_of(item)} for item in items]
    return Elements(**{name: tensor([item[name] for item in items]) for name in _TENSORS}, text=_texts(items, dtype, device))


def _texts(items: Sequence[dict[str, Any]], dtype: Any, device: Any = "cpu") -> tuple[Any, ...]:
    """Each element's text as the training renderer's mask, or None without one."""
    from core_ultra import training_renderer

    return tuple(
        training_renderer.text_of(item["text"], item["role"], item["type_weight"], dtype, device) if item["text"] else None
        for item in map(_with_defaults, items)
    )


def _placed(elements: Any, dtype: Any, device: Any) -> Any:
    """The elements, their texts' masks included, as this dtype on this device."""
    import dataclasses

    import torch

    def moved(value: Any) -> Any:
        # The dtype first: the Apple GPU holds no 64-bit floats.
        return value.to(dtype).to(device) if isinstance(value, torch.Tensor) else value

    texts = tuple(text if text is None else dataclasses.replace(text, **{name: moved(getattr(text, name)) for name in ("mask", "origin", "advance", "line_height", "placement")}) for text in elements.text)
    return dataclasses.replace(elements, **{name: moved(tensor) for name, tensor in zip(_TENSORS, _fields(elements))}, text=texts)


def _elements_of(entry: dict[str, Any], dtype: Any, device: Any = "cpu") -> Any:
    """A scene's elements in drawing order: from the validated scene's tree,
    or as listed for a scene that leaves the viewport and so cannot be one."""
    from core_ultra import training_renderer

    if entry.get("leaves_viewport"):
        return _listed(entry["elements"], dtype, device)
    return training_renderer.elements_of(_scene_of(entry), dtype, device)


def _target_of(elements: Any, seed: int, primitive: str, shadows: bool) -> Any:
    """The same elements with every number moved a little, by a fixed seed.

    Only what the scene's primitive draws is moved, and the numbers of the
    rounded rectangle are drawn from the seed first, a border's and a text's
    after them and a shadow's last, and those only where the scene has a
    shadow (`shadows`): a scene has the target it had before there were
    other primitives.
    """
    import dataclasses

    import torch

    generator = torch.Generator().manual_seed(seed)

    def moved(tensor: Any, by: float) -> Any:
        return tensor + (torch.rand(tensor.shape, generator=generator, dtype=torch.float64) * 2 - 1) * by

    box = moved(elements.box, 1.5)
    box = torch.cat([box[..., :2], box[..., 2:].clamp(min=0.25)], dim=-1)
    half = box[..., 2:].min(dim=-1).values / 2
    target = dataclasses.replace(
        elements,
        box=box,
        fill=moved(elements.fill, 0.15).clamp(0.02, 0.98),
        corner_radius=torch.minimum(moved(elements.corner_radius, 0.3).clamp(min=0.05), half * 0.95),
        opacity=moved(elements.opacity, 0.15).clamp(0.02, 0.98),
    )
    if "border_width" in attributes_of(primitive):
        target = dataclasses.replace(
            target,
            border_colour=moved(elements.border_colour, 0.15).clamp(0.02, 0.98),
            border_width=torch.minimum(moved(elements.border_width, 0.3).clamp(min=0.05), half * 0.9),
        )
    if "type_size" in attributes_of(primitive):
        target = dataclasses.replace(
            target,
            text_colour=moved(elements.text_colour, 0.15).clamp(0.02, 0.98),
            type_size=moved(elements.type_size, 0.6).clamp(min=4.0),
        )
    if shadows:
        target = dataclasses.replace(
            target,
            shadow_colour=moved(elements.shadow_colour, 0.15).clamp(0.02, 0.98),
            shadow_offset=moved(elements.shadow_offset, 0.8),
            shadow_blur=moved(elements.shadow_blur, 0.6).clamp(min=0.3),
        )
    return target


def _elevations(entry: dict[str, Any]) -> list[float] | None:
    """Each element's elevation in drawing order, where the scene's shadows
    are what its elevations cast. None for a scene without a shadow, and for
    one that gives a shadow's numbers itself: there the elevation is not
    what is drawn."""
    if _primitive(entry) not in (SHADOW, TOGETHER) or not any(map(_has_shadow, entry["elements"])):
        return None
    if entry.get("leaves_viewport"):
        return None if any(name in item for item in entry["elements"] for name in _SHADOW) else [_with_defaults(item)["elevation"] for item in entry["elements"]]
    return [element.style.elevation for element in _scene_of(entry).elements]


def _weights(shape: Sequence[int], seed: int) -> Any:
    import torch

    return torch.rand(tuple(shape), generator=torch.Generator().manual_seed(seed + 1), dtype=torch.float64) * 2 - 1


def _fields(elements: Any) -> list[Any]:
    """The tensors of an `Elements`, in the order of `_TENSORS`."""
    return [getattr(elements, name) for name in _TENSORS]


def _leaves(elements: Any) -> list[Any]:
    return [tensor.detach().clone().requires_grad_(True) for tensor in _fields(elements)]


def _by_attribute(tensors: Sequence[Any]) -> dict[str, Any]:
    """Tensors in the order of `_TENSORS`, split by attribute."""
    named = dict(zip(_TENSORS, tensors))
    box = named.pop("box")
    return {**{name: box[..., part] for part, name in enumerate(_BOX)}, **named}


def _tensor_of(attribute: str) -> int:
    """Where, in the order of `_TENSORS`, the tensor that holds an attribute is."""
    return _TENSORS.index("box" if attribute in _BOX else attribute)


class _Scalars:
    """The two scalars of one scene at one scale, on one device and dtype."""

    def __init__(self, entry: dict[str, Any], scale: float, seed: int, dtype: Any, device: Any = "cpu") -> None:
        import dataclasses

        import torch

        from core_ultra import training_renderer

        self._draw, self._with = training_renderer.draw, dataclasses.replace
        self.viewport, self.scale = tuple(entry["viewport"]), scale
        exact = _elements_of(entry, torch.float64)
        self.elements = _placed(exact, dtype, device)
        with torch.no_grad():
            self.target_image = self._draw(_placed(_target_of(exact, seed, _primitive(entry), "shadow_blur" in _scene_attributes(entry)), dtype, device), self.viewport, scale)
        self.weights = _weights(self.target_image.shape, seed).to(dtype).to(device)

    def image(self, tensors: Sequence[Any]) -> Any:
        """The scene drawn with these tensors, in the order of `_TENSORS`, for its numbers."""
        return self._draw(self._with(self.elements, **dict(zip(_TENSORS, tensors))), self.viewport, self.scale)

    def value(self, name: str, tensors: Sequence[Any]) -> Any:
        return self.of_image(name, self.image(tensors))

    def of_image(self, name: str, image: Any) -> Any:
        if name == "squared_difference_from_target":
            return ((image - self.target_image) ** 2).sum()
        return (image * self.weights).sum()

    def lifted(self, name: str, elevation: Any) -> Any:
        """The scalar with every element's shadow cast by `elevation`, through
        the training renderer's own rule, and its other numbers as they are."""
        from core_ultra import training_renderer

        return self.of_image(name, self._draw(self._with(self.elements, **training_renderer.shadow_of(elevation)), self.viewport, self.scale))


# --- finite differences ---------------------------------------------------------


def _finite_differences(entry: dict[str, Any], scale: float, config: dict[str, Any]) -> list[dict[str, Any]]:
    import torch

    step = config["finite_differences"]["step"]
    absolute, relative = config["finite_differences"]["absolute_tolerance"], config["finite_differences"]["relative_tolerance"]
    scalars = _Scalars(entry, scale, config["seed"], torch.float64)
    attributes = _scene_attributes(entry)
    wanted = {_tensor_of(attribute) for attribute in attributes}
    rows = []
    for name in SCALARS:
        leaves = _leaves(scalars.elements)
        analytic = torch.autograd.grad(scalars.value(name, leaves), leaves, allow_unused=True)
        analytic = [torch.zeros_like(leaf) if found is None else found for leaf, found in zip(leaves, analytic)]
        numeric = []
        with torch.no_grad():
            for position, leaf in enumerate(leaves):
                values = leaf.detach().clone()
                found = torch.zeros_like(values)
                # Differences are taken only in the numbers the scene's primitive is about.
                for index in range(values.numel() if position in wanted else 0):
                    ends = []
                    for sign in (1, -1):
                        nudged = values.clone()
                        nudged.view(-1)[index] += sign * step
                        ends.append(scalars.value(name, [*leaves[:position], nudged, *leaves[position + 1 :]]))
                    found.view(-1)[index] = (ends[0] - ends[1]) / (2 * step)
                numeric.append(found)
        ours, theirs = _by_attribute(analytic), _by_attribute(numeric)
        for attribute in attributes:
            error = (ours[attribute] - theirs[attribute]).abs()
            rows.append(
                {
                    "scene": entry["name"],
                    "primitive": _primitive(entry),
                    "scale": scale,
                    "scalar": name,
                    "attribute": attribute,
                    "numbers": int(error.numel()),
                    "largest_gradient": float(theirs[attribute].abs().max()),
                    "largest_error": float(error.max()),
                    "passed": bool((error <= absolute + relative * theirs[attribute].abs()).all()),
                }
            )
        heights = _elevations(entry)
        if heights is None:
            continue
        # The elevation, through the rule that makes it a shadow. A difference
        # is taken only above zero: at zero the rule changes formula.
        elevation = torch.tensor(heights, dtype=torch.float64, requires_grad=True)
        (ours,) = torch.autograd.grad(scalars.lifted(name, elevation), elevation)
        theirs = torch.zeros_like(ours)
        with torch.no_grad():
            for index, height in enumerate(heights):
                if height > 0:
                    ends = []
                    for sign in (1, -1):
                        nudged = elevation.detach().clone()
                        nudged[index] += sign * step
                        ends.append(scalars.lifted(name, nudged))
                    theirs[index] = (ends[0] - ends[1]) / (2 * step)
        error = (ours - theirs).abs()
        rows.append(
            {
                "scene": entry["name"],
                "primitive": _primitive(entry),
                "scale": scale,
                "scalar": name,
                "attribute": ELEVATION,
                "numbers": int(error.numel()),
                "numbers_at_zero": sum(1 for height in heights if height <= 0),
                "largest_gradient": float(theirs.abs().max()),
                "largest_error": float(error.max()),
                # Within the tolerances above zero, and exactly zero at zero.
                "passed": bool((error <= absolute + relative * theirs.abs()).all()) and all(float(ours[index]) == 0.0 for index, height in enumerate(heights) if height <= 0),
            }
        )
    return rows


# --- the Apple GPU path -----------------------------------------------------------


def apple_gpu_case(case: dict[str, Any]) -> dict[str, Any]:
    """Run inside a process of its own (`core_ultra.renderer_case`): every scene
    drawn on the Apple GPU path in 32-bit floats, forward alone and then
    backward, each compared with the CPU in 64-bit floats."""
    import warnings

    import torch

    config = case["config"]
    tolerances = config["apple_gpu_path"]
    forward, backward = [], []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for entry in config["scenes"]:
            for scale in config["scales"]:
                on_cpu = _Scalars(entry, scale, config["seed"], torch.float64)
                on_gpu = _Scalars(entry, scale, config["seed"], torch.float32, "mps")

                with torch.no_grad():
                    image = on_gpu.image(_fields(on_gpu.elements))
                    expected = on_cpu.image(_fields(on_cpu.elements))
                torch.mps.synchronize()
                apart = float((image.cpu().double() - expected).abs().max())
                forward.append(
                    {
                        "scene": entry["name"],
                        "primitive": _primitive(entry),
                        "scale": scale,
                        "pixels": [int(image.shape[1]), int(image.shape[0])],
                        "largest_difference": apart,
                        "passed": apart <= tolerances["image_tolerance"],
                    }
                )

                # A value 32-bit floats round across a kink has a different,
                # equally right, one-sided gradient; those scenes are forward only.
                if entry.get("on_kinks"):
                    continue
                for name in SCALARS:
                    leaves = _leaves(on_gpu.elements)
                    found = torch.autograd.grad(on_gpu.value(name, leaves), leaves, allow_unused=True)
                    torch.mps.synchronize()
                    ours = _by_attribute([torch.zeros_like(leaf).cpu().double() if tensor is None else tensor.cpu().double() for leaf, tensor in zip(leaves, found)])
                    leaves = _leaves(on_cpu.elements)
                    wanted = torch.autograd.grad(on_cpu.value(name, leaves), leaves, allow_unused=True)
                    theirs = _by_attribute([torch.zeros_like(leaf) if tensor is None else tensor for leaf, tensor in zip(leaves, wanted)])
                    for attribute in _scene_attributes(entry):
                        error = (ours[attribute] - theirs[attribute]).abs()
                        allowed = tolerances["gradient_absolute_tolerance"] + tolerances["gradient_relative_tolerance"] * theirs[attribute].abs()
                        backward.append(
                            {
                                "scene": entry["name"],
                                "primitive": _primitive(entry),
                                "scale": scale,
                                "scalar": name,
                                "attribute": attribute,
                                "numbers": int(error.numel()),
                                "largest_gradient": float(theirs[attribute].abs().max()),
                                "largest_error": float(error.max()),
                                "passed": bool((error <= allowed).all()),
                            }
                        )
                    heights = _elevations(entry)
                    if heights is None:
                        continue
                    elevation = torch.tensor(heights, dtype=torch.float32, device="mps", requires_grad=True)
                    (found,) = torch.autograd.grad(on_gpu.lifted(name, elevation), elevation)
                    torch.mps.synchronize()
                    elevation = torch.tensor(heights, dtype=torch.float64, requires_grad=True)
                    (wanted,) = torch.autograd.grad(on_cpu.lifted(name, elevation), elevation)
                    error = (found.cpu().double() - wanted).abs()
                    allowed = tolerances["gradient_absolute_tolerance"] + tolerances["gradient_relative_tolerance"] * wanted.abs()
                    backward.append(
                        {
                            "scene": entry["name"],
                            "primitive": _primitive(entry),
                            "scale": scale,
                            "scalar": name,
                            "attribute": ELEVATION,
                            "numbers": int(error.numel()),
                            "largest_gradient": float(wanted.abs().max()),
                            "largest_error": float(error.max()),
                            "passed": bool((error <= allowed).all()),
                        }
                    )
    messages = [str(warning.message).splitlines()[0] for warning in caught]
    return {
        "ok": True,
        "torch": torch.__version__,
        "forward": forward,
        "backward": backward,
        "cpu_fallback_operations": sorted({match.group(1) for message in messages if (match := apple_gpu_path.FALLBACK_WARNING.search(message))}),
    }


def _apple_gpu_path(config: dict[str, Any], say: Progress) -> dict[str, Any]:
    import torch

    section: dict[str, Any] = {
        "dtype": "float32",
        "compared_with": "the CPU in 64-bit floats",
        "tolerances": config["apple_gpu_path"],
        "available": bool(torch.backends.mps.is_available()),
    }
    if not section["available"]:
        section.update({"passed": False, "statement": "PyTorch reports no usable Apple GPU, so nothing was run on it and no cell is verified there."})
        return section

    say("Apple GPU path: forward and backward, CPU fallback not allowed")
    plain, _ = _run_child(config)
    unsupported: list[str] = []
    if not plain["ok"]:
        match = apple_gpu_path.UNIMPLEMENTED.search(plain["error"]["message"])
        if plain["error"]["type"] == "NotImplementedError" and match:
            unsupported.append(match.group(1))
    # The fallback is allowed here so that every unsupported operation is
    # named in one run, with PyTorch's profiler of the Apple GPU path logging.
    say("Apple GPU path: again with the CPU fallback allowed and PyTorch's profiler logging")
    audited, stderr = _run_child(config, fallback=True, profile=True)
    profile = apple_gpu_path.profiled(stderr)
    used = plain if plain["ok"] else audited
    fallbacks = sorted(set(audited.get("cpu_fallback_operations", [])) | set(profile["profiler_fallback_operations"]) | set(unsupported))
    section.update(
        {
            "ran_without_cpu_fallback": plain["ok"],
            "error": plain.get("error"),
            "unsupported_operations": unsupported,
            "cpu_fallback_operations": fallbacks,
            "profile": {"ok": audited["ok"], "error": audited.get("error"), **profile},
            "forward": used.get("forward", []),
            "backward": used.get("backward", []),
        }
    )
    section["forward_passed"] = bool(section["forward"]) and all(row["passed"] for row in section["forward"])
    section["backward_passed"] = bool(section["backward"]) and all(row["passed"] for row in section["backward"])
    section["passed"] = section["forward_passed"] and section["backward_passed"]
    if not used["ok"]:
        section["statement"] = "The scenes could not be drawn on the Apple GPU path, with or without the CPU fallback."
    elif fallbacks:
        section["statement"] = "Operations fell back to the CPU: " + ", ".join(fallbacks) + "."
    elif not profile["profiler_output_seen"]:
        section["statement"] = "Forward and backward ran without the CPU fallback. PyTorch's profiler printed nothing, so its count of fallbacks is unknown."
    else:
        section["statement"] = "Forward and backward ran on the Apple GPU path with no unsupported operation and no CPU fallback."
    return section


def _run_child(config: dict[str, Any], fallback: bool = False, profile: bool = False) -> tuple[dict[str, Any], str]:
    with tempfile.TemporaryDirectory() as folder:
        result_path = Path(folder) / "result.json"
        try:
            completed = subprocess.run(
                [sys.executable, "-m", "core_ultra.renderer_case", str(result_path)],
                input=json.dumps({"config": config}),
                capture_output=True,
                text=True,
                env=apple_gpu_path.environment(fallback, profile),
                timeout=_CASE_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": {"type": "Timeout", "message": f"no result after {_CASE_TIMEOUT_SECONDS} seconds"}}, ""
        if not result_path.exists():
            last_line = (completed.stderr.strip().splitlines() or [""])[-1].replace(str(Path.home()), "~")
            message = f"exit status {completed.returncode}: {last_line}".rstrip(": ")
            return {"ok": False, "error": {"type": "ProcessDied", "message": message}}, completed.stderr
        return json.loads(result_path.read_text()), completed.stderr


# --- moves and zero gradients -------------------------------------------------------


def gradient_state(scalar: Any, number: Any, zero_tolerance: float) -> str:
    """Whether `scalar` has a gradient in `number`: `non-zero`, `zero`, or
    `disconnected` when `number` is no part of the computation of `scalar`.

    A gradient that is rightly zero and a computation that never used the
    number both look like "nothing to learn from"; only the first is sound.
    """
    import torch

    if not scalar.requires_grad:
        return "disconnected"
    (found,) = torch.autograd.grad(scalar, number, allow_unused=True, retain_graph=True)
    if found is None:
        return "disconnected"
    return "zero" if float(found.abs().max()) <= zero_tolerance else "non-zero"


def _numbers_of(item: dict[str, Any]) -> dict[str, Any]:
    """One element's attributes, each a tensor of its own that takes a gradient."""
    import torch

    def leaf(value: Any) -> Any:
        return torch.tensor(value, dtype=torch.float64, requires_grad=True)

    item = {**_with_defaults(item), **_shadow_of(item)}
    return {**{name: leaf(value) for name, value in zip(_BOX, item["box"])}, **{name: leaf(item[name]) for name in ATTRIBUTES if name not in _BOX}}


def _assembled(elements: Sequence[dict[str, Any]], texts: Sequence[Any]) -> Any:
    """Elements from per-attribute tensors, in the order given, with the text of each."""
    import torch

    from core_ultra.training_renderer import Elements

    return Elements(
        box=torch.stack([torch.stack([numbers[name] for name in _BOX]) for numbers in elements]),
        **{name: torch.stack([numbers[name] for numbers in elements]) for name in _TENSORS if name != "box"},
        text=tuple(texts),
    )


def _render_loss(elements: Any, target_image: Any, viewport: tuple[float, float], scale: float) -> Any:
    from core_ultra import training_renderer

    return (training_renderer.draw(elements, viewport, scale) - target_image).abs().mean()


def _move(entry: dict[str, Any], scale: float) -> dict[str, Any]:
    import torch

    from core_ultra import training_renderer

    viewport = tuple(entry["viewport"])
    behind = [entry["backdrop"]] if "backdrop" in entry else []
    # The text is supplied and does not move: it is the start's at every step.
    texts = _texts([*behind, entry["from"]], torch.float64)
    start, end = _numbers_of(entry["from"]), _numbers_of(entry["to"])
    with torch.no_grad():
        target_image = training_renderer.draw(_listed([*behind, entry["to"]], torch.float64), viewport, scale)
    losses, slopes = [], []
    for index in range(entry["steps"] + 1):
        along = index / entry["steps"]
        # Written so that the last step is the target's own numbers, exactly.
        here = {name: (start[name] * (1 - along) + end[name] * along).detach().requires_grad_(True) for name in ATTRIBUTES}
        loss = _render_loss(_assembled([*(_numbers_of(item) for item in behind), here], texts), target_image, viewport, scale)
        losses.append(loss.item())
        if index < entry["steps"]:
            found = torch.autograd.grad(loss, [here[name] for name in ATTRIBUTES], allow_unused=True)
            slopes.append(
                float(sum(((gradient * (end[name] - start[name]).detach()).sum() for name, gradient in zip(ATTRIBUTES, found) if gradient is not None), torch.zeros((), dtype=torch.float64)))
            )
    falls = all(later < earlier for earlier, later in zip(losses, losses[1:]))
    return {
        "name": entry["name"],
        "primitive": _primitive(entry),
        "about": entry.get("about", ""),
        "scale": scale,
        "render_loss": losses,
        "slope_along_the_move": slopes,
        "loss_falls_at_every_step": falls,
        "loss_is_zero_on_the_target": losses[-1] == 0.0,
        "gradient_points_along_the_move": all(slope < 0 for slope in slopes),
        "passed": falls and losses[-1] == 0.0 and all(slope < 0 for slope in slopes),
    }


def _zero_gradient(entry: dict[str, Any], scale: float, zero_tolerance: float) -> dict[str, Any]:
    import torch

    from core_ultra import training_renderer

    viewport = tuple(entry["viewport"])
    with torch.no_grad():
        target_image = training_renderer.draw(_listed(entry["target"], torch.float64), viewport, scale)
    elements, texts = [_numbers_of(item) for item in entry["elements"]], _texts(entry["elements"], torch.float64)
    watched = elements[entry["element"]]
    loss = _render_loss(_assembled(elements, texts), target_image, viewport, scale)
    weights = _weights(target_image.shape, 0)
    reaches_image = (training_renderer.draw(_assembled(elements, texts), viewport, scale) * weights).sum()

    # The same loss with the watched element's numbers cut out of the
    # computation: what a disconnected computation looks like.
    cut = list(elements)
    cut[entry["element"]] = {name: number.detach() for name, number in watched.items()}
    cut_loss = _render_loss(_assembled(cut, texts), target_image, viewport, scale)

    attributes = []
    for name in attributes_of(_primitive(entry)):
        (found,) = torch.autograd.grad(loss, watched[name], allow_unused=True, retain_graph=True)
        state = gradient_state(loss, watched[name], zero_tolerance)
        expected = "zero" if name in entry["zero"] else "non-zero"
        attributes.append(
            {
                "attribute": name,
                "expected": expected,
                "state": state,
                "largest_gradient": None if found is None else float(found.abs().max()),
                "image_depends_on_it": gradient_state(reaches_image, watched[name], zero_tolerance) == "non-zero",
                "state_when_cut_out": gradient_state(cut_loss, watched[name], zero_tolerance),
                "passed": state == expected and gradient_state(cut_loss, watched[name], zero_tolerance) == "disconnected",
            }
        )
    return {
        "name": entry["name"],
        "primitive": _primitive(entry),
        "about": entry.get("about", ""),
        "scale": scale,
        "render_loss": loss.item(),
        "attributes": attributes,
        "passed": all(row["passed"] for row in attributes),
    }


# --- agreement with the runtime renderer ----------------------------------------------


def exact_cover(entry: dict[str, Any], scale: float, samples: int) -> Any:
    """The scene with each pixel's cover counted from `samples` points, as
    premultiplied RGBA in 0 to 1, shape (height, width, 4).

    The points of a pixel lie on a lattice in which no two share a column or
    a row, so the cover of an upright edge is right to one part in `samples`.
    """
    import numpy as np

    width = math.ceil(entry["viewport"][0] * scale - 1e-9)
    height = math.ceil(entry["viewport"][1] * scale - 1e-9)
    stride = next(step for step in range(round(samples * 0.618), samples + 1) if math.gcd(step, samples) == 1)
    index = np.arange(samples)
    across = np.arange(width)[None, :, None] + (index + 0.5) / samples
    down = np.arange(height)[:, None, None] + ((index * stride) % samples + 0.5) / samples
    def inside(left: float, top: float, wide: float, high: float, radius: float) -> Any:
        """The sample points inside a rounded rectangle, all in viewport units."""
        if wide <= 0 or high <= 0:
            return np.zeros((height, width, samples), dtype=bool)
        left, top, wide, high, radius = (value * scale for value in (left, top, wide, high, radius))
        # A point is inside when it is in the box and, where it is in a
        # corner's square, within `radius` of that corner's centre.
        dx = np.abs(across - (left + wide / 2)) - (wide / 2 - radius)
        dy = np.abs(down - (top + high / 2)) - (high / 2 - radius)
        return (dx <= radius) & (dy <= radius) & ~((dx > 0) & (dy > 0) & (dx * dx + dy * dy > radius * radius))

    def over(image: Any, colour: Sequence[float], cover: Any, opacity: float) -> Any:
        alpha = (cover * colour[3] * opacity)[..., None]
        return np.concatenate([np.asarray(colour[:3]) * alpha, alpha], axis=-1) + image * (1 - alpha)

    def shadow(left: float, top: float, wide: float, high: float, radius: float, elevation: float) -> Any:
        """The mean, over each pixel's sample points, of the fall of alpha the
        runtime renderer states for a shadow, as a share of its full alpha.
        All in viewport units. A few rows at a time, to hold fewer numbers."""
        left, top, wide, high, radius, reach = (value * scale for value in (left, top + elevation / 2, wide, high, radius, elevation))
        mean = np.zeros((height, width))
        for start in range(0, height, 8):
            # How far each point is past the centre of the nearest corner's
            # circle on each axis, and from that its distance from the outline.
            dx = np.abs(across - (left + wide / 2)) - (wide / 2 - radius)
            dy = np.abs(down[start : start + 8] - (top + high / 2)) - (high / 2 - radius)
            distance = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0) - radius
            along = np.clip((reach - distance) / (2 * reach), 0, 1)
            mean[start : start + 8] = (along * along * (3 - 2 * along)).mean(axis=2)
        return mean

    image = np.zeros((height, width, 4))
    for element in _scene_of(entry).elements:
        style = element.style
        if style.elevation > 0:
            from core_ultra import runtime_renderer

            fall = shadow(element.x, element.y, element.width, element.height, style.corner_radius, style.elevation)
            # The stated rule, written here again: full from one unit up, in proportion below it.
            full = runtime_renderer.SHADOW_ALPHA * min(style.elevation / runtime_renderer.SHADOW_FULL_FROM, 1.0)
            image = over(image, (0.0, 0.0, 0.0, full), fall, style.opacity)
        outline = inside(element.x, element.y, element.width, element.height, style.corner_radius)
        image = over(image, style.fill, outline.mean(axis=2), style.opacity)
        if style.border_width > 0:
            border = style.border_width
            one_border_in = inside(element.x + border, element.y + border, element.width - 2 * border, element.height - 2 * border, max(style.corner_radius - border, 0.0))
            image = over(image, style.border_colour, (outline & ~one_border_in).mean(axis=2), style.opacity)
        if element.bound is not None and element.bound.text:
            image = over(image, style.text_colour, _counted_winding(_glyph_edges(element) * scale, width, height, samples), style.opacity)
    return image


def _glyph_edges(element: Any) -> Any:
    """The outlines of an element's glyphs as straight edges, shape (edges, 4):
    each edge's two ends, x then y, in viewport units.

    The outlines are what `typography.shape` gives for each line, and the
    lines are where `runtime_renderer.text_lines` puts them: the supplied
    string, the font and the stated rule. Curves are cut into chords here.
    """
    import numpy as np
    from PySide6.QtGui import QPainterPath

    from core_ultra import runtime_renderer, typography

    size = typography.reference_scale(element.style.type_size)
    edges = [np.zeros((0, 4))]
    for text, x, y in runtime_renderer.text_lines(element):
        if not text:
            continue
        outline = typography.shape(text, element.style.type_weight).outline
        points = [(outline.elementAt(index).x, outline.elementAt(index).y, outline.elementAt(index).type) for index in range(outline.elementCount())]
        contours: list[list[tuple[float, float]]] = []
        index = 0
        while index < len(points):
            across, down, kind = points[index]
            if kind == QPainterPath.ElementType.MoveToElement:
                contours.append([(across, down)])
            elif kind == QPainterPath.ElementType.CurveToElement:
                start, first, second, end = (np.array(point) for point in (contours[-1][-1], (across, down), points[index + 1][:2], points[index + 2][:2]))
                # Cut at equal steps, a cubic is within 3/4 of its largest
                # second difference, over the steps squared, of its chords.
                bend = max(np.abs(start - 2 * first + second).max(), np.abs(first - 2 * second + end).max())
                steps = max(math.ceil(math.sqrt(0.75 * bend * _CHORDS_TO_A_UNIT)), 1)
                at = (np.arange(1, steps + 1) / steps)[:, None]
                contours[-1] += map(tuple, ((1 - at) ** 3 * start + 3 * (1 - at) ** 2 * at * first + 3 * (1 - at) * at**2 * second + at**3 * end).tolist())
                index += 2
            else:
                contours[-1].append((across, down))
            index += 1
        for contour in contours:
            # A contour is closed: its last point is joined to its first.
            ring = np.array(contour + contour[:1]) * size + (x, y)
            edges.append(np.concatenate([ring[:-1], ring[1:]], axis=1))
    return np.concatenate(edges)


def _counted_winding(edges: Any, width: int, height: int, samples: int) -> Any:
    """The share of each pixel that lies inside the contours `edges` make, by
    the non-zero winding rule, counted from `samples` points a pixel, shape
    (height, width). The edges are in pixels.

    The sample points are those of `exact_cover`. A point's winding number is
    the sum, over the edges that cross its row left of it, of which way each
    crosses.
    """
    import numpy as np

    cover = np.zeros((height, width))
    if not len(edges):
        return cover
    x0, y0, x1, y1 = edges.T
    stride = next(step for step in range(round(samples * 0.618), samples + 1) if math.gcd(step, samples) == 1)
    index = np.arange(samples)
    across, down = (index + 0.5) / samples, ((index * stride) % samples + 0.5) / samples
    low, high = np.minimum(y0, y1), np.maximum(y0, y1)
    for row in range(max(math.floor(low.min()), 0), min(math.ceil(high.max()), height)):
        near = (low < row + 1) & (high > row)
        if not near.any():
            continue
        ax, ay, bx, by = x0[near], y0[near], x1[near], y1[near]
        y = row + down[:, None]
        crosses = (ay <= y) != (by <= y)
        with np.errstate(divide="ignore", invalid="ignore"):
            at = ax + (y - ay) * (bx - ax) / (by - ay)
        # A crossing turns the winding of every sample point right of it:
        # of this sample's point in each column from `first` on.
        first = np.clip(np.ceil(np.where(crosses, at, 0.0) - across[:, None]), 0, width).astype(np.int64)
        turns = np.where(crosses, np.sign(by - ay), 0.0)
        totals = np.bincount((index[:, None] * (width + 1) + first).ravel(), weights=turns.ravel(), minlength=samples * (width + 1))
        winding = np.cumsum(totals.reshape(samples, width + 1), axis=1)[:, :width]
        cover[row] = (np.abs(winding) > 0.5).mean(axis=0)
    return cover


def _agreement(entry: dict[str, Any], scale: float, samples: int) -> dict[str, Any]:
    import numpy as np
    import torch

    from core_ultra import runtime_renderer, training_renderer

    scene = _scene_of(entry)
    with torch.no_grad():
        training = training_renderer.draw(training_renderer.elements_of(scene, torch.float64), (scene.viewport_width, scene.viewport_height), scale).numpy() * 255
    straight = runtime_renderer.draw(scene, scale).astype(np.float64)
    runtime = np.concatenate([straight[..., :3] * straight[..., 3:] / 255, straight[..., 3:]], axis=-1)
    exact = exact_cover(entry, scale, samples) * 255

    def numbers(one: Any, other: Any) -> dict[str, Any]:
        apart = np.abs(one - other)
        return {
            "mean_absolute_difference": float(apart.mean()),
            "share_of_pixels_over_16": float((apart.max(axis=2) > THRESHOLD).mean()),
            "largest_difference": float(apart.max()),
        }

    return {
        "scene": entry["name"],
        "primitive": _primitive(entry),
        "scale": scale,
        "pixels": [int(training.shape[1]), int(training.shape[0])],
        "has_corner_radius": any(element.style.corner_radius > 0 for element in scene.elements),
        "shadow_over_paint_or_under_opacity": _shadow_over_paint_or_under_opacity(scene),
        "training_against_runtime": numbers(training, runtime),
        "training_against_exact_cover": numbers(training, exact),
        "runtime_against_exact_cover": numbers(runtime, exact),
    }


def _shadow_over_paint_or_under_opacity(scene: Any) -> bool:
    """Whether some shadow of the scene is drawn under an opacity below 1, or
    over something painted before it. The runtime renderer's shadow is the
    one it states there too; a scene of this kind is where it would show if
    it were not."""
    painted: list[tuple[float, float, float, float]] = []
    for element in scene.elements:
        style = element.style
        if style.elevation > 0:
            reach = (element.x - style.elevation, element.y - style.elevation / 2, element.x + element.width + style.elevation, element.y + element.height + 1.5 * style.elevation)
            if style.opacity < 1 or any(reach[0] < other[2] and other[0] < reach[2] and reach[1] < other[3] and other[1] < reach[3] for other in painted):
                return True
            painted.append(reach)
        if style.opacity > 0 and (style.fill[3] > 0 or (style.border_width > 0 and style.border_colour[3] > 0) or (element.bound is not None and element.bound.text)):
            painted.append((element.x, element.y, element.x + element.width, element.y + element.height))
    return False


_COMPARISONS = ("training_against_runtime", "training_against_exact_cover", "runtime_against_exact_cover")


def _agreement_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"scenes_drawn": len(rows)}
    for comparison in _COMPARISONS:
        if rows:
            summary[comparison] = {
                "mean_absolute_difference": sum(row[comparison]["mean_absolute_difference"] for row in rows) / len(rows),
                "largest_share_of_pixels_over_16": max(row[comparison]["share_of_pixels_over_16"] for row in rows),
                "largest_difference": max(row[comparison]["largest_difference"] for row in rows),
            }
    return summary


# --- the record ---------------------------------------------------------------------


def check(config: dict[str, Any], doctor_report: dict[str, Any], progress: Progress | None = None) -> dict[str, Any]:
    """Run every check of `config` on this machine and return the record."""
    import torch

    from core_ultra import training_renderer

    say = progress or (lambda message: None)
    scenes = config["scenes"]

    say("Finite differences on the CPU in 64-bit floats")
    finite = [row for entry in scenes if not entry.get("on_kinks") for scale in config["scales"] for row in _finite_differences(entry, scale, config)]
    gpu = _apple_gpu_path(config, say)
    say("Moves and zero gradients")
    moves = [_move(entry, scale) for entry in config.get("moves", []) for scale in config["scales"]]
    zeros = [_zero_gradient(entry, scale, config["zero_tolerance"]) for entry in config.get("zero_gradients", []) for scale in config["scales"]]
    say("Agreement with the runtime renderer and with exact cover")
    valid = [entry for entry in scenes if not entry.get("leaves_viewport")]
    agreement = [_agreement(entry, scale, config["exact_cover_samples"]) for entry in valid for scale in config["scales"]]

    matrix = _support_matrix(training_renderer.SUPPORT, finite, gpu, agreement)
    sections = {
        "finite_differences": bool(finite) and all(row["passed"] for row in finite),
        "apple_gpu_path": gpu["passed"],
        "moves": all(row["passed"] for row in moves),
        "zero_gradients": all(row["passed"] for row in zeros),
        # Nothing the renderer draws is left unverified by the configuration's scenes.
        "support_matrix": all(row["drawn_verified"] and all(cell["verified"] for cell in row["attributes"]) for row in matrix if row["drawn"]),
    }
    return {
        "kind": KIND,
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "project": doctor_report["project"],
        "doctor": {
            "environment_id": doctor_report["environment_id"],
            "sha256": hashlib.sha256(doctor.to_json(doctor_report).encode()).hexdigest(),
            # Relative to the records folder.
            "record": doctor.default_record_path(doctor_report).relative_to(DEFAULT_RECORDS_ROOT).as_posix(),
        },
        "torch": torch.__version__,
        "training_renderer_stage": training_renderer.STAGE,
        # Which training renderer was checked: its source file's hash. `render_loss.vouch` asks for it.
        "training_renderer_sha256": training_renderer.source_sha256(),
        "config": config,
        "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "definitions": {**DEFINITIONS, "scalars": SCALARS},
        "passed": all(sections.values()),
        "sections_passed": sections,
        "support_matrix": matrix,
        "not_drawn": list(training_renderer.NOT_DRAWN),
        "not_seen_by_the_render_loss": list(training_renderer.NOT_SEEN),
        "limits": list(training_renderer.LIMITS),
        "text": _text_settings(),
        "shadow": _shadow_settings(),
        "finite_differences": {
            "device": "cpu",
            "dtype": "float64",
            **config["finite_differences"],
            "scenes_left_out": [entry["name"] for entry in scenes if entry.get("on_kinks")],
            "rows": finite,
        },
        "apple_gpu_path": gpu,
        "moves": moves,
        "zero_gradients": zeros,
        "agreement": {
            "scenes_left_out": [entry["name"] for entry in scenes if entry.get("leaves_viewport")],
            "exact_cover_samples": config["exact_cover_samples"],
            "overall": _agreement_summary(agreement),
            "without_corner_radius": _agreement_summary([row for row in agreement if not row["has_corner_radius"]]),
            "by_primitive": {
                primitive: _agreement_summary([row for row in agreement if row["primitive"] == primitive])
                for primitive in (*drawn_primitives(), TOGETHER)
                if any(row["primitive"] == primitive for row in agreement)
            },
            # Scenes with a shadow over something painted, or under an opacity
            # below 1, are also summed up apart from the shadow's others: the
            # runtime renderer's shadow is the one it states in both, and
            # these rows are where it would show if it were not.
            "shadow_on_nothing_at_full_opacity": _agreement_summary([row for row in agreement if row["primitive"] == SHADOW and not row["shadow_over_paint_or_under_opacity"]]),
            "shadow_over_paint_or_under_opacity": _agreement_summary([row for row in agreement if row["shadow_over_paint_or_under_opacity"]]),
            "rows": agreement,
        },
    }


def _text_settings() -> dict[str, Any]:
    """What a text's mask was made from in this run."""
    from core_ultra import training_renderer, typography

    return {
        "font": typography.FONT_FAMILY,
        "font_file": typography.FONT_FILE.name,
        "optical_size": typography.OPTICAL_SIZE,
        "weights": [100 * step for step in range(1, 10)],
        "mask_texels_to_the_em": training_renderer.MASK_SIZE,
        "mask_bits": 8,
        "chords_within_reference_units": training_renderer.MASK_FLATNESS,
        "line_pitch_in_line_heights": training_renderer.LINE_PITCH,
        "placed_by": "the runtime renderer's rule, written again in the training renderer",
    }


def _shadow_settings() -> dict[str, Any]:
    """What a shadow was drawn from in this run."""
    from core_ultra import runtime_renderer, training_renderer

    return {
        "alpha": training_renderer.SHADOW_ALPHA,
        "runtime_renderer_alpha": runtime_renderer.SHADOW_ALPHA,
        # The elevation from which a shadow has that alpha; below it, that alpha times the elevation over this.
        "full_from_elevation": training_renderer.SHADOW_FULL_FROM,
        "runtime_renderer_full_from_elevation": runtime_renderer.SHADOW_FULL_FROM,
        "colour": "black",
        "offset_in_elevations": [0.0, 0.5],
        "blur_in_elevations": 1.0,
        "fall": "a smoothstep of the distance from the moved outline, over a band two blurs wide",
        "a_pixels_share": "the mean of the fall over one pixel's width of that distance about the pixel's centre",
        "runtime_renderer_outlines": runtime_renderer.SHADOW_LAYERS,
        "cast_by": "training_renderer.shadow_of, the runtime renderer's rule written again in the training renderer",
    }


def _support_matrix(support: Sequence[dict[str, Any]], finite: list[dict[str, Any]], gpu: dict[str, Any], agreement: list[dict[str, Any]]) -> list[dict[str, Any]]:
    matrix = []
    for row in support:
        entry: dict[str, Any] = {"primitive": row["primitive"], "stage": row["stage"], "drawn": row["drawn"]}
        if not row["drawn"]:
            entry.update({"drawn_verified": None, "attributes": [], "not_differentiable": list(row["not_differentiable"])})
            matrix.append(entry)
            continue

        def mine(rows: list[dict[str, Any]], primitive: str = row["primitive"]) -> list[dict[str, Any]]:
            return [found for found in rows if found["primitive"] == primitive]

        def passed(rows: list[dict[str, Any]], attribute: str) -> bool | None:
            """Every comparison of the attribute passed, of a gradient that is not zero everywhere."""
            found = [one for one in mine(rows) if one["attribute"] == attribute]
            return all(one["passed"] for one in found) and any(one["largest_gradient"] > 0 for one in found) if found else None

        forward = mine(gpu.get("forward", []))
        entry["drawn_verified"] = bool(forward) and all(found["passed"] for found in forward) and bool(mine(agreement))
        entry["attributes"] = []
        for attribute in row["gradients"]:
            on_cpu, on_gpu = passed(finite, attribute), passed(gpu.get("backward", []), attribute)
            entry["attributes"].append(
                {
                    "attribute": attribute,
                    "gradient": True,
                    "finite_differences_on_cpu": on_cpu,
                    "apple_gpu_path": on_gpu,
                    "verified": bool(on_cpu) and bool(on_gpu),
                }
            )
        entry["not_differentiable"] = list(row["not_differentiable"])
        matrix.append(entry)
    return matrix


def save(record: dict[str, Any], doctor_report: dict[str, Any], root: Path) -> dict[str, Any]:
    """Write the doctor record and the check's record under `root`.

    Returns their paths and SHA-256 hashes. Records are evidence, so an
    existing file is never overwritten.
    """
    doctor_path = root / record["doctor"]["record"]
    stamp = re.sub(r"[-:]", "", record["created_at"])
    short_id = record["doctor"]["environment_id"].removeprefix("sha256:")[:12]
    path = root / CHECKS_DIR / f"{stamp}-stage-{record['training_renderer_stage']}-{short_id}.json"
    if path.exists():
        raise FileExistsError(17, "File exists", str(path))
    doctor_digest = doctor.save_record(doctor_report, doctor_path)
    data = to_json(record).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as handle:
        handle.write(data)
    return {
        "check": {"path": path, "sha256": hashlib.sha256(data).hexdigest()},
        "doctor": {"path": doctor_path, "sha256": doctor_digest},
    }


def to_json(record: dict[str, Any]) -> str:
    return json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def to_text(record: dict[str, Any]) -> str:
    def mark(value: bool | None) -> str:
        return "not run" if value is None else ("verified" if value else "NOT VERIFIED")

    def worst(rows: list[dict[str, Any]]) -> str:
        if not rows:
            return "nothing was compared"
        failed = sum(1 for row in rows if not row["passed"])
        numbers = sum(row["numbers"] for row in rows)
        largest = max(row["largest_error"] for row in rows)
        return f"{numbers} numbers in {len(rows)} comparisons, largest error {largest:.3g}, {failed} failed"

    config, gpu, sections = record["config"], record["apple_gpu_path"], record["sections_passed"]
    lines = [
        f"Training renderer  stage {record['training_renderer_stage']}, PyTorch {record['torch']}",
        f"                   source SHA-256 {record['training_renderer_sha256']}",
        f"Configuration      {config['name']} version {config['version']}: {len(config['scenes'])} scenes at "
        + ", ".join(f"{scale:g}" for scale in config["scales"])
        + " pixels per viewport unit",
        "",
        "Support matrix",
    ]
    for row in record["support_matrix"]:
        if not row["drawn"]:
            lines.append(f"  {row['primitive']:<42} not drawn (stage {row['stage']})")
            continue
        lines.append(f"  {row['primitive']:<42} drawn (stage {row['stage']}), {mark(row['drawn_verified'])}")
        for cell in row["attributes"]:
            lines.append(
                f"    {cell['attribute']:<16} gradient {mark(cell['verified']):<13} "
                f"finite differences on the CPU: {mark(cell['finite_differences_on_cpu'])}; Apple GPU path: {mark(cell['apple_gpu_path'])}"
            )
        lines.append(f"    no gradient, by design: {', '.join(row['not_differentiable'])}")

    lines += ["", f"Finite differences {'passed' if sections['finite_differences'] else 'FAILED'}: {worst(record['finite_differences']['rows'])}"]
    left_out = record["finite_differences"]["scenes_left_out"]
    if left_out:
        lines.append(f"                   not taken on {', '.join(left_out)} (on kinks, where a gradient is one-sided)")

    lines.append(f"Apple GPU path     {'passed' if sections['apple_gpu_path'] else 'FAILED'}: {gpu['statement']}")
    if gpu["available"]:
        forward = gpu["forward"]
        if forward:
            lines.append(
                f"  forward          {len(forward)} images, largest difference from the CPU {max(row['largest_difference'] for row in forward):.3g} "
                f"(allowed {gpu['tolerances']['image_tolerance']:g}), {sum(1 for row in forward if not row['passed'])} failed"
            )
        lines.append(f"  backward         {worst(gpu['backward'])}")
        lines.append(f"  unsupported      {', '.join(gpu['unsupported_operations']) or 'none'}")
        lines.append(f"  CPU fallbacks    {', '.join(gpu['cpu_fallback_operations']) or 'none'}")

    moves = record["moves"]
    lines.append(f"Moves              {'passed' if sections['moves'] else 'FAILED'}: {sum(1 for row in moves if row['passed'])} of {len(moves)} lower the render loss at every step")
    lines += [f"  FAILED           {row['name']} at {row['scale']:g}" for row in moves if not row["passed"]]
    zeros = record["zero_gradients"]
    lines.append(
        f"Zero gradients     {'passed' if sections['zero_gradients'] else 'FAILED'}: {sum(1 for row in zeros if row['passed'])} of {len(zeros)} "
        "are zero where stated and told apart from a disconnected computation"
    )
    lines += [f"  FAILED           {row['name']} at {row['scale']:g}" for row in zeros if not row["passed"]]

    lines += ["", "Agreement, in levels of 255: mean absolute difference, share of pixels over 16 levels, largest difference"]
    lines.append(f"  {'scene':<30}{'scale':>6}  {'training against runtime':<28}{'training against exact':<28}{'runtime against exact':<28}")
    agreement = record["agreement"]
    for primitive, summary in agreement["by_primitive"].items():
        lines.append(f"  {primitive}")
        for row in agreement["rows"]:
            if row["primitive"] != primitive:
                continue
            cells = "".join(
                f"{row[comparison]['mean_absolute_difference']:.3f}  {row[comparison]['share_of_pixels_over_16']:.2%}  {row[comparison]['largest_difference']:.1f}".ljust(28)
                for comparison in _COMPARISONS
            )
            lines.append(f"    {row['scene']:<28}{row['scale']:>6g}  {cells}".rstrip())
        cells = "".join(
            f"{summary[comparison]['mean_absolute_difference']:.3f}  {summary[comparison]['largest_share_of_pixels_over_16']:.2%}  {summary[comparison]['largest_difference']:.1f}".ljust(28)
            for comparison in _COMPARISONS
        )
        lines.append(f"    {'mean, largest, largest':<34}  {cells}".rstrip())
    for label, key in (("shadow, on nothing at an opacity of 1", "shadow_on_nothing_at_full_opacity"), ("shadow, over paint or under an opacity below 1", "shadow_over_paint_or_under_opacity")):
        summary = agreement[key]
        if summary["scenes_drawn"]:
            cells = "".join(
                f"{summary[comparison]['mean_absolute_difference']:.3f}  {summary[comparison]['largest_share_of_pixels_over_16']:.2%}  {summary[comparison]['largest_difference']:.1f}".ljust(28)
                for comparison in _COMPARISONS
            )
            lines += [f"  {label}", f"    {'mean, largest, largest':<34}  {cells}".rstrip()]
    lines.append(f"  Not drawn by this stage, so not compared: {', '.join(record['not_drawn']) or 'nothing; every primitive of the scene schema is drawn'}")
    text, shadow = record["text"], record["shadow"]
    lines += [
        "",
        f"Text               {text['font']} at {len(text['weights'])} weights, from masks of {text['mask_texels_to_the_em']} texels to the em",
        "                   no gradient, by design: which glyphs, where they sit in their line, the type weight, wrapping",
        f"Shadow             black at alpha {shadow['alpha']:g} from an elevation of {shadow['full_from_elevation']:g} up and in proportion below it,",
        "                   moved down by half the elevation, with a blur of the elevation",
        "                   no gradient, by design: an elevation of zero, which casts none",
        "",
        "What the render loss cannot see",
    ]
    lines += [f"  - {line}" for line in record["not_seen_by_the_render_loss"]]
    lines += ["", f"Check              {'PASSED' if record['passed'] else 'FAILED'}"]
    return "\n".join(lines) + "\n"
