"""The scene writer of D, Neural Scene: the scene model's output as a candidate scene.

    writer = load("artifacts/checkpoints/<run>")
    candidate = writer.write_scene(bound_elements, viewport, design_condition, preset_tokens(name))

`write_scene` builds the model inputs (`core_ultra.model_inputs.build`, the
function the generator builds a dataset record's with) and encodes them
(`encode`), runs the scene model once on the CPU (`forward`) and reads its
output as scene JSON (`scene_from_output`). What comes back
is a candidate: it is not a scene until the scene session has validated it.

Reading the output is a fixed rule and decides nothing the model did not
write:

- **A structural slot is in the scene when its presence score is above zero**,
  a presence probability above one half. Its id is `s.<slot>`, its type the
  highest-scoring one, and its parent the highest-scoring choice among the
  slots and none.
- **Every bound element the application supplied is in the scene once**, at
  the position it has in the model inputs, with the id `b.<identity>`. Its
  parent is the highest-scoring slot. Its identity, role, text, binding, state
  and relationships are the adapter's, copied through: the model has no
  output for them and is never given the text.
- **A box** is the model's shares of the viewport times the viewport.
  **Style values** are the model's numbers times `scene_model.STYLE_SCALE`.
  Both are worked out here in 64-bit floats from the 32-bit numbers the model
  wrote. No number is clamped, rounded or replaced.
- **A parent that is not in the scene stays as written.** A bound element or a
  slot whose highest-scoring parent is a slot that is not present names an
  element the scene does not hold; so does a scene with no root, or two. Scene
  validation refuses it, and the scene session records the failure.
- **Listing order.** The structural elements are listed first, in the order of
  the slots, then the bound elements, in the adapter's reading order. A scene
  is drawn parent before child and siblings as listed, so among the children
  of one element the structural ones are drawn before the bound ones. The
  scene model does not write a drawing order; this rule is the same for every
  scene and reads nothing from a true scene.

What the model is told about the visual preset is its token values
(`preset_tokens`), read from the design's generator configuration by this
module: the nine token groups of one preset and nothing else. How an element
is styled in each state, the configuration's components, is what the scene
model has learned, and is not read.

This module loads neither the reference layout engine nor the design source's
module (`core_ultra.design`, which resolves every component), and neither
does anything it imports.
"""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from core_ultra import model_inputs, scene_model, training
from core_ultra import scene as scene_schema
from core_ultra.documents_adapter import BoundElement

__all__ = ["DESIGN_CONFIG", "NeuralSceneWriter", "load", "preset_tokens", "scene_from_output"]

DESIGN_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "design" / "v1.json"
_COLOURS = 4 * len(scene_schema.COLOUR_FIELDS)
_HEX = re.compile(r"#[0-9A-Fa-f]{6}")


@functools.lru_cache(maxsize=1)
def _design_presets() -> tuple[str, Mapping[str, Any]]:
    """The design configuration's default preset name and its presets, as
    stated. Read once: the file does not change while a process runs."""
    try:
        raw = json.loads(DESIGN_CONFIG.read_bytes())
        return raw["default_preset"], raw["presets"]
    except (OSError, json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError) as error:
        raise ValueError(f"{DESIGN_CONFIG} cannot be read as a design configuration: {type(error).__name__}: {error}") from None


def preset_tokens(name: str | None = None) -> dict[str, dict[str, Any]]:
    """The token values of a visual preset, as model inputs hold them: a
    colour as [red, green, blue, alpha], a type token as [size, weight], every
    other token a number. `name` is the preset's name in the design's
    generator configuration, without one the configuration's default preset.

    Only the preset's token groups are read. Raises `ValueError` for a name
    that is not a preset, or a configuration whose tokens are not as
    `core-ultra design check` requires them.
    """
    default, presets = _design_presets()
    name = default if name is None else name
    if name not in presets:
        raise ValueError(f"{name!r} is not a visual preset; the presets are {', '.join(presets)}")
    stated = presets[name]
    try:
        tokens: dict[str, dict[str, Any]] = {}
        for group in model_inputs.TOKEN_GROUPS:
            if group == "colours":
                tokens[group] = {}
                for token, value in stated[group].items():
                    if not isinstance(value, str) or not _HEX.fullmatch(value):
                        raise ValueError(f"colours.{token} is {value!r}, not a colour written as #RRGGBB")
                    tokens[group][token] = [int(value[1:3], 16) / 255, int(value[3:5], 16) / 255, int(value[5:7], 16) / 255, 1.0]
            elif group == "type":
                tokens[group] = {token: [float(value["size"]), float(value["weight"])] for token, value in stated[group].items()}
            else:
                tokens[group] = {token: float(value) for token, value in stated[group].items()}
    except (KeyError, TypeError, AttributeError, ValueError) as error:
        raise ValueError(f"the visual preset {name!r} of {DESIGN_CONFIG} cannot be read: {error}") from None
    return tokens


def scene_from_output(output: Mapping[str, torch.Tensor], bound_elements: Sequence[BoundElement], viewport: tuple[float, float]) -> dict[str, Any]:
    """One frame of the scene model's output as candidate scene JSON.

    `output` holds `SceneModel.forward`'s fields for a single frame, without
    the batch dimension; `bound_elements` are the application's, in the order
    of the model inputs.
    """
    width, height = float(viewport[0]), float(viewport[1])
    slots = output["slot_presence"].shape[0]

    def slot_id(slot: int) -> str:
        return f"s.{slot}"

    def box(values: Sequence[float]) -> dict[str, float]:
        return {"x": values[0] * width, "y": values[1] * height, "width": values[2] * width, "height": values[3] * height}

    def style(values: Sequence[float]) -> dict[str, Any]:
        written: dict[str, Any] = {name: list(values[4 * place : 4 * place + 4]) for place, name in enumerate(scene_schema.COLOUR_FIELDS)}
        for place, name in enumerate(scene_schema.NUMBER_FIELDS):
            written[name] = values[_COLOURS + place] * scene_model.STYLE_SCALE[name]
        return written

    present = (output["slot_presence"] > 0).tolist()
    slot_type = output["slot_type"].argmax(-1).tolist()
    slot_parent = output["slot_parent"].argmax(-1).tolist()
    slot_box = output["slot_box"].double().tolist()
    slot_style = output["slot_style"].double().tolist()
    elements: list[dict[str, Any]] = [
        {
            "id": slot_id(slot),
            "type": scene_schema.STRUCTURAL_TYPES[slot_type[slot]],
            # The last choice is "no parent".
            "parent": None if slot_parent[slot] == slots else slot_id(slot_parent[slot]),
            "box": box(slot_box[slot]),
            "style": style(slot_style[slot]),
        }
        for slot in range(slots)
        if present[slot]
    ]

    bound_parent = output["bound_parent"].argmax(-1).tolist()
    bound_box = output["bound_box"].double().tolist()
    bound_style = output["bound_style"].double().tolist()
    for position, element in enumerate(bound_elements):
        elements.append(
            {
                "id": f"b.{element.identity}",
                "type": scene_schema.BOUND_TYPE,
                "parent": slot_id(bound_parent[position]),
                "box": box(bound_box[position]),
                "style": style(bound_style[position]),
                "bound": element.to_json(),
            }
        )
    return {
        "kind": "scene",
        "schema_version": scene_schema.SCHEMA_VERSION,
        "viewport": {"width": width, "height": height},
        "elements": elements,
    }


class NeuralSceneWriter:
    """A scene model read from a checkpoint, asked for one scene at a time."""

    def __init__(self, model: scene_model.SceneModel, manifest: Mapping[str, Any]) -> None:
        self.model = model
        self.manifest = manifest

    def encode(
        self,
        bound_elements: Sequence[BoundElement],
        viewport: tuple[float, float],
        design_condition: Mapping[str, str],
        tokens: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, torch.Tensor]:
        """The model inputs of one frame as the tensors the scene model reads."""
        inputs = model_inputs.build(bound_elements, viewport, design_condition, tokens)
        return scene_model.encode_inputs(inputs, self.model.vocabulary, self.model.bound_positions)

    def forward(self, encoded: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """One forward pass for one frame, a batch of one: the scene model's
        output without the batch dimension."""
        with torch.no_grad():
            output = self.model(scene_model.stack([encoded]))
        return {name: values[0] for name, values in output.items()}

    def write_scene(
        self,
        bound_elements: Sequence[BoundElement],
        viewport: tuple[float, float],
        design_condition: Mapping[str, str],
        tokens: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Any]:
        """The candidate scene the scene model writes for these bound elements
        under this conditioning. `design_condition` is the factor values and
        `tokens` the visual preset's token values, as `preset_tokens` of this
        module reads them.

        Raises `scene_model.NotEncodable` when the model cannot be asked: a
        value outside the vocabulary it was built with, or more bound elements
        than it has positions. Nothing is dropped or defaulted to make them fit.
        """
        encoded = self.encode(bound_elements, viewport, design_condition, tokens)
        return scene_from_output(self.forward(encoded), bound_elements, viewport)


def load(folder: str | Path) -> NeuralSceneWriter:
    """The scene writer for the checkpoint in this folder, on the CPU.

    The checkpoint is read by `training.load_checkpoint`: the model is built
    from the manifest alone, and weights whose hash is not the manifest's are
    refused with `training.CheckpointError`.
    """
    model, manifest = training.load_checkpoint(folder)
    return NeuralSceneWriter(model, manifest)
