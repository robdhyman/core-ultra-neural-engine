"""The scene model: a small transformer encoder that writes a scene in one pass.

It reads the model inputs of one frame and emits every element at once: one
output position for each bound element the application supplied, and a fixed
number of structural slots, each with a presence probability. Nothing is
produced left to right and nothing is fed back in.

What it is given, what it predicts and what it is trained against are three
separate things, kept in three separate places here. `docs/scene-model.md`
says the same in tables.

**Inputs** (`encode_inputs`, from `core_ultra.model_inputs` and nothing else).
For each bound element: the kind of its identity, its place in the adapter's
reading order, its role, the kind of its action binding, its state, the length
of its text and its measured width, and its semantic relationships. The
viewport size. The design condition as factor values. The visual preset as
token values.

**Predicted** (`SceneModel.forward`). For each bound element: its box, its
style values and its parent among the structural slots. For each structural
slot: whether it is present, its type, its parent (another slot, or none for
the root), its box and its style values. Text and action bindings are not
predicted: the output has no field for them.

**Targets** (`encode_target`, from the true scene). The same fields, read from
the generator's true scene for the same inputs. The forward pass is never
given them: `Example.inputs` and `Example.target` are separate, and only the
structure loss (`core_ultra.structure_loss`) reads the second.

Correspondence. A bound element's output position is its position in the model
inputs, and its target is the scene element that carries the same identity, so
bound elements match by identity. The structural elements of a target are
listed in the scene's own order, which means nothing: the structure loss
matches them to slots by a minimum-cost assignment for each example.

Numbers are normalised to comparable ranges on both sides (`STYLE_SCALE`, and
a box by its viewport), so the model writes and is compared in those units.
`box_in_viewport_units` and `style_in_scene_units` turn them back.

The vocabulary of the inputs is not a guess and not read from a dataset: roles,
states, relations, workspace parts, identities and commands are the documents
app adapter's, the design factors and their values are a layout
configuration's, and the token names are a design source's. A value outside it
is refused (`NotEncodable`); nothing is mapped to "unknown".
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from core_ultra import documents_adapter, model_inputs
from core_ultra import scene as scene_schema
from core_ultra.layout_family import FACTORS

# A document's row is `document:<id>`; every row is the same kind of element.
DOCUMENT_KIND = "document"
IDENTITY_KINDS = (
    documents_adapter.CREATE,
    documents_adapter.SORT,
    documents_adapter.FILTER_LABEL,
    documents_adapter.FILTER,
    documents_adapter.SAVE,
    documents_adapter.UNDO,
    documents_adapter.HEADING,
    DOCUMENT_KIND,
    documents_adapter.EMPTY_LIST,
    documents_adapter.EDITOR_TITLE,
    documents_adapter.EDITOR_REVISION,
    documents_adapter.EDITOR_BODY,
    documents_adapter.EMPTY_EDITOR,
    documents_adapter.NOTIFICATION,
)
# The commands an action binding names; None is an element without a binding.
BINDING_KINDS = (None, "create", "open", "rename", "edit", "save", "sort", "filter", "undo")
MAX_RELATIONSHIPS = 4

# Inputs: what a number is divided by before the model reads it.
TEXT_LENGTH_SCALE = 64.0
TEXT_WIDTH_SCALE = 512.0
VIEWPORT_SCALE = 1024.0
TYPE_TOKEN_SCALE = (32.0, 1000.0)  # a type token is (size, weight)
# A single-number token (a spacing, a dimension, a radius, a share) becomes
# log(1 + value) / log(1 + TOKEN_RANGE): 0 to 1 over 0 to 1024 viewport units,
# whatever the token measures.
TOKEN_RANGE = 1024.0

# Outputs and targets: what a style number is divided by. Colour channels and
# opacity already lie in 0 to 1. A box is divided by its viewport.
STYLE_SCALE = {
    "border_width": 8.0,
    "corner_radius": 32.0,
    "elevation": 32.0,
    "opacity": 1.0,
    "type_size": 32.0,
    "type_weight": 1000.0,
}
BOX_VALUES = len(scene_schema.BOX_FIELDS)
STYLE_VALUES = 4 * len(scene_schema.COLOUR_FIELDS) + len(scene_schema.NUMBER_FIELDS)
STRUCTURAL_TYPES = scene_schema.STRUCTURAL_TYPES

# Names, so the three kinds of tensor cannot be confused.
INPUT_FIELDS = ("bound_mask", "identity", "role", "binding", "state", "text", "relationships", "viewport", "factors")
OUTPUT_FIELDS = (
    "bound_box", "bound_style", "bound_parent",
    "slot_presence", "slot_type", "slot_parent", "slot_box", "slot_style",
)  # fmt: skip
TARGET_FIELDS = (
    "bound_mask", "bound_box", "bound_style", "bound_parent",
    "structural_mask", "structural_type", "structural_parent", "structural_box", "structural_style",
)  # fmt: skip


class NotEncodable(ValueError):
    """These model inputs, or this target, cannot be given to the scene model.
    `problems` lists why. Nothing was defaulted to make them fit."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = tuple(problems)
        super().__init__("; ".join(self.problems))


@dataclass(frozen=True)
class Vocabulary:
    """Every discrete value the scene model can be given, and the token names
    of a visual preset, in the order the model reads them."""

    identity_kinds: tuple[str, ...]
    roles: tuple[str, ...]
    binding_kinds: tuple[str | None, ...]
    states: tuple[str, ...]
    relations: tuple[str, ...]
    parts: tuple[str, ...]
    factors: Mapping[str, tuple[str, ...]]
    preset_tokens: Mapping[str, tuple[str, ...]]

    def to_json(self) -> dict[str, Any]:
        return {
            "identity_kinds": list(self.identity_kinds),
            "roles": list(self.roles),
            "binding_kinds": list(self.binding_kinds),
            "states": list(self.states),
            "relations": list(self.relations),
            "parts": list(self.parts),
            "factors": {factor: list(values) for factor, values in self.factors.items()},
            "preset_tokens": {group: list(tokens) for group, tokens in self.preset_tokens.items()},
        }

    @classmethod
    def from_json(cls, stated: Mapping[str, Any]) -> Vocabulary:
        return cls(
            identity_kinds=tuple(stated["identity_kinds"]),
            roles=tuple(stated["roles"]),
            binding_kinds=tuple(stated["binding_kinds"]),
            states=tuple(stated["states"]),
            relations=tuple(stated["relations"]),
            parts=tuple(stated["parts"]),
            factors={factor: tuple(values) for factor, values in stated["factors"].items()},
            preset_tokens={group: tuple(tokens) for group, tokens in stated["preset_tokens"].items()},
        )

    @property
    def factor_values(self) -> int:
        return sum(len(values) for values in self.factors.values())

    def preset_numbers(self, group: str) -> int:
        """How many numbers the tokens of this group are."""
        return len(self.preset_tokens[group]) * _token_length(group)


def vocabulary(layout: Any, design: Any) -> Vocabulary:
    """The vocabulary for scenes of this layout (`core_ultra.layout_family.Layout`)
    drawn in this design (`core_ultra.design.Design`): the adapter's words, the
    layout's declared factor values and the design's token names."""
    tokens = model_inputs.preset_tokens(design.preset())
    return Vocabulary(
        identity_kinds=IDENTITY_KINDS,
        roles=tuple(documents_adapter.ROLES),
        binding_kinds=BINDING_KINDS,
        states=tuple(documents_adapter.STATES),
        relations=tuple(documents_adapter.RELATIONS),
        parts=tuple(documents_adapter.PARTS),
        factors={factor: tuple(layout.factors[factor]) for factor in FACTORS if factor in layout.factors},
        preset_tokens={group: tuple(tokens[group]) for group in model_inputs.TOKEN_GROUPS},
    )


def _token_length(group: str) -> int:
    return {"colours": 4, "type": 2}.get(group, 1)


def preset_field(group: str) -> str:
    """The name of the input tensor that holds this token group's values."""
    return f"preset.{group}"


def identity_kind(identity: str) -> str:
    """What kind of element an identity names: itself, or `document` for a row."""
    return DOCUMENT_KIND if identity.startswith(DOCUMENT_KIND + ":") else identity


# --- inputs ----------------------------------------------------------------------------


def encode_inputs(inputs: Any, vocabulary: Vocabulary, bound_positions: int) -> dict[str, torch.Tensor]:
    """The model inputs of one frame as the tensors the scene model reads.

    It takes model inputs (`core_ultra.model_inputs`) and nothing else, so a
    target, an image or diagnostic metadata cannot reach the model through it.
    Raises `NotEncodable` when they are not model inputs or hold a value
    outside the vocabulary.
    """
    found = list(model_inputs.problems(inputs))
    if found:
        raise NotEncodable(found)
    elements = inputs["bound_elements"]
    if len(elements) > bound_positions:
        raise NotEncodable([f"{len(elements)} bound elements; the scene model has {bound_positions} positions for them"])

    position_of = {element["identity"]: index for index, element in enumerate(elements)}
    targets = len(vocabulary.parts) + bound_positions

    identity = torch.zeros(bound_positions, dtype=torch.long)
    role = torch.zeros(bound_positions, dtype=torch.long)
    binding = torch.zeros(bound_positions, dtype=torch.long)
    state = torch.zeros(bound_positions, dtype=torch.long)
    text = torch.zeros(bound_positions, 2)
    relationships = torch.zeros(bound_positions, MAX_RELATIONSHIPS, dtype=torch.long)
    mask = torch.zeros(bound_positions, dtype=torch.bool)

    for index, element in enumerate(elements):
        where = f"bound_elements[{index}]"
        mask[index] = True
        kind = identity_kind(element["identity"])
        if kind not in vocabulary.identity_kinds:
            found.append(f"{where}.identity {element['identity']!r} is not an element the scene model knows")
        else:
            identity[index] = vocabulary.identity_kinds.index(kind)
        role[index] = vocabulary.roles.index(element["role"])
        if element["binding_kind"] not in vocabulary.binding_kinds:
            found.append(f"{where}.binding_kind {element['binding_kind']!r} is not a command the scene model knows")
        else:
            binding[index] = vocabulary.binding_kinds.index(element["binding_kind"])
        state[index] = vocabulary.states.index(element["state"])
        text[index, 0] = element["text_length"] / TEXT_LENGTH_SCALE
        text[index, 1] = element["text_width"] / TEXT_WIDTH_SCALE
        stated = element["relationships"]
        if len(stated) > MAX_RELATIONSHIPS:
            found.append(f"{where} has {len(stated)} relationships; the scene model reads at most {MAX_RELATIONSHIPS}")
            continue
        for place, relationship in enumerate(stated):
            target = relationship["target"]
            if target in vocabulary.parts:
                target_index = vocabulary.parts.index(target)
            elif target in position_of:
                target_index = len(vocabulary.parts) + position_of[target]
            else:
                found.append(f"{where}.relationships[{place}].target {target!r} is neither a part of the workspace nor a bound element of this frame")
                continue
            # Zero is "no relationship here".
            relationships[index, place] = 1 + vocabulary.relations.index(relationship["relation"]) * targets + target_index

    condition = inputs["design_condition"]
    factors = torch.zeros(len(vocabulary.factors), dtype=torch.long)
    for name in sorted(set(condition) - set(vocabulary.factors)):
        found.append(f"design_condition.{name} is a factor the scene model was not built with")
    offset = 0
    for place, (factor, values) in enumerate(vocabulary.factors.items()):
        if factor not in condition:
            found.append(f"design_condition has no {factor}, which the scene model was built with")
        elif condition[factor] not in values:
            found.append(f"design_condition.{factor} is {condition[factor]!r}; the scene model knows {', '.join(values)}")
        else:
            factors[place] = offset + values.index(condition[factor])
        offset += len(values)

    encoded = {
        "bound_mask": mask,
        "identity": identity,
        "role": role,
        "binding": binding,
        "state": state,
        "text": text,
        "relationships": relationships,
        "viewport": torch.tensor([inputs["viewport"]["width"], inputs["viewport"]["height"]]) / VIEWPORT_SCALE,
        "factors": factors,
    }
    preset = inputs["visual_preset"]
    for group, tokens in vocabulary.preset_tokens.items():
        if tuple(preset[group]) != tokens:
            found.append(f"visual_preset.{group} does not hold exactly the tokens the scene model was built with")
            continue
        values: list[float] = []
        for token in tokens:
            value = preset[group][token]
            if group == "colours":
                values.extend(value)
            elif group == "type":
                values.extend(part / scale for part, scale in zip(value, TYPE_TOKEN_SCALE))
            else:
                values.append(math.copysign(math.log1p(abs(value)), value) / math.log1p(TOKEN_RANGE))
        encoded[preset_field(group)] = torch.tensor(values)
    if found:
        raise NotEncodable(found)
    return encoded


# --- targets ---------------------------------------------------------------------------


def style_values(style: Mapping[str, Any]) -> list[float]:
    """A scene element's style as the numbers the model writes: the three
    colours, then each number divided by its `STYLE_SCALE`."""
    values = [float(channel) for name in scene_schema.COLOUR_FIELDS for channel in style[name]]
    values.extend(style[name] / STYLE_SCALE[name] for name in scene_schema.NUMBER_FIELDS)
    return values


def style_in_scene_units(values: torch.Tensor) -> torch.Tensor:
    """Style values as the model writes them, back in the scene's own units."""
    scale = torch.ones(STYLE_VALUES, dtype=values.dtype, device=values.device)
    first = 4 * len(scene_schema.COLOUR_FIELDS)
    for place, name in enumerate(scene_schema.NUMBER_FIELDS):
        scale[first + place] = STYLE_SCALE[name]
    return values * scale


def box_in_viewport_units(box: torch.Tensor, viewport: torch.Tensor) -> torch.Tensor:
    """Boxes as the model writes them (shares of the viewport), back in
    viewport units. `viewport` is the input tensor of that name."""
    size = viewport * VIEWPORT_SCALE
    return box * torch.stack([size[..., 0], size[..., 1], size[..., 0], size[..., 1]], dim=-1).unsqueeze(-2)


def encode_target(scene: Any, inputs: Any, bound_positions: int, structural_positions: int) -> dict[str, torch.Tensor]:
    """The true scene as training targets, in the correspondence the structure
    loss uses.

    A bound element's target sits at that element's position in the model
    inputs, found by identity. Structural elements are listed in the scene's
    order; a parent is the index of a structural element in that list, and
    `structural_positions` stands for "no parent", which only the root has.
    Raises `NotEncodable` when the scene does not hold each supplied bound
    element exactly once, or has more elements than the model has positions.
    """
    found: list[str] = []
    elements = scene.get("elements") if isinstance(scene, dict) else None
    if not isinstance(elements, list):
        raise NotEncodable(["the target is not a scene"])
    width, height = inputs["viewport"]["width"], inputs["viewport"]["height"]
    if scene.get("viewport") != {"width": width, "height": height}:
        found.append("the target's viewport is not the viewport of the model inputs")

    structural = [element for element in elements if element.get("type") != scene_schema.BOUND_TYPE]
    bound = [element for element in elements if element.get("type") == scene_schema.BOUND_TYPE]
    if len(structural) > structural_positions:
        found.append(f"{len(structural)} structural elements; the scene model has {structural_positions} slots for them")
    index_of = {element["id"]: index for index, element in enumerate(structural)}
    by_identity: dict[str, list[Any]] = {}
    for element in bound:
        by_identity.setdefault(element["bound"]["identity"], []).append(element)
    supplied = [element["identity"] for element in inputs["bound_elements"]]
    if len(supplied) > bound_positions:
        found.append(f"{len(supplied)} bound elements; the scene model has {bound_positions} positions for them")
    for identity in supplied:
        if len(by_identity.get(identity, ())) != 1:
            found.append(f"bound element {identity!r} is in the target {len(by_identity.get(identity, ()))} times")
    for identity in sorted(set(by_identity) - set(supplied)):
        found.append(f"the target holds {identity!r}, which the model inputs do not supply")
    for element in elements:
        parent = element.get("parent")
        if parent is None and element.get("type") == scene_schema.BOUND_TYPE:
            found.append(f"{element['id']} is a bound element with no parent")
        elif parent is not None and parent not in index_of:
            found.append(f"the parent of {element['id']} is not a structural element of the target")
    if found:
        raise NotEncodable(found)

    def box(element: Any) -> list[float]:
        stated = element["box"]
        return [stated["x"] / width, stated["y"] / height, stated["width"] / width, stated["height"] / height]

    target = {
        "bound_mask": torch.zeros(bound_positions, dtype=torch.bool),
        "bound_box": torch.zeros(bound_positions, BOX_VALUES),
        "bound_style": torch.zeros(bound_positions, STYLE_VALUES),
        "bound_parent": torch.zeros(bound_positions, dtype=torch.long),
        "structural_mask": torch.zeros(structural_positions, dtype=torch.bool),
        "structural_type": torch.zeros(structural_positions, dtype=torch.long),
        "structural_parent": torch.zeros(structural_positions, dtype=torch.long),
        "structural_box": torch.zeros(structural_positions, BOX_VALUES),
        "structural_style": torch.zeros(structural_positions, STYLE_VALUES),
    }
    for position, identity in enumerate(supplied):
        (element,) = by_identity[identity]
        target["bound_mask"][position] = True
        target["bound_box"][position] = torch.tensor(box(element))
        target["bound_style"][position] = torch.tensor(style_values(element["style"]))
        target["bound_parent"][position] = index_of[element["parent"]]
    for position, element in enumerate(structural):
        target["structural_mask"][position] = True
        target["structural_type"][position] = STRUCTURAL_TYPES.index(element["type"])
        target["structural_parent"][position] = structural_positions if element["parent"] is None else index_of[element["parent"]]
        target["structural_box"][position] = torch.tensor(box(element))
        target["structural_style"][position] = torch.tensor(style_values(element["style"]))
    return target


@dataclass(frozen=True)
class Example:
    """One dataset record as the scene model meets it: what it is given, and,
    apart from that, what its output is compared with."""

    id: str
    inputs: dict[str, torch.Tensor]
    target: dict[str, torch.Tensor]


def example(record: Mapping[str, Any], vocabulary: Vocabulary, bound_positions: int, structural_positions: int) -> Example:
    """A dataset record's `inputs` and `target` fields, each encoded on its
    own. No other field of the record is read."""
    return Example(
        id=record["id"],
        inputs=encode_inputs(record["inputs"], vocabulary, bound_positions),
        target=encode_target(record["target"]["scene"], record["inputs"], bound_positions, structural_positions),
    )


def stack(items: Sequence[Mapping[str, torch.Tensor]], device: Any = "cpu") -> dict[str, torch.Tensor]:
    """Several frames' tensors as one batch on a device."""
    return {name: torch.stack([item[name] for item in items]).to(device) for name in items[0]}


# --- the network -----------------------------------------------------------------------


class SceneModel(nn.Module):
    """A transformer encoder over one sequence: the viewport, one token for
    each design factor, one for each token group of the visual preset, one for
    each bound position and one learned query for each structural slot. The
    output is read from the bound positions and the slots; padding is only
    ever an unused bound position, and no token attends to it."""

    def __init__(
        self,
        vocabulary: Vocabulary,
        d_model: int,
        layers: int,
        heads: int,
        feedforward: int,
        bound_positions: int = scene_schema.MAX_BOUND,
        structural_positions: int = scene_schema.MAX_STRUCTURAL,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.vocabulary = vocabulary
        self.bound_positions = bound_positions
        self.structural_positions = structural_positions
        self.architecture = {
            "d_model": d_model,
            "layers": layers,
            "heads": heads,
            "feedforward": feedforward,
            "dropout": dropout,
            "positions": {"bound": bound_positions, "structural": structural_positions},
        }

        self.identity = nn.Embedding(len(vocabulary.identity_kinds), d_model)
        self.position = nn.Embedding(bound_positions, d_model)
        self.role = nn.Embedding(len(vocabulary.roles), d_model)
        self.binding = nn.Embedding(len(vocabulary.binding_kinds), d_model)
        self.state = nn.Embedding(len(vocabulary.states), d_model)
        self.text = nn.Linear(2, d_model)
        relationship_targets = len(vocabulary.parts) + bound_positions
        self.relationship = nn.Embedding(1 + len(vocabulary.relations) * relationship_targets, d_model, padding_idx=0)
        self.viewport = nn.Linear(2, d_model)
        self.factor = nn.Embedding(vocabulary.factor_values, d_model)
        # One for each token group, in the vocabulary's order.
        self.preset = nn.ModuleList([nn.Linear(vocabulary.preset_numbers(group), d_model) for group in vocabulary.preset_tokens])
        self.slots = nn.Parameter(torch.randn(structural_positions, d_model) * 0.02)
        self.conditioning_positions = 1 + len(vocabulary.factors) + len(vocabulary.preset_tokens)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

        self.bound_box = nn.Linear(d_model, BOX_VALUES)
        self.bound_style = nn.Linear(d_model, STYLE_VALUES)
        self.bound_parent = nn.Linear(d_model, structural_positions)
        self.slot_presence = nn.Linear(d_model, 1)
        self.slot_type = nn.Linear(d_model, len(STRUCTURAL_TYPES))
        # A slot's parent is another slot, or none: the last choice.
        self.slot_parent = nn.Linear(d_model, structural_positions + 1)
        self.slot_box = nn.Linear(d_model, BOX_VALUES)
        self.slot_style = nn.Linear(d_model, STYLE_VALUES)

    def forward(self, inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Every element of the scene for each frame of the batch, in one pass.

        `inputs` is a batch of `encode_inputs`. Returns, for the bound
        positions, `bound_box`, `bound_style` and `bound_parent` (scores over
        the slots), and for the slots, `slot_presence` (a score; its sigmoid
        is the presence probability), `slot_type`, `slot_parent` (scores over
        the slots and, last, none), `slot_box` and `slot_style`. Numbers are
        in the normalised units of this module and are not clamped.
        """
        mask = inputs["bound_mask"]
        size = mask.shape[0]
        positions = torch.arange(self.bound_positions, device=mask.device)
        bound = (
            self.identity(inputs["identity"])
            + self.position(positions)
            + self.role(inputs["role"])
            + self.binding(inputs["binding"])
            + self.state(inputs["state"])
            + self.text(inputs["text"])
            + self.relationship(inputs["relationships"]).sum(dim=2)
        )
        conditioning = torch.cat(
            [
                self.viewport(inputs["viewport"]).unsqueeze(1),
                self.factor(inputs["factors"]),
                torch.stack([reader(inputs[preset_field(group)]) for reader, group in zip(self.preset, self.vocabulary.preset_tokens)], dim=1),
            ],
            dim=1,
        )
        slots = self.slots.unsqueeze(0).expand(size, -1, -1)
        tokens = torch.cat([conditioning, bound, slots], dim=1)

        first = self.conditioning_positions
        padding = torch.zeros(size, tokens.shape[1], dtype=torch.bool, device=tokens.device)
        padding[:, first : first + self.bound_positions] = ~mask

        encoded = self.norm(self.encoder(tokens, src_key_padding_mask=padding))
        bound_out = encoded[:, first : first + self.bound_positions]
        slot_out = encoded[:, first + self.bound_positions :]
        return {
            "bound_box": self.bound_box(bound_out),
            "bound_style": self.bound_style(bound_out),
            "bound_parent": self.bound_parent(bound_out),
            "slot_presence": self.slot_presence(slot_out).squeeze(-1),
            "slot_type": self.slot_type(slot_out),
            "slot_parent": self.slot_parent(slot_out),
            "slot_box": self.slot_box(slot_out),
            "slot_style": self.slot_style(slot_out),
        }


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
