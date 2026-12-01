"""The render loss: how far the picture of a predicted scene is from the picture of the true one.

Both pictures are drawn by the training renderer, never one by the runtime
renderer, so a difference between the two renderers cannot reach a gradient.
The loss is a per-pixel L1 with a weight for each pixel:

    L_render = sum over pixels of weight(pixel) * mean over the four channels of |predicted - true|

in the premultiplied RGBA the training renderer draws, at the scale the
training configuration gives. It is 0 for a prediction that is the target and
at most 1.

Pixel weights, by element region (`pixel_weights`). A scene's regions are its
viewport and the box of each element of the true scene. Every region weighs
the same, and a region's weight is spread evenly over its own pixels, a pixel
an edge crosses counting by the share of it inside. So the loss is the mean,
over the regions, of the mean absolute difference inside each: a button is
one region and the window's background is one region, however many pixels
either has. A pixel under several regions carries the weight of each. The
weights of a scene sum to 1 and come from the true scene alone; they carry no
gradient.

What is drawn for a prediction, and from what (`RenderLoss.of`). The picture's
discrete structure is the true scene's, and only numbers are the model's:

- **The elements and their drawing order are the true scene's tree**: a
  parent before its children, siblings as the scene lists them. Nothing is
  sorted by a predicted value, and the predicted type and parent are not read
  at all. They are trained by the structure loss only.
- **A bound element** is drawn with the box and style values the model wrote
  at its position, and with the text the application supplied.
- **A structural element** is drawn with the box and style values of the slot
  the structure loss's minimum-cost assignment gave it.
- **Presence is an opacity multiplier.** A slot's presence probability, the
  sigmoid of its score, multiplies the opacity of what the slot draws. This is
  a relaxation: a scene either holds a structural element or does not, and a
  half-present element is drawn half transparent so that the picture can say
  which way presence should move.
- **A slot no structural element was given** is drawn too, after everything
  else, in the order of the slots, with its presence probability as its
  opacity multiplier: a slot that should hold nothing shows, and the picture
  pushes its presence down. Such a slot is left out when its presence
  probability is below `PHANTOM_LEAST`, where it cannot change any pixel by
  half a level of 255.

Further relaxations and limits, each also in `RELAXATIONS`:

- Colour channels and opacity are kept in 0 to 1 for drawing. A value the
  model writes outside that range is drawn at the bound and receives no
  gradient from the picture; the structure loss brings it back.
- Which of the font's nine weights a text is drawn in is the true scene's.
  The type weight is font choice, receives no gradient, and is trained by the
  structure loss only.
- The training renderer's own limits hold (`training_renderer.LIMITS`): an
  element is pulled toward its target only from pixels where the two pictures
  differ, a text along its line only from about a stroke's width.
- An element's shadow is the one its elevation casts in the training
  renderer (`training_renderer.shadow_of`), on both sides, as it is. That
  shadow fades in below one unit of elevation, in both renderers (issue
  #51), so an elevation a hair above zero, as a scene model writes for about
  half the elements whose true elevation is zero, draws next to nothing and
  the picture pushes it down. Until issue #51 the fade was a relaxation of
  this loss alone.
- An elevation at or below zero casts no shadow and receives no gradient
  from the picture: the picture cannot say that a shadow should appear, and
  the structure loss has to lift the element first.
- A shadow falls outside its element's box. It has no region of its own: its
  pixels weigh what the regions under them weigh, the parent's and the
  viewport's.

Only a checked renderer. `vouch` reads a `renderer check` record and refuses
unless the check passed, is of the stage of the training renderer that is
loaded and of its source file as it is (`training_renderer.source_sha256`),
verified every cell of every primitive drawn here, held a shadow that fades in
(`fade_checked`), and ran at the scale asked for. `training.run` calls it before a step is taken. A record written before
the training renderer's file last changed does not vouch: the check is run
again and a new version of the training configuration names its record.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from core_ultra import scene as scene_schema
from core_ultra import scene_model, training_renderer

# The primitives of the scene schema this loss has the training renderer draw.
DRAWS = ("rounded rectangle with fill and opacity", "border", "text", "shadow")
# The fields of the scene model's output the picture is drawn from. The three
# others (`bound_parent`, `slot_type`, `slot_parent`) are never read here.
READS = ("bound_box", "bound_style", "slot_presence", "slot_box", "slot_style")
# A slot that was given no structural element is drawn only from this presence
# probability up: below it, it cannot change a pixel by half a level of 255.
PHANTOM_LEAST = 1 / 510

RELAXATIONS = (
    "Presence enters the picture as an opacity multiplier: a slot's presence probability, the sigmoid of its score, "
    "multiplies the opacity of what the slot draws. A scene holds a structural element or it does not; a "
    "half-present one is drawn half transparent.",
    "The elements drawn and their drawing order are the true scene's tree. The predicted type and parent are not "
    "read; they are trained by the structure loss only.",
    "A structural element is drawn from the slot the structure loss's minimum-cost assignment gave it. No gradient "
    "passes through the assignment.",
    "A slot that was given no structural element is drawn after everything else, in the order of the slots, with "
    f"its presence probability as its opacity multiplier, and left out below a presence probability of 1/{round(1 / PHANTOM_LEAST)}.",
    "Colour channels and opacity are kept in 0 to 1 for drawing; outside that range a value receives no gradient "
    "from the picture.",
    "A text is drawn in the true scene's type weight, with the text the application supplied. The type weight "
    "receives no gradient from the picture.",
    "An element's shadow is the one its elevation casts in the training renderer. An elevation at or below zero "
    "casts no shadow and receives no gradient from the picture; the structure loss has to lift the element first.",
    "Pixel weights come from the true scene's boxes and carry no gradient. A shadow falls outside its element's "
    "box and has no region of its own.",
)

_COLOURS = 4 * len(scene_schema.COLOUR_FIELDS)


class CheckError(ValueError):
    """The renderer check named cannot vouch for the training renderer as it
    would be used. `problems` lists why."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = tuple(problems)
        super().__init__("; ".join(self.problems))


class NotDrawable(ValueError):
    """A dataset record's true scene cannot be made into a picture's plan."""


# What a check that vouches does and does not tie a run to, as a training
# record says it (issue #52).
VOUCHES_FOR = (
    "the training renderer's own source file, src/core_ultra/training_renderer.py, by its hash, and a check configuration "
    "with a shadow that fades in. Not hashed: typography.py and scene.py, which the training renderer draws with; a change "
    "to either leaves this record vouching. Not compared: the environment the check ran in, which is recorded beside the "
    "run's (same_environment_as_this_run)."
)


def vouch(check: Any, scale: float) -> dict[str, Any]:
    """Whether this `renderer check` record lets the render loss be used at
    this scale. Returns what the record says of itself; raises `CheckError`
    with every reason it does not vouch.

    A stage of the training renderer is used in training only after its
    checks pass: the record must be a passed check of the stage that is loaded
    now and of its source file as it is now, with every cell of every
    primitive in `DRAWS` verified, run at `scale`. The source is told by its
    hash, so a record of a check made before the file changed does not vouch,
    whatever changed: what is drawn, or a comment.

    The hash is of that one file. The modules it draws with, `typography`
    and `scene`, are not part of it, and the environment the check ran in is
    returned and not compared: `VOUCHES_FOR` says so in every training
    record. The check's configuration must hold a shadow that fades in
    (`fade_checked`).
    """
    if not isinstance(check, Mapping) or check.get("kind") != "renderer-check":
        raise CheckError(["it is not a renderer check record"])
    problems = []
    if check.get("passed") is not True:
        problems.append("the check did not pass")
    stage = check.get("training_renderer_stage")
    if stage != training_renderer.STAGE:
        problems.append(f"it checked stage {stage!r} of the training renderer; the training renderer loaded is at stage {training_renderer.STAGE}")
    source, loaded = check.get("training_renderer_sha256"), training_renderer.source_sha256()
    if source is None:
        problems.append(
            "it does not say which source of the training renderer it checked, as a record written before issue #51 does not; "
            f"the source file loaded has SHA-256 {loaded}"
        )
    elif source != loaded:
        problems.append(f"it checked a training renderer whose source file has SHA-256 {source}; the one loaded has {loaded}")
    rows = {row.get("primitive"): row for row in check.get("support_matrix") or [] if isinstance(row, Mapping)}
    for primitive in DRAWS:
        row = rows.get(primitive)
        if row is None or row.get("drawn") is not True or row.get("drawn_verified") is not True:
            problems.append(f"it does not verify that {primitive} is drawn")
            continue
        unverified = [str(cell.get("attribute")) for cell in row.get("attributes") or [] if cell.get("verified") is not True]
        if unverified or not row.get("attributes"):
            problems.append(f"it leaves cells of {primitive} unverified: {', '.join(unverified) or 'all of them'}")
    if not fade_checked(check.get("config")):
        problems.append(
            f"its configuration holds no scene with an elevation between zero and {training_renderer.SHADOW_FULL_FROM:g}, where a shadow fades in, "
            "so it did not check the fade"
        )
    scales = (check.get("config") or {}).get("scales") or []
    if not any(isinstance(checked, (int, float)) and float(checked) == float(scale) for checked in scales):
        problems.append(f"it ran at the scales {', '.join(f'{checked:g}' for checked in scales) or 'none'}, not at {scale:g}")
    if problems:
        raise CheckError(problems)
    return {
        "created_at": check.get("created_at"),
        "training_renderer_stage": stage,
        "training_renderer_sha256": source,
        "configuration": {"name": check["config"].get("name"), "version": check["config"].get("version"), "sha256": check.get("config_sha256")},
        "scales_checked": list(scales),
        "environment_id": (check.get("doctor") or {}).get("environment_id"),
        "vouches_for": VOUCHES_FOR,
        "verified": list(DRAWS),
        "not_drawn": list(check.get("not_drawn") or []),
    }


def fade_checked(configuration: Any) -> bool:
    """Whether a check configuration holds a scene about the shadow with an
    elevation above zero and below the one a shadow is full from: only such a
    scene draws the fade and differences the elevation through it."""
    scenes = configuration.get("scenes") if isinstance(configuration, Mapping) else None
    for entry in scenes if isinstance(scenes, list) else []:
        if not isinstance(entry, Mapping) or entry.get("primitive") != "shadow":
            continue
        for element in entry.get("elements") or []:
            elevation = element.get("elevation") if isinstance(element, Mapping) else None
            if isinstance(elevation, (int, float)) and not isinstance(elevation, bool) and 0 < elevation < training_renderer.SHADOW_FULL_FROM:
                return True
    return False


def drawing_order(scene: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """A scene's elements in drawing order, as `core_ultra.scene` orders a
    validated scene: a parent before its children, siblings in the order the
    scene lists them. Raises `NotDrawable` when they are not one tree."""
    elements = scene.get("elements") if isinstance(scene, Mapping) else None
    if not isinstance(elements, list) or not elements:
        raise NotDrawable("the target is not a scene")
    by_id = {element["id"]: element for element in elements}
    children: dict[Any, list[Any]] = {element["id"]: [] for element in elements}
    roots = [element["id"] for element in elements if element["parent"] is None]
    for element in elements:
        if element["parent"] is not None:
            if element["parent"] not in children:
                raise NotDrawable(f"the parent of {element['id']} is not an element of the scene")
            children[element["parent"]].append(element["id"])
    if len(roots) != 1 or len(by_id) != len(elements):
        raise NotDrawable("the scene's elements are not one tree")
    ordered, pending = [], [roots[0]]
    while pending:
        current = pending.pop()
        ordered.append(by_id[current])
        pending.extend(reversed(children[current]))
    if len(ordered) != len(elements):
        raise NotDrawable("the scene's elements are not one tree")
    return ordered


def image_size(viewport: tuple[float, float], scale: float) -> tuple[int, int]:
    """The height and width in pixels of the training renderer's image."""
    return math.ceil(viewport[1] * scale - 1e-9), math.ceil(viewport[0] * scale - 1e-9)


def _region_covers(scene: Mapping[str, Any], scale: float) -> tuple[Tensor, Tensor]:
    """For the viewport and each element's box with any area in the image:
    the share of each pixel row inside it, (regions, height), and of each
    pixel column, (regions, width), each row summing to 1."""
    viewport = (float(scene["viewport"]["width"]), float(scene["viewport"]["height"]))
    height, width = image_size(viewport, scale)
    boxes = [(0.0, 0.0, viewport[0], viewport[1])] + [
        (element["box"]["x"], element["box"]["y"], element["box"]["width"], element["box"]["height"]) for element in scene["elements"]
    ]
    box = torch.tensor(boxes, dtype=torch.float64) * scale

    def cover(start: Tensor, length: Tensor, pixels: int) -> Tensor:
        edge = torch.arange(pixels, dtype=torch.float64)
        return (torch.minimum(start + length, edge + 1) - torch.maximum(start, edge)).clamp(0, 1)

    down = cover(box[:, 1:2], box[:, 3:4], height)
    across = cover(box[:, 0:1], box[:, 2:3], width)
    held = (down.sum(1) > 0) & (across.sum(1) > 0)
    down, across = down[held], across[held]
    return down / down.sum(1, keepdim=True), across / across.sum(1, keepdim=True)


def pixel_weights(scene: Mapping[str, Any], scale: float) -> Tensor:
    """The weight of every pixel of a true scene's picture, (height, width),
    in 64-bit floats, summing to 1: each region's equal share spread evenly
    over the region's pixels."""
    return _weights_of(*_region_covers(scene, scale))


def _weights_of(down: Tensor, across: Tensor) -> Tensor:
    """The one rule of the pixel weights, from the regions' covers of the
    rows and of the columns: each region's cover of a pixel, normalised over
    the region, summed over the regions and divided by how many there are."""
    return down.T @ across / down.shape[0]


@dataclass(frozen=True)
class Plan:
    """What one dataset record fixes of its pictures: nothing here is the
    model's.

    - `viewport`: the scene's width and height in viewport units;
    - `source`: for each drawn element, in drawing order, where its numbers
      are among the bound positions followed by the target's structural
      elements;
    - `structural`: whether each is a structural element;
    - `texts`: for each, the supplied text as `(text, role, type weight)`, or
      None for an element without text;
    - `down`, `across`: the regions' covers of the pixel rows and columns
      (`pixel_weights` is their product).
    """

    viewport: tuple[float, float]
    source: Tensor
    structural: Tensor
    texts: tuple[tuple[str, str, float] | None, ...]
    down: Tensor
    across: Tensor

    @property
    def regions(self) -> int:
        return self.down.shape[0]


def plan(scene: Mapping[str, Any], inputs: Mapping[str, Any], bound_positions: int, scale: float) -> Plan:
    """The plan of one dataset record's pictures: its true scene, and the model inputs
    that say which position each bound element has. The correspondence is
    `scene_model.encode_target`'s: a bound element by identity, a structural
    element by its place among the scene's structural elements."""
    ordered = drawing_order(scene)
    position_of = {element["identity"]: index for index, element in enumerate(inputs["bound_elements"])}
    structural_of = {element["id"]: index for index, element in enumerate(e for e in scene["elements"] if e["type"] != scene_schema.BOUND_TYPE)}
    source, texts = [], []
    for element in ordered:
        if element["type"] == scene_schema.BOUND_TYPE:
            identity = element["bound"]["identity"]
            if identity not in position_of:
                raise NotDrawable(f"the target holds {identity!r}, which the model inputs do not supply")
            source.append(position_of[identity])
            texts.append((element["bound"]["text"], element["bound"]["role"], float(element["style"]["type_weight"])))
        else:
            source.append(bound_positions + structural_of[element["id"]])
            texts.append(None)
    down, across = _region_covers(scene, scale)
    return Plan(
        viewport=(float(scene["viewport"]["width"]), float(scene["viewport"]["height"])),
        source=torch.tensor(source, dtype=torch.long),
        structural=torch.tensor([element["type"] != scene_schema.BOUND_TYPE for element in ordered]),
        texts=tuple(texts),
        down=down.float(),
        across=across.float(),
    )


class RenderLoss:
    """The render loss of a dataset's records, one record at a time.

    `plans` has one `Plan` for each record and `target` is the records'
    targets stacked (`scene_model.encode_target`), in the same order. Pictures
    are drawn at `scale` pixels to the viewport unit on `device`, in 32-bit
    floats. The picture of each true scene is drawn once, by `prepare`, from
    the encoded target through the same code that draws a prediction, and kept
    on the CPU.
    """

    def __init__(self, plans: Sequence[Plan], target: Mapping[str, Tensor], scale: float, device: Any = "cpu") -> None:
        self.plans = tuple(plans)
        self.scale = float(scale)
        self.device = torch.device(device)
        self.bound_positions = target["bound_box"].shape[1]
        self._target = {name: target[name].to(self.device) for name in ("bound_box", "bound_style", "structural_box", "structural_style")}
        self._plans = [
            Plan(item.viewport, item.source.to(self.device), item.structural.to(self.device), item.texts, item.down.to(self.device), item.across.to(self.device))
            for item in self.plans
        ]
        self._texts: dict[tuple[str, str, float], training_renderer.Text | None] = {}
        self._pictures: list[Tensor | None] = [None] * len(self.plans)
        number_scale = torch.ones(scene_model.STYLE_VALUES - _COLOURS)
        for place, name in enumerate(scene_schema.NUMBER_FIELDS):
            number_scale[place] = scene_model.STYLE_SCALE[name]
        self._number_scale = number_scale.to(self.device)

    # --- what is drawn -------------------------------------------------------------------

    def _text(self, supplied: tuple[str, str, float] | None) -> training_renderer.Text | None:
        if supplied is None:
            return None
        if supplied not in self._texts:
            self._texts[supplied] = training_renderer.text_of(*supplied, torch.float32, self.device)
        return self._texts[supplied]

    def _elements(self, record: int, box: Tensor, style: Tensor, presence: Tensor | None, texts: Sequence[tuple[str, str, float] | None]) -> training_renderer.Elements:
        """Elements in drawing order from their numbers in the scene model's
        units: `box` (N, 4) as shares of the viewport, `style` (N, style
        values), `presence` (N) or None for all present."""
        wide, high = self._plans[record].viewport
        size = torch.tensor([wide, high, wide, high], dtype=box.dtype, device=box.device)
        colours = style[:, :_COLOURS].clamp(0, 1).view(-1, len(scene_schema.COLOUR_FIELDS), 4)
        numbers = style[:, _COLOURS:] * self._number_scale
        number = {name: numbers[:, place] for place, name in enumerate(scene_schema.NUMBER_FIELDS)}
        colour = {name: colours[:, place] for place, name in enumerate(scene_schema.COLOUR_FIELDS)}
        opacity = number["opacity"].clamp(0, 1)
        return training_renderer.Elements(
            box=box * size,
            fill=colour["fill"],
            corner_radius=number["corner_radius"],
            opacity=opacity if presence is None else opacity * presence,
            border_colour=colour["border_colour"],
            border_width=number["border_width"],
            text_colour=colour["text_colour"],
            type_size=number["type_size"],
            text=tuple(self._text(supplied) for supplied in texts),
            **training_renderer.shadow_of(number["elevation"]),
        )

    def _draw(self, record: int, elements: training_renderer.Elements) -> Tensor:
        return training_renderer.draw(elements, self._plans[record].viewport, self.scale)

    def true_elements(self, record: int) -> training_renderer.Elements:
        """The record's true scene as the training renderer's elements, from
        its encoded target."""
        item = self._plans[record]
        box = torch.cat([self._target["bound_box"][record], self._target["structural_box"][record]])[item.source]
        style = torch.cat([self._target["bound_style"][record], self._target["structural_style"][record]])[item.source]
        return self._elements(record, box, style, None, item.texts)

    def predicted_elements(self, output: Mapping[str, Tensor], slot_of: Tensor, position: int, record: int) -> training_renderer.Elements:
        """The model's output for one record as the training renderer's
        elements. `output` is a batch of `SceneModel.forward`, `slot_of` the
        structure loss's assignment for that batch, and `position` the place
        in the batch of dataset record `record`."""
        item = self._plans[record]
        slots = output["slot_presence"].shape[1]
        given = slot_of[position].to(self.device)
        # A structural element's numbers are its slot's.
        element = (item.source - self.bound_positions).clamp(min=0)
        index = torch.where(item.structural, self.bound_positions + given[element], item.source)
        probability = torch.sigmoid(output["slot_presence"][position])
        # The slots no structural element was given, from the least presence up.
        taken = torch.zeros(slots, dtype=torch.bool, device=self.device)
        taken[given[element[item.structural]]] = True
        phantoms = torch.nonzero(~taken & (probability.detach() >= PHANTOM_LEAST)).flatten() + self.bound_positions
        index = torch.cat([index, phantoms])
        presence = torch.cat([torch.ones(self.bound_positions, dtype=probability.dtype, device=self.device), probability])[index]
        box = torch.cat([output["bound_box"][position], output["slot_box"][position]])[index]
        style = torch.cat([output["bound_style"][position], output["slot_style"][position]])[index]
        return self._elements(record, box, style, presence, item.texts + (None,) * len(phantoms))

    # --- the loss ------------------------------------------------------------------------

    def picture(self, record: int) -> Tensor:
        """The training renderer's image of the record's true scene, on the
        CPU. Drawn once and kept."""
        kept = self._pictures[record]
        if kept is None:
            with torch.no_grad():
                kept = self._draw(record, self.true_elements(record)).cpu()
            self._pictures[record] = kept
        return kept

    def prepare(self) -> dict[str, Any]:
        """Draw every true scene's picture now. Returns how many, and their bytes."""
        pictures = [self.picture(record) for record in range(len(self.plans))]
        return {"pictures": len(pictures), "bytes": sum(picture.numel() * picture.element_size() for picture in pictures)}

    def weights(self, record: int) -> Tensor:
        """The record's pixel weights on the device, (height, width)."""
        item = self._plans[record]
        return _weights_of(item.down, item.across)

    def compare(self, record: int, image: Tensor) -> Tensor:
        """The render loss of an image against the record's true picture."""
        difference = (image - self.picture(record).to(self.device)).abs().mean(dim=-1)
        return (difference * self.weights(record)).sum()

    def of(self, output: Mapping[str, Tensor], slot_of: Tensor, position: int, record: int) -> tuple[Tensor, int]:
        """The render loss of the model's output for one record, and how many
        elements were drawn for it. Gradients reach the fields in `READS`."""
        elements = self.predicted_elements(output, slot_of, position, record)
        return self.compare(record, self._draw(record, elements)), elements.box.shape[0]

    def measure(self, output: Mapping[str, Tensor], slot_of: Tensor) -> list[float]:
        """The render loss of every record, for an output of all the records
        in order. No gradient is kept."""
        with torch.no_grad():
            moved = {name: output[name].to(self.device) for name in READS}
            return [float(self.of(moved, slot_of, record, record)[0]) for record in range(len(self.plans))]
