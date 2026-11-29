"""The structure loss: how far a predicted scene is from the true scene, field by field.

It supervises the fields the scene model predicts and nothing else. There is no
term for text or for an action binding, because the model does not write them.

| Term | Compares | Kind | Counted over |
| --- | --- | --- | --- |
| `bound_box` | a bound element's box, as shares of the viewport | mean absolute difference | supplied bound elements |
| `bound_style` | its style values, each divided by its scale | mean absolute difference | supplied bound elements |
| `bound_parent` | its parent among the structural slots | classification | supplied bound elements |
| `slot_presence` | whether a slot holds a structural element | classification, present or absent | every slot |
| `slot_type` | a present slot's type | classification | structural elements of the target |
| `slot_parent` | a present slot's parent: another slot, or none | classification | structural elements of the target |
| `slot_box` | a present slot's box | mean absolute difference | structural elements of the target |
| `slot_style` | a present slot's style values | mean absolute difference | structural elements of the target |

Each term is a mean over what it is counted over in the whole batch, so an
unused bound position and a slot that holds nothing add nothing to the terms
they are not counted in: padding is masked. The loss is the weighted sum of the
terms. Numbers are compared in the normalised units of
`core_ultra.scene_model`, so a box and a colour lie in comparable ranges.

Correspondence is fixed.

- **Bound elements match by identity.** Output position `i` is the bound
  element at position `i` of the model inputs, and its target is the scene
  element that carries the same identity (`scene_model.encode_target`).
- **Structural slots match targets by a minimum-cost assignment, for each
  example.** The order in which a scene lists its structural elements means
  nothing, and neither does the number of a slot. Each structural element of
  the target is given one slot, no slot is given two, and the assignment
  chosen is the one for which the presence, type, box and style terms are
  smallest (`minimum_cost_assignment`). Listing the same structural elements
  in another order therefore costs nothing.
- **A parent's target follows the assignment.** A parent is named by slot, so
  once the target's structural elements have their slots, the target parent
  of an element is the slot its true parent was given. The two parent terms
  are not part of the assignment's cost, because they depend on the
  assignment itself; with them the problem would no longer be a minimum-cost
  assignment.

The assignment is a discrete choice. It is computed from values detached from
the graph, on the CPU, and no gradient passes through it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch.nn import functional as F

TERMS = (
    "bound_box", "bound_style", "bound_parent",
    "slot_presence", "slot_type", "slot_parent", "slot_box", "slot_style",
)  # fmt: skip
# The terms a slot's match with a structural element changes.
ASSIGNED_TERMS = ("slot_presence", "slot_type", "slot_box", "slot_style")


def minimum_cost_assignment(cost: Sequence[Sequence[float]]) -> list[int]:
    """For each row, the column it is given, so that no column is given twice
    and the sum of the chosen costs is the least possible.

    `cost[row][column]` is finite and there are at least as many columns as
    rows. This is the Hungarian method with potentials, exact, in time
    rows x rows x columns.
    """
    rows = len(cost)
    if rows == 0:
        return []
    columns = len(cost[0])
    if columns < rows:
        raise ValueError(f"{rows} rows cannot each be given one of {columns} columns")
    infinity = float("inf")
    # Row and column 0 are a sentinel; the rest are numbered from 1.
    row_potential = [0.0] * (rows + 1)
    column_potential = [0.0] * (columns + 1)
    row_of = [0] * (columns + 1)
    way = [0] * (columns + 1)
    for row in range(1, rows + 1):
        row_of[0] = row
        column = 0
        least = [infinity] * (columns + 1)
        used = [False] * (columns + 1)
        while True:
            used[column] = True
            current, delta, following = row_of[column], infinity, 0
            for other in range(1, columns + 1):
                if used[other]:
                    continue
                reduced = cost[current - 1][other - 1] - row_potential[current] - column_potential[other]
                if reduced < least[other]:
                    least[other], way[other] = reduced, column
                if least[other] < delta:
                    delta, following = least[other], other
            for other in range(columns + 1):
                if used[other]:
                    row_potential[row_of[other]] += delta
                    column_potential[other] -= delta
                else:
                    least[other] -= delta
            column = following
            if row_of[column] == 0:
                break
        while column:
            previous = way[column]
            row_of[column] = row_of[previous]
            column = previous
    assigned = [0] * rows
    for column in range(1, columns + 1):
        if row_of[column]:
            assigned[row_of[column] - 1] = column - 1
    return assigned


@dataclass(frozen=True)
class StructureLoss:
    """The loss, its terms before weighting, and the slot each structural
    element of each target was given (`slot_of[example, element]`; a row's
    entries beyond the target's structural elements mean nothing)."""

    total: torch.Tensor
    terms: dict[str, torch.Tensor]
    slot_of: torch.Tensor


def structure_loss(
    output: Mapping[str, torch.Tensor],
    target: Mapping[str, torch.Tensor],
    weights: Mapping[str, float] | None = None,
) -> StructureLoss:
    """The structure loss of a batch of outputs of `SceneModel.forward` against
    a batch of `scene_model.encode_target`.

    `weights` gives each term's weight; a term it does not name has weight 1.
    """
    weights = {term: 1.0 for term in TERMS} | dict(weights or {})
    bound = target["bound_mask"]
    present = target["structural_mask"]
    size, slots = output["slot_presence"].shape
    elements = present.shape[1]
    bound_count = bound.sum().clamp(min=1)
    structural_count = present.sum().clamp(min=1)

    # What giving slot s to structural element e would add to the loss:
    # cost[example, e, s]. Presence: a matched slot pays for "present" in place
    # of "absent", and that difference is minus its score.
    with torch.no_grad():
        log_type = F.log_softmax(output["slot_type"], dim=-1)
        type_cost = -log_type.unsqueeze(1).expand(size, elements, slots, -1).gather(
            3, target["structural_type"].view(size, elements, 1, 1).expand(size, elements, slots, 1)
        ).squeeze(3)
        box_cost = (output["slot_box"].unsqueeze(1) - target["structural_box"].unsqueeze(2)).abs().mean(dim=-1)
        style_cost = (output["slot_style"].unsqueeze(1) - target["structural_style"].unsqueeze(2)).abs().mean(dim=-1)
        presence_cost = -output["slot_presence"].unsqueeze(1).expand(size, elements, slots)
        cost = (
            weights["slot_type"] * type_cost / structural_count
            + weights["slot_box"] * box_cost / structural_count
            + weights["slot_style"] * style_cost / structural_count
            + weights["slot_presence"] * presence_cost / (size * slots)
        )
        rows = cost.cpu().tolist()
        counts = present.sum(dim=1).cpu().tolist()
        assigned = [minimum_cost_assignment(rows[index][:count]) + [0] * (elements - count) for index, count in enumerate(counts)]
        slot_of = torch.tensor(assigned, dtype=torch.long, device=present.device).view(size, elements)

    def at_assigned(values: torch.Tensor) -> torch.Tensor:
        """A slot output, read at the slot each structural element was given."""
        index = slot_of.view(size, elements, *([1] * (values.dim() - 2))).expand(size, elements, *values.shape[2:])
        return values.gather(1, index)

    def mean(values: torch.Tensor, mask: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
        return (values * mask).sum() / count

    def classification(scores: torch.Tensor, choice: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(scores.flatten(0, 1), choice.flatten(), reduction="none").view(choice.shape)

    def difference(written: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
        return (written - true).abs().mean(dim=-1)

    # A parent is a slot: the one its true parent was given, or none (the last choice).
    bound_parent = slot_of.gather(1, target["bound_parent"].clamp(max=elements - 1))
    has_parent = target["structural_parent"] < elements
    slot_parent = torch.where(has_parent, slot_of.gather(1, target["structural_parent"].clamp(max=elements - 1)), torch.full_like(slot_of, slots))
    # Each structural element adds one at its slot; an entry beyond them adds nothing.
    is_present = torch.zeros(size, slots, device=present.device).scatter_add_(1, slot_of, present.float())

    terms = {
        "bound_box": mean(difference(output["bound_box"], target["bound_box"]), bound, bound_count),
        "bound_style": mean(difference(output["bound_style"], target["bound_style"]), bound, bound_count),
        "bound_parent": mean(classification(output["bound_parent"], bound_parent), bound, bound_count),
        "slot_presence": F.binary_cross_entropy_with_logits(output["slot_presence"], is_present),
        "slot_type": mean(classification(at_assigned(output["slot_type"]), target["structural_type"]), present, structural_count),
        "slot_parent": mean(classification(at_assigned(output["slot_parent"]), slot_parent), present, structural_count),
        "slot_box": mean(difference(at_assigned(output["slot_box"]), target["structural_box"]), present, structural_count),
        "slot_style": mean(difference(at_assigned(output["slot_style"]), target["structural_style"]), present, structural_count),
    }
    total = sum(weights[term] * terms[term] for term in TERMS)
    return StructureLoss(total=total, terms=terms, slot_of=slot_of)
