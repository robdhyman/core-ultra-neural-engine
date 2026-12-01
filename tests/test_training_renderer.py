"""Tests of the training renderer, through its public draw function only.

Every test draws with `training_renderer.draw` (and reads a scene with
`elements_of`, a string with `text_of`, an elevation with `shadow_of`, or an
image with `to_rgba8`). The
judges are not the renderer: finite differences taken here, the runtime
renderer's image of the same scene, and cover counted from sample points by
this file.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from core_ultra import runtime_renderer, training_renderer, typography
from core_ultra import scene as scene_schema
from core_ultra.documents_adapter import BoundElement
from core_ultra.training_renderer import Elements, Text, draw, elements_of, shadow_of, text_of, to_rgba8

F64 = torch.float64
ATTRIBUTES = ("box", "fill", "corner_radius", "opacity")
needs_apple_gpu = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="PyTorch reports no usable Apple GPU")


def elements(*rows: tuple[list[float], list[float], float, float], dtype=F64, device="cpu") -> Elements:
    """Elements from (box, fill, corner radius, opacity) rows, in the order given."""
    return Elements(
        box=torch.tensor([row[0] for row in rows], dtype=dtype, device=device),
        fill=torch.tensor([row[1] for row in rows], dtype=dtype, device=device),
        corner_radius=torch.tensor([row[2] for row in rows], dtype=dtype, device=device),
        opacity=torch.tensor([row[3] for row in rows], dtype=dtype, device=device),
    )


def scene_of(viewport: tuple[float, float], *rows: tuple[list[float], list[float], float, float]) -> scene_schema.Scene:
    """A validated scene of structural elements: the first row is the root, the rest its children."""
    candidate = {
        "kind": "scene",
        "schema_version": 1,
        "viewport": {"width": viewport[0], "height": viewport[1]},
        "elements": [
            {
                "id": f"e{index}",
                "type": "surface" if index == 0 else "panel",
                "parent": None if index == 0 else "e0",
                "box": dict(zip(("x", "y", "width", "height"), box)),
                "style": {
                    "fill": fill,
                    "text_colour": [0, 0, 0, 1],
                    "border_colour": [0, 0, 0, 0],
                    "border_width": 0,
                    "corner_radius": radius,
                    "elevation": 0,
                    "opacity": opacity,
                    "type_size": 15,
                    "type_weight": 400,
                },
            }
            for index, (box, fill, radius, opacity) in enumerate(rows)
        ],
    }
    return scene_schema.validate(candidate, [], viewport)


def leaves(given: Elements) -> list[torch.Tensor]:
    return [getattr(given, name).detach().clone().requires_grad_(True) for name in ATTRIBUTES]


def central_differences(scalar, tensors: list[torch.Tensor], step: float = 1e-5) -> list[torch.Tensor]:
    """The gradient of `scalar(tensors)` in every number, one number at a time."""
    found = []
    with torch.no_grad():
        for position, tensor in enumerate(tensors):
            gradient = torch.zeros_like(tensor)
            for index in range(tensor.numel()):
                ends = []
                for sign in (1, -1):
                    nudged = tensor.detach().clone()
                    nudged.view(-1)[index] += sign * step
                    ends.append(scalar([*tensors[:position], nudged, *tensors[position + 1 :]]))
                gradient.view(-1)[index] = (ends[0] - ends[1]) / (2 * step)
            found.append(gradient)
    return found


def premultiplied(rgba8: np.ndarray) -> np.ndarray:
    """The runtime renderer's 8-bit image with colour premultiplied, in levels of 255."""
    rgba = rgba8.astype(np.float64)
    return np.concatenate([rgba[..., :3] * rgba[..., 3:] / 255, rgba[..., 3:]], axis=-1)


def counted_cover(box: list[float], radius: float, viewport: tuple[int, int], side: int = 32) -> np.ndarray:
    """How much of each pixel a rounded rectangle covers, counted from side by side sample points."""
    width, height = viewport
    xs = (np.arange(width * side) + 0.5) / side
    ys = (np.arange(height * side) + 0.5) / side
    left, top, wide, high = box
    dx = np.abs(xs - (left + wide / 2))[None, :] - (wide / 2 - radius)
    dy = np.abs(ys - (top + high / 2))[:, None] - (high / 2 - radius)
    inside = (dx <= radius) & (dy <= radius) & ~((dx > 0) & (dy > 0) & (dx**2 + dy**2 > radius**2))
    return inside.reshape(height, side, width, side).mean(axis=(1, 3))


# Numbers chosen so that no edge and no corner's centre falls on a pixel's
# boundary or centre, where a gradient is one-sided.
OVERLAPPING = (
    ([1.37, 0.83, 36.21, 26.12], [0.93, 0.94, 0.9, 0.95], 3.3, 0.97),
    ([4.31, 3.72, 18.44, 13.27], [0.9, 0.4, 0.2, 0.6], 4.1, 0.9),
    ([12.53, 8.26, 20.18, 15.09], [0.2, 0.5, 0.9, 0.5], 6.2, 0.7),
    ([16.42, 11.63, 9.75, 6.36], [0.15, 0.7, 0.45, 0.96], 1.4, 0.93),
)
PAST_THE_VIEWPORT = (
    ([-5.42, 6.37, 14.81, 10.26], [0.9, 0.3, 0.3, 0.9], 3.2, 0.9),
    ([13.33, -4.61, 12.72, 10.44], [0.3, 0.9, 0.3, 0.9], 2.6, 0.9),
    ([31.27, 20.66, 13.38, 11.73], [0.3, 0.3, 0.9, 0.9], 4.1, 0.9),
)
VIEWPORT = (40, 28)


# --- what is drawn ---------------------------------------------------------------


def test_the_image_has_the_size_the_runtime_renderer_gives_the_same_scene():
    scene = scene_of((40.5, 28.25), ([0, 0, 40.5, 28.25], [1, 1, 1, 1], 0, 1))
    for scale in (1.0, 2.0, 0.5, 1.5):
        ours = draw(elements_of(scene), (40.5, 28.25), scale)
        assert tuple(ours.shape) == runtime_renderer.draw(scene, scale).shape


def test_square_boxes_on_whole_numbers_are_the_runtime_renderers_pixels():
    scene = scene_of(
        (40, 28),
        ([0, 0, 40, 28], [1.0, 1.0, 1.0, 1], 0, 1),
        ([0, 0, 40, 6], [0.2, 0.4, 0.6, 1], 0, 1),
        ([4, 10, 20, 12], [0.8, 0.6, 0.4, 1], 0, 1),
        ([24, 10, 1, 12], [0.0, 0.0, 0.0, 1], 0, 1),
    )
    for scale in (1.0, 2.0):
        ours = to_rgba8(draw(elements_of(scene, F64), (40, 28), scale))
        theirs = runtime_renderer.draw(scene, scale)
        assert ours.dtype == theirs.dtype and ours.shape == theirs.shape
        assert np.abs(ours.astype(int) - theirs.astype(int)).max() <= 1


def test_boxes_without_a_corner_radius_agree_with_the_runtime_renderer_however_thin():
    scene = scene_of(
        (48, 36),
        ([0, 0, 48, 36], [0.95, 0.95, 0.9, 1], 0, 1),
        ([5.3, 4.7, 20.4, 12.2], [0.2, 0.4, 0.8, 0.8], 0, 0.9),
        ([10.6, 9.2, 22.3, 14.8], [0.9, 0.3, 0.2, 0.5], 0, 1),
        ([4.25, 30.3, 30.0, 0.4], [0, 0, 0, 1], 0, 1),
        ([40.35, 6.5, 0.3, 20.0], [0, 0, 0, 1], 0, 1),
    )
    for scale in (1.0, 2.0, 0.5):
        ours = draw(elements_of(scene, F64), (48, 36), scale).numpy() * 255
        theirs = premultiplied(runtime_renderer.draw(scene, scale))
        # Two renderers' rounding to 8 bits, and nothing else.
        assert np.abs(ours - theirs).max() < 4


def test_a_rounded_rectangle_is_close_to_counted_cover_and_to_the_runtime_renderer():
    box, viewport = [5.37, 4.21, 26.44, 18.83], (40, 28)
    for radius in (3.0, 6.0, 9.4):
        scene = scene_of(viewport, (box, [1, 1, 1, 1], radius, 1))
        ours = draw(elements_of(scene, F64), viewport)[..., 3].numpy()
        counted = counted_cover(box, radius, viewport)
        # An arc is drawn as its tangent, which is never less than the arc covers.
        assert (ours - counted).max() < 0.04
        assert (ours - counted).min() > -0.02
        theirs = runtime_renderer.draw(scene)[..., 3] / 255
        assert np.abs(ours - theirs).mean() < 0.004
        assert (np.abs(ours - theirs) > 16 / 255).mean() < 0.02


def test_a_corner_radius_past_half_the_shorter_side_draws_as_half_the_shorter_side():
    at_half = draw(elements(([4.3, 5.2, 20.6, 9.4], [1, 1, 1, 1], 4.7, 1)), VIEWPORT)
    past_half = draw(elements(([4.3, 5.2, 20.6, 9.4], [1, 1, 1, 1], 30.0, 1)), VIEWPORT)
    assert torch.equal(at_half, past_half)


def test_opacity_multiplies_the_fills_alpha():
    half = draw(elements(([4.3, 5.2, 20.6, 9.4], [0.2, 0.6, 0.8, 1.0], 2.0, 0.5)), VIEWPORT)
    same = draw(elements(([4.3, 5.2, 20.6, 9.4], [0.2, 0.6, 0.8, 0.5], 2.0, 1.0)), VIEWPORT)
    assert torch.allclose(half, same, atol=1e-15)
    assert half[10, 12].tolist() == pytest.approx([0.1, 0.3, 0.4, 0.5])


def test_elements_are_drawn_in_the_order_given_the_later_over_the_earlier():
    red = ([4, 4, 20, 14], [1.0, 0.0, 0.0, 1], 0, 1)
    blue = ([12, 8, 20, 14], [0.0, 0.0, 1.0, 1], 0, 1)
    assert draw(elements(red, blue), VIEWPORT)[12, 16].tolist() == [0, 0, 1, 1]
    assert draw(elements(blue, red), VIEWPORT)[12, 16].tolist() == [1, 0, 0, 1]


def test_drawing_order_is_the_scenes_tree_and_never_a_sort_of_values():
    """A parent is drawn before its children, whatever order the scene lists
    them in and whatever their numbers are."""
    style = {"text_colour": [0, 0, 0, 1], "border_colour": [0, 0, 0, 0], "border_width": 0, "corner_radius": 0, "elevation": 0, "opacity": 1, "type_size": 15, "type_weight": 400}

    def item(name, parent, box, fill, kind="panel"):
        return {"id": name, "type": kind, "parent": parent, "box": dict(zip(("x", "y", "width", "height"), box)), "style": {**style, "fill": fill}}

    listed = [
        item("child", "panel", [12, 8, 8, 6], [0, 0, 1, 1]),
        item("panel", "root", [8, 6, 20, 14], [1, 0, 0, 1]),
        item("root", None, [0, 0, 40, 28], [1, 1, 1, 1], "surface"),
    ]
    scene = scene_schema.validate({"kind": "scene", "schema_version": 1, "viewport": {"width": 40, "height": 28}, "elements": listed}, [], (40, 28))
    assert [element.id for element in scene.elements] == ["root", "panel", "child"]
    given = elements_of(scene, F64)
    assert given.box.tolist() == [[0, 0, 40, 28], [8, 6, 20, 14], [12, 8, 8, 6]]
    image = draw(given, (40, 28))
    assert image[10, 14].tolist() == [0, 0, 1, 1]
    assert image[16, 24].tolist() == [1, 0, 0, 1]
    assert image[2, 2].tolist() == [1, 1, 1, 1]


def test_scenes_in_a_batch_are_drawn_as_they_are_alone():
    first, second = elements(*OVERLAPPING[:2]), elements(*OVERLAPPING[2:])
    together = Elements(*(torch.stack([getattr(first, name), getattr(second, name)]) for name in ATTRIBUTES))
    batch = draw(together, VIEWPORT, 2.0)
    assert batch.shape == (2, 56, 80, 4)
    assert torch.equal(batch[0], draw(first, VIEWPORT, 2.0))
    assert torch.equal(batch[1], draw(second, VIEWPORT, 2.0))


def test_draw_refuses_shapes_scales_and_scenes_it_cannot_read():
    good = elements(*OVERLAPPING)
    with pytest.raises(ValueError, match=r"\(\.\.\., N, 4\)"):
        draw(Elements(good.box[:, :3], good.fill, good.corner_radius, good.opacity), VIEWPORT)
    with pytest.raises(ValueError, match=r"\(\.\.\., N\)"):
        draw(Elements(good.box, good.fill, good.corner_radius[:2], good.opacity), VIEWPORT)
    for scale in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="scale"):
            draw(good, VIEWPORT, scale)
    with pytest.raises(ValueError, match="viewport"):
        draw(good, (0, 28))
    with pytest.raises(TypeError, match="validated Scene"):
        elements_of({"kind": "scene"})


# --- gradients ---------------------------------------------------------------------


@pytest.mark.parametrize("rows", [OVERLAPPING, PAST_THE_VIEWPORT], ids=["overlapping", "past the viewport"])
@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_gradients_agree_with_finite_differences_on_the_cpu_in_64_bit_floats(rows, scale):
    given = elements(*rows)
    target = draw(elements(*[([x + 0.7, y - 0.4, w + 0.9, h - 0.6], [min(c + 0.1, 0.98) for c in fill], r * 0.8, o - 0.1) for (x, y, w, h), fill, r, o in rows]), VIEWPORT, scale)
    weights = torch.rand(target.shape, generator=torch.Generator().manual_seed(4), dtype=F64) * 2 - 1
    scalars = {
        "squared difference from a target image": lambda tensors: ((draw(Elements(*tensors), VIEWPORT, scale) - target) ** 2).sum(),
        "weighted sum of the image": lambda tensors: (draw(Elements(*tensors), VIEWPORT, scale) * weights).sum(),
    }
    for name, scalar in scalars.items():
        tensors = leaves(given)
        analytic = torch.autograd.grad(scalar(tensors), tensors)
        numeric = central_differences(scalar, tensors)
        for attribute, ours, theirs in zip(ATTRIBUTES, analytic, numeric):
            assert theirs.abs().max() > 1e-3, f"{attribute} does not move the {name}"
            assert torch.allclose(ours, theirs, rtol=1e-6, atol=1e-5), f"{attribute}, {name}: {(ours - theirs).abs().max()}"


def test_an_edge_on_a_whole_number_is_counted_once():
    """Where an edge lies on a pixel boundary the gradient is one-sided. The
    area of a box still changes by its height for each unit of width, by its
    width for each unit of height, and not at all when it moves."""
    tensors = leaves(elements(([10.0, 6.0, 20.0, 12.0], [1, 1, 1, 1], 0.0, 1.0)))
    area = draw(Elements(*tensors), VIEWPORT)[..., 3].sum()
    assert area.item() == 240.0
    (box,) = torch.autograd.grad(area, tensors[0])
    assert box.tolist() == [[0.0, 0.0, 12.0, 20.0]]


def test_a_box_that_fills_the_viewport_has_finite_gradients():
    tensors = leaves(elements(([0.0, 0.0, 40.0, 28.0], [0.5, 0.5, 0.5, 1], 0.0, 1.0), ([0.0, 0.0, 40.0, 6.0], [0.2, 0.2, 0.2, 1], 0.0, 0.0)))
    found = torch.autograd.grad(draw(Elements(*tensors), VIEWPORT).sum(), tensors)
    assert all(torch.isfinite(gradient).all() for gradient in found)


def test_no_number_gives_a_gradient_that_is_not_finite():
    """Square corners, a radius at its bound, a box of no size and one of
    negative size: the places a distance or a division could give NaN."""
    rows = (
        ([4.3, 5.2, 20.6, 9.4], [0.2, 0.6, 0.8, 1.0], 0.0, 1.0),
        ([6.0, 8.0, 12.0, 8.0], [0.9, 0.6, 0.1, 0.7], 4.0, 1.0),
        ([20.0, 10.0, 0.0, 6.0], [0.9, 0.6, 0.1, 0.7], 1.0, 1.0),
        ([22.0, 12.0, -3.0, 6.0], [0.9, 0.6, 0.1, 0.7], 1.0, 1.0),
        ([30.5, 20.5, 6.0, 6.0], [0.1, 0.9, 0.1, 1.0], 3.0, 0.0),
    )
    for dtype in (F64, torch.float32):
        tensors = leaves(elements(*rows, dtype=dtype))
        image = draw(Elements(*tensors), VIEWPORT)
        assert torch.isfinite(image).all()
        for gradient in torch.autograd.grad((image**2).sum(), tensors):
            assert torch.isfinite(gradient).all()
    nothing = draw(elements(([20.0, 10.0, 0.0, 6.0], [1, 1, 1, 1], 0, 1), ([22.0, 12.0, -3.0, 6.0], [1, 1, 1, 1], 0, 1)), VIEWPORT)
    assert nothing.abs().max().item() == 0.0

    # Far from a small element in a wide image, in 32-bit floats.
    tensors = leaves(elements(([3.3, 2.4, 9.6, 7.2], [0.2, 0.6, 0.8, 1.0], 2.5, 1.0), dtype=torch.float32))
    wide = draw(Elements(*tensors), (4000, 12))
    assert torch.isfinite(wide).all()
    for gradient in torch.autograd.grad((wide**2).sum(), tensors):
        assert torch.isfinite(gradient).all() and gradient.abs().max() > 0


# --- the render loss -----------------------------------------------------------------


def render_loss(given: Elements, target: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    return (draw(given, VIEWPORT, scale) - target).abs().mean()


MOVES = {
    "position": (([4.3, 5.2, 14.6, 9.4], [0.2, 0.4, 0.8, 1], 2.2, 1.0), ([13.8, 9.7, 14.6, 9.4], [0.2, 0.4, 0.8, 1], 2.2, 1.0)),
    "size": (([8.6, 6.4, 7.2, 5.7], [0.2, 0.4, 0.8, 1], 1.6, 1.0), ([8.6, 6.4, 22.8, 15.3], [0.2, 0.4, 0.8, 1], 1.6, 1.0)),
    "corner radius": (([6.3, 4.6, 24.4, 17.7], [0.2, 0.4, 0.8, 1], 0.8, 1.0), ([6.3, 4.6, 24.4, 17.7], [0.2, 0.4, 0.8, 1], 8.6, 1.0)),
    "fill": (([6.3, 4.6, 24.4, 17.7], [0.9, 0.2, 0.3, 0.5], 3.2, 1.0), ([6.3, 4.6, 24.4, 17.7], [0.2, 0.6, 0.8, 0.95], 3.2, 1.0)),
    "opacity": (([6.3, 4.6, 24.4, 17.7], [0.2, 0.4, 0.8, 1], 3.2, 0.15), ([6.3, 4.6, 24.4, 17.7], [0.2, 0.4, 0.8, 1], 3.2, 0.9)),
}


@pytest.mark.parametrize("name", MOVES)
def test_moving_an_element_toward_its_target_lowers_the_render_loss(name):
    start, end = (elements(row) for row in MOVES[name])
    target = draw(end, VIEWPORT)
    losses = []
    for step in range(9):
        along = step / 8
        tensors = [(getattr(start, attribute) * (1 - along) + getattr(end, attribute) * along).requires_grad_(True) for attribute in ATTRIBUTES]
        loss = render_loss(Elements(*tensors), target)
        losses.append(loss.item())
        if step < 8:
            found = torch.autograd.grad(loss, tensors)
            toward = sum((gradient * (getattr(end, attribute) - getattr(start, attribute))).sum() for attribute, gradient in zip(ATTRIBUTES, found))
            assert toward.item() < 0, f"at step {step} the gradient does not point toward the target"
    assert all(later < earlier for earlier, later in zip(losses, losses[1:])), losses
    assert losses[-1] == 0.0


def test_gradient_descent_on_the_render_loss_brings_an_overlapping_shape_onto_its_target():
    """The box alone is learned here, in the target's own corner radius, fill
    and opacity. Left free, fill and opacity can lower this loss by making
    the element vanish, and a corner radius stepped past its bound stays
    there (the test below): the first is the loss's doing, the second a
    stated limit, and neither is what this test is about."""
    target_row = ([15.3, 9.6, 14.2, 10.4], [0.2, 0.5, 0.8, 1.0], 3.0, 1.0)
    target = draw(elements(target_row), VIEWPORT)
    box, fill, radius, opacity = leaves(elements(([8.4, 5.1, 11.5, 13.2], [0.2, 0.5, 0.8, 1.0], 3.0, 1.0)))
    first = render_loss(Elements(box, fill, radius, opacity), target).item()
    optimiser = torch.optim.Adam([box], lr=0.05)
    # An absolute difference pulls as hard near the target as far from it, so
    # the step is made smaller for the last part of the way.
    schedule = torch.optim.lr_scheduler.StepLR(optimiser, step_size=400, gamma=0.1)
    for _ in range(1200):
        optimiser.zero_grad()
        render_loss(Elements(box, fill, radius, opacity), target).backward()
        optimiser.step()
        schedule.step()
    assert render_loss(Elements(box, fill, radius, opacity), target).item() < first / 20
    assert torch.allclose(box, torch.tensor([target_row[0]], dtype=F64), atol=0.5)


def test_a_corner_radius_past_its_bound_has_no_gradient_and_its_box_takes_it():
    """Past half the shorter side the radius drawn is the box's, not the
    number given: the number is in the computation and its gradient is zero,
    so a prediction must be kept inside the bound to be learned."""
    target = draw(elements(([6.3, 4.6, 24.4, 9.7], [0.2, 0.4, 0.8, 1], 1.5, 1.0)), VIEWPORT)
    inside = leaves(elements(([6.3, 4.6, 24.4, 9.7], [0.2, 0.4, 0.8, 1], 4.2, 1.0)))
    past = leaves(elements(([6.3, 4.6, 24.4, 9.7], [0.2, 0.4, 0.8, 1], 7.5, 1.0)))
    assert state(render_loss(Elements(*inside), target), inside[2]) == "non-zero"
    assert state(render_loss(Elements(*past), target), past[2]) == "zero"
    assert state(render_loss(Elements(*past), target), past[0]) == "non-zero"


# --- zero gradients --------------------------------------------------------------------


def state(scalar: torch.Tensor, number: torch.Tensor) -> str:
    """`disconnected` when the number is no part of the computation; else `zero` or `non-zero`."""
    (found,) = torch.autograd.grad(scalar, number, allow_unused=True, retain_graph=True)
    if found is None:
        return "disconnected"
    return "zero" if found.abs().max().item() <= 1e-12 else "non-zero"


def test_position_has_no_gradient_without_overlap_and_the_computation_is_still_connected():
    """A square-cornered element that does not touch its target: moving it
    changes which pixels differ and not how much."""
    target = draw(elements(([26.7, 14.3, 9.6, 8.27], [0.2, 0.4, 0.8, 1], 0.0, 0.9)), VIEWPORT)
    x, y, width, height = (torch.tensor(value, dtype=F64, requires_grad=True) for value in (5.3, 4.45, 9.6, 8.27))
    fill = torch.tensor([[0.2, 0.4, 0.8, 1.0]], dtype=F64, requires_grad=True)
    radius = torch.zeros(1, dtype=F64)
    opacity = torch.tensor([0.9], dtype=F64, requires_grad=True)

    def given(left: torch.Tensor) -> Elements:
        return Elements(torch.stack([left, y, width, height])[None, :], fill, radius, opacity)

    loss = render_loss(given(x), target)
    assert state(loss, x) == "zero"
    assert state(loss, y) == "zero"
    assert {state(loss, number) for number in (width, height, fill, opacity)} == {"non-zero"}
    # Zero, and yet the image depends on x: a weighted sum of it has a gradient.
    weights = torch.rand(target.shape, generator=torch.Generator().manual_seed(1), dtype=F64)
    assert state((draw(given(x), VIEWPORT) * weights).sum(), x) == "non-zero"
    # The same loss with x cut out of the computation is something else.
    assert state(render_loss(given(x.detach()), target), x) == "disconnected"


def test_an_element_under_an_opaque_one_and_an_element_of_no_opacity_have_zero_gradients():
    target = draw(elements(*OVERLAPPING[:2]), VIEWPORT)
    covered = leaves(elements(([12.4, 9.3, 14.6, 10.2], [0.9, 0.3, 0.2, 0.8], 2.2, 0.9)))
    cover = elements(([6.2, 4.1, 30.5, 20.6], [0.2, 0.4, 0.8, 1.0], 0.0, 1.0))
    both = Elements(*(torch.cat([mine, getattr(cover, attribute)]) for mine, attribute in zip(covered, ATTRIBUTES)))
    loss = render_loss(both, target)
    assert [state(loss, number) for number in covered] == ["zero", "zero", "zero", "zero"]

    unseen = leaves(elements(([8.4, 7.3, 20.6, 14.2], [0.9, 0.3, 0.2, 0.8], 3.2, 0.0)))
    loss = render_loss(Elements(*unseen), target)
    assert [state(loss, number) for number in unseen] == ["zero", "zero", "zero", "non-zero"]


# --- the Apple GPU path ------------------------------------------------------------------


@needs_apple_gpu
@pytest.mark.parametrize("rows", [OVERLAPPING, PAST_THE_VIEWPORT], ids=["overlapping", "past the viewport"])
def test_the_forward_pass_on_the_apple_gpu_path_agrees_with_the_cpu(rows):
    for scale in (1.0, 2.0):
        with torch.no_grad():
            on_gpu = draw(elements(*rows, dtype=torch.float32, device="mps"), VIEWPORT, scale)
            on_cpu = draw(elements(*rows), VIEWPORT, scale)
        assert on_gpu.device.type == "mps" and on_gpu.dtype == torch.float32
        assert (on_gpu.cpu().double() - on_cpu).abs().max().item() < 1e-4
        assert np.abs(to_rgba8(on_gpu).astype(int) - to_rgba8(on_cpu).astype(int)).max() <= 1


@needs_apple_gpu
@pytest.mark.parametrize("rows", [OVERLAPPING, PAST_THE_VIEWPORT], ids=["overlapping", "past the viewport"])
def test_the_backward_pass_on_the_apple_gpu_path_agrees_with_the_cpu(rows):
    target = draw(elements(*[([x + 0.7, y - 0.4, w + 0.9, h - 0.6], fill, r * 0.8, o - 0.1) for (x, y, w, h), fill, r, o in rows]), VIEWPORT)
    on_cpu = leaves(elements(*rows))
    wanted = torch.autograd.grad(((draw(Elements(*on_cpu), VIEWPORT) - target) ** 2).sum(), on_cpu)
    on_gpu = leaves(elements(*rows, dtype=torch.float32, device="mps"))
    found = torch.autograd.grad(((draw(Elements(*on_gpu), VIEWPORT) - target.float().to("mps")) ** 2).sum(), on_gpu)
    for attribute, ours, theirs in zip(ATTRIBUTES, found, wanted):
        assert ours.device.type == "mps"
        assert torch.allclose(ours.cpu().double(), theirs, rtol=2e-3, atol=2e-3), attribute


# --- borders -----------------------------------------------------------------------------------
#
# A row here is a row above with a border colour and a border width after it.

BORDERED = (
    ([1.37, 0.83, 36.21, 26.12], [0.93, 0.94, 0.9, 0.95], 3.3, 0.97, [0.3, 0.3, 0.35, 0.9], 1.03),
    ([4.31, 3.72, 18.44, 13.27], [0.9, 0.4, 0.2, 0.6], 4.1, 0.9, [0.3, 0.1, 0.05, 0.8], 2.6),
    ([12.53, 8.26, 20.18, 15.09], [0.2, 0.5, 0.9, 0.0], 1.2, 0.7, [0.1, 0.2, 0.5, 0.7], 3.4),
    ([16.42, 11.63, 9.75, 6.36], [0.15, 0.7, 0.45, 0.96], 1.4, 0.93, [0.05, 0.3, 0.2, 0.96], 0.41),
)
BORDERED_PAST_THE_VIEWPORT = (
    ([-5.42, 6.37, 14.81, 10.26], [0.9, 0.3, 0.3, 0.5], 3.2, 0.9, [0.4, 0.1, 0.1, 0.9], 2.1),
    ([13.33, -4.61, 12.72, 10.44], [0.3, 0.9, 0.3, 0.0], 2.6, 0.9, [0.1, 0.4, 0.1, 0.9], 3.3),
    ([31.27, 20.66, 13.38, 11.73], [0.3, 0.3, 0.9, 0.9], 4.1, 0.9, [0.1, 0.1, 0.4, 0.9], 0.8),
)
BORDER_ATTRIBUTES = (*ATTRIBUTES, "border_colour", "border_width")


def bordered(*rows, dtype=F64, device="cpu") -> Elements:
    """Elements from (box, fill, corner radius, opacity, border colour, border width) rows."""
    plain = elements(*[row[:4] for row in rows], dtype=dtype, device=device)
    return Elements(
        plain.box,
        plain.fill,
        plain.corner_radius,
        plain.opacity,
        border_colour=torch.tensor([row[4] for row in rows], dtype=dtype, device=device),
        border_width=torch.tensor([row[5] for row in rows], dtype=dtype, device=device),
    )


def bordered_scene(viewport, *rows) -> scene_schema.Scene:
    """A validated scene from bordered rows: the first is the root, the rest its children."""
    scene = scene_of(viewport, *[row[:4] for row in rows]).to_json()
    for item, row in zip(scene["elements"], rows):
        item["style"].update({"border_colour": row[4], "border_width": row[5]})
    return scene_schema.validate(scene, [], viewport)


def border_leaves(given: Elements) -> list[torch.Tensor]:
    return [getattr(given, name).detach().clone().requires_grad_(True) for name in BORDER_ATTRIBUTES]


def with_border(tensors: list[torch.Tensor]) -> Elements:
    return Elements(**dict(zip(BORDER_ATTRIBUTES, tensors)))


def moved(rows):
    """The rows with every number changed a little: a target to differ from."""
    return [
        ([x + 0.7, y - 0.4, w + 0.9, h - 0.6], [min(c + 0.1, 0.98) for c in fill], r * 0.8, o - 0.1, [min(c + 0.07, 0.98) for c in colour], width * 0.8 + 0.2)
        for (x, y, w, h), fill, r, o, colour, width in rows
    ]


@pytest.mark.parametrize("scale", [1.0, 2.0, 3.5])
@pytest.mark.parametrize("radius", [0.0, 1.0, 2.0, 6.0])
@pytest.mark.parametrize("width", [0.4, 1.0, 3.0])
def test_a_border_is_what_lies_between_the_outline_and_the_outline_one_border_in(scale, radius, width):
    """At a square corner, at a corner rounder than the border is wide and at
    one less round, for a border thinner than a pixel and for wider ones:
    the ring, from cover counted by this file, with nothing drawn inside it."""
    box, viewport = [5.37, 4.21, 26.44, 18.83], (40, 28)
    ours = draw(bordered((box, [0, 0, 0, 0], radius, 1, [1, 1, 1, 1], width)), viewport, scale)[..., 3].numpy()
    pixels = (int(viewport[0] * scale), int(viewport[1] * scale))
    scaled = lambda values: [value * scale for value in values]  # noqa: E731
    one_border_in = [box[0] + width, box[1] + width, box[2] - 2 * width, box[3] - 2 * width]
    ring = counted_cover(scaled(box), radius * scale, pixels) - counted_cover(scaled(one_border_in), max(radius - width, 0) * scale, pixels)
    # An arc is drawn as its tangent: too full on the few pixels of a corner
    # of under about two pixels' radius, as the fill is. The count itself is
    # right to about one part in 32.
    small_corner = any(0 < corner * scale < 2.5 for corner in (radius, radius - width))
    assert np.abs(ours - ring).max() < (0.1 if small_corner else 0.05)
    assert np.abs(ours - ring).mean() < 0.002
    # The middle of the box is empty and the middle of each side is the border.
    assert ours[int(13.6 * scale), int(18.5 * scale)] == 0
    if width * scale >= 2:
        assert ours[int(13.6 * scale), int((box[0] + width / 2) * scale)] == 1


def test_a_border_is_drawn_over_its_own_fill_and_fades_with_the_elements_opacity():
    row = ([4.0, 5.0, 20.0, 10.0], [0.2, 0.6, 0.8, 1.0], 0.0, 1.0, [0.9, 0.1, 0.1, 1.0], 2.0)
    image = draw(bordered(row), VIEWPORT)
    assert image[10, 4].tolist() == [0.9, 0.1, 0.1, 1.0]
    assert image[10, 12].tolist() == [0.2, 0.6, 0.8, 1.0]
    assert image[5, 12].tolist() == [0.9, 0.1, 0.1, 1.0] and image[14, 23].tolist() == [0.9, 0.1, 0.1, 1.0]
    half = draw(bordered((*row[:3], 0.5, *row[4:])), VIEWPORT)
    same = draw(bordered((row[0], [0.2, 0.6, 0.8, 0.5], 0.0, 1.0, [0.9, 0.1, 0.1, 0.5], 2.0)), VIEWPORT)
    assert torch.allclose(half, same, atol=1e-15)


def test_elements_without_a_border_are_drawn_as_they_were_before_there_were_borders():
    plain = elements(*OVERLAPPING)
    no_width = bordered(*[(*row, [0.3, 0.2, 0.1, 1.0], 0.0) for row in OVERLAPPING])
    no_alpha = bordered(*[(*row, [0.3, 0.2, 0.1, 0.0], 2.0) for row in OVERLAPPING])
    for scale in (1.0, 2.0):
        assert torch.equal(draw(no_width, VIEWPORT, scale), draw(plain, VIEWPORT, scale))
        assert torch.equal(draw(no_alpha, VIEWPORT, scale), draw(plain, VIEWPORT, scale))


def test_a_wide_border_agrees_with_the_runtime_renderer():
    """Borders of two units and more, on square and on rounded corners: the
    runtime renderer fills these rings within its rounding. (It fills a
    border about a pixel wide or thinner too full, which is issue #40.)"""
    rows = (
        ([0, 0, 48, 36], [0.95, 0.95, 0.9, 1], 0, 1, [0.1, 0.1, 0.12, 1], 2),
        ([5, 4, 20, 12], [0.2, 0.4, 0.8, 0.8], 0, 0.9, [0.1, 0.2, 0.4, 1], 3),
        ([10.6, 9.2, 22.3, 14.8], [0.9, 0.3, 0.2, 0.5], 0, 1, [0.4, 0.1, 0.1, 0.7], 2.5),
        ([28, 20, 16, 12], [1, 1, 1, 1], 5, 1, [0.16, 0.3, 0.62, 1], 2),
    )
    scene = bordered_scene((48, 36), *rows)
    for scale in (1.0, 2.0):
        ours = draw(elements_of(scene, F64), (48, 36), scale).numpy() * 255
        theirs = premultiplied(runtime_renderer.draw(scene, scale))
        assert np.abs(ours - theirs).max() < 8
        assert np.abs(ours - theirs).mean() < 0.5


def test_a_scenes_borders_are_read_from_it_in_drawing_order():
    scene = bordered_scene((40, 28), *BORDERED[:2])
    given = elements_of(scene, F64)
    assert given.border_colour.tolist() == [list(BORDERED[0][4]), list(BORDERED[1][4])]
    assert given.border_width.tolist() == [BORDERED[0][5], BORDERED[1][5]]
    assert torch.equal(draw(given, (40, 28)), draw(bordered(*BORDERED[:2]), (40, 28)))


def test_a_border_width_is_used_from_zero_up_to_half_the_boxes_shorter_side():
    box, fill, colour = [4.3, 5.2, 20.6, 9.4], [0.2, 0.6, 0.8, 1.0], [0.9, 0.1, 0.1, 1.0]
    no_border = draw(elements((box, fill, 2.0, 1.0)), VIEWPORT)
    # Below zero: nothing, as at zero.
    assert torch.equal(draw(bordered((box, fill, 2.0, 1.0, colour, -1.5)), VIEWPORT), no_border)
    assert torch.equal(draw(bordered((box, fill, 2.0, 1.0, colour, 0.0)), VIEWPORT), no_border)
    # At half the shorter side and past it: the whole outline, in the border's colour.
    at_half = draw(bordered((box, fill, 2.0, 1.0, colour, 4.7)), VIEWPORT)
    assert torch.equal(draw(bordered((box, fill, 2.0, 1.0, colour, 30.0)), VIEWPORT), at_half)
    assert torch.allclose(at_half, draw(elements((box, fill, 2.0, 1.0), (box, colour, 2.0, 1.0)), VIEWPORT), atol=1e-12)


def test_a_border_width_has_a_gradient_at_zero_and_none_below_it_or_past_half_the_side():
    """Stated limits: a width of zero can be learned wider; one below zero,
    or one that already fills the outline, is in the computation and has no
    gradient."""
    target = draw(bordered(([6.3, 4.6, 24.4, 9.7], [0.2, 0.4, 0.8, 1], 1.5, 1.0, [0.9, 0.1, 0.1, 1], 2.0)), VIEWPORT)
    for width, expected in ((0.0, "non-zero"), (1.2, "non-zero"), (-0.5, "zero"), (6.0, "zero")):
        tensors = border_leaves(bordered(([6.3, 4.6, 24.4, 9.7], [0.2, 0.4, 0.8, 1], 1.5, 1.0, [0.9, 0.1, 0.1, 1], width)))
        loss = render_loss(with_border(tensors), target)
        assert state(loss, tensors[5]) == expected, width
        assert torch.isfinite(torch.autograd.grad(loss, tensors[5])[0]).all()
    # At zero the gradient says: wider is nearer the target.
    tensors = border_leaves(bordered(([6.3, 4.6, 24.4, 9.7], [0.2, 0.4, 0.8, 1], 1.5, 1.0, [0.9, 0.1, 0.1, 1], 0.0)))
    assert torch.autograd.grad(render_loss(with_border(tensors), target), tensors[5])[0].item() < 0


@pytest.mark.parametrize("rows", [BORDERED, BORDERED_PAST_THE_VIEWPORT], ids=["overlapping", "past the viewport"])
@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_a_borders_gradients_agree_with_finite_differences_on_the_cpu_in_64_bit_floats(rows, scale):
    given = bordered(*rows)
    target = draw(bordered(*moved(rows)), VIEWPORT, scale)
    weights = torch.rand(target.shape, generator=torch.Generator().manual_seed(4), dtype=F64) * 2 - 1
    scalars = {
        "squared difference from a target image": lambda tensors: ((draw(with_border(tensors), VIEWPORT, scale) - target) ** 2).sum(),
        "weighted sum of the image": lambda tensors: (draw(with_border(tensors), VIEWPORT, scale) * weights).sum(),
    }
    for name, scalar in scalars.items():
        tensors = border_leaves(given)
        analytic = torch.autograd.grad(scalar(tensors), tensors)
        numeric = central_differences(scalar, tensors)
        for attribute, ours, theirs in zip(BORDER_ATTRIBUTES, analytic, numeric):
            assert theirs.abs().max() > 1e-3, f"{attribute} does not move the {name}"
            assert torch.allclose(ours, theirs, rtol=1e-6, atol=1e-5), f"{attribute}, {name}: {(ours - theirs).abs().max()}"


def test_a_border_alone_gives_gradients_to_the_elements_box_radius_and_opacity():
    """An element with no fill: whatever reaches its box, corner radius and
    opacity reaches them through the border."""
    row = ([6.37, 5.21, 24.44, 15.83], [0.5, 0.5, 0.5, 0.0], 5.3, 0.85, [0.2, 0.3, 0.7, 0.9], 2.3)
    target = draw(bordered(*moved([row])), VIEWPORT)
    scalar = lambda tensors: ((draw(with_border(tensors), VIEWPORT) - target) ** 2).sum()  # noqa: E731
    tensors = border_leaves(bordered(row))
    analytic = torch.autograd.grad(scalar(tensors), tensors)
    numeric = central_differences(scalar, tensors)
    for attribute, ours, theirs in zip(BORDER_ATTRIBUTES, analytic, numeric):
        if attribute == "fill":
            # Nothing of a fill without alpha reaches a pixel but its alpha.
            assert ours[..., :3].abs().max() == 0
            continue
        assert theirs.abs().min() > 1e-3, attribute
        assert torch.allclose(ours, theirs, rtol=1e-6, atol=1e-5), attribute


BORDER_MOVES = {
    "position": (([6.3, 5.2, 18.4, 12.6], [0, 0, 0, 0], 3.2, 1.0, [0.2, 0.4, 0.8, 1], 3.1), ([8.9, 7.4, 18.4, 12.6], [0, 0, 0, 0], 3.2, 1.0, [0.2, 0.4, 0.8, 1], 3.1)),
    "border width": (([6.3, 4.6, 24.4, 17.7], [1, 1, 1, 1], 3.2, 1.0, [0.2, 0.4, 0.8, 1], 0.6), ([6.3, 4.6, 24.4, 17.7], [1, 1, 1, 1], 3.2, 1.0, [0.2, 0.4, 0.8, 1], 5.4)),
    "border width from nothing": (([6.3, 4.6, 24.4, 17.7], [1, 1, 1, 1], 3.2, 1.0, [0.2, 0.4, 0.8, 1], 0.0), ([6.3, 4.6, 24.4, 17.7], [1, 1, 1, 1], 3.2, 1.0, [0.2, 0.4, 0.8, 1], 2.2)),
    "border colour": (([6.3, 4.6, 24.4, 17.7], [1, 1, 1, 1], 3.2, 1.0, [0.9, 0.2, 0.3, 0.5], 2.6), ([6.3, 4.6, 24.4, 17.7], [1, 1, 1, 1], 3.2, 1.0, [0.2, 0.6, 0.8, 0.95], 2.6)),
}


@pytest.mark.parametrize("name", BORDER_MOVES)
def test_moving_a_border_toward_its_target_lowers_the_render_loss(name):
    start, end = (bordered(row) for row in BORDER_MOVES[name])
    target = draw(end, VIEWPORT)
    losses = []
    for step in range(9):
        along = step / 8
        tensors = [(getattr(start, attribute) * (1 - along) + getattr(end, attribute) * along).requires_grad_(True) for attribute in BORDER_ATTRIBUTES]
        loss = render_loss(with_border(tensors), target)
        losses.append(loss.item())
        if step < 8:
            found = torch.autograd.grad(loss, tensors)
            toward = sum((gradient * (getattr(end, attribute) - getattr(start, attribute))).sum() for attribute, gradient in zip(BORDER_ATTRIBUTES, found))
            assert toward.item() < 0, f"at step {step} the gradient does not point toward the target"
    assert all(later < earlier for earlier, later in zip(losses, losses[1:])), losses
    assert losses[-1] == 0.0


def test_gradient_descent_on_the_render_loss_brings_a_border_to_its_targets_width():
    row = ([6.3, 4.6, 24.4, 17.7], [1, 1, 1, 1], 3.2, 1.0, [0.2, 0.4, 0.8, 1], 0.0)
    target = draw(bordered((*row[:5], 2.4)), VIEWPORT)
    tensors = border_leaves(bordered(row))
    optimiser = torch.optim.Adam([tensors[5]], lr=0.05)
    schedule = torch.optim.lr_scheduler.StepLR(optimiser, step_size=200, gamma=0.1)
    for _ in range(600):
        optimiser.zero_grad()
        render_loss(with_border(tensors), target).backward()
        optimiser.step()
        schedule.step()
    assert tensors[5].item() == pytest.approx(2.4, abs=0.05)


def test_a_border_that_does_not_touch_its_target_has_no_gradient_in_position():
    """A square-cornered border with no fill, apart from its target: moving
    it changes which pixels differ and not how much. Its width does change
    how much, and so does its colour."""
    target = draw(bordered(([26.7, 14.3, 9.6, 8.27], [0, 0, 0, 0], 0.0, 0.9, [0.2, 0.4, 0.8, 1], 1.73)), VIEWPORT)
    tensors = border_leaves(bordered(([5.3, 4.45, 9.6, 8.27], [0, 0, 0, 0], 0.0, 0.9, [0.2, 0.4, 0.8, 1], 1.73)))
    loss = render_loss(with_border(tensors), target)
    (box,) = torch.autograd.grad(loss, tensors[0], retain_graph=True)
    assert box[0, :2].abs().max().item() <= 1e-12 and box[0, 2:].abs().min().item() > 1e-6
    assert state(loss, tensors[4]) == "non-zero" and state(loss, tensors[5]) == "non-zero"
    # Zero, and yet the image depends on where the border is.
    weights = torch.rand(target.shape, generator=torch.Generator().manual_seed(1), dtype=F64)
    assert state((draw(with_border(tensors), VIEWPORT) * weights).sum(), tensors[0]) == "non-zero"
    # A border under an opaque element, and one of no alpha: in the computation, and zero.
    cover = bordered(([2.0, 2.0, 30.0, 20.0], [0.2, 0.4, 0.8, 1.0], 0.0, 1.0, [0, 0, 0, 0], 0.0))
    under = Elements(**{name: torch.cat([mine, getattr(cover, name)]) for name, mine in zip(BORDER_ATTRIBUTES, tensors)})
    assert [state(render_loss(under, target), number) for number in tensors] == ["zero"] * 6
    # Over its target this time: nothing of it shows, and alpha would show it.
    unseen = border_leaves(bordered(([26.2, 14.1, 9.6, 8.27], [0, 0, 0, 0], 0.0, 0.9, [0.2, 0.4, 0.8, 0.0], 1.73)))
    loss = render_loss(with_border(unseen), target)
    assert [state(loss, number) for number in unseen] == ["zero", "non-zero", "zero", "zero", "non-zero", "zero"]


def test_bordered_scenes_in_a_batch_are_drawn_as_they_are_alone():
    first, second = bordered(*BORDERED[:2]), bordered(*BORDERED[2:])
    together = Elements(**{name: torch.stack([getattr(first, name), getattr(second, name)]) for name in BORDER_ATTRIBUTES})
    batch = draw(together, VIEWPORT, 2.0)
    assert torch.equal(batch[0], draw(first, VIEWPORT, 2.0))
    assert torch.equal(batch[1], draw(second, VIEWPORT, 2.0))


def test_draw_refuses_a_border_it_cannot_read():
    good = bordered(*BORDERED)
    with pytest.raises(ValueError, match="together or not at all"):
        draw(Elements(good.box, good.fill, good.corner_radius, good.opacity, border_colour=good.border_colour), VIEWPORT)
    with pytest.raises(ValueError, match="border_colour is"):
        draw(Elements(good.box, good.fill, good.corner_radius, good.opacity, good.border_colour[:, :3], good.border_width), VIEWPORT)
    with pytest.raises(ValueError, match="border_width is"):
        draw(Elements(good.box, good.fill, good.corner_radius, good.opacity, good.border_colour, good.border_width[:2]), VIEWPORT)


def test_no_number_of_a_border_gives_a_gradient_that_is_not_finite():
    """A border as wide as its corner's radius, one of no width, one below
    zero, one past half the side, and a box of no size."""
    rows = (
        ([4.3, 5.2, 20.6, 9.4], [0.2, 0.6, 0.8, 1.0], 2.0, 1.0, [0.9, 0.1, 0.1, 1.0], 2.0),
        ([6.0, 8.0, 12.0, 8.0], [0.9, 0.6, 0.1, 0.7], 4.0, 1.0, [0.1, 0.1, 0.1, 1.0], 0.0),
        ([8.0, 3.0, 12.0, 8.0], [0.9, 0.6, 0.1, 0.7], 0.0, 1.0, [0.1, 0.1, 0.1, 1.0], -1.0),
        ([20.0, 10.0, 0.0, 6.0], [0.9, 0.6, 0.1, 0.7], 1.0, 1.0, [0.1, 0.1, 0.1, 1.0], 1.0),
        ([22.0, 12.0, 9.0, 6.0], [0.9, 0.6, 0.1, 0.7], 1.0, 1.0, [0.1, 0.1, 0.1, 1.0], 30.0),
    )
    for dtype in (F64, torch.float32):
        tensors = border_leaves(bordered(*rows, dtype=dtype))
        image = draw(with_border(tensors), VIEWPORT)
        assert torch.isfinite(image).all() and image.min() >= 0
        for gradient in torch.autograd.grad((image**2).sum(), tensors):
            assert torch.isfinite(gradient).all()


@needs_apple_gpu
@pytest.mark.parametrize("rows", [BORDERED, BORDERED_PAST_THE_VIEWPORT], ids=["overlapping", "past the viewport"])
def test_a_border_on_the_apple_gpu_path_agrees_with_the_cpu_forward_and_backward(rows):
    for scale in (1.0, 2.0):
        with torch.no_grad():
            on_gpu = draw(bordered(*rows, dtype=torch.float32, device="mps"), VIEWPORT, scale)
            on_cpu = draw(bordered(*rows), VIEWPORT, scale)
        assert on_gpu.device.type == "mps" and on_gpu.dtype == torch.float32
        assert (on_gpu.cpu().double() - on_cpu).abs().max().item() < 1e-4
    target = draw(bordered(*moved(rows)), VIEWPORT)
    on_cpu = border_leaves(bordered(*rows))
    wanted = torch.autograd.grad(((draw(with_border(on_cpu), VIEWPORT) - target) ** 2).sum(), on_cpu)
    on_gpu = border_leaves(bordered(*rows, dtype=torch.float32, device="mps"))
    found = torch.autograd.grad(((draw(with_border(on_gpu), VIEWPORT) - target.float().to("mps")) ** 2).sum(), on_gpu)
    for attribute, ours, theirs in zip(BORDER_ATTRIBUTES, found, wanted):
        assert ours.device.type == "mps"
        assert torch.allclose(ours.cpu().double(), theirs, rtol=2e-3, atol=2e-3), attribute


# --- text ----------------------------------------------------------------------------------------
#
# A row here is (box, role, text, type size, type weight, text colour, opacity):
# an element with no fill and no border, so that only its text is drawn.

WORDED = (
    ([4.31, 3.72, 40.44, 16.27], "button", "Open", 14.2, 600, [0.1, 0.2, 0.5, 0.95], 0.97),
    ([48.53, 4.26, 44.18, 15.09], "row", "Café", 15.1, 400, [0.1, 0.1, 0.12, 0.9], 0.95),
    ([5.42, 22.63, 86.75, 20.36], "heading", "Żółć gęś", 19.7, 700, [0.3, 0.1, 0.1, 0.96], 0.93),
    ([4.17, 45.44, 88.3, 20.81], "text-area", "déjà vu\n\n¡Sí!", 6.9, 400, [0.2, 0.2, 0.2, 0.9], 0.9),
)
WORDED_PAST_THE_VIEWPORT = (
    ([-12.42, 9.37, 36.81, 14.26], "label", "Quarter", 13.4, 500, [0.9, 0.3, 0.3, 0.9], 0.9),
    ([16.33, -9.61, 30.72, 14.44], "button", "Open", 14.6, 600, [0.3, 0.6, 0.3, 0.9], 0.9),
    ([70.27, 50.66, 40.38, 17.73], "button", "Größe", 16.3, 700, [0.3, 0.3, 0.9, 0.9], 0.9),
)
TEXT_VIEWPORT = (96, 68)
TEXT_ATTRIBUTES = ("box", "opacity", "text_colour", "type_size")


def worded(*rows, dtype=F64, device="cpu", mask_size=training_renderer.MASK_SIZE) -> Elements:
    """Elements from text rows, in the order given."""
    tensor = lambda values: torch.tensor(values, dtype=dtype, device=device)  # noqa: E731
    count = len(rows)
    return Elements(
        box=tensor([row[0] for row in rows]),
        fill=tensor([[0.5, 0.5, 0.5, 0.0]] * count),
        corner_radius=tensor([0.0] * count),
        opacity=tensor([row[6] for row in rows]),
        text_colour=tensor([row[5] for row in rows]),
        type_size=tensor([row[3] for row in rows]),
        text=tuple(text_of(row[2], row[1], row[4], dtype, device, mask_size) for row in rows),
    )


def worded_scene(viewport, *rows, page=(0.0, 0.0, 0.0, 0.0)) -> scene_schema.Scene:
    """A validated scene: a root of the colour `page`, and a bound element for each text row."""
    style = {"fill": [0, 0, 0, 0], "border_colour": [0, 0, 0, 0], "border_width": 0, "corner_radius": 0, "elevation": 0}
    box = lambda values: dict(zip(("x", "y", "width", "height"), values))  # noqa: E731
    supplied = [BoundElement(f"text:{index}", row[1], row[2], None, "default", ()) for index, row in enumerate(rows)]
    items = [{"id": "root", "type": "surface", "parent": None, "box": box([0, 0, *viewport]), "style": {**style, "fill": list(page), "text_colour": [0, 0, 0, 1], "opacity": 1, "type_size": 15, "type_weight": 400}}]
    for index, (where, _, _, size, weight, colour, opacity) in enumerate(rows):
        items.append({"id": f"b{index}", "type": "bound", "parent": "root", "box": box(where), "style": {**style, "text_colour": colour, "opacity": opacity, "type_size": size, "type_weight": weight}, "bound": supplied[index].to_json()})
    return scene_schema.validate({"kind": "scene", "schema_version": 1, "viewport": {"width": viewport[0], "height": viewport[1]}, "elements": items}, supplied, viewport)


def text_leaves(given: Elements) -> list[torch.Tensor]:
    return [getattr(given, name).detach().clone().requires_grad_(True) for name in TEXT_ATTRIBUTES]


def with_text(given: Elements, tensors: list[torch.Tensor]) -> Elements:
    """`given` with these tensors for its box, opacity, text colour and type size."""
    return Elements(tensors[0], given.fill, given.corner_radius, tensors[1], text_colour=tensors[2], type_size=tensors[3], text=given.text)


def drawn_large_and_averaged(scene: scene_schema.Scene, scale: float, times: int = 8) -> np.ndarray:
    """The runtime renderer's image of the scene drawn `times` as large and
    averaged down: premultiplied, in levels of 255. What it gets wrong on a
    pixel of the large image (issue #41) is a small part of a pixel of this one."""
    large = premultiplied(runtime_renderer.draw(scene, scale * times))
    height, width = large.shape[0] // times, large.shape[1] // times
    return large.reshape(height, times, width, times, 4).mean(axis=(1, 3))


def centre_of_ink(alpha: np.ndarray) -> tuple[float, float]:
    rows, columns = np.indices(alpha.shape)
    return float((columns * alpha).sum() / alpha.sum()), float((rows * alpha).sum() / alpha.sum())


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_text_is_the_supplied_strings_where_the_runtime_renderer_puts_them(scale):
    """A button's centred line, a line from the left, a heading and a text
    area with an empty line, against the runtime renderer's own drawing eight
    times as large and averaged."""
    scene = worded_scene(TEXT_VIEWPORT, *WORDED)
    theirs = drawn_large_and_averaged(scene, scale)
    ours = draw(elements_of(scene, F64), TEXT_VIEWPORT, scale).numpy() * 255
    assert ours.shape == theirs.shape and theirs[..., 3].max() > 200
    apart = np.abs(ours - theirs)
    # A mask softens an edge by about a texel: a few levels on the pixels of an edge.
    assert apart.mean() < 0.2
    assert apart.max() < (12 if scale == 1.0 else 24)
    for index in range(len(WORDED)):
        alone = worded_scene(TEXT_VIEWPORT, WORDED[index])
        mine = draw(elements_of(alone, F64), TEXT_VIEWPORT, scale)[..., 3].numpy()
        placed = centre_of_ink(mine)
        wanted = centre_of_ink(drawn_large_and_averaged(alone, scale)[..., 3])
        assert placed == pytest.approx(wanted, abs=0.02), WORDED[index][1]


def test_a_scenes_text_is_read_from_its_bound_elements_and_nothing_else_has_any():
    scene = worded_scene(TEXT_VIEWPORT, *WORDED, page=(1.0, 1.0, 1.0, 1.0))
    given = elements_of(scene, F64)
    assert given.text[0] is None and all(isinstance(text, Text) for text in given.text[1:])
    assert given.type_size.tolist() == [15.0, *[row[3] for row in WORDED]]
    assert given.text_colour.tolist()[1:] == [list(row[5]) for row in WORDED]
    # The same texts given as rows, over the same page.
    with_page = draw(given, TEXT_VIEWPORT)
    rows = draw(worded(*WORDED), TEXT_VIEWPORT)
    assert torch.allclose(with_page, rows + (1 - rows[..., 3:]) * 1.0, atol=1e-12)


def test_a_string_is_laid_out_by_its_role_and_drawn_at_the_nearest_of_nine_weights():
    button, label, area = (text_of("Open\nall", role, 400, F64) for role in ("button", "label", "text-area"))
    assert button.placement.tolist() == [0, 1, 0] and label.placement.tolist() == [0, 0, 1] and area.placement.tolist() == [1, 0, 0]
    # Only a text area's string is more than one line.
    assert area.mask.shape[0] > button.mask.shape[0] * 1.5 and area.mask.shape[1] < button.mask.shape[1]
    assert button.advance.item() == pytest.approx(typography.shape("Open\nall", 400).advance)
    assert button.line_height.item() == pytest.approx(typography.line_height(100, 400))
    assert button.texel == 100 / training_renderer.MASK_SIZE
    # A weight between two of the font's is the nearer one: font choice, with no gradient.
    assert torch.equal(text_of("Open", "button", 440, F64).mask, text_of("Open", "button", 400, F64).mask)
    assert text_of("Open", "button", 500, F64).mask.sum() > text_of("Open", "button", 400, F64).mask.sum()
    assert not any(getattr(button, name).requires_grad for name in ("mask", "origin", "advance", "line_height", "placement"))
    # The mask's edges are empty, so the ink ends inside it.
    assert button.mask[0].max() == 0 and button.mask[-1].max() == 0 and button.mask[:, 0].max() == 0 and button.mask[:, -1].max() == 0
    assert 0 < button.mask.max() <= 1


def test_text_without_ink_is_no_text_and_an_element_without_text_is_drawn_as_before():
    assert text_of("", "button", 400) is None and text_of("   ", "label", 400) is None and text_of("\n\n", "text-area", 400) is None
    plain = elements(*OVERLAPPING)
    wordless = Elements(plain.box, plain.fill, plain.corner_radius, plain.opacity, text_colour=torch.ones_like(plain.fill), type_size=torch.full_like(plain.opacity, 15.0), text=(None,) * 4)
    assert torch.equal(draw(wordless, VIEWPORT, 2.0), draw(plain, VIEWPORT, 2.0))


def test_text_of_refuses_what_it_cannot_make_a_mask_of():
    with pytest.raises(typography.TextNotDrawable):
        text_of("日本語", "label", 400)
    for mask_size in (0, 4, 1000, 64.0, True):
        with pytest.raises(ValueError, match="mask_size"):
            text_of("Open", "button", 400, mask_size=mask_size)


def test_text_colour_and_opacity_multiply_the_inks_alpha():
    row = ([4.0, 4.0, 60.0, 30.0], "button", "Hill", 24.0, 900, [0.2, 0.6, 0.8, 1.0], 1.0)
    full = draw(worded(row), (68, 38), 2.0)
    assert full[..., 3].max().item() == pytest.approx(1.0, abs=1e-6)
    inked = full[..., 3] > 0
    assert torch.allclose(full[..., :3][inked], full[..., 3:][inked] * torch.tensor([0.2, 0.6, 0.8], dtype=F64), atol=1e-12)
    half = draw(worded((*row[:6], 0.5)), (68, 38), 2.0)
    same = draw(worded((*row[:5], [0.2, 0.6, 0.8, 0.5], 1.0)), (68, 38), 2.0)
    assert torch.allclose(half, same, atol=1e-15) and torch.allclose(half, full / 2, atol=1e-15)


def test_text_is_drawn_over_its_own_elements_fill_and_border_and_under_the_next_element():
    box = [4.0, 4.0, 60.0, 30.0]
    given = worded((box, "button", "Hill", 24.0, 900, [1.0, 1.0, 1.0, 1.0], 1.0), (box, "label", "", 15.0, 400, [0, 0, 0, 1], 1.0))
    blue, red = torch.tensor([[0.0, 0.0, 1.0, 1.0], [0.5, 0.5, 0.5, 0.0]], dtype=F64), torch.tensor([[0.5, 0.5, 0.5, 0.0], [1.0, 0.0, 0.0, 1.0]], dtype=F64)
    assert given.text[1] is None
    inked = draw(given, (68, 38), 2.0)[..., 3] > 0.999
    over_fill = draw(Elements(given.box, blue, given.corner_radius, given.opacity, text_colour=given.text_colour, type_size=given.type_size, text=given.text), (68, 38), 2.0)
    # White ink where the text is, the fill's blue beside it.
    assert inked.any() and torch.allclose(over_fill[inked], torch.ones_like(over_fill[inked]), atol=2e-3)
    assert over_fill[10, 10].tolist() == [0, 0, 1, 1]
    under_next = draw(Elements(given.box, red, given.corner_radius, given.opacity, text_colour=given.text_colour, type_size=given.type_size, text=given.text), (68, 38), 2.0)
    assert under_next[20, 20].tolist() == [1, 0, 0, 1] and (under_next[..., 1] == 0).all()


def test_a_mask_of_more_texels_is_closer_to_the_runtime_renderers_text():
    """The stated limit: a mask softens an edge by about a texel."""
    scene = worded_scene(TEXT_VIEWPORT, *WORDED)
    theirs = drawn_large_and_averaged(scene, 2.0)
    apart = [np.abs(draw(elements_of(scene, F64, mask_size=mask_size), TEXT_VIEWPORT, 2.0).numpy() * 255 - theirs).max() for mask_size in (32, 64, 128, 256)]
    assert apart[0] > apart[1] > apart[2] > apart[3]
    assert apart[0] > 60 and apart[3] < 12


@pytest.mark.parametrize("rows", [WORDED, WORDED_PAST_THE_VIEWPORT], ids=["roles", "past the viewport"])
@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_a_texts_gradients_agree_with_finite_differences_on_the_cpu_in_64_bit_floats(rows, scale):
    """Position, colour, opacity and type size, by the test's own differences."""
    given = worded(*rows)
    target = draw(worded(*[([x + 0.4, y - 0.3, w + 0.9, h - 0.6], role, text, size + 0.5, weight, [min(c + 0.1, 0.98) for c in colour], opacity - 0.1) for (x, y, w, h), role, text, size, weight, colour, opacity in rows]), TEXT_VIEWPORT, scale)
    weights = torch.rand(target.shape, generator=torch.Generator().manual_seed(4), dtype=F64) * 2 - 1
    scalars = {
        "squared difference from a target image": lambda tensors: ((draw(with_text(given, tensors), TEXT_VIEWPORT, scale) - target) ** 2).sum(),
        "weighted sum of the image": lambda tensors: (draw(with_text(given, tensors), TEXT_VIEWPORT, scale) * weights).sum(),
    }
    for name, scalar in scalars.items():
        tensors = text_leaves(given)
        analytic = torch.autograd.grad(scalar(tensors), tensors)
        numeric = central_differences(scalar, tensors)
        for attribute, ours, theirs in zip(TEXT_ATTRIBUTES, analytic, numeric):
            assert theirs.abs().max() > 1e-3, f"{attribute} does not move the {name}"
            assert torch.allclose(ours, theirs, rtol=1e-6, atol=1e-5), f"{attribute}, {name}: {(ours - theirs).abs().max()}"
        if rows is WORDED:
            box = analytic[0]
            # x and y reach every text. A button's width and height move its
            # centred line; a text area's lines hang from its corner.
            assert box[:, :2].abs().min() > 1e-4
            assert box[0, 2:].abs().min() > 1e-4 and box[3, 2:].abs().max() == 0
            # A line from the left is centred on its box's height, whatever its width.
            assert box[1, 2] == 0 and box[1, 3].abs() > 1e-4


TEXT_MOVES = {
    "position": (([4.3, 5.2, 80.4, 22.6], "label", "Quarterly", 18.4, 700, [0.1, 0.1, 0.12, 1], 1.0), ([5.5, 6.1, 80.4, 22.6], "label", "Quarterly", 18.4, 700, [0.1, 0.1, 0.12, 1], 1.0)),
    "a button's size": (([8.3, 6.6, 68.4, 20.7], "button", "Save all", 15.2, 600, [0.1, 0.1, 0.12, 1], 1.0), ([8.3, 6.6, 70.6, 22.5], "button", "Save all", 15.2, 600, [0.1, 0.1, 0.12, 1], 1.0)),
    "text colour": (([8.3, 6.6, 74.4, 20.7], "button", "Save all", 15.2, 600, [0.9, 0.2, 0.3, 0.5], 1.0), ([8.3, 6.6, 74.4, 20.7], "button", "Save all", 15.2, 600, [0.2, 0.6, 0.8, 0.95], 1.0)),
    "opacity": (([8.3, 6.6, 74.4, 20.7], "button", "Save all", 15.2, 600, [0.1, 0.1, 0.12, 1], 0.15), ([8.3, 6.6, 74.4, 20.7], "button", "Save all", 15.2, 600, [0.1, 0.1, 0.12, 1], 0.9)),
    "type size": (([4.3, 5.2, 84.4, 22.6], "label", "Quarterly", 15.1, 600, [0.1, 0.1, 0.12, 1], 1.0), ([4.3, 5.2, 84.4, 22.6], "label", "Quarterly", 16.3, 600, [0.1, 0.1, 0.12, 1], 1.0)),
}


@pytest.mark.parametrize("scale", [1.0, 2.0])
@pytest.mark.parametrize("name", TEXT_MOVES)
def test_moving_a_text_toward_its_target_lowers_the_render_loss(name, scale):
    start, end = (worded(row) for row in TEXT_MOVES[name])
    target = draw(end, TEXT_VIEWPORT, scale)
    losses = []
    for step in range(9):
        along = step / 8
        tensors = [(getattr(start, attribute) * (1 - along) + getattr(end, attribute) * along).requires_grad_(True) for attribute in TEXT_ATTRIBUTES]
        loss = (draw(with_text(start, tensors), TEXT_VIEWPORT, scale) - target).abs().mean()
        losses.append(loss.item())
        if step < 8:
            found = torch.autograd.grad(loss, tensors)
            toward = sum((gradient * (getattr(end, attribute) - getattr(start, attribute))).sum() for attribute, gradient in zip(TEXT_ATTRIBUTES, found))
            assert toward.item() < 0, f"at step {step} the gradient does not point toward the target"
    assert all(later < earlier for earlier, later in zip(losses, losses[1:])), losses
    assert losses[-1] == 0.0


def test_gradient_descent_on_the_render_loss_brings_a_line_onto_its_target_and_to_its_size():
    """From a stroke's width off and a little too small: the box's position
    and the type size are learned, in the target's own colour."""
    target_row = ([10.3, 9.6, 70.2, 22.4], "label", "Quarterly", 16.0, 600, [0.1, 0.1, 0.12, 1.0], 1.0)
    target = draw(worded(target_row), TEXT_VIEWPORT)
    given = worded(([9.2, 10.5, 70.2, 22.4], *target_row[1:3], 15.2, *target_row[4:]))
    box, opacity, colour, size = text_leaves(given)
    loss = lambda: (draw(with_text(given, [box, opacity, colour, size]), TEXT_VIEWPORT) - target).abs().mean()  # noqa: E731
    first = loss().item()
    optimiser = torch.optim.Adam([box, size], lr=0.03)
    schedule = torch.optim.lr_scheduler.StepLR(optimiser, step_size=300, gamma=0.2)
    for _ in range(900):
        optimiser.zero_grad()
        loss().backward()
        optimiser.step()
        schedule.step()
    assert loss().item() < first / 10
    assert size.item() == pytest.approx(16.0, abs=0.1)
    # Where the line is drawn, which is what the image can teach: it starts
    # as far from the box's left edge as it is from the top, and its middle
    # is on the middle of the box's height. The box's own numbers are free
    # to share that between them.
    line_height = lambda type_size: typography.line_height(100, 600) * type_size / 100  # noqa: E731
    left = (box[0, 0] + (box[0, 3] - line_height(size)) / 2).item()
    assert left == pytest.approx(10.3 + (22.4 - line_height(16.0)) / 2, abs=0.1)
    assert (box[0, 1] + box[0, 3] / 2).item() == pytest.approx(9.6 + 22.4 / 2, abs=0.1)


def test_a_text_that_does_not_touch_its_target_has_no_gradient_in_its_box():
    """Moving it changes which pixels differ and not how much. A button's
    width and height only move its line, so they have none either. Its type
    size, colour and opacity change how much ink there is."""
    target = draw(worded(([50.7, 40.3, 40.6, 16.27], "button", "Save", 14.2, 600, [0.1, 0.1, 0.12, 1], 0.9)), TEXT_VIEWPORT)
    given = worded(([4.3, 4.45, 40.6, 16.27], "button", "Save", 14.2, 600, [0.1, 0.1, 0.12, 1], 0.9))
    tensors = text_leaves(given)
    loss = (draw(with_text(given, tensors), TEXT_VIEWPORT) - target).abs().mean()
    assert [state(loss, number) for number in tensors] == ["zero", "non-zero", "non-zero", "non-zero"]
    # Zero, and yet the image depends on where the text is.
    weights = torch.rand(target.shape, generator=torch.Generator().manual_seed(1), dtype=F64)
    assert state((draw(with_text(given, tensors), TEXT_VIEWPORT) * weights).sum(), tensors[0]) == "non-zero"
    # The same loss with the box cut out of the computation is something else.
    cut = [tensors[0].detach(), *tensors[1:]]
    assert state((draw(with_text(given, cut), TEXT_VIEWPORT) - target).abs().mean(), tensors[0]) == "disconnected"


def test_text_under_an_opaque_element_or_without_opacity_alpha_or_size_has_zero_gradients():
    row = ([12.4, 9.3, 44.6, 16.2], "button", "Save", 14.2, 600, [0.1, 0.1, 0.12, 1.0], 0.9)
    target = draw(worded(([13.1, 9.9, 44.6, 16.2], *row[1:])), TEXT_VIEWPORT)

    def states(given: Elements, extra: Elements | None = None) -> list[str]:
        tensors = text_leaves(given)
        drawn = with_text(given, tensors)
        if extra is not None:
            join = lambda name: None if getattr(drawn, name) is None else torch.cat([getattr(drawn, name), getattr(extra, name)])  # noqa: E731
            drawn = Elements(join("box"), join("fill"), join("corner_radius"), join("opacity"), text_colour=join("text_colour"), type_size=join("type_size"), text=(*drawn.text, *extra.text))
        loss = (draw(drawn, TEXT_VIEWPORT) - target).abs().mean()
        return [state(loss, number) for number in tensors]

    cover = worded(([6.2, 4.1, 80.5, 40.6], "label", "", 15.0, 400, [0, 0, 0, 1], 1.0))
    cover = Elements(cover.box, torch.tensor([[0.2, 0.4, 0.8, 1.0]], dtype=F64), cover.corner_radius, cover.opacity, text_colour=cover.text_colour, type_size=cover.type_size, text=cover.text)
    assert states(worded(row), cover) == ["zero", "zero", "zero", "zero"]
    assert states(worded((*row[:6], 0.0))) == ["zero", "non-zero", "zero", "zero"]
    assert states(worded((*row[:5], [0.1, 0.1, 0.12, 0.0], 0.9))) == ["zero", "zero", "non-zero", "zero"]
    # A type size at or below zero draws no text: a stated limit, with no gradient to leave it by.
    for size in (0.0, -3.0):
        assert states(worded((*row[:3], size, *row[4:]))) == ["zero", "zero", "zero", "zero"]
        assert draw(worded((*row[:3], size, *row[4:])), TEXT_VIEWPORT).abs().max() == 0


def test_no_number_of_a_text_gives_a_gradient_that_is_not_finite():
    rows = (
        ([4.3, 5.2, 40.6, 9.4], "label", "Low box", 16.0, 400, [0.1, 0.1, 0.12, 1.0], 1.0),
        ([6.0, 20.0, 0.0, 8.0], "button", "No width", 12.0, 500, [0.1, 0.1, 0.12, 1.0], 1.0),
        ([8.0, 30.0, 30.0, -4.0], "label", "Negative", 12.0, 500, [0.1, 0.1, 0.12, 1.0], 1.0),
        ([20.0, 40.0, 30.0, 12.0], "button", "Nothing", 0.0, 500, [0.1, 0.1, 0.12, 1.0], 1.0),
        ([40.0, 50.0, 30.0, 12.0], "text-area", "Tiny\ntext", 0.01, 500, [0.1, 0.1, 0.12, 1.0], 0.0),
        ([50.0, 10.0, 30.0, 12.0], "label", "Huge", 400.0, 900, [0.1, 0.1, 0.12, 1.0], 1.0),
    )
    for dtype in (F64, torch.float32):
        given = worded(*rows, dtype=dtype)
        tensors = text_leaves(given)
        image = draw(with_text(given, tensors), TEXT_VIEWPORT)
        assert torch.isfinite(image).all() and image.min() >= 0 and image.max() <= 1 + 1e-4
        for gradient in torch.autograd.grad((image**2).sum(), tensors):
            assert torch.isfinite(gradient).all()


def test_scenes_with_text_in_a_batch_are_drawn_as_they_are_alone():
    """A batch's masks are padded to one size for each element; its other
    numbers of a text are stacked."""
    first, second = worded(*WORDED[:2]), worded(*WORDED[2:])
    texts = []
    for one, other in zip(first.text, second.text):
        rows, columns = max(one.mask.shape[0], other.mask.shape[0]), max(one.mask.shape[1], other.mask.shape[1])
        padded = [torch.nn.functional.pad(text.mask, (0, columns - text.mask.shape[1], 0, rows - text.mask.shape[0])) for text in (one, other)]
        texts.append(Text(torch.stack(padded), *(torch.stack([getattr(one, name), getattr(other, name)]) for name in ("origin", "advance", "line_height", "placement")), one.texel))
    stack = lambda name: torch.stack([getattr(first, name), getattr(second, name)])  # noqa: E731
    together = Elements(stack("box"), stack("fill"), stack("corner_radius"), stack("opacity"), text_colour=stack("text_colour"), type_size=stack("type_size"), text=tuple(texts))
    batch = draw(together, TEXT_VIEWPORT, 2.0)
    assert batch.shape == (2, 136, 192, 4)
    assert torch.allclose(batch[0], draw(first, TEXT_VIEWPORT, 2.0), atol=1e-12)
    assert torch.allclose(batch[1], draw(second, TEXT_VIEWPORT, 2.0), atol=1e-12)


def test_draw_refuses_text_it_cannot_read():
    good = worded(*WORDED)
    with pytest.raises(ValueError, match="together or not at all"):
        draw(Elements(good.box, good.fill, good.corner_radius, good.opacity, text=good.text), TEXT_VIEWPORT)
    with pytest.raises(ValueError, match="together or not at all"):
        draw(Elements(good.box, good.fill, good.corner_radius, good.opacity, text_colour=good.text_colour, type_size=good.type_size), TEXT_VIEWPORT)
    with pytest.raises(ValueError, match="type_size is"):
        draw(Elements(good.box, good.fill, good.corner_radius, good.opacity, text_colour=good.text_colour, type_size=good.type_size[:2], text=good.text), TEXT_VIEWPORT)
    with pytest.raises(ValueError, match="one for each"):
        draw(Elements(good.box, good.fill, good.corner_radius, good.opacity, text_colour=good.text_colour, type_size=good.type_size, text=good.text[:2]), TEXT_VIEWPORT)


@needs_apple_gpu
@pytest.mark.parametrize("rows", [WORDED, WORDED_PAST_THE_VIEWPORT], ids=["roles", "past the viewport"])
def test_text_on_the_apple_gpu_path_agrees_with_the_cpu_forward_and_backward(rows):
    for scale in (1.0, 2.0):
        with torch.no_grad():
            on_gpu = draw(worded(*rows, dtype=torch.float32, device="mps"), TEXT_VIEWPORT, scale)
            on_cpu = draw(worded(*rows), TEXT_VIEWPORT, scale)
        assert on_gpu.device.type == "mps" and on_gpu.dtype == torch.float32
        assert (on_gpu.cpu().double() - on_cpu).abs().max().item() < 1e-4
    given = worded(*rows)
    target = draw(worded(*[([x + 0.4, y - 0.3, w, h], role, text, size + 0.5, weight, colour, opacity - 0.1) for (x, y, w, h), role, text, size, weight, colour, opacity in rows]), TEXT_VIEWPORT)
    on_cpu = text_leaves(given)
    wanted = torch.autograd.grad(((draw(with_text(given, on_cpu), TEXT_VIEWPORT) - target) ** 2).sum(), on_cpu)
    given = worded(*rows, dtype=torch.float32, device="mps")
    on_gpu = text_leaves(given)
    found = torch.autograd.grad(((draw(with_text(given, on_gpu), TEXT_VIEWPORT) - target.float().to("mps")) ** 2).sum(), on_gpu)
    for attribute, ours, theirs in zip(TEXT_ATTRIBUTES, found, wanted):
        assert ours.device.type == "mps"
        assert torch.allclose(ours.cpu().double(), theirs, rtol=2e-3, atol=2e-3), attribute


# --- the shadow ----------------------------------------------------------------------------------
#
# A row here is (box, corner radius, opacity, shadow colour, shadow offset,
# shadow blur): an element with no fill, so that only its shadow is drawn.

SHADOWED = (
    ([4.37, 3.83, 22.21, 13.12], 3.3, 0.97, [0.1, 0.1, 0.15, 0.6], [0.4, 1.7], 3.4),
    ([14.31, 9.72, 18.44, 11.27], 0.4, 0.9, [0.3, 0.1, 0.05, 0.8], [-1.6, 2.4], 1.3),
    ([9.53, 6.26, 20.18, 15.09], 6.2, 0.7, [0.1, 0.2, 0.5, 0.7], [2.2, -0.9], 5.1),
)
SHADOWED_PAST_THE_VIEWPORT = (
    ([-5.42, 6.37, 14.81, 10.26], 3.2, 0.9, [0.4, 0.1, 0.1, 0.9], [1.1, 2.1], 3.2),
    ([13.33, -4.61, 12.72, 10.44], 2.6, 0.9, [0.1, 0.4, 0.1, 0.9], [-0.7, 1.4], 2.3),
    ([31.27, 20.66, 13.38, 11.73], 4.1, 0.9, [0.1, 0.1, 0.4, 0.9], [0.6, 3.3], 4.8),
)
# Numbers chosen so that no corner radius is on its bound of zero, and no
# pixel's centre on a line that runs in from a corner at 45 degrees, where the
# nearest side changes and a gradient is one-sided.
SHADOW_ATTRIBUTES = ("box", "corner_radius", "opacity", "shadow_colour", "shadow_offset", "shadow_blur")
BLACK = [0.0, 0.0, 0.0, 1.0]


def shadowed(*rows, dtype=F64, device="cpu") -> Elements:
    """Elements from (box, corner radius, opacity, shadow colour, shadow offset, shadow blur) rows, without a fill."""
    tensor = lambda values: torch.tensor(values, dtype=dtype, device=device)  # noqa: E731
    return Elements(
        box=tensor([row[0] for row in rows]),
        fill=torch.zeros(len(rows), 4, dtype=dtype, device=device),
        corner_radius=tensor([row[1] for row in rows]),
        opacity=tensor([row[2] for row in rows]),
        shadow_colour=tensor([row[3] for row in rows]),
        shadow_offset=tensor([row[4] for row in rows]),
        shadow_blur=tensor([row[5] for row in rows]),
    )


def cast(*rows, dtype=F64, device="cpu") -> Elements:
    """Elements from (box, fill, corner radius, opacity, elevation) rows: each
    element's shadow is what its elevation casts."""
    plain = elements(*[row[:4] for row in rows], dtype=dtype, device=device)
    return Elements(plain.box, plain.fill, plain.corner_radius, plain.opacity, **shadow_of(torch.tensor([row[4] for row in rows], dtype=dtype, device=device)))


def lifted_scene(viewport, *rows) -> scene_schema.Scene:
    """A validated scene from (box, fill, corner radius, opacity, elevation) rows: the first is the root."""
    scene = scene_of(viewport, *[row[:4] for row in rows]).to_json()
    for item, row in zip(scene["elements"], rows):
        item["style"]["elevation"] = row[4]
    return scene_schema.validate(scene, [], viewport)


def shadow_leaves(given: Elements) -> list[torch.Tensor]:
    return [getattr(given, name).detach().clone().requires_grad_(True) for name in SHADOW_ATTRIBUTES]


def with_shadow(given: Elements, tensors: list[torch.Tensor]) -> Elements:
    """`given` with these tensors for its box, corner radius, opacity and its shadow's three."""
    box, radius, opacity, colour, offset, blur = tensors
    return Elements(box, given.fill, radius, opacity, shadow_colour=colour, shadow_offset=offset, shadow_blur=blur)


def stated_fall(box: list[float], radius: float, offset: list[float], blur: float, pixels: tuple[int, int], side: int = 16) -> np.ndarray:
    """The fall of alpha the runtime renderer states for a shadow, as a share
    of its full alpha: 1 where the distance d from the moved outline is at
    or below -blur, 0 where d >= blur, a smoothstep between. Each pixel's
    mean, from side by side sample points. Everything is in pixels."""
    width, height = pixels
    xs = (np.arange(width * side) + 0.5) / side
    ys = (np.arange(height * side) + 0.5) / side
    left, top, wide, high = box[0] + offset[0], box[1] + offset[1], box[2], box[3]
    dx = np.abs(xs - (left + wide / 2))[None, :] - (wide / 2 - radius)
    dy = np.abs(ys - (top + high / 2))[:, None] - (high / 2 - radius)
    distance = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0) - radius
    along = np.clip((blur - distance) / (2 * blur), 0, 1)
    return (along * along * (3 - 2 * along)).reshape(height, side, width, side).mean(axis=(1, 3))


def moved_shadows(rows):
    """The rows with every number changed a little: a target to differ from."""
    return [
        ([x + 0.7, y - 0.4, w + 0.9, h - 0.6], r * 0.8, o - 0.1, [min(c + 0.07, 0.98) for c in colour], [across - 0.5, down + 0.6], blur * 0.8 + 0.3)
        for (x, y, w, h), r, o, colour, (across, down), blur in rows
    ]


def test_an_elevation_casts_a_black_shadow_moved_down_by_half_of_it_with_a_blur_of_it():
    """The runtime renderer's rule, read from what `shadow_of` gives, and its
    alpha, read from the runtime renderer."""
    given = shadow_of(torch.tensor([3.0, 0.0, -1.5, 12.0], dtype=F64))
    assert given["shadow_colour"].tolist() == [[0, 0, 0, runtime_renderer.SHADOW_ALPHA], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, runtime_renderer.SHADOW_ALPHA]]
    assert given["shadow_offset"].tolist() == [[0, 1.5], [0, 0], [0, 0], [0, 6.0]]
    assert given["shadow_blur"].tolist() == [3.0, 0.0, 0.0, 12.0]
    assert set(given) == {"shadow_colour", "shadow_offset", "shadow_blur"}


def test_a_shadow_fades_in_below_one_unit_of_elevation_and_is_full_from_there_up():
    """Issue #51. The alpha is 0.24 times the elevation below one unit and
    0.24 from one unit up, to the last bit in both float sizes; the offset
    and the blur are half the elevation and the elevation at any elevation."""
    assert training_renderer.SHADOW_FULL_FROM == runtime_renderer.SHADOW_FULL_FROM == 1.0
    heights = [0.005, 0.25, 0.5, 1.0, 1.5, 2.0, 12.0]
    for dtype in (F64, torch.float32):
        given = shadow_of(torch.tensor(heights, dtype=dtype))
        full = torch.tensor(0.24, dtype=dtype).item()
        assert given["shadow_colour"][:, 3].tolist() == pytest.approx([0.0012, 0.06, 0.12, full, full, full, full], rel=1e-6)
        assert given["shadow_colour"][3:, 3].tolist() == [full] * 4
        assert given["shadow_colour"][:, :3].abs().max() == 0
        assert given["shadow_offset"].tolist() == [[0, torch.tensor(height, dtype=dtype).item() / 2] for height in heights]
        assert given["shadow_blur"].tolist() == torch.tensor(heights, dtype=dtype).tolist()
    # The runtime renderer's own full alpha at each of these elevations.
    assert shadow_of(torch.tensor(heights, dtype=F64))["shadow_colour"][:, 3].tolist() == pytest.approx([runtime_renderer.shadow_alpha(height) for height in heights], rel=1e-12)


@pytest.mark.parametrize("scale", [1.0, 2.0, 3.5])
def test_an_elevation_a_hair_above_zero_changes_no_pixel_by_half_a_level(scale):
    """An elevation of 0.005, as a scene model writes for a true zero: under
    elements with no fill, where nothing hides a shadow, on nothing and over
    an opaque page, no channel of any pixel moves by half a level of 255."""
    page = ([0.0, 0.0, 40.0, 28.0], [0.95, 0.95, 0.92, 1.0], 0.0, 1.0)
    panels = (([8.3, 4.2, 22.4, 11.6], [0, 0, 0, 0], 3.2, 1.0), ([4.0, 18.0, 30.0, 6.0], [0, 0, 0, 0], 0.0, 1.0))
    for rows in (panels, (page, *panels)):
        lifted = [0.0] * (len(rows) - 2) + [0.005, 0.005]
        flat = draw(cast(*[(*row, 0.0) for row in rows]), VIEWPORT, scale)
        barely = draw(cast(*[(*row, height) for row, height in zip(rows, lifted)]), VIEWPORT, scale)
        # Its full alpha is 0.0012, under a third of a level. At its full alpha of 0.24 it was 61 levels.
        assert 0 < (barely - flat).abs().max().item() * 255 <= 0.5


@pytest.mark.parametrize("elevation", [1.0, 1.5, 2.0, 12.0])
def test_from_one_unit_of_elevation_up_the_shadow_is_the_one_drawn_before_there_was_a_fade(elevation):
    """Black at alpha 0.24, moved down by half the elevation, with a blur of
    the elevation, given here as a shadow's own three numbers: the same
    image, bit for bit."""
    row = ([8.3, 4.2, 22.4, 11.6], [0.2, 0.4, 0.8, 0.6], 3.2, 0.9)
    stated = shadowed((row[0], row[2], row[3], [0.0, 0.0, 0.0, 0.24], [0.0, elevation / 2], elevation))
    before = Elements(stated.box, elements(row).fill, stated.corner_radius, stated.opacity, shadow_colour=stated.shadow_colour, shadow_offset=stated.shadow_offset, shadow_blur=stated.shadow_blur)
    for scale in (1.0, 2.0):
        assert torch.equal(draw(cast((*row, elevation)), VIEWPORT, scale), draw(before, VIEWPORT, scale))


def test_inside_the_fade_the_picture_pushes_an_elevation_written_above_a_true_zero_down():
    """What the render loss needed (issue #18): a see-through panel whose
    true elevation is zero, written at 0.005, costs next to nothing; written
    at half a unit it costs, and the gradient says lower it."""
    page, panel = ([0.0, 0.0, 40.0, 28.0], [0.95, 0.95, 0.92, 1.0], 0.0, 1.0), ([8.3, 4.2, 22.4, 11.6], [0, 0, 0, 0], 3.2, 1.0)
    plain = elements(page, panel)
    given = lambda elevation: Elements(plain.box, plain.fill, plain.corner_radius, plain.opacity, **shadow_of(torch.stack([torch.zeros((), dtype=F64), elevation])))  # noqa: E731
    target = draw(given(torch.tensor(0.0, dtype=F64)), VIEWPORT)
    cost = {}
    for height in (0.005, 0.5):
        elevation = torch.tensor(height, dtype=F64, requires_grad=True)
        loss = render_loss(given(elevation), target)
        (pull,) = torch.autograd.grad(loss, elevation)
        cost[height] = loss.item()
        assert pull.item() > 0
    assert 0 < cost[0.005] < cost[0.5] / 50 and cost[0.5] > 1e-4


@pytest.mark.parametrize("scale", [1.0, 2.0, 3.5])
@pytest.mark.parametrize("radius", [0.0, 2.0, 6.0])
@pytest.mark.parametrize("elevation", [2.0, 4.0, 12.0])
def test_a_shadow_is_the_fall_of_alpha_the_runtime_renderer_states(scale, radius, elevation):
    """The visual presets' elevations, on a square corner and on round ones:
    the stated shadow, from sample points taken by this file, with nothing
    else drawn."""
    box, viewport = [15.37, 9.21, 26.44, 18.83], (56, 52)
    ours = draw(cast((box, [0, 0, 0, 0], radius, 1.0, elevation)), viewport, scale)
    pixels = (int(viewport[0] * scale), int(viewport[1] * scale))
    stated = runtime_renderer.SHADOW_ALPHA * stated_fall([value * scale for value in box], radius * scale, [0, elevation / 2 * scale], elevation * scale, pixels)
    # A pixel's share is taken along one direction, which is off at a corner:
    # most at a square corner of a blur of two pixels, the smallest here.
    sharp = radius == 0 and elevation * scale < 5
    assert np.abs(ours[..., 3].numpy() - stated).max() < (0.016 if sharp else 0.006)
    assert np.abs(ours[..., 3].numpy() - stated).mean() < 0.0005
    # Black and nothing else: the colour channels are premultiplied.
    assert ours[..., :3].abs().max() == 0
    # Its full alpha deep inside, where there is such a place, and nothing far outside.
    if elevation == 2.0:
        assert ours[int(19 * scale), int(28 * scale), 3].item() == pytest.approx(runtime_renderer.SHADOW_ALPHA, abs=1e-12)
    assert ours[0, 0, 3] == 0


def test_a_shadow_is_drawn_under_its_own_fill_and_fades_with_the_elements_opacity():
    row = ([8.0, 6.0, 20.0, 10.0], [0.2, 0.6, 0.8, 1.0], 0.0, 1.0, 4.0)
    image = draw(cast(row), VIEWPORT)
    # The fill, wherever the element is; under its lower edge, the shadow moved down.
    assert image[10, 18].tolist() == [0.2, 0.6, 0.8, 1.0]
    below, above = image[17, 18], image[4, 18]
    assert below[:3].abs().max() == 0 and 0.1 < below[3] < 0.24
    assert 0 < above[3] < below[3]
    half = draw(cast((*row[:3], 0.5, row[4])), VIEWPORT)
    assert torch.allclose(half[17, 18], below * 0.5, atol=1e-15)
    # A colour of its own, and its alpha.
    plain = elements(row[:4])
    coloured = Elements(plain.box, plain.fill, plain.corner_radius, plain.opacity, shadow_colour=torch.tensor([[0.8, 0.2, 0.4, 0.5]], dtype=F64), shadow_offset=torch.tensor([[0.0, 2.0]], dtype=F64), shadow_blur=torch.tensor([4.0], dtype=F64))
    pixel = draw(coloured, VIEWPORT)[17, 18]
    assert torch.allclose(pixel, torch.tensor([0.8, 0.2, 0.4, 1.0], dtype=F64) * below[3] / 0.24 * 0.5, atol=1e-15)


def test_elements_without_a_shadow_are_drawn_as_they_were_before_there_were_shadows():
    plain = elements(*OVERLAPPING)
    no_elevation = cast(*[(*row, 0.0) for row in OVERLAPPING])
    no_alpha = Elements(plain.box, plain.fill, plain.corner_radius, plain.opacity, shadow_colour=torch.zeros(4, 4, dtype=F64), shadow_offset=torch.ones(4, 2, dtype=F64), shadow_blur=torch.full((4,), 3.0, dtype=F64))
    for scale in (1.0, 2.0):
        assert torch.equal(draw(no_elevation, VIEWPORT, scale), draw(plain, VIEWPORT, scale))
        assert torch.equal(draw(no_alpha, VIEWPORT, scale), draw(plain, VIEWPORT, scale))


def test_a_shadow_agrees_with_the_runtime_renderer():
    """Elements at an opacity of 1 with the visual presets' elevations, on
    square corners and on round ones, on whole numbers and off them. (Over
    paint and under an opacity below 1, `renderer check` compares the two.)"""
    rows = (
        ([0, 0, 96, 64], [0.95, 0.95, 0.9, 1], 0, 1, 0),
        ([6, 5, 30, 18], [1, 1, 1, 1], 0, 1, 2),
        ([44.6, 5.2, 22.3, 16.8], [0.9, 0.3, 0.2, 0.5], 6, 1, 4),
        ([8, 32, 34, 18], [0.2, 0.4, 0.8, 0.8], 8, 1, 8),
        ([54, 30, 32, 16], [1, 1, 1, 1], 0, 1, 12),
        ([72.4, 6.3, 18.2, 12.6], [0.1, 0.1, 0.12, 1], 5, 1, 3),
    )
    scene = lifted_scene((96, 64), *rows)
    for scale in (1.0, 2.0):
        ours = draw(elements_of(scene, F64), (96, 64), scale).numpy() * 255
        theirs = premultiplied(runtime_renderer.draw(scene, scale))
        assert np.abs(ours - theirs).max() < 6
        assert np.abs(ours - theirs).mean() < 0.6


def test_a_scenes_shadows_are_read_from_its_elevations_in_drawing_order():
    rows = (([1.0, 1.0, 38.0, 26.0], [1, 1, 1, 1], 2.0, 1.0, 0.0), ([6.0, 5.0, 20.0, 12.0], [0.2, 0.4, 0.8, 1], 3.0, 0.9, 4.0))
    given = elements_of(lifted_scene(VIEWPORT, *rows), F64)
    assert given.shadow_blur.tolist() == [0.0, 4.0]
    assert given.shadow_offset.tolist() == [[0.0, 0.0], [0.0, 2.0]]
    assert given.shadow_colour.tolist() == [[0, 0, 0, 0], [0, 0, 0, runtime_renderer.SHADOW_ALPHA]]
    assert torch.equal(draw(given, VIEWPORT), draw(cast(*rows), VIEWPORT))


def test_a_blur_is_used_from_zero_up_and_a_shadow_without_one_is_the_outline_itself():
    # Upright edges, and a corner of which one side is on a whole number:
    # there a share taken along one direction is the true one.
    box, colour = [4.3, 5.0, 20.6, 9.0], [0.3, 0.1, 0.5, 0.8]
    sharp = draw(shadowed((box, 0.0, 1.0, colour, [1.2, 2.0], 0.0)), VIEWPORT)
    assert torch.allclose(sharp, draw(elements(([5.5, 7.0, 20.6, 9.0], colour, 0.0, 1.0)), VIEWPORT), atol=1e-12)
    assert torch.equal(draw(shadowed((box, 0.0, 1.0, colour, [1.2, 2.0], -1.5)), VIEWPORT), sharp)
    # A wider blur spreads the same alpha further: along a row through the
    # middle, whose two edges are upright, the alpha's sum does not change.
    sums = [draw(shadowed((box, 0.0, 1.0, colour, [1.2, 2.0], blur)), VIEWPORT)[11, :, 3].sum().item() for blur in (0.0, 0.7, 2.6, 4.0)]
    assert sums == pytest.approx([0.8 * 20.6] * 4, abs=1e-12)


def test_deep_inside_a_shadow_a_pixel_has_its_full_alpha_in_32_bit_floats():
    """As wide as a screen: deep inside, the share is 1 to the last bit."""
    given = shadowed(([20.0, 4.0, 900.0, 40.0], 6.0, 1.0, [0.0, 0.0, 0.0, 0.5], [0.0, 3.0], 6.0), dtype=torch.float32)
    image = draw(given, (960, 54))
    assert image.dtype == torch.float32 and (image[20:34, 40:900, 3] == 0.5).all()


@pytest.mark.parametrize("rows", [SHADOWED, SHADOWED_PAST_THE_VIEWPORT], ids=["overlapping", "past the viewport"])
@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_a_shadows_gradients_agree_with_finite_differences_on_the_cpu_in_64_bit_floats(rows, scale):
    """Elements with no fill: whatever reaches a box, a corner radius or an
    opacity reaches it through the shadow."""
    given = shadowed(*rows)
    target = draw(shadowed(*moved_shadows(rows)), VIEWPORT, scale)
    weights = torch.rand(target.shape, generator=torch.Generator().manual_seed(4), dtype=F64) * 2 - 1
    scalars = {
        "squared difference from a target image": lambda tensors: ((draw(with_shadow(given, tensors), VIEWPORT, scale) - target) ** 2).sum(),
        "weighted sum of the image": lambda tensors: (draw(with_shadow(given, tensors), VIEWPORT, scale) * weights).sum(),
    }
    for name, scalar in scalars.items():
        tensors = shadow_leaves(given)
        analytic = torch.autograd.grad(scalar(tensors), tensors)
        numeric = central_differences(scalar, tensors)
        for attribute, ours, theirs in zip(SHADOW_ATTRIBUTES, analytic, numeric):
            assert theirs.abs().max() > 1e-3, f"{attribute} does not move the {name}"
            assert torch.allclose(ours, theirs, rtol=1e-6, atol=1e-5), f"{attribute}, {name}: {(ours - theirs).abs().max()}"


def test_a_shadows_side_exactly_on_a_pixels_centre_has_its_gradient():
    """A box on whole numbers with an offset of a unit and a half, as an
    elevation of 3 gives a true scene: the shadow's upper and lower sides run
    through pixel centres. The shadow is smooth there, so a central
    difference is right, and the gradient must be too."""
    given = shadowed(([6.0, 5.0, 21.0, 10.0], 2.0, 0.9, [0.1, 0.1, 0.2, 0.7], [0.0, 1.5], 3.0))
    target = draw(shadowed(([6.6, 5.3, 21.4, 9.6], 1.6, 0.8, [0.2, 0.1, 0.3, 0.8], [0.4, 2.0], 2.6)), VIEWPORT)
    scalar = lambda tensors: ((draw(with_shadow(given, tensors), VIEWPORT) - target) ** 2).sum()  # noqa: E731
    tensors = shadow_leaves(given)
    analytic = torch.autograd.grad(scalar(tensors), tensors)
    numeric = central_differences(scalar, tensors)
    for attribute, ours, theirs in zip(SHADOW_ATTRIBUTES, analytic, numeric):
        assert theirs.abs().max() > 1e-3, attribute
        assert torch.allclose(ours, theirs, rtol=1e-6, atol=1e-5), f"{attribute}: {(ours - theirs).abs().max()}"


@pytest.mark.parametrize("scale", [1.0, 2.0])
@pytest.mark.parametrize("heights", [[3.3, 1.7, 6.4], [0.37, 0.83, 0.16]], ids=["full", "fading in"])
def test_an_elevations_gradient_agrees_with_finite_differences_through_the_rule(scale, heights):
    """What a scene model gives is the elevation: its gradient is the
    offset's and the blur's, through `shadow_of`, and below one unit the
    alpha's too."""
    rows = [(row[0], [0, 0, 0, 0], row[1], row[2]) for row in SHADOWED]
    plain = elements(*rows)
    given = lambda elevation: Elements(plain.box, plain.fill, plain.corner_radius, plain.opacity, **shadow_of(elevation))  # noqa: E731
    target = draw(given(torch.tensor([4.1, 2.2, 7.3], dtype=F64)), VIEWPORT, scale)
    scalar = lambda tensors: ((draw(given(tensors[0]), VIEWPORT, scale) - target) ** 2).sum()  # noqa: E731
    elevation = torch.tensor(heights, dtype=F64, requires_grad=True)
    (ours,) = torch.autograd.grad(scalar([elevation]), elevation)
    (theirs,) = central_differences(scalar, [elevation])
    assert theirs.abs().min() > 1e-3
    assert torch.allclose(ours, theirs, rtol=1e-6, atol=1e-5), (ours - theirs).abs().max()


def test_an_elevation_of_zero_casts_nothing_and_has_no_gradient():
    """A stated limit: no shadow is drawn at zero or below it, so the picture
    cannot say that an elevation of zero should rise. The number is in the
    computation, and its gradient is zero."""
    plain = elements(([8.4, 6.3, 20.6, 12.2], [0, 0, 0, 0], 3.2, 0.9))
    given = lambda elevation: Elements(plain.box, plain.fill, plain.corner_radius, plain.opacity, **shadow_of(elevation))  # noqa: E731
    target = draw(given(torch.tensor([4.0], dtype=F64)), VIEWPORT)
    for height, expected in ((0.0, "zero"), (-2.0, "zero"), (0.5, "non-zero"), (3.0, "non-zero")):
        elevation = torch.tensor([height], dtype=F64, requires_grad=True)
        assert state(render_loss(given(elevation), target), elevation) == expected, height
    assert draw(given(torch.tensor([0.0], dtype=F64)), VIEWPORT).abs().max() == 0
    # Just above zero: next to nothing, where there was a whole shadow under the element before the fade.
    assert 0 < draw(given(torch.tensor([1e-9], dtype=F64)), VIEWPORT)[12, 18, 3].item() < 1e-9
    # At one unit exactly the shadow is the full one, and its alpha has the gradient of a full shadow: none.
    one = torch.tensor([1.0], dtype=F64, requires_grad=True)
    (pull,) = torch.autograd.grad(shadow_of(one)["shadow_colour"].sum(), one)
    assert pull.item() == 0.0


SHADOW_MOVES = {
    "position": (([6.3, 5.2, 18.4, 12.6], 3.2, 1.0, BLACK, [0.0, 2.0], 4.0), ([8.9, 7.4, 18.4, 12.6], 3.2, 1.0, BLACK, [0.0, 2.0], 4.0)),
    "offset": (([8.3, 6.2, 20.4, 11.6], 3.2, 1.0, [0, 0, 0, 0.5], [-2.1, 0.6], 3.0), ([8.3, 6.2, 20.4, 11.6], 3.2, 1.0, [0, 0, 0, 0.5], [1.7, 3.2], 3.0)),
    "colour": (([8.3, 6.2, 20.4, 11.6], 3.2, 1.0, [0.6, 0.2, 0.3, 0.3], [0.0, 2.0], 4.0), ([8.3, 6.2, 20.4, 11.6], 3.2, 1.0, [0.1, 0.3, 0.6, 0.8], [0.0, 2.0], 4.0)),
    "opacity": (([8.3, 6.2, 20.4, 11.6], 3.2, 0.3, BLACK, [0.0, 2.5], 5.0), ([8.3, 6.2, 20.4, 11.6], 3.2, 0.95, BLACK, [0.0, 2.5], 5.0)),
    "blur": (([8.3, 6.2, 20.4, 11.6], 3.2, 1.0, [0, 0, 0, 0.6], [0.0, 2.0], 1.2), ([8.3, 6.2, 20.4, 11.6], 3.2, 1.0, [0, 0, 0, 0.6], [0.0, 2.0], 6.4)),
    # By the rule: the offset is half the blur at both ends, and so all the way.
    "elevation": (([8.3, 5.2, 20.4, 10.6], 3.2, 1.0, [0, 0, 0, 0.24], [0.0, 1.0], 2.0), ([8.3, 5.2, 20.4, 10.6], 3.2, 1.0, [0, 0, 0, 0.24], [0.0, 4.5], 9.0)),
}


@pytest.mark.parametrize("name", SHADOW_MOVES)
@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_moving_a_shadow_toward_its_target_lowers_the_render_loss(name, scale):
    start, end = (shadowed(row) for row in SHADOW_MOVES[name])
    target = draw(end, VIEWPORT, scale)
    losses = []
    for step in range(9):
        along = step / 8
        tensors = [(getattr(start, attribute) * (1 - along) + getattr(end, attribute) * along).requires_grad_(True) for attribute in SHADOW_ATTRIBUTES]
        loss = render_loss(with_shadow(start, tensors), target, scale)
        losses.append(loss.item())
        if step < 8:
            found = torch.autograd.grad(loss, tensors, allow_unused=True)
            toward = sum((gradient * (getattr(end, attribute) - getattr(start, attribute))).sum() for attribute, gradient in zip(SHADOW_ATTRIBUTES, found))
            assert toward.item() < 0, f"at step {step} the gradient does not point toward the target"
    assert all(later < earlier for earlier, later in zip(losses, losses[1:])), losses
    assert losses[-1] == 0.0


def test_gradient_descent_on_the_render_loss_brings_an_elevation_to_its_targets():
    """A panel over a page, lifted by 2 where its target is lifted by 7: the
    elevation alone is learned, through the rule."""
    page, panel = ([0.0, 0.0, 40.0, 28.0], [0.95, 0.95, 0.92, 1.0], 0.0, 1.0), ([8.3, 4.2, 22.4, 11.6], [1.0, 1.0, 1.0, 1.0], 3.2, 1.0)
    plain = elements(page, panel)
    given = lambda elevation: Elements(plain.box, plain.fill, plain.corner_radius, plain.opacity, **shadow_of(torch.stack([torch.zeros((), dtype=F64), elevation])))  # noqa: E731
    target = draw(given(torch.tensor(7.0, dtype=F64)), VIEWPORT)
    elevation = torch.tensor(2.0, dtype=F64, requires_grad=True)
    optimiser = torch.optim.Adam([elevation], lr=0.05)
    schedule = torch.optim.lr_scheduler.StepLR(optimiser, step_size=200, gamma=0.1)
    for _ in range(600):
        optimiser.zero_grad()
        render_loss(given(elevation), target).backward()
        optimiser.step()
        schedule.step()
    assert elevation.item() == pytest.approx(7.0, abs=0.05)


def test_a_shadow_apart_from_its_target_under_an_opaque_element_or_without_opacity_or_alpha_has_zero_gradients():
    # A band that runs past the top and bottom of the viewport, apart from
    # its target: only its upright sides are in the picture. Moving it
    # changes which pixels differ and not how much, and so does its blur.
    target = draw(shadowed(([28.7, -30.0, 7.6, 90.0], 2.2, 0.9, BLACK, [0.0, 1.5], 2.0)), VIEWPORT)
    tensors = shadow_leaves(shadowed(([6.4, -30.0, 7.6, 90.0], 2.2, 0.9, BLACK, [0.0, 1.5], 2.0)))
    given = shadowed(([6.4, -30.0, 7.6, 90.0], 2.2, 0.9, BLACK, [0.0, 1.5], 2.0))
    loss = render_loss(with_shadow(given, tensors), target)
    (box,) = torch.autograd.grad(loss, tensors[0], retain_graph=True)
    assert box[0, [0, 1, 3]].abs().max().item() <= 1e-12 and box[0, 2].abs().item() > 1e-6
    assert [state(loss, number) for number in tensors[1:]] == ["zero", "non-zero", "non-zero", "zero", "zero"]
    # Zero, and yet the image depends on where the shadow is and how blurred.
    weights = torch.rand(target.shape, generator=torch.Generator().manual_seed(1), dtype=F64)
    image = (draw(with_shadow(given, tensors), VIEWPORT) * weights).sum()
    assert state(image, tensors[0]) == "non-zero" and state(image, tensors[4]) == "non-zero" and state(image, tensors[5]) == "non-zero"
    # The same loss with the blur cut out of the computation is something else.
    assert state(render_loss(with_shadow(given, [*tensors[:5], tensors[5].detach()]), target), tensors[5]) == "disconnected"

    # Under an opaque element that hides the whole shadow.
    target = draw(shadowed(*SHADOWED[:2]), VIEWPORT)
    covered = shadow_leaves(shadowed(([14.4, 10.3, 12.6, 8.2], 2.2, 0.9, BLACK, [0.0, 1.5], 3.0)))
    cover = shadowed(([6.2, 4.1, 30.5, 22.6], 0.0, 1.0, [0, 0, 0, 0], [0.0, 0.0], 0.0))
    both = Elements(
        torch.cat([covered[0], cover.box]),
        torch.tensor([[0, 0, 0, 0], [0.2, 0.4, 0.8, 1.0]], dtype=F64),
        torch.cat([covered[1], cover.corner_radius]),
        torch.cat([covered[2], cover.opacity]),
        shadow_colour=torch.cat([covered[3], cover.shadow_colour]),
        shadow_offset=torch.cat([covered[4], cover.shadow_offset]),
        shadow_blur=torch.cat([covered[5], cover.shadow_blur]),
    )
    assert [state(render_loss(both, target), number) for number in covered] == ["zero"] * 6

    # Without opacity: only the opacity would show it. Without alpha: only the alpha.
    row = ([8.4, 7.3, 20.6, 14.2], 3.2, 0.0, [0.1, 0.1, 0.2, 0.8], [0.5, 2.0], 4.0)
    unseen = shadow_leaves(shadowed(row))
    assert [state(render_loss(with_shadow(shadowed(row), unseen), target), number) for number in unseen] == ["zero", "zero", "non-zero", "zero", "zero", "zero"]
    row = ([8.4, 7.3, 20.6, 14.2], 3.2, 0.9, [0.1, 0.1, 0.2, 0.0], [0.5, 2.0], 4.0)
    unseen = shadow_leaves(shadowed(row))
    assert [state(render_loss(with_shadow(shadowed(row), unseen), target), number) for number in unseen] == ["zero", "zero", "zero", "non-zero", "zero", "zero"]


def test_scenes_with_shadows_in_a_batch_are_drawn_as_they_are_alone():
    first, second = shadowed(*SHADOWED[:2]), shadowed(*SHADOWED_PAST_THE_VIEWPORT[:2])
    names = ("box", "fill", *SHADOW_ATTRIBUTES[1:])
    together = Elements(**{name: torch.stack([getattr(first, name), getattr(second, name)]) for name in names})
    batch = draw(together, VIEWPORT, 2.0)
    assert torch.equal(batch[0], draw(first, VIEWPORT, 2.0))
    assert torch.equal(batch[1], draw(second, VIEWPORT, 2.0))


def test_draw_refuses_a_shadow_it_cannot_read():
    good = shadowed(*SHADOWED)
    plain = (good.box, good.fill, good.corner_radius, good.opacity)
    with pytest.raises(ValueError, match="together or not at all"):
        draw(Elements(*plain, shadow_colour=good.shadow_colour, shadow_blur=good.shadow_blur), VIEWPORT)
    with pytest.raises(ValueError, match="shadow_colour is"):
        draw(Elements(*plain, shadow_colour=good.shadow_colour[:, :3], shadow_offset=good.shadow_offset, shadow_blur=good.shadow_blur), VIEWPORT)
    with pytest.raises(ValueError, match="shadow_offset is"):
        draw(Elements(*plain, shadow_colour=good.shadow_colour, shadow_offset=good.shadow_blur, shadow_blur=good.shadow_blur), VIEWPORT)
    with pytest.raises(ValueError, match="shadow_blur is"):
        draw(Elements(*plain, shadow_colour=good.shadow_colour, shadow_offset=good.shadow_offset, shadow_blur=good.shadow_blur[:2]), VIEWPORT)


def test_no_number_of_a_shadow_gives_a_gradient_that_is_not_finite():
    """A blur of zero, one below zero, one far wider than the box, a box on
    whole numbers whose corners' lines run through pixel centres, a box of
    no size and a corner radius past its bound."""
    rows = (
        ([4.3, 5.2, 20.6, 9.4], 2.0, 1.0, [0.1, 0.1, 0.1, 0.8], [0.0, 0.0], 0.0),
        ([6.0, 8.0, 12.0, 8.0], 0.0, 1.0, [0.1, 0.1, 0.1, 0.8], [0.0, 2.0], 4.0),
        ([8.0, 3.0, 12.0, 8.0], 0.0, 1.0, [0.1, 0.1, 0.1, 0.8], [1.0, 1.0], -1.0),
        ([20.0, 10.0, 0.0, 6.0], 1.0, 1.0, [0.1, 0.1, 0.1, 0.8], [0.0, 1.0], 2.0),
        ([22.0, 12.0, 9.0, 6.0], 30.0, 1.0, [0.1, 0.1, 0.1, 0.8], [0.0, 1.0], 60.0),
    )
    for dtype in (F64, torch.float32):
        given = shadowed(*rows, dtype=dtype)
        tensors = shadow_leaves(given)
        image = draw(with_shadow(given, tensors), VIEWPORT)
        assert torch.isfinite(image).all() and image.min() >= 0 and image.max() <= 1
        for gradient in torch.autograd.grad((image**2).sum(), tensors):
            assert torch.isfinite(gradient).all()
    # The box of no size casts nothing.
    assert draw(shadowed(rows[3]), VIEWPORT).abs().max() == 0


@needs_apple_gpu
@pytest.mark.parametrize("rows", [SHADOWED, SHADOWED_PAST_THE_VIEWPORT], ids=["overlapping", "past the viewport"])
def test_a_shadow_on_the_apple_gpu_path_agrees_with_the_cpu_forward_and_backward(rows):
    for scale in (1.0, 2.0):
        with torch.no_grad():
            on_gpu = draw(shadowed(*rows, dtype=torch.float32, device="mps"), VIEWPORT, scale)
            on_cpu = draw(shadowed(*rows), VIEWPORT, scale)
        assert on_gpu.device.type == "mps" and on_gpu.dtype == torch.float32
        assert (on_gpu.cpu().double() - on_cpu).abs().max().item() < 1e-4
    target = draw(shadowed(*moved_shadows(rows)), VIEWPORT)
    given = shadowed(*rows)
    on_cpu = shadow_leaves(given)
    wanted = torch.autograd.grad(((draw(with_shadow(given, on_cpu), VIEWPORT) - target) ** 2).sum(), on_cpu)
    given = shadowed(*rows, dtype=torch.float32, device="mps")
    on_gpu = shadow_leaves(given)
    found = torch.autograd.grad(((draw(with_shadow(given, on_gpu), VIEWPORT) - target.float().to("mps")) ** 2).sum(), on_gpu)
    for attribute, ours, theirs in zip(SHADOW_ATTRIBUTES, found, wanted):
        assert ours.device.type == "mps"
        assert torch.allclose(ours.cpu().double(), theirs, rtol=2e-3, atol=2e-3), attribute


# --- what the module says of itself -----------------------------------------------------------


def test_the_starting_support_matrix_names_every_primitive_and_claims_only_what_is_drawn():
    rows = {row["primitive"]: row for row in training_renderer.SUPPORT}
    assert list(rows) == ["rounded rectangle with fill and opacity", "border", "text", "shadow"]
    drawn = rows["rounded rectangle with fill and opacity"]
    assert drawn["drawn"] and drawn["gradients"] == ("x", "y", "width", "height", "corner_radius", "fill", "opacity")
    assert drawn["not_differentiable"] == ("drawing order",)
    border = rows["border"]
    assert border["drawn"] and border["stage"] == 2
    assert border["gradients"] == ("border_width", "border_colour", "x", "y", "width", "height", "corner_radius", "opacity")
    text = rows["text"]
    assert text["drawn"] and text["stage"] == 2
    assert text["gradients"] == ("x", "y", "width", "height", "text_colour", "opacity", "type_size")
    # Font choice, shaping and line wrapping are stated as not differentiable.
    assert text["not_differentiable"][:3] == ("font choice", "shaping", "line wrapping")
    shadow = rows["shadow"]
    assert shadow["drawn"] and shadow["stage"] == 3
    # Offset, colour and opacity, as the spec lists them; the blur, whose own
    # check passes; the scene's one value for all of it; and the element's.
    assert shadow["gradients"] == ("shadow_offset", "shadow_colour", "shadow_blur", "elevation", "x", "y", "width", "height", "corner_radius", "opacity")
    assert shadow["not_differentiable"] == ("drawing order",)
    # Every primitive of the scene schema is drawn: this is the last stage.
    assert all(row["drawn"] for row in rows.values()) and training_renderer.NOT_DRAWN == ()
    assert training_renderer.STAGE == 3


def test_the_limits_of_text_are_written_down():
    limits = " ".join(training_renderer.LIMITS)
    for stated in ("one font, Inter", "nine weights", "type weight receive no gradient", "Nothing is wrapped, elided or clipped", "texels to the em", "stroke's width", "runtime renderer's rule", "type size at or below zero", "no glyph"):
        assert stated in limits, stated


def test_the_limits_of_a_shadow_are_written_down():
    limits = " ".join(training_renderer.LIMITS)
    for stated in ("elevation at or below zero casts no shadow and receives no gradient", "fades in", "one-sided at one unit", "blur is used from zero up", "taken along the direction to the outline's nearest point", "45 degrees", "not pulled toward it", "pays for a shadow"):
        assert stated in limits, stated


def test_what_the_render_loss_cannot_see_is_written_down():
    """For the report: where the picture is not the runtime renderer's, what
    receives no gradient, and what neither renderer draws."""
    unseen = training_renderer.NOT_SEEN
    assert {line.split(":")[0] for line in unseen} == {"Drawn, but not as the runtime renderer draws it", "No gradient", "Drawn by neither renderer"}
    stated = " ".join(unseen)
    for effect in ("32 rings", "mean of the stated alpha", "over any backdrop and under any opacity", "its tangent", "softer, by about a texel", "8 bits a channel", "drawing order", "type weight", "elevation of zero", "under an opaque element", "does not find one", "clipping"):
        assert effect in stated, effect
    # Issue #48: a fault of the runtime renderer that is fixed is not in the list.
    assert "#46" not in stated and "nested outlines" not in stated
