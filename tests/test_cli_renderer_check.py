"""Command-line tests for `renderer check` (test seam 2).

The real command is run on the committed check configuration, in a records
folder of the test's own, and the tests assert on what it wrote: the record,
its support matrix and the doctor record it is tied to. Refusals and failures
are provoked with configurations written here.
"""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = REPO_ROOT / "configs" / "renderer" / "check-v5.json"
EARLIER_CONFIG = REPO_ROOT / "configs" / "renderer" / "check-v4.json"
STAGE_ONE_CONFIG = REPO_ROOT / "configs" / "renderer" / "check-v1.json"
STAGE_TWO_CONFIG = REPO_ROOT / "configs" / "renderer" / "check-v3.json"
RECTANGLE = "rounded rectangle with fill and opacity"
ATTRIBUTES = ["x", "y", "width", "height", "corner_radius", "fill", "opacity"]
# What each drawn primitive's row of the support matrix lists, and the same
# attributes in the order the record's rows come in.
MATRIX = {
    RECTANGLE: (1, ATTRIBUTES),
    "border": (2, ["border_width", "border_colour", "x", "y", "width", "height", "corner_radius", "opacity"]),
    "text": (2, ["x", "y", "width", "height", "text_colour", "opacity", "type_size"]),
    "shadow": (3, ["shadow_offset", "shadow_colour", "shadow_blur", "elevation", "x", "y", "width", "height", "corner_radius", "opacity"]),
}
SHADOW = ["shadow_colour", "shadow_offset", "shadow_blur"]
# The numbers of an `Elements` a primitive's gradients are compared in. A
# shadow's elevation is compared too, through the rule that makes it a shadow.
CHECKED = {
    RECTANGLE: ATTRIBUTES,
    "border": ["x", "y", "width", "height", "corner_radius", "opacity", "border_colour", "border_width"],
    "text": ["x", "y", "width", "height", "opacity", "text_colour", "type_size"],
    "shadow": ["x", "y", "width", "height", "corner_radius", "opacity", *SHADOW],
    "together": ["x", "y", "width", "height", "corner_radius", "fill", "opacity", "border_colour", "border_width", "text_colour", "type_size", *SHADOW],
}
ON_KINKS = [
    "square-corners", "whole-numbers", "border-square", "border-whole-numbers", "panels-on-whole-numbers", "text-in-a-low-box", "workspace-on-whole-numbers",
    "shadow-small", "shadow-square", "shadow-whole-numbers", "lifted-workspace-on-whole-numbers",
]  # fmt: skip
# The one scene a shadow's numbers are given in and not cast by an elevation.
OWN_NUMBERS = "shadow-of-its-own-numbers"
needs_apple_gpu = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="PyTorch reports no usable Apple GPU")


def run_cli(*args: str | Path, cwd: Path = REPO_ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "core_ultra", *map(str, args)], capture_output=True, text=True, cwd=cwd, timeout=600)


@pytest.fixture(scope="module")
def folder(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("renderer-check")


@pytest.fixture(scope="module")
def run(folder) -> subprocess.CompletedProcess[str]:
    """`renderer check` on the committed configuration, run once."""
    return run_cli("renderer", "check", "--records", folder / "records")


@pytest.fixture(scope="module")
def record(run, folder) -> dict:
    (path,) = (folder / "records" / "renderer").glob("*.json")
    return json.loads(path.read_text())


def small_config() -> dict:
    """The committed configuration cut down to one scene, one move and one
    zero-gradient case for each drawn primitive, at one scale."""
    config = json.loads(CONFIG.read_text())
    config["scales"] = [1]
    config["scenes"] = [entry for entry in config["scenes"] if entry["name"] in ("one-rounded", "border-alone", "text-alone", "shadow-alone")]
    for group in ("moves", "zero_gradients"):
        config[group] = [next(entry for entry in config[group] if entry["primitive"] == primitive) for primitive in MATRIX]
    return config


def has_shadow(entry: dict) -> bool:
    return any(item.get("elevation", 0) != 0 or any(name in item for name in SHADOW) for item in entry["elements"])


def compared(entry: dict) -> list[str]:
    """The attributes a scene's gradients are compared in: its primitive's,
    and for a scene that draws several the numbers of those it has. With
    them the elevation, where the scene's shadows are what elevations cast."""
    if entry["primitive"] != "together":
        return CHECKED[entry["primitive"]] + ["elevation"] * (entry["primitive"] == "shadow" and entry["name"] != OWN_NUMBERS)
    found = [
        attribute
        for attribute in CHECKED["together"]
        if attribute in ATTRIBUTES or attribute.startswith("border") or (attribute in SHADOW and has_shadow(entry)) or (attribute in ("text_colour", "type_size") and any(item.get("text") for item in entry["elements"]))
    ]
    return found + ["elevation"] * has_shadow(entry)


def write(folder: Path, name: str, config: object) -> Path:
    path = folder / name
    path.write_text(json.dumps(config))
    return path


# --- the record ------------------------------------------------------------------


@needs_apple_gpu
def test_the_check_passes_and_says_where_it_saved_its_record(run, folder):
    assert run.returncode == 0, run.stdout + run.stderr
    assert "Check              PASSED" in run.stdout
    (path,) = (folder / "records" / "renderer").glob("*-stage-3-*.json")
    assert f"Saved record       {path}" in run.stdout
    assert f"Record SHA-256     {hashlib.sha256(path.read_bytes()).hexdigest()}" in run.stdout


def test_the_record_is_tied_to_a_doctor_record_saved_beside_it(run, record, folder):
    doctor_path = folder / "records" / record["doctor"]["record"]
    assert hashlib.sha256(doctor_path.read_bytes()).hexdigest() == record["doctor"]["sha256"]
    assert json.loads(doctor_path.read_text())["environment_id"] == record["doctor"]["environment_id"]
    assert f"Doctor record      {doctor_path}" in run.stdout
    assert record["kind"] == "renderer-check" and record["training_renderer_stage"] == 3
    assert record["config"] == json.loads(CONFIG.read_text())


def test_the_record_says_which_training_renderer_it_checked_by_the_hash_of_its_source_file(run, record):
    """`render_loss.vouch` lets a render loss be trained through the training
    renderer only on a record of the file as it is (issue #51)."""
    assert record["schema_version"] == 4
    assert record["training_renderer_sha256"] == hashlib.sha256((REPO_ROOT / "src" / "core_ultra" / "training_renderer.py").read_bytes()).hexdigest()
    assert f"source SHA-256 {record['training_renderer_sha256']}" in run.stdout


def test_the_support_matrix_lists_each_primitive_whether_it_is_drawn_and_its_gradients(record):
    matrix = {row["primitive"]: row for row in record["support_matrix"]}
    assert list(matrix) == [RECTANGLE, "border", "text", "shadow"]

    for name, (stage, attributes) in MATRIX.items():
        drawn = matrix[name]
        assert drawn["drawn"] is True and drawn["stage"] == stage
        assert [cell["attribute"] for cell in drawn["attributes"]] == attributes
        assert all(cell["gradient"] is True for cell in drawn["attributes"])
        assert "drawing order" in drawn["not_differentiable"]

    # The final matrix: every primitive of the scene schema is drawn.
    assert record["not_drawn"] == []
    assert matrix["text"]["not_differentiable"] == ["font choice", "shaping", "line wrapping", "drawing order"]
    assert matrix["shadow"]["not_differentiable"] == ["drawing order"]
    assert any("past half the box's shorter side" in limit for limit in record["limits"])
    assert any("border width below zero" in limit for limit in record["limits"])


def test_the_record_says_what_text_is_drawn_from_and_writes_its_limits_down(record):
    text = record["text"]
    assert text["font"] == "Inter" and text["weights"] == [100, 200, 300, 400, 500, 600, 700, 800, 900]
    assert text["mask_texels_to_the_em"] == 128 and text["mask_bits"] == 8
    limits = " ".join(record["limits"])
    for stated in ("font choice and shaping are not differentiable", "Line wrapping is not differentiable", "type weight receive no gradient", "texels to the em", "stroke's width"):
        assert stated in limits, stated


@needs_apple_gpu
def test_every_cell_of_every_drawn_primitive_is_verified_on_the_cpu_and_on_the_apple_gpu_path(record):
    for drawn in record["support_matrix"]:
        if not drawn["drawn"]:
            continue
        assert drawn["drawn_verified"] is True, drawn["primitive"]
        for cell in drawn["attributes"]:
            assert cell == {"attribute": cell["attribute"], "gradient": True, "finite_differences_on_cpu": True, "apple_gpu_path": True, "verified": True}
    assert record["passed"] is True
    assert record["sections_passed"] == {"finite_differences": True, "apple_gpu_path": True, "moves": True, "zero_gradients": True, "support_matrix": True}


def test_each_primitive_has_scenes_of_its_own_that_draw_it_alone(record):
    """What verifies a primitive's cells is that primitive's own drawing: a
    border's scenes have no fill and no text, a text's no fill and no border,
    a shadow's none of the three, and no other scene has a shadow."""
    scenes = record["config"]["scenes"]
    assert {entry["primitive"] for entry in scenes} == {*MATRIX, "together"}
    for entry in scenes:
        for item in entry["elements"]:
            if entry["primitive"] == "together":
                continue
            assert (item["fill"][3] == 0) == (entry["primitive"] != RECTANGLE) or item["fill"][3] == 0
            assert (item.get("border_width", 0) != 0) <= (entry["primitive"] == "border")
            assert bool(item.get("text")) <= (entry["primitive"] == "text")
            assert (item.get("elevation", 0) != 0 or any(name in item for name in SHADOW)) <= (entry["primitive"] == "shadow")
        if entry["primitive"] == "text":
            assert any(item.get("text") for item in entry["elements"])
        if entry["primitive"] == "shadow":
            assert has_shadow(entry)
            # A scene the runtime renderer draws gives an elevation and nothing more of a shadow.
            assert entry.get("leaves_viewport") or not any(name in item for item in entry["elements"] for name in SHADOW)
    # The scenes that draw everything draw each primitive on one element at least.
    for entry in (entry for entry in scenes if entry["name"].startswith("workspace")):
        assert any(item["fill"][3] > 0 and item.get("border_width", 0) > 0 and item.get("text") for item in entry["elements"])
    # And the two that draw all four have an element with a fill, a border, a text and a shadow.
    lifted = [entry for entry in scenes if entry["name"].startswith("lifted-workspace")]
    assert len(lifted) == 2
    for entry in lifted:
        assert any(item["fill"][3] > 0 and item.get("border_width", 0) > 0 and item.get("text") and item.get("elevation", 0) > 0 for item in entry["elements"])
    for primitive in MATRIX:
        mine = [entry for entry in scenes if entry["primitive"] == primitive]
        # Finite differences, edges on whole numbers, and elements past the viewport's edges.
        assert any(not entry.get("on_kinks") and not entry.get("leaves_viewport") for entry in mine)
        assert any(entry.get("on_kinks") for entry in mine) and any(entry.get("leaves_viewport") for entry in mine)
        assert any(len(entry["elements"]) > 2 for entry in mine)
        assert any(entry["primitive"] == primitive for entry in record["config"]["moves"])
        assert any(entry["primitive"] == primitive for entry in record["config"]["zero_gradients"])


def test_finite_differences_cover_every_attribute_of_every_scene_not_on_kinks(record):
    section = record["finite_differences"]
    assert section["device"] == "cpu" and section["dtype"] == "float64"
    assert section["scenes_left_out"] == ON_KINKS
    scenes = [entry for entry in record["config"]["scenes"] if not entry.get("on_kinks")]
    seen = {(row["scene"], row["primitive"], row["scale"], row["scalar"], row["attribute"]) for row in section["rows"]}
    assert seen == {
        (entry["name"], entry["primitive"], scale, scalar, attribute)
        for entry in scenes
        for scale in record["config"]["scales"]
        for scalar in ("squared_difference_from_target", "weighted_sum")
        # A scene that draws several primitives is compared in the numbers of those it has.
        for attribute in compared(entry)
    }
    for row in section["rows"]:
        assert row["passed"] is True
        # A gradient of zero everywhere would agree with anything.
        assert row["largest_gradient"] > 1e-3, row
        assert row["largest_error"] <= section["absolute_tolerance"] + section["relative_tolerance"] * row["largest_gradient"]


@needs_apple_gpu
def test_the_apple_gpu_path_is_run_forward_and_backward_and_its_fallbacks_are_listed(record):
    gpu = record["apple_gpu_path"]
    assert gpu["available"] is True and gpu["dtype"] == "float32"
    assert gpu["ran_without_cpu_fallback"] is True and gpu["error"] is None
    assert gpu["unsupported_operations"] == [] and gpu["cpu_fallback_operations"] == []
    assert gpu["profile"]["ok"] is True and gpu["profile"]["profiler_output_seen"] is True
    assert gpu["profile"]["profiler_reported_no_fallbacks"] is True

    scenes = [entry["name"] for entry in record["config"]["scenes"]]
    assert {(row["scene"], row["scale"]) for row in gpu["forward"]} == {(scene, scale) for scene in scenes for scale in record["config"]["scales"]}
    assert all(row["passed"] and row["largest_difference"] <= gpu["tolerances"]["image_tolerance"] for row in gpu["forward"])
    # Backward is compared wherever finite differences were taken.
    assert {row["scene"] for row in gpu["backward"]} == set(scenes) - set(ON_KINKS)
    for primitive, attributes in CHECKED.items():
        assert {row["attribute"] for row in gpu["backward"] if row["primitive"] == primitive} == {*attributes, *(["elevation"] if primitive in ("shadow", "together") else [])}
    assert {row["attribute"] for row in gpu["backward"] if row["scene"] == "panels"} == set(CHECKED["together"]) - {"text_colour", "type_size", *SHADOW}
    assert {(row["scene"], row["scale"], row["scalar"], row["attribute"]) for row in gpu["backward"]} == {
        (row["scene"], row["scale"], row["scalar"], row["attribute"]) for row in record["finite_differences"]["rows"]
    }
    assert all(row["passed"] for row in gpu["backward"])


def test_every_move_lowers_the_render_loss_at_every_step_and_ends_at_zero(record):
    moves = record["moves"]
    assert {row["name"] for row in moves} == {entry["name"] for entry in record["config"]["moves"]}
    for row in moves:
        losses = row["render_loss"]
        assert len(losses) == 9 and losses[-1] == 0.0
        assert all(later < earlier for earlier, later in zip(losses, losses[1:]))
        assert all(slope < 0 for slope in row["slope_along_the_move"])
        assert row["passed"] is True


def test_zero_gradients_are_told_apart_from_a_disconnected_computation(record):
    cases = {(row["name"], row["scale"]): row for row in record["zero_gradients"]}
    apart = {cell["attribute"]: cell for cell in cases[("no-overlap-with-the-target", 1)]["attributes"]}
    assert [apart[name]["state"] for name in ATTRIBUTES] == ["zero", "zero", "non-zero", "non-zero", "zero", "non-zero", "non-zero"]
    # Position is part of the computation and the image depends on it; only the loss does not.
    assert apart["x"]["largest_gradient"] is not None and apart["x"]["image_depends_on_it"] is True
    hidden = cases[("under-an-opaque-element", 1)]["attributes"]
    assert [cell["state"] for cell in hidden] == ["zero"] * 7
    assert not any(cell["image_depends_on_it"] for cell in hidden)
    for row in cases.values():
        assert row["passed"] is True
        assert [cell["attribute"] for cell in row["attributes"]] == CHECKED[row["primitive"]]
        assert {cell["state_when_cut_out"] for cell in row["attributes"]} == {"disconnected"}


def test_a_border_of_no_width_has_a_gradient_in_its_width_and_none_in_its_colour(record):
    """What tells "nothing to learn" from "nothing drawn yet": the width of a
    border that is not there has a gradient, and its colour rightly has none."""
    cases = {(row["name"], row["scale"]): row for row in record["zero_gradients"]}
    cells = {cell["attribute"]: cell for cell in cases[("border-of-no-width", 1)]["attributes"]}
    assert cells["border_width"]["state"] == "non-zero" and cells["border_colour"]["state"] == "zero"
    cells = {cell["attribute"]: cell for cell in cases[("border-of-no-alpha", 1)]["attributes"]}
    assert cells["border_width"]["state"] == "zero" and cells["border_colour"]["state"] == "non-zero"
    apart = {cell["attribute"]: cell for cell in cases[("border-without-overlap", 1)]["attributes"]}
    assert [apart[name]["state"] for name in ("x", "y", "border_width", "border_colour")] == ["zero", "zero", "non-zero", "non-zero"]
    assert apart["x"]["image_depends_on_it"] is True


def test_a_texts_box_has_no_gradient_where_the_placing_rule_does_not_use_it(record):
    """Legitimate zeros of the rule that places a text, each in the computation."""
    cases = {(row["name"], row["scale"]): {cell["attribute"]: cell for cell in row["attributes"]} for row in record["zero_gradients"]}
    apart = cases[("text-without-overlap", 1)]
    assert [apart[name]["state"] for name in CHECKED["text"]] == ["zero", "zero", "zero", "zero", "non-zero", "non-zero", "non-zero"]
    assert apart["x"]["image_depends_on_it"] is True and apart["x"]["state_when_cut_out"] == "disconnected"
    line = cases[("a-line-from-the-left", 2)]
    assert line["width"]["state"] == "zero" and line["width"]["image_depends_on_it"] is False
    assert {line[name]["state"] for name in CHECKED["text"] if name != "width"} == {"non-zero"}
    area = cases[("a-text-area", 1)]
    assert [area[name]["state"] for name in ("x", "y", "width", "height", "type_size")] == ["non-zero", "non-zero", "zero", "zero", "non-zero"]


def test_type_size_passes_its_own_check(record):
    """The spec lists type size among text's gradients only if its check
    passes: finite differences, the Apple GPU path, a move and the zero cases."""
    rows = [row for row in record["finite_differences"]["rows"] if row["primitive"] == "text" and row["attribute"] == "type_size"]
    assert len(rows) >= 8 and all(row["passed"] and row["largest_gradient"] > 1e-3 for row in rows)
    (cell,) = [cell for cell in record["support_matrix"][2]["attributes"] if cell["attribute"] == "type_size"]
    assert cell["finite_differences_on_cpu"] is True
    moves = [row for row in record["moves"] if row["name"] == "type-size"]
    assert len(moves) == len(record["config"]["scales"]) and all(row["passed"] for row in moves)


def test_the_blur_passes_its_own_check(record):
    """The spec lists the blur among a shadow's gradients only if its check
    passes: finite differences, the Apple GPU path, a move and the zero cases."""
    rows = [row for row in record["finite_differences"]["rows"] if row["primitive"] == "shadow" and row["attribute"] == "shadow_blur"]
    assert len(rows) >= 8 and all(row["passed"] and row["largest_gradient"] > 1e-3 for row in rows)
    (cell,) = [cell for cell in record["support_matrix"][3]["attributes"] if cell["attribute"] == "shadow_blur"]
    assert cell["finite_differences_on_cpu"] is True
    moves = [row for row in record["moves"] if row["name"] == "shadow-blur"]
    assert len(moves) == len(record["config"]["scales"]) and all(row["passed"] for row in moves)
    # Where a blur rightly has no gradient: it spreads the same alpha over more pixels.
    cases = {(row["name"], row["scale"]): {cell["attribute"]: cell for cell in row["attributes"]} for row in record["zero_gradients"]}
    apart = cases[("shadow-apart-from-its-target", 1)]
    assert apart["shadow_blur"]["state"] == "zero" and apart["shadow_blur"]["image_depends_on_it"] is True
    assert [apart[name]["state"] for name in CHECKED["shadow"]] == ["zero", "zero", "non-zero", "zero", "zero", "non-zero", "non-zero", "zero", "zero"]


def test_an_elevation_is_verified_through_the_rule_and_never_differenced_at_zero(record):
    """What a scene gives is the elevation. Its gradient is compared wherever
    a scene's shadows are what its elevations cast, on the CPU and on the
    Apple GPU path; at zero, where no shadow is drawn, it must be zero."""
    rows = [row for row in record["finite_differences"]["rows"] if row["attribute"] == "elevation"]
    scenes = {entry["name"]: entry for entry in record["config"]["scenes"]}
    assert {row["scene"] for row in rows} == {name for name, entry in scenes.items() if has_shadow(entry) and name != OWN_NUMBERS and not entry.get("on_kinks")}
    for row in rows:
        assert row["passed"] and row["largest_gradient"] > 1e-3
        elevations = [item.get("elevation", 0) for item in scenes[row["scene"]]["elements"]]
        assert row["numbers"] == len(elevations) and row["numbers_at_zero"] == elevations.count(0)
    # The scene that draws all four has elements without an elevation among those with one.
    assert {row["numbers_at_zero"] for row in rows if row["scene"] == "lifted-workspace"} == {4}
    (cell,) = [cell for cell in record["support_matrix"][3]["attributes"] if cell["attribute"] == "elevation"]
    assert cell["verified"] is True
    assert "exactly zero" in record["definitions"]["elevation"]
    moves = [row for row in record["moves"] if row["name"] == "shadow-elevation"]
    assert len(moves) == len(record["config"]["scales"]) and all(row["passed"] for row in moves)


FADING = "shadow-fading-in"


def test_a_scene_whose_elevations_lie_between_zero_and_one_is_checked_where_a_shadow_fades_in(record):
    """Issue #51: below one unit of elevation a shadow's alpha is 0.24 times
    the elevation, in both renderers. The check's scene of such elevations:
    their gradients agree with finite differences, the two renderers agree
    with each other and with the stated shadow, and the picture says which
    way an elevation inside the fade should move."""
    (entry,) = [entry for entry in record["config"]["scenes"] if entry["name"] == FADING]
    elevations = [item["elevation"] for item in entry["elements"]]
    assert len(elevations) == 4 and all(0 < elevation < 1 for elevation in elevations)
    assert entry["primitive"] == "shadow" and not entry.get("on_kinks") and not entry.get("leaves_viewport")
    rows = [row for row in record["finite_differences"]["rows"] if row["scene"] == FADING and row["attribute"] == "elevation"]
    assert len(rows) == 2 * len(record["config"]["scales"])
    assert all(row["passed"] and row["numbers"] == 4 and row["numbers_at_zero"] == 0 and row["largest_gradient"] > 1e-3 for row in rows)
    agreed = [row for row in record["agreement"]["rows"] if row["scene"] == FADING]
    assert [row["scale"] for row in agreed] == record["config"]["scales"]
    for row in agreed:
        assert row["shadow_over_paint_or_under_opacity"] is False
        # At its full alpha the shadow of the least elevation here would be 50 levels from the stated one.
        assert row["runtime_against_exact_cover"]["largest_difference"] < 3
        assert row["training_against_runtime"]["largest_difference"] < 4
    for name in ("shadow-fading-in", "shadow-fading-out"):
        moves = [row for row in record["moves"] if row["name"] == name]
        assert len(moves) == len(record["config"]["scales"]) and all(row["passed"] for row in moves)
    assert "fades in" in record["definitions"]["elevation"]
    assert any("fades in" in limit for limit in record["limits"])


def test_the_earlier_configuration_of_this_stage_is_kept_as_it_ran_and_differs_in_the_fades_scene_and_moves_alone():
    ours, theirs = json.loads(CONFIG.read_text()), json.loads(EARLIER_CONFIG.read_text())
    assert (ours["version"], theirs["version"], ours["stage"], theirs["stage"]) == (5, 4, 3, 3)
    assert [entry for entry in ours["scenes"] if entry["name"] != FADING] == theirs["scenes"]
    assert [entry for entry in ours["moves"] if entry["name"] not in ("shadow-fading-in", "shadow-fading-out")] == theirs["moves"]
    assert {key: value for key, value in ours.items() if key not in ("version", "about", "scenes", "moves")} == {key: value for key, value in theirs.items() if key not in ("version", "about", "scenes", "moves")}


def test_a_shadow_of_no_elevation_has_a_gradient_in_nothing_but_the_alpha_it_does_not_have(record):
    """What tells "nothing to learn" from "nothing drawn": an elevation of
    zero casts no shadow, so where it would fall and how wide have no
    gradient, and each is still part of the computation."""
    cases = {(row["name"], row["scale"]): {cell["attribute"]: cell for cell in row["attributes"]} for row in record["zero_gradients"]}
    for scale in record["config"]["scales"]:
        cells = cases[("shadow-of-no-elevation", scale)]
        assert {name for name, cell in cells.items() if cell["state"] == "non-zero"} == {"shadow_colour"}
        assert {cell["state_when_cut_out"] for cell in cells.values()} == {"disconnected"}
    hidden = cases[("shadow-under-an-opaque-element", 1)]
    assert {cell["state"] for cell in hidden.values()} == {"zero"} and not any(cell["image_depends_on_it"] for cell in hidden.values())


def test_the_record_says_what_a_shadow_is_drawn_from_and_what_the_render_loss_cannot_see(record):
    shadow = record["shadow"]
    assert shadow["alpha"] == shadow["runtime_renderer_alpha"] == 0.24
    assert shadow["full_from_elevation"] == shadow["runtime_renderer_full_from_elevation"] == 1.0
    assert shadow["offset_in_elevations"] == [0.0, 0.5] and shadow["blur_in_elevations"] == 1.0 and shadow["runtime_renderer_outlines"] == 32
    unseen = record["not_seen_by_the_render_loss"]
    assert {line.split(":")[0] for line in unseen} == {"Drawn, but not as the runtime renderer draws it", "No gradient", "Drawn by neither renderer"}
    assert any("32 rings" in line and "over any backdrop and under any opacity" in line for line in unseen)
    # Issue #48: the list holds no fault of the runtime renderer that is fixed.
    assert not any("#46" in line or "nested outlines" in line for line in unseen)
    assert "#46" not in json.dumps(record["definitions"]) and "#46" not in json.dumps(record["config"])
    assert any("type weight" in line for line in unseen) and any("elevation of zero" in line for line in unseen)
    limits = " ".join(record["limits"])
    for stated in ("elevation at or below zero casts no shadow", "blur is used from zero up", "45 degrees"):
        assert stated in limits, stated


def test_agreement_with_the_runtime_renderer_is_reported_for_every_valid_scene(record):
    agreement = record["agreement"]
    assert agreement["scenes_left_out"] == [entry["name"] for entry in record["config"]["scenes"] if entry.get("leaves_viewport")]
    # One for each primitive, and the shadows whose numbers no elevation casts.
    assert len(agreement["scenes_left_out"]) == len(MATRIX) + 1 and OWN_NUMBERS in agreement["scenes_left_out"]
    valid = [entry["name"] for entry in record["config"]["scenes"] if not entry.get("leaves_viewport")]
    assert [(row["scene"], row["scale"]) for row in agreement["rows"]] == [(scene, scale) for scene in valid for scale in record["config"]["scales"]]
    for row in agreement["rows"]:
        for comparison in ("training_against_runtime", "training_against_exact_cover", "runtime_against_exact_cover"):
            numbers = row[comparison]
            assert set(numbers) == {"mean_absolute_difference", "share_of_pixels_over_16", "largest_difference"}
            assert 0 <= numbers["mean_absolute_difference"] <= numbers["largest_difference"] <= 255
        # The two renderers differ on a few pixels of a corner or a thin border and nowhere else.
        assert row["training_against_runtime"]["mean_absolute_difference"] < 1
        assert row["training_against_runtime"]["share_of_pixels_over_16"] < 0.03
        # The training renderer's own error: a small corner's few pixels, and the softness of a text's mask.
        assert row["training_against_exact_cover"]["mean_absolute_difference"] < 0.25
        assert row["training_against_exact_cover"]["largest_difference"] < (40 if row["primitive"] == "text" else 20)
    assert agreement["overall"]["scenes_drawn"] == len(agreement["rows"])


def test_agreement_is_reported_for_each_primitive(record):
    agreement = record["agreement"]
    assert list(agreement["by_primitive"]) == [*MATRIX, "together"]
    for primitive, summary in agreement["by_primitive"].items():
        mine = [row for row in agreement["rows"] if row["primitive"] == primitive]
        assert summary["scenes_drawn"] == len(mine) > 0
        for comparison in ("training_against_runtime", "training_against_exact_cover", "runtime_against_exact_cover"):
            assert summary[comparison]["largest_difference"] == max(row[comparison]["largest_difference"] for row in mine)


def test_a_shadows_agreement_is_summed_up_apart_over_paint_and_under_an_opacity_where_it_is_the_stated_one_too(record):
    """Scenes with a shadow over something painted, or under an opacity below
    1, are marked and summed up apart: it is where the runtime renderer's
    shadow would show if it were not the one it states. It is, in the two
    scenes that are about the shadow alone, to within 3 levels. The training
    renderer's shadow is the stated one in all of them."""
    agreement = record["agreement"]
    marked = {row["scene"] for row in agreement["rows"] if row["shadow_over_paint_or_under_opacity"]}
    assert marked == {"shadow-overlaps", "shadow-under-opacity", "lifted-workspace", "lifted-workspace-on-whole-numbers"}
    scales = len(record["config"]["scales"])
    assert agreement["shadow_over_paint_or_under_opacity"]["scenes_drawn"] == 4 * scales
    assert "is the one it states" in record["definitions"]["shadow_over_paint_or_under_opacity"]
    apart = [row for row in agreement["rows"] if row["primitive"] == "shadow" and row["shadow_over_paint_or_under_opacity"]]
    assert {row["scene"] for row in apart} == {"shadow-overlaps", "shadow-under-opacity"}
    assert all(row["runtime_against_exact_cover"]["largest_difference"] < 3 for row in apart)
    shadows = [row for row in agreement["rows"] if row["primitive"] == "shadow"]
    assert agreement["shadow_on_nothing_at_full_opacity"]["scenes_drawn"] == len(shadows) - 2 * scales
    for row in shadows:
        # A blur of two pixels and more: within four levels, square corners included.
        assert row["training_against_exact_cover"]["largest_difference"] < (13 if row["scene"] == "shadow-small" else 4)
        assert row["training_against_exact_cover"]["mean_absolute_difference"] < 0.02


def test_the_text_report_shows_the_matrix_the_checks_and_what_is_not_drawn(run):
    out = run.stdout
    assert "Support matrix" in out
    assert "rounded rectangle with fill and opacity" in out
    for name, (stage, attributes) in MATRIX.items():
        assert any(line.strip().startswith(name) and f"drawn (stage {stage})" in line for line in out.splitlines())
        assert all(any(line.strip().startswith(attribute) and "gradient verified" in line for line in out.splitlines()) for attribute in attributes)
    assert not any("not drawn (stage" in line for line in out.splitlines())
    for heading in ("Finite differences", "Apple GPU path", "Moves", "Zero gradients", "Agreement", "What the render loss cannot see"):
        assert heading in out
    # The agreement table is in parts, one for each primitive.
    lines = [line.strip() for line in out.splitlines()]
    assert [line for line in lines if line in (*MATRIX, "together")] == [*MATRIX, "together"]
    assert "Not drawn by this stage, so not compared: nothing; every primitive of the scene schema is drawn" in out
    assert "Inter at 9 weights, from masks of 128 texels to the em" in out
    assert "black at alpha 0.24 from an elevation of 1 up and in proportion below it," in out
    assert "moved down by half the elevation, with a blur of the elevation" in out
    assert "shadow, on nothing at an opacity of 1" in out and "shadow, over paint or under an opacity below 1" in out and "#46" not in out


# --- other outputs, refusals and failures ----------------------------------------------


def test_json_prints_the_record_and_nothing_else_on_stdout(folder):
    result = run_cli("renderer", "check", "--json", "--config", write(folder, "small.json", small_config()), "--records", folder / "json-records")
    printed = json.loads(result.stdout)
    (path,) = (folder / "json-records" / "renderer").glob("*.json")
    assert printed == json.loads(path.read_text())
    assert "Saved record" in result.stderr


def test_a_check_that_fails_exits_1_and_still_writes_the_record(folder):
    """The configuration states that position has a gradient where it has none."""
    config = small_config()
    case = config["zero_gradients"][0]
    case["zero"], case["non_zero"] = ["y", "corner_radius"], ["x", "width", "height", "fill", "opacity"]
    result = run_cli("renderer", "check", "--config", write(folder, "wrong.json", config), "--records", folder / "wrong-records")
    assert result.returncode == 1
    assert "Zero gradients     FAILED" in result.stdout and "Check              FAILED" in result.stdout
    (path,) = (folder / "wrong-records" / "renderer").glob("*.json")
    written = json.loads(path.read_text())
    assert written["passed"] is False and written["sections_passed"]["zero_gradients"] is False
    failed = [cell for cell in written["zero_gradients"][0]["attributes"] if not cell["passed"]]
    assert [(cell["attribute"], cell["expected"], cell["state"]) for cell in failed] == [("x", "non-zero", "zero")]


def test_a_tolerance_nothing_can_meet_leaves_the_cell_not_verified(folder):
    config = small_config()
    config["finite_differences"].update({"absolute_tolerance": 1e-300, "relative_tolerance": 1e-300})
    result = run_cli("renderer", "check", "--config", write(folder, "strict.json", config), "--records", folder / "strict-records")
    assert result.returncode == 1
    assert "NOT VERIFIED" in result.stdout and "Finite differences FAILED" in result.stdout
    (path,) = (folder / "strict-records" / "renderer").glob("*.json")
    written = json.loads(path.read_text())
    assert written["sections_passed"]["support_matrix"] is False
    cells = written["support_matrix"][0]["attributes"]
    assert not any(cell["verified"] for cell in cells if cell["finite_differences_on_cpu"] is False)
    assert any(cell["finite_differences_on_cpu"] is False for cell in cells)


def test_a_configuration_without_scenes_of_a_drawn_primitive_fails_and_says_which_cells_were_not_run(folder):
    """Nothing the renderer draws passes unverified: the stage 1 scenes alone
    leave the border's cells not run."""
    config = small_config()
    for group in ("scenes", "moves", "zero_gradients"):
        config[group] = [entry for entry in config[group] if entry["primitive"] == RECTANGLE]
    result = run_cli("renderer", "check", "--config", write(folder, "no-border.json", config), "--records", folder / "no-border-records")
    assert result.returncode == 1
    assert "Finite differences passed" in result.stdout and "Check              FAILED" in result.stdout
    (path,) = (folder / "no-border-records" / "renderer").glob("*.json")
    written = json.loads(path.read_text())
    assert written["sections_passed"]["finite_differences"] is True and written["sections_passed"]["support_matrix"] is False
    border = written["support_matrix"][1]
    assert border["primitive"] == "border" and border["drawn"] is True and border["drawn_verified"] is False
    assert all(cell["finite_differences_on_cpu"] is None and cell["verified"] is False for cell in border["attributes"])
    assert any(line.strip().startswith("border_width") and "not run" in line for line in result.stdout.splitlines())


def test_a_configuration_that_cannot_be_used_exits_2_with_every_problem_and_writes_nothing(folder):
    config = small_config()
    config["stage"] = 4
    config["scales"] = [0]
    config["scenes"][0]["elements"][0]["box"] = [5, 4, 400, 26]
    config["zero_gradients"][0]["zero"] = ["x"]
    result = run_cli("renderer", "check", "--config", write(folder, "bad.json", config), "--records", folder / "bad-records")
    assert result.returncode == 2
    assert "the check configuration cannot be used (3)" in result.stderr
    assert "stage is 4; the training renderer is at stage 3" in result.stderr
    assert "scales is not a list of numbers above zero" in result.stderr
    assert "zero and non_zero together do not name each of" in result.stderr
    assert not (folder / "bad-records").exists()

    # A scene that is not valid is refused for scene validation's own reasons.
    config = small_config()
    config["scenes"][0]["elements"][0]["box"] = [5, 4, 400, 26]
    result = run_cli("renderer", "check", "--config", write(folder, "invalid.json", config), "--records", folder / "bad-records")
    assert result.returncode == 2 and "outside_viewport" in result.stderr

    # A scene about one primitive draws that primitive alone, and names one that is drawn.
    config = small_config()
    config["scenes"][0]["elements"][0].update({"border_colour": [0, 0, 0, 1], "border_width": 2})
    config["scenes"][1]["elements"][0]["fill"] = [1, 1, 1, 1]
    config["scenes"][1]["elements"][0]["text"] = "Save"
    config["scenes"][2]["elements"][1]["border_width"] = 1
    config["scenes"][2]["elements"][0]["elevation"] = 3
    config["scenes"][3]["elements"][0]["fill"] = [1, 1, 1, 1]
    config["moves"][0]["primitive"] = "glow"
    config["moves"][2]["to"]["text"] = "Another"
    result = run_cli("renderer", "check", "--config", write(folder, "not-alone.json", config), "--records", folder / "bad-records")
    assert result.returncode == 2
    assert "has a border in a scene about the rounded rectangle" in result.stderr
    assert "has a fill in a scene about the border alone" in result.stderr
    assert "has text in a scene about the border" in result.stderr
    assert "has a border in a scene about the text" in result.stderr
    assert "from and to do not have the same text, role and type_weight" in result.stderr
    assert "has a shadow in a scene about the text" in result.stderr
    assert "has a fill in a scene about the shadow alone" in result.stderr
    assert "primitive is 'glow'; it is one of" in result.stderr

    # A scene the runtime renderer is to draw gives an elevation, not a shadow's own numbers; and an elevation is zero or more.
    config = small_config()
    config["scenes"][3]["elements"][0]["shadow_blur"] = 2
    config["zero_gradients"][3]["elements"][0]["elevation"] = -1
    result = run_cli("renderer", "check", "--config", write(folder, "own-numbers.json", config), "--records", folder / "bad-records")
    assert result.returncode == 2
    assert "gives a shadow's own numbers; a valid scene gives an elevation" in result.stderr
    assert "does not give elevation as a number of zero or more" in result.stderr

    # The configurations of the earlier stages are kept as they were, and each says it is of another stage.
    result = run_cli("renderer", "check", "--config", STAGE_ONE_CONFIG, "--records", folder / "bad-records")
    assert result.returncode == 2 and "stage is 1; the training renderer is at stage 3" in result.stderr
    result = run_cli("renderer", "check", "--config", STAGE_TWO_CONFIG, "--records", folder / "bad-records")
    assert result.returncode == 2 and "stage is 2; the training renderer is at stage 3" in result.stderr

    result = run_cli("renderer", "check", "--config", folder / "missing.json", "--records", folder / "bad-records")
    assert result.returncode == 2 and "cannot be read" in result.stderr
    result = run_cli("renderer", "check", "--config", write(folder, "list.json", []), "--records", folder / "bad-records")
    assert result.returncode == 2 and "is not a JSON object" in result.stderr
    assert not (folder / "bad-records").exists()


def test_the_caller_cannot_hide_a_cpu_fallback_by_allowing_it_in_the_environment(folder, monkeypatch):
    """The first run on the Apple GPU path is made with the fallback not
    allowed, whatever the environment the command was started in says."""
    if not torch.backends.mps.is_available():
        pytest.skip("PyTorch reports no usable Apple GPU")
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    result = run_cli("renderer", "check", "--json", "--config", write(folder, "small-again.json", small_config()), "--records", folder / "environment-records")
    gpu = json.loads(result.stdout)["apple_gpu_path"]
    assert gpu["ran_without_cpu_fallback"] is True and gpu["cpu_fallback_operations"] == []
