"""Command-line tests for `train` with a render loss (test seam 2), and for the render loss.

`data generate` and `train` are run for real, on the CPU, at a scene model
small enough to finish in about a minute: the structure-plus-render arm for a
few steps, and the structure-only arm from the same code. The tests assert on
what the command wrote. The renderer check a run names is a committed
`renderer check` record of the training renderer's stage as it is loaded
here, never one made up for the test; the refusals are provoked with copies of
it that say something else.

The render loss is tested through `core_ultra.render_loss` on the same
records: that a prediction which is the target costs nothing, how pixels are
weighted, how presence enters the picture, what it never reads, and which way
its gradients point.

The last tests check the committed evidence of issue #18's own runs.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from core_ultra import design, layout_family, render_loss, scene_export, scene_model, structure_loss, training, training_renderer

REPO_ROOT = Path(__file__).resolve().parents[1]
TINY = REPO_ROOT / "configs" / "data" / "tiny-v1.json"
TINY_FIT = REPO_ROOT / "configs" / "train" / "tiny-fit-v1.json"
SCENE_MODEL = REPO_ROOT / "configs" / "scene-model" / "v1.json"
CHECKS = REPO_ROOT / "records" / "renderer"
SMALL = {"d_model": 64, "layers": 2, "heads": 4, "feedforward": 128}
STEPS = 10
RAMP = 4
WEIGHT = 2.0
SCALE = 1.0


def run_cli(*args: str | Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "core_ultra", *map(str, args)], capture_output=True, text=True, cwd=REPO_ROOT, timeout=1800)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write(path: Path, value: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    return path


def passed_check() -> Path:
    """The newest committed `renderer check` record that passed for the
    training renderer loaded here: its stage, and its source file as it is."""
    records = [(path, json.loads(path.read_text())) for path in sorted(CHECKS.glob(f"*-stage-{training_renderer.STAGE}-*.json"))]
    found = [path for path, record in records if record["passed"] is True and record.get("training_renderer_sha256") == training_renderer.source_sha256()]
    assert found, "no committed renderer check passed for src/core_ultra/training_renderer.py as it is: run `core-ultra renderer check` and commit its record"
    return found[-1]


@pytest.fixture(scope="module")
def folder(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("train-render")


@pytest.fixture(scope="module")
def dataset(folder) -> Path:
    out = folder / "tiny"
    result = run_cli("data", "generate", "--config", TINY, "--out", out)
    assert result.returncode == 0, result.stderr
    return out


@pytest.fixture(scope="module")
def small_model(folder) -> Path:
    return write(folder / "scene-model.json", {**json.loads(SCENE_MODEL.read_text()), "name": "scene-model-small", "model": SMALL})


def named(check: Path) -> dict:
    return {"record": str(check), "sha256": sha256(check.read_bytes())}


def structure_only(small_model: Path, **changes) -> dict:
    """The committed tiny-fit configuration at the small size, on the CPU, for a few steps."""
    config = json.loads(TINY_FIT.read_text())
    config.update(scene_model=str(small_model), device="cpu", steps=STEPS, fit={"structure_loss_at_most": 100.0})
    config["optimiser"] = {**config["optimiser"], "learning_rate": 0.002, "warmup_steps": 2}
    config.update(changes)
    return config


def with_render(small_model: Path, check: Path | None = None, render: dict | None = None, weights: dict | None = None, **changes) -> dict:
    """The same configuration with a render loss: nothing else differs."""
    config = structure_only(small_model, **changes)
    settings = {"renderer_check": named(check or passed_check()), "scale": SCALE, "records_per_step": 1, "ramp_steps": RAMP}
    config["loss"] = {**config["loss"], "weights": {"structure": 1.0, "render": WEIGHT} | (weights or {}), "render": settings | (render or {})}
    return config


def train(folder: Path, name: str, config: dict, data: Path) -> subprocess.CompletedProcess[str]:
    path = write(folder / name / "config.json", config)
    return run_cli("train", "--config", path, "--data", data, "--records", folder / name / "records", "--checkpoints", folder / name / "checkpoints")


def read_run(folder: Path, name: str, result: subprocess.CompletedProcess[str]) -> dict:
    (record_path,) = (folder / name / "records" / "training").glob("*.json")
    record = json.loads(record_path.read_text())
    log_path = folder / name / "records" / record["loss_log"]["file"]
    return {
        "result": result,
        "record": record,
        "log_path": log_path,
        "log": [json.loads(line) for line in log_path.read_text().splitlines()],
        "checkpoint": folder / name / "checkpoints" / record["checkpoint"]["folder"],
    }


@pytest.fixture(scope="module")
def render_run(folder, dataset, small_model) -> dict:
    """One real run of `train` with a render loss."""
    result = train(folder, "render", with_render(small_model), dataset)
    assert result.returncode == 0, result.stdout + result.stderr
    return read_run(folder, "render", result)


@pytest.fixture(scope="module")
def structure_run(folder, dataset, small_model) -> dict:
    """The structure-only arm: the same configuration without `weights` and `render`."""
    result = train(folder, "structure", structure_only(small_model), dataset)
    assert result.returncode == 0, result.stdout + result.stderr
    return read_run(folder, "structure", result)


@pytest.fixture(scope="module")
def examples(dataset) -> dict:
    manifest = json.loads((dataset / "manifest.json").read_text())
    records = [json.loads((dataset / entry["file"]).read_text()) for entry in manifest["records"]]
    vocabulary = scene_model.vocabulary(layout_family.load(REPO_ROOT / "configs" / "layout" / "v1.json"), design.load())
    encoded = [scene_model.example(item, vocabulary, 32, 16) for item in records]
    return {"records": records, "vocabulary": vocabulary, "encoded": encoded, "target": scene_model.stack([item.target for item in encoded])}


@pytest.fixture(scope="module")
def pictures(examples) -> render_loss.RenderLoss:
    plans = [render_loss.plan(item["target"]["scene"], item["inputs"], 32, SCALE) for item in examples["records"]]
    return render_loss.RenderLoss(plans, examples["target"], SCALE)


def written_exactly(target: dict[str, torch.Tensor], slot_for: list[int]) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """An output that says exactly what the targets say, with structural
    element `e` of every example written in slot `slot_for[e]`, and that
    assignment. Only the fields the render loss reads are written."""
    size, slots = target["structural_mask"].shape
    output = {
        "bound_box": target["bound_box"].clone(),
        "bound_style": target["bound_style"].clone(),
        "slot_presence": torch.full((size, slots), -30.0),
        "slot_box": torch.zeros(size, slots, 4),
        "slot_style": torch.zeros(size, slots, scene_model.STYLE_VALUES),
    }
    for example in range(size):
        for element in range(int(target["structural_mask"][example].sum())):
            output["slot_presence"][example, slot_for[element]] = 30.0
            output["slot_box"][example, slot_for[element]] = target["structural_box"][example, element]
            output["slot_style"][example, slot_for[element]] = target["structural_style"][example, element]
    return output, torch.tensor(slot_for).repeat(size, 1)


SLOTS = list(range(16))
BACKWARDS = SLOTS[::-1]
# Two records to draw: the first of each viewport size.
DRAWN = (0, 81)


# --- the run -----------------------------------------------------------------------------


def test_train_with_a_render_loss_passes_and_reports_both_losses(render_run):
    out = render_run["result"].stdout
    assert "Fit                PASSED" in out
    assert "Render loss" in out and "Structure loss" in out and "Total loss" in out
    record = render_run["record"]
    assert record["passed"] is True
    assert record["total_loss"]["is"] == "L_total = w_structure * L_structure + w_render * L_render"
    assert record["total_loss"]["weights"] == {"structure": 1.0, "render": WEIGHT}
    assert record["losses"]["render"].startswith("trained on and logged at every step")


def test_the_total_is_the_weighted_sum_and_both_losses_and_gradient_norms_are_logged_at_every_step(render_run):
    log, record = render_run["log"], render_run["record"]
    assert [line["step"] for line in log] == list(range(1, STEPS + 1))
    assert set(record["loss_log"]["fields"]) == set(training.LOG_FIELDS + training.RENDER_LOG_FIELDS)
    for line in log:
        assert set(line) == set(training.LOG_FIELDS + training.RENDER_LOG_FIELDS)
        assert line["loss"] == pytest.approx(1.0 * line["structure_loss"] + line["render_weight"] * line["render_loss"], rel=1e-5)
        assert line["structure_loss"] == pytest.approx(sum(line["terms"].values()), rel=1e-4)
        assert 0 < line["render_loss"] <= 1
        for norm in ("gradient_norm", "structure_gradient_norm"):
            assert math.isfinite(line[norm]) and line[norm] > 0
        # Near new weights the picture's gradient can be nothing at all: what is out of range is drawn at its bound.
        assert math.isfinite(line["render_gradient_norm"]) and line["render_gradient_norm"] >= 0
        # The whole gradient is the weighted sum of the two, so its norm lies between their difference and their sum.
        both = (line["structure_gradient_norm"], line["render_weight"] * line["render_gradient_norm"])
        assert abs(both[0] - both[1]) * (1 - 1e-4) <= line["gradient_norm"] <= sum(both) * (1 + 1e-4)
        assert len(line["rendered"]) == 1 and line["elements_drawn"] >= 14
    assert sum(line["render_gradient_norm"] > 0 for line in log) > STEPS // 2


def test_the_render_weight_ramps_up_from_zero(render_run):
    weights = [line["render_weight"] for line in render_run["log"]]
    assert weights[0] == 0.0
    assert weights[: RAMP + 1] == pytest.approx([WEIGHT * step / RAMP for step in range(RAMP + 1)])
    assert all(weight == WEIGHT for weight in weights[RAMP:])
    # At a weight of zero the whole gradient is the structure loss's.
    assert render_run["log"][0]["gradient_norm"] == pytest.approx(render_run["log"][0]["structure_gradient_norm"], rel=1e-5)
    assert [training.render_weight(step, 3.0, 0) for step in (1, 2, 50)] == [3.0, 3.0, 3.0]


def test_the_first_steps_render_loss_is_that_of_new_weights_on_the_record_it_names(render_run, examples, pictures):
    record = render_run["record"]
    torch.manual_seed(record["configuration"]["contents"]["seed"])
    fresh = scene_model.SceneModel(examples["vocabulary"], **SMALL)
    fresh.train()
    with torch.no_grad():
        output = fresh(scene_model.stack([item.inputs for item in examples["encoded"]]))
    slot_of = structure_loss.structure_loss(output, examples["target"]).slot_of
    (drawn,) = render_run["log"][0]["rendered"]
    index = [item.id for item in examples["encoded"]].index(drawn)
    with torch.no_grad():
        value, elements = pictures.of(output, slot_of, index, index)
    assert render_run["log"][0]["render_loss"] == pytest.approx(float(value), rel=1e-3)
    assert render_run["log"][0]["elements_drawn"] == elements


def test_the_record_names_the_renderer_check_and_what_was_and_was_not_drawn(render_run):
    render, check = render_run["record"]["render"], passed_check()
    assert render["renderer_check"]["sha256"] == sha256(check.read_bytes())
    assert render["renderer_check"]["training_renderer_stage"] == render["training_renderer_stage"] == training_renderer.STAGE
    assert render["renderer_check"]["training_renderer_sha256"] == training_renderer.source_sha256()
    assert render["renderer_check"]["verified"] == render["draws"] == list(render_loss.DRAWS)
    # What the check does not tie the run to is said in the record itself (issue #52).
    assert render["renderer_check"]["vouches_for"] == render_loss.VOUCHES_FOR
    assert "Not hashed: typography.py and scene.py" in render_loss.VOUCHES_FOR and "Not compared: the environment" in render_loss.VOUCHES_FOR
    assert SCALE in render["renderer_check"]["scales_checked"] and render["scale"] == SCALE
    assert render["not_drawn"] == list(training_renderer.NOT_DRAWN)
    assert render["relaxations"] == list(render_loss.RELAXATIONS)
    assert "by element region" in render["pixel_weights"]
    assert set(render["reads"]) | set(render["trained_by_the_structure_loss_only"]) == set(scene_model.OUTPUT_FIELDS)
    assert render["trained_by_the_structure_loss_only"] == ["bound_parent", "slot_type", "slot_parent"]
    assert render["true_pictures"]["pictures"] == 82


def test_the_record_holds_the_time_of_a_step_and_the_peak_memory_for_both_arms(render_run, structure_run):
    for run in (render_run, structure_run):
        timing, memory = run["record"]["timing"], run["record"]["memory"]
        assert timing["median_step_seconds"] > 0 and timing["elapsed_seconds"] >= timing["median_step_seconds"]
        assert memory["process_peak_footprint_bytes"] >= memory["process_footprint_bytes"] > 0
        assert set(run["record"]["conditions"]) >= {"memory_available_bytes", "power_source", "low_power_mode", "load_average_one_minute"}
    phases = render_run["record"]["timing"]["median_phase_seconds"]
    assert tuple(phases) == training.RENDER_PHASES and all(value > 0 for value in phases.values())
    assert sum(phases.values()) == pytest.approx(render_run["record"]["timing"]["median_step_seconds"], rel=0.25)
    assert "median_phase_seconds" not in structure_run["record"]["timing"]
    # A picture is the costly part, and it is measured.
    assert render_run["record"]["timing"]["median_step_seconds"] > 3 * structure_run["record"]["timing"]["median_step_seconds"]


def test_the_checkpoint_reloads_and_measures_the_render_loss_the_record_says(render_run, dataset, pictures):
    record = render_run["record"]
    model, manifest = training.load_checkpoint(render_run["checkpoint"])
    assert manifest["training"]["losses"] == ["structure", "render"]
    config = training.load_config(render_run["checkpoint"].parents[1] / "config.json")
    fit = training.measure_fit(model, training.load_dataset(dataset, config), torch.device("cpu"), config.raw["loss"]["structure"], 82, pictures)
    assert fit["render_loss"] == pytest.approx(record["fit"]["render_loss"], rel=1e-4)
    assert fit["render"]["largest_at"] == record["fit"]["render"]["largest_at"]
    assert record["fit"]["render"]["least"] <= record["fit"]["render_loss"] <= record["fit"]["render"]["largest"]
    assert record["fit"]["render_loss"] == pytest.approx(record["fit"]["in_memory_render_loss"], rel=1e-4)
    assert record["fit"]["render_loss_judged"] is False


# --- the structure-only arm, from the same code --------------------------------------------------


def test_the_structure_only_arm_runs_from_the_same_code_by_configuration_alone(render_run, structure_run):
    ours, theirs = render_run["record"]["configuration"]["contents"], structure_run["record"]["configuration"]["contents"]
    assert {**ours, "loss": {"structure": ours["loss"]["structure"]}} == theirs
    record = structure_run["record"]
    assert "render" not in record and record["losses"]["render"].startswith("not in this run")
    assert record["total_loss"]["weights"] == {"structure": 1.0, "render": None}
    assert set(record["loss_log"]["fields"]) == set(training.LOG_FIELDS)
    assert all(set(line) == set(training.LOG_FIELDS) for line in structure_run["log"])
    assert json.loads((structure_run["checkpoint"] / "manifest.json").read_text())["training"]["losses"] == ["structure"]


def test_the_two_arms_start_alike_and_part_only_once_the_render_weight_is_above_zero(render_run, structure_run):
    """The same seed, records and optimiser: the first step is the same, and so
    is the second, because the render weight is zero at step 1."""
    for step in (0, 1):
        assert render_run["log"][step]["structure_loss"] == pytest.approx(structure_run["log"][step]["structure_loss"], rel=1e-5)
    assert render_run["log"][-1]["structure_loss"] != pytest.approx(structure_run["log"][-1]["structure_loss"], rel=1e-5)


def test_a_structure_only_run_does_not_load_the_training_renderer(folder, dataset, small_model):
    """A whole run of `train`, in one process, which then says what it loaded."""
    config = write(folder / "unloaded" / "config.json", structure_only(small_model, steps=2))
    arguments = ["train", "--config", str(config), "--data", str(dataset), "--records", str(folder / "unloaded" / "records"), "--checkpoints", str(folder / "unloaded" / "checkpoints")]
    script = (
        "import sys\n"
        "from core_ultra import cli\n"
        f"code = cli.main({arguments!r})\n"
        "print('loaded', code, 'core_ultra.training_renderer' in sys.modules, 'core_ultra.render_loss' in sys.modules)"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, cwd=REPO_ROOT)
    assert result.stdout.strip().splitlines()[-1] == "loaded 0 False False", result.stdout + result.stderr
    assert len(list((folder / "unloaded" / "records" / "training").glob("*.loss.jsonl"))) == 1


@pytest.fixture(scope="module")
def weighted_run(folder, dataset, small_model) -> dict:
    """One real run without a ramp and with a structure weight other than 1 (issue #52)."""
    result = train(folder, "weighted", with_render(small_model, render={"ramp_steps": 0}, weights={"structure": 0.5}), dataset)
    assert result.returncode == 0, result.stdout + result.stderr
    return read_run(folder, "weighted", result)


def test_without_a_ramp_the_render_weight_is_whole_at_step_1_and_the_record_and_the_printed_line_say_so(weighted_run, render_run):
    assert [line["render_weight"] for line in weighted_run["log"]] == [WEIGHT] * STEPS
    assert weighted_run["record"]["render"]["weight_at"] == "the weight from step 1: ramp_steps is 0"
    assert "zero at step 1" not in weighted_run["result"].stdout
    assert f"render weight {WEIGHT:g} from step 1)" in weighted_run["result"].stdout
    # With a ramp, both say what they said.
    assert render_run["record"]["render"]["weight_at"] == "zero at step 1, rising in a straight line to the weight at step ramp_steps + 1"
    assert f"render weight {WEIGHT:g} from step {RAMP + 1}, zero at step 1)" in render_run["result"].stdout


def test_a_structure_weight_other_than_1_weighs_the_structure_loss_and_its_gradient(weighted_run, structure_run):
    record, log = weighted_run["record"], weighted_run["log"]
    assert record["total_loss"]["weights"] == {"structure": 0.5, "render": WEIGHT}
    assert "structure weight 0.5" in weighted_run["result"].stdout
    for line in log:
        assert line["loss"] == pytest.approx(0.5 * line["structure_loss"] + WEIGHT * line["render_loss"], rel=1e-5)
        both = (0.5 * line["structure_gradient_norm"], WEIGHT * line["render_gradient_norm"])
        assert abs(both[0] - both[1]) * (1 - 1e-4) <= line["gradient_norm"] <= sum(both) * (1 + 1e-4)
    # The structure loss is logged before its weight: at step 1 it is the structure-only arm's.
    assert log[0]["structure_loss"] == pytest.approx(structure_run["log"][0]["structure_loss"], rel=1e-5)
    assert log[0]["structure_gradient_norm"] == pytest.approx(structure_run["log"][0]["gradient_norm"], rel=1e-4)


@pytest.mark.parametrize("size", [json.loads(SCENE_MODEL.read_text())["model"], SMALL], ids=["committed-size", "small-size"])
def test_the_structure_loss_reaches_every_trained_parameter(examples, size):
    """Issue #52: the structure-plus-render arm gave a parameter that neither
    loss reaches a gradient of zeros, which weight decay moves, and the
    structure-only arm gave it none. The scene model has no such parameter:
    the structure loss gives every one a gradient, and not one of zeros."""
    torch.manual_seed(15)
    model = scene_model.SceneModel(examples["vocabulary"], **size)
    model.train()
    output = model(scene_model.stack([item.inputs for item in examples["encoded"]]))
    loss = structure_loss.structure_loss(output, examples["target"])
    parameters = dict(model.named_parameters())
    assert all(parameter.requires_grad for parameter in parameters.values())
    gradients = torch.autograd.grad(loss.total, list(parameters.values()), allow_unused=True)
    assert [name for name, gradient in zip(parameters, gradients) if gradient is None] == []
    assert [name for name, gradient in zip(parameters, gradients) if not bool(gradient.any())] == []


def test_a_parameter_no_loss_reaches_is_left_alone_in_both_arms():
    """What each arm would do with one, should the scene model ever grow one:
    no gradient, so the optimiser skips it and weight decay does not move it."""
    reached, unreached = torch.ones(2), None
    assert training.weighted_gradient(None, None, 1.0, 2.0) is None
    assert training.weighted_gradient(reached, unreached, 0.5, 2.0).tolist() == [0.5, 0.5]
    assert training.weighted_gradient(unreached, reached, 0.5, 2.0).tolist() == [2.0, 2.0]
    assert training.weighted_gradient(reached, reached, 0.5, 2.0).tolist() == [2.5, 2.5]


# --- only a checked stage ------------------------------------------------------------------------


def altered(folder: Path, name: str, change) -> Path:
    """A copy of the committed check that says something else."""
    record = json.loads(passed_check().read_text())
    change(record)
    return write(folder / "checks" / f"{name}.json", record)


def unverify_text(record: dict) -> None:
    row = next(row for row in record["support_matrix"] if row["primitive"] == "text")
    row["attributes"][0]["verified"] = False


@pytest.mark.parametrize(
    ("name", "change", "said"),
    [
        ("failed", lambda record: record.update(passed=False), "the check did not pass"),
        ("another-stage", lambda record: record.update(training_renderer_stage=training_renderer.STAGE - 1), f"it checked stage {training_renderer.STAGE - 1} of the training renderer"),
        ("another-source", lambda record: record.update(training_renderer_sha256="0" * 64), "it checked a training renderer whose source file has SHA-256 " + "0" * 64),
        ("no-source", lambda record: record.pop("training_renderer_sha256"), "it does not say which source of the training renderer it checked"),
        ("unverified", unverify_text, "it leaves cells of text unverified: x"),
        ("not-a-check", lambda record: record.update(kind="training-run"), "it is not a renderer check record"),
    ],
)
def test_a_renderer_check_that_does_not_vouch_for_the_renderer_stops_the_run_before_a_step(folder, dataset, small_model, name, change, said):
    check = altered(folder, name, change)
    with pytest.raises(render_loss.CheckError) as refused:
        render_loss.vouch(json.loads(check.read_text()), SCALE)
    assert any(said in problem for problem in refused.value.problems)
    result = train(folder, f"check-{name}", with_render(small_model, check=check), dataset)
    assert result.returncode == 2
    assert "nothing was trained, because the render loss cannot be used" in result.stderr and said in result.stderr
    assert "Traceback" not in result.stderr
    assert not (folder / f"check-{name}" / "records").exists() and not (folder / f"check-{name}" / "checkpoints").exists()


def test_a_scale_the_check_did_not_run_at_is_refused(folder, dataset, small_model):
    result = train(folder, "scale", with_render(small_model, render={"scale": 0.5}), dataset)
    assert result.returncode == 2 and "not at 0.5" in result.stderr
    assert not (folder / "scale" / "records").exists()


def test_the_committed_check_vouches_at_the_scales_it_ran_at():
    check = json.loads(passed_check().read_text())
    for scale in check["config"]["scales"]:
        vouched = render_loss.vouch(check, scale)
        assert vouched["verified"] == list(render_loss.DRAWS) and vouched["training_renderer_stage"] == training_renderer.STAGE
        assert vouched["training_renderer_sha256"] == sha256((REPO_ROOT / "src" / "core_ultra" / "training_renderer.py").read_bytes())


@pytest.mark.parametrize("name", ["tiny-render-fit-v2", "tiny-render-probe-v2"])
def test_a_check_written_before_the_renderer_changed_no_longer_vouches_and_train_refuses_its_configuration(folder, dataset, name):
    """Issue #51 changed what the training renderer draws for an elevation
    under one unit and left its stage at 3. The stage 3 check of before,
    which the second round's configurations name, passed and is of the stage
    loaded, and that was all `vouch` asked. It says nothing of the source it
    checked, so it no longer lets the render loss be trained through."""
    config = REPO_ROOT / "configs" / "train" / f"{name}.json"
    named_check = json.loads(config.read_text())["loss"]["render"]["renderer_check"]
    before = json.loads((REPO_ROOT / named_check["record"]).read_text())
    assert before["passed"] is True and before["training_renderer_stage"] == training_renderer.STAGE
    assert "training_renderer_sha256" not in before
    said = "it does not say which source of the training renderer it checked"
    with pytest.raises(render_loss.CheckError) as refused:
        render_loss.vouch(before, 1.0)
    assert [said in problem for problem in refused.value.problems] == [True]
    result = run_cli("train", "--config", config, "--data", dataset, "--records", folder / name / "records", "--checkpoints", folder / name / "checkpoints")
    assert result.returncode == 2
    assert "nothing was trained, because the render loss cannot be used" in result.stderr
    assert f"the renderer check {named_check['record']} does not vouch for the training renderer: {said}" in result.stderr
    assert "Traceback" not in result.stderr
    assert not (folder / name / "records").exists() and not (folder / name / "checkpoints").exists()


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"render": {"renderer_check": {"record": "records/renderer/none.json", "sha256": "0" * 64}}}, "loss.render.renderer_check.record, records/renderer/none.json, cannot be read"),
        ({"render": {"records_per_step": 0}}, "loss.render.records_per_step is not a whole number above zero"),
        ({"render": {"ramp_steps": -1}}, "loss.render.ramp_steps is not a whole number at or above zero"),
        ({"render": {"scale": 0}}, "loss.render.scale is not a number above zero"),
        ({"render": {"blur": 2}}, "loss.render does not hold exactly: renderer_check, scale, records_per_step, ramp_steps"),
        ({"weights": {"render": -1.0}}, "loss.weights does not hold exactly: structure and render, each a number at or above zero"),
    ],
)
def test_a_render_configuration_that_cannot_be_used_is_refused_with_its_problems(folder, dataset, small_model, change, said):
    name = "refused-" + sha256(json.dumps(change).encode())[:8]
    result = train(folder, name, with_render(small_model, **change), dataset)
    assert result.returncode == 2
    assert "the training configuration cannot be used" in result.stderr and said in result.stderr
    assert not (folder / name / "records").exists()


def test_a_fit_that_cannot_be_used_is_told_of_the_render_threshold_too(folder, dataset, small_model):
    config = with_render(small_model)
    config["fit"] = {"structure_loss_at_most": 100.0, "render_at_most": 1.0}
    result = train(folder, "fit-named-wrongly", config, dataset)
    assert result.returncode == 2
    assert "fit does not hold exactly: structure_loss_at_most, a number above zero, and, only with a render loss and only if wanted, render_loss_at_most" in result.stderr
    assert not (folder / "fit-named-wrongly" / "records").exists()


def test_a_check_of_a_configuration_without_a_fading_shadow_does_not_vouch(folder, dataset, small_model):
    """Issue #52: `vouch` did not ask what the check's configuration held.
    Below the elevation a shadow is full from, both renderers fade it in, and
    a check whose configuration has no scene about the shadow with such an
    elevation has not checked the fade, whatever its support matrix says.
    Both committed stage 3 configurations have one: `check-v4.json` in
    shadow-small, at half a unit, and `check-v5.json` also in
    shadow-fading-in."""
    for version in (4, 5):
        assert render_loss.fade_checked(json.loads((REPO_ROOT / "configs" / "renderer" / f"check-v{version}.json").read_text()))
    assert not render_loss.fade_checked(json.loads((REPO_ROOT / "configs" / "renderer" / "check-v3.json").read_text()))

    def full_shadows_only(record: dict) -> None:
        for entry in record["config"]["scenes"]:
            for element in entry["elements"]:
                if 0 < element.get("elevation", 0) < 1:
                    element["elevation"] = 1.0

    check = altered(folder, "no-fade", full_shadows_only)
    said = "its configuration holds no scene with an elevation between zero and 1, where a shadow fades in"
    with pytest.raises(render_loss.CheckError) as refused:
        render_loss.vouch(json.loads(check.read_text()), SCALE)
    assert [said in problem for problem in refused.value.problems] == [True]
    result = train(folder, "check-no-fade", with_render(small_model, check=check), dataset)
    assert result.returncode == 2 and said in result.stderr
    assert not (folder / "check-no-fade" / "records").exists()


def test_a_check_that_is_not_the_file_its_hash_names_is_refused(folder, dataset, small_model):
    config = with_render(small_model)
    config["loss"]["render"]["renderer_check"]["sha256"] = "0" * 64
    result = train(folder, "hash", config, dataset)
    assert result.returncode == 2 and "is not the file its sha256 names" in result.stderr


def test_a_render_loss_without_its_weights_and_a_render_threshold_without_a_render_loss_are_refused(folder, dataset, small_model):
    config = with_render(small_model)
    del config["loss"]["weights"]
    result = train(folder, "no-weights", config, dataset)
    assert result.returncode == 2 and "loss does not hold exactly: structure" in result.stderr
    result = train(folder, "no-render", structure_only(small_model, fit={"structure_loss_at_most": 1.0, "render_loss_at_most": 0.1}), dataset)
    assert result.returncode == 2 and "fit.render_loss_at_most is given and the loss has no render" in result.stderr


def test_a_render_fit_that_is_not_reached_fails_and_still_leaves_its_evidence(folder, dataset, small_model):
    config = with_render(small_model, steps=1, fit={"structure_loss_at_most": 100.0, "render_loss_at_most": 0.001})
    result = train(folder, "unfit", config, dataset)
    assert result.returncode == 1
    assert "Fit                FAILED" in result.stdout and "to be at most 0.001" in result.stdout
    record = read_run(folder, "unfit", result)["record"]
    assert record["passed"] is False and record["fit"]["render_loss_judged"] is True
    assert record["fit"]["structure_loss"] <= 100.0 and record["fit"]["render_loss"] > 0.001


# --- the render loss: what is drawn --------------------------------------------------------------


def test_drawing_order_is_the_trees_and_never_a_sort(examples):
    for item in examples["records"]:
        scene = item["target"]["scene"]
        valid = scene_export.from_record(item, Path(item["id"]))
        assert [element["id"] for element in render_loss.drawing_order(scene)] == [element.id for element in valid.elements]
    # Listed with every child before its parent, the tree still gives the order.
    scene = examples["records"][0]["target"]["scene"]
    upside_down = {**scene, "elements": scene["elements"][::-1]}
    ordered = [element["id"] for element in render_loss.drawing_order(upside_down)]
    seen: set[str] = set()
    for element in render_loss.drawing_order(upside_down):
        assert element["parent"] is None or element["parent"] in seen
        seen.add(element["id"])
    assert sorted(ordered) == sorted(element["id"] for element in scene["elements"])
    with pytest.raises(render_loss.NotDrawable):
        render_loss.drawing_order({**scene, "elements": [dict(element, parent=None) for element in scene["elements"]]})


@pytest.mark.parametrize("record", DRAWN)
def test_the_true_picture_is_the_training_renderers_image_of_the_true_scene(examples, pictures, record):
    """Drawn from the encoded target, through the code that draws a
    prediction, it is the image the training renderer gives the validated
    scene itself."""
    item = examples["records"][record]
    valid = scene_export.from_record(item, Path(item["id"]))
    direct = training_renderer.draw(training_renderer.elements_of(valid), (valid.viewport_width, valid.viewport_height), SCALE)
    picture = pictures.picture(record)
    assert picture.shape == direct.shape == (*render_loss.image_size((valid.viewport_width, valid.viewport_height), SCALE), 4)
    assert float((picture - direct).abs().max()) < 2e-3
    assert float((picture - direct).abs().mean()) < 1e-5


@pytest.mark.parametrize("slot_for", [SLOTS, BACKWARDS])
def test_a_prediction_that_is_the_target_costs_nothing_in_whichever_slots_it_is_written(examples, pictures, slot_for):
    output, slot_of = written_exactly(examples["target"], slot_for)
    for record in DRAWN:
        value, elements = pictures.of(output, slot_of, record, record)
        assert float(value) < 1e-7
        assert elements == len(examples["records"][record]["target"]["scene"]["elements"])


def test_the_predicted_type_and_parent_are_never_read(examples, pictures):
    """`written_exactly` gives no `bound_parent`, `slot_type` or `slot_parent` at all."""
    output, slot_of = written_exactly(examples["target"], SLOTS)
    assert set(output) == set(render_loss.READS)
    assert set(scene_model.OUTPUT_FIELDS) - set(render_loss.READS) == {"bound_parent", "slot_type", "slot_parent"}
    pictures.of(output, slot_of, 0, 0)


def test_presence_is_an_opacity_multiplier(examples, pictures):
    output, slot_of = written_exactly(examples["target"], SLOTS)
    exact = pictures.predicted_elements(output, slot_of, 0, 0)
    # Structural element 0 of record 0, half present.
    output["slot_presence"][0, 0] = 0.0
    output["slot_presence"].requires_grad_(True)
    half = pictures.predicted_elements(output, slot_of, 0, 0)
    structural = [index for index, element in enumerate(render_loss.drawing_order(examples["records"][0]["target"]["scene"])) if element["type"] != "bound"]
    first = next(index for index in structural if int(pictures.plans[0].source[index]) == 32)
    assert float(half.opacity[first].detach()) == pytest.approx(0.5 * float(exact.opacity[first]))
    others = [index for index in range(exact.opacity.shape[0]) if index != first]
    assert torch.equal(half.opacity[others].detach(), exact.opacity[others])
    value, _ = pictures.of(output, slot_of, 0, 0)
    assert float(value.detach()) > 1e-4
    value.backward()
    # More presence would lower the loss, and no other slot's presence is touched.
    assert float(output["slot_presence"].grad[0, 0]) < 0
    assert float(output["slot_presence"].grad[0, 1:].abs().max()) == 0.0


def test_a_slot_that_was_given_nothing_shows_by_its_presence_and_the_picture_pushes_it_down(examples, pictures):
    output, slot_of = written_exactly(examples["target"], SLOTS)
    count = len(examples["records"][0]["target"]["scene"]["elements"])
    # Slot 9 holds nothing in the target. Written as a red box, half present, it is drawn last.
    output["slot_box"][0, 9] = torch.tensor([0.25, 0.25, 0.25, 0.25])
    output["slot_style"][0, 9, :4] = torch.tensor([1.0, 0.0, 0.0, 1.0])
    output["slot_style"][0, 9, 12 + list(scene_model.STYLE_SCALE).index("opacity")] = 1.0
    output["slot_presence"][0, 9] = 0.0
    output["slot_presence"].requires_grad_(True)
    value, elements = pictures.of(output, slot_of, 0, 0)
    assert elements == count + 1 and float(value.detach()) > 1e-3
    value.backward()
    assert float(output["slot_presence"].grad[0, 9]) > 0
    # Below the least presence that can change a pixel, it is left out.
    absent = {name: values.detach().clone() for name, values in output.items()}
    absent["slot_presence"][0, 9] = math.log(render_loss.PHANTOM_LEAST / 2)
    assert pictures.of(absent, slot_of, 0, 0)[1] == count
    assert list(scene_model.STYLE_SCALE)[3] == "opacity" and scene_model.STYLE_VALUES == 18


def test_a_value_out_of_range_is_drawn_at_its_bound(examples, pictures):
    output, slot_of = written_exactly(examples["target"], SLOTS)
    output["bound_style"][0, :, :12] += torch.where(output["bound_style"][0, :, :12] >= 1.0, 0.5, 0.0)
    output["slot_style"][0, :, :12] -= torch.where(output["slot_style"][0, :, :12] <= 0.0, 0.5, 0.0)
    assert float(pictures.of(output, slot_of, 0, 0)[0]) < 1e-7


def test_the_gradients_point_at_the_target(examples, pictures):
    """A panel moved right by less than its border is wide, and a background
    whose colour is moved toward the middle of its range: the render loss's
    gradient says move the panel left and the colour back."""
    output, slot_of = written_exactly(examples["target"], SLOTS)
    scene = examples["records"][0]["target"]["scene"]
    structural = [element for element in scene["elements"] if element["type"] != "bound"]
    root = next(index for index, element in enumerate(structural) if element["parent"] is None)
    panel = next(index for index, element in enumerate(structural) if element["parent"] is not None and element["style"]["fill"][3] > 0 and element["box"]["x"] > 0)
    output["slot_box"][0, panel, 0] += 0.6 / scene["viewport"]["width"]
    channel = max(range(3), key=lambda place: abs(structural[root]["style"]["fill"][place] - 0.5))
    lighter = structural[root]["style"]["fill"][channel] < 0.5
    output["slot_style"][0, root, channel] += 0.2 if lighter else -0.2
    for name in ("slot_box", "slot_style"):
        output[name].requires_grad_(True)
    value, _ = pictures.of(output, slot_of, 0, 0)
    value.backward()
    assert float(value.detach()) > 1e-4
    assert float(output["slot_box"].grad[0, panel, 0]) > 0
    pull = float(output["slot_style"].grad[0, root, channel])
    assert pull > 0 if lighter else pull < 0


def test_a_shadow_is_the_one_the_elevation_casts_and_only_an_elevation_above_zero_is_pulled(examples, pictures):
    """A structural element whose true elevation is above zero. Written two
    units too high, its shadow is too wide and the picture says lower it.
    Written at zero, the target's shadow is missing and costs, but nothing
    says a shadow should appear: no gradient reaches the elevation."""
    place = 12 + list(scene_model.STYLE_SCALE).index("elevation")
    assert "shadow" in render_loss.DRAWS
    record, lifted = next(
        (record, index)
        for record in DRAWN
        for index, element in enumerate(element for element in examples["records"][record]["target"]["scene"]["elements"] if element["type"] != "bound")
        if element["style"]["elevation"] > 0
    )
    high, slot_of = written_exactly(examples["target"], SLOTS)
    high["slot_style"][record, lifted, place] += 2.0 / scene_model.STYLE_SCALE["elevation"]
    high["slot_style"].requires_grad_(True)
    value, _ = pictures.of(high, slot_of, record, record)
    value.backward()
    assert float(value.detach()) > 0
    assert float(high["slot_style"].grad[record, lifted, place]) > 0
    flat, _ = written_exactly(examples["target"], SLOTS)
    flat["slot_style"][record, lifted, place] = 0.0
    flat["slot_style"].requires_grad_(True)
    value, _ = pictures.of(flat, slot_of, record, record)
    value.backward()
    assert float(value.detach()) > 0
    assert float(flat["slot_style"].grad[record, lifted, place]) == 0.0


def test_a_shadow_is_the_training_renderers_as_it_is_and_fades_in_once(examples, pictures):
    """The fade below one unit of elevation is the training renderer's own
    (issue #51), and the render loss adds none: a see-through bound element
    whose true elevation is zero, written at 0.005 units, costs next to
    nothing; written at half a unit it costs, the picture says lower it, and
    its shadow is drawn at half of 0.24, not a quarter."""
    place = 12 + list(scene_model.STYLE_SCALE).index("elevation")
    unit = scene_model.STYLE_SCALE["elevation"]
    target = examples["target"]
    record = DRAWN[0]
    see_through = (target["bound_mask"][record] & (target["bound_style"][record, :, place] == 0) & (target["bound_style"][record, :, 3] == 0)).nonzero().flatten()
    assert len(see_through) > 0
    position = int(see_through[0])
    cost = {}
    for elevation in (0.005, 0.5):
        output, slot_of = written_exactly(target, SLOTS)
        output["bound_style"][record, position, place] = elevation / unit
        output["bound_style"].requires_grad_(True)
        value, _ = pictures.of(output, slot_of, record, record)
        value.backward()
        cost[elevation] = float(value.detach())
        assert float(output["bound_style"].grad[record, position, place]) > 0
    assert 0 < cost[0.005] < cost[0.5] / 50 and cost[0.5] > 1e-4
    drawn = pictures.predicted_elements({name: values.detach() for name, values in output.items()}, slot_of, record, record)
    (index,) = (pictures.plans[record].source == position).nonzero().flatten().tolist()
    assert float(drawn.shadow_colour[index, 3]) == pytest.approx(0.12, rel=1e-5)
    assert drawn.shadow_offset[index].tolist() == pytest.approx([0.0, 0.25], rel=1e-5) and float(drawn.shadow_blur[index]) == pytest.approx(0.5, rel=1e-5)
    # Nothing of a fade is left in the render loss.
    assert not hasattr(render_loss, "SHADOW_FULL_FROM")
    assert not any("fades in" in relaxation or "is refused" in relaxation for relaxation in render_loss.RELAXATIONS)


def test_a_true_elevation_between_zero_and_one_is_drawn_and_no_longer_refused(examples, pictures):
    """Its picture is the training renderer's, which fades the shadow in
    itself: at half a unit, a shadow at half of 0.24."""
    place = 12 + list(scene_model.STYLE_SCALE).index("elevation")
    target = {name: values.clone() for name, values in examples["target"].items()}
    position = int(target["bound_mask"][0].nonzero().flatten()[0])
    assert float(target["bound_style"][0, position, place]) == 0
    target["bound_style"][0, position, place] = 0.5 / scene_model.STYLE_SCALE["elevation"]
    plans = [render_loss.plan(item["target"]["scene"], item["inputs"], 32, SCALE) for item in examples["records"][:1]]
    lifted = render_loss.RenderLoss(plans, target, SCALE)
    (index,) = (plans[0].source == position).nonzero().flatten().tolist()
    cast = lifted.true_elements(0)
    assert float(cast.shadow_colour[index, 3]) == pytest.approx(0.12, rel=1e-5) and float(cast.shadow_blur[index]) == pytest.approx(0.5, rel=1e-5)
    assert float((lifted.picture(0) - pictures.picture(0)).abs().max()) > 1 / 255


# --- the render loss: pixel weights --------------------------------------------------------------


def test_pixels_are_weighted_by_element_region(examples):
    scene = examples["records"][0]["target"]["scene"]
    weights = render_loss.pixel_weights(scene, SCALE)
    height, width = render_loss.image_size((scene["viewport"]["width"], scene["viewport"]["height"]), SCALE)
    regions = 1 + len(scene["elements"])
    assert weights.shape == (height, width)
    assert float(weights.sum()) == pytest.approx(1.0, abs=1e-9) and float(weights.min()) > 0
    areas = {}
    for element in scene["elements"]:
        box = element["box"]
        left, top = math.floor(box["x"]), math.floor(box["y"])
        right, bottom = math.ceil(box["x"] + box["width"]), math.ceil(box["y"] + box["height"])
        # Every region holds its own equal share inside its own box, whatever its size.
        assert float(weights[top:bottom, left:right].sum()) >= 1 / regions - 1e-9
        areas[element["id"]] = box["width"] * box["height"]
    small, large = min(areas, key=areas.get), max(areas, key=areas.get)
    assert areas[large] > 100 * areas[small]


def test_a_large_background_cannot_outweigh_a_small_control(examples, pictures):
    """The same error on every pixel of the smallest element's box and on as
    many pixels of bare background: the first costs a whole region's share,
    the second a small part of the background's."""
    scene = examples["records"][0]["target"]["scene"]
    regions = 1 + len(scene["elements"])
    smallest = min(scene["elements"], key=lambda element: element["box"]["width"] * element["box"]["height"])["box"]
    left, top = math.ceil(smallest["x"]), math.ceil(smallest["y"])
    right, bottom = math.floor(smallest["x"] + smallest["width"]), math.floor(smallest["y"] + smallest["height"])
    assert right > left and bottom > top
    picture = pictures.picture(0)
    on_control = picture.clone()
    on_control[top:bottom, left:right] += 0.5
    # As many pixels where no element but the root lies: the weight map says where.
    weights = pictures.weights(0)
    bare = torch.nonzero(weights <= weights.min() * 1.001)[: (bottom - top) * (right - left)]
    assert len(bare) == (bottom - top) * (right - left)
    on_background = picture.clone()
    on_background[bare[:, 0], bare[:, 1]] += 0.5
    control, background = float(pictures.compare(0, on_control)), float(pictures.compare(0, on_background))
    whole = (bottom - top) * (right - left) / (smallest["width"] * smallest["height"])
    assert control >= 0.5 * whole / regions
    assert control > 100 * background
    # Unweighted, the two errors are the same size.
    assert float((on_control - picture).abs().mean()) == pytest.approx(float((on_background - picture).abs().mean()), rel=1e-6)


def test_the_render_loss_is_a_weighted_per_pixel_l1(examples, pictures):
    picture = pictures.picture(0)
    other = torch.rand(picture.shape, generator=torch.Generator().manual_seed(18))
    by_hand = ((other - picture).abs().mean(dim=-1).double() * render_loss.pixel_weights(examples["records"][0]["target"]["scene"], SCALE)).sum()
    assert float(pictures.compare(0, other)) == pytest.approx(float(by_hand), rel=1e-4)
    assert float(pictures.compare(0, picture)) == 0.0
    # The weights training goes through are the ones `pixel_weights` gives, for every record.
    for record in range(len(examples["records"])):
        scene = examples["records"][record]["target"]["scene"]
        assert torch.allclose(pictures.weights(record).double(), render_loss.pixel_weights(scene, SCALE), rtol=1e-5, atol=0)
    # An image wrong by one whole level everywhere costs one: the weights sum to one.
    assert float(pictures.compare(0, picture + 1.0)) == pytest.approx(1.0, rel=1e-4)


# --- the committed evidence ------------------------------------------------------------------
#
# Issue #18 was run in rounds, each written down in `records/milestones/S5.md`
# before it trained: a measurement that trains nothing, the two arms for 300
# steps, and the structure-plus-render arm for 8000. The first round was run
# through stage 2 of the training renderer, before it drew shadows. A later
# round names the check of the stage it ran through.

RUNS = REPO_ROOT / "records" / "training"
CHECKPOINTS = REPO_ROOT / "artifacts" / "checkpoints"
MEASUREMENTS = REPO_ROOT / "records" / "measurements" / "render-loss"
CONFIGS = REPO_ROOT / "configs" / "train"
STRUCTURE_PROBE = CONFIGS / "tiny-structure-probe-v1.json"
# For each round: the version of its two render configurations, its place
# among the runs of the one structure-only probe, its measurement's place
# among the measurements, and what the render loss drew.
ROUNDS = {
    "stage-2": {"version": 1, "place": 0, "measurement": 0, "draws": ["rounded rectangle with fill and opacity", "border", "text"]},
    "stage-3": {"version": 2, "place": 1, "measurement": 2, "draws": ["rounded rectangle with fill and opacity", "border", "text", "shadow"]},
}


def test_the_last_round_is_of_the_training_renderer_as_it_is_loaded():
    last = list(ROUNDS)[-1]
    assert int(last.removeprefix("stage-")) == training_renderer.STAGE and ROUNDS[last]["draws"] == list(render_loss.DRAWS)
    assert len(sorted(RUNS.glob("*-tiny-structure-probe-v1-*.json"))) == len(ROUNDS)


def committed_run(name: str, place: int = 0) -> dict:
    return json.loads(sorted(RUNS.glob(f"*-{name}-*.json"))[place].read_text())


def committed_log(record: dict) -> list[dict]:
    path = REPO_ROOT / "records" / record["loss_log"]["file"]
    assert sha256(path.read_bytes()) == record["loss_log"]["sha256"]
    return [json.loads(line) for line in path.read_text().splitlines()]


def baseline() -> dict:
    """Issue #15's structure-only fit."""
    (path,) = sorted(RUNS.glob("*-tiny-fit-v1-*.json"))
    return json.loads(path.read_text())


@pytest.fixture(scope="module", params=list(ROUNDS))
def evidence(request) -> dict:
    stated = ROUNDS[request.param]
    version, place = stated["version"], stated["place"]
    return {
        "stage": int(request.param.removeprefix("stage-")),
        "draws": stated["draws"],
        "fit_config": CONFIGS / f"tiny-render-fit-v{version}.json",
        "probe_config": CONFIGS / f"tiny-render-probe-v{version}.json",
        "fit": committed_run(f"tiny-render-fit-v{version}"),
        "probe": committed_run(f"tiny-render-probe-v{version}"),
        "structure_probe": committed_run("tiny-structure-probe-v1", place),
        "measured": json.loads(sorted(MEASUREMENTS.glob("*-tiny-v1-*.json"))[stated["measurement"]].read_text()),
    }


def test_the_measurement_through_stage_3_without_the_fade_is_kept_beside_the_one_with_it():
    """The second of issue #18's three: every shadow at its full alpha, where
    both fitted checkpoints' render loss was twice what it is once a shadow
    fades in."""
    first, without, with_fade = (json.loads(path.read_text()) for path in sorted(MEASUREMENTS.glob("*-tiny-v1-*.json"))[:3])
    assert first["renderer_check"]["training_renderer_stage"] == 2
    assert without["renderer_check"]["training_renderer_stage"] == with_fade["renderer_check"]["training_renderer_stage"] == 3
    assert "relaxations" not in without and any("fades in" in relaxation for relaxation in with_fade["relaxations"])
    for place in (1, 2):
        assert without["models"][place]["checkpoint_sha256"] == with_fade["models"][place]["checkpoint_sha256"]
        assert without["models"][place]["render_loss"] > 1.5 * with_fade["models"][place]["render_loss"]
    assert with_fade["models"][1]["render_loss"] == pytest.approx(first["models"][1]["render_loss"], rel=0.02)
    assert without["models"][0]["render_loss"] == pytest.approx(with_fade["models"][0]["render_loss"], rel=1e-3)


def test_issue_15s_checkpoint_measures_through_the_renderers_fade_what_it_measured_through_the_render_losss():
    """Issue #51 moved the fade from the render loss into the training
    renderer. The fourth measurement is the third again, through the changed
    renderer and its new check: the same models, and the same render loss to
    four figures, about 0.0136 for issue #15's checkpoint."""
    through_the_loss, through_the_renderer = (json.loads(path.read_text()) for path in sorted(MEASUREMENTS.glob("*-tiny-v1-*.json"))[2:4])
    assert through_the_loss["dataset"]["inputs_and_targets_sha256"] == through_the_renderer["dataset"]["inputs_and_targets_sha256"]
    check = json.loads((REPO_ROOT / through_the_renderer["renderer_check"]["record"]).read_text())
    assert sha256((REPO_ROOT / through_the_renderer["renderer_check"]["record"]).read_bytes()) == through_the_renderer["renderer_check"]["sha256"]
    assert check["passed"] is True and check["config"]["version"] == 5
    assert through_the_renderer["renderer_check"]["training_renderer_sha256"] == check["training_renderer_sha256"]
    assert "training_renderer_sha256" not in through_the_loss["renderer_check"]
    assert any("fades in" in relaxation for relaxation in through_the_loss["relaxations"])
    assert not any("fades in" in relaxation for relaxation in through_the_renderer["relaxations"])
    for before, after in zip(through_the_loss["models"], through_the_renderer["models"]):
        assert before.get("checkpoint_sha256") == after.get("checkpoint_sha256")
        assert after["structure_loss"] == pytest.approx(before["structure_loss"], rel=1e-6)
        assert after["render_loss"] == pytest.approx(before["render_loss"], rel=1e-4)
    assert through_the_renderer["models"][1]["checkpoint_sha256"] == baseline()["checkpoint"]["sha256"]
    assert through_the_renderer["models"][1]["render_loss"] == pytest.approx(0.0136, abs=5e-5)
    # And the second round's fit, which the third measurement was made before.
    assert [entry["checkpoint_sha256"] for entry in through_the_renderer["models"][2:]] == [committed_run(f"tiny-render-fit-v{version}")["checkpoint"]["sha256"] for version in (1, 2)]


@pytest.mark.parametrize("name", ["tiny-render-fit", "tiny-render-probe"])
def test_the_third_version_of_a_render_configuration_is_the_second_with_the_check_made_since_the_fade(name):
    """Issue #51 ran nothing with them. Version 3 names the `renderer check`
    record of the training renderer whose shadow fades in, and changes
    nothing else that a run reads."""
    ours, theirs = (json.loads((CONFIGS / f"{name}-v{version}.json").read_text()) for version in (3, 2))
    assert ours["version"] == 3 and "#51" in ours["note"]
    same = lambda config: {key: value for key, value in config.items() if key not in ("version", "note", "loss", "fit")}  # noqa: E731
    assert same(ours) == same(theirs)
    assert {key: value for key, value in ours["loss"].items() if key != "render"} == {key: value for key, value in theirs["loss"].items() if key != "render"}
    render, earlier = ours["loss"]["render"], theirs["loss"]["render"]
    assert {key: value for key, value in render.items() if key != "renderer_check"} == {key: value for key, value in earlier.items() if key != "renderer_check"}
    named_check = render["renderer_check"]
    assert named_check != earlier["renderer_check"]
    data = (REPO_ROOT / named_check["record"]).read_bytes()
    check = json.loads(data)
    assert sha256(data) == named_check["sha256"]
    assert check["passed"] is True and check["config"]["version"] == 5 and check["training_renderer_stage"] == 3
    assert render["scale"] in check["config"]["scales"] and len(check["training_renderer_sha256"]) == 64
    assert ours["fit"]["structure_loss_at_most"] == theirs["fit"]["structure_loss_at_most"]
    if "render_loss_at_most" in theirs["fit"]:
        # A tenth of what new weights of the same seed measure through that check's renderer.
        measured = json.loads(sorted(MEASUREMENTS.glob("*-tiny-v1-*.json"))[3].read_text())
        assert measured["renderer_check"]["sha256"] == named_check["sha256"] and measured["models"][0]["model"].startswith("new weights of seed 15")
        assert ours["fit"]["render_loss_at_most"] == pytest.approx(measured["models"][0]["render_loss"] / 10, rel=1e-3)


@pytest.mark.parametrize("name", ["tiny-render-fit", "tiny-render-probe"])
def test_the_fourth_version_of_a_render_configuration_is_the_third_with_the_check_made_since_the_texts_were_corrected(name):
    """Issue #48 changed what the training renderer's file says of the
    runtime renderer's shadow, and nothing it draws. The file's hash is
    another all the same, so the check was run again and version 4 names its
    record. Nothing else that a run reads changed, the thresholds included:
    the picture is the one version 3's were measured through."""
    ours, theirs = (json.loads((CONFIGS / f"{name}-v{version}.json").read_text()) for version in (4, 3))
    assert ours["version"] == 4 and "#48" in ours["note"]
    same = lambda config: {key: value for key, value in config.items() if key not in ("version", "note", "loss")}  # noqa: E731
    assert same(ours) == same(theirs)
    assert {key: value for key, value in ours["loss"].items() if key != "render"} == {key: value for key, value in theirs["loss"].items() if key != "render"}
    render, earlier = ours["loss"]["render"], theirs["loss"]["render"]
    assert {key: value for key, value in render.items() if key != "renderer_check"} == {key: value for key, value in earlier.items() if key != "renderer_check"}
    data, data_earlier = ((REPO_ROOT / config["renderer_check"]["record"]).read_bytes() for config in (render, earlier))
    check, check_earlier = json.loads(data), json.loads(data_earlier)
    assert sha256(data) == render["renderer_check"]["sha256"] and data != data_earlier
    assert check["passed"] is True and check["config"]["version"] == 5 and check["training_renderer_stage"] == 3
    assert check["training_renderer_sha256"] == training_renderer.source_sha256() != check_earlier["training_renderer_sha256"]
    # The list the report quotes holds no fault of the runtime renderer that is fixed.
    assert any("#46" in line for line in check_earlier["not_seen_by_the_render_loss"])
    assert not any("#46" in line or "nested outlines" in line for line in check["not_seen_by_the_render_loss"])
    # Only texts changed: every number the two checks took of a picture or a gradient is the same, on the CPU and on the Apple GPU path.
    for part in ("support_matrix", "finite_differences", "apple_gpu_path", "moves", "zero_gradients", "agreement", "limits", "text", "shadow"):
        assert check[part] == check_earlier[part], part
    changed = {key for key in check if check[key] != check_earlier[key]}
    assert changed == {"created_at", "doctor", "training_renderer_sha256", "config", "config_sha256", "definitions", "not_seen_by_the_render_loss"}
    assert {key for key in check["config"] if check["config"][key] != check_earlier["config"][key]} == {"about", "scenes"}
    assert [entry["name"] for entry in check["config"]["scenes"] if entry not in check_earlier["config"]["scenes"]] == ["shadow-under-opacity"]
    assert "#46" not in json.dumps(check)
    assert {key for key in check["definitions"] if check["definitions"][key] != check_earlier["definitions"][key]} == {"shadow_over_paint_or_under_opacity"}


@pytest.mark.parametrize("name", ["tiny-render-fit-v3", "tiny-render-probe-v3", "smoke-render-v1"])
def test_a_check_of_the_file_before_its_texts_were_corrected_no_longer_vouches(name):
    """Issue #48. A check is of the training renderer's file as it was when
    the check ran, a comment included."""
    render = json.loads((CONFIGS / f"{name}.json").read_text())["loss"]["render"]
    before = json.loads((REPO_ROOT / render["renderer_check"]["record"]).read_text())
    assert before["passed"] is True and before["training_renderer_stage"] == training_renderer.STAGE
    with pytest.raises(render_loss.CheckError) as refused:
        render_loss.vouch(before, render["scale"])
    assert [f"it checked a training renderer whose source file has SHA-256 {before['training_renderer_sha256']}" in problem for problem in refused.value.problems] == [True]


@pytest.mark.parametrize("name", ["tiny-render-fit", "tiny-render-probe", "smoke-render"])
def test_the_newest_version_of_a_render_configuration_names_a_check_that_vouches_for_the_renderer_as_it_is(name):
    """So there is always a render configuration `train` takes. After a
    change to the training renderer's file the check is run again and a new
    version names its record; the versions before are kept and refused."""
    newest = max(CONFIGS.glob(f"{name}-v*.json"), key=lambda path: int(path.stem.rsplit("-v", 1)[1]))
    render = json.loads(newest.read_text())["loss"]["render"]
    data = (REPO_ROOT / render["renderer_check"]["record"]).read_bytes()
    assert sha256(data) == render["renderer_check"]["sha256"]
    vouched = render_loss.vouch(json.loads(data), render["scale"])
    assert vouched["training_renderer_sha256"] == training_renderer.source_sha256() and vouched["training_renderer_stage"] == training_renderer.STAGE
    assert int(newest.stem.rsplit("-v", 1)[1]) >= (2 if name == "smoke-render" else 4)


def test_the_committed_render_fit_is_the_tiny_fit_with_a_render_loss_added_and_nothing_else_changed(evidence):
    ours, theirs = json.loads(evidence["fit_config"].read_text()), json.loads(TINY_FIT.read_text())
    assert set(ours["loss"]) == {"structure", "weights", "render"} and ours["loss"]["weights"]["structure"] == 1.0
    assert set(ours["fit"]) == {"structure_loss_at_most", "render_loss_at_most"}
    same = lambda config: {key: value for key, value in config.items() if key not in ("name", "version", "note", "loss", "fit")}  # noqa: E731
    assert same(ours) == same(theirs)
    assert ours["loss"]["structure"] == theirs["loss"]["structure"]
    assert ours["fit"]["structure_loss_at_most"] == theirs["fit"]["structure_loss_at_most"] == 0.01


def test_the_rounds_differ_in_the_renderer_check_and_in_what_was_measured_through_it():
    """A later round is the first with the check of a later stage: the same
    seed, steps, scale, records drawn a step and ramp. The render weight and
    the render threshold are measured again, by the same rules."""
    first = json.loads((CONFIGS / "tiny-render-fit-v1.json").read_text())
    for stated in ROUNDS.values():
        other = json.loads((CONFIGS / f"tiny-render-fit-v{stated['version']}.json").read_text())
        same = lambda config: {key: value for key, value in config.items() if key not in ("version", "note", "loss", "fit")}  # noqa: E731
        assert same(other) == same(first)
        assert other["loss"]["structure"] == first["loss"]["structure"]
        assert {key: value for key, value in other["loss"]["render"].items() if key != "renderer_check"} == {
            key: value for key, value in first["loss"]["render"].items() if key != "renderer_check"
        }


def test_the_two_committed_probes_differ_in_the_render_loss_alone(evidence):
    render, structure = json.loads(evidence["probe_config"].read_text()), json.loads(STRUCTURE_PROBE.read_text())
    same = lambda config: {key: value for key, value in config.items() if key not in ("name", "version", "note", "loss")}  # noqa: E731
    assert same(render) == same(structure)
    assert render["loss"]["structure"] == structure["loss"]["structure"] and set(structure["loss"]) == {"structure"}
    assert render["loss"]["weights"] == {"structure": 1.0, "render": 0.0}
    fit = json.loads(evidence["fit_config"].read_text())
    assert {key: render["loss"]["render"][key] for key in ("renderer_check", "scale", "records_per_step")} == {
        key: fit["loss"]["render"][key] for key in ("renderer_check", "scale", "records_per_step")
    }


def test_the_committed_runs_are_their_committed_configurations_on_the_apple_gpu_path(evidence):
    fitted = evidence["fit"]
    for record, path in ((fitted, evidence["fit_config"]), (evidence["probe"], evidence["probe_config"]), (evidence["structure_probe"], STRUCTURE_PROBE)):
        assert record["configuration"]["sha256"] == sha256(path.read_bytes())
        assert record["configuration"]["contents"] == json.loads(path.read_text())
        assert record["scene_model"]["configuration"]["sha256"] == sha256(SCENE_MODEL.read_bytes())
        assert record["device"] == "mps" and record["started_from"] == "new weights"
        assert record["apple_gpu_path"] == {"used": True, "cpu_fallback_allowed": False, "profiled": False}
        assert sha256((REPO_ROOT / "records" / record["doctor"]["record"]).read_bytes()) == record["doctor"]["sha256"]
        assert record["passed"] is True
        assert record["dataset"] == fitted["dataset"]
    # The same inputs and targets as issue #15's fit, hash for hash.
    assert fitted["dataset"] == baseline()["dataset"]
    # The round's runs in the order they were written down: the measurement, the two probes, the fit.
    assert evidence["measured"]["created_at"] < evidence["structure_probe"]["created_at"] < evidence["probe"]["created_at"] < fitted["created_at"]


def test_the_committed_render_fit_used_a_passed_check_of_the_renderer_it_ran(evidence):
    fitted = evidence["fit"]
    check = fitted["render"]["renderer_check"]
    path = REPO_ROOT / check["record"]
    assert sha256(path.read_bytes()) == check["sha256"]
    stated = json.loads(path.read_text())
    assert stated["passed"] is True and stated["training_renderer_stage"] == fitted["render"]["training_renderer_stage"] == evidence["stage"]
    assert check["same_environment_as_this_run"] is True and stated["doctor"]["environment_id"] == fitted["doctor"]["environment_id"]
    assert fitted["render"]["scale"] in stated["config"]["scales"]
    assert fitted["render"]["draws"] == evidence["draws"]
    assert evidence["probe"]["render"]["renderer_check"]["sha256"] == check["sha256"] and evidence["probe"]["render"]["draws"] == evidence["draws"]


def test_the_committed_render_fit_passed_what_was_written_before_it_ran(evidence):
    fitted, fit = evidence["fit"], evidence["fit"]["fit"]
    new_weights = evidence["measured"]["models"][0]
    assert new_weights["model"].startswith("new weights of seed 15")
    assert fit["structure_loss_at_most"] == 0.01 and fit["structure_loss"] <= 0.01
    # A tenth of what new weights of the same seed measure.
    assert fit["render_loss_at_most"] == pytest.approx(new_weights["render_loss"] / 10, rel=1e-3)
    assert fit["render_loss_judged"] is True and fit["render_loss"] <= fit["render_loss_at_most"]
    assert fitted["passed"] is True and fit["passed"] is True
    assert fit["render_loss"] == pytest.approx(fit["in_memory_render_loss"], rel=1e-2)


def test_the_committed_loss_log_holds_both_losses_and_their_gradient_norms_at_every_step(evidence):
    fitted = evidence["fit"]
    log = committed_log(fitted)
    contents = fitted["configuration"]["contents"]
    weight, ramp = contents["loss"]["weights"]["render"], contents["loss"]["render"]["ramp_steps"]
    assert [line["step"] for line in log] == list(range(1, fitted["steps"] + 1)) and fitted["steps"] == 8000
    for line in log:
        assert set(line) == set(training.LOG_FIELDS + training.RENDER_LOG_FIELDS)
        for field in ("loss", "structure_loss", "render_loss", "gradient_norm", "structure_gradient_norm", "render_gradient_norm"):
            assert math.isfinite(line[field]) and line[field] >= 0
        assert line["render_weight"] == pytest.approx(training.render_weight(line["step"], weight, ramp))
        assert line["loss"] == pytest.approx(line["structure_loss"] + line["render_weight"] * line["render_loss"], rel=1e-4, abs=1e-7)
        assert len(line["rendered"]) == contents["loss"]["render"]["records_per_step"]
    assert log[0]["render_weight"] == 0.0 and log[ramp]["render_weight"] == weight == log[-1]["render_weight"]
    assert log[-1]["structure_loss"] < log[0]["structure_loss"] / 100 and log[-1]["render_loss"] < log[0]["render_loss"] / 10


def test_the_render_weight_is_the_one_the_rule_gives_from_the_probes_log(evidence):
    """The power of ten nearest the median, over steps 201 to 300 of the
    probe, of the structure loss's gradient norm over the render loss's."""
    log = committed_log(evidence["probe"])
    ratios = sorted(line["structure_gradient_norm"] / line["render_gradient_norm"] for line in log if 201 <= line["step"] <= 300 and line["render_gradient_norm"] > 0)
    assert len(ratios) > 90
    median = (ratios[len(ratios) // 2] + ratios[(len(ratios) - 1) // 2]) / 2
    assert json.loads(evidence["fit_config"].read_text())["loss"]["weights"]["render"] == 10.0 ** round(math.log10(median))
    # With a weight of zero the render loss was logged and never trained on.
    assert all(line["render_weight"] == 0.0 and line["loss"] == line["structure_loss"] for line in log)


def test_the_committed_runs_hold_the_cost_of_a_step_for_both_arms(evidence):
    render, structure = evidence["probe"], evidence["structure_probe"]
    for record in (render, structure, evidence["fit"]):
        assert record["timing"]["median_step_seconds"] > 0
        assert record["memory"]["process_peak_footprint_bytes"] > 0 and record["memory"]["apple_gpu_peak_driver_allocated_bytes"] > 0
        assert record["conditions"]["power_source"] is not None
    assert render["timing"]["median_step_seconds"] > structure["timing"]["median_step_seconds"]
    assert render["memory"]["process_peak_footprint_bytes"] > structure["memory"]["process_peak_footprint_bytes"]
    assert set(render["timing"]["median_phase_seconds"]) == set(training.RENDER_PHASES)


def test_the_structure_only_checkpoint_was_measured_on_the_same_render_loss(evidence):
    measured, fitted = evidence["measured"], evidence["fit"]
    theirs = measured["models"][1]
    assert theirs["checkpoint_sha256"] == baseline()["checkpoint"]["sha256"]
    assert theirs["losses_trained_on"] == ["structure"]
    assert measured["scale"] == fitted["render"]["scale"] and measured["renderer_check"]["sha256"] == fitted["render"]["renderer_check"]["sha256"]
    assert measured["dataset"] == fitted["dataset"]
    # A later round also measures each earlier round's checkpoint through its own renderer.
    earlier = [committed_run(f"tiny-render-fit-v{stated['version']}") for stated in ROUNDS.values() if stated["version"] < fitted["configuration"]["contents"]["version"]]
    assert [entry["checkpoint_sha256"] for entry in measured["models"][2:]] == [record["checkpoint"]["sha256"] for record in earlier]


def test_the_committed_checkpoint_manifest_is_the_one_the_record_names_and_git_ignores_the_weights(evidence):
    fitted = evidence["fit"]
    path = CHECKPOINTS / fitted["checkpoint"]["folder"] / "manifest.json"
    assert sha256(path.read_bytes()) == fitted["checkpoint"]["manifest_sha256"]
    manifest = json.loads(path.read_text())
    assert manifest["checkpoint"]["sha256"] == fitted["checkpoint"]["sha256"]
    assert manifest["training"]["losses"] == ["structure", "render"] and manifest["training"]["started_from"] == "new weights"
    weights = path.parent / manifest["checkpoint"]["file"]
    if weights.exists():  # The weights stay on the machine that trained them.
        assert sha256(weights.read_bytes()) == manifest["checkpoint"]["sha256"]

    def ignored(where: str) -> bool:
        return subprocess.run(["git", "check-ignore", "-q", where], cwd=REPO_ROOT).returncode == 0

    assert ignored(f"artifacts/checkpoints/{fitted['checkpoint']['folder']}/checkpoint.pt")
    assert not ignored(f"artifacts/checkpoints/{fitted['checkpoint']['folder']}/manifest.json")
