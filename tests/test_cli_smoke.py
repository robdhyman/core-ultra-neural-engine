"""Command-line tests for the smoke path: `pipeline` and `report` (test seam 2).

The committed smoke configuration, `configs/pipeline/smoke-v2.json`, is run
once, for real, through the command: it generates the tiny dataset, trains
both arms on the Apple GPU path, evaluates both checkpoints and writes a
report. That takes a few minutes. The tests assert on the files it produced.
Nothing is mocked: every number a test expects of the report is read from the
evaluation and training records the run itself wrote.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE = Path("configs") / "pipeline" / "smoke-v2.json"
# The configuration the committed smoke run is of. Its render arm names the
# `renderer check` record made before issue #48 edited the training renderer's
# file, so `train` no longer takes it; version 2 names the one made after.
EARLIER_SMOKE = Path("configs") / "pipeline" / "smoke-v1.json"
ARMS = ("structure-only", "structure-plus-render")
STEPS = 150


def run_cli(*args: str | Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "core_ultra", *map(str, args)], capture_output=True, text=True, cwd=REPO_ROOT, timeout=3600)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write(path: Path, value: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    return path


@pytest.fixture(scope="module")
def folder(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("smoke")


@pytest.fixture(scope="module")
def smoke(folder) -> dict:
    """One real run of the committed smoke configuration."""
    records, artifacts = folder / "records", folder / "artifacts"
    result = run_cli("pipeline", "--config", SMOKE, "--records", records, "--artifacts", artifacts)
    assert result.returncode == 0, result.stdout + result.stderr
    (path,) = (records / "pipelines").glob("*.json")
    record = json.loads(path.read_text())
    stages = {stage["stage"]: stage for stage in record["stages"]}
    return {"result": result, "record": record, "stages": stages, "records": records, "artifacts": artifacts}


def wrote(smoke: dict, stage: str, what: str) -> Path:
    """A file a stage says it wrote, checked against the hash the pipeline record gives."""
    entry = smoke["stages"][stage]["wrote"][what]
    path = Path(entry["path"])
    assert sha256(path.read_bytes()) == entry["sha256"], f"{stage}: {what}"
    return path


def read(smoke: dict, stage: str, what: str) -> dict:
    return json.loads(wrote(smoke, stage, what).read_text())


# --- the smoke path ----------------------------------------------------------------------


def test_the_smoke_configuration_runs_every_stage_in_minutes(smoke):
    record = smoke["record"]
    assert record["kind"] == "pipeline-run" and record["completed"] is True
    assert [stage["stage"] for stage in record["stages"]] == [
        "generate",
        "train structure-only",
        "train structure-plus-render",
        "evaluate structure-only",
        "evaluate structure-plus-render",
        "report",
    ]
    assert all(stage["exit_code"] == 0 for stage in record["stages"])
    assert sum(stage["seconds"] for stage in record["stages"]) <= record["seconds"] < 15 * 60
    assert record["configuration"]["sha256"] == sha256((REPO_ROOT / SMOKE).read_bytes())


def test_the_dataset_is_generated(smoke):
    manifest = read(smoke, "generate", "manifest")
    assert manifest["kind"] == "dataset-manifest" and len(manifest["records"]) == 82
    folder = wrote(smoke, "generate", "manifest").parent
    for entry in manifest["records"][:5]:
        assert sha256((folder / entry["file"]).read_bytes()) == entry["sha256"]


@pytest.mark.parametrize("arm", ARMS)
def test_each_arm_is_trained_and_leaves_its_loss_log_and_checkpoint(smoke, arm):
    from core_ultra import training

    record = read(smoke, f"train {arm}", "record")
    assert record["kind"] == "training-run" and record["completed"] is True and record["steps_taken"] == STEPS
    assert record["started_from"] == "new weights" and record["resumed"] == []
    log = [json.loads(line) for line in wrote(smoke, f"train {arm}", "loss_log").read_text().splitlines()]
    assert [line["step"] for line in log] == list(range(1, STEPS + 1))
    assert ("render_loss" in log[0]) == (arm == "structure-plus-render")
    assert log[-1]["structure_loss"] < log[0]["structure_loss"] / 10
    manifest_path = wrote(smoke, f"train {arm}", "checkpoint_manifest")
    _, manifest = training.load_checkpoint(manifest_path.parent)
    assert manifest["training"]["losses"] == (["structure"] if arm == "structure-only" else ["structure", "render"])
    assert sha256((manifest_path.parent / "checkpoint.pt").read_bytes()) == record["checkpoint"]["sha256"]
    assert sha256(wrote(smoke, f"train {arm}", "doctor").read_bytes()) == record["doctor"]["sha256"]


def test_the_arms_differ_in_their_loss_and_in_nothing_else(smoke):
    structure, render = (read(smoke, f"train {arm}", "record")["configuration"]["contents"] for arm in ARMS)
    apart = {"name", "note", "loss"}
    assert {field: structure[field] for field in structure if field not in apart} == {field: render[field] for field in render if field not in apart}
    assert set(structure["loss"]) == {"structure"} and render["loss"]["structure"] == structure["loss"]["structure"]


@pytest.mark.parametrize("arm", ARMS)
def test_each_checkpoint_is_evaluated(smoke, arm):
    trained = read(smoke, f"train {arm}", "record")
    evaluation = read(smoke, f"evaluate {arm}", "record")
    assert evaluation["kind"] == "evaluation" and evaluation["label"] == "synthetic-domain result"
    assert evaluation["checkpoint"]["run"] == trained["run"] and evaluation["checkpoint"]["sha256"] == trained["checkpoint"]["sha256"]
    everything = evaluation["rows"][0]
    assert everything["dimension"] == "all" and everything["records"] == 82
    # The checkpoint was fitted to this dataset, so the scene model can be asked for every state.
    assert everything["validity"]["asked"] == 82 and everything["validity"]["not_asked"] == 0


def test_the_report_is_written_as_a_record_and_as_a_page(smoke):
    report = read(smoke, "report", "record")
    assert report["kind"] == "report" and report["label"] == "synthetic-domain result"
    page = wrote(smoke, "report", "page").read_text()
    for arm in ARMS:
        assert arm in page
    assert "synthetic-domain result" in page


def test_every_file_the_run_names_is_under_the_folders_it_was_given(smoke):
    for stage in smoke["record"]["stages"]:
        for what, entry in stage["wrote"].items():
            path = Path(entry["path"])
            assert smoke["records"] in path.parents or smoke["artifacts"] in path.parents, f"{stage['stage']}: {what}"
            assert sha256(path.read_bytes()) == entry["sha256"]


# --- the report's rows -------------------------------------------------------------------


def row_of(report: dict, arm: str) -> dict:
    (row,) = [row for row in report["rows"] if row["arm"] == arm]
    return row


def test_the_report_has_a_row_for_each_arm(smoke):
    report = read(smoke, "report", "record")
    assert sorted(row["arm"] for row in report["rows"]) == sorted(ARMS)
    assert report["arms"] == {"structure-only": 1, "structure-plus-render": 1}


@pytest.mark.parametrize("arm", ARMS)
def test_a_row_is_the_numbers_of_its_evaluation_record(smoke, arm):
    """Never from a mock: every metric of a row is read here from the
    evaluation record `evaluate` wrote, and the row names that file by hash."""
    row = row_of(read(smoke, "report", "record"), arm)
    path = wrote(smoke, f"evaluate {arm}", "record")
    evaluation = json.loads(path.read_text())
    everything = evaluation["rows"][0]
    assert row["evaluation"]["sha256"] == sha256(path.read_bytes())
    assert row["evaluation"]["record"] == f"evaluations/{path.name}"
    metrics = row["metrics"]
    for metric in ("validity", "fidelity", "text", "hit_targets", "alignment", "repetition", "latency"):
        assert metrics[metric] == everything[metric], metric
    assert metrics["structure"]["structure_loss"] == everything["structure"]["structure_loss"]
    assert metrics["structure"]["largest_box_error"] == everything["structure"]["largest_box_error"]
    assert metrics["structure"]["choices_right"] == everything["structure"]["choices_right"]
    ablated = evaluation["ablation"]["rows"][0]
    assert row["ablation"]["seed"] == evaluation["ablation"]["seed"]
    assert row["ablation"]["validity"] == ablated["validity"] and row["ablation"]["fidelity"] == ablated["fidelity"]
    assert row["dataset"]["split"] == "whole dataset" and row["dataset"]["held_out"] is False
    assert row["dataset"]["manifest_sha256"] == evaluation["dataset"]["manifest_sha256"]


@pytest.mark.parametrize("arm", ARMS)
def test_a_row_carries_what_its_training_run_cost(smoke, arm):
    row = row_of(read(smoke, "report", "record"), arm)
    path = wrote(smoke, f"train {arm}", "record")
    trained = json.loads(path.read_text())
    cost = row["training"]
    assert cost["record"] == f"training/{path.name}" and cost["sha256"] == sha256(path.read_bytes())
    assert cost["seed"] == 19 and cost["steps"] == STEPS and cost["completed"] is True
    assert cost["elapsed_seconds"] == trained["timing"]["elapsed_seconds"]
    assert cost["median_step_seconds"] == trained["timing"]["median_step_seconds"]
    assert cost["process_peak_footprint_bytes"] == trained["memory"]["process_peak_footprint_bytes"]
    assert cost["losses"] == (["structure"] if arm == "structure-only" else ["structure", "render"])
    assert row["checkpoint"] == {"run": trained["run"], "sha256": trained["checkpoint"]["sha256"]}


@pytest.mark.parametrize("arm", ARMS)
def test_a_row_is_tied_to_hardware_checkpoint_split_and_seeds(smoke, arm):
    row = row_of(read(smoke, "report", "record"), arm)
    evaluation = read(smoke, f"evaluate {arm}", "record")
    assert row["evaluation"]["environment_id"] == evaluation["doctor"]["environment_id"]
    assert row["evaluation"]["doctor"] == evaluation["doctor"]["record"]
    assert row["seeds"] == evaluation["tied_to"]["seeds"]


@pytest.mark.parametrize("arm", ARMS)
def test_a_row_is_broken_down_as_its_evaluation_is(smoke, arm):
    row = row_of(read(smoke, "report", "record"), arm)
    evaluation = read(smoke, f"evaluate {arm}", "record")
    parts = evaluation["rows"][1:]
    assert [(part["dimension"], part["value"]) for part in row["breakdown"]] == [(part["dimension"], part["value"]) for part in parts]
    for mine, theirs in zip(row["breakdown"], parts):
        assert mine["records"] == theirs["records"]
        assert mine["valid"] == theirs["validity"]["valid"]
        assert mine["fidelity_mean"] == theirs["fidelity"].get("mean")
        assert mine["structure_loss"] == theirs["structure"]["structure_loss"]


def test_the_report_claims_nothing_from_one_run_on_records_that_were_fitted(smoke):
    report = read(smoke, "report", "record")
    assert report["claims"]["advantage_claimed"] is False
    page = wrote(smoke, "report", "page").read_text()
    assert "NOT held out" in page


def evaluations(smoke: dict) -> list[Path]:
    return [wrote(smoke, f"evaluate {arm}", "record") for arm in ARMS]


def report(smoke: dict, out: Path, *paths: Path, records: Path | None = None, checkpoints: Path | None = None) -> subprocess.CompletedProcess[str]:
    return run_cli("report", "--evaluations", *paths, "--records", records or smoke["records"], "--checkpoints", checkpoints or smoke["artifacts"] / "checkpoints", "--out", out)


def test_report_run_by_hand_on_the_same_evaluations_gives_the_same_rows(smoke, tmp_path):
    result = report(smoke, tmp_path / "reports", *evaluations(smoke))
    assert result.returncode == 0, result.stderr
    (path,) = (tmp_path / "reports").glob("*.json")
    assert json.loads(path.read_text())["rows"] == read(smoke, "report", "record")["rows"]
    assert len(list((tmp_path / "reports").glob("*.md"))) == 1


def test_report_reads_files_and_loads_no_model():
    script = "import sys, core_ultra.report; print(sorted(name for name in sys.modules if name == 'torch' or name.startswith('PySide6')))"
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, cwd=REPO_ROOT)
    assert result.stdout.strip() == "[]", result.stdout + result.stderr


def test_report_needs_both_arms(smoke, tmp_path):
    result = report(smoke, tmp_path / "reports", evaluations(smoke)[0])
    assert result.returncode == 2
    assert "no evaluation of the structure-plus-render arm" in result.stderr
    assert not (tmp_path / "reports").exists()


def test_report_refuses_a_file_that_is_not_an_evaluation_record(smoke, tmp_path):
    made_up = write(tmp_path / "made-up.json", {"kind": "evaluation", "rows": [{"dimension": "all", "validity": {"valid": 82}}]})
    result = report(smoke, tmp_path / "reports", made_up, evaluations(smoke)[1])
    assert result.returncode == 2
    assert "is not an evaluation record" in result.stderr


@pytest.fixture()
def copied(smoke, tmp_path) -> dict:
    """The run's records and checkpoint manifests, copied, so that a test can break one."""
    shutil.copytree(smoke["records"], tmp_path / "records")
    for manifest in (smoke["artifacts"] / "checkpoints").glob("*/manifest.json"):
        (tmp_path / "checkpoints" / manifest.parent.name).mkdir(parents=True)
        shutil.copy(manifest, tmp_path / "checkpoints" / manifest.parent.name / "manifest.json")
    paths = [tmp_path / "records" / "evaluations" / path.name for path in evaluations(smoke)]
    return {"records": tmp_path / "records", "checkpoints": tmp_path / "checkpoints", "evaluations": paths, "out": tmp_path / "reports"}


def report_of(smoke: dict, copied: dict) -> subprocess.CompletedProcess[str]:
    return report(smoke, copied["out"], *copied["evaluations"], records=copied["records"], checkpoints=copied["checkpoints"])


def test_report_needs_no_weights_only_the_committed_files(smoke, copied):
    result = report_of(smoke, copied)
    assert result.returncode == 0, result.stderr


def test_report_refuses_an_evaluation_whose_training_run_left_no_loss_log(smoke, copied):
    """An evaluation is real when it leads back, hash by hash, to a checkpoint
    manifest, a training record and a loss log that are there."""
    log = next((copied["records"] / "training").glob("*.loss.jsonl"))
    log.write_text(log.read_text().replace("0.", "1.", 1))
    result = report_of(smoke, copied)
    assert result.returncode == 2
    assert "loss log" in result.stderr and "is not the file" in result.stderr


def test_report_refuses_an_evaluation_of_a_checkpoint_whose_manifest_is_another(smoke, copied):
    manifest = next(copied["checkpoints"].glob("*/manifest.json"))
    manifest.write_text(manifest.read_text().replace('"seed": 19', '"seed": 20'))
    result = report_of(smoke, copied)
    assert result.returncode == 2
    assert "manifest" in result.stderr and "is not the one the evaluation names" in result.stderr


def test_report_refuses_an_evaluation_whose_doctor_record_is_missing(smoke, copied):
    evaluation = json.loads(copied["evaluations"][0].read_text())
    (copied["records"] / evaluation["doctor"]["record"]).unlink()
    result = report_of(smoke, copied)
    assert result.returncode == 2
    assert "doctor record" in result.stderr


def test_report_refuses_arms_measured_on_different_records(smoke, copied):
    evaluation = json.loads(copied["evaluations"][1].read_text())
    evaluation["dataset"]["manifest_sha256"] = "0" * 64
    copied["evaluations"][1].write_text(json.dumps(evaluation, indent=2) + "\n")
    result = report_of(smoke, copied)
    assert result.returncode == 2
    assert "was not measured for both arms" in result.stderr


# --- smoke, pilot and full are configurations --------------------------------------------


def plan(config: str | Path) -> list[list[str]]:
    result = run_cli("pipeline", "--config", config, "--plan")
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)["commands"]


def test_the_stages_are_the_commands_anyone_can_run(smoke):
    """The pipeline starts each stage as `core-ultra <verb> ...` and does
    nothing else: the commands it ran are the commands it plans."""
    ran = [stage["command"] for stage in smoke["record"]["stages"]]
    assert [command[:2] for command in ran] == [["core-ultra", "data"], ["core-ultra", "train"], ["core-ultra", "train"], ["core-ultra", "evaluate"], ["core-ultra", "evaluate"], ["core-ultra", "report"]]
    planned = plan(SMOKE)
    assert [command[1] for command in planned] == [command[1] for command in ran]
    usage = run_cli("--help").stdout
    for word in ("smoke", "pilot", "full"):
        assert word not in usage.split("VERB", 1)[1]


def test_pilot_and_full_are_other_configurations_of_the_same_commands(tmp_path):
    """Another dataset, other training configurations and a split, given to
    the same command, plan the same six commands with other arguments."""
    smoke = json.loads((REPO_ROOT / SMOKE).read_text())
    arms = {}
    for arm, file in smoke["arms"].items():
        training = json.loads((REPO_ROOT / file).read_text())
        training.update(name=f"full-{training['name'].removeprefix('smoke-')}", dataset="configs/data/full-v1.json", scene_model="configs/scene-model/v1.json", steps=20000)
        arms[arm] = str(write(tmp_path / f"{arm}.json", training))
    full = write(tmp_path / "full.json", {**smoke, "name": "full", "dataset": "configs/data/full-v1.json", "arms": arms, "split": "held-out-families"})
    planned, smoke_plan = plan(full), plan(SMOKE)
    assert [command[:3] for command in planned] == [command[:3] for command in smoke_plan]
    assert ["--split", "held-out-families"] == planned[3][planned[3].index("--split") :][:2]
    assert "--split" not in smoke_plan[3]
    assert arms["structure-only"] in planned[1] and arms["structure-plus-render"] in planned[2]


@pytest.mark.parametrize(
    ("changes", "said"),
    [
        ({"arms": {"structure-only": "configs/train/smoke-structure-v1.json"}}, "arms does not hold exactly: structure-only, structure-plus-render"),
        ({"arms": {"structure-only": "configs/train/smoke-render-v1.json", "structure-plus-render": "configs/train/smoke-render-v1.json"}}, "arms.structure-only, configs/train/smoke-render-v1.json, has a render loss"),
        ({"arms": {"structure-only": "configs/train/smoke-structure-v1.json", "structure-plus-render": "configs/train/smoke-structure-v1.json"}}, "arms.structure-plus-render, configs/train/smoke-structure-v1.json, has no render loss"),
        ({"dataset": "configs/data/pilot-v2.json"}, "names the dataset configs/data/tiny-v1.json, not the pipeline's"),
        ({"evaluation": "configs/evaluate/none.json"}, "evaluation, configs/evaluate/none.json, cannot be used"),
        ({"stages": ["train"]}, "'stages' is not a field of a pipeline configuration"),
        ({"split": 3}, "split is neither a split's name nor null"),
    ],
)
def test_an_unusable_pipeline_configuration_is_refused(tmp_path, changes, said):
    config = write(tmp_path / "pipeline.json", {**json.loads((REPO_ROOT / SMOKE).read_text()), **changes})
    result = run_cli("pipeline", "--config", config, "--plan")
    assert result.returncode == 2
    assert said in result.stderr, result.stderr


def test_arms_that_differ_in_more_than_their_loss_are_refused(tmp_path):
    smoke = json.loads((REPO_ROOT / SMOKE).read_text())
    render = json.loads((REPO_ROOT / smoke["arms"]["structure-plus-render"]).read_text())
    render["steps"] = 300
    other = write(tmp_path / "render.json", render)
    config = write(tmp_path / "pipeline.json", {**smoke, "arms": {**smoke["arms"], "structure-plus-render": str(other)}})
    result = run_cli("pipeline", "--config", config, "--plan")
    assert result.returncode == 2
    assert "the arms differ in steps" in result.stderr


def test_the_second_version_is_the_first_with_a_render_arm_whose_check_vouches_for_the_renderer_as_it_is():
    """Issue #48 edited texts of the training renderer's file, so the check
    record the first version's render arm names is of another source and is
    refused. Version 2 names the check run again, and changes nothing else."""
    from core_ultra import render_loss, training_renderer

    ours, theirs = (json.loads((REPO_ROOT / path).read_text()) for path in (SMOKE, EARLIER_SMOKE))
    assert (ours["version"], theirs["version"]) == (2, 1) and "#48" in ours["note"]
    assert {key: value for key, value in ours.items() if key not in ("version", "note", "arms")} == {key: value for key, value in theirs.items() if key not in ("version", "note", "arms")}
    structure, structure_earlier = (json.loads((REPO_ROOT / config["arms"]["structure-only"]).read_text()) for config in (ours, theirs))
    assert (structure["version"], structure_earlier["version"]) == (2, 1)
    assert {key: value for key, value in structure.items() if key not in ("version", "note")} == {key: value for key, value in structure_earlier.items() if key not in ("version", "note")}
    render, earlier = (json.loads((REPO_ROOT / config["arms"]["structure-plus-render"]).read_text()) for config in (ours, theirs))
    assert (render["version"], earlier["version"]) == (2, 1) and "#48" in render["note"]
    assert {key: value for key, value in render.items() if key not in ("version", "note", "loss")} == {key: value for key, value in earlier.items() if key not in ("version", "note", "loss")}
    assert {key: value for key, value in render["loss"].items() if key != "render"} == {key: value for key, value in earlier["loss"].items() if key != "render"}
    drawn, drawn_earlier = render["loss"]["render"], earlier["loss"]["render"]
    assert {key: value for key, value in drawn.items() if key != "renderer_check"} == {key: value for key, value in drawn_earlier.items() if key != "renderer_check"}
    data = (REPO_ROOT / drawn["renderer_check"]["record"]).read_bytes()
    assert sha256(data) == drawn["renderer_check"]["sha256"]
    assert render_loss.vouch(json.loads(data), drawn["scale"])["training_renderer_sha256"] == training_renderer.source_sha256()
    with pytest.raises(render_loss.CheckError) as refused:
        render_loss.vouch(json.loads((REPO_ROOT / drawn_earlier["renderer_check"]["record"]).read_text()), drawn_earlier["scale"])
    assert ["it checked a training renderer whose source file has SHA-256" in problem for problem in refused.value.problems] == [True]


# --- the committed smoke run -------------------------------------------------------------

COMMITTED = REPO_ROOT / "records" / "pipelines" / "20261130T231708Z-smoke-v1-6b5d299af418.json"


def test_the_committed_smoke_run_is_the_committed_configuration_and_ran_in_minutes():
    record = json.loads(COMMITTED.read_text())
    assert record["configuration"]["file"] == str(EARLIER_SMOKE)
    assert record["configuration"]["sha256"] == sha256((REPO_ROOT / EARLIER_SMOKE).read_bytes())
    assert record["completed"] is True and [stage["exit_code"] for stage in record["stages"]] == [0] * 6
    assert record["seconds"] < 5 * 60
    doctor = REPO_ROOT / "records" / record["doctor"]["record"]
    assert sha256(doctor.read_bytes()) == record["doctor"]["sha256"]


def test_every_file_the_committed_smoke_run_wrote_is_committed_as_it_was_written():
    """The weights are not in git; where they are on this machine they are held to their hash too."""
    record = json.loads(COMMITTED.read_text())
    for stage in record["stages"]:
        for what, entry in stage["wrote"].items():
            path = REPO_ROOT / entry["path"]
            assert not Path(entry["path"]).is_absolute()
            if what == "checkpoint" and not path.exists():
                continue
            assert sha256(path.read_bytes()) == entry["sha256"], f"{stage['stage']}: {what}"


def test_the_committed_report_is_what_report_builds_from_the_committed_records(tmp_path):
    record = json.loads(COMMITTED.read_text())
    stages = {stage["stage"]: stage for stage in record["stages"]}
    result = run_cli("report", "--evaluations", *(stages[f"evaluate {arm}"]["wrote"]["record"]["path"] for arm in ARMS), "--out", tmp_path)
    assert result.returncode == 0, result.stderr
    (again,) = tmp_path.glob("*.json")
    committed = json.loads((REPO_ROOT / stages["report"]["wrote"]["record"]["path"]).read_text())
    assert json.loads(again.read_text())["rows"] == committed["rows"]
    assert sorted(row["arm"] for row in committed["rows"]) == sorted(ARMS)
