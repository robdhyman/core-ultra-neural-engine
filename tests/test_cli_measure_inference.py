"""Command-line tests for `measure inference` (test seam 2).

The command is run for real: the tiny dataset is generated, a small scene
model is trained on it on the CPU for a few seconds, and `measure inference`
times D, Neural Scene with that checkpoint. The tests assert on the record the
command saved and on what it printed. No timing is asserted beyond what
follows from the record's own samples: how fast a frame is on this machine is
what the committed record says, not what a test decides.

The last tests check the committed measurement of issue #16.
"""

from __future__ import annotations

import getpass
import hashlib
import json
import re
import shutil
import socket
import statistics
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TINY = REPO_ROOT / "configs" / "data" / "tiny-v1.json"
TINY_FIT = REPO_ROOT / "configs" / "train" / "tiny-fit-v1.json"
SCENE_MODEL = REPO_ROOT / "configs" / "scene-model" / "v1.json"
COMMITTED_CONFIG = REPO_ROOT / "configs" / "measure" / "inference-v1.json"
MEASUREMENTS = REPO_ROOT / "records" / "measurements" / "inference"
STATES = 82
SMALL_CONFIG = {
    "kind": "inference-measurement-config",
    "name": "inference-small",
    "version": 0,
    "dataset": "configs/data/tiny-v1.json",
    "scale": 1,
    "passes": 2,
    "phase_passes": 1,
    "forward_devices": ["cpu", "mps"],
    "forward_passes": 5,
}
PHASES = ("inputs", "forward", "read", "validate", "draw")


def run_cli(*args: str | Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "core_ultra", *map(str, args)], capture_output=True, text=True, cwd=REPO_ROOT, timeout=900)


def write(path: Path, value: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    return path


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture(scope="module")
def folder(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("measure-inference")


@pytest.fixture(scope="module")
def checkpoint(folder) -> Path:
    """A small scene model fitted to the tiny dataset for 300 steps on the
    CPU, by the real commands."""
    data = folder / "tiny"
    result = run_cli("data", "generate", "--config", TINY, "--out", data)
    assert result.returncode == 0, result.stderr
    small = write(folder / "scene-model.json", {**json.loads(SCENE_MODEL.read_text()), "name": "scene-model-small", "model": {"d_model": 64, "layers": 2, "heads": 4, "feedforward": 128}})
    config = json.loads(TINY_FIT.read_text())
    config.update(scene_model=str(small), device="cpu", steps=300, fit={"structure_loss_at_most": 1000.0})
    config["optimiser"] = {**config["optimiser"], "learning_rate": 0.002, "warmup_steps": 10}
    result = run_cli("train", "--config", write(folder / "train.json", config), "--data", data, "--records", folder / "train-records", "--checkpoints", folder / "checkpoints")
    assert result.returncode == 0, result.stdout + result.stderr
    (made,) = (folder / "checkpoints").iterdir()
    return made


@pytest.fixture(scope="module")
def run(folder, checkpoint) -> dict:
    """One real run of the command."""
    config_path = write(folder / "inference.json", SMALL_CONFIG)
    records = folder / "records"
    result = run_cli("measure", "inference", "--checkpoint", checkpoint, "--config", config_path, "--records", records)
    assert result.returncode == 0, result.stdout + result.stderr
    (saved,) = (records / "measurements" / "inference").glob("*.json")
    return {"result": result, "records": records, "path": saved, "record": json.loads(saved.read_text()), "config_path": config_path}


@pytest.fixture(scope="module")
def record(run) -> dict:
    return run["record"]


# --- the record --------------------------------------------------------------------------


def test_the_record_identifies_itself_the_checkpoint_and_the_states(record, checkpoint):
    assert record["kind"] == "inference-measurement"
    assert record["schema_version"] == 1
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", record["created_at"])
    assert record["rendering_mode"] == "D, Neural Scene"
    assert record["config"] == SMALL_CONFIG

    manifest_data = (checkpoint / "manifest.json").read_bytes()
    manifest = json.loads(manifest_data)
    assert record["checkpoint"]["run"] == manifest["run"] == checkpoint.name
    assert record["checkpoint"]["sha256"] == manifest["checkpoint"]["sha256"] == sha256((checkpoint / "checkpoint.pt").read_bytes())
    assert record["checkpoint"]["manifest_sha256"] == sha256(manifest_data)
    assert record["checkpoint"]["parameters"] == manifest["scene_model"]["parameters"]
    assert record["checkpoint"]["architecture"] == manifest["scene_model"]["architecture"]

    assert record["states"]["configuration"] == {"file": "configs/data/tiny-v1.json", "name": "tiny", "version": 1, "sha256": sha256(TINY.read_bytes())}
    assert record["states"]["sessions"] == 4
    assert record["states"]["states"] == STATES
    assert record["states"]["viewports"] == [[960.0, 540.0], [1120.0, 630.0]]
    # The states are the ones this checkpoint was fitted on, and the record says so.
    assert record["states"]["fitted_on_these_states"] is True


def test_the_measurement_is_tied_to_a_saved_doctor_record(run, record):
    doctor_path = run["records"] / record["doctor"]["record"]
    assert sha256(doctor_path.read_bytes()) == record["doctor"]["sha256"]
    doctor_record = json.loads(doctor_path.read_text())
    assert doctor_record["kind"] == "doctor-report"
    assert doctor_record["environment_id"] == record["doctor"]["environment_id"]


def test_every_frame_is_a_whole_frame_through_the_scene_session_on_the_cpu(record):
    measured = record["measured"]
    assert measured["device"] == "cpu"
    assert measured["dtype"] == "float32"
    assert measured["torch_threads"] >= 1
    # Neither the reference layout engine nor the design source's module.
    assert measured["generator_modules_loaded"] == []
    frames = measured["frames"]
    assert frames["asked"] == STATES * (1 + SMALL_CONFIG["passes"])
    assert frames["valid"] + frames["invalid"] == frames["asked"]
    assert frames["not_asked"] == 0 and measured["not_asked_seconds"] is None
    assert frames["valid"] > 0
    # A frame's definition says what the clock covers.
    for part in ("bound elements", "model inputs", "forward pass", "projected", "validated", "runtime renderer", "first_time", "again"):
        assert part in record["definitions"]["frame"]
    assert measured["load_seconds"] > 0
    assert measured["first_frame"]["seconds"] > 0


def test_a_states_first_frame_and_its_frames_again_are_summarised_apart(record):
    """Every state once, then again in each pass. The process's very first
    frame is given on its own and is in neither summary."""
    measured = record["measured"]
    first_time, again = measured["frame_seconds"]["first_time"], measured["frame_seconds"]["again"]
    refused = measured["refused_seconds"]
    counted = first_time["frames"] + again["frames"] + int(measured["first_frame"]["valid"])
    assert counted == measured["frames"]["valid"]
    assert first_time["frames"] <= STATES - 1
    assert again["frames"] <= STATES * SMALL_CONFIG["passes"]
    if measured["frames"]["invalid"]:
        assert len(refused["samples"]) == measured["frames"]["invalid"]
    else:
        assert refused is None
    for summary in (first_time, again):
        samples = summary["samples"]
        assert len(samples) == summary["frames"]
        assert all(seconds > 0 for seconds in samples)
        assert summary["median"] == pytest.approx(statistics.median(samples))
        assert summary["mean"] == pytest.approx(statistics.fmean(samples))
        assert (summary["min"], summary["max"]) == (min(samples), max(samples))
        assert summary["min"] <= summary["median"] <= summary["p90"] <= summary["max"]
    assert measured["frames_per_second_again"] == pytest.approx(1 / again["median"])
    by_viewport = measured["frame_seconds_again_by_viewport"]
    assert set(by_viewport) == {"960 by 540", "1120 by 630"}
    assert sum(entry["frames"] for entry in by_viewport.values()) == again["frames"]
    # Texts are shaped when a state is first drawn and kept after that.
    assert measured["texts_shaped"]["first_time"] > 0
    assert measured["texts_shaped"]["again"] == 0


def test_invalid_scenes_and_projected_values_are_counted_apart(record):
    scenes = record["measured"]["scenes"]
    frames = record["measured"]["frames"]
    assert scenes["scenes"] == frames["asked"]
    assert scenes["invalid"] == frames["invalid"]
    assert scenes["valid"] == frames["valid"]
    assert scenes["values_projected"] > 0
    assert scenes["scenes_with_projected_values"] <= scenes["scenes"]
    assert 0 <= scenes["valid_as_written"] <= scenes["valid"]
    assert scenes["not_asked"] == 0
    assert sum(scenes["invalid_by_code"].values()) >= scenes["invalid"]


def test_the_phases_are_timed_in_passes_of_their_own(record):
    phases = record["phases"]
    assert phases["passes"] == SMALL_CONFIG["phase_passes"]
    assert tuple(phases["seconds"]) == PHASES
    for name in PHASES:
        assert phases["seconds"][name]["median"] > 0
        assert phases["seconds"][name]["frames"] > 0
    # Only a valid scene is drawn.
    assert phases["seconds"]["draw"]["frames"] <= phases["seconds"]["validate"]["frames"] == STATES * SMALL_CONFIG["phase_passes"]
    assert "never part of the frame time" in record["definitions"]["phases"]
    # The phases wrote the scenes the frames wrote: they time the same work.
    assert phases["scenes_are_the_frames"] is True


def test_a_phase_is_a_part_of_a_frame_and_nothing_else_is_on_its_clock(record):
    """The phases are the work of one frame, timed apart. So no phase takes as
    long as a whole frame for a state drawn before, and together they take
    about what such a frame takes. A check or a second frame timed inside a
    phase by mistake breaks both. Medians of this run's own samples; nothing
    is said about how fast the machine is."""
    again = record["measured"]["frame_seconds"]["again"]["median"]
    seconds = record["phases"]["seconds"]
    for name in PHASES:
        assert seconds[name]["median"] < again, name
    together = sum(seconds[name]["median"] for name in PHASES)
    assert 0.5 * again < together < 1.5 * again
    # Reading, projecting and validating a scene is the small part of a frame.
    assert seconds["validate"]["median"] < seconds["draw"]["median"]
    assert seconds["validate"]["mean"] < seconds["draw"]["mean"]
    # The comparison of the phases' scenes with the frames' is a pass of its own.
    assert record["phases"]["scenes_compared"] == STATES
    assert "pass of its own" in record["definitions"]["phases"]


def test_the_distances_values_were_projected_by_are_in_the_record_by_kind(record):
    scenes = record["measured"]["scenes"]
    distances = scenes["projection_distances"]
    assert distances
    assert sum(entry["values"] for entry in distances) == scenes["values_projected"]
    units = {entry["kind"]: entry["unit"] for entry in distances}
    assert units["box"] == "viewport units"
    assert units["colour channel or opacity"] == "0 to 1"
    for entry in distances:
        assert set(entry) == {"kind", "unit", "values", "largest", "by_more_than_one_hundredth"}
        assert entry["largest"] > 0
        assert 0 <= entry["by_more_than_one_hundredth"] <= entry["values"]


def test_the_forward_pass_alone_is_timed_on_each_device_asked_for(record):
    rows = record["forward_pass_by_device"]
    assert [row["device"] for row in rows] == ["cpu", "mps"]
    for row in rows:
        assert row["ok"], row
        assert row["batch_size"] == 1
        assert row["warmup_passes"] == 5
        assert len(row["seconds"]["samples"]) == SMALL_CONFIG["forward_passes"] * STATES
        assert row["seconds"]["median"] > 0
    assert rows[1]["mps_fallback_enabled"] is False


def test_peak_memory_and_the_state_of_the_machine_are_recorded(record):
    memory = record["measured"]["memory"]
    assert memory["process_peak_footprint_bytes"] > memory["process_footprint_at_start_bytes"] > 0
    conditions = record["conditions"]
    assert set(conditions) == {"memory_available_bytes", "swap_used_bytes", "power_source", "low_power_mode"}
    assert conditions["memory_available_bytes"] > 0
    assert conditions["power_source"] in ("AC Power", "Battery Power")
    assert isinstance(conditions["low_power_mode"], bool)
    assert record["not_measured"]


def test_the_record_carries_nothing_that_identifies_the_person(run):
    text = run["path"].read_text()
    assert not re.search(rf"\b{re.escape(getpass.getuser())}\b", text)
    assert not re.search(rf"\b{re.escape(socket.gethostname())}\b", text)
    assert str(Path.home()) not in text
    assert "/private/" not in text and "/var/folders" not in text


def test_the_plain_output_reports_the_measurement_and_where_it_was_saved(run, record):
    stdout = run["result"].stdout
    for label in ("Core Ultra inference measurement", "D, Neural Scene", "Checkpoint", "Conditions", "Frame, again", "Frame, first time", "Phases", "Forward pass alone", "Peak memory", "Scenes", "Projected by", "box, in viewport units"):
        assert label in stdout, label
    assert f"{1000 * record['measured']['frame_seconds']['again']['median']:.2f} ms" in stdout
    assert f"{1000 * record['measured']['frame_seconds']['first_time']['median']:.2f} ms" in stdout
    assert str(run["path"]) in stdout
    assert sha256(run["path"].read_bytes()) in stdout
    assert record["doctor"]["sha256"] in stdout


# --- refusals ----------------------------------------------------------------------------


def test_json_output_is_the_saved_record(folder, checkpoint, tmp_path):
    config = write(tmp_path / "inference.json", {**SMALL_CONFIG, "passes": 1, "phase_passes": 0, "forward_devices": [], "forward_passes": 0})
    result = run_cli("measure", "inference", "--checkpoint", checkpoint, "--config", config, "--records", tmp_path / "records", "--json")
    assert result.returncode == 0, result.stderr
    (saved,) = (tmp_path / "records" / "measurements" / "inference").glob("*.json")
    assert json.loads(result.stdout) == json.loads(saved.read_text())
    printed = json.loads(result.stdout)
    assert printed["phases"] is None
    assert printed["forward_pass_by_device"] == []


def test_states_the_scene_model_cannot_be_asked_for_are_counted_and_do_not_stop_the_measurement(checkpoint, tmp_path):
    """A checkpoint whose scene model was built with another design condition
    than the dataset's: its manifest names another panel arrangement. No state
    can be put to it. The measurement says so, state by state, and gives no
    frame time."""
    other = tmp_path / "checkpoint"
    shutil.copytree(checkpoint, other)
    manifest = json.loads((other / "manifest.json").read_text())
    assert manifest["scene_model"]["input_vocabulary"]["factors"]["panel_arrangement"] == ["list-left"]
    manifest["scene_model"]["input_vocabulary"]["factors"]["panel_arrangement"] = ["list-right"]
    (other / "manifest.json").write_text(json.dumps(manifest))
    config = write(tmp_path / "inference.json", {**SMALL_CONFIG, "passes": 1, "forward_devices": ["cpu"], "forward_passes": 1})
    result = run_cli("measure", "inference", "--checkpoint", other, "--config", config, "--records", tmp_path / "records", "--json")
    assert result.returncode == 0, result.stderr
    record = json.loads(result.stdout)

    measured = record["measured"]
    assert measured["frames"] == {"asked": 2 * STATES, "valid": 0, "invalid": 0, "not_asked": 2 * STATES}
    assert measured["scenes"]["scenes"] == 0
    assert measured["scenes"]["not_asked"] == 2 * STATES
    assert measured["frame_seconds"] == {"first_time": None, "again": None}
    assert len(measured["not_asked_seconds"]["samples"]) == 2 * STATES
    assert all(entry["frames"] == 0 for entry in record["phases"]["seconds"].values())
    assert record["phases"]["scenes_compared"] == 0
    (row,) = record["forward_pass_by_device"]
    assert row["ok"] is False and "no state" in row["error"]["message"]

    text = run_cli("measure", "inference", "--checkpoint", other, "--config", config, "--records", tmp_path / "again")
    assert text.returncode == 0, text.stderr
    assert f"{2 * STATES} not asked" in text.stdout
    assert "no scene was valid" in text.stdout


def test_a_checkpoint_that_is_not_the_one_its_manifest_names_is_refused_before_anything_runs(checkpoint, tmp_path, run):
    copied = tmp_path / "checkpoint"
    shutil.copytree(checkpoint, copied)
    weights = bytearray((copied / "checkpoint.pt").read_bytes())
    weights[len(weights) // 2] ^= 1
    (copied / "checkpoint.pt").write_bytes(weights)
    result = run_cli("measure", "inference", "--checkpoint", copied, "--config", run["config_path"], "--records", tmp_path / "records")
    assert result.returncode == 2
    assert "SHA-256" in result.stderr
    assert "Traceback" not in result.stderr
    assert not (tmp_path / "records").exists()

    result = run_cli("measure", "inference", "--checkpoint", tmp_path / "absent", "--config", run["config_path"], "--records", tmp_path / "records")
    assert result.returncode == 2
    assert "Traceback" not in result.stderr
    assert not (tmp_path / "records").exists()


@pytest.mark.parametrize(
    "change, said",
    [
        ({"passes": 0}, "passes"),
        ({"phase_passes": -1}, "phase_passes"),
        ({"scale": 0}, "scale"),
        ({"dataset": "configs/data/absent.json"}, "dataset"),
        ({"dataset": str(TINY)}, "dataset"),
        ({"dataset": "../" + REPO_ROOT.name + "/configs/data/tiny-v1.json"}, "dataset"),
        ({"forward_devices": ["cuda"]}, "forward_devices"),
        ({"extra": 1}, "extra"),
    ],
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_an_unusable_configuration_is_refused_before_anything_runs(checkpoint, tmp_path, change, said):
    config = write(tmp_path / "bad.json", {**SMALL_CONFIG, **change})
    result = run_cli("measure", "inference", "--checkpoint", checkpoint, "--config", config, "--records", tmp_path / "records")
    assert result.returncode == 2, result.stdout
    assert said in result.stderr
    assert "Traceback" not in result.stderr
    assert not (tmp_path / "records").exists()


def test_a_measurement_is_refused_while_another_is_running(checkpoint, run, tmp_path):
    # Stands in for a running case: only its command line matters to the check.
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)", "core_ultra.step_case"])
    try:
        result = run_cli("measure", "inference", "--checkpoint", checkpoint, "--config", run["config_path"], "--records", tmp_path / "records")
    finally:
        other.kill()
        other.wait()
    assert result.returncode == 1
    assert "another measurement is running" in result.stderr
    assert str(other.pid) in result.stderr
    assert not (tmp_path / "records").exists()


def test_a_running_inference_measurement_stops_the_other_measurements():
    from core_ultra import step_measurement

    for arguments in (["core_ultra.inference_case"], ["core-ultra", "measure", "inference"]):
        other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)", *arguments])
        try:
            assert other.pid in step_measurement.other_measurements()
        finally:
            other.kill()
            other.wait()


def test_records_are_never_overwritten(run, record, tmp_path):
    from core_ultra import inference_measurement

    doctor_report = json.loads((run["records"] / record["doctor"]["record"]).read_text())
    inference_measurement.save(record, doctor_report, tmp_path)
    with pytest.raises(FileExistsError):
        inference_measurement.save(record, doctor_report, tmp_path)


# --- the committed measurement of issue #16 ----------------------------------------------

COMMITTED = MEASUREMENTS / "20261129T214211Z-inference-v1-6b5d299af418.json"
FITTED_CHECKPOINT = REPO_ROOT / "artifacts" / "checkpoints" / "20261129T043403Z-tiny-fit-v1-6b5d299af418" / "manifest.json"


def committed() -> dict:
    return json.loads(COMMITTED.read_text())


def test_the_committed_measurement_is_of_the_committed_configuration_and_the_tiny_set_fit():
    record = committed()
    assert record["kind"] == "inference-measurement"
    assert record["rendering_mode"] == "D, Neural Scene"
    assert record["config"] == json.loads(COMMITTED_CONFIG.read_text())
    manifest_data = FITTED_CHECKPOINT.read_bytes()
    manifest = json.loads(manifest_data)
    assert record["checkpoint"]["run"] == manifest["run"]
    assert record["checkpoint"]["sha256"] == manifest["checkpoint"]["sha256"]
    assert record["checkpoint"]["manifest_sha256"] == sha256(manifest_data)
    assert record["checkpoint"]["parameters"] == 10_839_250
    assert record["states"]["configuration"]["sha256"] == sha256(TINY.read_bytes())
    assert record["states"]["states"] == STATES
    assert record["states"]["fitted_on_these_states"] is True


def test_the_committed_measurement_is_tied_to_a_committed_doctor_record():
    record = committed()
    doctor_path = REPO_ROOT / "records" / record["doctor"]["record"]
    assert sha256(doctor_path.read_bytes()) == record["doctor"]["sha256"]
    assert json.loads(doctor_path.read_text())["environment_id"] == record["doctor"]["environment_id"]


def test_the_committed_measurement_was_taken_on_ac_power_with_every_scene_valid_and_the_teacher_not_loaded():
    record = committed()
    assert record["conditions"]["power_source"] == "AC Power"
    assert record["conditions"]["low_power_mode"] is False
    measured = record["measured"]
    assert measured["device"] == "cpu"
    # Neither the reference layout engine nor the design source's module.
    assert measured["generator_modules_loaded"] == []
    assert measured["frames"] == {"asked": 492, "valid": 492, "invalid": 0, "not_asked": 0}
    assert measured["scenes"]["invalid"] == 0
    # Not one scene was valid as the model wrote it: every one had values projected.
    assert measured["scenes"]["valid_as_written"] == 0
    assert measured["scenes"]["scenes_with_projected_values"] == 492
    assert measured["scenes"]["not_asked"] == 0
    assert record["phases"]["scenes_are_the_frames"] is True
    assert record["phases"]["scenes_compared"] == STATES
    # No phase's clock holds anything but the phase: validating is the small part of a frame.
    validate, again = record["phases"]["seconds"]["validate"], measured["frame_seconds"]["again"]
    assert validate["max"] < again["median"] and validate["mean"] < 2 * validate["median"]
    # How far values were projected, each kind in its own unit. Six passes over the first sheet's 82 states.
    distances = {entry["kind"]: entry for entry in measured["scenes"]["projection_distances"]}
    assert (distances["box"]["unit"], distances["box"]["values"], distances["box"]["by_more_than_one_hundredth"]) == ("viewport units", 6 * 487, 6 * 422)
    assert round(distances["box"]["largest"], 3) == 0.377
    assert (distances["colour channel or opacity"]["values"], distances["colour channel or opacity"]["by_more_than_one_hundredth"]) == (6 * 4681, 0)
    assert distances["border width, corner radius or elevation"]["values"] == 6 * 1265
    assert "type weight" not in distances
    assert measured["frame_seconds"]["again"]["frames"] == 410
    assert measured["frame_seconds"]["first_time"]["frames"] == 81
    assert [row["device"] for row in record["forward_pass_by_device"]] == ["cpu", "mps"]
    assert all(row["ok"] and not row["mps_fallback_enabled"] for row in record["forward_pass_by_device"])
