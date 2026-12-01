"""Command-line tests for resuming `train` and for its compute caps (test seam 2).

`data generate` and `train` are run for real, on the CPU, at a scene model
small enough to finish in seconds. A run is interrupted the way a real one
is: its process is killed while it trains. The tests assert on what the
commands wrote.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TINY = REPO_ROOT / "configs" / "data" / "tiny-v1.json"
TINY_FIT = REPO_ROOT / "configs" / "train" / "tiny-fit-v1.json"
SCENE_MODEL = REPO_ROOT / "configs" / "scene-model" / "v1.json"
SMALL = {"d_model": 64, "layers": 2, "heads": 4, "feedforward": 128}
STEPS = 600
EVERY = 50


def command(*args: str | Path) -> list[str]:
    return [sys.executable, "-m", "core_ultra", *map(str, args)]


def run_cli(*args: str | Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command(*args), capture_output=True, text=True, cwd=REPO_ROOT, timeout=900)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write(path: Path, value: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    return path


@pytest.fixture(scope="module")
def folder(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("train-resume")


@pytest.fixture(scope="module")
def dataset(folder) -> Path:
    out = folder / "tiny"
    result = run_cli("data", "generate", "--config", TINY, "--out", out)
    assert result.returncode == 0, result.stderr
    return out


@pytest.fixture(scope="module")
def small_model(folder) -> Path:
    return write(folder / "scene-model.json", {**json.loads(SCENE_MODEL.read_text()), "name": "scene-model-small", "model": SMALL})


def configuration(small_model: Path, **changes) -> dict:
    """The committed tiny-fit configuration at the small size, on the CPU,
    with half its records a step so that the order records are drawn in is
    part of what a resumed run must carry."""
    config = json.loads(TINY_FIT.read_text())
    config.update(scene_model=str(small_model), device="cpu", steps=STEPS, batch_size=41, fit={"structure_loss_at_most": 100.0})
    config["optimiser"] = {**config["optimiser"], "learning_rate": 0.002, "warmup_steps": 10}
    config.update(changes)
    return config


def arguments(folder: Path, name: str, data: Path) -> list[str | Path]:
    return ["--config", folder / name / "config.json", "--data", data, "--records", folder / name / "records", "--checkpoints", folder / name / "checkpoints"]


def train(folder: Path, name: str, config: dict, data: Path, *more: str | Path) -> subprocess.CompletedProcess[str]:
    write(folder / name / "config.json", config)
    return run_cli("train", *arguments(folder, name, data), *more)


def read_run(folder: Path, name: str) -> dict:
    (record_path,) = (folder / name / "records" / "training").glob("*.json")
    record = json.loads(record_path.read_text())
    log_path = folder / name / "records" / record["loss_log"]["file"]
    return {
        "record": record,
        "log_data": log_path.read_bytes(),
        "log": [json.loads(line) for line in log_path.read_text().splitlines()],
        "checkpoint": folder / name / "checkpoints" / record["checkpoint"]["folder"],
    }


def train_and_kill(folder: Path, name: str, config: dict, data: Path) -> tuple[Path, dict]:
    """Start `train`, wait until it has saved a resume state, and kill it.
    Returns the run's checkpoint folder and the state's manifest as it was
    left."""
    write(folder / name / "config.json", config)
    process = subprocess.Popen(command("train", *arguments(folder, name, data)), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=REPO_ROOT)
    try:
        deadline = time.monotonic() + 300
        found: list[Path] = []
        while not found and time.monotonic() < deadline:
            assert process.poll() is None, "the run ended before it could be interrupted"
            found = list((folder / name / "checkpoints").glob("*/resume.json"))
            time.sleep(0.02)
        assert found, "no resume state was saved"
        os.kill(process.pid, signal.SIGKILL)
    finally:
        process.wait()
    return found[0].parent, json.loads(found[0].read_text())


@pytest.fixture(scope="module")
def whole_run(folder, dataset, small_model) -> dict:
    """The run nobody interrupted."""
    result = train(folder, "whole", configuration(small_model, resume_every=EVERY), dataset)
    assert result.returncode == 0, result.stdout + result.stderr
    return read_run(folder, "whole")


@pytest.fixture(scope="module")
def interrupted(folder, dataset, small_model) -> dict:
    """The same configuration, killed while it trained and then resumed."""
    config = configuration(small_model, resume_every=EVERY)
    checkpoint_folder, state = train_and_kill(folder, "interrupted", config, dataset)
    left = sorted(path.name for path in checkpoint_folder.iterdir())
    no_record = not list((folder / "interrupted" / "records" / "training").glob("*.json")) if (folder / "interrupted" / "records" / "training").exists() else True
    result = run_cli("train", *arguments(folder, "interrupted", dataset), "--resume", checkpoint_folder)
    return {"result": result, "state": state, "left": left, "no_record": no_record, "checkpoint_folder": checkpoint_folder}


def test_a_killed_run_leaves_a_resume_state_and_no_record(interrupted):
    state = interrupted["state"]
    assert state["kind"] == "training-resume-state"
    assert 0 < state["step"] < STEPS and state["step"] % EVERY == 0
    assert state["state"]["file"] in interrupted["left"]
    assert "checkpoint.pt" not in interrupted["left"] and "manifest.json" not in interrupted["left"]
    assert interrupted["no_record"]


def test_an_interrupted_run_resumes_from_its_checkpoint_and_finishes(folder, interrupted):
    result = interrupted["result"]
    assert result.returncode == 0, result.stdout + result.stderr
    run = read_run(folder, "interrupted")
    assert run["checkpoint"] == interrupted["checkpoint_folder"]
    assert [line["step"] for line in run["log"]] == list(range(1, STEPS + 1))
    record = run["record"]
    assert record["completed"] is True and record["steps_taken"] == STEPS
    (resumed,) = record["resumed"]
    assert resumed["from_step"] == interrupted["state"]["step"]
    assert record["started_from"] == "new weights"
    assert sha256((run["checkpoint"] / "checkpoint.pt").read_bytes()) == record["checkpoint"]["sha256"]


def test_a_resumed_run_takes_the_steps_the_uninterrupted_run_takes(folder, interrupted, whole_run):
    """The model, the optimiser and the order the records are drawn in are
    all carried: on the CPU the loss log is the same, line for line."""
    assert interrupted["result"].returncode == 0
    run = read_run(folder, "interrupted")
    assert whole_run["record"]["resumed"] == []
    assert len(run["log"]) == len(whole_run["log"]) == STEPS
    for resumed, whole in zip(run["log"], whole_run["log"]):
        assert resumed == whole, f"step {whole['step']}"
    assert run["log_data"] == whole_run["log_data"]
    assert run["record"]["fit"]["structure_loss"] == whole_run["record"]["fit"]["structure_loss"]


def test_nothing_is_left_to_resume_once_a_run_has_finished(folder, dataset, interrupted, whole_run):
    assert interrupted["result"].returncode == 0
    for name, checkpoint in (("interrupted", interrupted["checkpoint_folder"]), ("whole", whole_run["checkpoint"])):
        assert sorted(path.name for path in checkpoint.iterdir()) == ["checkpoint.pt", "manifest.json"]
        again = run_cli("train", *arguments(folder, name, dataset), "--resume", checkpoint)
        assert again.returncode == 2
        assert "nothing to resume" in again.stderr


def test_a_run_without_resume_every_saves_no_state(folder, dataset, small_model):
    write(folder / "plain" / "config.json", configuration(small_model, steps=3000))
    process = subprocess.Popen(command("train", *arguments(folder, "plain", dataset)), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=REPO_ROOT)
    try:
        time.sleep(8)
        assert process.poll() is None, "the run ended before it could be looked at"
        assert not list((folder / "plain").glob("checkpoints/*/resume*"))
    finally:
        process.kill()
        process.wait()


@pytest.fixture(scope="module")
def stopped(folder, dataset, small_model) -> Path:
    """A killed run that nothing has resumed: what the refusals are asked of."""
    checkpoint_folder, _ = train_and_kill(folder, "stopped", configuration(small_model, resume_every=EVERY, steps=3000), dataset)
    return checkpoint_folder


def test_resume_continues_the_same_run_and_no_other(folder, dataset, small_model, stopped):
    """A run is resumed under its own configuration and dataset. Any other is
    refused, so a state can never carry weights into another run."""
    for name, changes, said in (
        ("other-seed", {"seed": 16}, "another training configuration"),
        ("other-steps", {"steps": 4000}, "another training configuration"),
    ):
        write(folder / name / "config.json", configuration(small_model, resume_every=EVERY, **{"steps": 3000} | changes))
        result = run_cli("train", "--config", folder / name / "config.json", "--data", dataset, "--records", folder / "stopped" / "records", "--resume", stopped)
        assert result.returncode == 2, name
        assert said in result.stderr, result.stderr
    assert list(stopped.glob("resume.json")), "a refused resume must leave the state as it was"


def test_a_resume_state_that_is_not_its_manifests_is_refused(folder, dataset, small_model, stopped, tmp_path):
    import shutil

    copy = tmp_path / stopped.name
    shutil.copytree(stopped, copy)
    state = json.loads((copy / "resume.json").read_text())
    with open(copy / state["state"]["file"], "r+b") as handle:
        handle.seek(-1, os.SEEK_END)
        last = handle.read(1)
        handle.seek(-1, os.SEEK_END)
        handle.write(bytes([last[0] ^ 1]))
    result = run_cli("train", *arguments(folder, "stopped", dataset)[:6], "--resume", copy)
    assert result.returncode == 2
    assert "is not the file its manifest names" in result.stderr


def test_resume_is_refused_where_there_is_no_state(folder, dataset, tmp_path):
    result = run_cli("train", *arguments(folder, "stopped", dataset)[:6], "--resume", tmp_path / "no-such-run")
    assert result.returncode == 2
    assert "nothing to resume" in result.stderr


@pytest.mark.parametrize(
    ("changes", "said"),
    [
        ({"resume_every": 0}, "resume_every is not a whole number above zero"),
        ({"resume_every": 2.5}, "resume_every is not a whole number above zero"),
    ],
)
def test_an_unusable_resume_setting_is_refused(folder, dataset, small_model, changes, said):
    result = train(folder, "unusable", configuration(small_model, **changes), dataset)
    assert result.returncode == 2
    assert said in result.stderr


def test_a_resumed_run_counts_the_time_it_had_already_taken(folder, interrupted):
    record = read_run(folder, "interrupted")["record"]
    assert record["timing"]["elapsed_seconds"] > interrupted["state"]["elapsed_seconds"] > 0
    assert len(read_run(folder, "interrupted")["log"]) == record["loss_log"]["lines"] == STEPS


# --- compute caps ------------------------------------------------------------------------

CAP_SECONDS = 2.0


@pytest.fixture(scope="module")
def capped(folder, dataset, small_model) -> dict:
    """A run whose steps would take minutes, capped at two seconds."""
    result = train(folder, "capped", configuration(small_model, steps=100_000, resume_every=EVERY, caps={"elapsed_seconds": CAP_SECONDS}), dataset)
    return {"result": result, **read_run(folder, "capped")}


def test_a_run_stops_at_the_cap_its_configuration_sets(capped):
    record = capped["record"]
    assert capped["result"].returncode == 1
    assert "stopped at a cap" in capped["result"].stderr
    assert record["completed"] is False
    assert record["caps"]["set"] == {"elapsed_seconds": CAP_SECONDS}
    stopped = record["stopped"]
    assert stopped["by"] == "caps.elapsed_seconds" and stopped["cap"] == CAP_SECONDS
    assert 0 < record["steps_taken"] == stopped["after_step"] < record["steps"] == 100_000
    assert stopped["steps_not_taken"] == 100_000 - record["steps_taken"]
    # At the cap and not far past it: one step of this model takes milliseconds.
    assert CAP_SECONDS <= stopped["reached"] <= record["timing"]["elapsed_seconds"] < CAP_SECONDS + 1.0


def test_a_capped_run_keeps_what_it_had(capped):
    """The loss log has the steps that were taken and the checkpoint is the
    weights after the last of them, saved and read back like any other."""
    from core_ultra import training

    record = capped["record"]
    assert [line["step"] for line in capped["log"]] == list(range(1, record["steps_taken"] + 1))
    assert sha256(capped["log_data"]) == record["loss_log"]["sha256"]
    _, manifest = training.load_checkpoint(capped["checkpoint"])
    assert manifest["training"]["steps"] == record["steps_taken"]
    assert manifest["training"]["steps_configured"] == 100_000
    assert manifest["training"]["completed"] is False
    assert record["fit"]["structure_loss"] < capped["log"][0]["structure_loss"]


def test_a_run_that_stopped_at_its_cap_is_over(folder, dataset, capped):
    """Resuming it would take it past what was agreed."""
    assert sorted(path.name for path in capped["checkpoint"].iterdir()) == ["checkpoint.pt", "manifest.json"]
    again = run_cli("train", *arguments(folder, "capped", dataset), "--resume", capped["checkpoint"])
    assert again.returncode == 2
    assert "nothing to resume" in again.stderr


def test_a_memory_cap_stops_a_run_too(folder, dataset, small_model):
    result = train(folder, "memory", configuration(small_model, caps={"process_footprint_bytes": 1024}), dataset)
    assert result.returncode == 1, result.stdout + result.stderr
    record = read_run(folder, "memory")["record"]
    assert record["stopped"]["by"] == "caps.process_footprint_bytes"
    assert record["stopped"]["reached"] > 1024
    assert record["steps_taken"] == 1


def test_a_run_under_its_caps_finishes(folder, dataset, small_model):
    result = train(folder, "roomy", configuration(small_model, steps=20, caps={"elapsed_seconds": 600, "process_footprint_bytes": 64 * 2**30}), dataset)
    assert result.returncode == 0, result.stdout + result.stderr
    record = read_run(folder, "roomy")["record"]
    assert record["completed"] is True and record["stopped"] is None and record["steps_taken"] == 20
    assert record["caps"]["set"] == {"elapsed_seconds": 600, "process_footprint_bytes": 64 * 2**30}


def test_a_run_without_caps_says_so(whole_run):
    assert whole_run["record"]["caps"]["set"] is None and whole_run["record"]["stopped"] is None


@pytest.mark.parametrize(
    ("caps", "said"),
    [
        ({}, "caps does not hold one or more of: elapsed_seconds, process_footprint_bytes"),
        ({"steps": 10}, "caps does not hold one or more of"),
        ({"elapsed_seconds": 0}, "caps.elapsed_seconds is not a number above zero"),
        ({"elapsed_seconds": "600"}, "caps.elapsed_seconds is not a number above zero"),
        ({"process_footprint_bytes": 1.5}, "caps.process_footprint_bytes is not a whole number above zero"),
    ],
)
def test_unusable_caps_are_refused(folder, dataset, small_model, caps, said):
    result = train(folder, "unusable-caps", configuration(small_model, caps=caps), dataset)
    assert result.returncode == 2
    assert said in result.stderr
