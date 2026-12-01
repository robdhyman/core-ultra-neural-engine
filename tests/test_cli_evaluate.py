"""Command-line tests for `evaluate` (test seam 2).

The command is run for real on a tiny configuration: a small dataset with
split rules is generated, a small scene model is trained for a few seconds on
the CPU on a dataset of the layout families those rules leave to train on, and
`evaluate` measures that checkpoint on the held-out layout family. The tests
assert on the rows of the record the command saved and on what it printed.

No test says how good the scene model is: the one comparison is that the
trained weights give a lower structure loss than the random ones of the
ablation, which is what the ablation is for. What each row should hold (which
records, how many) is worked out here from the dataset's own files.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PILOT = REPO_ROOT / "configs" / "data" / "pilot-v2.json"
TINY_FIT = REPO_ROOT / "configs" / "train" / "tiny-fit-v1.json"
SCENE_MODEL = REPO_ROOT / "configs" / "scene-model" / "v1.json"
COMMITTED_CONFIG = REPO_ROOT / "configs" / "evaluate" / "v1.json"
SMALL_RULES = "tests/fixtures/split-rules-small.json"
FAMILIES = ("top-bar-list-left", "top-bar-list-right", "left-rail-list-top", "bottom-bar-list-right")
HELD_OUT_FAMILY = "top-bar-list-right"
SPLIT = "held-out-families"
DIMENSIONS = ("layout family", "visual preset", "density", "content length", "state")
METRICS = ("validity", "fidelity", "structure", "text", "hit_targets", "alignment", "repetition", "latency")
SMALL_CONFIG = {
    "kind": "evaluation-config",
    "name": "evaluate-small",
    "version": 0,
    "ablation": {"seed": 5},
    "fidelity": {"levels_apart": 16},
    "relations": {"tolerance": 0.01},
    "worst_listed": 3,
}


def run_cli(*args: str | Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "core_ultra", *map(str, args)], capture_output=True, text=True, cwd=REPO_ROOT, timeout=900)


def write(path: Path, value: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    return path


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dataset_config(**changes) -> dict:
    """Four layout families in two visual presets and four short scenarios,
    as the tests of the split rules generate them."""
    pilot = json.loads(PILOT.read_text())
    return {
        **pilot,
        "name": "small-eval",
        "version": 1,
        "note": "A small dataset for the tests of `evaluate`.",
        "seed": 11,
        "layout_families": list(FAMILIES),
        "visual_presets": ["calm-blue", "warm-paper"],
        "viewports": [[1120, 630], [1280, 720], [1440, 900]],
        "sessions_per_scenario": 8,
        "scenarios": {
            "one-document": ["create"],
            "a-note": ["create", "open", "edit"],
            "nothing-found": ["create", "filter-none"],
            "two-sorted": ["create", "create", "sort"],
        },
        "stress_tests": [],
        **changes,
    }


@pytest.fixture(scope="module")
def folder(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("evaluate")


@pytest.fixture(scope="module")
def data(folder) -> Path:
    """The dataset with splits: one layout family and one pair held out."""
    out = folder / "small-eval"
    result = run_cli("data", "generate", "--config", write(folder / "small-eval.json", dataset_config(splits=SMALL_RULES)), "--out", out)
    assert result.returncode == 0, result.stderr
    return out


@pytest.fixture(scope="module")
def trained_on(folder) -> Path:
    """A dataset without splits of the three layout families that are not
    held out whole: what the checkpoint is fitted to."""
    out = folder / "small-train"
    families = [name for name in FAMILIES if name != HELD_OUT_FAMILY]
    result = run_cli("data", "generate", "--config", write(folder / "small-train.json", dataset_config(name="small-train", layout_families=families)), "--out", out)
    assert result.returncode == 0, result.stderr
    return out


@pytest.fixture(scope="module")
def checkpoint(folder, trained_on) -> Path:
    """A small scene model fitted for 300 steps on the CPU, by the real command."""
    small = write(folder / "scene-model.json", {**json.loads(SCENE_MODEL.read_text()), "name": "scene-model-small", "model": {"d_model": 64, "layers": 2, "heads": 4, "feedforward": 128}})
    config = json.loads(TINY_FIT.read_text())
    config.update(scene_model=str(small), dataset=str(folder / "small-train.json"), device="cpu", steps=300, batch_size=64, fit={"structure_loss_at_most": 1000.0})
    config["optimiser"] = {**config["optimiser"], "learning_rate": 0.002, "warmup_steps": 10}
    result = run_cli("train", "--config", write(folder / "train.json", config), "--data", trained_on, "--records", folder / "train-records", "--checkpoints", folder / "checkpoints")
    assert result.returncode == 0, result.stdout + result.stderr
    (made,) = (folder / "checkpoints").iterdir()
    return made


@pytest.fixture(scope="module")
def config_path(folder) -> Path:
    return write(folder / "evaluate.json", SMALL_CONFIG)


@pytest.fixture(scope="module")
def run(folder, data, checkpoint, config_path) -> dict:
    """One real run of the command on the held-out layout family."""
    records = folder / "records"
    result = run_cli("evaluate", "--checkpoint", checkpoint, "--data", data, "--split", SPLIT, "--config", config_path, "--records", records)
    assert result.returncode == 0, result.stdout + result.stderr
    (saved,) = (records / "evaluations").glob("*.json")
    return {"result": result, "records": records, "path": saved, "record": json.loads(saved.read_text())}


@pytest.fixture(scope="module")
def record(run) -> dict:
    return run["record"]


@pytest.fixture(scope="module")
def held(data) -> list[dict]:
    """The split's records as the dataset's own files give them: each
    manifest entry with its record."""
    manifest = json.loads((data / "manifest.json").read_text())
    return [{"entry": entry, "record": json.loads((data / entry["file"]).read_text())} for entry in manifest["records"] if entry["split"] == SPLIT]


def rows_of(record: dict, dimension: str) -> dict[str, dict]:
    return {row["value"]: row for row in record["rows"] if row["dimension"] == dimension}


# --- what the record is tied to ------------------------------------------------------------


def test_the_record_is_a_synthetic_domain_result_of_d_neural_scene(record):
    assert record["kind"] == "evaluation"
    assert record["schema_version"] == 1
    assert record["label"] == "synthetic-domain result"
    assert record["rendering_mode"] == "D, Neural Scene"
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", record["created_at"])
    assert record["config"] == SMALL_CONFIG


def test_every_number_is_tied_to_hardware_checkpoint_split_and_seeds(run, record, checkpoint, data):
    tied = record["tied_to"]
    doctor_path = run["records"] / record["doctor"]["record"]
    doctor = json.loads(doctor_path.read_text())
    assert tied["hardware"]["environment_id"] == doctor["environment_id"] == record["doctor"]["environment_id"]
    assert record["doctor"]["sha256"] == sha256(doctor_path.read_bytes())
    assert tied["hardware"]["device"] == "cpu"

    manifest = json.loads((checkpoint / "manifest.json").read_text())
    assert tied["checkpoint"] == {"run": manifest["run"], "sha256": sha256((checkpoint / "checkpoint.pt").read_bytes())}
    assert record["checkpoint"]["manifest_sha256"] == sha256((checkpoint / "manifest.json").read_bytes())

    dataset = json.loads((data / "manifest.json").read_text())
    assert tied["dataset"] == {"name": "small-eval", "version": 1, "manifest_sha256": sha256((data / "manifest.json").read_bytes())}
    assert tied["split"] == SPLIT == record["dataset"]["split"]
    assert tied["seeds"] == {"training": manifest["training"]["seed"], "ablation": 5, "dataset": dataset["seed"]}
    assert record["dataset"]["split_rules"]["file"] == SMALL_RULES
    assert record["dataset"]["opened_to_measure_a_result"] is True


def test_the_record_says_it_cannot_tell_that_another_datasets_checkpoint_never_saw_these_designs(record):
    assert record["dataset"]["held_out"] == "not known"
    assert "fitted to another dataset, small-train version 1" in record["dataset"]["held_out_because"]


def test_no_metric_is_judged_by_the_scene_model(record):
    judged = record["judged_by"]
    assert "kernel" in judged["application_states"]
    assert "adapter" in judged["bound_elements"]
    assert "runtime renderer" in judged["true_scenes"]
    assert judged["the_scene_models_own_confidence"] == "not read"
    assert set(record["definitions"]) == {"row", *METRICS, "ablation"}


def test_the_record_carries_nothing_that_identifies_the_person(run):
    import getpass
    import socket

    text = run["path"].read_text()
    assert not re.search(rf"\b{re.escape(getpass.getuser())}\b", text)
    assert not re.search(rf"\b{re.escape(socket.gethostname())}\b", text)
    assert str(Path.home()) not in text
    assert "/private/" not in text and "/var/folders" not in text


# --- the rows --------------------------------------------------------------------------------


def test_the_first_row_is_every_record_of_the_split(record, held):
    first = record["rows"][0]
    assert (first["dimension"], first["value"]) == ("all", "all")
    assert first["records"] == len(held) == record["dataset"]["records"] == 62
    assert {item["entry"]["layout_family"] for item in held} == {HELD_OUT_FAMILY}


def test_every_dimension_has_a_row_for_each_value_the_split_holds(record, held):
    expected = {dimension: Counter() for dimension in DIMENSIONS}
    for item in held:
        entry, stored = item["entry"], item["record"]
        expected["layout family"][entry["layout_family"]] += 1
        expected["visual preset"][entry["visual_preset"]] += 1
        expected["density"][stored["inputs"]["design_condition"]["density"]] += 1
        expected["content length"][stored["diagnostics"]["scenario"]["content_length"]] += 1
        # A record is under every element state it shows.
        for state in {element["state"] for element in stored["application"]["bound_elements"]}:
            expected["state"][state] += 1
    assert record["dimensions"] == list(DIMENSIONS)
    assert [row["dimension"] for row in record["rows"][1:]] == [dimension for dimension in DIMENSIONS for _ in expected[dimension]]
    for dimension in DIMENSIONS:
        assert {value: row["records"] for value, row in rows_of(record, dimension).items()} == dict(expected[dimension]), dimension
    assert len(expected["visual preset"]) == 2 and len(expected["state"]) > 2 and len(expected["content length"]) > 1


def test_every_row_reports_every_metric(record):
    for row in record["rows"]:
        assert set(row) == {"dimension", "value", "records", *METRICS}, row["value"]
        validity = row["validity"]
        assert validity["asked"] == row["records"] == validity["valid"] + validity["invalid"] + validity["not_asked"]
        assert validity["valid_as_written"] <= validity["valid"]
        assert sum(validity["invalid_by_code"].values()) >= validity["invalid"]
        # Only a valid scene is drawn, so only a valid scene has a fidelity, a clipped text or a hit target.
        assert row["fidelity"]["scenes"] == validity["valid"]
        assert row["text"]["scenes_judged"] == row["hit_targets"]["scenes_judged"] == row["alignment"]["scenes_judged"] == validity["valid"]
        assert row["text"]["drawn_unchanged"] == row["text"]["texts_judged"] <= row["text"]["texts"]
        assert row["hit_targets"]["controls_agreeing"] <= row["hit_targets"]["controls"]
        assert row["structure"]["records"] == row["records"] - validity["not_asked"]
        assert set(row["structure"]["choices_right"]) == {"bound_parent", "slot_presence", "slot_type", "slot_parent"}
        assert row["structure"]["largest_box_error"] >= row["structure"]["errors"]["bound"]["box"]["x"]["mean"]
        assert row["latency"]["frames"] + row["latency"]["refused"]["frames"] in (validity["valid"] + validity["invalid"], validity["valid"] + validity["invalid"] - 1)


def test_the_texts_of_a_row_are_the_applications(record, held):
    texts = sum(1 for item in held for element in item["record"]["application"]["bound_elements"] if element["text"])
    assert record["rows"][0]["text"]["texts"] == texts


def test_the_rows_of_one_dimension_add_up_to_the_split(record):
    overall = record["rows"][0]
    for dimension in ("layout family", "visual preset", "density", "content length"):
        rows = rows_of(record, dimension).values()
        for name in ("asked", "valid", "valid_as_written", "invalid", "not_asked", "values_projected"):
            assert sum(row["validity"][name] for row in rows) == overall["validity"][name], (dimension, name)
        assert sum(row["text"]["texts"] for row in rows) == overall["text"]["texts"]
        assert sum(row["alignment"].get("sets", 0) for row in rows) == overall["alignment"].get("sets", 0)


def test_a_fidelity_is_in_levels_of_255_and_names_its_worst_scene(record, held):
    ids = {item["entry"]["id"] for item in held}
    for row in record["rows"]:
        fidelity = row["fidelity"]
        if fidelity["scenes"]:
            assert 0 <= fidelity["median"] <= fidelity["largest"] <= 255
            assert 0 <= fidelity["share_of_pixels_over"] <= 1
            assert fidelity["largest_at"] in ids
    assert len(record["worst_fidelity"]) == min(3, record["rows"][0]["fidelity"]["scenes"])
    assert [item["mean"] for item in record["worst_fidelity"]] == sorted((item["mean"] for item in record["worst_fidelity"]), reverse=True)


# --- the ablation ----------------------------------------------------------------------------


def test_the_ablation_reports_validity_and_fidelity_for_the_same_rows(record):
    ablation = record["ablation"]
    assert ablation["weights"] == "random" and ablation["seed"] == 5
    assert [(row["dimension"], row["value"], row["records"]) for row in ablation["rows"]] == [(row["dimension"], row["value"], row["records"]) for row in record["rows"]]
    for row in ablation["rows"]:
        assert set(row) == {"dimension", "value", "records", "validity", "fidelity", "structure"}
        assert row["validity"]["asked"] == row["records"]
        assert row["fidelity"]["scenes"] == row["validity"]["valid"]


def test_the_trained_weights_do_the_work(record):
    """The one thing asserted about quality: weights trained for 300 steps on
    other layout families are closer to the truth, on a layout family they
    never saw, than weights never trained."""
    trained, untrained = record["rows"][0], record["ablation"]["rows"][0]
    assert trained["structure"]["structure_loss"] < untrained["structure"]["structure_loss"]
    assert trained["structure"]["errors"]["bound"]["box"]["x"]["mean"] < 400
    assert untrained["validity"]["valid"] <= trained["validity"]["valid"]


def test_another_ablation_seed_gives_other_random_weights_and_the_same_trained_rows(folder, data, checkpoint, record):
    other = write(folder / "evaluate-other-seed.json", {**SMALL_CONFIG, "ablation": {"seed": 6}})
    result = run_cli("evaluate", "--checkpoint", checkpoint, "--data", data, "--split", SPLIT, "--config", other, "--records", folder / "records-other-seed", "--json")
    assert result.returncode == 0, result.stderr
    again = json.loads(result.stdout)
    assert again["ablation"]["rows"][0]["structure"]["structure_loss"] != record["ablation"]["rows"][0]["structure"]["structure_loss"]
    for mine, theirs in zip(again["rows"], record["rows"]):
        assert {name: mine[name] for name in METRICS if name != "latency"} == {name: theirs[name] for name in METRICS if name != "latency"}


# --- what is printed -------------------------------------------------------------------------


def test_the_text_names_the_label_the_split_and_a_row_for_each_value(run, record):
    said = run["result"].stdout
    assert "(synthetic-domain result)" in said
    assert f"Split              {SPLIT}: 62 records" in said
    for dimension in DIMENSIONS:
        assert f"By {dimension}" in said
        for value in rows_of(record, dimension):
            assert re.search(rf"^{re.escape(value)}\s+\d+", said, re.MULTILINE), value
    assert "with random weights:" in said
    assert f"Saved record       {run['path']}" in said
    assert f"Record SHA-256     {sha256(run['path'].read_bytes())}" in said


# --- a dataset without splits ----------------------------------------------------------------


def test_a_dataset_without_splits_is_evaluated_whole_and_said_not_to_be_held_out(folder, trained_on, checkpoint, config_path):
    result = run_cli("evaluate", "--checkpoint", checkpoint, "--data", trained_on, "--config", config_path, "--records", folder / "records-whole", "--json")
    assert result.returncode == 0, result.stderr
    whole = json.loads(result.stdout)
    manifest = json.loads((trained_on / "manifest.json").read_text())
    assert whole["dataset"]["split"] is None and whole["tied_to"]["split"] == "whole dataset"
    assert whole["dataset"]["held_out"] is False
    assert whole["dataset"]["held_out_because"] == "the checkpoint was fitted to every record of this dataset"
    assert whole["rows"][0]["records"] == len(manifest["records"])
    assert set(rows_of(whole, "layout family")) == set(FAMILIES) - {HELD_OUT_FAMILY}
    (saved,) = (folder / "records-whole" / "evaluations").glob("*-whole-*.json")
    assert json.loads(saved.read_text()) == whole


# --- a checkpoint trained on the train split of the dataset it is measured on (issue #20) ----


@pytest.fixture(scope="module")
def train_split_only(folder, data) -> Path:
    """A copy of the dataset with splits in which only the records of the
    split `train` are left on disk: a run that trains on it opened no other."""
    out = folder / "small-eval-train-only"
    shutil.copytree(data, out)
    manifest = json.loads((out / "manifest.json").read_text())
    for entry in manifest["records"]:
        if entry["split"] != "train":
            (out / entry["file"]).unlink()
            (out / entry["image"]["file"]).unlink()
    return out


@pytest.fixture(scope="module")
def baseline(folder, data, train_split_only) -> dict:
    """A small scene model trained by the real command on a dataset with splits."""
    small = write(folder / "scene-model.json", {**json.loads(SCENE_MODEL.read_text()), "name": "scene-model-small", "model": {"d_model": 64, "layers": 2, "heads": 4, "feedforward": 128}})
    config = json.loads(TINY_FIT.read_text())
    config.update(name="baseline-small", scene_model=str(small), dataset=str(folder / "small-eval.json"), device="cpu", steps=300, batch_size=64, fit={"structure_loss_at_most": 1000.0})
    config["optimiser"] = {**config["optimiser"], "learning_rate": 0.002, "warmup_steps": 10}
    result = run_cli("train", "--config", write(folder / "baseline.json", config), "--data", train_split_only, "--records", folder / "baseline-records", "--checkpoints", folder / "baseline-checkpoints")
    assert result.returncode == 0, result.stdout + result.stderr
    (made,) = (folder / "baseline-checkpoints").iterdir()
    (saved,) = (folder / "baseline-records" / "training").glob("*.json")
    return {"result": result, "checkpoint": made, "record": json.loads(saved.read_text()), "log": next((folder / "baseline-records" / "training").glob("*.loss.jsonl"))}


def test_train_reads_the_split_train_of_a_dataset_with_splits_and_opens_no_other(data, baseline):
    manifest = json.loads((data / "manifest.json").read_text())
    in_train = [entry for entry in manifest["records"] if entry["split"] == "train"]
    assert 0 < len(in_train) < len(manifest["records"])
    record, fitted = baseline["record"], json.loads((baseline["checkpoint"] / "manifest.json").read_text())["fitted_to"]
    for stated in (record["dataset"], fitted):
        assert stated["splits"] == ["train"] and stated["records"] == len(in_train)
        assert stated["records_in_dataset"] == len(manifest["records"])
        assert stated["split_rules"] == manifest["splits"]["rules"]
        assert stated["manifest_sha256"] == sha256((data / "manifest.json").read_bytes())
    assert f"{len(in_train)} records of its split train" in baseline["result"].stdout
    assert len(baseline["log"].read_text().splitlines()) == 300


def test_a_checkpoint_trained_on_the_split_train_is_held_out_from_the_other_splits_and_can_be_asked_for_every_state(folder, data, baseline, config_path):
    for split, held_out, why in (
        (SPLIT, True, "the checkpoint was fitted to train of this dataset, and the splits of a dataset share no design"),
        ("validation", True, "the checkpoint was fitted to train of this dataset, and the splits of a dataset share no design"),
        ("train", False, "the checkpoint was fitted to the split train of this dataset"),
    ):
        result = run_cli("evaluate", "--checkpoint", baseline["checkpoint"], "--data", data, "--split", split, "--config", config_path, "--records", folder / "baseline-evaluations", "--json")
        assert result.returncode == 0, result.stderr
        measured = json.loads(result.stdout)
        assert measured["dataset"]["held_out"] is held_out and measured["dataset"]["held_out_because"] == why
        # Its input vocabulary is the layout's and the design's, so no state is outside it.
        validity = measured["rows"][0]["validity"]
        assert validity["not_asked"] == 0 and validity["asked"] == measured["rows"][0]["records"] > 0
        assert measured["checkpoint"]["fitted_to"]["splits"] == ["train"]


def test_a_dataset_with_splits_and_no_record_in_train_is_refused(folder, data):
    emptied = folder / "small-eval-no-train"
    emptied.mkdir()
    manifest = json.loads((data / "manifest.json").read_text())
    for entry in manifest["records"]:
        entry["split"] = "test" if entry["split"] == "train" else entry["split"]
    (emptied / "manifest.json").write_text(json.dumps(manifest))
    result = run_cli("train", "--config", folder / "baseline.json", "--data", emptied, "--records", folder / "no-train-records", "--checkpoints", folder / "no-train-checkpoints")
    assert result.returncode == 2 and "its manifest has splits and none of its records is in the split train" in result.stderr
    assert not (folder / "no-train-records").exists()


# --- what is refused -------------------------------------------------------------------------


def refused(*args: str | Path) -> str:
    result = run_cli("evaluate", *args)
    assert result.returncode == 2, result.stdout + result.stderr
    assert result.stdout == "" and "Traceback" not in result.stderr
    return result.stderr


def test_a_split_must_be_named_and_must_be_one_of_the_datasets(folder, data, trained_on, checkpoint, config_path):
    records = folder / "records-refused"
    said = refused("--checkpoint", checkpoint, "--data", data, "--config", config_path, "--records", records)
    assert "it has splits and none was named" in said and "held-out-families (62 records)" in said
    said = refused("--checkpoint", checkpoint, "--data", data, "--split", "holdout", "--config", config_path, "--records", records)
    assert "'holdout' is not one of its splits" in said
    said = refused("--checkpoint", checkpoint, "--data", trained_on, "--split", "test", "--config", config_path, "--records", records)
    assert "it has no splits" in said
    assert not records.exists()


def test_a_dataset_that_is_not_its_manifests_is_refused(folder, data, checkpoint, config_path, held):
    records = folder / "records-refused"
    # A record file that was edited.
    edited = folder / "edited"
    shutil.copytree(data, edited)
    target = edited / held[0]["entry"]["file"]
    target.write_text(target.read_text().replace('"default"', '"hover"', 1))
    said = refused("--checkpoint", checkpoint, "--data", edited, "--split", SPLIT, "--config", config_path, "--records", records)
    assert f"{held[0]['entry']['file']} is not the file the manifest names by hash" in said

    # A reference image that the runtime renderer does not draw from the true scene.
    stale = folder / "stale"
    shutil.copytree(data, stale)
    manifest = json.loads((stale / "manifest.json").read_text())
    entry = next(entry for entry in manifest["records"] if entry["split"] == SPLIT)
    entry["image"]["sha256"] = "0" * 64
    (stale / "manifest.json").write_text(json.dumps(manifest))
    said = refused("--checkpoint", checkpoint, "--data", stale, "--split", SPLIT, "--config", config_path, "--records", records)
    assert f"record {entry['id']}: the runtime renderer does not draw its true scene to the reference image the manifest names" in said
    assert not records.exists()


def test_weights_that_are_not_their_manifests_are_refused(folder, data, checkpoint, config_path):
    broken = folder / "broken-checkpoint"
    shutil.copytree(checkpoint, broken)
    with open(broken / "checkpoint.pt", "ab") as handle:
        handle.write(b"\0")
    said = refused("--checkpoint", broken, "--data", data, "--split", SPLIT, "--config", config_path, "--records", folder / "records-refused")
    assert "the checkpoint cannot be used" in said and "its manifest says" in said


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"kind": "training-config"}, "is not an evaluation configuration"),
        ({"ablation": {}}, "ablation is not {seed}"),
        ({"fidelity": {"levels_apart": 300}}, "fidelity is not {levels_apart}"),
        ({"relations": {"tolerance": -1}}, "relations is not {tolerance}"),
        ({"worst_listed": 1.5}, "worst_listed is not a whole number"),
        ({"scale": 2}, "scale is not a field of an evaluation configuration"),
    ],
)
def test_a_configuration_that_cannot_be_used_is_refused(tmp_path, change, problem):
    path = write(tmp_path / "evaluate.json", {**SMALL_CONFIG, **change})
    said = refused("--checkpoint", tmp_path / "none", "--data", tmp_path / "none", "--config", path)
    assert problem in said


def test_the_committed_configuration_can_be_used():
    from core_ultra import evaluation

    config = evaluation.load_config(COMMITTED_CONFIG)
    assert (config["name"], config["version"]) == ("evaluate", 1)


# --- alignment and repetition, on scenes written by hand -------------------------------------


def element(identity: str, x: float, y: float, width: float, height: float, role: str = "list-item", parent: str = "s.list") -> SimpleNamespace:
    return SimpleNamespace(x=x, y=y, width=width, height=height, parent=parent, bound=SimpleNamespace(identity=identity, role=role))


def scene(*elements: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(bound_elements=elements)


def test_alignment_and_repetition_are_zero_for_the_true_scene_itself():
    from core_ultra import evaluation

    true = scene(element("a", 10, 10, 100, 20), element("b", 10, 40, 100, 20), element("c", 10, 70, 100, 20))
    errors = evaluation.relation_errors(true, true, 0.01)
    # Left, right and centre across are each shared by all three; no top, bottom or centre down is shared.
    assert errors["alignment"] == [0, 0, 0]
    assert errors["repetition_size"] == [0] and errors["repetition_step"] == [0]


def test_alignment_and_repetition_measure_how_far_a_written_scene_is_from_the_true_ones_lines_and_repeats():
    from core_ultra import evaluation

    true = scene(element("a", 10, 10, 100, 20), element("b", 10, 40, 100, 20), element("c", 10, 70, 100, 20), element("d", 200, 10, 50, 20, role="button", parent="s.bar"))
    written = scene(element("a", 10, 10, 100, 20), element("b", 13, 40, 104, 20), element("c", 10, 75, 100, 21), element("d", 200, 12, 50, 20, role="button", parent="s.bar"))
    errors = evaluation.relation_errors(true, written, 0.01)
    # Left edges 10, 13, 10; right edges 110, 117, 110; tops of a and d 10 and 12;
    # bottoms of a and d 30 and 32; centres across 60, 65, 60; centres down of a and d 20 and 22.
    assert sorted(errors["alignment"]) == [2, 2, 2, 3, 5, 7]
    # Widths 100, 104, 100 and heights 20, 20, 21: the larger spread. The button repeats nothing.
    assert errors["repetition_size"] == [4]
    # Steps (3, 30) then (-3, 35): across they differ by 6, down by 5.
    assert errors["repetition_step"] == [6]


def test_a_repeat_the_true_scene_does_not_space_evenly_has_no_step_error():
    from core_ultra import evaluation

    true = scene(element("a", 10, 10, 100, 20), element("b", 10, 40, 100, 20), element("c", 10, 90, 100, 20))
    assert evaluation.relation_errors(true, true, 0.01)["repetition_step"] == []


# --- the structure-only baseline on the full dataset (issue #20) ---------------------------------

BASELINE_SEEDS = (21, 22, 23)
RESULT_SPLITS = {"test": 830, "held-out-pairs": 2388, "held-out-families": 3184}


def baseline_evaluations() -> dict[tuple[int, str], dict]:
    found = {}
    for path in sorted((REPO_ROOT / "records" / "evaluations").glob("*.json")):
        record = json.loads(path.read_text())
        name = record["checkpoint"]["training"]["configuration"]["name"]
        if name.startswith("full-structure-seed-"):
            key = (record["tied_to"]["seeds"]["training"], record["dataset"]["split"])
            assert key not in found, f"{key} was evaluated twice"
            found[key] = record
    return found


def test_each_baseline_seed_is_evaluated_once_on_the_held_out_split_and_on_the_two_harder_ones():
    found = baseline_evaluations()
    assert set(found) == {(seed, split) for seed in BASELINE_SEEDS for split in RESULT_SPLITS}
    for (seed, split), record in found.items():
        assert record["label"] == "synthetic-domain result" and record["rendering_mode"] == "D, Neural Scene"
        assert (record["dataset"]["name"], record["dataset"]["records"]) == ("full", RESULT_SPLITS[split])
        assert record["dataset"]["held_out"] is True and record["checkpoint"]["fitted_to"]["splits"] == ["train"]
        everything = record["rows"][0]
        assert everything["validity"]["asked"] == RESULT_SPLITS[split] and everything["validity"]["not_asked"] == 0
        assert record["ablation"]["rows"][0]["validity"]["valid"] == 0
        assert sha256((REPO_ROOT / "records" / record["doctor"]["record"]).read_bytes()) == record["doctor"]["sha256"]


def test_a_baseline_evaluation_measured_the_checkpoint_its_training_record_names():
    runs = {}
    for path in (REPO_ROOT / "records" / "training").glob("*-full-structure-seed-*-v1-*.json"):
        run = json.loads(path.read_text())
        runs[run["configuration"]["contents"]["seed"]] = run
    for (seed, _), record in baseline_evaluations().items():
        assert record["checkpoint"]["run"] == runs[seed]["run"]
        assert record["checkpoint"]["sha256"] == runs[seed]["checkpoint"]["sha256"]
        assert record["checkpoint"]["manifest_sha256"] == runs[seed]["checkpoint"]["manifest_sha256"]
        assert record["config"] == json.loads(COMMITTED_CONFIG.read_text())
