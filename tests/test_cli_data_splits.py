"""Command-line tests for the split rules and the full dataset (test seam 2).

`data generate` is run for real on a small configuration that names split
rules, and the tests assert on the manifest it writes; `data check` is run on
that dataset as written and on copies in which records are moved between
splits by hand.

The judges are independent of `core_ultra.splits`. Which split a design
belongs in is worked out here from the rules file and `hashlib`; which records
are related is worked out here from the record files; and what the frozen
rules leave to train on is read from the layout configuration.

The full dataset itself takes minutes to generate, so no test generates it:
the tests of it read the committed manifest, and `data check` on the written
dataset is run by hand and recorded in `records/milestones/S2.md`.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from core_ultra import generator, splits

REPO_ROOT = Path(__file__).resolve().parents[1]
PILOT = REPO_ROOT / "configs" / "data" / "pilot-v2.json"
FULL = REPO_ROOT / "configs" / "data" / "full-v1.json"
FULL_MANIFEST = REPO_ROOT / "artifacts" / "datasets" / "full-v1" / "manifest.json"
PILOT_MANIFEST = REPO_ROOT / "artifacts" / "datasets" / "pilot-v2" / "manifest.json"
FROZEN_RULES = REPO_ROOT / "configs" / "splits" / "v1.json"
SMALL_RULES = "tests/fixtures/split-rules-small.json"
LAYOUT = REPO_ROOT / "configs" / "layout" / "v4.json"

NAMES = ("train", "validation", "test", "held-out-pairs", "held-out-families")
TRAINED_ON = ("train", "validation")
FAMILIES = ("top-bar-list-left", "top-bar-list-right", "left-rail-list-top", "bottom-bar-list-right")
PRESETS = ("calm-blue", "warm-paper")


def run_cli(*args: str | Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "core_ultra", *map(str, args)], capture_output=True, text=True, cwd=REPO_ROOT, timeout=900
    )


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def small_config(**changes) -> dict:
    """Four layout families in two visual presets, four short scenarios run
    eight times: every pair of family and preset has four scripted sessions
    in three viewport sizes, so some two sessions always share a design."""
    pilot = json.loads(PILOT.read_text())
    config = {
        **pilot,
        "name": "small-splits",
        "version": 1,
        "note": "A small dataset with split rules, for the tests.",
        "seed": 11,
        "layout_families": list(FAMILIES),
        "visual_presets": list(PRESETS),
        "viewports": [[1120, 630], [1280, 720], [1440, 900]],
        "sessions_per_scenario": 8,
        "scenarios": {
            "one-document": ["create"],
            "a-note": ["create", "open", "edit"],
            "nothing-found": ["create", "filter-none"],
            "two-sorted": ["create", "create", "sort"],
        },
        "stress_tests": [case for case in pilot["stress_tests"] if case["name"] in ("viewport-too-small", "missing-button")],
        "splits": SMALL_RULES,
        **changes,
    }
    return {name: value for name, value in config.items() if value is not None}


def write_config(folder: Path, config: dict) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "config.json"
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2))
    return path


@pytest.fixture(scope="module")
def folder(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("splits")


@pytest.fixture(scope="module")
def run(folder) -> dict:
    """One real run of `data generate` on the small configuration."""
    out = folder / "small"
    result = run_cli("data", "generate", "--config", write_config(folder / "config", small_config()), "--out", out)
    assert result.returncode == 0, result.stderr
    manifest = json.loads((out / "manifest.json").read_text())
    records = {entry["id"]: json.loads((out / entry["file"]).read_text()) for entry in manifest["records"]}
    return {"result": result, "out": out, "manifest": manifest, "records": records}


@pytest.fixture(scope="module")
def manifest(run) -> dict:
    return run["manifest"]


@pytest.fixture(scope="module")
def records(run) -> dict[str, dict]:
    return run["records"]


# --- judges of their own -------------------------------------------------------------


def design_of(entry: dict) -> tuple[str, str, float, float]:
    return (entry["layout_family"], entry["visual_preset"], entry["viewport"]["width"], entry["viewport"]["height"])


def expected_splits(rules: dict, entries: list[dict]) -> dict[tuple[str, str, float, float], str]:
    """The split of every design, worked out from the rules file as its note
    and the module's documentation state them."""
    sizes = defaultdict(set)
    for entry in entries:
        sizes[(entry["layout_family"], entry["visual_preset"])].add((entry["viewport"]["width"], entry["viewport"]["height"]))
    held_pairs = {(pair["layout_family"], pair["visual_preset"]) for pair in rules["held_out_pairs"]}
    expected = {}
    for (family, preset), given in sizes.items():
        ranked = sorted(given, key=lambda size: sha256(f"{rules['seed']}/{family}/{preset}/{float(size[0])!r}x{float(size[1])!r}".encode()))
        for position, size in enumerate(ranked):
            if family in rules["held_out_families"]:
                split = "held-out-families"
            elif (family, preset) in held_pairs:
                split = "held-out-pairs"
            elif position == 0 and len(ranked) >= 2:
                split = "test"
            elif position == 1 and len(ranked) >= 3:
                split = "validation"
            else:
                split = "train"
            expected[(family, preset, *size)] = split
    return expected


def canonical(value) -> str:
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode())


def without_text_measures(inputs: dict) -> dict:
    stripped = json.loads(json.dumps(inputs))
    for element in stripped["bound_elements"]:
        del element["text_length"], element["text_width"]
    return stripped


def related_groups(manifest: dict, records: dict[str, dict]) -> dict[str, dict[str, list[dict]]]:
    """The records of the dataset grouped four ways, from the record files."""
    groups: dict[str, dict[str, list[dict]]] = {name: defaultdict(list) for name in ("session", "application state", "identical inputs", "near-duplicate")}
    for entry in manifest["records"]:
        record = records[entry["id"]]
        groups["session"][record["diagnostics"]["related"]["session"]].append(entry)
        groups["application state"][record["diagnostics"]["related"]["application_state"]].append(entry)
        groups["identical inputs"][canonical(record["inputs"])].append(entry)
        groups["near-duplicate"][canonical(without_text_measures(record["inputs"]))].append(entry)
    return groups


# --- every record has one split, by rules named by hash --------------------------------


def test_every_record_is_in_one_split_and_the_manifest_names_the_rules_by_hash(run, manifest):
    assert {entry["split"] for entry in manifest["records"]} <= set(NAMES)
    stated = manifest["splits"]
    rules_file = REPO_ROOT / SMALL_RULES
    assert stated["rules"] == {"name": "small-splits", "version": 1, "file": SMALL_RULES, "sha256": sha256(rules_file.read_bytes())}
    assert stated["splits"] == list(NAMES)
    assert stated["training_splits"] == list(TRAINED_ON)
    assert stated["unit"] == ["layout_family", "visual_preset", "viewport"]

    counted = Counter(entry["split"] for entry in manifest["records"])
    assert {split: stated["counts"][split]["records"] for split in NAMES} == {split: counted[split] for split in NAMES}
    assert sum(counted.values()) == manifest["counts"]["records"]
    # Every split has records in this dataset, so no test below passes on an empty one.
    assert all(counted[split] for split in NAMES), counted
    for split in NAMES:
        held = [entry for entry in manifest["records"] if entry["split"] == split]
        assert stated["counts"][split]["sessions"] == len({entry["session"] for entry in held})
        assert stated["counts"][split]["designs"] == len({design_of(entry) for entry in held})

    assert f"SHA-256 {stated['rules']['sha256']}" in run["result"].stdout
    for split in NAMES:
        assert any(line.split()[:2] == [split, str(counted[split])] for line in run["result"].stdout.splitlines()), split


def test_a_split_is_decided_by_layout_family_visual_preset_and_viewport_size(manifest):
    rules = json.loads((REPO_ROOT / SMALL_RULES).read_text())
    expected = expected_splits(rules, manifest["records"])
    assert {entry["id"]: entry["split"] for entry in manifest["records"]} == {
        entry["id"]: expected[design_of(entry)] for entry in manifest["records"]
    }
    # One viewport size of each pair that is trained on goes to test and another to validation.
    by_pair = defaultdict(lambda: defaultdict(set))
    for entry in manifest["records"]:
        by_pair[(entry["layout_family"], entry["visual_preset"])][entry["split"]].add((entry["viewport"]["width"], entry["viewport"]["height"]))
    trained = {pair: held for pair, held in by_pair.items() if "train" in held}
    assert len(trained) == 5
    for pair, held in trained.items():
        assert set(held) == {"train", "validation", "test"}, pair
        assert len(held["test"]) == len(held["validation"]) == 1
    assert manifest["splits"]["held_out_viewports"] == [
        {"layout_family": family, "visual_preset": preset, "viewport": {"width": width, "height": height}, "split": split}
        for (family, preset, width, height), split in sorted(expected.items())
        if split in ("validation", "test")
    ]


def test_each_split_is_counted_by_family_preset_viewport_density_content_length_and_element_state(manifest, records):
    """Every count recounted here from the record files."""
    expected = {name: {split: Counter() for split in NAMES} for name in ("by_layout_family", "by_visual_preset", "by_viewport", "by_density", "by_content_length", "by_element_state")}
    states = {split: set() for split in NAMES}
    for entry in manifest["records"]:
        record, split = records[entry["id"]], entry["split"]
        viewport = record["inputs"]["viewport"]
        expected["by_layout_family"][split][record["diagnostics"]["layout_family"]] += 1
        expected["by_visual_preset"][split][record["diagnostics"]["visual_preset"]] += 1
        expected["by_viewport"][split][f"{viewport['width']:g} by {viewport['height']:g}"] += 1
        expected["by_density"][split][record["inputs"]["design_condition"]["density"]] += 1
        expected["by_content_length"][split][record["diagnostics"]["scenario"]["content_length"]] += 1
        for state in {element["state"] for element in record["application"]["bound_elements"]}:
            expected["by_element_state"][split][state] += 1
        states[split].add(record["diagnostics"]["related"]["application_state"])
    for name, counted in expected.items():
        assert manifest["splits"][name] == {split: dict(sorted(counted[split].items())) for split in NAMES}, name
    assert {split: manifest["splits"]["counts"][split]["application_states"] for split in NAMES} == {split: len(states[split]) for split in NAMES}
    # The dataset varies in each, so no count above is of one value only.
    assert all(len({value for split in NAMES for value in manifest["splits"][name][split]}) > 1 for name in expected)


def test_the_manifest_lists_what_no_trained_record_shows(manifest):
    """Worked out here from the layout configuration and the rules file."""
    rules = json.loads((REPO_ROOT / SMALL_RULES).read_text())
    conditions = {name: family["design_condition"] for name, family in json.loads(LAYOUT.read_text())["families"].items()}
    held_pairs = {(pair["layout_family"], pair["visual_preset"]) for pair in rules["held_out_pairs"]}
    trained_pairs = [(family, preset) for family in FAMILIES for preset in PRESETS if family not in rules["held_out_families"] and (family, preset) not in held_pairs]
    trained = sorted({family for family, _ in trained_pairs})

    def pairs_of(family):
        items = sorted(conditions[family].items())
        return {(a, b) for index, a in enumerate(items) for b in items[index + 1 :]}

    seen_pairs = set().union(*(pairs_of(family) for family in trained))
    seen_values = {item for family in trained for item in conditions[family].items()}
    seen_with_preset = {(preset, item) for family, preset in trained_pairs for item in conditions[family].items()}
    held = "top-bar-list-right"
    never = manifest["splits"]["never_trained_on"]
    assert never["factor_values"] == sorted(f"{factor} {value}" for factor, value in set(conditions[held].items()) - seen_values)
    assert never["factor_value_pairs"] == {held: sorted(f"{a[0]} {a[1]} with {b[0]} {b[1]}" for a, b in pairs_of(held) - seen_pairs)}
    untrained = [(held, preset) for preset in PRESETS] + sorted(held_pairs)
    assert never["visual_preset_with_factor_value"] == sorted(
        {f"{preset} with {item[0]} {item[1]}" for family, preset in untrained for item in conditions[family].items() if (preset, item) not in seen_with_preset}
    )
    # Not empty in this dataset: with three trained families a held-out family has values and pairs of its own.
    assert never["factor_value_pairs"][held] and never["visual_preset_with_factor_value"]


def test_whole_layout_families_and_the_selected_pairs_are_held_out(manifest):
    for entry in manifest["records"]:
        if entry["layout_family"] == "top-bar-list-right":
            assert entry["split"] == "held-out-families"
        elif (entry["layout_family"], entry["visual_preset"]) == ("left-rail-list-top", "warm-paper"):
            assert entry["split"] == "held-out-pairs"
        else:
            assert entry["split"] in ("train", "validation", "test")
    families = manifest["splits"]["by_layout_family"]
    assert set(families["held-out-families"]) == {"top-bar-list-right"}
    assert all("top-bar-list-right" not in families[split] for split in NAMES if split != "held-out-families")
    # Both visual presets of the held-out family are held out with it.
    assert set(manifest["splits"]["by_visual_preset"]["held-out-families"]) == set(PRESETS)
    # The held-out pair's family and its preset are each trained on, apart.
    assert "left-rail-list-top" in families["train"] and "warm-paper" in manifest["splits"]["by_visual_preset"]["train"]


def test_a_pair_always_keeps_a_viewport_size_to_train_on():
    """Three sizes give one to test and one to validation; two give one to
    test; one gives neither. No test here reaches that through a dataset, so
    the rule is asked directly."""
    rules = splits.load(REPO_ROOT / SMALL_RULES)
    sizes = [(960.0, 540.0), (1280.0, 720.0), (1440.0, 900.0), (1024.0, 768.0)]
    for count, expected in ((1, ["train"]), (2, ["test", "train"]), (3, ["test", "train", "validation"]), (4, ["test", "train", "train", "validation"])):
        assignment = splits.assign(rules, [("bottom-bar-list-right", "calm-blue", size) for size in sizes[:count]])
        assert sorted(assignment.values()) == expected, count
    # A held-out family and a held-out pair are held out at every size, however few.
    assert splits.assign(rules, [("top-bar-list-right", "calm-blue", sizes[0])]) == {("top-bar-list-right", "calm-blue", sizes[0]): "held-out-families"}
    assert set(splits.assign(rules, [("left-rail-list-top", "warm-paper", size) for size in sizes[:2]]).values()) == {"held-out-pairs"}


def test_a_dataset_whose_splits_would_divide_related_records_is_not_written(folder, monkeypatch):
    """Rules of this kind cannot divide related records, so the generator is
    made to, inside this process: every record is called a near-duplicate of
    every other, and the designs are put in two splits by turns."""
    config = generator.load_config(write_config(folder / "divided-config", small_config()))

    def by_turns(rules, designs):
        return {design: ("train", "test")[index % 2] for index, design in enumerate(sorted(set(designs)))}

    out = folder / "divided"
    generator.write(config, out / "sound")
    monkeypatch.setattr(splits, "near_duplicate_key", lambda inputs: "the same for every record")
    monkeypatch.setattr(splits, "assign", by_turns)
    with pytest.raises(generator.ConfigError) as refused:
        generator.write(config, out / "dataset")
    assert "splits: the split rules divide records related by near duplicate, so the dataset was not written" in str(refused.value)
    assert not (out / "dataset").exists()


# --- related records share a split ----------------------------------------------------


def test_no_session_application_state_identical_inputs_or_near_duplicate_is_divided(manifest, records):
    groups = related_groups(manifest, records)
    for relation, held in groups.items():
        for key, members in held.items():
            assert len({entry["split"] for entry in members}) == 1, (relation, key)

    # The dataset has what the rule is for: records of different scripted
    # sessions with the very same model inputs, and near-duplicates that are
    # not identical. A split made session by session would have divided them.
    shared = [members for members in groups["identical inputs"].values() if len({entry["session"] for entry in members}) > 1]
    assert shared
    near_only = [
        members
        for members in groups["near-duplicate"].values()
        if len({entry["session"] for entry in members}) > 1 and len({entry["inputs_sha256"] for entry in members}) > 1
    ]
    assert near_only

    related = manifest["splits"]["related_records"]
    assert related["session"]["groups"] == manifest["counts"]["sessions"]
    assert related["application_state"]["groups"] == manifest["counts"]["application_states"]
    assert related["identical_inputs"]["groups"] == len(groups["identical inputs"])
    assert related["identical_inputs"]["groups_in_more_than_one_session"] == len(shared)
    assert related["near_duplicate"]["groups"] == len(groups["near-duplicate"])
    assert related["near_duplicate"]["records_in_such_groups"] == sum(
        len(members) for members in groups["near-duplicate"].values() if len({entry["session"] for entry in members}) > 1
    )
    assert all(counted["groups_divided_between_splits"] == 0 for counted in related.values())


def test_near_duplicates_are_the_same_bound_elements_in_the_same_design_with_other_text(manifest, records):
    groups = related_groups(manifest, records)["near-duplicate"]
    assert {entry["near_duplicate_sha256"] for members in groups.values() for entry in members} == set(groups)
    compared = 0
    for members in groups.values():
        first = records[members[0]["id"]]
        for entry in members[1:]:
            other = records[entry["id"]]
            assert design_of(entry) == design_of(members[0])
            for name in ("viewport", "design_condition", "visual_preset"):
                assert other["inputs"][name] == first["inputs"][name]
            for ours, theirs in zip(first["inputs"]["bound_elements"], other["inputs"]["bound_elements"], strict=True):
                assert {k: v for k, v in ours.items() if k not in ("text_length", "text_width")} == {
                    k: v for k, v in theirs.items() if k not in ("text_length", "text_width")
                }
            # The targets hold the same elements, each in the same state.
            assert [element["id"] for element in first["target"]["scene"]["elements"]] == [element["id"] for element in other["target"]["scene"]["elements"]]
            compared += 1
    assert compared


def test_a_record_does_not_hold_its_split_and_no_model_input_names_one(manifest, records):
    for entry in manifest["records"]:
        record = records[entry["id"]]
        assert set(record) == set(generator.RECORD_FIELDS)
        text = json.dumps(record["inputs"])
        assert not any(f'"{split}"' in text for split in NAMES)
        assert set(record["diagnostics"]) == set(generator.DIAGNOSTIC_FIELDS)


# --- the stress-test set is in no split -------------------------------------------------


def test_the_stress_test_set_is_in_no_split(run, manifest):
    stress = manifest["stress_tests"]["records"]
    assert len(stress) == 2 and manifest["stress_tests"]["training_target"] is False
    for entry in stress:
        assert "split" not in entry and "near_duplicate_sha256" not in entry
        record = json.loads((run["out"] / entry["file"]).read_text())
        assert record["training_target"] is False and "split" not in record
    assert not {entry["id"] for entry in stress} & {entry["id"] for entry in manifest["records"]}
    assert manifest["splits"]["stress_tests"] == {"split": None, "records_in_a_split": 0}
    assert sum(manifest["splits"]["counts"][split]["records"] for split in NAMES) == len(manifest["records"])
    assert "Stress-test set    in no split" in run["result"].stdout


# --- `data check`: leakage and near-duplicates -------------------------------------------


def test_data_check_passes_the_dataset_as_written(run):
    result = run_cli("data", "check", run["out"])
    assert result.returncode == 0, result.stderr


def test_data_check_names_every_leak_between_splits(run, folder, manifest, records):
    """Leaks put into one copy of the manifest by hand: one record of a
    session moved to another split; a whole session moved away from another
    session of its design; a design of the held-out family relabelled as a
    trained one and moved into train; and a stress test given a split."""
    leaky = folder / "leaky"
    shutil.copytree(run["out"], leaky)
    changed = json.loads((leaky / "manifest.json").read_text())
    entries = changed["records"]
    groups = related_groups(manifest, records)

    # 1. One record of a session whose design no other session has.
    alone = {design: sessions for design, sessions in _sessions_by_design(manifest).items() if len(sessions) == 1}
    lone_session = next(sorted(sessions)[0] for design, sessions in sorted(alone.items()) if _split_of(manifest, design) == "train")
    moved_record = next(entry for entry in entries if entry["session"] == lone_session and entry["id"].endswith(".001"))
    moved_record["split"] = "test"

    # 2. A whole session of a design that two sessions share, in train.
    together = {design: sessions for design, sessions in _sessions_by_design(manifest).items() if len(sessions) > 1}
    shared_design, sessions = next((design, sorted(sessions)) for design, sessions in sorted(together.items()) if _split_of(manifest, design) == "train")
    for entry in entries:
        if entry["session"] == sessions[0]:
            entry["split"] = "validation"
    twins = next(members for members in groups["identical inputs"].values() if {entry["session"] for entry in members} >= set(sessions[:2]))

    # 3. One design of the held-out layout family, whole: its entries say it
    # is a trained family, and that it is in train. Its record files do not.
    held_design = next(design_of(entry) for entry in entries if entry["split"] == "held-out-families")
    held_ids = [entry["id"] for entry in entries if design_of(entry) == held_design]
    for entry in entries:
        if entry["id"] in held_ids:
            entry.update({"layout_family": "top-bar-list-left", "visual_preset": "calm-blue", "split": "train"})

    # 4. A stress test.
    changed["stress_tests"]["records"][0]["split"] = "train"
    (leaky / "manifest.json").write_text(json.dumps(changed, indent=2, ensure_ascii=False) + "\n")

    result = run_cli("data", "check", leaky)
    assert result.returncode == 1
    said = result.stderr
    assert "Traceback" not in said
    assert f"leak: the records of the scripted session {lone_session} are divided between splits" in said
    # The moved record's pointer state belongs to an application state, which is divided too.
    assert f"leak: the records of the application state {records[moved_record['id']]['diagnostics']['related']['application_state']} are divided between splits" in said
    assert f"record {moved_record['id']} is in test; the split rules put" in said
    assert "leak: records with identical model inputs are divided between splits" in said
    assert "leak: near-duplicate records are divided between splits" in said
    assert any(entry["id"] in said for entry in twins)
    assert f"record {held_ids[0]}: the manifest's entry does not give the session, application state and design its record has" in said
    assert f"leak: record {held_ids[0]} is of the held-out layout family top-bar-list-right and is in train" in said
    assert f"stress test {changed['stress_tests']['records'][0]['id']} is in the split train; the stress-test set is in no split" in said
    assert "the manifest does not say that the stress-test set is in no split" in said
    assert "splits: the manifest counts" in said
    # Nothing is said of a session that was left where it was.
    untouched = next(entry for entry in entries if entry["split"] == "held-out-pairs")
    assert f"record {untouched['id']} " not in said


def _sessions_by_design(manifest: dict) -> dict[tuple, set[str]]:
    sessions = defaultdict(set)
    for entry in manifest["records"]:
        sessions[design_of(entry)].add(entry["session"])
    return sessions


def _split_of(manifest: dict, design: tuple) -> str:
    return next(entry["split"] for entry in manifest["records"] if design_of(entry) == design)


def a_near_duplicate_that_is_not_identical(manifest: dict, records: dict[str, dict]) -> list[dict]:
    """Records of different sessions whose model inputs differ only in the measures of their text."""
    groups = related_groups(manifest, records)["near-duplicate"]
    return next(
        members
        for members in groups.values()
        if len({entry["session"] for entry in members}) > 1 and len({entry["inputs_sha256"] for entry in members}) == len(members)
    )


def test_data_check_finds_a_near_duplicate_that_is_not_identical(run, folder, manifest, records):
    """One record moved away from its near-duplicate in another session, whose
    model inputs are not the same: `data check` reports near-duplicates
    divided, and no identical inputs. A second record's near-duplicate hash is
    changed in the manifest, and that is named too."""
    members = a_near_duplicate_that_is_not_identical(manifest, records)
    near = folder / "near"
    shutil.copytree(run["out"], near)
    changed = json.loads((near / "manifest.json").read_text())
    moved = next(entry for entry in changed["records"] if entry["id"] == members[0]["id"])
    moved["split"] = "held-out-pairs"
    other = next(entry for entry in changed["records"] if entry["session"] not in {member["session"] for member in members})
    other["near_duplicate_sha256"] = other["inputs_sha256"]
    (near / "manifest.json").write_text(json.dumps(changed, indent=2, ensure_ascii=False) + "\n")

    result = run_cli("data", "check", near)
    assert result.returncode == 1
    lines = [line for line in result.stderr.splitlines() if "leak: near-duplicate records are divided between splits" in line]
    assert len(lines) == 1 and members[0]["id"] in lines[0] and members[1]["id"] in lines[0]
    assert "identical model inputs" not in result.stderr
    assert f"record {other['id']}: the manifest's near-duplicate hash is not the one its model inputs give" in result.stderr


def test_data_check_refuses_a_manifest_it_cannot_read_and_a_dataset_whose_configuration_names_no_rules(run, folder, manifest):
    # A viewport size that is no number: a refusal, not a traceback.
    broken = folder / "broken"
    shutil.copytree(run["out"], broken)
    changed = json.loads((broken / "manifest.json").read_text())
    changed["records"][0]["viewport"]["width"] = "wide"
    (broken / "manifest.json").write_text(json.dumps(changed, indent=2, ensure_ascii=False) + "\n")
    result = run_cli("data", "check", broken)
    assert result.returncode == 1 and "Traceback" not in result.stderr
    assert "splits: the manifest's splits cannot be read" in result.stderr

    # The configuration of the folder names no rules, and the manifest still has splits.
    unruled = folder / "unruled"
    shutil.copytree(run["out"], unruled)
    config = json.loads((unruled / "config.json").read_text())
    del config["splits"]
    (unruled / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2))
    changed = json.loads((unruled / "manifest.json").read_text())
    changed["configuration"]["sha256"] = sha256((unruled / "config.json").read_bytes())
    (unruled / "manifest.json").write_text(json.dumps(changed, indent=2, ensure_ascii=False) + "\n")
    result = run_cli("data", "check", unruled)
    assert result.returncode == 1 and "Traceback" not in result.stderr
    assert "the manifest has splits and the configuration names no split rules" in result.stderr


def test_the_check_of_the_splits_holds_the_manifest_to_the_rules_it_is_given(manifest, records):
    rules = splits.load(REPO_ROOT / SMALL_RULES)
    assert splits.problems(manifest, records, rules) == []
    assert splits.problems({**manifest, "splits": None}, records, rules) == ["the manifest has no splits"]

    other = splits.parse(json.dumps({**json.loads((REPO_ROOT / SMALL_RULES).read_text()), "seed": 8}).encode())
    found = splits.problems(manifest, records, other)
    assert any(problem.startswith("the manifest names split rules with the hash") for problem in found)
    # Another seed ranks the viewport sizes otherwise, so records are misplaced by those rules.
    assert any("the split rules put" in problem for problem in found)

    # A record file that is missing or is not a record: said, and nothing else fails.
    fewer = {record_id: record for record_id, record in records.items() if record_id != manifest["records"][0]["id"]}
    assert f"record {manifest['records'][0]['id']} cannot be read, so what it is related to cannot be found" in splits.problems(manifest, fewer, rules)
    for hostile in ({"records": 3}, {"splits": {"rules": []}, "records": []}, {"splits": {}, "records": [{"id": "a"}]}):
        assert len(splits.problems({**manifest, **hostile}, records, rules)) >= 1


# --- rules that cannot be used ------------------------------------------------------------


@pytest.mark.parametrize(
    "change, said",
    [
        ({"splits": "configs/splits/v0.json"}, "splits: "),
        ({"splits": "/etc/hosts"}, "splits is not a path from the repository root"),
        ({"layout_families": [name for name in FAMILIES if name != "top-bar-list-right"]}, "they hold out the layout family 'top-bar-list-right', which the dataset does not have"),
        ({"visual_presets": ["calm-blue", "night-teal"]}, "they hold out left-rail-list-top with warm-paper, a pair the dataset does not have"),
        ({"splits": "configs"}, "splits: "),
    ],
)
def test_split_rules_a_dataset_cannot_use_are_refused_and_nothing_is_written(folder, change, said):
    out = folder / "refused" / "dataset"
    result = run_cli("data", "generate", "--config", write_config(folder / "refused", small_config(**change)), "--out", out)
    assert result.returncode == 2
    assert said in result.stderr
    assert not out.exists()


@pytest.mark.parametrize(
    "change, said",
    [
        ({"kind": "dataset-config"}, 'it is not an object of kind "split-rules"'),
        ({"seed": -1}, "seed is not a whole number at or above zero"),
        ({"held_out_families": ["a", "a"]}, "held_out_families is not a list of different layout families"),
        ({"held_out_pairs": [["top-bar-list-left", "calm-blue"]]}, "held_out_pairs is not a list of {layout_family, visual_preset}"),
        ({"held_out_pairs": [{"layout_family": "top-bar-list-right", "visual_preset": "calm-blue"}]}, "is already held out with its whole layout family"),
        ({"fraction": 0.1}, "'fraction' is not a field of split rules"),
    ],
)
def test_split_rules_that_are_malformed_are_refused_with_the_reason(change, said):
    rules = {**json.loads((REPO_ROOT / SMALL_RULES).read_text()), **change}
    with pytest.raises(splits.SplitRulesError) as refused:
        splits.parse(json.dumps(rules).encode())
    assert said in str(refused.value)
    for data in (b"{", b"[" * 100000, b'{"kind": "split-rules", "seed": ' + b"9" * 5000 + b"}"):
        with pytest.raises(splits.SplitRulesError):
            splits.parse(data)


def test_split_rules_must_leave_something_to_train_on_and_each_held_out_pair_seen_apart():
    def rules(families: list[str], pairs: list[tuple[str, str]]) -> splits.SplitRules:
        return splits.parse(
            json.dumps(
                {"kind": "split-rules", "name": "tried", "version": 1, "seed": 1, "held_out_families": families,
                 "held_out_pairs": [{"layout_family": family, "visual_preset": preset} for family, preset in pairs]}
            ).encode()
        )  # fmt: skip

    two, looks = ["top-bar-list-left", "left-rail-list-top"], ["calm-blue", "warm-paper"]
    assert splits.fits(rules([], [("left-rail-list-top", "calm-blue")]), two, looks) == []
    assert splits.fits(rules(["top-bar-list-right"], [("left-rail-list-top", "calm-blue")]), [*two, "top-bar-list-right"], looks) == []
    assert "they leave no pair of layout family and visual preset to train on" in splits.fits(rules(two, []), two, looks)
    # A preset whose only other family is held out whole is trained on nowhere.
    found = splits.fits(rules(["top-bar-list-left"], [("left-rail-list-top", "calm-blue")]), two, looks)
    assert found == ["they hold out left-rail-list-top with calm-blue and leave no layout family in which calm-blue is trained on"]
    # Every preset of one family held out pair by pair: the family is then never trained on.
    found = splits.fits(rules([], [("left-rail-list-top", "calm-blue"), ("left-rail-list-top", "warm-paper")]), two, looks)
    assert "they hold out left-rail-list-top with calm-blue and leave no visual preset in which left-rail-list-top is trained on" in found
    # One preset held out in every family: the preset is then never trained on.
    found = splits.fits(rules([], [("top-bar-list-left", "warm-paper"), ("left-rail-list-top", "warm-paper")]), two, looks)
    assert "they hold out top-bar-list-left with warm-paper and leave no layout family in which warm-paper is trained on" in found


def test_a_dataset_without_split_rules_has_no_splits_and_the_very_same_records(run, folder, manifest):
    """The same configuration without `splits`: no split anywhere in its
    manifest, and every record and image byte for byte what the dataset with
    rules has, so a record does not depend on the rules."""
    out = folder / "unsplit"
    result = run_cli("data", "generate", "--config", write_config(folder / "unsplit-config", small_config(splits=None)), "--out", out)
    assert result.returncode == 0, result.stderr
    assert "Split rules" not in result.stdout
    unsplit = json.loads((out / "manifest.json").read_text())
    assert "splits" not in unsplit
    assert not any("split" in entry or "near_duplicate_sha256" in entry for entry in unsplit["records"])
    assert [entry["id"] for entry in unsplit["records"]] == [entry["id"] for entry in manifest["records"]]
    # The record names the configuration by hash, and the two configurations differ, so the hash is set aside.
    for ours, theirs in zip(unsplit["records"], manifest["records"], strict=True):
        assert (ours["inputs_sha256"], ours["target_sha256"], ours["image"]) == (theirs["inputs_sha256"], theirs["target_sha256"], theirs["image"])
    # The committed pilot, which names no rules, has none either.
    pilot = json.loads(PILOT_MANIFEST.read_text())
    assert "splits" not in pilot and not any("split" in entry for entry in pilot["records"])


# --- the frozen rules ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def frozen() -> dict:
    rules = json.loads(FROZEN_RULES.read_text())
    layout = json.loads(LAYOUT.read_text())
    conditions = {name: family["design_condition"] for name, family in layout["families"].items()}
    presets = json.loads(FULL.read_text())["visual_presets"]
    held_pairs = {(pair["layout_family"], pair["visual_preset"]) for pair in rules["held_out_pairs"]}
    trained = [name for name in conditions if name not in rules["held_out_families"]]
    return {"rules": rules, "layout": layout, "conditions": conditions, "presets": presets, "held_pairs": held_pairs, "trained": trained}


def test_the_frozen_rules_hold_out_two_layout_families_and_leave_every_factor_value_to_train_on(frozen):
    conditions, trained = frozen["conditions"], frozen["trained"]
    first, second = frozen["rules"]["held_out_families"]
    # The two differ in every design factor, so between them they test two values of each.
    assert all(conditions[first][factor] != conditions[second][factor] for factor in frozen["layout"]["factors"])
    for factor, values in frozen["layout"]["factors"].items():
        families_of = {value: [name for name in trained if conditions[name][factor] == value] for value in values}
        assert all(families_of.values()), (factor, families_of)
        if factor in ("navigation_position", "panel_arrangement", "density", "grouping"):
            assert {len(names) for names in families_of.values()} == {2}, (factor, families_of)
    assert len(trained) == 6


def test_the_frozen_rules_hold_out_one_pair_for_each_trained_family_and_keep_shared_values_in_every_preset(frozen):
    conditions, trained, held_pairs, presets = (frozen[name] for name in ("conditions", "trained", "held_pairs", "presets"))
    assert sorted(family for family, _ in held_pairs) == sorted(trained)
    assert {preset for _, preset in held_pairs} == set(presets)
    assert all(sum(1 for family in trained if (family, preset) not in held_pairs) >= 4 for preset in presets)
    # A factor value that two or more trained families share is still trained on in every visual preset.
    for factor, values in frozen["layout"]["factors"].items():
        for value in values:
            sharing = [name for name in trained if conditions[name][factor] == value]
            if len(sharing) >= 2:
                for preset in presets:
                    assert any((family, preset) not in held_pairs for family in sharing), (factor, value, preset)


# --- the full dataset -------------------------------------------------------------------------


@pytest.fixture(scope="module")
def full() -> dict:
    return json.loads(FULL_MANIFEST.read_text())


def test_the_full_dataset_has_5000_to_20000_examples_and_its_manifest_names_its_configuration_and_the_frozen_rules(full):
    assert 5000 <= full["counts"]["records"] <= 20000
    assert len(full["records"]) == full["counts"]["records"]
    assert full["dataset"] == {"name": "full", "version": 1}
    assert full["configuration"]["sha256"] == sha256(FULL.read_bytes())
    assert full["generator"] == {"name": generator.GENERATOR_NAME, "version": generator.GENERATOR_VERSION}
    assert json.loads(FULL.read_text())["splits"] == "configs/splits/v1.json"
    # Frozen: the committed rules are the ones the dataset was split by.
    assert full["splits"]["rules"] == {"name": "core-ultra-splits", "version": 1, "file": "configs/splits/v1.json", "sha256": sha256(FROZEN_RULES.read_bytes())}
    assert full["counts"]["rejected"] == 0 and full["counts"]["coverage_gaps"] == 0


def test_the_full_configuration_deals_the_sessions_the_committed_manifest_lists(full):
    """Without generating the dataset: the sessions the configuration plans
    are the ones the manifest lists as run or as not run, each in the same
    layout family, visual preset and content length."""
    planned = {
        session.id: (session.scenario, session.layout_family, session.visual_preset, session.content_length)
        for session in generator.sessions(generator.load_config(FULL))
    }
    listed = {
        session["id"]: (session["scenario"], session["layout_family"], session["visual_preset"], session["content_length"])
        for session in [*full["sessions"], *full["sessions_refused"]]
    }
    assert planned == listed
    assert {entry["session"] for entry in full["records"]} == {session["id"] for session in full["sessions"]}


def test_every_scenario_of_the_full_dataset_meets_every_layout_family_and_every_visual_preset(full):
    config = json.loads(FULL.read_text())
    families_of, presets_of = defaultdict(set), defaultdict(set)
    for session in full["sessions"]:
        families_of[session["scenario"]].add(session["layout_family"])
        presets_of[session["scenario"]].add(session["visual_preset"])
    assert set(families_of) == set(config["scenarios"])
    assert all(families == set(config["layout_families"]) for families in families_of.values())
    assert all(presets == set(config["visual_presets"]) for presets in presets_of.values())
    # Every pair of layout family and visual preset is in the dataset, in several viewport sizes.
    sizes = defaultdict(set)
    for session in full["sessions"]:
        sizes[(session["layout_family"], session["visual_preset"])].add((session["viewport"]["width"], session["viewport"]["height"]))
    assert len(sizes) == 32 and min(len(given) for given in sizes.values()) >= 3

    # One session of every scenario is planned in every pair. The ones that are
    # missing are exactly the sessions the manifest lists as not run.
    met = Counter((session["scenario"], session["layout_family"], session["visual_preset"]) for session in full["sessions"])
    missed = Counter((session["scenario"], session["layout_family"], session["visual_preset"]) for session in full["sessions_refused"])
    every = {(scenario, family, preset) for scenario in config["scenarios"] for family in config["layout_families"] for preset in config["visual_presets"]}
    assert set(met) | set(missed) == every and not set(met) & set(missed)
    assert set(met.values()) == {1} and set(missed.values()) == {1}
    assert len(met) == full["counts"]["sessions"] == 540 and len(missed) == full["counts"]["sessions_refused"] == 4
    assert {family for _, family, _ in missed} == {"top-bar-list-top"}


def test_the_full_dataset_is_split_as_the_frozen_rules_say_and_nothing_held_out_is_trained_on(full, frozen):
    rules = frozen["rules"]
    expected = expected_splits(rules, full["records"])
    assert all(entry["split"] == expected[design_of(entry)] for entry in full["records"])

    by_split = defaultdict(list)
    for entry in full["records"]:
        by_split[entry["split"]].append(entry)
    assert all(by_split[split] for split in NAMES)
    for split in ("train", "validation", "test"):
        assert not {entry["layout_family"] for entry in by_split[split]} & set(rules["held_out_families"])
        assert not {(entry["layout_family"], entry["visual_preset"]) for entry in by_split[split]} & frozen["held_pairs"]
    assert {entry["layout_family"] for entry in by_split["held-out-families"]} == set(rules["held_out_families"])
    assert {(entry["layout_family"], entry["visual_preset"]) for entry in by_split["held-out-pairs"]} == frozen["held_pairs"]
    # Every pair that is trained on is also validated and tested, in a viewport size it is not trained in.
    trained_pairs = {(entry["layout_family"], entry["visual_preset"]) for entry in by_split["train"]}
    assert len(trained_pairs) == 18
    for split in ("validation", "test"):
        assert {(entry["layout_family"], entry["visual_preset"]) for entry in by_split[split]} == trained_pairs
    assert not {design_of(entry) for entry in by_split["train"]} & {design_of(entry) for split in NAMES[1:] for entry in by_split[split]}


def test_the_full_manifest_lists_what_the_held_out_families_and_pairs_keep_from_training(full, frozen):
    never = full["splits"]["never_trained_on"]
    conditions, trained, held_pairs = frozen["conditions"], frozen["trained"], frozen["held_pairs"]
    # Every factor value is still in a trained family.
    assert never["factor_values"] == []
    # Each pair of values listed for a held-out family is one no trained family has, and none is left out.
    for family in frozen["rules"]["held_out_families"]:
        items = sorted(conditions[family].items())
        own = {(a, b) for index, a in enumerate(items) for b in items[index + 1 :]}
        unseen = {(a, b) for a, b in own if not any(conditions[name][a[0]] == a[1] and conditions[name][b[0]] == b[1] for name in trained)}
        assert never["factor_value_pairs"][family] == sorted(f"{a[0]} {a[1]} with {b[0]} {b[1]}" for a, b in unseen)
        assert unseen
    # The pairings of a preset with a value that only one trained family has, where that family's held-out pair takes the preset.
    lonely = set()
    for family, preset in held_pairs:
        for factor, value in conditions[family].items():
            if not any(conditions[name][factor] == value and (name, preset) not in held_pairs for name in trained):
                lonely.add(f"{preset} with {factor} {value}")
    assert never["visual_preset_with_factor_value"] == sorted(lonely) and len(lonely) == 3


def test_no_session_application_state_or_listed_duplicate_of_the_full_dataset_is_divided(full):
    """From the manifest alone: its session, application state, input hash and
    near-duplicate hash of every record. `data check` reads the same from the
    record files of the written dataset."""
    for key in ("session", "application_state", "inputs_sha256", "near_duplicate_sha256"):
        split_of = {}
        for entry in full["records"]:
            assert split_of.setdefault(entry[key], entry["split"]) == entry["split"], (key, entry["id"])
    assert all(counted["groups_divided_between_splits"] == 0 for counted in full["splits"]["related_records"].values())
    # The rule is not idle: records of different sessions do share model inputs.
    assert full["splits"]["related_records"]["identical_inputs"]["records_in_such_groups"] > 0


def test_the_stress_test_set_of_the_full_dataset_is_in_no_split(full):
    stress = full["stress_tests"]
    assert stress["set"] == "stress-test" and stress["training_target"] is False and len(stress["records"]) == 20
    assert not any("split" in entry for entry in stress["records"])
    assert not {entry["id"] for entry in stress["records"]} & {entry["id"] for entry in full["records"]}
    assert full["splits"]["stress_tests"] == {"split": None, "records_in_a_split": 0}


def test_git_keeps_the_full_manifest_and_the_rules_and_ignores_the_data():
    def ignored(path: str) -> bool:
        return subprocess.run(["git", "check-ignore", "-q", path], cwd=REPO_ROOT).returncode == 0

    dataset = "artifacts/datasets/full-v1"
    assert generator.default_out(generator.load_config(FULL)).as_posix() == dataset
    assert ignored(f"{dataset}/records/quick-note-0.000.json") and ignored(f"{dataset}/images/quick-note-0.000.png")
    assert not ignored(f"{dataset}/manifest.json") and not ignored("configs/splits/v1.json")
    for kept in (f"{dataset}/manifest.json", "configs/splits/v1.json", "configs/data/full-v1.json"):
        assert subprocess.run(["git", "ls-files", "--error-unmatch", kept], cwd=REPO_ROOT, capture_output=True).returncode == 0, kept
