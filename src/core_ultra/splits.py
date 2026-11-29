"""Split rules: which split every dataset record belongs to, fixed before training.

A dataset configuration may name split rules (`configs/splits/v1.json`).
`data generate` then gives every dataset record one split, written in the
manifest beside the record's hashes, and `data check` proves on the written
dataset that nothing related is divided between two splits.

The five splits:

| Split | Holds | Used for |
| --- | --- | --- |
| `train` | What is left when the four below are taken out. | Training. |
| `validation` | For each pair of layout family and visual preset that is trained on, every record of one viewport size. | Choosing between checkpoints and settings. |
| `test` | For each such pair, every record of another viewport size. | The result on designs like the trained ones. |
| `held-out-pairs` | Every record of the selected pairs of layout family and visual preset. | The harder result: a family and a preset each seen, never together. |
| `held-out-families` | Every record of the held-out layout families. | The harder result: an arrangement never seen. |

`train` and `validation` are the training splits. The other three are opened
to measure a result and for nothing else. The stress-test set is in no split.

The unit. A design is one layout family in one visual preset at one viewport
size. A record's split is decided by its design and by nothing else of the
record: all records of one design share a split. That is the smallest unit
that keeps related records together.
Every scripted session starts from the same empty application, so two sessions
in one design begin with the very same model inputs, and a split by session
would put identical examples on both sides.

What counts as related. Four relations, each of which the check proves
undivided without relying on the unit. It reads all four from the record
files, and holds the manifest's entry of every record to its file:

- one scripted session: one run of the application;
- one application state: the same state under different pointer states;
- identical model inputs;
- near-duplicates: model inputs that are equal once the length and the
  measured width of every bound element's text are left out. Such records
  show the same bound elements in the same states in the same design, with
  other text.

Which viewport size of a pair goes to `test` and which to `validation` is
ranked by the SHA-256 of `<seed>/<family>/<preset>/<width>x<height>`, the
sizes written as Python writes a float (`960.0x540.0`), among the sizes the
pair's sessions were given in this dataset. The first goes to `test` and the
second to `validation`, as long as one size is left to train on: a pair with
two sizes gives `test` only, and a pair with one gives neither. So the same
rules can put a design in another split in another dataset, one that gives
the pair other sizes; within a dataset a design has one split.

    rules = load("configs/splits/v1.json")
    assignment = assign(rules, designs)          # {(family, preset, viewport): split}
    problems(manifest, records_by_id, rules)     # [] when nothing is divided

A changed rule is a new version of the rules file, never an edit to one a
dataset was generated with: the dataset's manifest names the file by hash.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TRAIN = "train"
VALIDATION = "validation"
TEST = "test"
HELD_OUT_PAIRS = "held-out-pairs"
HELD_OUT_FAMILIES = "held-out-families"
SPLITS = (TRAIN, VALIDATION, TEST, HELD_OUT_PAIRS, HELD_OUT_FAMILIES)
TRAINING_SPLITS = (TRAIN, VALIDATION)
UNIT = ("layout_family", "visual_preset", "viewport")
RELATIONS = ("session", "application_state", "identical_inputs", "near_duplicate")
NEAR_DUPLICATE_IGNORES = ("text_length", "text_width")

_FIELDS = ("kind", "name", "version", "note", "seed", "held_out_families", "held_out_pairs")
_NAME = re.compile(r"[a-z][a-z0-9]*(-[a-z0-9]+)*")
_SHOWN = 5

Design = tuple[str, str, tuple[float, float]]


class SplitRulesError(ValueError):
    """The split rules cannot be used. `problems` lists why."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = tuple(problems)
        super().__init__("; ".join(problems))


@dataclass(frozen=True)
class SplitRules:
    name: str
    version: int
    sha256: str
    seed: int
    held_out_families: tuple[str, ...]
    held_out_pairs: tuple[tuple[str, str], ...]


def load(path: str | Path) -> SplitRules:
    try:
        data = Path(path).read_bytes()
    except FileNotFoundError:
        raise SplitRulesError([f"{path} does not exist"]) from None
    except OSError as error:
        raise SplitRulesError([f"{path} cannot be read: {error.strerror or error}"]) from None
    return parse(data)


def parse(data: bytes) -> SplitRules:
    """The split rules in these bytes. Raises `SplitRulesError` with every problem."""
    try:
        raw = json.loads(data)
    except (ValueError, RecursionError) as error:
        raise SplitRulesError([f"it is not valid JSON: {error}"]) from None
    if not isinstance(raw, dict) or raw.get("kind") != "split-rules":
        raise SplitRulesError(['it is not an object of kind "split-rules"'])
    problems = [f"{name!r} is not a field of split rules" for name in sorted(set(raw) - set(_FIELDS), key=str)]
    problems += [f"{name} is missing" for name in _FIELDS if name not in raw and name != "note"]
    if problems:
        raise SplitRulesError(problems)

    if not isinstance(raw["name"], str) or not _NAME.fullmatch(raw["name"]):
        problems.append("name is not lower-case words joined by hyphens")
    for field in ("version", "seed"):
        if not isinstance(raw[field], int) or isinstance(raw[field], bool) or raw[field] < 0:
            problems.append(f"{field} is not a whole number at or above zero")

    families = raw["held_out_families"]
    if not isinstance(families, list) or not all(isinstance(name, str) and name for name in families) or len(set(families)) != len(families):
        problems.append("held_out_families is not a list of different layout families")
        families = []
    pairs = raw["held_out_pairs"]
    sound = isinstance(pairs, list) and all(
        isinstance(pair, dict) and set(pair) == set(UNIT[:2]) and all(isinstance(pair[name], str) and pair[name] for name in UNIT[:2])
        for pair in pairs
    )
    if not sound:
        problems.append("held_out_pairs is not a list of {layout_family, visual_preset}")
        pairs = []
    named = [(pair["layout_family"], pair["visual_preset"]) for pair in pairs]
    if len(set(named)) != len(named):
        problems.append("held_out_pairs names a pair twice")
    for family, preset in named:
        if family in families:
            problems.append(f"held_out_pairs: {family} with {preset} is already held out with its whole layout family")
    if problems:
        raise SplitRulesError(problems)
    return SplitRules(
        name=raw["name"],
        version=raw["version"],
        sha256=hashlib.sha256(data).hexdigest(),
        seed=raw["seed"],
        held_out_families=tuple(families),
        held_out_pairs=tuple(named),
    )


def fits(rules: SplitRules, layout_families: Sequence[str], visual_presets: Sequence[str]) -> list[str]:
    """Every way the rules do not fit a dataset of these layout families and
    visual presets: they hold out something the dataset does not have, or
    leave no family to train on."""
    problems = [f"they hold out the layout family {name!r}, which the dataset does not have" for name in rules.held_out_families if name not in layout_families]
    for family, preset in rules.held_out_pairs:
        if family not in layout_families or preset not in visual_presets:
            problems.append(f"they hold out {family} with {preset}, a pair the dataset does not have")
    trained = [
        (family, preset)
        for family in layout_families
        for preset in visual_presets
        if family not in rules.held_out_families and (family, preset) not in rules.held_out_pairs
    ]
    if not trained:
        problems.append("they leave no pair of layout family and visual preset to train on")
    for family, preset in rules.held_out_pairs:
        if family in layout_families and preset in visual_presets:
            if not any(other == family for other, _ in trained):
                problems.append(f"they hold out {family} with {preset} and leave no visual preset in which {family} is trained on")
            if not any(other == preset for _, other in trained):
                problems.append(f"they hold out {family} with {preset} and leave no layout family in which {preset} is trained on")
    return problems


def assign(rules: SplitRules, designs: Iterable[Design]) -> dict[Design, str]:
    """The split of every design, a design being a layout family, a visual
    preset and a viewport size that some scripted session was given."""
    sizes: dict[tuple[str, str], set[tuple[float, float]]] = defaultdict(set)
    for family, preset, viewport in designs:
        sizes[(family, preset)].add((float(viewport[0]), float(viewport[1])))

    assignment: dict[Design, str] = {}
    for (family, preset), given in sizes.items():
        if family in rules.held_out_families:
            held = dict.fromkeys(given, HELD_OUT_FAMILIES)
        elif (family, preset) in rules.held_out_pairs:
            held = dict.fromkeys(given, HELD_OUT_PAIRS)
        else:
            ranked = sorted(given, key=lambda viewport: _rank(rules.seed, family, preset, viewport))
            held = dict.fromkeys(ranked, TRAIN)
            # One size is always left to train on.
            if len(ranked) >= 2:
                held[ranked[0]] = TEST
            if len(ranked) >= 3:
                held[ranked[1]] = VALIDATION
        for viewport, split in held.items():
            assignment[(family, preset, viewport)] = split
    return assignment


def _rank(seed: int, family: str, preset: str, viewport: tuple[float, float]) -> str:
    return hashlib.sha256(f"{seed}/{family}/{preset}/{float(viewport[0])!r}x{float(viewport[1])!r}".encode()).hexdigest()


def design_of(entry: Mapping[str, Any]) -> Design:
    """The design of a record, from its entry in the manifest."""
    return (entry["layout_family"], entry["visual_preset"], (float(entry["viewport"]["width"]), float(entry["viewport"]["height"])))


def identical_key(inputs: Any) -> str:
    """One hash for all model inputs that are equal."""
    return _canonical_sha256(inputs)


def near_duplicate_key(inputs: Mapping[str, Any]) -> str:
    """One hash for all model inputs that are near-duplicates: equal once the
    length and the measured width of every bound element's text are left out."""
    stripped = {
        **inputs,
        "bound_elements": [
            {name: value for name, value in element.items() if name not in NEAR_DUPLICATE_IGNORES} for element in inputs["bound_elements"]
        ],
    }
    return _canonical_sha256(stripped)


# --- the check -------------------------------------------------------------------


def problems(manifest: Mapping[str, Any], records: Mapping[str, Any], rules: SplitRules) -> list[str]:
    """Every way the splits a manifest gives are not the ones the rules give,
    or divide records that are related. `records` holds every dataset record
    of the dataset, by id, as its file has it.

    An empty list means: every record is in exactly the split the rules put
    its design in, no scripted session, application state, group of identical
    model inputs or group of near-duplicates is in two splits, no held-out
    layout family or pair is in another split, and no stress test is in a
    split. What a record's design is and what it is related to is read from
    the record, and the manifest's entry must say the same.
    """
    stated = manifest.get("splits") if isinstance(manifest, Mapping) else None
    if not isinstance(stated, Mapping):
        return ["the manifest has no splits"]
    try:
        return _problems(manifest, stated, records, rules)
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as error:
        return [f"the manifest's splits cannot be read: {error!r}"]


def _problems(manifest: Mapping[str, Any], stated: Mapping[str, Any], records: Mapping[str, Any], rules: SplitRules) -> list[str]:
    found: list[str] = []
    entries = manifest["records"]
    named = stated["rules"]
    if named["sha256"] != rules.sha256:
        found.append(f"the manifest names split rules with the hash {named['sha256']}; the rules given have {rules.sha256}")

    split_of: dict[str, str] = {}
    for entry in entries:
        split = entry.get("split")
        if split not in SPLITS:
            found.append(f"record {entry['id']} is in no split" if split is None else f"record {entry['id']} is in {split!r}, which is not a split")
        else:
            split_of[entry["id"]] = split
    stress = manifest["stress_tests"]["records"]
    for entry in stress:
        if entry.get("split") is not None:
            found.append(f"stress test {entry['id']} is in the split {entry['split']}; the stress-test set is in no split")
    if stated["stress_tests"] != {"split": None, "records_in_a_split": sum(1 for entry in stress if entry.get("split") is not None)} or stated["stress_tests"]["records_in_a_split"]:
        found.append("the manifest does not say that the stress-test set is in no split")

    # What each record is, read from its file; the manifest's entry must agree.
    designs: dict[str, Design] = {}
    groups: dict[str, dict[str, list[str]]] = {relation: defaultdict(list) for relation in RELATIONS}
    for entry in entries:
        record_id = entry["id"]
        record = records.get(record_id)
        try:
            inputs, diagnostics = record["inputs"], record["diagnostics"]
            design = (diagnostics["layout_family"], diagnostics["visual_preset"], (float(inputs["viewport"]["width"]), float(inputs["viewport"]["height"])))
            session, state = diagnostics["related"]["session"], diagnostics["related"]["application_state"]
            identical, near = identical_key(inputs), near_duplicate_key(inputs)
        except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
            found.append(f"record {record_id} cannot be read, so what it is related to cannot be found")
            continue
        if design_of(entry) != design or entry["session"] != session or entry["application_state"] != state:
            found.append(f"record {record_id}: the manifest's entry does not give the session, application state and design its record has")
        if entry.get("near_duplicate_sha256") != near:
            found.append(f"record {record_id}: the manifest's near-duplicate hash is not the one its model inputs give")
        designs[record_id] = design
        for relation, key in zip(RELATIONS, (session, state, identical, near), strict=True):
            groups[relation][key].append(record_id)

    # 1. Every record is where the rules put its design.
    assignment = assign(rules, designs.values())
    for record_id, design in designs.items():
        expected = assignment[design]
        if record_id in split_of and split_of[record_id] != expected:
            found.append(f"record {record_id} is in {split_of[record_id]}; the split rules put {_design_name(design)} in {expected}")

    # 2. Nothing held out is in another split. The rules alone decide this, so
    # it is said apart from a record that is merely misplaced.
    for record_id, (family, preset, _) in designs.items():
        split = split_of.get(record_id)
        if split is None:
            continue
        if family in rules.held_out_families and split != HELD_OUT_FAMILIES:
            found.append(f"leak: record {record_id} is of the held-out layout family {family} and is in {split}")
        elif (family, preset) in rules.held_out_pairs and split != HELD_OUT_PAIRS:
            found.append(f"leak: record {record_id} is of the held-out pair {family} with {preset} and is in {split}")

    # 3. Nothing related is divided.
    words = {
        "session": "the records of the scripted session {key}",
        "application_state": "the records of the application state {key}",
        "identical_inputs": "records with identical model inputs",
        "near_duplicate": "near-duplicate records",
    }
    for relation in RELATIONS:
        divided = []
        for key, members in groups[relation].items():
            held = defaultdict(list)
            for record_id in members:
                if record_id in split_of:
                    held[split_of[record_id]].append(record_id)
            if len(held) > 1:
                where = ", ".join(f"{ids[0]} in {split}" for split, ids in sorted(held.items()))
                divided.append(f"leak: {words[relation].format(key=key)} are divided between splits ({where})")
        found += divided[:_SHOWN]
        if len(divided) > _SHOWN:
            found.append(f"leak: and {len(divided) - _SHOWN} more groups related by {relation.replace('_', ' ')} are divided")

    # 4. The counts are the records'.
    counted = dict(sorted(Counter(split_of.values()).items()))
    recorded = dict(sorted((split, count["records"]) for split, count in stated["counts"].items() if count["records"]))
    if recorded != counted:
        found.append(f"the manifest counts {recorded} records in the splits; the records give {counted}")
    return found


# --- the summary a manifest carries ------------------------------------------------


def summary(
    rules: SplitRules,
    rules_file: str,
    entries: Sequence[Mapping[str, Any]],
    facets: Mapping[str, Mapping[str, Any]],
    conditions: Mapping[str, Mapping[str, str]],
    presets: Sequence[str],
    stress: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """What a manifest says about its splits. `entries` are the manifest's
    record entries, each with its `split`, `near_duplicate_sha256` and
    `inputs_sha256`; `facets` gives, for each record id, its content length,
    its density and the element states it shows; `conditions` gives the design
    condition of every layout family of the dataset; `stress` are the
    manifest's entries of the stress-test set."""
    by_split: dict[str, list[Mapping[str, Any]]] = {split: [] for split in SPLITS}
    for entry in entries:
        by_split[entry["split"]].append(entry)

    def by(value: Any) -> dict[str, dict[str, int]]:
        return {split: dict(sorted(Counter(value(entry) for entry in held).items())) for split, held in by_split.items()}

    def states(held: Sequence[Mapping[str, Any]]) -> dict[str, int]:
        return dict(sorted(Counter(state for entry in held for state in facets[entry["id"]]["element_states"]).items()))

    related = {}
    for relation, key in (
        ("session", "session"),
        ("application_state", "application_state"),
        ("identical_inputs", "inputs_sha256"),
        ("near_duplicate", "near_duplicate_sha256"),
    ):
        groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for entry in entries:
            groups[entry[key]].append(entry)
        shared = [members for members in groups.values() if len({entry["session"] for entry in members}) > 1]
        related[relation] = {
            "groups": len(groups),
            # Groups whose records come from more than one scripted session,
            # and so would be divided by a split made session by session.
            "groups_in_more_than_one_session": len(shared),
            "records_in_such_groups": sum(len(members) for members in shared),
            "groups_divided_between_splits": sum(1 for members in groups.values() if len({entry["split"] for entry in members}) > 1),
        }

    designs = sorted({design_of(entry) for entry in entries})
    assignment = assign(rules, designs)
    trained = sorted({family for family, _, _ in designs if family not in rules.held_out_families})
    return {
        "rules": {"name": rules.name, "version": rules.version, "file": rules_file, "sha256": rules.sha256},
        "splits": list(SPLITS),
        "training_splits": list(TRAINING_SPLITS),
        "unit": list(UNIT),
        "related": list(RELATIONS),
        "near_duplicate_ignores": list(NEAR_DUPLICATE_IGNORES),
        "held_out_families": list(rules.held_out_families),
        "held_out_pairs": [{"layout_family": family, "visual_preset": preset} for family, preset in rules.held_out_pairs],
        "held_out_viewports": [
            {"layout_family": family, "visual_preset": preset, "viewport": {"width": viewport[0], "height": viewport[1]}, "split": assignment[(family, preset, viewport)]}
            for family, preset, viewport in designs
            if assignment[(family, preset, viewport)] in (VALIDATION, TEST)
        ],
        "counts": {
            split: {
                "records": len(held),
                "sessions": len({entry["session"] for entry in held}),
                "application_states": len({entry["application_state"] for entry in held}),
                "designs": len({design_of(entry) for entry in held}),
            }
            for split, held in by_split.items()
        },
        "by_layout_family": by(lambda entry: entry["layout_family"]),
        "by_visual_preset": by(lambda entry: entry["visual_preset"]),
        "by_viewport": by(lambda entry: f"{entry['viewport']['width']:g} by {entry['viewport']['height']:g}"),
        "by_density": by(lambda entry: facets[entry["id"]]["density"]),
        "by_content_length": by(lambda entry: str(facets[entry["id"]]["content_length"])),
        # A record counts under every element state it shows.
        "by_element_state": {split: states(held) for split, held in by_split.items()},
        "related_records": related,
        "never_trained_on": never_trained_on(rules, conditions, trained, presets),
        # Deliberately difficult or broken examples are no dataset records and are in no split.
        "stress_tests": {"split": None, "records_in_a_split": sum(1 for entry in stress if entry.get("split") is not None)},
    }


def never_trained_on(
    rules: SplitRules, conditions: Mapping[str, Mapping[str, str]], trained: Sequence[str], presets: Sequence[str]
) -> dict[str, Any]:
    """What holding families and pairs out keeps from training besides the
    families and pairs themselves: the factor values, the pairs of factor
    values and the pairings of a visual preset with a factor value that a
    held-out family or pair shows and no pair that is trained on does."""
    trained_pairs = [(family, preset) for family in trained for preset in presets if (family, preset) not in rules.held_out_pairs]
    trained_families = sorted({family for family, _ in trained_pairs})

    def values(family: str) -> set[tuple[str, str]]:
        return set(conditions[family].items())

    def value_pairs(family: str) -> set[tuple[tuple[str, str], tuple[str, str]]]:
        items = sorted(conditions[family].items())
        return {(first, second) for index, first in enumerate(items) for second in items[index + 1 :]}

    seen_values = set().union(*(values(family) for family in trained_families)) if trained_families else set()
    seen_value_pairs = set().union(*(value_pairs(family) for family in trained_families)) if trained_families else set()
    seen_with_preset = {(preset, value) for family, preset in trained_pairs for value in values(family)}

    held_families = [family for family in rules.held_out_families if family in conditions]
    held_pairs = [(family, preset) for family in held_families for preset in presets] + [pair for pair in rules.held_out_pairs if pair[0] in conditions]
    return {
        "factor_values": sorted(f"{factor} {value}" for factor, value in set().union(*(values(family) for family in held_families), set()) - seen_values),
        "factor_value_pairs": {
            family: sorted(f"{a[0]} {a[1]} with {b[0]} {b[1]}" for a, b in value_pairs(family) - seen_value_pairs) for family in held_families
        },
        "visual_preset_with_factor_value": sorted(
            {f"{preset} with {factor} {value}" for family, preset in held_pairs for factor, value in values(family) if (preset, (factor, value)) not in seen_with_preset}
        ),
    }


def to_text(stated: Mapping[str, Any]) -> str:
    """The splits of a manifest as lines for a person."""
    rules = stated["rules"]
    lines = [f"Split rules        {rules['name']} ({rules['file']}), SHA-256 {rules['sha256']}"]
    for split in stated["splits"]:
        count = stated["counts"][split]
        lines.append(f"  {split:<18} {count['records']:>6} records, {count['sessions']:>4} sessions, {count['designs']:>4} designs")
    related = stated["related_records"]
    divided = sum(related[relation]["groups_divided_between_splits"] for relation in stated["related"])
    lines.append(
        f"Related records    {related['near_duplicate']['records_in_such_groups']} have a near-duplicate in another session, "
        f"{related['identical_inputs']['records_in_such_groups']} of them with identical model inputs; divided between splits: {divided}"
    )
    lines.append("Stress-test set    in no split")
    return "\n".join(lines) + "\n"


def _design_name(design: Design) -> str:
    family, preset, viewport = design
    return f"{family} with {preset} at {viewport[0]:g} by {viewport[1]:g}"


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
