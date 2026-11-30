"""`report`: the arms' rows, side by side, from evaluation records on disk.

`report` measures nothing. It is given evaluation records, the files
`evaluate` wrote, and lays out one row for each: the arm its checkpoint was
trained in, what that training run cost, and what the evaluation measured. No
model, renderer or tensor library is loaded here.

Real outputs only. A row is built from an evaluation record only when the
record leads back, hash by hash, to files that are there:

    the evaluation record
      -> its doctor record, under the records folder
      -> its checkpoint's manifest, under the checkpoints folder
           -> the training record that manifest names
                -> that run's loss log

A file that is missing, or is not the one named by hash, stops the report
(`SourceError`): nothing is written. Every row names its evaluation record
and its training record by hash, so a number in a report can be found again
in the file it came from. The weights are not read; a checkpoint's manifest
is committed and its weights are not.

Arms. A checkpoint whose manifest lists the render loss among its losses is of
the structure-plus-render arm; one trained on the structure loss alone is of
the structure-only arm. A report needs both, and needs both for every dataset
and split it is given.

No claim. The rows are laid side by side and nothing is concluded from them
here. Whether the render loss earned its cost is decided by the spec's rule,
on layout families held out whole, against the spread between seeds; this
module only says how many runs each arm has and whether the records were held
out.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

KIND = "report"
SCHEMA_VERSION = 1
LABEL = "synthetic-domain result"
DEFAULT_RECORDS_ROOT = Path("records")
DEFAULT_CHECKPOINTS_ROOT = Path("artifacts") / "checkpoints"
REPORTS_DIR = Path("reports")
MANIFEST_NAME = "manifest.json"
STRUCTURE_ONLY = "structure-only"
STRUCTURE_PLUS_RENDER = "structure-plus-render"
ARMS = (STRUCTURE_ONLY, STRUCTURE_PLUS_RENDER)
# What a row copies of an evaluation's row for all the records.
METRICS = ("validity", "fidelity", "text", "hit_targets", "alignment", "repetition", "latency")
STRUCTURE_FIELDS = ("records", "structure_loss", "terms", "choices_right", "every_choice_right", "largest_box_error")

NO_CLAIM = (
    "Nothing is claimed from these rows. An advantage for the structure-plus-render arm is claimed only on layout families "
    "held out whole, when the gap between the arms exceeds the spread between seeds; this report lays the rows side by side "
    "and says how many runs each arm has and whether the records were held out."
)


class SourceError(ValueError):
    """The files given are not evaluation records a report can be built from. `problems` lists why."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = tuple(problems)
        super().__init__("; ".join(self.problems))


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read(path: Path) -> tuple[bytes, Any] | None:
    try:
        data = path.read_bytes()
        return data, json.loads(data)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None


def _is_evaluation(record: Any) -> bool:
    try:
        return (
            record["kind"] == "evaluation"
            and record["schema_version"] == 1
            and record["rows"][0]["dimension"] == "all"
            and isinstance(record["ablation"]["rows"], list)
            and all(name in record for name in ("label", "doctor", "checkpoint", "dataset", "tied_to", "created_at"))
        )
    except (KeyError, IndexError, TypeError):
        return False


def arm_of(losses: Sequence[str]) -> str:
    """The arm a training run belongs to, from the losses it was trained on."""
    return STRUCTURE_PLUS_RENDER if "render" in losses else STRUCTURE_ONLY


def _row(path: Path, records_root: Path, checkpoints_root: Path) -> dict[str, Any]:
    """One row, from one evaluation record and the files it leads back to.
    Raises `SourceError` with every break in that chain."""
    found = _read(path)
    if found is None or not _is_evaluation(found[1]):
        raise SourceError([f"{path} is not an evaluation record: `evaluate` writes one under records/evaluations"])
    data, evaluation = found
    problems = []

    doctor_path = records_root / evaluation["doctor"]["record"]
    try:
        if _sha256(doctor_path.read_bytes()) != evaluation["doctor"]["sha256"]:
            problems.append(f"{path.name}: its doctor record, {doctor_path}, is not the file the evaluation names by hash")
    except OSError:
        problems.append(f"{path.name}: its doctor record, {doctor_path}, cannot be read")

    checkpoint = evaluation["checkpoint"]
    manifest_path = checkpoints_root / checkpoint["run"] / MANIFEST_NAME
    manifest = _read(manifest_path)
    trained: Any = None
    training_path = Path()
    training_data = b""
    if manifest is None:
        problems.append(f"{path.name}: the manifest of its checkpoint, {manifest_path}, cannot be read")
    elif _sha256(manifest[0]) != checkpoint["manifest_sha256"]:
        problems.append(f"{path.name}: the manifest of its checkpoint, {manifest_path}, is not the one the evaluation names by hash")
    else:
        training_path = records_root / manifest[1]["training"]["record"]
        found = _read(training_path)
        if found is None or not isinstance(found[1], dict) or found[1].get("kind") != "training-run":
            problems.append(f"{path.name}: the training record its checkpoint names, {training_path}, cannot be read as one")
        elif found[1]["checkpoint"]["manifest_sha256"] != checkpoint["manifest_sha256"] or found[1]["checkpoint"]["sha256"] != checkpoint["sha256"]:
            problems.append(f"{path.name}: the training record its checkpoint names, {training_path}, is of another checkpoint")
        else:
            training_data, trained = found
            log_path = records_root / trained["loss_log"]["file"]
            try:
                if _sha256(log_path.read_bytes()) != trained["loss_log"]["sha256"]:
                    problems.append(f"{path.name}: the loss log of its training run, {log_path}, is not the file its training record names by hash")
            except OSError:
                problems.append(f"{path.name}: the loss log of its training run, {log_path}, cannot be read")
    if problems:
        raise SourceError(problems)

    everything, ablated = evaluation["rows"][0], evaluation["ablation"]["rows"][0]
    dataset = evaluation["dataset"]
    try:
        relative = path.resolve().relative_to(records_root.resolve()).as_posix()
    except ValueError:
        relative = path.name
    memory, timing = trained["memory"], trained["timing"]
    return {
        "arm": arm_of(checkpoint["training"]["losses"]),
        "checkpoint": {"run": checkpoint["run"], "sha256": checkpoint["sha256"]},
        "training": {
            # Relative to the records folder.
            "record": manifest[1]["training"]["record"],
            "sha256": _sha256(training_data),
            "configuration": dict(checkpoint["training"]["configuration"]),
            "seed": checkpoint["training"]["seed"],
            "losses": list(checkpoint["training"]["losses"]),
            "loss_weights": trained["total_loss"]["weights"],
            "started_from": trained["started_from"],
            "device": trained["device"],
            "environment_id": trained["doctor"]["environment_id"],
            "parameters": checkpoint["parameters"],
            "steps": trained.get("steps_taken", trained["steps"]),
            "steps_configured": trained["steps"],
            "completed": trained.get("completed", True),
            "stopped": trained.get("stopped"),
            "times_resumed": len(trained.get("resumed", [])),
            "records_per_step": trained["records_per_step"],
            "elapsed_seconds": timing["elapsed_seconds"],
            "median_step_seconds": timing["median_step_seconds"],
            "process_peak_footprint_bytes": memory["process_peak_footprint_bytes"],
            "apple_gpu_peak_driver_allocated_bytes": memory["apple_gpu_peak_driver_allocated_bytes"],
            "fit": {name: trained["fit"][name] for name in ("structure_loss", "render_loss", "passed") if name in trained["fit"]},
        },
        "evaluation": {
            # Relative to the records folder.
            "record": relative,
            "sha256": _sha256(data),
            "created_at": evaluation["created_at"],
            "environment_id": evaluation["doctor"]["environment_id"],
            "doctor": evaluation["doctor"]["record"],
            "device": evaluation["tied_to"]["hardware"]["device"],
            "configuration": {"name": evaluation["config"]["name"], "version": evaluation["config"]["version"], "sha256": evaluation["config_sha256"]},
            "rendering_mode": evaluation["rendering_mode"],
            "label": evaluation["label"],
        },
        "dataset": {
            "name": dataset["name"],
            "version": dataset["version"],
            "manifest_sha256": dataset["manifest_sha256"],
            "split": evaluation["tied_to"]["split"],
            "records": dataset["records"],
            "held_out": dataset["held_out"],
            "held_out_because": dataset["held_out_because"],
            "opened_to_measure_a_result": dataset["opened_to_measure_a_result"],
        },
        "seeds": dict(evaluation["tied_to"]["seeds"]),
        "metrics": {name: everything[name] for name in METRICS} | {"structure": {name: everything["structure"][name] for name in STRUCTURE_FIELDS if name in everything["structure"]}},
        "ablation": {
            "weights": evaluation["ablation"]["weights"],
            "seed": evaluation["ablation"]["seed"],
            "validity": ablated["validity"],
            "fidelity": ablated["fidelity"],
            "structure_loss": ablated["structure"].get("structure_loss"),
        },
        "breakdown": [
            {
                "dimension": part["dimension"],
                "value": part["value"],
                "records": part["records"],
                "asked": part["validity"]["asked"],
                "not_asked": part["validity"]["not_asked"],
                "valid": part["validity"]["valid"],
                "valid_as_written": part["validity"]["valid_as_written"],
                "fidelity_mean": part["fidelity"].get("mean"),
                "structure_loss": part["structure"].get("structure_loss"),
            }
            for part in evaluation["rows"][1:]
        ],
    }


def build(evaluations: Sequence[str | Path], records_root: Path = DEFAULT_RECORDS_ROOT, checkpoints_root: Path = DEFAULT_CHECKPOINTS_ROOT) -> dict[str, Any]:
    """The report of these evaluation records. Raises `SourceError` unless
    every one leads back to its files and both arms were measured on every
    dataset and split among them."""
    rows, problems = [], []
    for path in dict.fromkeys(Path(given) for given in evaluations):
        try:
            rows.append(_row(path, Path(records_root), Path(checkpoints_root)))
        except SourceError as error:
            problems += error.problems
    if problems:
        raise SourceError(problems)
    for arm in ARMS:
        if not any(row["arm"] == arm for row in rows):
            problems.append(f"no evaluation of the {arm} arm was given; a report lays both arms side by side")
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["dataset"]["manifest_sha256"], row["dataset"]["split"]), []).append(row)
    compared = []
    for (manifest_sha256, split), group in groups.items():
        runs = {arm: sum(row["arm"] == arm for row in group) for arm in ARMS}
        named = group[0]["dataset"]
        if not problems and not all(runs.values()):
            problems.append(f"{named['name']} version {named['version']}, {split} (manifest {manifest_sha256[:12]}) was not measured for both arms")
        compared.append(
            {
                "dataset": {"name": named["name"], "version": named["version"], "manifest_sha256": manifest_sha256},
                "split": split,
                "records": named["records"],
                "held_out": named["held_out"],
                "held_out_because": named["held_out_because"],
                "runs": runs,
                "seeds": {arm: sorted(row["training"]["seed"] for row in group if row["arm"] == arm) for arm in ARMS},
                "spread_between_seeds": {arm: "not known: one run" if runs[arm] == 1 else "not computed here" for arm in ARMS if runs[arm]},
            }
        )
    if problems:
        raise SourceError(problems)
    rows.sort(key=lambda row: (row["dataset"]["name"], row["dataset"]["split"], ARMS.index(row["arm"]), row["training"]["seed"], row["checkpoint"]["run"]))
    return {
        "kind": KIND,
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "label": LABEL,
        "rendering_mode": rows[0]["evaluation"]["rendering_mode"],
        "command": "core-ultra report --evaluations <evaluation record> <evaluation record> ...",
        "built_from": "evaluation records on disk, each checked back to its doctor record, its checkpoint's manifest, its training record and that run's loss log, by hash; nothing is measured here and no model is loaded",
        "arms": {arm: sum(row["arm"] == arm for row in rows) for arm in ARMS},
        "arm_is": "structure-plus-render when the checkpoint's manifest lists the render loss among the losses it was trained on, structure-only otherwise",
        "compared": compared,
        "claims": {"advantage_claimed": False, "why": NO_CLAIM},
        "rows": rows,
    }


# --- the record on disk and on screen ---------------------------------------------------------


def record_paths(record: Mapping[str, Any], out: Path) -> dict[str, Path]:
    """Where a report's record and its page are written."""
    stamp = re.sub(r"[-:]", "", record["created_at"])
    return {"record": out / f"{stamp}-report.json", "page": out / f"{stamp}-report.md"}


def save(record: Mapping[str, Any], out: Path) -> dict[str, Any]:
    """Write the report as a JSON record and as a Markdown page. Neither is
    ever overwritten."""
    paths = record_paths(record, out)
    for path in paths.values():
        if path.exists():
            raise FileExistsError(17, "File exists", str(path))
    written = {"record": to_json(record).encode(), "page": to_markdown(record).encode()}
    out.mkdir(parents=True, exist_ok=True)
    for name, path in paths.items():
        with open(path, "xb") as handle:
            handle.write(written[name])
    return {name: {"path": paths[name], "sha256": _sha256(written[name])} for name in paths}


def to_json(record: Mapping[str, Any]) -> str:
    return json.dumps(record, ensure_ascii=False, indent=2) + "\n"


def _number(value: Any, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _gib(count: Any) -> str:
    return "not read" if count is None else f"{count / 2**30:.2f} GiB"


def _table(header: Sequence[str], lines: Sequence[Sequence[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |", *("| " + " | ".join(line) + " |" for line in lines), ""]


def to_markdown(record: Mapping[str, Any]) -> str:
    """The report as a page: for each dataset and split, the arms' rows side
    by side, what each run cost, the ablation and the breakdowns."""
    lines = [
        f"# Report: structure-only and structure-plus-render ({record['label']})",
        "",
        f"Written {record['created_at']} by `core-ultra report`. Rendering mode: {record['rendering_mode']}. Every number is copied from an evaluation record or a training record named below by hash; nothing was measured to write this page.",
        "",
        record["claims"]["why"],
        "",
    ]
    for group in record["compared"]:
        rows = [row for row in record["rows"] if row["dataset"]["manifest_sha256"] == group["dataset"]["manifest_sha256"] and row["dataset"]["split"] == group["split"]]
        held = "held out" if group["held_out"] is True else f"NOT held out: {group['held_out_because']}" if group["held_out"] is False else f"{group['held_out']}: {group['held_out_because']}"
        lines += [
            f"## {group['dataset']['name']} version {group['dataset']['version']}, {group['split']}",
            "",
            f"{group['records']} records, {held}. Dataset manifest `{group['dataset']['manifest_sha256']}`.",
            "",
            "Runs: " + "; ".join(f"{arm}: {group['runs'][arm]} (seed {', '.join(map(str, group['seeds'][arm]))}; spread between seeds {group['spread_between_seeds'][arm]})" for arm in ARMS) + ".",
            "",
            "### What was measured",
            "",
        ]
        measured = []
        for row in rows:
            metrics = row["metrics"]
            validity, text, hits = metrics["validity"], metrics["text"], metrics["hit_targets"]
            measured.append(
                [
                    row["arm"],
                    str(row["training"]["seed"]),
                    f"{validity['valid']} of {validity['asked']} ({validity['valid_as_written']} as written)",
                    str(validity["not_asked"]),
                    _number(metrics["fidelity"].get("mean")),
                    _number(metrics["structure"].get("structure_loss"), 4),
                    _number(metrics["structure"].get("largest_box_error"), 1),
                    f"{text.get('texts_clipped', '-')} of {text.get('texts_judged', '-')}",
                    f"{hits.get('controls_agreeing', '-')} of {hits.get('controls', '-')}",
                    _number(metrics["alignment"].get("mean"), 2),
                    _number(metrics["repetition"].get("size", {}).get("mean"), 2),
                    _number(None if metrics["latency"].get("median") is None else metrics["latency"]["median"] * 1000, 1),
                ]
            )
        lines += _table(
            ["Arm", "Seed", "Valid scenes", "Not asked", "Fidelity, mean, levels of 255", "Structure loss", "Largest box error, units", "Texts clipped", "Controls whose hit target agrees", "Alignment error, mean", "Repetition error, size, mean", "Frame, median, ms"],
            measured,
        )
        lines += ["### What each run cost", ""]
        lines += _table(
            ["Arm", "Seed", "Losses", "Steps", "Device", "Training time", "A step, median", "Peak process footprint", "Peak Apple GPU driver memory", "Stopped at a cap", "Times resumed"],
            [
                [
                    row["arm"],
                    str(row["training"]["seed"]),
                    " + ".join(row["training"]["losses"]),
                    f"{row['training']['steps']} of {row['training']['steps_configured']}",
                    row["training"]["device"],
                    f"{row['training']['elapsed_seconds']:.1f} s",
                    f"{row['training']['median_step_seconds'] * 1000:.1f} ms",
                    _gib(row["training"]["process_peak_footprint_bytes"]),
                    _gib(row["training"]["apple_gpu_peak_driver_allocated_bytes"]),
                    "no" if row["training"]["stopped"] is None else row["training"]["stopped"]["by"],
                    str(row["training"]["times_resumed"]),
                ]
                for row in rows
            ],
        )
        lines += ["### With random weights (the ablation)", ""]
        lines += _table(
            ["Arm", "Seed of the random weights", "Valid scenes", "Fidelity, mean", "Structure loss"],
            [
                [
                    row["arm"],
                    str(row["ablation"]["seed"]),
                    f"{row['ablation']['validity']['valid']} of {row['ablation']['validity']['asked']}",
                    _number(row["ablation"]["fidelity"].get("mean")),
                    _number(row["ablation"]["structure_loss"], 4),
                ]
                for row in rows
            ],
        )
        dimensions = list(dict.fromkeys(part["dimension"] for row in rows for part in row["breakdown"]))
        for dimension in dimensions:
            lines += [f"### By {dimension}", ""]
            lines += _table(
                ["Arm", "Seed", dimension.capitalize(), "Records", "Valid scenes", "Fidelity, mean", "Structure loss"],
                [
                    [row["arm"], str(row["training"]["seed"]), str(part["value"]), str(part["records"]), f"{part['valid']} of {part['asked']}", _number(part["fidelity_mean"]), _number(part["structure_loss"], 4)]
                    for row in rows
                    for part in row["breakdown"]
                    if part["dimension"] == dimension
                ],
            )
        lines += ["### Where each row comes from", ""]
        lines += _table(
            ["Arm", "Seed", "Checkpoint", "Evaluation record", "Training record", "Environment"],
            [
                [
                    row["arm"],
                    str(row["training"]["seed"]),
                    f"`{row['checkpoint']['run']}`, weights `{row['checkpoint']['sha256'][:12]}`",
                    f"`{row['evaluation']['record']}`, `{row['evaluation']['sha256'][:12]}`",
                    f"`{row['training']['record']}`, `{row['training']['sha256'][:12]}`",
                    f"`{row['evaluation']['environment_id'][:19]}`, doctor record `{row['evaluation']['doctor']}`",
                ]
                for row in rows
            ],
        )
    return "\n".join(lines).rstrip("\n") + "\n"


def to_text(record: Mapping[str, Any]) -> str:
    lines = [f"Core Ultra report  {record['created_at']}  ({record['label']})", f"Rendering mode     {record['rendering_mode']}"]
    for group in record["compared"]:
        held = "held out" if group["held_out"] is True else "NOT held out" if group["held_out"] is False else str(group["held_out"])
        lines.append(f"{group['dataset']['name']} version {group['dataset']['version']}, {group['split']}: {group['records']} records, {held}")
        for row in record["rows"]:
            if row["dataset"]["manifest_sha256"] != group["dataset"]["manifest_sha256"] or row["dataset"]["split"] != group["split"]:
                continue
            validity, metrics, cost = row["metrics"]["validity"], row["metrics"], row["training"]
            lines.append(
                f"  {row['arm']:<22} seed {cost['seed']}: valid {validity['valid']} of {validity['asked']}, fidelity {_number(metrics['fidelity'].get('mean'))}, "
                f"structure loss {_number(metrics['structure'].get('structure_loss'), 4)}; trained {cost['steps']} steps in {cost['elapsed_seconds']:.1f} s, peak {_gib(cost['process_peak_footprint_bytes'])}"
            )
    lines.append("Claims             none: " + record["claims"]["why"])
    return "\n".join(lines) + "\n"
