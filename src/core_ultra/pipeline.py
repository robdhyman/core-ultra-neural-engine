"""`pipeline`: one configuration, run through the commands from data to report.

A pipeline configuration (`configs/pipeline/`) names a dataset
configuration, a training configuration for each arm, an evaluation
configuration and a split. `run` starts, in order and each as a process of
its own:

    core-ultra data generate   the dataset
    core-ultra train           the structure-only arm
    core-ultra train           the structure-plus-render arm
    core-ultra evaluate        the first arm's checkpoint
    core-ultra evaluate        the second arm's checkpoint
    core-ultra report          both evaluations

and nothing else. It holds no training, evaluation or reporting code: a stage
is the command anyone can run by hand, and the pipeline's record keeps each
command as it was run. Smoke, pilot and full are files of this kind, not
programs: what differs between them is which configurations they name.

Each stage is a process of its own so that a training run's peak memory is
its own, and so that a stage that fails leaves the stages before it written.
A stage that exits with anything but 0 ends the pipeline; the record says
which, and the stages after it are not run.

The arms of one pipeline differ in their loss and in nothing else. A
configuration whose two training configurations differ in anything but
`name`, `note` and `loss`, or in the structure loss's term weights, is
refused, as is one whose arms are not on the pipeline's dataset.

The pipeline does not resume. A training run that was interrupted is
continued by hand with `train --resume`, and the later stages are then run by
hand; the commands to use are the ones `--plan` prints.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core_ultra import report as report_module

REPO_ROOT = Path(__file__).resolve().parents[2]
KIND = "pipeline-run"
CONFIG_KIND = "pipeline-config"
SCHEMA_VERSION = 1
DEFAULT_RECORDS_ROOT = Path("records")
DEFAULT_ARTIFACTS_ROOT = Path("artifacts")
PIPELINES_DIR = Path("pipelines")
ARMS = report_module.ARMS
STAGES = ("generate", *(f"train {arm}" for arm in ARMS), *(f"evaluate {arm}" for arm in ARMS), "report")
# What two arms of one pipeline may differ in.
ARMS_DIFFER_IN = ("name", "note", "loss")

_FIELDS = ("kind", "name", "version", "note", "dataset", "arms", "evaluation", "split")
_NAME = re.compile(r"[a-z][a-z0-9]*(-[a-z0-9]+)*")

Progress = Callable[[str], None]


class ConfigError(ValueError):
    """The pipeline configuration cannot be used. `problems` lists why."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = tuple(problems)
        super().__init__("; ".join(self.problems))


@dataclass(frozen=True)
class Config:
    raw: Mapping[str, Any]
    sha256: str
    file: str
    dataset_name: str
    dataset_version: int

    @property
    def name(self) -> str:
        return self.raw["name"]

    @property
    def version(self) -> int:
        return self.raw["version"]


def _resolved(stated: str) -> Path:
    """A configuration names another by its path from the repository root, or by an absolute path."""
    return Path(stated) if Path(stated).is_absolute() else REPO_ROOT / stated


def load_config(path: str | Path) -> Config:
    """The pipeline configuration in this file, with every configuration it
    names read and checked. Raises `ConfigError` with every problem."""
    from core_ultra import evaluation, training

    try:
        data = Path(path).read_bytes()
    except OSError:
        raise ConfigError([f"{path} cannot be read"]) from None
    try:
        raw = json.loads(data)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ConfigError([f"it is not valid JSON: {error}"]) from None
    if not isinstance(raw, dict) or raw.get("kind") != CONFIG_KIND:
        raise ConfigError([f'it is not an object of kind "{CONFIG_KIND}"'])
    problems = [f"{name!r} is not a field of a pipeline configuration" for name in sorted(set(raw) - set(_FIELDS), key=str)]
    problems += [f"{name} is missing" for name in _FIELDS if name not in raw and name != "note"]
    if problems:
        raise ConfigError(problems)

    if not isinstance(raw["name"], str) or not _NAME.fullmatch(raw["name"]):
        problems.append("name is not lower-case words joined by hyphens")
    if not isinstance(raw["version"], int) or isinstance(raw["version"], bool) or raw["version"] < 0:
        problems.append("version is not a whole number at or above zero")
    if raw["split"] is not None and (not isinstance(raw["split"], str) or not _NAME.fullmatch(raw["split"])):
        problems.append("split is neither a split's name nor null")

    dataset_name, dataset_version = "", 0
    if not isinstance(raw["dataset"], str) or not raw["dataset"]:
        problems.append("dataset is not the path of a dataset configuration")
    else:
        try:
            dataset = json.loads(_resolved(raw["dataset"]).read_bytes())
            dataset_name, dataset_version = dataset["name"], dataset["version"]
            if dataset.get("kind") != "dataset-config" or not isinstance(dataset_name, str) or not isinstance(dataset_version, int):
                raise KeyError
        except (OSError, json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError):
            problems.append(f"dataset, {raw['dataset']}, cannot be read as a dataset configuration")

    if not isinstance(raw["evaluation"], str) or not raw["evaluation"]:
        problems.append("evaluation is not the path of an evaluation configuration")
    else:
        try:
            evaluation.load_config(_resolved(raw["evaluation"]))
        except evaluation.ConfigError as error:
            problems.append(f"evaluation, {raw['evaluation']}, cannot be used: {'; '.join(error.problems)}")

    arms = raw["arms"]
    if not isinstance(arms, dict) or set(arms) != set(ARMS) or not all(isinstance(file, str) and file for file in arms.values()):
        problems.append(f"arms does not hold exactly: {', '.join(ARMS)}, each the path of a training configuration")
    else:
        read: dict[str, Mapping[str, Any]] = {}
        for arm in ARMS:
            try:
                config = training.load_config(_resolved(arms[arm]))
            except training.ConfigError as error:
                problems.append(f"arms.{arm}, {arms[arm]}, cannot be used: {'; '.join(error.problems)}")
                continue
            read[arm] = config.raw
            has_render = config.render is not None
            if has_render != (arm == report_module.STRUCTURE_PLUS_RENDER):
                problems.append(f"arms.{arm}, {arms[arm]}, has {'a' if has_render else 'no'} render loss")
            if config.dataset_file != raw["dataset"]:
                problems.append(f"arms.{arm}, {arms[arm]}, names the dataset {config.dataset_file}, not the pipeline's")
        if len(read) == len(ARMS):
            first, second = (read[arm] for arm in ARMS)
            apart = [field for field in sorted(set(first) | set(second)) if field not in ARMS_DIFFER_IN and first.get(field) != second.get(field)]
            if first["loss"]["structure"] != second["loss"]["structure"]:
                apart.append("loss.structure")
            if apart:
                problems.append(f"the arms differ in {', '.join(apart)}; two arms of one pipeline differ in their loss and in nothing else")
    if problems:
        raise ConfigError(problems)
    return Config(raw=raw, sha256=hashlib.sha256(data).hexdigest(), file=str(path), dataset_name=dataset_name, dataset_version=dataset_version)


def dataset_folder(config: Config, artifacts_root: Path) -> Path:
    """Where a pipeline's dataset is written: a folder named for the dataset
    and for the generator's version, so that a dataset written by an earlier
    generator is never in the way and never read in its place."""
    from core_ultra import generator

    return artifacts_root / "datasets" / f"{config.dataset_name}-v{config.dataset_version}-generator-{generator.GENERATOR_VERSION}"


def commands(config: Config, records_root: Path, artifacts_root: Path, checkpoints: Mapping[str, str] | None = None, evaluations: Mapping[str, str] | None = None) -> dict[str, list[str]]:
    """The command of every stage, by stage. A path only a stage before it
    can give (a checkpoint folder, an evaluation record) is written
    `<...>` until it is known."""
    raw = config.raw
    data = str(dataset_folder(config, artifacts_root))
    records, checkpoints_root = str(records_root), str(artifacts_root / "checkpoints")
    known_checkpoints = {arm: f"<checkpoint folder of the {arm} arm>" for arm in ARMS} | dict(checkpoints or {})
    known_evaluations = {arm: f"<evaluation record of the {arm} arm>" for arm in ARMS} | dict(evaluations or {})
    split = [] if raw["split"] is None else ["--split", raw["split"]]
    staged = {"generate": ["core-ultra", "data", "generate", "--config", raw["dataset"], "--out", data]}
    for arm in ARMS:
        staged[f"train {arm}"] = ["core-ultra", "train", "--config", raw["arms"][arm], "--data", data, "--records", records, "--checkpoints", checkpoints_root, "--json"]
    for arm in ARMS:
        staged[f"evaluate {arm}"] = ["core-ultra", "evaluate", "--checkpoint", known_checkpoints[arm], "--data", data, *split, "--config", raw["evaluation"], "--records", records, "--json"]
    staged["report"] = ["core-ultra", "report", "--evaluations", *(known_evaluations[arm] for arm in ARMS), "--records", records, "--checkpoints", checkpoints_root, "--json"]
    return {stage: staged[stage] for stage in STAGES}


def plan(config: Config, records_root: Path = DEFAULT_RECORDS_ROOT, artifacts_root: Path = DEFAULT_ARTIFACTS_ROOT) -> dict[str, Any]:
    """What `run` would start, without starting anything."""
    return {
        "pipeline": {"name": config.name, "version": config.version, "file": config.file, "sha256": config.sha256},
        "stages": list(STAGES),
        "commands": list(commands(config, records_root, artifacts_root).values()),
    }


def _file(path: Path) -> dict[str, str]:
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _written(stage: str, output: str, config: Config, records_root: Path, artifacts_root: Path) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    """The files a finished stage wrote, each with its hash, and what later
    stages need of them."""
    from core_ultra import evaluation, generator, training

    if stage == "generate":
        return {"manifest": _file(dataset_folder(config, artifacts_root) / generator.MANIFEST_NAME)}, {}
    record = json.loads(output)
    if stage.startswith("train "):
        folder = artifacts_root / "checkpoints" / record["checkpoint"]["folder"]
        return {
            "record": _file(records_root / training.RUNS_DIR / f"{record['run']}.json"),
            "loss_log": _file(records_root / record["loss_log"]["file"]),
            "checkpoint": _file(folder / record["checkpoint"]["file"]),
            "checkpoint_manifest": _file(folder / record["checkpoint"]["manifest"]),
            "doctor": _file(records_root / record["doctor"]["record"]),
        }, {"checkpoint": str(folder)}
    if stage.startswith("evaluate "):
        path = evaluation.record_path(record, records_root)
        return {"record": _file(path), "doctor": _file(records_root / record["doctor"]["record"])}, {"evaluation": str(path)}
    paths = report_module.record_paths(record, records_root / report_module.REPORTS_DIR)
    return {name: _file(path) for name, path in paths.items()}, {}


def run(
    config: Config,
    doctor_report: Mapping[str, Any],
    records_root: Path = DEFAULT_RECORDS_ROOT,
    artifacts_root: Path = DEFAULT_ARTIFACTS_ROOT,
    progress: Progress | None = None,
) -> dict[str, Any]:
    """Start each stage's command in order and return the pipeline's record:
    every command as it was run, its exit code and time, and every file it
    wrote with its hash. A stage that does not exit with 0 is the last."""
    say = progress or (lambda message: None)
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    checkpoints: dict[str, str] = {}
    evaluations: dict[str, str] = {}
    stages = []
    began = time.perf_counter()
    for stage in STAGES:
        command = commands(config, records_root, artifacts_root, checkpoints, evaluations)[stage]
        say(f"[{stage}] {' '.join(command)}")
        started = time.perf_counter()
        # The same entry point the `core-ultra` script calls, in this environment.
        finished = subprocess.run([sys.executable, "-m", "core_ultra", *command[1:]], stdout=subprocess.PIPE, text=True)
        seconds = time.perf_counter() - started
        wrote: dict[str, dict[str, str]] = {}
        try:
            wrote, passed_on = _written(stage, finished.stdout, config, records_root, artifacts_root)
        except (OSError, ValueError, KeyError, TypeError):
            # A stage that failed before it wrote: its exit code says so.
            passed_on = {}
        stages.append({"stage": stage, "command": command, "exit_code": finished.returncode, "seconds": seconds, "wrote": wrote})
        say(f"[{stage}] exit code {finished.returncode}, {seconds:.1f} s")
        if finished.returncode != 0:
            break
        arm = stage.partition(" ")[2]
        if "checkpoint" in passed_on:
            checkpoints[arm] = passed_on["checkpoint"]
        if "evaluation" in passed_on:
            evaluations[arm] = passed_on["evaluation"]
    completed = len(stages) == len(STAGES) and stages[-1]["exit_code"] == 0
    from core_ultra import doctor

    report_data = doctor.to_json(dict(doctor_report)).encode()
    return {
        "kind": KIND,
        "schema_version": SCHEMA_VERSION,
        "created_at": created_at,
        "project": doctor_report["project"],
        "doctor": {
            "environment_id": doctor_report["environment_id"],
            "sha256": hashlib.sha256(report_data).hexdigest(),
            # Relative to the records folder.
            "record": doctor.default_record_path(dict(doctor_report)).relative_to(doctor.DEFAULT_RECORDS_DIR.parent).as_posix(),
        },
        "configuration": {"file": config.file, "sha256": config.sha256, "contents": config.raw},
        "stages_are": "each a `core-ultra` command started as a process of its own, in this order; `command` is the command as anyone can run it, and `wrote` the files it left, each with its SHA-256",
        "completed": completed,
        "stopped_at": None if completed else stages[-1]["stage"],
        "stages_not_run": list(STAGES[len(stages) :]),
        "seconds": time.perf_counter() - began,
        "stages": stages,
    }


def save(record: Mapping[str, Any], doctor_report: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """Write the doctor record and the pipeline's record under `root`. Neither is ever overwritten."""
    from core_ultra import doctor

    doctor_path = root / record["doctor"]["record"]
    doctor_digest = doctor.save_record(dict(doctor_report), doctor_path)
    stamp = re.sub(r"[-:]", "", record["created_at"])
    short_id = record["doctor"]["environment_id"].removeprefix("sha256:")[:12]
    contents = record["configuration"]["contents"]
    path = root / PIPELINES_DIR / f"{stamp}-{contents['name']}-v{contents['version']}-{short_id}.json"
    data = to_json(record).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as handle:
        handle.write(data)
    return {"pipeline": {"path": path, "sha256": hashlib.sha256(data).hexdigest()}, "doctor": {"path": doctor_path, "sha256": doctor_digest}}


def to_json(record: Mapping[str, Any]) -> str:
    return json.dumps(record, ensure_ascii=False, indent=2) + "\n"


def to_text(record: Mapping[str, Any]) -> str:
    contents = record["configuration"]["contents"]
    lines = [
        f"Pipeline           {contents['name']} version {contents['version']}, from {record['configuration']['file']}",
        f"Environment        {record['doctor']['environment_id']}",
        f"Took               {record['seconds']:.1f} s",
    ]
    for stage in record["stages"]:
        lines.append(f"  {stage['stage']:<30} exit code {stage['exit_code']}, {stage['seconds']:.1f} s")
        for what, entry in stage["wrote"].items():
            lines.append(f"    {what:<20} {entry['path']}  {entry['sha256'][:12]}")
    for stage in record["stages_not_run"]:
        lines.append(f"  {stage:<30} not run")
    lines.append(f"Completed          {'yes' if record['completed'] else 'NO: stopped at ' + record['stopped_at']}")
    return "\n".join(lines) + "\n"
