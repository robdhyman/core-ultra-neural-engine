"""`train`: teach the scene model a written dataset, and leave the evidence.

A training configuration (`configs/train/`) names a scene-model
configuration, a dataset configuration, a device, a seed, a number of steps,
an optimiser and the loss. `run` reads the dataset from disk, starts the scene
model from new weights, takes that many steps, and writes four files:

    records/training/<run>.json          the run's record
    records/training/<run>.loss.jsonl    the loss log, one line for each step
    artifacts/checkpoints/<run>/checkpoint.pt     the weights (not for git)
    artifacts/checkpoints/<run>/manifest.json     their hash, and what they are

Two arms, one code. The loss is

    L_total = w_structure * L_structure + w_render * L_render

A configuration whose `loss` holds `structure` alone is the structure-only
arm: `w_structure` is 1, nothing is drawn, the training renderer is not
loaded, and the record says so. A configuration whose `loss` also holds
`weights` and `render` is the structure-plus-render arm. Its `render` names a
`renderer check` record by hash, and `core_ultra.render_loss.vouch` refuses
the run before a step is taken unless that check passed for the stage of the
training renderer that is loaded: only a checked stage is trained through.
`render.ramp_steps` raises the render weight in a straight line from zero at
step 1 to `weights.render` at step `ramp_steps + 1`. The structure loss is
taken on every record of a step and the render loss on `records_per_step` of
them, each drawn alone so that only one picture's graph is held at a time.
`core_ultra.render_loss` says what is drawn and how pixels are weighted.

A line of the loss log holds `step`, `loss`, `gradient_norm` (of all
parameters together, before any clipping), `structure_loss`, its `terms` and
the `learning_rate`. With a render loss it also holds `render_loss`, the
`render_weight` of that step, `structure_gradient_norm` and
`render_gradient_norm` (the norm of each loss's own gradient over all
parameters, before its weight), `rendered` (the records drawn) and
`elements_drawn`. The two gradients are taken apart: the structure loss's by
one backward pass through the model, the render loss's by a backward pass
through each picture and one more through the model.

Cost. Every record holds the median time of a step and the memory the process
and the Apple GPU held at their peak during the steps, read before the
checkpoint is measured, with the state of the machine when the run began.

The record is not a claim that a model was trained; it is what was observed.
After the last step the checkpoint is written, then read back from disk by
`load_checkpoint`, which refuses a file whose hash is not its manifest's, and
the reloaded model is measured on the same records. `fit` in the record is
that measurement: the structure loss and its terms, how often presence, type
and parent were right, and the largest and mean error of boxes in viewport
units and of each style value in the scene's own units; with a render loss,
also the render loss of every record, as their mean and their largest. The run
passes when the reloaded model's structure loss is at or below the
configuration's `fit.structure_loss_at_most` and, where the configuration
gives `fit.render_loss_at_most`, its render loss is at or below that.

Which records. Every dataset record of the folder, checked against its
manifest hash by hash before one is read as a tensor. Only a record's `inputs`
and `target` fields are read (`scene_model.example`); a render loss draws the
true picture from the same `target`. A dataset whose manifest
has splits is refused: training on a part of a dataset is issue #20's, and
nothing here may train on a held-out part by leaving the question out.

New weights, always. A run starts from the weights its seed draws. There is no
option to start from a checkpoint, and `load_checkpoint` is for measuring and
drawing with a model, not for carrying one into another run. A checkpoint's
manifest states which dataset it was fitted to.

Resuming is not starting. A configuration that gives `resume_every` saves a
resume state every that many steps, in the run's checkpoint folder:
`resume.json`, with the loss log so far, the times of the steps and what the
run is (its configuration, dataset and environment, each by hash), and
`resume-<step>.pt`, the weights, the optimiser's state, the state of each
seeded order of records and PyTorch's CPU random state. `run(resume=folder)`
continues that run, under its own name, from the step after the state, and
refuses (`ResumeError`) a state of another configuration, dataset or
environment or one whose file is not the one named by hash. On the CPU the
resumed run takes the steps the uninterrupted run takes, bit for bit; the
Apple GPU path is not bit-for-bit repeatable with or without an interruption,
and its dropout draws from a random state that is not saved. The record lists
each resumption under `resumed`. When the run ends, the resume state is
deleted: a finished run cannot be resumed, and a resume state is never a
checkpoint.

Compute caps. A configuration's `caps` may hold `elapsed_seconds` and
`process_footprint_bytes` (see `CAPS`). Both are looked at after every step
but the last. A run at or over a cap takes no further step: the checkpoint,
the loss log and the record are written as for any run, the record's
`stopped` says which cap, what the run had reached and after which step, and
`completed` is false. Such a run is over; it leaves no resume state.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core_ultra import doctor

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path("configs") / "train" / "tiny-fit-v1.json"
DEFAULT_RECORDS_ROOT = Path("records")
DEFAULT_CHECKPOINTS_ROOT = Path("artifacts") / "checkpoints"
RUNS_DIR = Path("training")
KIND = "training-run"
SCHEMA_VERSION = 3
CHECKPOINT_KIND = "checkpoint-manifest"
CHECKPOINT_SCHEMA_VERSION = 1
CHECKPOINT_FILE = "checkpoint.pt"
MANIFEST_NAME = "manifest.json"
LOG_FIELDS = ("step", "loss", "gradient_norm", "structure_loss", "terms", "learning_rate")
# What a line also holds when the run has a render loss.
RENDER_LOG_FIELDS = ("structure_gradient_norm", "render_loss", "render_gradient_norm", "render_weight", "rendered", "elements_drawn")
DEVICES = ("cpu", "mps")
SCHEDULES = ("constant", "cosine")

_CONFIG_FIELDS = ("kind", "name", "version", "note", "scene_model", "dataset", "seed", "device", "steps", "batch_size", "dropout", "optimiser", "loss", "fit", "resume_every", "caps")
# A configuration may leave these out.
_OPTIONAL_FIELDS = ("note", "resume_every", "caps")
# The compute caps a configuration may set, and what each is read from.
CAPS = {
    "elapsed_seconds": "the wall-clock time of the run's steps, with the saving of resume states, summed over every time the run was resumed",
    "process_footprint_bytes": "the peak physical footprint of the training process, which on Apple silicon includes memory held for the GPU",
}
RESUME_KIND = "training-resume-state"
RESUME_SCHEMA_VERSION = 1
RESUME_NAME = "resume.json"
# What a step of the structure-plus-render arm is timed in, in order.
RENDER_PHASES = ("model_and_structure", "render", "render_through_model", "update")
_RENDER_FIELDS = ("renderer_check", "scale", "records_per_step", "ramp_steps")
_OPTIMISER_FIELDS = ("name", "learning_rate", "weight_decay", "warmup_steps", "schedule", "gradient_clip")
_NAME = re.compile(r"[a-z][a-z0-9]*(-[a-z0-9]+)*")

Progress = Callable[[str], None]


class ConfigError(ValueError):
    """The training configuration cannot be used. `problems` lists why."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = tuple(problems)
        super().__init__("; ".join(self.problems))


class DatasetError(ValueError):
    """The folder is not a dataset this run may train on. `problems` lists why."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = tuple(problems)
        super().__init__("; ".join(self.problems))


class CheckpointError(ValueError):
    """The folder holds no checkpoint that matches its manifest."""


class ResumeError(ValueError):
    """The folder holds no state this run can be resumed from. `problems` lists why."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = tuple(problems)
        super().__init__("; ".join(self.problems))


class RenderError(ValueError):
    """The render loss the configuration asks for cannot be used: the renderer
    check it names does not vouch for the training renderer, or a record
    cannot be drawn. `problems` lists why. Nothing was trained."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = tuple(problems)
        super().__init__("; ".join(self.problems))


# --- the configuration -----------------------------------------------------------------


@dataclass(frozen=True)
class Config:
    """A training configuration, with the two configurations it names read."""

    raw: Mapping[str, Any]
    sha256: str
    file: str
    scene_model: Mapping[str, Any]
    scene_model_file: str
    scene_model_sha256: str
    dataset_file: str
    dataset_path: Path
    dataset_sha256: str
    # The `renderer check` record a render loss names, read; None without one.
    renderer_check: Mapping[str, Any] | None = None

    @property
    def render(self) -> Mapping[str, Any] | None:
        """The render loss's settings, or None for the structure-only arm."""
        return self.raw["loss"].get("render")

    @property
    def name(self) -> str:
        return self.raw["name"]

    @property
    def version(self) -> int:
        return self.raw["version"]


def _named_file(stated: Any, field: str) -> Path:
    """A configuration names another by its path from the repository root. An
    absolute path is taken as it is, for a configuration written outside the
    repository."""
    if not isinstance(stated, str) or not stated or ".." in Path(stated).parts:
        raise ConfigError([f"{field} is not a path from the repository root"])
    return Path(stated) if Path(stated).is_absolute() else REPO_ROOT / stated


def _is_whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def load_config(path: str | Path) -> Config:
    """The training configuration in this file. Raises `ConfigError` with every problem."""
    from core_ultra import structure_loss

    try:
        data = Path(path).read_bytes()
    except FileNotFoundError:
        raise ConfigError([f"{path} does not exist"]) from None
    try:
        raw = json.loads(data)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ConfigError([f"it is not valid JSON: {error}"]) from None
    if not isinstance(raw, dict) or raw.get("kind") != "training-config":
        raise ConfigError(['it is not an object of kind "training-config"'])
    problems = [f"{name!r} is not a field of a training configuration" for name in sorted(set(raw) - set(_CONFIG_FIELDS), key=str)]
    problems += [f"{name} is missing" for name in _CONFIG_FIELDS if name not in raw and name not in _OPTIONAL_FIELDS]
    if problems:
        raise ConfigError(problems)

    if not isinstance(raw["name"], str) or not _NAME.fullmatch(raw["name"]):
        problems.append("name is not lower-case words joined by hyphens")
    for field in ("version", "seed"):
        if not _is_whole(raw[field]) or raw[field] < 0:
            problems.append(f"{field} is not a whole number at or above zero")
    for field in ("steps", "batch_size"):
        if not _is_whole(raw[field]) or raw[field] < 1:
            problems.append(f"{field} is not a whole number above zero")
    if raw["device"] not in DEVICES:
        problems.append(f"device is not one of {', '.join(DEVICES)}")
    if not _is_number(raw["dropout"]) or not 0 <= raw["dropout"] < 1:
        problems.append("dropout is not a number from 0 to below 1")

    if "resume_every" in raw and (not _is_whole(raw["resume_every"]) or raw["resume_every"] < 1):
        problems.append("resume_every is not a whole number above zero")
    if "caps" in raw:
        caps = raw["caps"]
        if not isinstance(caps, dict) or not caps or set(caps) - set(CAPS):
            problems.append(f"caps does not hold one or more of: {', '.join(CAPS)}")
        else:
            if "elapsed_seconds" in caps and (not _is_number(caps["elapsed_seconds"]) or caps["elapsed_seconds"] <= 0):
                problems.append("caps.elapsed_seconds is not a number above zero")
            if "process_footprint_bytes" in caps and (not _is_whole(caps["process_footprint_bytes"]) or caps["process_footprint_bytes"] < 1):
                problems.append("caps.process_footprint_bytes is not a whole number above zero")

    optimiser = raw["optimiser"]
    if not isinstance(optimiser, dict) or set(optimiser) != set(_OPTIMISER_FIELDS):
        problems.append(f"optimiser does not hold exactly: {', '.join(_OPTIMISER_FIELDS)}")
    else:
        if optimiser["name"] != "adamw":
            problems.append("optimiser.name is not adamw, the one optimiser there is")
        if not _is_number(optimiser["learning_rate"]) or optimiser["learning_rate"] <= 0:
            problems.append("optimiser.learning_rate is not a number above zero")
        if not _is_number(optimiser["weight_decay"]) or optimiser["weight_decay"] < 0:
            problems.append("optimiser.weight_decay is not a number at or above zero")
        if not _is_whole(optimiser["warmup_steps"]) or optimiser["warmup_steps"] < 0:
            problems.append("optimiser.warmup_steps is not a whole number at or above zero")
        if optimiser["schedule"] not in SCHEDULES:
            problems.append(f"optimiser.schedule is not one of {', '.join(SCHEDULES)}")
        clip = optimiser["gradient_clip"]
        if clip is not None and (not _is_number(clip) or clip <= 0):
            problems.append("optimiser.gradient_clip is neither a number above zero nor null")

    loss = raw["loss"]
    renderer_check: Any = None
    with_render = isinstance(loss, dict) and isinstance(loss.get("render"), dict) and isinstance(loss.get("weights"), dict)
    if not isinstance(loss, dict) or not isinstance(loss.get("structure"), dict) or (set(loss) != {"structure"} and not (with_render and set(loss) == {"structure", "weights", "render"})):
        problems.append(
            "loss does not hold exactly: structure, the weight of each of its terms; or, for a run with a render loss, "
            "structure, weights and render"
        )
    else:
        if with_render:
            found, renderer_check = _render_problems(loss["weights"], loss["render"])
            problems += found
        for term in sorted(set(loss["structure"]) - set(structure_loss.TERMS), key=str):
            problems.append(f"loss.structure.{term} is not a term of the structure loss")
        for term in structure_loss.TERMS:
            if term not in loss["structure"]:
                problems.append(f"loss.structure has no weight for {term}")
            elif not _is_number(loss["structure"][term]) or loss["structure"][term] < 0:
                problems.append(f"loss.structure.{term} is not a number at or above zero")

    fit = raw["fit"]
    if not isinstance(fit, dict) or set(fit) - {"render_loss_at_most"} != {"structure_loss_at_most"} or not _is_number(fit["structure_loss_at_most"]) or fit["structure_loss_at_most"] <= 0:
        problems.append("fit does not hold exactly: structure_loss_at_most, a number above zero, and, only with a render loss and only if wanted, render_loss_at_most")
    elif "render_loss_at_most" in fit:
        if not with_render:
            problems.append("fit.render_loss_at_most is given and the loss has no render")
        elif not _is_number(fit["render_loss_at_most"]) or fit["render_loss_at_most"] <= 0:
            problems.append("fit.render_loss_at_most is not a number above zero")

    scene_model: dict[str, Any] = {}
    scene_model_data = dataset_data = b""
    dataset_path = Path()
    try:
        scene_model_data = _named_file(raw["scene_model"], "scene_model").read_bytes()
        scene_model = json.loads(scene_model_data)
        problems += _scene_model_problems(scene_model)
    except ConfigError as error:
        problems += error.problems
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as error:
        problems.append(f"scene_model, {raw['scene_model']}, cannot be read: {error}")
    try:
        dataset_path = _named_file(raw["dataset"], "dataset")
        dataset_data = dataset_path.read_bytes()
    except ConfigError as error:
        problems += error.problems
    except OSError as error:
        problems.append(f"dataset, {raw['dataset']}, cannot be read: {error}")
    if problems:
        raise ConfigError(problems)
    return Config(
        raw=raw,
        sha256=hashlib.sha256(data).hexdigest(),
        file=str(path),
        scene_model=scene_model,
        scene_model_file=raw["scene_model"],
        scene_model_sha256=hashlib.sha256(scene_model_data).hexdigest(),
        dataset_file=raw["dataset"],
        dataset_path=dataset_path,
        dataset_sha256=hashlib.sha256(dataset_data).hexdigest(),
        renderer_check=renderer_check,
    )


def _render_problems(weights: Mapping[str, Any], render: Mapping[str, Any]) -> tuple[list[str], Any]:
    """What is wrong with a configuration's `loss.weights` and `loss.render`,
    and the `renderer check` record it names, read. Whether that record
    vouches for the training renderer is not judged here: `run` asks
    `render_loss.vouch`, with the training renderer loaded."""
    problems = []
    if set(weights) != {"structure", "render"} or any(not _is_number(weights[name]) or weights[name] < 0 for name in weights):
        problems.append("loss.weights does not hold exactly: structure and render, each a number at or above zero")
    if set(render) != set(_RENDER_FIELDS):
        return problems + [f"loss.render does not hold exactly: {', '.join(_RENDER_FIELDS)}"], None
    if not _is_number(render["scale"]) or render["scale"] <= 0:
        problems.append("loss.render.scale is not a number above zero")
    if not _is_whole(render["records_per_step"]) or render["records_per_step"] < 1:
        problems.append("loss.render.records_per_step is not a whole number above zero")
    if not _is_whole(render["ramp_steps"]) or render["ramp_steps"] < 0:
        problems.append("loss.render.ramp_steps is not a whole number at or above zero")
    named, check = render["renderer_check"], None
    if not isinstance(named, dict) or set(named) != {"record", "sha256"} or not isinstance(named["sha256"], str):
        return problems + ["loss.render.renderer_check does not hold exactly: record, a `renderer check` record's path, and sha256, its hash"], None
    try:
        data = _named_file(named["record"], "loss.render.renderer_check.record").read_bytes()
        if hashlib.sha256(data).hexdigest() != named["sha256"]:
            problems.append(f"loss.render.renderer_check.record, {named['record']}, is not the file its sha256 names")
        else:
            check = json.loads(data)
    except ConfigError as error:
        problems += error.problems
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as error:
        problems.append(f"loss.render.renderer_check.record, {named['record']}, cannot be read: {error}")
    return problems, check


def render_weight(step: int, weight: float, ramp_steps: int) -> float:
    """The render weight at a step, counted from 1: zero at step 1, rising in
    a straight line to `weight` at step `ramp_steps + 1` and staying there.
    Without a ramp it is `weight` from the first step."""
    return weight if ramp_steps == 0 else weight * min(1.0, (step - 1) / ramp_steps)


def render_weight_at(ramp_steps: int) -> str:
    """`render_weight` in words, as a training record says it."""
    if ramp_steps == 0:
        return "the weight from step 1: ramp_steps is 0"
    return "zero at step 1, rising in a straight line to the weight at step ramp_steps + 1"


def weighted_gradient(from_structure: Any, from_render: Any, structure_weight: float, render_weight_now: float) -> Any:
    """One parameter's gradient of the total loss from its gradient of each
    loss, either of which is None where that loss does not reach it. None
    when neither does: the optimiser then skips the parameter, weight decay
    included, as it does in the structure-only arm."""
    if from_structure is None and from_render is None:
        return None
    if from_structure is None:
        return render_weight_now * from_render
    gradient = structure_weight * from_structure
    return gradient if from_render is None else gradient + render_weight_now * from_render


def _scene_model_problems(stated: Any) -> list[str]:
    if not isinstance(stated, dict) or stated.get("kind") != "scene-model-config":
        return ['scene_model is not an object of kind "scene-model-config"']
    problems = []
    model, positions = stated.get("model"), stated.get("positions")
    if not isinstance(model, dict) or any(not _is_whole(model.get(name)) or model[name] < 1 for name in ("d_model", "layers", "heads", "feedforward")):
        problems.append("scene_model.model does not give d_model, layers, heads and feedforward as whole numbers above zero")
    elif model["d_model"] % model["heads"]:
        problems.append("scene_model.model.d_model is not a multiple of heads")
    if not isinstance(positions, dict) or any(not _is_whole(positions.get(name)) or positions[name] < 1 for name in ("bound", "structural")):
        problems.append("scene_model.positions does not give bound and structural as whole numbers above zero")
    if stated.get("dtype") != "float32":
        problems.append("scene_model.dtype is not float32, the one the Apple GPU path trains in")
    return problems


# --- the dataset -----------------------------------------------------------------------


@dataclass(frozen=True)
class Dataset:
    """A written dataset as the scene model meets it."""

    identity: Mapping[str, Any]
    vocabulary: Any
    examples: tuple[Any, ...]
    # For each example, its record's model inputs and true scene as written:
    # what a render loss draws the true picture from.
    sources: tuple[tuple[Any, Any], ...] = ()


# The one split of a dataset with splits that `train` reads.
TRAINED_SPLIT = "train"


def inputs_and_targets_sha256(manifest: Mapping[str, Any]) -> str:
    """One hash of what a dataset teaches: every record's id with the hashes
    of its model inputs and of its target, in the manifest's order. Two
    manifests with the same value describe the same inputs and targets, whatever
    else about their records differs."""
    listed = [[entry["id"], entry["inputs_sha256"], entry["target_sha256"]] for entry in manifest["records"]]
    return hashlib.sha256(json.dumps(listed, separators=(",", ":")).encode()).hexdigest()


def default_dataset_folder(config: Config) -> Path:
    """Where `data generate` writes the dataset the configuration names."""
    from core_ultra import generator

    return generator.default_out(generator.load_config(config.dataset_path))


def load_dataset(folder: str | Path, config: Config) -> Dataset:
    """Every record of the dataset in `folder`, checked and encoded.

    Of a dataset with splits, every record of the split `train` and no
    other: the file of a record in another split is never opened, so nothing
    held out can reach a weight. `identity["splits"]` then says so, and
    `evaluate` reads it from the checkpoint's manifest.

    Raises `DatasetError` unless the folder's manifest is of the dataset
    configuration the training configuration names and every record file
    read has the hash the manifest gives.
    """
    from core_ultra import design, layout_family, scene_model

    folder = Path(folder)
    try:
        manifest_data = (folder / MANIFEST_NAME).read_bytes()
        manifest = json.loads(manifest_data)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as error:
        raise DatasetError([f"{folder / MANIFEST_NAME} cannot be read: {error}"]) from None
    if not isinstance(manifest, dict) or manifest.get("kind") != "dataset-manifest" or not isinstance(manifest.get("records"), list):
        raise DatasetError([f"{folder / MANIFEST_NAME} is not a dataset manifest"])
    problems = []
    try:
        generated_from = manifest["configuration"]["sha256"]
        provenance = {name: {"file": manifest["asset_provenance"][name]["file"], "sha256": manifest["asset_provenance"][name]["sha256"]} for name in ("layout", "design")}
        with_splits = "splits" in manifest
        in_dataset = len(manifest["records"])
        entries = [
            {field: entry[field] for field in ("id", "file", "sha256", "inputs_sha256", "target_sha256")}
            for entry in manifest["records"]
            if not with_splits or entry.get("split") == TRAINED_SPLIT
        ]
        split_rules = dict(manifest["splits"]["rules"]) if with_splits and entries else None
        named = {"name": manifest["dataset"]["name"], "version": manifest["dataset"]["version"], "generator": manifest["generator"]}
    except (KeyError, TypeError):
        raise DatasetError([f"{folder / MANIFEST_NAME} does not hold what a dataset manifest holds"]) from None
    if generated_from != config.dataset_sha256:
        problems.append(f"it was generated from another configuration than {config.dataset_file}")
    if with_splits and not entries:
        problems.append(f"its manifest has splits and none of its records is in the split {TRAINED_SPLIT}")
    if not manifest["records"]:
        problems.append("it has no records")
    if problems:
        raise DatasetError(problems)

    sources = {}
    for name in ("layout", "design"):
        path = REPO_ROOT / provenance[name]["file"]
        try:
            data = path.read_bytes()
        except OSError as error:
            raise DatasetError([f"its {name}, {provenance[name]['file']}, cannot be read: {error}"]) from None
        if hashlib.sha256(data).hexdigest() != provenance[name]["sha256"]:
            raise DatasetError([f"its {name}, {provenance[name]['file']}, is not the file its manifest names by hash"])
        sources[name] = path
    vocabulary = scene_model.vocabulary(layout_family.load(sources["layout"]), design.load(sources["design"]))

    positions = config.scene_model["positions"]
    examples = []
    sources = []
    for entry in entries:
        try:
            data = (folder / entry["file"]).read_bytes()
        except OSError as error:
            problems.append(f"{entry['file']} cannot be read: {error.strerror or error}")
            continue
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            problems.append(f"{entry['file']} is not the file the manifest names by hash")
            continue
        try:
            record = json.loads(data)
            examples.append(scene_model.example(record, vocabulary, positions["bound"], positions["structural"]))
            sources.append((record["inputs"], record["target"]["scene"]))
        except scene_model.NotEncodable as refused:
            problems.append(f"{entry['file']} cannot be given to the scene model: {refused}")
    if problems:
        raise DatasetError(problems)
    identity = {
        "name": named["name"],
        "version": named["version"],
        "configuration": {"file": config.dataset_file, "sha256": config.dataset_sha256},
        "generator": named["generator"],
        "manifest_sha256": hashlib.sha256(manifest_data).hexdigest(),
        "records": len(examples),
        "inputs_and_targets_sha256": inputs_and_targets_sha256(manifest),
        "layout": dict(manifest["asset_provenance"]["layout"]),
        "design": dict(manifest["asset_provenance"]["design"]),
        "fields_read": ["inputs", "target"],
    }
    if with_splits:
        identity |= {"splits": [TRAINED_SPLIT], "records_in_dataset": in_dataset, "split_rules": split_rules}
    return Dataset(identity=identity, vocabulary=vocabulary, examples=tuple(examples), sources=tuple(sources))


# --- the checkpoint --------------------------------------------------------------------


def _build(vocabulary: Any, architecture: Mapping[str, Any]) -> Any:
    from core_ultra import scene_model

    return scene_model.SceneModel(
        vocabulary,
        d_model=architecture["d_model"],
        layers=architecture["layers"],
        heads=architecture["heads"],
        feedforward=architecture["feedforward"],
        bound_positions=architecture["positions"]["bound"],
        structural_positions=architecture["positions"]["structural"],
        dropout=architecture["dropout"],
    )


def load_checkpoint(folder: str | Path) -> tuple[Any, dict[str, Any]]:
    """The scene model a checkpoint folder holds, in evaluation mode on the
    CPU, and its manifest.

    The model is built from the manifest alone: its architecture and its input
    vocabulary. Raises `CheckpointError` when the manifest cannot be read or
    the checkpoint file's hash is not the one the manifest gives; weights that
    do not match their manifest are never loaded.
    """
    import torch

    from core_ultra import scene_model

    folder = Path(folder)
    try:
        manifest = json.loads((folder / MANIFEST_NAME).read_bytes())
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as error:
        raise CheckpointError(f"{folder / MANIFEST_NAME} cannot be read: {error}") from None
    if not isinstance(manifest, dict) or manifest.get("kind") != CHECKPOINT_KIND:
        raise CheckpointError(f"{folder / MANIFEST_NAME} is not a checkpoint manifest")
    path = folder / manifest["checkpoint"]["file"]
    try:
        data = path.read_bytes()
    except OSError as error:
        raise CheckpointError(f"{path} cannot be read: {error.strerror or error}") from None
    found = hashlib.sha256(data).hexdigest()
    if found != manifest["checkpoint"]["sha256"]:
        raise CheckpointError(f"{path} has SHA-256 {found}; its manifest says {manifest['checkpoint']['sha256']}")
    model = _build(scene_model.Vocabulary.from_json(manifest["scene_model"]["input_vocabulary"]), manifest["scene_model"]["architecture"])
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model, manifest


def untrained_model(manifest: Mapping[str, Any], seed: int) -> Any:
    """A scene model of a checkpoint's architecture and input vocabulary with
    new weights drawn from `seed`, in evaluation mode on the CPU. Nothing is
    read from the checkpoint file: this is what `evaluate` puts in the place
    of the trained weights to show what they add."""
    import torch

    from core_ultra import scene_model

    torch.manual_seed(seed)
    model = _build(scene_model.Vocabulary.from_json(manifest["scene_model"]["input_vocabulary"]), manifest["scene_model"]["architecture"])
    model.eval()
    return model


# --- the run ---------------------------------------------------------------------------


def run_name(config: Config, doctor_report: Mapping[str, Any], created_at: str) -> str:
    stamp = re.sub(r"[-:]", "", created_at)
    short_id = doctor_report["environment_id"].removeprefix("sha256:")[:12]
    return f"{stamp}-{config.name}-v{config.version}-{short_id}"


def _learning_rate_factor(step: int, steps: int, optimiser: Mapping[str, Any]) -> float:
    """What the stated learning rate is multiplied by at this step, counted
    from zero: a linear warm-up, then constant or a half cosine down to zero."""
    warmup = optimiser["warmup_steps"]
    if step < warmup:
        return (step + 1) / warmup
    if optimiser["schedule"] == "constant":
        return 1.0
    return 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(steps - warmup, 1)))


def measure_fit(model: Any, dataset: Dataset, device: Any, weights: Mapping[str, float], batch_size: int, pictures: Any = None) -> dict[str, Any]:
    """How far the model's output is from the dataset's targets, with the
    model in evaluation mode: the structure loss over all the records at once
    as one batch would count it, and, under the same assignment of slots, how
    often each discrete choice is right and how large the numeric errors are
    in the scene's own units. With `pictures`, a `render_loss.RenderLoss` of
    the same records, also the render loss of every record under that
    assignment."""
    output = model_output(model, dataset.examples, device, batch_size)
    measured, slot_of = _fit_of_output(output, dataset.examples, weights)
    if pictures is None:
        return measured
    import torch

    with torch.no_grad():
        values = pictures.measure(output, slot_of)
    worst = max(range(len(values)), key=values.__getitem__)
    rendered = {
        "render_loss": statistics.fmean(values),
        "render": {
            "of": "every record, each drawn alone at the run's scale; the mean over the records",
            "records": len(values),
            "least": min(values),
            "median": statistics.median(values),
            "largest": values[worst],
            "largest_at": dataset.examples[worst].id,
        },
    }
    # The render loss sits after the structure loss, where a record has always held it.
    return {"structure_loss": measured.pop("structure_loss"), **rendered, **measured}


def model_output(model: Any, examples: Sequence[Any], device: Any, batch_size: int) -> dict[str, Any]:
    """The model's output for these examples, on the CPU, with the model in
    evaluation mode and no gradient kept."""
    import torch

    from core_ultra import scene_model

    model.eval()
    outputs: dict[str, list[Any]] = {}
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            part = model(scene_model.stack([item.inputs for item in examples[start : start + batch_size]], device))
            for name, values in part.items():
                outputs.setdefault(name, []).append(values.cpu())
    return {name: torch.cat(values) for name, values in outputs.items()}


def fit_of_output(output: Mapping[str, Any], examples: Sequence[Any], weights: Mapping[str, float]) -> dict[str, Any]:
    """What `measure_fit` measures, for an output already taken
    (`model_output`) of these examples: the structure loss as one batch of
    them would count it, the choices that are right and the numeric errors.
    `evaluate` takes the output of a split once and measures each part of it
    with this."""
    return _fit_of_output(output, examples, weights)[0]


def _fit_of_output(output: Mapping[str, Any], examples: Sequence[Any], weights: Mapping[str, float]) -> tuple[dict[str, Any], Any]:
    """The measurement and the assignment of slots it was taken under."""
    import torch

    from core_ultra import scene as scene_schema
    from core_ultra import scene_model, structure_loss

    with torch.no_grad():
        inputs = scene_model.stack([item.inputs for item in examples])
        target = scene_model.stack([item.target for item in examples])
        loss = structure_loss.structure_loss(output, target, weights)

        size, slots = output["slot_presence"].shape
        bound, present = target["bound_mask"], target["structural_mask"]
        slot_of = loss.slot_of

        def at(values: torch.Tensor) -> torch.Tensor:
            index = slot_of.view(size, slots, *([1] * (values.dim() - 2))).expand(size, slots, *values.shape[2:])
            return values.gather(1, index)

        is_present = torch.zeros(size, slots).scatter_add_(1, slot_of, present.float()) > 0
        true_bound_parent = slot_of.gather(1, target["bound_parent"])
        has_parent = target["structural_parent"] < slots
        true_slot_parent = torch.where(has_parent, slot_of.gather(1, target["structural_parent"].clamp(max=slots - 1)), torch.full_like(slot_of, slots))

        def share(right: torch.Tensor, mask: torch.Tensor) -> dict[str, Any]:
            return {"right": int((right & mask).sum()), "of": int(mask.sum())}

        accuracy = {
            "bound_parent": share(output["bound_parent"].argmax(-1) == true_bound_parent, bound),
            "slot_presence": share((output["slot_presence"] > 0) == is_present, torch.ones_like(is_present)),
            "slot_type": share(at(output["slot_type"]).argmax(-1) == target["structural_type"], present),
            "slot_parent": share(at(output["slot_parent"]).argmax(-1) == true_slot_parent, present),
        }

        def errors(written: torch.Tensor, true: torch.Tensor, mask: torch.Tensor, names: Sequence[str]) -> dict[str, Any]:
            gap = (written - true).abs()[mask]
            return {name: {"largest": float(gap[:, place].max()), "mean": float(gap[:, place].mean())} for place, name in enumerate(names)}

        viewport = inputs["viewport"]
        style_names = [f"{name}[{channel}]" for name in scene_schema.COLOUR_FIELDS for channel in range(4)] + list(scene_schema.NUMBER_FIELDS)

        def numeric(box: torch.Tensor, style: torch.Tensor, true_box: torch.Tensor, true_style: torch.Tensor, mask: torch.Tensor) -> dict[str, Any]:
            written, true = scene_model.box_in_viewport_units(box, viewport), scene_model.box_in_viewport_units(true_box, viewport)
            gap = (written - true).abs() * mask.unsqueeze(-1)
            worst = int(gap.flatten().argmax())
            example, position, field = worst // (gap.shape[1] * gap.shape[2]), (worst // gap.shape[2]) % gap.shape[1], worst % gap.shape[2]
            return {
                "box": errors(written, true, mask, scene_schema.BOX_FIELDS),
                "box_values_within_one_viewport_unit": {"right": int((gap[mask] <= 1.0).sum()), "of": int(mask.sum()) * gap.shape[2]},
                "largest_box_error_at": {
                    "record": examples[example].id,
                    "position": position,
                    "field": scene_schema.BOX_FIELDS[field],
                    "written": float(written[example, position, field]),
                    "true": float(true[example, position, field]),
                },
                "style": errors(scene_model.style_in_scene_units(style), scene_model.style_in_scene_units(true_style), mask, style_names),
            }

        measured = {
            "bound": numeric(output["bound_box"], output["bound_style"], target["bound_box"], target["bound_style"], bound),
            "structural": numeric(at(output["slot_box"]), at(output["slot_style"]), target["structural_box"], target["structural_style"], present),
        }
    measured_fit = {
        "structure_loss": float(loss.total),
        "terms": {term: float(value) for term, value in loss.terms.items()},
        "choices_right": accuracy,
        "every_choice_right": all(entry["right"] == entry["of"] for entry in accuracy.values()),
        "errors": {
            "units": "a box in viewport units; a colour channel and an opacity from 0 to 1; every other style value in the scene's own units",
            **measured,
        },
        "largest_box_error": max(entry["largest"] for part in measured.values() for entry in part["box"].values()),
    }
    return measured_fit, slot_of


def run(
    config: Config,
    dataset: Dataset,
    doctor_report: Mapping[str, Any],
    records_root: Path = DEFAULT_RECORDS_ROOT,
    checkpoints_root: Path = DEFAULT_CHECKPOINTS_ROOT,
    progress: Progress | None = None,
    resume: Path | None = None,
) -> dict[str, Any]:
    """Train, write the loss log and the checkpoint, read the checkpoint back,
    measure it and write the record. Returns the record, with `saved` holding
    the paths and hashes of the four files.

    With `resume`, the checkpoint folder of a run that was interrupted, the
    run is continued from the resume state saved there and keeps its name.
    Raises `ResumeError` when the folder holds no state of this
    configuration, dataset and environment.

    Raises `FileExistsError` before a step is taken when the run's record,
    loss log or checkpoint folder exists: evidence is never overwritten.
    """
    import torch

    from core_ultra import scene_model, step_case, step_measurement, structure_loss

    say = progress or (lambda message: None)
    raw = config.raw
    now_report = doctor_report
    saved_state: dict[str, Any] | None = None
    if resume is None:
        created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        name = run_name(config, doctor_report, created_at)
        checkpoint_folder = checkpoints_root / name
    else:
        checkpoint_folder = Path(resume)
        saved_state = _read_resume_state(checkpoint_folder, config, dataset, doctor_report)
        created_at, name = saved_state["created_at"], saved_state["run"]
        # The run's doctor record is the one of the machine as it began.
        doctor_report = json.loads(saved_state["doctor"]["data"])
    record_path = records_root / RUNS_DIR / f"{name}.json"
    log_path = records_root / RUNS_DIR / f"{name}.loss.jsonl"
    for path in (record_path, log_path) + ((checkpoint_folder,) if resume is None else ()):
        if path.exists():
            raise FileExistsError(17, "File exists", str(path))
    doctor_relative = doctor.default_record_path(doctor_report).relative_to(doctor.DEFAULT_RECORDS_DIR.parent)
    doctor_path = records_root / doctor_relative

    settings = config.render
    vouched: dict[str, Any] | None = None
    if settings is not None:
        # The training renderer is loaded here and nowhere else in a run, and
        # only a checked stage of it is trained through.
        from core_ultra import render_loss, training_renderer, typography

        try:
            vouched = render_loss.vouch(config.renderer_check, settings["scale"])
        except render_loss.CheckError as error:
            raise RenderError([f"the renderer check {settings['renderer_check']['record']} does not vouch for the training renderer: {problem}" for problem in error.problems]) from None
    conditions = step_measurement.conditions() | {"load_average_one_minute": os.getloadavg()[0]}
    if saved_state is not None:
        conditions = saved_state["conditions"]

    device = torch.device(raw["device"])
    weights = dict(raw["loss"]["structure"])
    loss_weights = {"structure": 1.0, "render": 0.0} | dict(raw["loss"].get("weights", {}))
    architecture = {**config.scene_model["model"], "dropout": raw["dropout"], "positions": dict(config.scene_model["positions"])}
    # New weights, drawn on the CPU so that a seed means the same on every device.
    torch.manual_seed(raw["seed"])
    model = _build(dataset.vocabulary, architecture)
    parameters = scene_model.count_parameters(model)
    model.to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=raw["optimiser"]["learning_rate"], weight_decay=raw["optimiser"]["weight_decay"])
    clip = raw["optimiser"]["gradient_clip"]

    count = len(dataset.examples)
    batch_size = min(raw["batch_size"], count)
    whole = batch_size == count
    inputs = scene_model.stack([item.inputs for item in dataset.examples], device)
    target = scene_model.stack([item.target for item in dataset.examples], device)
    order = torch.Generator().manual_seed(raw["seed"])
    waiting: list[int] = []

    def on_device_done() -> None:
        if device.type == "mps":
            torch.mps.synchronize()

    pictures: Any = None
    prepared: dict[str, Any] = {}
    render_order = torch.Generator().manual_seed(raw["seed"] + 1)
    render_waiting: list[int] = []
    render_count = 0
    if settings is not None:
        say(f"Drawing the {count} true scenes with the training renderer at scale {settings['scale']:g}")
        began = time.perf_counter()
        try:
            plans = [render_loss.plan(scene, given, architecture["positions"]["bound"], settings["scale"]) for given, scene in dataset.sources]
            pictures = render_loss.RenderLoss(plans, target, settings["scale"], device)
            prepared = pictures.prepare()
        except (render_loss.NotDrawable, typography.TextNotDrawable) as error:
            raise RenderError([f"a record's true scene cannot be drawn: {error}"]) from None
        on_device_done()
        prepared["seconds"] = time.perf_counter() - began
        render_count = min(settings["records_per_step"], batch_size)
    trained = [parameter for parameter in model.parameters() if parameter.requires_grad]

    def norm_of(gradients: Sequence[Any]) -> Any:
        return torch.sqrt(sum((gradient.detach() ** 2).sum() for gradient in gradients if gradient is not None))

    lines: list[dict[str, Any]] = []
    step_seconds: list[float] = []
    phase_seconds: dict[str, list[float]] = {phase: [] for phase in RENDER_PHASES}
    gpu_current_peak = gpu_driver_peak = process_peak = 0
    elapsed_before = 0.0
    resumed: list[dict[str, Any]] = []
    first_step = 1
    report_data = doctor.to_json(dict(doctor_report)).encode()
    if saved_state is not None:
        # Everything a step reads that the steps before it changed: the weights,
        # the optimiser's moments, and where each seeded order of records stands.
        tensors = torch.load(checkpoint_folder / saved_state["state"]["file"], map_location="cpu", weights_only=True)
        model.load_state_dict(tensors["model"])
        optimiser.load_state_dict(tensors["optimiser"])
        order.set_state(tensors["order"])
        render_order.set_state(tensors["render_order"])
        torch.set_rng_state(tensors["torch_rng"])
        waiting, render_waiting = list(saved_state["waiting"]), list(saved_state["render_waiting"])
        lines, step_seconds = list(saved_state["lines"]), list(saved_state["step_seconds"])
        phase_seconds = {phase: list(saved_state["phase_seconds"][phase]) for phase in RENDER_PHASES}
        elapsed_before = saved_state["elapsed_seconds"]
        process_peak, gpu_current_peak, gpu_driver_peak = (saved_state["peaks"][name_] for name_ in ("process", "gpu_current", "gpu_driver"))
        first_step = saved_state["step"] + 1
        now_data = doctor.to_json(dict(now_report)).encode()
        resumed = list(saved_state["resumed"]) + [
            {
                "from_step": saved_state["step"],
                "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "doctor": {
                    "environment_id": now_report["environment_id"],
                    "sha256": hashlib.sha256(now_data).hexdigest(),
                    # Relative to the records folder.
                    "record": doctor.default_record_path(now_report).relative_to(doctor.DEFAULT_RECORDS_DIR.parent).as_posix(),
                },
            }
        ]
        if log_path.exists():
            # Left by a run that was killed between its loss log and its record.
            log_path.unlink()
        say(f"Resuming {name} after step {saved_state['step']}")
    caps = dict(raw.get("caps") or {})
    every = raw.get("resume_every")

    def peak_now() -> int:
        return max(process_peak, step_case.process_memory()["peak_footprint_bytes"] or 0)

    def save_resume_state(step: int, elapsed_now: float) -> None:
        """What a later process needs to take step `step + 1` as this one
        would have. The manifest is replaced in one move and names the state
        file by hash, so a process killed while saving leaves the state before."""
        on_device_done()
        checkpoint_folder.mkdir(parents=True, exist_ok=True)
        file = f"resume-{step}.pt"
        torch.save(
            {
                "model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                "optimiser": optimiser.state_dict(),
                "order": order.get_state(),
                "render_order": render_order.get_state(),
                "torch_rng": torch.get_rng_state(),
            },
            checkpoint_folder / file,
        )
        data = (checkpoint_folder / file).read_bytes()
        state = {
            "kind": RESUME_KIND,
            "schema_version": RESUME_SCHEMA_VERSION,
            "run": name,
            "created_at": created_at,
            "saved_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "use": "Continues this run and no other. It is not a checkpoint: `train --resume` reads it, under the same training configuration, dataset and environment, and nothing else does.",
            "step": step,
            "steps": raw["steps"],
            "configuration": {"file": config.file, "sha256": config.sha256},
            "dataset": {"manifest_sha256": dataset.identity["manifest_sha256"], "inputs_and_targets_sha256": dataset.identity["inputs_and_targets_sha256"]},
            "environment_id": doctor_report["environment_id"],
            "state": {"file": file, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "holds": "the weights, the optimiser's state, the seeded orders of records and PyTorch's CPU random state; read with weights_only"},
            "doctor": {"record": doctor_relative.as_posix(), "data": report_data.decode()},
            "conditions": conditions,
            "waiting": waiting,
            "render_waiting": render_waiting,
            "lines": lines,
            "step_seconds": step_seconds,
            "phase_seconds": phase_seconds,
            "elapsed_seconds": elapsed_now,
            "peaks": {"process": peak_now(), "gpu_current": gpu_current_peak, "gpu_driver": gpu_driver_peak},
            "resumed": resumed,
        }
        partial = checkpoint_folder / f"{RESUME_NAME}.partial"
        partial.write_text(json.dumps(state, allow_nan=False))
        os.replace(partial, checkpoint_folder / RESUME_NAME)
        for old in checkpoint_folder.glob("resume-*.pt"):
            if old.name != file:
                old.unlink()

    say(f"Training {parameters:,} parameters on {count} records for {raw['steps']} steps on {raw['device']}")
    stopped: dict[str, Any] | None = None
    model.train()
    started = time.perf_counter()
    for step in range(first_step, raw["steps"] + 1):
        began = time.perf_counter()
        if whole:
            batch_inputs, batch_target = inputs, target
            records_of_batch = range(count)
        else:
            if len(waiting) < batch_size:
                waiting = torch.randperm(count, generator=order).tolist()
            records_of_batch = [waiting.pop() for _ in range(batch_size)]
            chosen = torch.tensor(records_of_batch, device=device)
            batch_inputs = {field: values[chosen] for field, values in inputs.items()}
            batch_target = {field: values[chosen] for field, values in target.items()}
        rate = raw["optimiser"]["learning_rate"] * _learning_rate_factor(step - 1, raw["steps"], raw["optimiser"])
        for group in optimiser.param_groups:
            group["lr"] = rate
        optimiser.zero_grad(set_to_none=True)
        output = model(batch_inputs)
        loss = structure_loss.structure_loss(output, batch_target, weights)
        if pictures is None:
            loss.total.backward()
            total, apart, drawn = loss.total.detach(), [], {}
        else:
            # Each loss's gradient apart, so that each has a norm of its own.
            marks = [began]

            def mark() -> None:
                on_device_done()
                marks.append(time.perf_counter())

            of_structure = torch.autograd.grad(loss.total, trained, retain_graph=True, allow_unused=True)
            mark()
            # The pictures, one record at a time: each is drawn, compared and
            # taken back to the model's output before the next is drawn, so
            # only one picture's graph is ever held.
            if whole:
                if len(render_waiting) < render_count:
                    render_waiting = torch.randperm(count, generator=render_order).tolist()
                places = [render_waiting.pop() for _ in range(render_count)]
            else:
                places = list(range(render_count))
            written = {field: output[field].detach().requires_grad_(True) for field in render_loss.READS}
            render_value = torch.zeros((), device=device)
            elements_drawn = 0
            for place in places:
                value, elements = pictures.of(written, loss.slot_of, place, records_of_batch[place])
                (value / render_count).backward()
                render_value = render_value + value.detach() / render_count
                elements_drawn += elements
            mark()
            of_render = torch.autograd.grad([output[field] for field in render_loss.READS], trained, grad_outputs=[written[field].grad for field in render_loss.READS], allow_unused=True)
            mark()
            weight_now = render_weight(step, loss_weights["render"], settings["ramp_steps"])
            for parameter, from_structure, from_render in zip(trained, of_structure, of_render):
                parameter.grad = weighted_gradient(from_structure, from_render, loss_weights["structure"], weight_now)
            total = loss_weights["structure"] * loss.total.detach() + weight_now * render_value
            apart = [loss.total.detach(), norm_of(of_structure), render_value, norm_of(of_render)]
            drawn = {"render_weight": weight_now, "rendered": [dataset.examples[records_of_batch[place]].id for place in places], "elements_drawn": elements_drawn}
        # The norm of the whole gradient, read before anything is clipped.
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip if clip is not None else math.inf)
        optimiser.step()
        read = torch.stack([total, norm.detach(), *(loss.terms[term].detach() for term in structure_loss.TERMS), *apart]).cpu().tolist()
        on_device_done()
        step_seconds.append(time.perf_counter() - began)
        if device.type == "mps":
            gpu_current_peak = max(gpu_current_peak, torch.mps.current_allocated_memory())
            gpu_driver_peak = max(gpu_driver_peak, torch.mps.driver_allocated_memory())
        if not all(math.isfinite(value) for value in read):
            raise FloatingPointError(f"the loss or its gradient is not finite at step {step}")
        terms = dict(zip(structure_loss.TERMS, read[2 : 2 + len(structure_loss.TERMS)]))
        line = {"step": step, "loss": read[0], "gradient_norm": read[1], "structure_loss": read[0], "terms": terms, "learning_rate": rate}
        if pictures is not None:
            structure_value, structure_norm, render_read, render_norm = read[2 + len(structure_loss.TERMS) :]
            line |= {"structure_loss": structure_value, "structure_gradient_norm": structure_norm, "render_loss": render_read, "render_gradient_norm": render_norm, **drawn}
            marks.append(time.perf_counter())
            for phase, before, after in zip(RENDER_PHASES, marks, marks[1:]):
                phase_seconds[phase].append(after - before)
        lines.append(line)
        if step == 1 or step % max(raw["steps"] // 20, 1) == 0 or step == raw["steps"]:
            also = f"  structure {line['structure_loss']:.6f}  render {line['render_loss']:.6f} at weight {line['render_weight']:g}" if pictures is not None else ""
            say(f"  step {step:>6}  loss {read[0]:.6f}  gradient norm {read[1]:.4f}{also}")
        if step < raw["steps"]:
            # Between two steps: a cap is looked at, then a resume state saved.
            elapsed_now = elapsed_before + time.perf_counter() - started
            reached = {"elapsed_seconds": elapsed_now, "process_footprint_bytes": peak_now()}
            over = [cap for cap in CAPS if cap in caps and reached[cap] >= caps[cap]]
            if over:
                stopped = {"by": f"caps.{over[0]}", "cap": caps[over[0]], "reached": reached[over[0]], "after_step": step, "steps_not_taken": raw["steps"] - step}
                say(f"  stopped after step {step} of {raw['steps']}: {stopped['by']} is {stopped['cap']:g} and the run had reached {stopped['reached']:g}")
                break
            if every and step % every == 0:
                save_resume_state(step, elapsed_now)
    elapsed = elapsed_before + time.perf_counter() - started
    steps_taken = len(lines)
    # Read before anything else is done, so that the peak is the steps'.
    process_memory = step_case.process_memory()
    process_memory["peak_footprint_bytes"] = max(process_peak, process_memory["peak_footprint_bytes"] or 0) or None

    in_memory = measure_fit(model, dataset, device, weights, batch_size, pictures)

    checkpoint_folder.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_folder / CHECKPOINT_FILE
    torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, checkpoint_path)
    checkpoint_data = checkpoint_path.read_bytes()
    dataset_identity = dict(dataset.identity)
    manifest = {
        "kind": CHECKPOINT_KIND,
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "run": name,
        "created_at": created_at,
        "checkpoint": {"file": CHECKPOINT_FILE, "sha256": hashlib.sha256(checkpoint_data).hexdigest(), "bytes": len(checkpoint_data), "format": "torch.save of the state dict; read with weights_only"},
        "scene_model": {
            "configuration": {"file": config.scene_model_file, "sha256": config.scene_model_sha256, "name": config.scene_model.get("name"), "version": config.scene_model.get("version")},
            "architecture": architecture,
            "parameters": parameters,
            "dtype": config.scene_model["dtype"],
            "input_vocabulary": dataset.vocabulary.to_json(),
            "predicts": list(scene_model.OUTPUT_FIELDS),
            "style_scale": dict(scene_model.STYLE_SCALE),
        },
        "training": {
            "configuration": {"file": config.file, "sha256": config.sha256, "name": config.name, "version": config.version},
            "started_from": "new weights",
            "seed": raw["seed"],
            "steps": steps_taken,
            "steps_configured": raw["steps"],
            "completed": stopped is None,
            "losses": ["structure"] if pictures is None else ["structure", "render"],
            "record": (RUNS_DIR / record_path.name).as_posix(),
        },
        "fitted_to": dataset_identity,
        "use": (
            f"Fitted to the {dataset_identity['name']} dataset, version {dataset_identity['version']}{_of_split(dataset_identity)}, and to nothing else. "
            "A run on another dataset starts from new weights, never from these."
        ),
    }
    manifest_data = (json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    (checkpoint_folder / MANIFEST_NAME).write_bytes(manifest_data)

    say("Reading the checkpoint back and measuring it")
    reloaded_model, _ = load_checkpoint(checkpoint_folder)
    reloaded = measure_fit(reloaded_model.to(device), dataset, device, weights, batch_size, pictures)
    at_most = raw["fit"]["structure_loss_at_most"]
    render_at_most = raw["fit"].get("render_loss_at_most")
    structure_fits = reloaded["structure_loss"] <= at_most
    render_fits = render_at_most is None or reloaded["render_loss"] <= render_at_most

    log_data = "".join(json.dumps(line, allow_nan=False) + "\n" for line in lines).encode()
    losses = [line["loss"] for line in lines]
    structure_losses = [line["structure_loss"] for line in lines]
    render_section: dict[str, Any] = {}
    if pictures is not None:
        render_losses = [line["render_loss"] for line in lines]
        render_section = {
            "render": {
                "renderer_check": {"record": settings["renderer_check"]["record"], "sha256": settings["renderer_check"]["sha256"], **vouched}
                | {"same_environment_as_this_run": vouched["environment_id"] == doctor_report["environment_id"]},
                "training_renderer_stage": training_renderer.STAGE,
                "draws": list(render_loss.DRAWS),
                "not_drawn": list(training_renderer.NOT_DRAWN),
                "reads": list(render_loss.READS),
                "trained_by_the_structure_loss_only": [field for field in scene_model.OUTPUT_FIELDS if field not in render_loss.READS],
                "scale": settings["scale"],
                "records_per_step": render_count,
                "weight": loss_weights["render"],
                "ramp_steps": settings["ramp_steps"],
                "weight_at": render_weight_at(settings["ramp_steps"]),
                "loss": "per-pixel L1 between the training renderer's image of the predicted scene and its image of the true scene, in premultiplied RGBA",
                "pixel_weights": (
                    "by element region: the viewport and the box of each element of the true scene are regions; every region "
                    "weighs the same and its weight is spread evenly over its own pixels, so the loss is the mean over the regions "
                    "of the mean absolute difference inside each"
                ),
                "relaxations": list(render_loss.RELAXATIONS),
                "true_pictures": prepared | {"kept": "on the CPU, in 32-bit floats, drawn once before the first step"},
                "first": render_losses[0],
                "last": render_losses[-1],
                "least": min(render_losses),
                "least_at_step": render_losses.index(min(render_losses)) + 1,
                "gradient_norm_first": lines[0]["render_gradient_norm"],
                "gradient_norm_last": lines[-1]["render_gradient_norm"],
                "structure_gradient_norm_first": lines[0]["structure_gradient_norm"],
                "structure_gradient_norm_last": lines[-1]["structure_gradient_norm"],
                "elements_drawn_a_step": {"first": lines[0]["elements_drawn"], "last": lines[-1]["elements_drawn"]},
            }
        }
    record = {
        "kind": KIND,
        "schema_version": SCHEMA_VERSION,
        "run": name,
        "created_at": created_at,
        "project": doctor_report["project"],
        "doctor": {
            "environment_id": doctor_report["environment_id"],
            "sha256": hashlib.sha256(report_data).hexdigest(),
            # Relative to the records folder.
            "record": doctor_relative.as_posix(),
        },
        "torch": torch.__version__,
        "device": raw["device"],
        "dtype": config.scene_model["dtype"],
        "apple_gpu_path": {
            "used": device.type == "mps",
            # Read when PyTorch started. Not allowed, an operation PyTorch has not
            # built for the Apple GPU stops the run instead of moving to the CPU.
            "cpu_fallback_allowed": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1",
            "profiled": False,
        },
        "configuration": {"file": config.file, "sha256": config.sha256, "contents": raw},
        "scene_model": manifest["scene_model"] | {"configuration": manifest["scene_model"]["configuration"] | {"contents": config.scene_model}},
        "dataset": dataset_identity,
        "started_from": "new weights",
        "total_loss": {
            "is": "L_total = w_structure * L_structure + w_render * L_render",
            "weights": {"structure": loss_weights["structure"], "render": loss_weights["render"] if pictures is not None else None},
        },
        "losses": {
            "structure": "trained on and logged at every step, with each of its terms",
            "render": (
                "not in this run; no image is drawn and the training renderer is not loaded"
                if pictures is None
                else f"trained on and logged at every step, on {render_count} of the step's records, with its gradient norm apart from the structure loss's"
            ),
        },
        **render_section,
        "steps": raw["steps"],
        "steps_taken": steps_taken,
        "completed": stopped is None,
        "caps": {"set": caps or None, "each_is": {cap: CAPS[cap] for cap in caps}, "looked_at": "after every step but the last; a run at or over a cap takes no further step, so it may pass a cap by one step"},
        "stopped": stopped,
        "resume_every": every,
        "resumed": resumed,
        "records_per_step": batch_size,
        "loss_log": {
            # Relative to the records folder.
            "file": (RUNS_DIR / log_path.name).as_posix(),
            "sha256": hashlib.sha256(log_data).hexdigest(),
            "lines": len(lines),
            "fields": list(LOG_FIELDS if pictures is None else LOG_FIELDS + RENDER_LOG_FIELDS),
            "gradient_norm": "of all parameters together, before clipping",
        },
        "loss": {
            "first": losses[0],
            "last": losses[-1],
            "least": min(losses),
            "least_at_step": losses.index(min(losses)) + 1,
            "gradient_norm_first": lines[0]["gradient_norm"],
            "gradient_norm_last": lines[-1]["gradient_norm"],
        },
        "structure_loss": {"first": structure_losses[0], "last": structure_losses[-1], "least": min(structure_losses), "least_at_step": structure_losses.index(min(structure_losses)) + 1},
        "timing": {
            "elapsed_seconds": elapsed,
            "elapsed_is": CAPS["elapsed_seconds"],
            "median_step_seconds": statistics.median(step_seconds),
            "slowest_step_seconds": max(step_seconds),
            "note": (
                "A step is the forward pass, the structure loss with its assignment, the backward pass, the update and reading the loss back."
                if pictures is None
                else "A step is the forward pass, the structure loss with its assignment and its backward pass; the drawing of each rendered "
                "record, its render loss and its backward pass to the model's output; the render loss's backward pass through the model; the "
                "update and reading the losses back. The device is made to finish its queued work between the phases, which the structure-only "
                "arm's step does once, at its end."
            ),
            **(
                {}
                if pictures is None
                else {
                    "median_phase_seconds": {phase: statistics.median(samples) for phase, samples in phase_seconds.items()},
                    "median_render_seconds_a_record": statistics.median(phase_seconds["render"]) / render_count,
                    "phases": {
                        "model_and_structure": "the forward pass, the structure loss and its backward pass through the model",
                        "render": "drawing each rendered record, its render loss, and its backward pass to the model's output",
                        "render_through_model": "the render loss's backward pass through the model",
                        "update": "putting the two gradients together, clipping, the optimiser's update and reading the losses back",
                    },
                }
            ),
        },
        "memory": {
            "read": "after the last step and before the checkpoint is measured, so the peaks are the steps' and, with a render loss, the drawing of the true pictures before them",
            "process_peak_footprint_bytes": process_memory["peak_footprint_bytes"],
            "process_footprint_bytes": process_memory["footprint_bytes"],
            "apple_gpu_peak_current_allocated_bytes": gpu_current_peak if device.type == "mps" else None,
            "apple_gpu_peak_driver_allocated_bytes": gpu_driver_peak if device.type == "mps" else None,
            "definition": step_measurement.PEAK_MEMORY_DEFINITION.replace("Each case runs in its own process.", "A run is one process.").replace("read after the timed steps", "read after the last step"),
        },
        "conditions": conditions | {"read": "when the run began"},
        "checkpoint": {
            # Relative to the checkpoints folder.
            "folder": name,
            "file": CHECKPOINT_FILE,
            "sha256": manifest["checkpoint"]["sha256"],
            "bytes": len(checkpoint_data),
            "manifest": MANIFEST_NAME,
            "manifest_sha256": hashlib.sha256(manifest_data).hexdigest(),
        },
        "fit": {
            "measured_on": "the checkpoint read back from disk, in evaluation mode, on every record it was trained on",
            "structure_loss_at_most": at_most,
            **({} if pictures is None else {"render_loss_at_most": render_at_most}),
            **reloaded,
            "in_memory_structure_loss": in_memory["structure_loss"],
            **({} if pictures is None else {"in_memory_render_loss": in_memory["render_loss"], "render_loss_judged": render_at_most is not None}),
            "passed": structure_fits and render_fits,
        },
        "passed": structure_fits and render_fits,
    }

    record_data = to_json(record).encode()
    record_path.parent.mkdir(parents=True, exist_ok=True)
    if not doctor_path.exists():
        doctor_path.parent.mkdir(parents=True, exist_ok=True)
        with open(doctor_path, "xb") as handle:
            handle.write(report_data)
    with open(log_path, "xb") as handle:
        handle.write(log_data)
    with open(record_path, "xb") as handle:
        handle.write(record_data)
    for entry in resumed[-1:]:
        if not (records_root / entry["doctor"]["record"]).exists():
            with open(records_root / entry["doctor"]["record"], "xb") as handle:
                handle.write(now_data)
    # The run is over: nothing is left that it could be resumed from.
    for left in [checkpoint_folder / RESUME_NAME, *checkpoint_folder.glob("resume-*.pt")]:
        left.unlink(missing_ok=True)
    record["saved"] = {
        "record": {"path": record_path, "sha256": hashlib.sha256(record_data).hexdigest()},
        "loss_log": {"path": log_path, "sha256": record["loss_log"]["sha256"]},
        "checkpoint": {"path": checkpoint_path, "sha256": manifest["checkpoint"]["sha256"]},
        "checkpoint_manifest": {"path": checkpoint_folder / MANIFEST_NAME, "sha256": record["checkpoint"]["manifest_sha256"]},
        "doctor": {"path": doctor_path, "sha256": record["doctor"]["sha256"]},
    }
    return record


def _read_resume_state(folder: Path, config: Config, dataset: Dataset, doctor_report: Mapping[str, Any]) -> dict[str, Any]:
    """The resume state in a run's checkpoint folder, when it is this
    configuration's, this dataset's and this environment's and its state file
    is the one it names by hash. Raises `ResumeError` otherwise."""
    try:
        state = json.loads((folder / RESUME_NAME).read_bytes())
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        raise ResumeError([f"there is nothing to resume in {folder}: it holds no {RESUME_NAME}, which a run leaves only while it is unfinished and only when its configuration gives resume_every"]) from None
    if not isinstance(state, dict) or state.get("kind") != RESUME_KIND or state.get("schema_version") != RESUME_SCHEMA_VERSION:
        raise ResumeError([f"{folder / RESUME_NAME} is not a resume state this version reads"])
    problems = []
    if state["configuration"]["sha256"] != config.sha256:
        problems.append(f"it was saved by a run of another training configuration than {config.file}; a state continues its own run and no other")
    if state["dataset"]["manifest_sha256"] != dataset.identity["manifest_sha256"]:
        problems.append("it was saved by a run on another dataset than the one given")
    if state["environment_id"] != doctor_report["environment_id"]:
        problems.append(f"it was saved in another environment, {state['environment_id']}; this one is {doctor_report['environment_id']}")
    try:
        data = (folder / state["state"]["file"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != state["state"]["sha256"]:
            problems.append(f"{state['state']['file']} is not the file its manifest names by hash")
    except OSError as error:
        problems.append(f"{state['state']['file']} cannot be read: {error.strerror or error}")
    if problems:
        raise ResumeError(problems)
    return state


def to_json(record: Mapping[str, Any]) -> str:
    return json.dumps({key: value for key, value in record.items() if key != "saved"}, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def to_text(record: Mapping[str, Any]) -> str:
    fit, loss, model, dataset, structure = record["fit"], record["loss"], record["scene_model"], record["dataset"], record["structure_loss"]
    architecture = model["architecture"]
    lines = [
        f"Run                {record['run']}",
        f"Scene model        {model['parameters']:,} parameters (d_model {architecture['d_model']}, {architecture['layers']} layers, {architecture['heads']} heads), from {model['configuration']['file']}",
        f"Dataset            {dataset['name']} version {dataset['version']}, {dataset['records']} records{_of_split(dataset)}, generator version {dataset['generator']['version']}",
        f"Started from       {record['started_from']}, seed {record['configuration']['contents']['seed']}",
        f"Losses             structure: {record['losses']['structure']}",
        f"                   render: {record['losses']['render']}",
        f"Steps              {record['steps_taken']} on {record['device']}, {record['records_per_step']} records a step, {record['timing']['elapsed_seconds']:.1f} s ({record['timing']['median_step_seconds'] * 1000:.1f} ms a step, median)",
        f"Apple GPU path     {'used' if record['apple_gpu_path']['used'] else 'not used'}; CPU fallback {'allowed' if record['apple_gpu_path']['cpu_fallback_allowed'] else 'not allowed'}; not profiled",
        f"Structure loss     {structure['first']:.6f} at step 1, {structure['last']:.6f} at step {record['steps_taken']}; least {structure['least']:.6f} at step {structure['least_at_step']}",
        f"Gradient norm      {loss['gradient_norm_first']:.4f} at step 1, {loss['gradient_norm_last']:.4f} at step {record['steps_taken']}",
    ]
    if record["stopped"] is not None:
        stopped = record["stopped"]
        lines.append(f"Stopped at a cap   after step {stopped['after_step']} of {record['steps']}: {stopped['by']} is {stopped['cap']:g} and the run had reached {stopped['reached']:g}")
    for entry in record["resumed"]:
        lines.append(f"Resumed            after step {entry['from_step']}, at {entry['at']}")
    render = record.get("render")
    if render is not None:
        check, phases = render["renderer_check"], record["timing"]["median_phase_seconds"]
        lines += [
            f"Total loss         {loss['first']:.6f} at step 1, {loss['last']:.6f} at step {record['steps_taken']} (structure weight {record['total_loss']['weights']['structure']:g}, render weight {render['weight']:g} from step {render['ramp_steps'] + 1}{', zero at step 1' if render['ramp_steps'] else ''})",
            f"Render loss        {render['first']:.6f} at step 1, {render['last']:.6f} at step {record['steps_taken']}; least {render['least']:.6f} at step {render['least_at_step']}",
            f"  drawn            {render['records_per_step']} records a step at scale {render['scale']:g}; {', '.join(render['draws'])}; not drawn: {', '.join(render['not_drawn']) or 'nothing'}",
            f"  gradient norms   structure {render['structure_gradient_norm_first']:.4f} and render {render['gradient_norm_first']:.4f} at step 1, {render['structure_gradient_norm_last']:.4f} and {render['gradient_norm_last']:.4f} at step {record['steps_taken']}, each before its weight",
            f"  renderer check   {check['record']}: passed, stage {check['training_renderer_stage']}, at the scales {', '.join(f'{scale:g}' for scale in check['scales_checked'])}",
            f"  a step           {phases['model_and_structure'] * 1000:.1f} ms model and structure loss, {phases['render'] * 1000:.1f} ms pictures ({record['timing']['median_render_seconds_a_record'] * 1000:.1f} ms a record), {phases['render_through_model'] * 1000:.1f} ms render loss through the model, {phases['update'] * 1000:.1f} ms update (medians)",
        ]
    memory = record["memory"]
    lines += [
        f"Peak memory        process footprint {_gib(memory['process_peak_footprint_bytes'])}; Apple GPU driver {_gib(memory['apple_gpu_peak_driver_allocated_bytes'])}; read after the last step",
        "",
        "The checkpoint, read back from disk",
        f"  Structure loss   {fit['structure_loss']:.6f} (in memory before saving: {fit['in_memory_structure_loss']:.6f})",
    ]
    for term, value in fit["terms"].items():
        lines.append(f"    {term:<15}{value:.6f}")
    for name, entry in fit["choices_right"].items():
        lines.append(f"  {name:<17}{entry['right']} of {entry['of']} right")
    lines += [
        f"  Largest box error  {fit['largest_box_error']:.4f} viewport units",
    ]
    for part in ("bound", "structural"):
        within, worst = fit["errors"][part]["box_values_within_one_viewport_unit"], fit["errors"][part]["largest_box_error_at"]
        lines.append(
            f"    {part:<11}{within['right']} of {within['of']} box values within one viewport unit; "
            f"furthest: {worst['field']} at position {worst['position']} of {worst['record']}, written {worst['written']:.1f}, true {worst['true']:.1f}"
        )
    if render is not None:
        measured = fit["render"]
        lines.append(
            f"  Render loss      {fit['render_loss']:.6f} over {measured['records']} records (in memory before saving: {fit['in_memory_render_loss']:.6f}); "
            f"least {measured['least']:.6f}, largest {measured['largest']:.6f} at {measured['largest_at']}"
        )
    judged = f"structure loss {fit['structure_loss']:.6f}, to be at most {fit['structure_loss_at_most']}"
    if render is not None:
        judged += f"; render loss {fit['render_loss']:.6f}, " + (f"to be at most {fit['render_loss_at_most']}" if fit["render_loss_judged"] else "not judged")
    lines += ["", f"Fit                {'PASSED' if fit['passed'] else 'FAILED'}: {judged}"]
    return "\n".join(lines) + "\n"


def _of_split(dataset: Mapping[str, Any]) -> str:
    if "splits" not in dataset:
        return ""
    return f" of its split {', '.join(dataset['splits'])} ({dataset['records_in_dataset']} in the dataset, split by {dataset['split_rules']['file']})"


def _gib(count: int | None) -> str:
    return "not read" if count is None else f"{count / 2**30:.2f} GiB"
